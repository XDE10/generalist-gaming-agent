class ControllerAudit:
    """Observations only. One collector per evaluation episode, across resets."""
    STATUSES = (
        'CODE_NONE', 'CODE_KEEP', 'COMPILE_ERROR', 'RUNTIME_ERROR', 'MOUNTED_OK',
        'CODE_MISSING', 'CODE_OTHER', 'CODE_NEW', 'COMPILE_REJECTED', 'RUNTIME_REJECTED',
        'COMPILED_SAME_SOURCE',
    )
    FIELD = re.compile(r'^[ \t*#]*(SCREEN|SCORE|LEARNED|PLAN|NEXT|MODE|ACT|CODE)[ \t*]*:', re.I)

    def __init__(self):
        self.lock = threading.Lock()
        self.counts = dict.fromkeys(self.STATUSES, 0)
        self.exceptions = _collections.Counter()
        self.samples = {}
        self.replies = _collections.deque(maxlen=3)
        self.pending_events = []
        self.closed = False

    @classmethod
    def reply_fields(cls, raw):
        found = dict.fromkeys(('PLAN', 'NEXT', 'CODE'))
        field, start, offset, fenced = None, 0, 0, False
        for line in raw.splitlines(keepends=True):
            if line.lstrip().startswith(chr(96)*3):
                fenced = not fenced
            match = None if fenced else cls.FIELD.match(line)
            if match is not None:
                if field in found:
                    found[field] = raw[start:offset]
                field, start = match.group(1).upper(), offset + match.end()
            offset += len(line)
        if field in found:
            found[field] = raw[start:]
        return found

    def coach_completed(self, future):
        if future.cancelled() or future.exception() is not None:
            return
        raw = future.result()
        if not isinstance(raw, str) or not raw.strip():
            return
        fields = self.reply_fields(raw)
        code = fields['CODE']
        if code is None:
            status = 'CODE_MISSING'
        elif 'def control' in code:
            status = 'CODE_NEW'
        elif code.lstrip().lower().startswith('keep'):
            status = 'CODE_KEEP'
        elif code.lstrip().lower().startswith(('none', 'no', 'stop', 'n/a', '-')):
            status = 'CODE_NONE'
        else:
            status = 'CODE_OTHER'
        with self.lock:
            if self.closed:
                return
            self.replies.append(fields)
            self.counts[status] += 1
            self.pending_events.append(dict(status=status, **fields))

    def event(self, status, *, code='', reason='', exception=None):
        exc_type = type(exception).__name__ if exception is not None else None
        detail = f'{exc_type}: {str(exception)[:120]}' if exc_type else reason[:160]
        row = dict(status=status, detail=detail, code_excerpt=code[:240])
        with self.lock:
            if self.closed:
                return
            self.counts[status] += 1
            if exc_type:
                self.exceptions[exc_type] += 1
                self.samples[exc_type] = row
            self.pending_events.append(row)

    def drain(self):
        with self.lock:
            events, self.pending_events = self.pending_events, []
            return events

    def finish(self):
        """Atomically finalize episode counts and remaining step events."""
        with self.lock:
            self.closed = True
            final_events, self.pending_events = self.pending_events, []
            return dict(
                coach_code_status_counts=dict(self.counts),
                controller_exceptions_top3=[
                    dict(type=kind, count=n, **self.samples[kind])
                    for kind, n in self.exceptions.most_common(3)
                ],
                coach_last_plan_and_code=list(self.replies),
            ), final_events

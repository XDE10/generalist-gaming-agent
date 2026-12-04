"""Apply the RTC factor to the pinned restart-only notebook; refuses unknown anchors."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('RTC anchor mismatch: ' + old[:100])
    return source.replace(old, new, 1)

def apply_to_cells(nb):
    code = ''.join(nb['cells'][10]['source'])
    # This module is loaded before any inference call, after imports/backend definitions.
    code += '\n\n' + (HERE/'rtc_runtime.py').read_text(encoding='utf-8') + '\n'
    code = code.replace('with urllib.request.urlopen(req, timeout=', 'with rtc_urlopen(req, timeout=')
    nb['cells'][10]['source'] = code.splitlines(keepends=True)
    s = ''.join(nb['cells'][13]['source'])
    s = once(s, '        self.current = None\n', '        self.current = None\n        self.rtc_token = None\n')
    s = once(s, '        self.current = self.pool.submit(self.client.generate, *request)',
             "        if RTC_PREFETCH:\n            self.rtc_token = RTCTransport()\n            self.current = self.pool.submit(rtc_owned_call, self.rtc_token, self.client.generate, *request)\n        else:\n            self.current = self.pool.submit(self.client.generate, *request)")
    s = once(s, "        print('coach thinking so far:', COACH_STATS)",
             "        if RTC_PREFETCH:\n            if hasattr(self, 'rtc_actor'):\n                self.rtc_actor.invalidate()\n            else:\n                self.rtc_actor = RTCActor()\n            token = getattr(BACKGROUND_COACH, 'rtc_token', None)\n            if token is not None:\n                token.cancel()\n        print('coach thinking so far:', COACH_STATS)")
    s = once(s, '        time.sleep(max(0.0, pad - self.thought_s))',
             '        if not RTC_PREFETCH:\n            time.sleep(max(0.0, pad - self.thought_s))')
    anchor = "        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model"
    s = once(s, anchor, "        if RTC_PREFETCH:\n            self.rtc_actor.observe(obs, self.box, changed=delta > BIG_CHANGE)\n            self.rtc_actor.poll(obs, self.box) if self.rtc_actor.pending is not None and self.rtc_actor.pending['token'].cancelled.is_set() else None\n            if not MANAGER.ready() and float(getattr(obs, 'program_left_s', 0) or 0) > 0:\n                self.mode = 'commit'\n                return Action('skip'), 0.0\n\n" + anchor)
    anchor = '        if hasattr(self, "_be_host"):\n            if obs.program_left_s > 0 or self._be_host.pending is not None:'
    if anchor not in s:
        anchor = "        # The coach's controller plays every grid point between model replies (variant C)."
    s = once(s, anchor, """        if RTC_PREFETCH and float(getattr(obs, 'program_left_s', 0) or 0) > 0:
            prefix = rtc_program(obs)
            controller_healthy = self.ctl is not None and self.ctl.on and self.ctl.errors < CTL_MAX_ERR
            if (prefix is not None and not controller_healthy and not refused
                    and 0 < obs.program_left_s <= RTC_LEAD_S and self.rtc_actor.pending is None):
                self.rtc_actor.submit(rtc_request(self, frame, info, el, refused, skey, prefix, obs.frame),
                                      self.box, obs.frame, prefix)
            self.mode = 'commit'
            ACTOR_DEADLINE_STATS['protected'] += 1
            return Action('skip'), 0.0

""" + anchor)
    s = once(s, '            if res is not None:\n                return res',
             "            if res is not None:\n                if RTC_PREFETCH and res[0].tool != 'skip':\n                    self.rtc_actor.invalidate()\n                return res")
    s = once(s, '        if (self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05',
             '        if (not RTC_PREFETCH and self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05')
    start = s.index("            img = self._view(frame)\n            try:\n                text = MANAGER.generate")
    end = s.index('\n\n        ops = parse_program(text)', start)
    old = s[start:end]
    new = """            if RTC_PREFETCH:
                text = self.rtc_actor.poll(obs, self.box)
                if text is None:
                    if self.rtc_actor.pending is None:
                        self.rtc_actor.submit(rtc_request(self, frame, info, el, refused, skey, None, obs.frame),
                                              self.box, obs.frame)
                    self.mode = 'rtc-pending'
                    return Action('skip'), 0.0
            else:
""" + '\n'.join('    '+line for line in old.splitlines())
    s = s[:start] + new + s[end:]
    s = once(s, '        action = comp.compile(ops, self.use_sequence)',
             "        action = comp.compile(ops, self.use_sequence)\n        if RTC_PREFETCH and action.tool != 'skip' and self.rtc_actor.pending is not None:\n            self.rtc_actor.invalidate()  # any new non-RTC owner also invalidates its queued suffix")
    nb['cells'][13]['source'] = s.splitlines(keepends=True)
    s = ''.join(nb['cells'][19]['source'])
    s = once(s, '        if (self.on_menu and ',
             "        if (self.on_menu and not (RTC_PREFETCH and getattr(obs, 'program_left_s', 0) > 0)\n                and ")
    s = once(s, '                self.previous = option.label',
             "                if RTC_PREFETCH:\n                    self.gemma.rtc_actor.invalidate()\n                self.previous = option.label")
    nb['cells'][19]['source'] = s.splitlines(keepends=True)
    return nb

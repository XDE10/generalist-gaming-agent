"""[提案] RTC queue lifecycle. No model, sampling, or controller-policy changes."""
import contextlib as _rtc_contextlib
import http.client as _rtc_http
import json as _rtc_json
import socket as _rtc_socket
import select as _rtc_select
import threading as _rtc_threading
import time as _rtc_time
import urllib.error as _rtc_error
import urllib.parse as _rtc_parse
import uuid as _rtc_uuid
from concurrent.futures import ThreadPoolExecutor as _RTCPool

RTC_PREFETCH = os.environ.get('GGA_RTC_PREFETCH', '0') == '1'
RTC_LEAD_S = 0.35
RTC_MAX_AGE_S = 1.20
_RTC_LOCAL = _rtc_threading.local()
ACTOR_DEADLINE_STATS = dict(submitted=0, prefetched=0, applied=0, stale=0,
                            cancelled=0, protected=0, errors=0, busy=0, tracker_skipped=0, tap_prefetched=0)


class RTCTransport:
    """An owned HTTP connection. Socket closure is not a server-abort acknowledgement."""
    def __init__(self, max_seconds=None):
        self.rid = 'gga-' + _rtc_uuid.uuid4().hex
        self.cancelled = _rtc_threading.Event()
        self.lock = _rtc_threading.Lock()
        self.connection = None
        self.response = None
        self.max_seconds = max_seconds
        self.server_abort_confirmed = False

    def cancel(self):
        self.cancelled.set()
        with self.lock:
            conn = self.connection
            response = self.response
        if conn is not None:
            sock = conn.sock or getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
            if sock is not None:
                with _rtc_contextlib.suppress(OSError):
                    sock.shutdown(_rtc_socket.SHUT_RDWR)
            conn.close()
        if response is not None:
            response.close()

    @_rtc_contextlib.contextmanager
    def open(self, req, timeout):
        if self.cancelled.is_set():
            raise RuntimeError('RTC request cancelled before HTTP')
        u = _rtc_parse.urlsplit(req.full_url)
        cls = _rtc_http.HTTPSConnection if u.scheme == 'https' else _rtc_http.HTTPConnection
        bound = min(timeout, self.max_seconds) if self.max_seconds else timeout
        conn = cls(u.hostname, u.port, timeout=bound)
        headers = dict(req.header_items())
        headers['X-Request-Id'] = self.rid  # tracing only; NOT assumed to be SGLang's internal rid
        headers['Connection'] = 'close'
        with self.lock:
            self.connection = conn
        try:
            if self.cancelled.is_set():
                raise RuntimeError('RTC request cancelled before connect')
            conn.request(req.get_method(), u.path + ('?' + u.query if u.query else ''), req.data, headers)
            # Do not park in getresponse() while the server is still generating.
            # Short readiness polling makes cancellation portable across socket stacks.
            deadline = _rtc_time.monotonic() + bound
            while True:
                if self.cancelled.is_set():
                    raise RuntimeError('RTC request cancelled before response')
                remaining = deadline - _rtc_time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('RTC response-header deadline')
                sock = conn.sock
                if sock is None:
                    raise RuntimeError('RTC connection closed')
                if _rtc_select.select([sock], [], [], min(.05, remaining))[0]:
                    break
            response = conn.getresponse()
            with self.lock:
                self.response = response
            if response.status >= 400:
                raise _rtc_error.HTTPError(req.full_url, response.status, response.reason,
                                          response.headers, response)
            yield response
        finally:
            conn.close()
            with self.lock:
                if self.connection is conn:
                    self.connection = None
                self.response = None


def rtc_urlopen(req, timeout):
    token = getattr(_RTC_LOCAL, 'token', None)
    if not RTC_PREFETCH or token is None:
        return urllib.request.urlopen(req, timeout=timeout)
    return token.open(req, timeout)


def rtc_owned_call(token, fn, *args):
    _RTC_LOCAL.token = token
    try:
        if token.cancelled.is_set():
            raise RuntimeError('RTC request cancelled before worker')
        return fn(*args)
    finally:
        _RTC_LOCAL.token = None


def rtc_program(obs):
    left = float(getattr(obs, 'program_left_s', 0) or 0)
    f = getattr(obs, 'frame', None)
    if f is None or left <= 0:
        return None
    fps = int((getattr(obs, 'info', {}) or {}).get('fps', 20))
    end = int(f) + round(left * fps)
    if end <= f:
        return None
    states = tuple((int(s['start_frame']), min(end, int(s['end_frame'])),
                    tuple(s['keys']), tuple(s['buttons']), s.get('x'), s.get('y'))
                   for s in (getattr(obs, 'program', ()) or ())
                   if s['end_frame'] > f and s['start_frame'] < end)
    return (end, states) if states else None


class RTCActor:
    """Exactly one worker and one request slot, retained until a cancelled worker exits."""
    def __init__(self, clock=_rtc_time.monotonic):
        self.pool = _RTCPool(max_workers=1, thread_name_prefix='gga-rtc-actor')
        self.pending = None
        self.epoch = 0
        self.sequence = 0
        self.clock = clock

    def invalidate(self):
        self.epoch += 1
        if self.pending is not None:
            self.pending['token'].cancel()
            self.pending['future'].cancel()
            ACTOR_DEADLINE_STATS['cancelled'] += 1
            # Future.cancel() cannot stop a running thread; never free its slot here.

    def submit(self, request, crop, frame, prefix=None):
        if self.pending is not None:
            ACTOR_DEADLINE_STATS['busy'] += 1
            return False
        self.sequence += 1
        token = RTCTransport(RTC_MAX_AGE_S)
        job = dict(sequence=self.sequence, epoch=self.epoch, issued=self.clock(),
                   crop=crop, frame=frame, prefix=prefix, token=token)
        job['future'] = self.pool.submit(rtc_owned_call, token, lambda: MANAGER.generate(*request()))
        self.pending = job
        ACTOR_DEADLINE_STATS['submitted'] += 1
        ACTOR_DEADLINE_STATS['prefetched'] += int(prefix is not None)
        return True

    def observe(self, obs, crop, changed=False):
        job = self.pending
        if job is None:
            return
        receipt = getattr(obs, 'last_action', None) or {}
        bad = (changed or crop != job['crop'] or receipt.get('ok') is False
               or bool(receipt.get('dropped')) or bool(receipt.get('notice'))
               or bool(receipt.get('replaced')))
        prefix = job['prefix']
        f = getattr(obs, 'frame', None)
        if prefix is not None and f is not None and f < prefix[0]:
            expected = (prefix[0], tuple(s for s in prefix[1] if s[1] > f))
            bad |= rtc_program(obs) != expected
        if self.clock() - job['issued'] > RTC_MAX_AGE_S:
            bad = True
        if bad and not job['token'].cancelled.is_set():
            self.invalidate()

    def poll(self, obs, crop):
        job = self.pending
        if job is None or not job['future'].done():
            return None
        # A completed reply stays queued until the committed input is fully consumed.
        if (float(getattr(obs, 'program_left_s', 0) or 0) > 0
                and not job['token'].cancelled.is_set()):
            return None
        self.pending = None
        if (job['epoch'] != self.epoch or crop != job['crop']
                or job['token'].cancelled.is_set() or self.clock()-job['issued'] > RTC_MAX_AGE_S):
            ACTOR_DEADLINE_STATS['stale'] += 1
            return None
        try:
            result = job['future'].result()
        except Exception:
            ACTOR_DEADLINE_STATS['errors'] += 1
            return None
        ACTOR_DEADLINE_STATS['applied'] += 1
        return result


def rtc_view(frame, fbox):
    """Immutable frame/crop snapshot; image work runs on the existing Actor worker."""
    im = frame.crop(fbox) if fbox else frame.copy()
    side = max(im.size)
    if side < UPSCALE_TO:
        k = min(3, -(-UPSCALE_TO // side))
        im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
    im.thumbnail((IMG_SIDE, IMG_SIDE))
    return grid_overlay(im) if GRID_OVERLAY else im


def rtc_request(agent, frame, info, el, refused, skey, prefix, obs_frame, tap=None):
    image, crop = frame.copy(), agent.fbox
    prompt = agent._act_prompt(info, el, refused, skey)
    if prefix is not None:
        rows = [dict(start_frame=max(0, a-obs_frame), end_frame=b-obs_frame,
                     keys=k, buttons=m, x=x, y=y) for a,b,k,m,x,y in prefix[1]]
        prompt += ('\nCommitted inputs (offset frames from this screenshot): '
                   + _rtc_json.dumps(rows, separators=(',', ':'))
                   + '\nThese inputs finish before your new commands. Predict that boundary state. '
                     'Return only the suffix; do not repeat or replace this prefix.')
    if tap is not None:
        prompt += ('\nA single short tap has just been issued after this screenshot: ' + tap
                   + '\nPredict the state after that tap. Return the next action only.')
    return lambda: (SYSTEM_ACT, [rtc_view(image, crop)], prompt, '', T('ACT_MAX_TOKENS'), 'line')


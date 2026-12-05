# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 3. Model backend: Qwen3.8-Flash-Next over SGLang's OpenAI-compatible API, plus a manager that waits for the server
#    and relaunches it if it dies.
import base64, contextlib, io, json, os, re, signal, threading, time, urllib.request
from PIL import Image


COACH_THINK = 2000   # tokens of coach reasoning per call (0: thinking off)
COACH_STATS = {'calls': 0, 'fallbacks': 0, 'think_chars': 0, 'seconds': 0.0}


CONVO_TRIM_AT = 44000   # tokens (prompt + reply of the coach's last call): past this the conversation is cut
CONVO_KEEP_PAIRS = 3    # ... back to its last exchanges (older images dropped, brief + journal up front)
COACH_STATS.update(prompt_tokens=0, cached_tokens=0, trims=0, errors=0, think_in_content=0)
CONVO_THINK_IN_CONTENT = False   # set if the server refuses reasoning_content in earlier assistant turns


class CoachConvo:
    """Accepted Coach exchanges; a network worker only owns a detached turn."""
    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0
        self._lock = threading.RLock()
        self._closed = False
        self._revision = 0

    def snapshot(self, *, for_wire=False):
        import copy
        with self._lock:
            history = copy.deepcopy(self.messages)
        return _coach_wire_history(history, for_wire)

    def begin(self):
        import copy
        with self._lock:
            if self._closed:
                raise RuntimeError('Coach conversation is closed')
            return CoachTurn(self, self._revision, copy.deepcopy(self.messages))

    def close(self):
        with self._lock:
            self._closed = True
            self._revision += 1

    def mark_error(self):
        with self._lock:
            if not self._closed:
                self.tokens = 10 ** 9

    def add(self, user, out, thought, size):
        a = {'role': 'assistant', 'content': out}
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\n' + thought + '\n</think>\n\n' + out
        elif thought:
            a['reasoning_content'] = thought
        with self._lock:
            if self._closed:
                return False
            self.messages += [user, a]
            self.turns += 1
            self.tokens = size
            self._revision += 1
            return True

    def owns(self, turn):
        with self._lock:
            return (isinstance(turn, CoachTurn) and turn.parent is self
                    and not self._closed and not turn.committed
                    and turn.revision == self._revision)

    def commit(self, turn, out):
        """Recheck ownership under the same short lock as the only live append."""
        with self._lock:
            if not self.owns(turn) or turn.exchange is None:
                return False
            user, text, thought, size = turn.exchange
            if text != out or not text:
                return False
            if not self.add(user, text, thought, size):
                return False
            turn.committed = True
            return True

    def commit_error(self, turn):
        with self._lock:
            if self.owns(turn) and turn.error:
                self.tokens = 10 ** 9
                return True
            return False


def _coach_wire_history(history, for_wire):
    if for_wire and CONVO_THINK_IN_CONTENT:
        for message in history:
            thought = message.pop('reasoning_content', None)
            if thought:
                message['content'] = '<think>\n' + thought + '\n</think>\n\n' + message['content']
    return history


class CoachTurn:
    """One immutable history snapshot plus one uncommitted worker result.

    The existing single-flight Future publishes the result. Its worker never
    mutates the parent conversation, including when a request fails late.
    """
    def __init__(self, parent, revision, history):
        self.parent, self.revision, self.history = parent, revision, history
        self.exchange, self.error, self.committed = None, False, False

    def snapshot(self, *, for_wire=False):
        import copy
        return _coach_wire_history(copy.deepcopy(self.history), for_wire)

    def mark_error(self):
        self.error = True

    def add(self, user, out, thought, size):
        import copy
        if self.exchange is not None or self.committed:
            return False
        self.exchange = (copy.deepcopy(user), out, thought, size)
        return True


class FlashNextBackend:
    """Qwen3.8-Flash-Next (125B MoE, 6B active) behind SGLang's OpenAI-compatible API; thinking off, greedy."""
    name = 'flashnext'
    # 6B active params + MTP drafting -> far faster replies than a dense 31B: more decisions, more planning
    timing = dict(ACT_SECONDS=0.25, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
                  ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)

    def __init__(self, url, model):
        self.url, self.model = url.rstrip('/'), model

    @staticmethod
    def _data_url(im):
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=90)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, convo=None):
        if mode == 'plan' and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new)
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        body = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': int(max_new),
            'chat_template_kwargs': {'enable_thinking': False},
            'skip_special_tokens': True,
        }
        if mode == 'line':
            body['stop'] = ['\n']
        if mode == 'plan' and COACH_THINK > 0:
            return self._think_plan(body, prefill, max_new)
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with rtc_urlopen(req, timeout=15 if mode == 'line' else 60) as r:   # a hung actor call must not freeze a game for a minute
            msg = json.loads(r.read())['choices'][0]['message']
        out = (msg.get('content') or msg.get('reasoning_content') or '').strip()
        out = re.sub(r'(?s)<think>.*?</think>', '', out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with rtc_urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())['choices'][0]

    def _think_plan(self, body, prefill, max_new):
        t0 = time.time()
        tb = dict(body, temperature=0.6, top_p=0.95, top_k=20, max_tokens=COACH_THINK + int(max_new),
                  chat_template_kwargs={'enable_thinking': True})
        ch = self._post(tb, 150)
        msg = ch.get('message') or {}
        out = re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip()
        thought = (msg.get('reasoning_content') or '').strip()
        COACH_STATS['calls'] += 1
        COACH_STATS['think_chars'] += len(thought)
        if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            last = fb['messages'][1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nNow reply in exactly the required format.')
            out = ((self._post(fb, 60).get('message') or {}).get('content') or '').strip()
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post_full(self, body, timeout):
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with rtc_urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d['choices'][0], d.get('usage') or {}

    def _converse(self, convo, system, images, text, prefill, max_new):
        """A stateful Coach call; its detached turn waits for main-thread admission."""
        t0 = time.time()
        history = convo.snapshot(for_wire=True)
        user = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}}
                                            for im in images] + [{'type': 'text', 'text': text}]}
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': system}] + history + [user],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': COACH_THINK + int(max_new),
                'skip_special_tokens': True,
                'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}}
        global CONVO_THINK_IN_CONTENT
        try:
            ch, usage = self._post_full(body, 150)
        except urllib.error.HTTPError as e:
            COACH_STATS['errors'] += 1
            if e.code in (400, 422) and not CONVO_THINK_IN_CONTENT and any('reasoning_content' in m for m in history):
                # the server refused the separate reasoning field: carry the reasoning inside the content
                CONVO_THINK_IN_CONTENT = True
                COACH_STATS['think_in_content'] = 1
                for m in history:
                    r = m.pop('reasoning_content', None)
                    if r:
                        m['content'] = '<think>\n' + r + '\n</think>\n\n' + m['content']
                body['messages'] = [{'role': 'system', 'content': system}] + history + [user]
                ch, usage = self._post_full(body, 150)
            else:
                convo.mark_error()  # a too-long conversation must not fail every call: trim before the next
                raise
        except Exception:
            COACH_STATS['errors'] += 1
            convo.mark_error()
            raise
        msg = ch.get('message') or {}
        out = re.sub(r'(?s)<think>.*?</think>', '', (msg.get('content') or '')).strip()
        thought = (msg.get('reasoning_content') or '').strip()
        COACH_STATS['calls'] += 1
        COACH_STATS['think_chars'] += len(thought)
        COACH_STATS['prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
        COACH_STATS['cached_tokens'] += int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
        if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            fb.update(temperature=0.0, top_p=1.0, top_k=1, max_tokens=int(max_new),
                      chat_template_kwargs={'enable_thinking': False, 'preserve_thinking': True})
            last = fb['messages'][-1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-3000:]
                            + '\n\nNow reply in exactly the required format.')
            ch2, usage2 = self._post_full(fb, 60)
            out = ((ch2.get('message') or {}).get('content') or '').strip()
            size = max(size, int(usage2.get('prompt_tokens') or 0) + int(usage2.get('completion_tokens') or 0))
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        convo.add(user, out, thought, size)
        return out

    def warmup(self):
        img = Image.new('RGB', (640, 360), (40, 40, 40))
        self.generate('Reply with one word.', [img], 'Say ok.', '', 4, 'line')


class BackendManager:
    """Waits for the SGLang server; relaunches it (once per crash, up to 2 times) if it dies mid-run."""

    def __init__(self):
        self.flash = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME)
        self.backend, self.state, self.errors, self.relaunches = None, 'starting', 0, 0
        self._last_poll = 0.0
        self.timing = FlashNextBackend.timing

    def _relaunch(self, why):
        print(f'SGLang problem: {why}')
        show_log_tail()
        if self.relaunches >= 2 or FLASH_ARGS is None:
            return
        self.relaunches += 1
        with contextlib.suppress(Exception):
            if FLASH_PROC is not None and FLASH_PROC.poll() is None:
                os.killpg(FLASH_PROC.pid, signal.SIGKILL)
                FLASH_PROC.wait(timeout=60)
        time.sleep(5)   # let the driver release GPU memory
        launch_flash()
        self.backend, self.state = None, 'starting'

    def ready(self):
        if self.state == 'ready':
            return True
        now = time.time()
        if now - self._last_poll < 3.0:
            return False
        self._last_poll = now
        if _flash_healthy(1.5):
            try:
                self.flash.warmup()
                self.backend, self.state, self.errors = self.flash, 'ready', 0
                print(f'Flash-Next ready at notebook {now - NOTEBOOK_START_TIME:.0f}s')
                return True
            except Exception as e:
                print('Flash-Next warm-up failed:', repr(e)[:200])
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
            self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
        return False

    def wait_until(self, deadline_s, poll=2.0):
        while time.time() - NOTEBOOK_START_TIME < deadline_s:
            if self.ready():
                return True
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and self.relaunches >= 2:
                raise RuntimeError('SGLang keeps exiting; see /kaggle/working/serve.log')
            time.sleep(poll)
        return self.ready()

    def generate(self, *args, **kwargs):
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not _flash_healthy(2.0):
                self.state, self.backend = 'starting', None
                if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
                    self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
            raise


if 'MANAGER' not in globals():
    MANAGER = BackendManager()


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
        """Wake a blocked socket reader; the worker alone closes its response.

        HTTPResponse.close can wait for a BufferedReader lock held by read().
        Calling it on the decision thread made a cancelled Coach block the Agent.
        shutdown wakes read without acquiring that buffered-reader lock.
        """
        self.cancelled.set()
        with self.lock:
            conn, response = self.connection, self.response
        if conn is not None:
            sock = conn.sock or getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
            if sock is not None:
                with _rtc_contextlib.suppress(OSError):
                    sock.shutdown(_rtc_socket.SHUT_RDWR)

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
        response = None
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
            if self.cancelled.is_set():
                raise RuntimeError('RTC request cancelled after response headers')
            if response.status >= 400:
                raise _rtc_error.HTTPError(req.full_url, response.status, response.reason,
                                          response.headers, response)
            yield response
        finally:
            if response is not None:
                with _rtc_contextlib.suppress(Exception):
                    response.close()  # the worker alone owns buffered-reader closure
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


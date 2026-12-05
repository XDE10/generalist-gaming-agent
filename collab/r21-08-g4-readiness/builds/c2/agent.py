# Independent R21 source export; no model-server startup code.
from pathlib import Path
import os, sys, time, hashlib, importlib.util
R21_ACCEPTANCE_ENV = {'GGA_RTC_PREFETCH': '1', 'GGA_RTC_OPEN_HOLD_FIX': '1', 'GGA_BORROWED_EYES_CTL': '1', 'GGA_EYES_R4': '1', 'GGA_DEFEAT_MODAL_HANDOFF': '0', 'GGA_CONTROLLER_AUDIT': '1'}
for _r21_key, _r21_value in R21_ACCEPTANCE_ENV.items():
    os.environ.setdefault(_r21_key, _r21_value)
_R21_MODULE_ROOT = Path(__file__).resolve().parent / 'agent_modules'
sys.path.insert(0, str(_R21_MODULE_ROOT))
for _name, _sha in {'o1_perception': 'b50ea8ea8a0c5ccf6c5262776e2da2dbb759c833865cc9b29aa4fbd087ed92b8', 'o1_actions': '39ecd6f9299fe16c2eb38aaff7eced0afcad4b0bacf7d69f0e822dab2acd5407', 'o1_pickers': '8438549052faf6f900db2229323dc4a47c27fbf71a41cfb7ed1f5437dda0080c', 'o1_agent': 'fe460c7b0346f99b6c1a19e744d635760bbb7365739d2e76f1a37fcffd34cb10'}.items():
    _expected = _R21_MODULE_ROOT / (_name + '.py')
    if hashlib.sha256(_expected.read_bytes()).hexdigest() != _sha:
        raise RuntimeError('R21 module bytes mismatch')
    _spec = importlib.util.find_spec(_name)
    if _spec is None or Path(_spec.origin).resolve() != _expected.resolve():
        raise RuntimeError('R21 module origin mismatch')
SERVED_MODEL_NAME = 'flashnext'
FLASH_URL = 'http://127.0.0.1:8001'
FLASH_PROC = FLASH_ARGS = FLASH_ENV = None
NOTEBOOK_START_TIME = time.time()
def _flash_healthy(timeout=2):
    import urllib.request
    try:
        with urllib.request.urlopen(FLASH_URL + '/health', timeout=timeout) as response:
            return response.status == 200
    except OSError:
        return False
def launch_flash():
    raise RuntimeError('Independent review export cannot launch or restart a model server')
def show_log_tail(*args, **kwargs):
    pass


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



# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# ======================================================================================================
# Generalist Gaming Agent — planner/actor harness around Qwen3.8-Flash-Next
#
# Problem notes
#  - Metric: per game, progress mapped to [0,1] between "do nothing" (0) and a human baseline (1), capped;
#    mean over 16 hidden games decides the rank. Rewards: never idling, escaping menus/game-over fast,
#    understanding unseen rules, and sustained input. Being stuck = 0.
#  - Real-time: 20 fps, decision point every 200 ms, the game never waits. A VLM answers in ~1 s, so
#    one-key-per-reply play wastes ~80% of game time. The `sequence` tool runs a timed input program
#    while the model thinks -> every reply is a 1-2 s program.
#  - Only pixels + a brief reach the agent for 28/32 games; score is read from the screen by the model.
#
# Design (chosen over: RL/decision model — no training signal for unseen games; one big JSON call per
#   step — too many tokens/slow; free chain-of-thought each step — 5-10 s latency kills real-time play)
#  0. MODEL: Qwen3.8-Flash-Next (125B MoE, 6B active, MTP drafting) on SGLang — the same serving stack as the
#     ARC-AGI-3 milestone-2 winner — behind MANAGER (local OpenAI-compatible API, greedy, thinking off).
#  1. ACTOR (every step, ~0.3 s): screenshot + brief + planner notes + input/effect log -> ONE line of a
#     compact command language (~15-25 tokens instead of ~50 JSON tokens), compiled to a `sequence`.
#  2. PLANNER (game start, every 20 s, on stagnation or scene change, ~2 s): 3 screenshots across the
#     last ~8 s + log -> SCREEN/SCORE/LEARNED/PLAN notes (persistent world model, as in the ARC-3
#     winners' harness) + an immediate action.
#  3. GUARDS: frame-diff feedback for every input, a soft no-op memory (screen hash + input that changed
#     nothing, adapted from the ARC-3 noop_repeat_guard), loop detection, refusal tracking with a
#     fallback to single-tool actions, and a deterministic scripted "unstick" cycle for frozen screens.
#  4. PERCEPTION (from GUI-grounding work): faint 0-999 axis grid on every screenshot (axis-grid scaffold).
#  4b. REFLECTION (Gemini-Plays-Pokemon critic, GameVerse failure reflection): the planner reviews the
#     input/effect log like a replay and records causes of lost lives / stalls in LEARNED.
#  4c. SPEED: 6B-active MoE + MTP speculative decoding, newline stop for the actor, no chat history
#     (constant prompt length), server warm-up before the first game.
#  5. DETERMINISM: greedy decoding, one request at a time, replies padded to fixed wall-time slots
#     (ACT_SECONDS / PLAN_SECONDS), all triggers depend on game time and pixels only, no threads.
# ======================================================================================================
import contextlib, dataclasses, io, re, time, hashlib
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

# ---- closed-loop controllers written by the coach (after AutoPILOT, Zhao et al. 2026) -----------------
# The actor answers every ~0.5 s, far too slow for shooters, dodging, steering or paddle games. The coach may
# write a small Python function `control(s)` that runs on every observation (every 0.2 s grid point) between
# model replies and plays from the pixels: find objects by colour or motion, aim, steer, dodge. It hands back
# to the actor on a frozen screen, a scene change (menu / game over), a refused input, an error, a slow call,
# 'DONE', or when the coach has not renewed it for CTL_MAX_S.
import ast as _ast
import builtins as _builtins
import collections as _collections
import math as _math
import random as _random
import re as _re
import sys as _sys
import time as _time

import numpy as _np
from PIL import Image as _Image

CTL_SIDE = 256          # long side (px) of the controller's view of the game area; coordinates are on the 0-999 grid
CTL_CELL = 4            # blobs: pixels within one 4 px cell of each other belong to one blob
CTL_TOL = 30            # default colour tolerance (largest |difference| over R, G, B)
CTL_MAX_S = 75.0        # a controller runs at most this long (game time) without the coach renewing it
CTL_MAX_ERR = 3         # consecutive failing calls before the controller is dropped
CTL_SLOW_S = 0.12       # a call taking longer than this is a failure
CTL_MAX_LINES = 20000   # lines of controller code one call may execute
CTL_RESEND_S = 1.0      # an unchanged command is re-sent after this long (open-ended holds last 1.6 s)
CTL_SRC_MAX = 3000      # longest controller source accepted (characters, without comment lines)
CTL_STILL = 8           # calls (0.2 s each) without a changed pixel in the game area before handing back
CTL_STILL_PX = 4        # fewer changed pixels (|diff| > CTL_TOL) than this between two calls = no change
CTL_TRACE = 50          # recent calls summarised for the coach (what each query found, what was sent)
CTL_STATIC_S = 5.0      # pixels unchanged this long are static (HUD text, labels, walls): blob.static
CTL_TRACK_R = 120       # largest move (0-999 grid) of one object between two observations that is still tracked
CTL_ME_N = 10           # unambiguous observations of an object before it can be called the player
CTL_ME_EV = 3           # ... over which the movement keys changed at least this many times
CTL_ME_R = 0.75         # correlation of its motion (relative to the scene) with the movement keys
CTL_SHIFT_MIN = 0.12    # phase-correlation peak below which the scene's shift is unknown (no evidence then)

_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'hasattr', 'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None
_BAD_NAMES = {'eval', 'exec', 'compile', 'open', 'input', 'globals', 'locals', 'vars', 'getattr', 'setattr',
              'delattr', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object', 'super', 'dir'}
_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.While, _ast.AsyncFunctionDef, _ast.Await, _ast.Yield,
              _ast.YieldFrom, _ast.Global, _ast.Nonlocal, _ast.ClassDef, _ast.With, _ast.AsyncWith, _ast.AsyncFor)
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}
_IMPORT_OK = _re.compile(r'^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$')
_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|ACT|CODE)\s*\**\s*:')
_CTL_FILE = '<controller>'


class Blob:
    """A connected patch of pixels; x, y = centre, w, h = size, x0..y1 = box, all on the 0-999 grid; n = pixels."""
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b                # mean colour
        self.static = static                            # unchanged for CTL_STATIC_S (HUD, text, walls)

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        return f'({self.x},{self.y} {self.w}x{self.h}{" static" if self.static else ""})'

    # controllers written for (x, y) tuples work too: p[0], p[1] (p[2], p[3] = w, h), x, y = p, p['x']
    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def ctl_view(frame, fbox=None):
    """Exact original max-contrast pixels, with uint8 arithmetic and a view.

    Row-major argmax first selects the first row attaining the block maximum,
    then the first maximum within that row. This preserves every tie exactly.
    """
    owned = getattr(frame, '_r21_decoded', False)
    cache = getattr(frame, '_r21_ctl_views', {}) if owned else {}
    cache_key = tuple(fbox) if fbox else None
    if cache_key in cache:
        return cache[cache_key]
    if fbox:
        # PIL rounds fractional crop endpoints and pads out-of-frame coordinates.
        # Production fbox is integral and in bounds; preserve generic PIL behavior.
        x0, y0, x1, y1 = fbox
        a = _frame_rgb(frame)
        if (all(type(v) is int for v in fbox) and 0 <= x0 <= x1 <= a.shape[1]
                and 0 <= y0 <= y1 <= a.shape[0]):
            a = a[y0:y1, x0:x1]
        else:
            a = _frame_rgb(frame.crop(fbox))
    else:
        a = _frame_rgb(frame)
    h, w, _ = a.shape
    k = max(1, -(-max(w, h) // CTL_SIDE))
    if k == 1:
        result = a.astype(_np.int16)
        if owned:
            result.flags.writeable = False
            cache[cache_key] = result
            frame._r21_ctl_views = cache
        return result
    H2, W2 = (h // k) * k, (w // k) * k
    a = a[:H2, :W2]
    sample = a[::2*k, ::2*k].reshape(-1, 3)
    q = sample.astype(_np.int16) >> 4
    code = (q[:,0] << 8) | (q[:,1] << 4) | q[:,2]
    if code.size == 0:
        _np.empty(0).argmax()
    mode = int(_np.bincount(code, minlength=4096).argmax())
    bg = sample[code == mode].mean(0).astype(_np.uint8)
    # One signed 2D channel temporary prevents uint8 wrap. The retained
    # difference image is uint8; no full-frame RGB int16 allocation exists.
    d = _np.abs(_np.subtract(a[...,0], bg[0], dtype=_np.int16)).astype(_np.uint8)
    for channel in (1, 2):
        delta = _np.abs(_np.subtract(a[...,channel], bg[channel], dtype=_np.int16))
        _np.maximum(d, delta, out=d, casting='unsafe')  # proven 0 <= delta <= 255
    b4 = d.reshape(H2 // k, k, W2 // k, k)
    # This is b4.max(3).argmax(1), factored into k contiguous ufunc passes.
    # NumPy's generic uint8 tiny-last-axis reduce was 8 ms on 1080p here.
    row_max = b4[:, :, :, 0].copy()
    for j in range(1, k):
        _np.maximum(row_max, b4[:, :, :, j], out=row_max)
    row = _np.arange(H2 // k)[:, None]
    col = _np.arange(W2 // k)[None, :]
    if k == 2:
        # Two-element first-argmax is a strict comparison. This avoids NumPy's
        # generic short-axis gather/reduce overhead without changing a tie.
        by = (row_max[:,1,:] > row_max[:,0,:]).astype(_np.intp)
        yy, xx0 = row*k + by, col*k
        bx = (d[yy,xx0+1] > d[yy,xx0]).astype(_np.intp)
    else:
        by = row_max.argmax(1)
        bx = b4[row, by, col, :].argmax(2)
    yy, xx = row*k + by, col*k + bx
    # A noncontiguous crop must retain its parent row stride. Contiguous full
    # frames use the much cheaper one-index take; both choose identical RGBs.
    if a.flags.c_contiguous:
        flat = (yy*W2 + xx).ravel()
        result = _np.take(a.reshape(-1,3),flat,axis=0).reshape(H2//k,W2//k,3).astype(_np.int16)
    else:
        result = a[yy,xx].astype(_np.int16)
    if owned:
        if len(cache) >= 4:
            cache = {}
        result.flags.writeable = False
        cache[cache_key] = result
        frame._r21_ctl_views = cache
    return result


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):
    yb, xb = _np.nonzero(mask)
    return _ctl_blob_pixels(yb, xb, mask.shape, limit, min_n, img, static)


def ctl_still(cur, prev):
    """True when (almost) no pixel of the game area changed between two controller views."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((_rgb_abs_max(cur, prev) > CTL_TOL).sum()) < CTL_STILL_PX


_DIRS = {'a': (-1, 0), 'arrowleft': (-1, 0), 'left': (-1, 0), 'd': (1, 0), 'arrowright': (1, 0), 'right': (1, 0),
         'w': (0, -1), 'arrowup': (0, -1), 'up': (0, -1), 's': (0, 1), 'arrowdown': (0, 1), 'down': (0, 1)}


def ctl_keys_dir(cmd):
    """Unit direction (x, y on the 0-999 grid, y down) of the movement keys in a command line, or None:
    'hold d+w+Mouse 500 500' -> (0.71, -0.71); opposite keys cancel; no movement keys -> None."""
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in _re.split(r'[\s;+,]+', str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = _math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a, b, tol=48):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray(v):
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


_WIN = {}


def ctl_scene_shift(prev, cur, static=None):
    """(dx, dy, strength): how far (px) the scene as a whole moved from prev to cur, i.e. the camera scrolling.
    Candidate shifts are the top peaks of a phase correlation (static pixels, the HUD, left out); the one kept is
    the shift that explains most of the change between the two views, and only if it explains most of it and a
    sizeable part of the view (a few sprites moving together do not make a scroll).
    (0, 0, 1.0) = the scene did not scroll; strength 0 = unknown (a flash, a fade, a new screen)."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = _np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    changed = _rgb_abs_max(cur, prev) > CTL_TOL
    c0 = int(_np.count_nonzero(changed & live))
    if c0 < max(20, 0.03 * area):                  # little changed: sprites moved, the scene did not scroll
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0       # a large unexplained change = unknown
    a, b = _gray(prev).astype(_np.float32), _gray(cur).astype(_np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), _np.hanning(w)).astype(_np.float32)
    F = _np.fft.rfft2((a - a.mean()) * win)
    G = _np.fft.rfft2((b - b.mean()) * win)
    R = G * _np.conj(F)
    R /= _np.abs(R) + 1e-9
    r = _np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0                                 # no shift is the default, not a candidate
    best = None
    for i in _np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int(((_rgb_abs_max(c, prev[ys0, xs0]) > CTL_TOL) & m).sum())
        cz = int(_np.count_nonzero(changed[ys, xs] & m))
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h):
    """How many times the held keys changed over a track's history."""
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h):
    """How many key changes the track answered by moving along the new keys (in that observation or the next):
    a correlation can rest on one lucky sample, this counts separate answers."""
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        # a move along the new keys: at least 3 units their way, and more their way than across them (terrain
        # whose outline shifts as it scrolls in can wobble the keys' way by chance while it mostly moves across)
        if any(h[j][2] * ux + h[j][3] * uy >= max(3.0, abs(h[j][2] * uy - h[j][3] * ux))
               for j in (i, i + 1) if j < len(h) and (h[j][0], h[j][1]) == (ux, uy)):
            n += 1
    return n


def _sprite(b):
    """Shaped like a sprite: bars and lines are not, nor are chunks of ground or sky."""
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h):
    """Most of a track's own moves were made by distant objects too: it is part of the world."""
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


class CtlTracker:
    """Follows the objects of the game area from observation to observation (whoever plays, actor or controller)
    and finds the player: the object whose motion follows the movement keys, i.e. changes when they change (it
    stops, turns, starts with them). Motion is measured relative to the scene, whose own shift (the camera
    scrolling) is found by phase correlation, so scrolling ground does not count as moving; objects that drift, fly
    in formation or fall like rain move the same whatever the keys do and are not taken for the player. The keys
    must have changed CTL_ME_EV times while the object was followed (chance agreement over fewer changes is
    common), else me() is None. When the scene scrolls against the keys the camera follows the player, who then
    keeps its place on screen like the HUD and parallax layers do: me() is None and describe() says so.
    Pixels unchanged for CTL_STATIC_S are static (HUD text, labels, walls).
    Objects = blobs of each colour (8 levels per channel) that is neither the background nor a large area."""

    def __init__(self):
        self.prior = None                          # (rgb, pixels) of the last player, kept across scene changes
        self.reset()

    def reset(self):
        self.view = self.prev = None
        self.changed_t = None
        self.tracks = []
        self.t = 0.0
        self.moves = 0                             # observations with movement keys held since the reset
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)               # scene shift of the last observation (grid units) and strength
        self.ghist = _collections.deque(maxlen=40)  # (keys, -scene shift) samples: does the camera follow?
        self.follow = False
        self.follow_known = False                  # enough key changes seen to tell whether the camera follows
        self.me_ref = None                         # the player's track, kept while it lives
        self._me = (None, None)                    # (t, me_track() result) cache

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        """view: ctl_view() of this observation; cmd: the command line whose inputs were held during the interval
        that just ended (None when none or expired); scene_change: drop the tracks (the prior colour stays)."""
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = _np.full(view.shape[:2], self.t, _np.float32)
        elif self.prev is not None:
            self.changed_t[_rgb_abs_max(view, self.prev) > CTL_TOL] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)   # (for recordings)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                # (hysteresis: once the camera is seen to follow, a few quiet observations do not undo it)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(self._objects(view), u)
        self.u_prev = u

    def _objects(self, view):
        """Original component/order semantics, with vectorized final Blob fields."""
        cached = getattr(self, '_r21_object_geometry', None)
        if cached is not None and cached[0].shape == view.shape and _np.array_equal(cached[0], view):
            return _ctl_geometry_objects(self, cached)
        h, w, _ = view.shape
        q = (view >> 5).astype(_np.int16)
        code = ((q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]).ravel()
        counts = _np.bincount(code, minlength=512)
        total = float(h*w)
        order = [int(c) for c in _np.argsort(-counts, kind='stable')[:24]
                 if 3 <= counts[c] <= .2*total]
        if not order:
            self._r21_object_geometry = None
            return []
        grouped = _np.argsort(code, kind='stable')
        ends = _np.cumsum(counts)
        sizes = counts[order]
        flat = _np.concatenate([grouped[ends[c]-counts[c]:ends[c]] for c in order])
        yb, xb = _np.divmod(flat, w)
        colour = _np.repeat(_np.arange(len(order)), sizes)
        C = CTL_CELL
        cm = _np.zeros((len(order), -(-h//C), -(-w//C)), dtype=bool)
        cy, cx = yb//C, xb//C
        cm[colour, cy, cx] = True
        lab, size = _ctl_all_colour_components(cm)
        lb = lab[colour, cy, cx]
        cnt = _np.bincount(lb, minlength=size+1)
        sx = _np.bincount(lb, weights=xb, minlength=size+1)
        sy = _np.bincount(lb, weights=yb, minlength=size+1)
        x0, y0 = _np.full(size+1, w), _np.full(size+1, h)
        x1, y1 = _np.zeros(size+1, int), _np.zeros(size+1, int)
        _np.minimum.at(x0, lb, xb); _np.minimum.at(y0, lb, yb)
        _np.maximum.at(x1, lb, xb); _np.maximum.at(y1, lb, yb)
        pixels = view[yb, xb]
        rgb = [_np.bincount(lb, weights=pixels[:, j], minlength=size+1) for j in range(3)]
        static = self.static_mask()
        stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=size+1)
               if static is not None else None)
        gx, gy = 1000./w, 1000./h
        bw = _np.maximum(1, ((x1-x0+1)*gx).astype(_np.intp))
        bh = _np.maximum(1, ((y1-y0+1)*gy).astype(_np.intp))
        eligible = (cnt <= .04*total) & (bw <= 300) & (bh <= 300)
        selected = []
        label_base = 1
        for c in range(len(order)):
            label_limit = int(lab[c].max()) + 1
            components = _np.flatnonzero(cnt[label_base:label_limit]) + label_base
            label_base = label_limit
            components = components[cnt[components] >= 2]
            rank = _np.argsort(-cnt[components], kind='stable')
            chosen = components[rank[:12]]
            top_counts = cnt[components[rank[:13]]]
            if len(top_counts) > 1 and (top_counts[1:] == top_counts[:-1]).any():
                ys, xs = _np.nonzero(cm[c])
                seeds = _np.asarray(list(set(zip(ys.tolist(), xs.tolist()))), dtype=_np.intp)
                seen = lab[c, seeds[:, 0], seeds[:, 1]]
                first = _np.full(size+1, seen.size, dtype=_np.int32)
                _np.minimum.at(first, seen, _np.arange(seen.size, dtype=_np.int32))
                chosen = components[_np.lexsort((first[components], -cnt[components]))][:12]
            selected.extend(chosen[eligible[chosen]].tolist())
            if len(selected) >= 80:
                break
        ix = _np.asarray(selected, dtype=_np.intp)
        n = cnt[ix]
        if view.dtype.itemsize < _np.dtype(_np.intp).itemsize:
            fields = _np.column_stack([
                ((sx[ix]/n+.5)*gx).astype(_np.intp), ((sy[ix]/n+.5)*gy).astype(_np.intp),
                bw[ix], bh[ix], n, (x0[ix]*gx).astype(_np.intp), (y0[ix]*gy).astype(_np.intp),
                ((x1[ix]+1)*gx).astype(_np.intp)-1, ((y1[ix]+1)*gy).astype(_np.intp)-1,
                *[(value[ix]/n).astype(_np.intp) for value in rgb]]).tolist()
        else:
            # The original unbounded Python ints also support large integer RGB
            # arrays whose quantization wraps into otherwise valid colour buckets.
            fields = [(int((sx[i]/count+.5)*gx), int((sy[i]/count+.5)*gy),
                       int(bw[i]), int(bh[i]), count, int(x0[i]*gx), int(y0[i]*gy),
                       int((x1[i]+1)*gx)-1, int((y1[i]+1)*gy)-1,
                       *(int(value[i]/count) for value in rgb))
                      for i in selected for count in (int(cnt[i]),)]
        geometry = tuple((i, tuple(values)) for i, values in zip(selected, fields))
        out = [Blob(*values, static=bool(stc is not None and stc[i] >= .9*values[4]))
               for i, values in geometry]
        self._r21_object_geometry = (view.copy(), geometry, yb, xb, lb, size)
        return out

    def _match(self, objs, u):
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        if objs and self.tracks:
            # Form a conservative pairwise distance lower-bound matrix. Its
            # Chebyshev distance never exceeds hypot, so rejection cannot lose a
            # boundary match through a NumPy/libm rounding difference. Scalar hypot
            # retains all original distances, greedy ties and ambiguity checks.
            xy = _np.asarray([(b.x,b.y) for b in objs], dtype=_np.float64)
            old = _np.asarray([(tr['x'],tr['y']) for tr in self.tracks], dtype=_np.float64)
            dx, dy = xy[None,:,0] - old[:,None,0], xy[None,:,1] - old[:,None,1]
            distance = _np.maximum(_np.abs(dx), _np.abs(dy))
            if known_shift:
                _np.minimum(distance, _np.maximum(_np.abs(dx-gx),_np.abs(dy-gy)), out=distance)
            sizes = _np.asarray([b.n for b in objs], dtype=_np.float64)
            old_sizes = _np.asarray([max(1,tr['n']) for tr in self.tracks], dtype=_np.float64)
            ratio = sizes[None,:] / old_sizes[:,None]
            colours = _np.asarray([b.rgb for b in objs], dtype=_np.int16)
            old_colours = _np.asarray([tr['rgb'] for tr in self.tracks], dtype=_np.int16)
            eligible = ((ratio >= .5) & (ratio <= 2.)
                        & (_rgb_abs_max(colours[None,:,:],old_colours[:,None,:]) <= 48)
                        & (distance <= CTL_TRACK_R))
            rows, cols = _np.nonzero(eligible)
            for i0, j0 in zip(rows, cols):
                i, j = int(i0), int(j0)
                tr, b = self.tracks[i], objs[j]
                d = _math.hypot(b.x-tr['x'], b.y-tr['y'])
                if known_shift:
                    d = min(d, _math.hypot(b.x-tr['x']-gx, b.y-tr['y']-gy))
                if d <= CTL_TRACK_R:
                    cand.setdefault(i, []).append((d,j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            # a look-alike nearly as close (textures, formations): the match may be wrong, so it is no evidence
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))
        # this observation's raw moves: a move that objects far away made too is the world's (a scroll too faint
        # to measure, e.g. a dark scene, or a formation), not one object's own
        mv = [(b.x, b.y, b.x - tr['x'], b.y - tr['y'], max(b.w, b.h)) for tr, b, amb in matched if not b.static]
        mv = _np.array(mv, _np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr['x'], b.y - tr['y']
                rx, ry = dx - gx, dy - gy          # its own move, the scene's taken out
                shared = False
                m = _math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > _np.maximum(120.0, 0.75 * (mv[:, 4] + max(b.w, b.h)))
                    same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr['hist'].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr['mt'] = t                   # last time it moved along the keys
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append({'x': b.x, 'y': b.y, 'n': b.n, 'rgb': b.rgb, 'blob': b, 'seen': t, 'known': known,
                                'hist': _collections.deque(maxlen=24), 'mt': -1e9})
        self.tracks = [tr for tr in self.tracks if t - tr['seen'] <= 1.0][-150:]

    @staticmethod
    def _fit(h):
        """(correlation, gain) of a track's moves with the held keys over its history, best of lag 0 and lag 1
        (the keys of this interval or of the one before); keys that never changed give (0, 0)."""
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / _math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self):
        """The player's track (its 'blob' is in this observation), or None."""
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            # (while the scene scrolls and it is not yet clear whether the camera follows the player, wait)
            # when the camera follows the player, everything fixed on screen (HUD, sky, parallax layers, the
            # player) moves against the scene alike, so the player cannot be told apart by its motion: None
            cands = []
            for tr in self.tracks:
                h, kn, b = tr['hist'], tr['known'], tr['blob']
                tr['r'] = 0.0
                if (tr['seen'] != self.t or b.static or len(h) < (4 if kn else CTL_ME_N)
                        or _key_events(h) < (1 if kn else CTL_ME_EV) or _responses(h) < (1 if kn else 2)
                        or not _sprite(b) or _worldly(h)):
                    continue
                r, gain = self._fit(h)
                tr['r'] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr['r'])
                # fragments of one sprite move together: the largest qualifying one close by stands for it
                near = [tr for tr in cands if _math.hypot(tr['x'] - best['x'], tr['y'] - best['y']) < 60]
                best = max(near, key=lambda tr: tr['n'])
                self.prior = (best['rgb'], best['n'])
            else:
                # the player found before keeps the role while its track lives (missed matches up to 0.6 s: a
                # sprite flickers or touches its own shots) and its moves do not go against the keys, also when
                # no movement keys are held for a while; its blob is then where it was last seen
                last = self.me_ref
                if (last is not None and self.t - last['seen'] <= 0.6 and not last['blob'].static
                        and _sprite(last['blob']) and not _worldly(last['hist'])
                        and any(tr is last for tr in self.tracks)):
                    h = last['hist']
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self):
        """The player's blob in this observation, or None."""
        tr = self.me_track()
        return tr['blob'] if tr is not None else None

    def describe(self):
        """One line for the coach about the player."""
        tr = self.me_track()
        if tr is not None:
            b = tr['blob']
            return (f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                    f'rgb({b.r},{b.g},{b.b}) = s.me()')
        if self.moves < 8:
            return '  player: not identified yet (s.me() is None until movement keys have moved it)'
        if self.follow:
            return ('  player: the scene scrolls against your movement keys, so the camera follows the player, who '
                    'keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)')
        return '  player: no object followed the movement keys (s.me() is None; find it by colour)'


def ctl_palette(cur, prev=None, k=9, tracker=None):
    """Text for the coach: the main colours of the game area with their largest blobs (static ones marked), what
    moved, and (with a tracker) which object is the player."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind='stable'):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f'  background ({r},{g},{b}) {share:.0%}')
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue                                  # too close to the background to find by colour
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f' (+{len(bl) - 6} more)' if len(bl) > 6 else ''
        lines.append(f'  ({r},{g},{b}) {100 * share:.1f}%: ' + ' '.join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(_np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        lines.append('  moving now: ' + (' '.join(map(repr, mv)) if mv else 'nothing'))
    if tracker is not None:
        lines.append(tracker.describe())
    return '\n'.join(lines)


class _Budget(Exception):
    pass


def _limited(fn, args, max_lines=CTL_MAX_LINES):
    """Run fn(*args), counting only lines of controller code; too many raises _Budget inside it."""
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != _CTL_FILE:
            return None                               # helpers (s.find ...) run untraced
        if event == 'line':
            left[0] -= 1
            if left[0] < 0:
                raise _Budget('too many steps (a loop that does not end?)')
        return tracer
    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_source(text):
    """The controller code in a coach reply (the part after 'CODE:'), without fences or trailing prose."""
    t = text.strip()
    if '```' in t:
        parts = t.split('```')
        if len(parts) >= 2:
            t = parts[1]
            if t.lower().startswith('python'):
                t = t[6:]
    lines = [l.rstrip() for l in t.splitlines()]
    start = next((i for i, l in enumerate(lines) if l.lstrip().startswith('def control')), None)
    if start is None:
        return ''
    while start > 0 and _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|#)', lines[start - 1]):
        start -= 1                                    # constants / comments written right above the function
    end = next((i for i in range(start + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead:] for l in body]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):             # drop prose written after the code until it parses
        src = '\n'.join(body[:len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return '\n'.join(body)


_CTL_MATH_CALLS = {'sqrt', 'hypot', 'sin', 'cos', 'tan', 'atan', 'atan2', 'asin', 'acos',
                   'fabs', 'floor', 'ceil', 'trunc', 'copysign', 'isfinite', 'isinf', 'isnan',
                   'degrees', 'radians', 'fmod', 'remainder', 'log', 'log2', 'log10', 'exp'}
_CTL_RANDOM_CALLS = {'random', 'uniform', 'randint', 'randrange', 'choice'}
_CTL_STATE_CALLS = {'find', 'moving', 'me', 'dist', 'nearest', 'pixel', 'grid_explore_step',
                    'step_macro', 'request_handoff', 'pair_interact_cycle', 'work_and_shop_cycle'}
_CTL_CONTAINER_CALLS = {'get', 'setdefault', 'update', 'pop', 'append', 'extend', 'clear',
                        'count', 'index', 'keys', 'values', 'items', 'copy', 'sort', 'reverse',
                        'join', 'startswith', 'endswith', 'strip', 'split', 'lower', 'upper', 'add', 'discard'}
_BAD_NAMES.update({'pow', 'format'})
for _ctl_removed in ('pow', 'format'):
    _SAFE_BUILTINS.pop(_ctl_removed, None)


def _ctl_call_error(tree):
    helpers = {n.name for n in tree.body if isinstance(n, _ast.FunctionDef)}
    callable_names = set(_SAFE_BUILTINS) | _CTL_MATH_CALLS | helpers
    protected = callable_names | {'math', 'random'}
    fields = {'mem', 't', 'n', 'last', 'W', 'H', 'seen', 'shift', 'ui_buttons',
              'unblocked_dirs', 'x', 'y', 'w', 'h', 'x0', 'y0', 'x1', 'y1',
              'r', 'g', 'b', 'rgb', 'static'}
    value_attributes = fields | _CTL_CONTAINER_CALLS | _CTL_STATE_CALLS
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Try, _ast.TryStar, _ast.Raise)):
            return 'exception handlers and raises are not in the controller subset'
        if isinstance(node, _ast.FunctionDef):
            if node.decorator_list or node.returns is not None:
                return 'decorators and annotations are not in the controller subset'
            if node.name in set(_SAFE_BUILTINS) | _CTL_MATH_CALLS | {'math', 'random'}:
                return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.arg):
            if node.annotation is not None:
                return 'decorators and annotations are not in the controller subset'
            if node.arg in protected:
                return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.AnnAssign):
            return 'annotations are not in the controller subset'
        if isinstance(node, _ast.Name) and isinstance(node.ctx, (_ast.Store, _ast.Del)) and node.id in protected:
            return 'protected call targets cannot be rebound'
        if isinstance(node, _ast.Attribute):
            if isinstance(node.ctx, (_ast.Store, _ast.Del)):
                return 'controller attributes are read-only; write s.mem entries instead'
            # Check attributes in every context, including function values passed
            # to map/filter or assigned to an otherwise allowlisted call name.
            if isinstance(node.value, _ast.Name) and node.value.id == 'math':
                ok = node.attr in _CTL_MATH_CALLS | {'pi', 'e', 'tau', 'inf', 'nan'}
            elif isinstance(node.value, _ast.Name) and node.value.id == 'random':
                ok = node.attr in _CTL_RANDOM_CALLS
            else:
                ok = node.attr in value_attributes
            if not ok:
                return 'attribute value is not allowed'
        if isinstance(node, _ast.BinOp) and isinstance(node.op, _ast.Pow):
            return 'unbounded exponentiation is not in the controller subset'
        if not isinstance(node, _ast.Call):
            continue
        f = node.func
        if isinstance(f, _ast.Name):
            if f.id not in callable_names:
                return 'call target is not allowed'
        elif isinstance(f, _ast.Attribute):
            if isinstance(f.value, _ast.Name) and f.value.id == 'math':
                ok = f.attr in _CTL_MATH_CALLS
            elif isinstance(f.value, _ast.Name) and f.value.id == 'random':
                ok = f.attr in _CTL_RANDOM_CALLS
            elif isinstance(f.value, _ast.Name) and f.value.id == 's':
                ok = f.attr in _CTL_STATE_CALLS
            else:
                ok = f.attr in _CTL_CONTAINER_CALLS
            if not ok:
                return 'method call is not allowed'
        else:
            return 'indirect callable expressions are not allowed'
    return ''

def ctl_compile(src):
    """(control function, '') or (None, reason). Static checks, then exec with a small set of builtins."""
    if not src or 'def control' not in src:
        return None, 'no def control(s)'
    src = '\n'.join(l for l in src.splitlines() if not _IMPORT_OK.match(l) and not l.lstrip().startswith('#'))
    if len(src) > CTL_SRC_MAX:                         # (comment lines do not count: they are dropped)
        return None, f'too long ({len(src)} characters)'
    try:
        tree = _ast.parse(src)
    except SyntaxError as e:
        return None, f'syntax error line {e.lineno}: {e.msg}'
    for node in _ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            return None, f'{type(node).__name__} is not allowed'
        if isinstance(node, _ast.Attribute) and node.attr.startswith('_'):
            return None, f'attribute {node.attr} is not allowed'
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            return None, f'{node.id} is not allowed'
    call_error = _ctl_call_error(tree)
    if call_error:
        return None, call_error
    g = {k: v for k, v in _MATH_NAMES.items() if k in _CTL_MATH_CALLS or k in ('pi', 'e', 'tau', 'inf', 'nan')}
    g.update({'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random})
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, type(e).__name__
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    return fn, ''


class Controller:
    """A compiled controller and its run state."""

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.mem, self.n, self.errors, self.still = {}, 0, 0, 0
        self.last, self.last_t, self.err, self.on, self.stopped = '', -1e9, '', True, ''
        self.trace = _collections.deque(maxlen=CTL_TRACE)   # (command or '(error)', {query: blobs found})
        self.last_seen = {}

    def call(self, cur, prev, el, tracker=None):
        """(command line, '') or (None, failure). An empty command line means: keep the current input."""
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker)
        t0 = _time.perf_counter()
        why = ''
        try:
            out = _limited(self.fn, (s,))
        except BaseException as e:
            out, why = None, type(e).__name__
        dt = _time.perf_counter() - t0
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f'call took {dt * 1000:.0f} ms'
        if not why and out is not None and not isinstance(out, str):
            why = f'returned {type(out).__name__}, not a command line'
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(('(error)', {q: len(b) for q, b in s.seen.items()}))
            return None, why
        self.errors = 0
        out = (out or '').strip()
        line = out.splitlines()[0].strip() if out else ''
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ''

    def status(self, el):
        """For the coach: running / paused, what each query found in the recent calls, what was sent."""
        if self.on:
            head = f'running for {el - self.t0:.0f} s ({self.n} calls)'
        else:
            head = f'paused ({self.stopped}) after {self.n} calls; CODE: keep resumes it'
        out = [head]
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (f's.find({q[1]}, tol={q[2]})' if q[0] == 'find' else 's.me()' if q[0] == 'me' else
                        f's.moving(tol={q[1]})')
                last = self.last_seen.get(q)
                shown = (' '.join(f'{b!r} rgb({b.r},{b.g},{b.b})' for b in last[:4]) + (f' +{len(last) - 4}' if len(last) > 4 else '')
                         if last else 'nothing')
                out.append(f'  {name}: found something in {hits[q]} of the last {total[q]} calls; last call: {shown}')
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(f'  commands (last {len(self.trace)} calls): '
                       + ', '.join(f'{(c or "(keep)")[:60]} x{k}' for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f'  last error: {self.err}')
        return '\n'.join(out)


CTL_PLAN_EVERY_S = 6.0   # coach period while a controller plays
PROBE_OPEN_S = 15.0     # start-step candidates play freely this long into a game
MENU_SCREEN_RE = re.compile(r'title|main menu|start menu|pause menu|game menu|menu screen|on the menu|'
                            r'start screen|splash|press (any key|a key|space|enter|start)|'
                            r'click (to |on )?(start|play|begin|continue)|tap to (start|play)|'
                            r'play button|start button|game ?over|you (died|lose|lost)|try again|retry|'
                            r'continue\?|paused|level (complete|cleared|select)|stage clear|victory|'
                            r'you win|dialog|pop-?up|modal|enter (your )?name|loading', re.I)


def coach_reads_menu(notes):
    """The coach's latest SCREEN line names a screen that waits for a start / continue input."""
    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')
    return bool(MENU_SCREEN_RE.search(screen))


CTL_COACH = "\nFast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): your replies come every few seconds and the player's every half second, too slow to react. There, write CODE: a Python controller that runs every 0.2 s between replies and plays from the pixels. control(s) returns one line of commands (as above, 0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state every call, keys, pointer and fire together (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).\n  s.me() -> the player once its motion has followed your movement keys (COLOURS says so); None while unsure (often): then find it by colour\n  s.find((r, g, b), tol=30) -> blobs of that colour, largest first; blob.x, blob.y = centre, blob.w, blob.h = size, blob.n = pixels, blob.rgb = mean colour, blob.static = unchanged for 5 s (HUD text, labels, walls)\n  s.moving() -> blobs that changed since the last call;  s.nearest(blobs, x, y) -> the closest blob or None\n  s.dist(a, b) -> distance of blobs or (x, y) points;  s.mem -> dict kept between calls;  s.t -> seconds running;  math, random\nUse s.me() when COLOURS names the player, else its colour; if you cannot find it, fire or keep still rather than hold one direction (that pins it in a corner). Skip static blobs when looking for enemies or targets. Take colours from COLOURS (approximate: tol 30-60). No imports, no while loops, no comments; keep it short. CONTROLLER shows what each s.find / s.moving found in the recent calls and the commands sent: fix a colour that finds nothing or the wrong objects. Example (aim at the nearest red enemy and fire, keep a distance):\ndef control(s):\n    p = s.me() or s.nearest(s.find((240, 240, 240)), 500, 500)\n    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static]\n    if not p or not foes:\n        return 'hold Mouse 500 500'\n    f = s.nearest(foes, p.x, p.y)\n    away = 'a' if f.x > p.x else 'd'\n    return f'hold {away}+Mouse {f.x} {f.y}'\nPaddle / catcher / steering: move toward the target's x (or the track's centre): 'hold ArrowLeft' when it is left of you, 'hold ArrowRight' when right, '' when close.\nCODE: keep keeps the running controller (and resumes it after a pause), CODE: none stops it. Menus, puzzles that need thought, idle / clicker and management games: CODE: none (2048-like merge puzzles are the exception: a controller cycling the keys plays them fast).\n"

# ---- timing / budget knobs ---------------------------------------------------------------------------
# reply timing and token limits live with the backend (MANAGER.timing)
def T(key):
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = 1024          # screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
GRID_OVERLAY = True      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold)

COMMANDS = '''Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (integer N from 1 to 20, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there.'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else.'''

SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

Tactics by kind of game (the score is the best value reached in the 10 minutes: after a game over start again at once and try to beat it):
- Clicker / idle / incremental / tycoon / management: click the main resource button fast (clicks), buy every upgrade, producer or better job as soon as it is affordable, look through every tab and panel for new actions; never press reset, restart, new game or prestige.
- Tower defence: build towers on free tiles right beside the path (near its start and at bends), upgrade the best ones with spare money, and call the next wave early (Send Next / Next Wave / Start Wave) whenever your towers stand: the wave reached is usually the score.
- Merge / slide puzzles (2048-like): move fast with a corner strategy: alternate two directions (e.g. Down and Left), use a third when nothing moves, the fourth only when forced; a controller cycling these keys plays it well.
- Platformer / runner: move toward the goal (usually right or up), jump over gaps, hazards and enemies, collect items; in endless runners jump or duck as each obstacle comes close.
- Shooter / arena / space: keep firing at the nearest enemy, keep moving but stay away from walls and corners, dodge bullets, pick up power-ups.
- Racing / driving: hold accelerate and follow the road. In top-down racers Left/Right usually ROTATE the car instead of moving it sideways: steer by the angle between the car's heading and the road ahead; when stuck off the road, reverse briefly, then turn toward it.
- Puzzle / board / logic / grid movement: work out the rule, make deliberate moves that make progress, never repeat moves that did nothing, restart or skip a level you cannot solve; one tap = one move (tap KEY N), holding a key moves once.
- Card games (solitaire): move aces and low cards to the foundations first, uncover face-down cards, build down in alternating colours, draw from the stock when nothing else moves.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / golf: aim with care and adjust direction and power from what the last shot did. Rhythm: press each lane's key as its note reaches the line.
- Tutorials and dialogs: read the text and do exactly what it says ("Press SPACE to continue", "Press W several times"); the game often waits until you do.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not. Ignore the magenta grid lines, they are not part of the game.

This is one conversation for the whole game: your earlier replies and your reasoning are above, and each new message shows what happened since. Build on what you established; change it where the new screenshots contradict it.

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
ACT: one line of commands to run now'''
SYSTEM_PLAN = (SYSTEM_PLAN.replace('\nReply in exactly this format', CTL_COACH + '\nReply in exactly this format')
               + '\nCODE: none, keep, or a controller in a ```python block (fast real-time games only)')

# ---- key normalisation -------------------------------------------------------------------------------
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'lshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'alt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'type', 'skip', 'noop'}


def _pick_line(text):
    text = text.replace('`', ' ').replace('*', ' ')
    m = re.search(r'ACT\s*:\s*([^\n]*)', text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ''


def parse_program(text):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        toks = re.sub(r'[,()=]', ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ('click', 'lclick') and len(nums) == len(args) == 2 and all(v.is_integer() and 0 <= v <= 999 for v in nums):
                ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
            elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
            elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
                ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
            elif verb == 'clicks':
                if len(args) not in (2, 3) or len(nums) != len(args):
                    continue
                n = nums[2] if len(nums) == 3 else 10
                if (any(not v.is_integer() or not 0 <= v <= 999 for v in nums[:2])
                        or not float(n).is_integer() or not 1 <= n <= 20):
                    continue
                ops.append({'op': 'clicks', 'xy': xy(), 'n': int(n)})
            elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
            elif verb in ('drag', 'swipe') and len(nums) == len(args) == 4 and all(v.is_integer() and 0 <= v <= 999 for v in nums):
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
            elif verb in ('tap', 'press', 'key') and words:
                keys = [norm_key(k) for w in words for k in w.split('+')]
                keys = [k for k in keys if k]
                n = _clamp(int(nums[0]), 1, 20) if nums else 1
                if len(keys) == 1:
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ('hold', 'keys'):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
                            if nk and nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                                'ms': None if ms is None else _clamp(ms, 0, 3000)})
            elif verb in ('wait', 'sleep', 'idle'):
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb in ('skip', 'noop'):
                ops.append({'op': 'wait', 'ms': 300})
        except (ValueError, IndexError, OverflowError, TypeError):
            continue
        if len(ops) >= 12:
            break
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + (['Mouse'] if 'left' in o['buttons'] else []))
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
    return '; '.join(out)


# ---- tool schemas (read at runtime, so compiled actions respect the harness' bounds) -----------------
def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


# ---- compile ops -> Action -----------------------------------------------------------------------------
class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)      # the 0-999 grid covers this box (the game area the model sees)
        self.px, self.py = pointer if pointer else (W // 2, H // 2)
        self.committed_ms = 0
        self.open_tail_ms = 0

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        return (int(round(x0 + xy[0] * (x1 - x0 - 1) / 999)), int(round(y0 + xy[1] * (y1 - y0 - 1) / 999)))

    def single(self, o):
        """One op as a plain tool, when that is enough (fewer moving parts, never refused for length)."""
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        return None

    def sequence(self, ops):
        steps, total, open_ms = [], 0, 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                add([], [], 20, self.pix(o['xy'])); add([], [o['b']], 50); add([], [], 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                prior_count = len(steps)
                add(o["keys"], o["buttons"], ms, self.pix(o["xy"]) if o["xy"] else None)
                if last and o["ms"] is None and len(steps) > prior_count:
                    open_ms = steps[-1]["duration_ms"]
            elif k == 'wait':
                add([], [], o['ms'])
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})  # release all
        self.committed_ms = max(0, total - open_ms)
        self.open_tail_ms = open_ms
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        """Without `sequence`: the first op as the closest single tool."""
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        self.committed_ms = 0
        self.open_tail_ms = 0
        if not ops:
            return Action('skip')
        if len(ops) == 1:
            a = self.single(ops[0])
            if a is not None:
                return a
        if use_sequence and self.t.has('sequence'):
            return self.sequence(ops)
        return self.fallback(ops[0])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def grid_overlay(img):
    """Faint lines every 100 units of the 0-999 action grid with edge labels. The labels sit on the model's own
    normalised scale, so they anchor its coordinates without changing the mapping."""
    im = img.convert('RGBA')
    w, h = im.size
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fs = max(10, min(w, h) // 45)
    font = _font(fs)
    for v in range(100, 1000, 100):
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
        d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
        for (tx, ty) in ((x + 2, 1), (1, y + 1)):
            d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
            d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
    return Image.alpha_composite(im, layer).convert('RGB')


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    """Exactly the original RGB->L->bilinear summary, for every endpoint."""
    owned = getattr(img, '_r21_decoded', False)
    cached = getattr(img, '_r21_small', None) if owned else None
    if cached is None:
        if isinstance(img, _np.ndarray):
            img = Image.fromarray(img)
        cached = np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0
        if owned:
            cached.flags.writeable = False
            img._r21_small = cached
    return cached


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    """Error text if the previous reply was refused, else ''."""
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''


# deterministic probes for a screen that ignores the model's inputs (menus, focus, game-over)
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap ArrowDown; tap Enter',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'click 320 500',
]


from concurrent.futures import ThreadPoolExecutor

COACH_STALE_S = 75.0   # coach replies older than this (game time since the request started) are dropped


class BackgroundCoach:
    """One outstanding planner request across games (after lightningv08); the second server slot stays for the actor."""

    def __init__(self, client):
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None
        self.rtc_token = None

    def available(self):
        return self.current is None or self.current.done()

    def start(self, request):
        if RTC_PREFETCH:
            self.rtc_token = RTCTransport()
            self.current = self.pool.submit(rtc_owned_call, self.rtc_token, self.client.generate, *request)
            self.current._gga_rtc_token = self.rtc_token
        else:
            self.current = self.pool.submit(self.client.generate, *request)
        return self.current


BACKGROUND_COACH = BackgroundCoach(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME))


# ---- v2 additions: game-area crop, program commit window, correct effect attribution -------------------
COMMIT_MAX_S = 1.5       # the timed part of a program (taps, clicks, waits, timed holds) runs to its end, up to this
CROP = True              # send the model only the game area when the page around it is a flat colour
CROP_TOL = 20            # colour distance (max over RGB, 0-255) still counted as the page colour
CROP_MIN_CUT = 0.15      # crop only when that removes at least this share of the frame
CROP_MIN_SIDE = 0.2      # ... and the game area is at least this share of each frame side
CROP_MARGIN = 0.03       # margin kept around the game area, share of each frame side
UPSCALE_TO = 448         # a game area smaller than this (long side) is enlarged by an integer factor (<= 3)


def content_box(frame):
    """Same crop thresholds, expressed as integer interval membership.

    RGB samples and their per-channel median are integral or half-integral.
    With the production integer tolerance, an integer pixel is inside the
    original closed interval exactly when ceil(bg-tol) <= px <= floor(bg+tol).
    Non-integer/custom tolerances retain the original arithmetic path.
    """
    owned = getattr(frame, '_r21_decoded', False)
    if owned and hasattr(frame, '_r21_content_box'):
        return frame._r21_content_box
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = (np.asarray(frame.reduce(k)) if k > 1 else _frame_rgb(frame) if owned else np.asarray(frame))
    exact_integer = (a.dtype == _np.uint8 and a.ndim == 3 and a.shape[-1] == 3 and a.size > 0
                     and getattr(frame, 'mode', None) == 'RGB'
                     and type(CROP_TOL) is int and 0 <= CROP_TOL <= 255)
    if not exact_integer:
        a = a.astype(np.int16, copy=False)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if exact_integer:
        low = np.ceil(bg-CROP_TOL).astype(np.int16)
        high = np.floor(bg+CROP_TOL).astype(np.int16)
        def outside(pixels):
            value = (pixels[..., 0] < low[0]) | (pixels[..., 0] > high[0])
            for channel in (1, 2):
                value |= ((pixels[..., channel] < low[channel])
                          | (pixels[..., channel] > high[channel]))
            return value
    else:
        def outside(pixels):
            return (_rgb_abs_max(pixels, bg) if pixels.shape[-1] == 3
                    else np.abs(pixels-bg).max(-1)) > CROP_TOL
    if outside(ring).mean() > .03:
        result = None
    else:
        mask = outside(a)
        rows = np.flatnonzero(mask.sum(1) >= 2)
        cols = np.flatnonzero(mask.sum(0) >= 2)
        if rows.size == 0 or cols.size == 0:
            result = (fw*.5, fh*.5, fw*.5, fh*.5)
        else:
            sx, sy = fw/w, fh/h
            result = (cols[0]*sx, rows[0]*sy, (cols[-1]+1)*sx, (rows[-1]+1)*sy)
    if owned:
        frame._r21_content_box = result
    return result

JOURNAL_N = 8             # coach replies kept as the coach's memory of this game
JOURNAL_FIELD_MAX = 400    # characters kept per field of a remembered reply
JOURNAL_MAX_CHARS = 4000   # the remembered replies shown per coach request (oldest dropped first)
JOURNAL_NOTE_MAX = 450     # characters per SCREEN / LEARNED / PLAN line in the actor's notes

DIFF_EPS = 24            # CHANGES image: a pixel changed when a channel moved by more than this (0-255)
DIFF_MIN_SHARE = 0.0005  # ... and the image is left out when fewer than this share of pixels changed


RTC_OPEN_HOLD_FIX = os.environ.get('GGA_RTC_OPEN_HOLD_FIX', '0') == '1'
CONTROLLER_AUDIT = os.environ.get('GGA_CONTROLLER_AUDIT', '0') == '1'
_CTL_AUDIT_PATH = os.environ.get('GGA_CONTROLLER_AUDIT_PATH', '/kaggle/working/controller-audit.jsonl')


def _rtc_action_payload(action):
    for key in ('arguments', 'args', 'payload', 'parameters'):
        value = getattr(action, key, None)
        if isinstance(value, dict):
            return value
    return {}


def _rtc_step_matches(state, wanted):
    return (tuple(sorted(state.get('keys', ()))) == tuple(sorted(wanted.get('keys', ())))
            and tuple(sorted(state.get('buttons', ()))) == tuple(sorted(wanted.get('buttons', ())))
            and all(wanted.get(k) is None or state.get(k) == wanted[k] for k in ('x', 'y')))


def _rtc_record_action(agent, action, compiler):
    if action.tool == 'skip':
        return
    agent._rtc_program = None
    obs = getattr(agent, '_rtc_obs', None)
    if obs is None or action.tool != 'sequence' or compiler.open_tail_ms <= 0:
        return
    payload = json.loads(json.dumps(_rtc_action_payload(action), sort_keys=True))
    states = [dict(s) for s in payload.get('steps', ()) if float(s.get('duration_ms', 0)) > 0]
    if not states:
        return
    host = getattr(agent, '_be_host', None)
    agent._rtc_program = dict(sent_frame=int(obs.frame), tool=action.tool,
        epoch=getattr(host, 'epoch', None), crop=agent.box, payload=payload,
        host_seq=(host.seq + 1 if host is not None else None),
        states=states, tail_s=compiler.open_tail_ms / 1000.0,
        start_frame=None, end_frame=None, tail_start_frame=None, checked_frame=None)


def committed_left_s(agent, obs):
    """Protect every finite frame; only an owned, contiguous open suffix is replaceable.

    Binding requires the first effective receipt and all emitted state segments.
    An ambiguous merged run, rejected receipt, explicit identity mismatch, gap,
    overlap, or shifted bound preserves the SDK's entire remaining commitment.
    Tail clipping is safe: the observed boundary, never requested duration, wins.
    """
    raw = max(0.0, float(getattr(obs, 'program_left_s', 0) or 0))
    r = getattr(agent, '_rtc_program', None)
    if not RTC_OPEN_HOLD_FIX or not r or raw <= 0:
        return raw
    r['checked_frame'] = None
    receipt = getattr(obs, 'last_action', None) or {}
    bad = bool(receipt.get('ok') is not True or receipt.get('dropped')
           or receipt.get('notice') or receipt.get('replaced') or receipt.get('error')
           or agent.box != r['crop']
           or getattr(getattr(agent, '_be_host', None), 'epoch', None) != r['epoch'])
    if receipt.get('tool') == r['tool']:
        bad |= any(k in receipt and receipt[k] != r['payload'] for k in ('arguments', 'params', 'payload'))
        if 'host_seq' in receipt and r['host_seq'] is not None:
            bad |= receipt['host_seq'] != r['host_seq']
    if bad:
        agent._rtc_program = None
        return raw
    frame = int(obs.frame)
    fps = int((getattr(obs, 'info', {}) or {}).get('fps', 20))
    grid = int((getattr(obs, 'info', {}) or {}).get('grid_frames', 4))
    if fps <= 0 or grid <= 0:
        return raw
    if r['start_frame'] is None:
        got, start = receipt.get('received_frame'), receipt.get('frame')
        if not (type(got) is int and type(start) is int and receipt.get('tool') == r['tool']
                and r['sent_frame'] <= got < start == frame
                and start == (got // grid + 1) * grid):
            return raw
    elif receipt.get('tool') not in ('skip', None) and receipt.get('frame') != r['start_frame']:
        agent._rtc_program = None
        return raw
    end = frame + round(raw * fps)
    program = getattr(obs, 'program', ()) or ()
    if any(type(s.get(k)) is not int for s in program for k in ('start_frame', 'end_frame')):
        return raw
    actual = [s for s in program if s['end_frame'] > frame and s['start_frame'] < end]
    if (not actual or actual[0]['start_frame'] > frame or actual[-1]['end_frame'] != end
            or any(s['end_frame'] <= s['start_frame'] for s in actual)
            or any(a['end_frame'] != b['start_frame'] for a, b in zip(actual, actual[1:]))):
        agent._rtc_program = None
        return raw
    expected = r['states']
    if len(actual) > len(expected) or any(not _rtc_step_matches(a, b)
            for a, b in zip(reversed(actual), reversed(expected))):
        return raw
    tail_start, tail_end = actual[-1]['start_frame'], actual[-1]['end_frame']
    if not tail_start < tail_end or tail_end - tail_start > round(r['tail_s'] * fps):
        return raw
    if r['end_frame'] is not None and (end != r['end_frame'] or tail_start != r['tail_start_frame']):
        agent._rtc_program = None
        return raw
    if r['start_frame'] is None:
        # SDK merging loses the finite/open boundary, so it cannot earn the
        # exception. The first submitted segment starts at the effective frame.
        if len(actual) != len(expected) or actual[0]['start_frame'] != frame:
            return raw
        # The prefix must represent every emitted finite frame. A different
        # SDK rounding/clipping convention is protected conservatively; it
        # cannot be mistaken for authorization to remove a finite input.
        if any(a['end_frame'] - a['start_frame'] != max(1, int(_math.ceil(b['duration_ms'] * fps / 1000.0)))
               for a, b in zip(actual[:-1], expected[:-1])):
            return raw
        r['start_frame'], r['end_frame'] = frame, end
        r['tail_start_frame'] = tail_start
    r['checked_frame'] = frame
    return min(raw, max(0.0, (r['tail_start_frame'] - frame) / fps))


def is_open_tail_replaceable(agent, obs):
    left = committed_left_s(agent, obs)
    r = getattr(agent, '_rtc_program', None)
    return bool(float(getattr(obs, 'program_left_s', 0) or 0) > 0 and left <= 1e-9
                and r and r.get('checked_frame') == int(obs.frame))


class _RTCCommittedObservation:
    def __init__(self, obs, left):
        self._obs, self.program_left_s = obs, left

    def __getattr__(self, name):
        return getattr(self._obs, name)


def _rtc_committed_obs(agent, obs):
    return _RTCCommittedObservation(obs, committed_left_s(agent, obs))


def _rtc_cancel_owned_coach(agent):
    pending = getattr(agent, 'pending_plan', None)
    if pending is None:
        return
    token = getattr(pending, '_gga_rtc_token', None)
    if token is None and getattr(BACKGROUND_COACH, 'current', None) is pending:
        token = getattr(BACKGROUND_COACH, 'rtc_token', None)
    if token is not None:
        token.cancel()
    pending.cancel()


def _coach_clock():
    return _time.monotonic()


def _coach_crop(agent):
    return (tuple(agent.box) if agent.box is not None else None,
            tuple(agent.fbox) if agent.fbox is not None else None)


def _coach_scene(agent):
    return (getattr(getattr(agent, '_be_host', None), 'epoch', None),
            getattr(agent, '_coach_scene_serial', 0), _coach_external_epoch(agent))


def _coach_external_epoch(agent):
    info = getattr(getattr(agent, '_rtc_obs', None), 'info', None) or {}
    return (info.get('scene_epoch'), info.get('reset_epoch'))


def _coach_admit(agent, pending, obs, el, *, generation=None, allow_handoff=False):
    """Current observation lineage, not pixel change, determines freshness."""
    ticket = getattr(pending, '_gga_coach_ticket', None)
    required = ('episode', 'scene', 'crop', 'generation', 'source_frame',
                'elapsed', 'wall', 'fps', 'convo', 'evidence')
    if not isinstance(ticket, dict) or any(key not in ticket for key in required):
        return False, 'missing_ticket'
    if getattr(pending, '_gga_adopted', False):
        return False, 'already_adopted'
    if getattr(pending, '_gga_discard_after_handoff', False):
        return False, 'handoff_discard'
    if ticket['episode'] != agent._coach_episode:
        return False, 'episode'
    if ticket['scene'] != _coach_scene(agent):
        return False, 'scene'
    if ticket['crop'] != _coach_crop(agent):
        return False, 'crop'
    expected_generation = agent._ctl_generation if generation is None else generation
    if ticket['generation'] != expected_generation:
        return False, 'controller_generation'
    if not allow_handoff and getattr(getattr(agent, '_be_host', None), 'handoff', ''):
        return False, 'handoff_pending'
    frame = getattr(obs, 'frame', None)
    if type(frame) is not int or type(ticket['source_frame']) is not int:
        return False, 'source_frame_missing'
    if frame < ticket['source_frame']:
        return False, 'source_frame_reversed'
    fps = (getattr(obs, 'info', None) or {}).get('fps', ticket['fps'])
    if type(fps) not in (int, float) or not _math.isfinite(fps) or fps <= 0 or fps != ticket['fps']:
        return False, 'source_clock'
    ages = (el - ticket['elapsed'], _coach_clock() - ticket['wall'],
            (frame - ticket['source_frame']) / fps)
    if any(not _math.isfinite(age) or age < 0 for age in ages):
        return False, 'clock_reversed'
    if max(ages) > COACH_STALE_S:
        return False, 'age'
    turn = getattr(pending, '_gga_coach_turn', None)
    if ticket['convo'] is not agent.convo or not agent.convo.owns(turn):
        return False, 'conversation'
    return True, 'accepted'


def _coach_record(agent, pending, obs, accepted, reason):
    ticket = getattr(pending, '_gga_coach_ticket', {})
    key = 'admitted' if accepted else 'rejected'
    COACH_STATS[key] = COACH_STATS.get(key, 0) + 1
    if not accepted:
        reasons = COACH_STATS.setdefault('admission_reasons', {})
        reasons[reason] = reasons.get(reason, 0) + 1
    agent._coach_last_decision = dict(accepted=accepted, reason=reason,
        source_frame=ticket.get('source_frame'), frame=getattr(obs, 'frame', None),
        history_committed=bool(getattr(pending, '_gga_adopted', False)))


def _ctl_adopt_coach(agent, pending, obs, el):
    """Validate, commit the exchange, then expose advice and acknowledge evidence."""
    if not pending.done():
        return False
    accepted, reason = _coach_admit(agent, pending, obs, el)
    if not accepted:
        _coach_record(agent, pending, obs, False, reason)
        return False
    turn = pending._gga_coach_turn
    ticket = pending._gga_coach_ticket
    try:
        advice = pending.result()
    except Exception as error:
        agent.convo.commit_error(turn)
        _coach_record(agent, pending, obs, False, 'worker_error')
        print('coach error:', type(error).__name__)
        return False
    if not isinstance(advice, str) or not advice or not agent.convo.commit(turn, advice):
        _coach_record(agent, pending, obs, False, 'exchange')
        return False
    pending._gga_adopted = True
    try:
        agent._read_advice(advice, ticket['elapsed'])
    except Exception as error:
        _coach_record(agent, pending, obs, False, 'advice_error')
        print('coach advice error:', type(error).__name__)
        return False
    try:
        agent._coach_evidence_accepted(ticket['evidence'])
    except Exception as error:
        COACH_STATS['evidence_ack_errors'] = COACH_STATS.get('evidence_ack_errors', 0) + 1
        _coach_record(agent, pending, obs, True, 'evidence_ack_error')
        print('coach evidence acknowledgement error:', type(error).__name__)
        return True
    _coach_record(agent, pending, obs, True, 'accepted')
    return True


def _controller_context(agent):
    # A reactive controller may legitimately see moving pixels. Its coordinate
    # contract expires at episode/crop or explicit SDK epoch boundaries. Pixel
    # change alone does not expire a reactive controller; its existing TTL stays.
    return (agent._coach_episode, _coach_crop(agent), _coach_external_epoch(agent))


def _ctl_context_guard(agent, obs, el):
    ctl = agent.ctl
    if ctl is None or not ctl.on:
        return False
    current = _controller_context(agent)
    bound = getattr(ctl, '_gga_context', None)
    if bound is None:
        # Directly constructed controllers acquire a first-observation scope.
        # Every production Coach mount is already bound in _ctl_advice.
        ctl._gga_context = current
        return False
    if bound == current and not getattr(ctl, '_gga_context_blocked', False):
        return False
    if not getattr(ctl, '_gga_context_blocked', False):
        COACH_STATS['controller_context_invalidations'] = COACH_STATS.get('controller_context_invalidations', 0) + 1
    ctl._gga_context_blocked = True
    host = getattr(agent, '_be_host', None)
    if host is not None:
        # Existing release arbitration protects every finite program frame.
        host.handoff = host.handoff or 'controller episode/crop/explicit epoch context changed'
    else:
        agent._ctl_stop('controller episode/crop/explicit epoch context changed', el, drop=True)
    return True


def _ctl_start_coach(agent, request, obs, el):
    if len(request) != 8 or request[-1] is not agent.convo:
        raise ValueError('Coach request conversation ownership mismatch')
    frame = getattr(obs, 'frame', None)
    fps = (getattr(obs, 'info', None) or {}).get('fps', 20)
    if type(frame) is not int or type(fps) not in (int, float) or not _math.isfinite(fps) or fps <= 0:
        raise ValueError('Coach request source clock is unavailable')
    turn = agent.convo.begin()
    ticket = dict(episode=agent._coach_episode, scene=_coach_scene(agent),
        crop=_coach_crop(agent), generation=agent._ctl_generation,
        source_frame=frame, elapsed=el, wall=_coach_clock(), fps=fps,
        convo=agent.convo, evidence=agent._coach_evidence_ticket())
    request = tuple(request[:-1]) + (turn,)
    future = BACKGROUND_COACH.start(request)
    future._gga_coach_ticket, future._gga_coach_turn = ticket, turn
    # Retain existing diagnostic names; all decisions use the full ticket.
    future._gga_issued_frame, future._gga_issued_elapsed = frame, el
    future._gga_scene_epoch = ticket['scene'][0]
    future._gga_ctl_generation = ticket['generation']
    return future


def _ctl_handoff_coach(agent, el):
    pending = agent.pending_plan
    old_generation = agent._ctl_generation
    agent._ctl_generation += 1
    agent.plan_t = None
    if pending is None:
        return
    obs = getattr(agent, '_rtc_obs', None)
    admitted, reason = _coach_admit(agent, pending, obs, el,
        generation=old_generation, allow_handoff=True)
    pending._gga_handoff_admission = (admitted, reason)
    issued_frame = getattr(pending, '_gga_issued_frame', None)
    now_frame = getattr(obs, 'frame', None)
    same_grid = (type(issued_frame) is int and type(now_frame) is int
                 and issued_frame == now_frame)
    if same_grid:
        # Transport retention is not advice admission. Even an unknown ticket
        # may drain in its same-grid single-flight slot, but is permanently
        # discarded. An old-episode frame-number collision cannot remount it.
        pending._gga_discard_after_handoff = True
    else:
        _rtc_cancel_owned_coach(agent)
        agent.pending_plan = None
    _ctl_reset_convo(agent)


def _ctl_open_hold(ops):
    return (len(ops) == 1 and ops[0].get('op') == 'hold' and ops[0].get('ms') is None)


class ControllerAudit:
    """Bounded in-memory records plus optional JSONL; no raw source/error values."""
    def __init__(self):
        self.events = deque(maxlen=128)
        self.write_errors = 0

    def emit(self, event, agent, **fields):
        row = dict(event=event, frame=getattr(getattr(agent, '_rtc_obs', None), 'frame', None),
                   elapsed_s=getattr(agent, 'last_elapsed', None),
                   epoch=getattr(getattr(agent, '_be_host', None), 'epoch', None))
        row.update({k: v for k, v in fields.items() if k in ('source_sha256', 'error_type', 'none_count')})
        self.events.append(row)
        if CONTROLLER_AUDIT:
            try:
                with open(_CTL_AUDIT_PATH, 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            except (OSError, ValueError):
                self.write_errors += 1


def _ctl_audit(agent, event, **fields):
    if not CONTROLLER_AUDIT:
        return
    if not hasattr(agent, 'controller_audit'):
        agent.controller_audit = ControllerAudit()
    agent.controller_audit.emit(event, agent, **fields)


def _ctl_observe_progress(agent, obs):
    # No SDK score is invented. An integration may supply a separately audited,
    # trusted reader; absent or failed readers leave the value unknown (None).
    reader = getattr(agent, 'trusted_score_reader', None)
    if not callable(reader):
        return
    try:
        value = reader(obs)
    except Exception:
        return
    if type(value) not in (int, float) or not _math.isfinite(value):
        return
    old = getattr(agent, '_ctl_trusted_score', None)
    agent._ctl_trusted_score = float(value)
    if old is not None and value > old:
        agent._ctl_progress_generation += 1
        agent._ctl_none_count = 0


def _ctl_record_none(agent):
    generation = agent._ctl_progress_generation
    if coach_reads_menu(agent.notes) or generation != agent._ctl_none_progress_seen:
        agent._ctl_none_count = 0
    else:
        agent._ctl_none_count += 1
    agent._ctl_none_progress_seen = generation
    _ctl_audit(agent, 'none', none_count=agent._ctl_none_count)


_CTL_GENERIC_EXAMPLES = """
Controller examples use the current UI, action syntax and causal feedback only.
Coordinates from s.ui_buttons and every command are on the 0..999 screenshot grid.
def control(s): return s.grid_explore_step()
def control(s): return s.pair_interact_cycle() if s.ui_buttons else ''
def control(s): return s.work_and_shop_cycle('click %d %d' % s.ui_buttons[0], shop_buttons=s.ui_buttons[1:]) if s.ui_buttons else ''
Use the current screenshot text to confirm what each UI proposal means; avoid Reset, Credits and Quit.
Explicit coordinates below illustrate syntax only: replace them with observed, intended controls before use.
def control(s): return s.pair_interact_cycle(sources=[(180,720)], targets=[(650,420)], end_btn=(880,850))
def control(s): return s.work_and_shop_cycle('clicks 450 600 12', shop_buttons=[(780,340),(780,510)], work_burst=4)
"""


def _ctl_stall_prompt(agent):
    if getattr(agent, '_ctl_none_count', 0) < 2:
        return ''
    return ('STALL ESCALATION: Two non-menu CODE:none replies without trusted progress. '
            'Reconsider a bounded, observation-grounded controller; identify missing evidence if none is safe. '
            'Unknown score remains unknown.\n' + _CTL_GENERIC_EXAMPLES)


"""[提案] Bounded screen evidence, with explicit unknowns; no game-state access.

NO_EFFECT means zero NET OBSERVABLE change over a completed, uniquely bound
window, after two independent recent no-input windows. Hidden progress remains
unknown. This module never reads a title, URL, game source or scoring hook.
"""
from collections import deque as _BEDeque
import numpy as _BENP
import hashlib as _BEHashlib


def be_frame_hashes(obs):
    """Dense SDK frame evidence; contradictory images for one frame stay missing.

    Cache immutable byte objects by identity with a strong reference. Mutable
    buffers are hashed on each use so in-place changes cannot borrow a digest.
    """
    fps = int(obs.info.get('fps',20)); end = int(obs.frame)
    if fps <= 0: return {}
    hashes, conflicts = {}, set()
    previous_raw = previous_digest = None
    samples = [*getattr(obs,'history',()), *getattr(obs,'frames',()), (end/fps,obs.image)]
    for timestamp, raw in samples:
        frame = round(timestamp*fps)
        if not end-120 <= frame <= end or frame in conflicts: continue
        immutable = isinstance(raw, bytes)
        entry = _be_frame_hash_cache.get(id(raw)) if immutable else None
        if entry is not None and entry[0] is raw:
            digest = entry[1]
            _be_frame_hash_cache.move_to_end(id(raw))
        else:
            if immutable and previous_raw is not None and raw == previous_raw:
                digest = previous_digest
            else:
                digest = _BEHashlib.sha256(raw).hexdigest()
            if immutable:
                _be_frame_hash_cache[id(raw)] = (raw, digest)
                _be_frame_hash_cache.move_to_end(id(raw))
                while len(_be_frame_hash_cache) > 128:
                    _be_frame_hash_cache.popitem(last=False)
        previous_raw, previous_digest = (raw, digest) if immutable else (None, None)
        if frame in hashes and hashes[frame] != digest:
            conflicts.add(frame); hashes[frame] = None
        else:
            hashes[frame] = digest
    return hashes


class EvidenceLedger:
    DIRECTIONS = ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")

    def __init__(self, epoch=0):
        self.epoch, self.seq, self.grid, self.frame = epoch, 0, 4, -1
        self.crop = self.previous = self.pending = None
        self.idle, self.baselines = _BEDeque(maxlen=18), _BEDeque(maxlen=48)
        self.bad, self.cooling = {}, {}
        self.dirs, self.buttons = (), ()
        self.result, self.handoff, self.macro = None, "", None
        self._r21_evidence_history = _BEDeque(maxlen=_R21_CONTEXT_HISTORY_LIMIT)
        self._r21_coach_acked = set()
        self._r21_coach_convo = None
        self._r21_evidence_evicted = self._r21_evidence_evicted_before_ack = 0
        self.explore = 0
        self._release_bucket = -1
        self._external_epoch = None
        self._hashes = {}
        self._hash_conflicts = set()
        self.no_effect_streak = 0
        self._missing_trial = None
        self._calibration = None
        self._last_calibration = -1000000000
        self.calibration_log = []
        self.decision_gaps = 0
        self._spatial_raw = {}
        self._spatial_cache = _collections.OrderedDict()
        self.spatial_history_decodes = 0

    @staticmethod
    def mask(a, b):
        if a.shape == b.shape:
            if a is b or _BENP.array_equal(a, b):
                return _BENP.zeros(a.shape[:2], dtype=bool)
        if a.dtype == _BENP.int16 and b.dtype == _BENP.int16:
            delta = a - b
        else:
            delta = a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False)
        _BENP.abs(delta, out=delta)
        peak = _BENP.maximum(delta[:, :, 0], delta[:, :, 1])
        _BENP.maximum(peak, delta[:, :, 2], out=peak)
        return peak > 16

    @staticmethod
    def same(a, b):
        if a.shape != b.shape:
            return False
        if a is b or _BENP.array_equal(a, b):
            return True
        if a.dtype == _BENP.int16 and b.dtype == _BENP.int16:
            return float(_BENP.abs(a - b).mean()) <= 2
        delta = _BENP.abs(a.astype(_BENP.int16, copy=False) - b.astype(_BENP.int16, copy=False))
        return float(delta.mean()) <= 2

    @staticmethod
    def accepted(receipt):
        # SDK game.py:_resolve omits dropped when empty; normalize that schema.
        return (receipt.get("ok") is True and receipt.get("dropped", []) == []
                and not receipt.get("notice") and not receipt.get("replaced") and not receipt.get("error"))

    def invalidate(self, reason, *, bump=True, preserve_scene=False):
        if self.pending:
            self.finish("INSUFFICIENT_EVIDENCE", reason, False)
        self.idle.clear()
        self.previous = None
        self._calibration = None
        self._missing_trial = None
        self.no_effect_streak = 0
        self._spatial_raw.clear()
        self._spatial_cache.clear()
        if not preserve_scene:
            be_frame_hash_cache_clear()
            if bump:
                self.epoch += 1
            self.baselines.clear()
            self.bad.clear(); self.cooling.clear(); self.dirs = ()
            self._hashes.clear(); self._hash_conflicts.clear()
            self.no_effect_streak = 0
            self._last_calibration = -1000000000
            if EYES_R4:
                _r4_reset_host(self)
        if self.macro:
            self.handoff = "macro interrupted: " + reason
            self.macro = None

    def begin(self, obs, action, ops, command, *, calibration=False):
        if action.tool == "skip":
            return
        if self.pending:
            self.invalidate("overlapping host action")
        self.seq += 1
        neutral = bool(ops) and all(o["op"] == "wait" for o in ops)
        self.pending = dict(seq=self.seq, sent=int(obs.frame), tool=action.tool,
                            command=command, ops=ops, epoch=self.epoch, crop=self.crop,
                            start=None, before=None, player=None, shift=[0., 0.], neutral=neutral,
                            calibration=calibration, fps=int(obs.info.get("fps", 20)),
                            action_identity=_be_action_identity(action),
                            representation_complete=_be_representation_complete(action, ops, int(obs.info.get("fps",20))))
        if self.macro:
            self.macro["seq"] = self.seq
        self.idle.clear()
        if EYES_R4:
            _r4_bind_sent(self, self.pending)
        return self.seq

    def finish(self, state, reason, completed, visual=None, net=None):
        p = self.pending
        self.pending = None; self.idle.clear()
        if p is None:
            return None
        self.result = dict(seq=p["seq"], scene_epoch=p["epoch"], crop_box=p["crop"],
                           sent_frame=p["sent"], effective_frame=p["start"], end_frame=self.frame,
                           input_accepted=p["start"] is not None, visual_response=visual,
                           attributable_action_effect=state, score_or_progress_delta=None,
                           completed=completed, command=p["command"], reason=reason, net_pixels=net,
                           action_identity=p.get("action_identity"),
                           calibration=bool(p.get("calibration")))
        self.result["spatial_certificate"] = p.get("spatial_certificate")
        if p['start'] is not None:
            expected = self.frame-p['start']+1
            present = sum(f in self._hashes for f in range(p['start'],self.frame+1))
            self.result['frame_coverage'] = dict(expected=expected,present=present,
                                                 full=present==expected)
        else:
            self.result['frame_coverage'] = None
        if state != "EFFECT":
            self.dirs = ()
        key = p["command"]
        if state == "NO_EFFECT" and not (completed and p["start"] is not None
                and self.result["frame_coverage"] and self.result["frame_coverage"]["full"]
                and p["epoch"] == self.epoch and p["crop"] == self.crop
                and p.get("representation_complete", True)):
            state = self.result["attributable_action_effect"] = "INSUFFICIENT_EVIDENCE"
            self.result["reason"] = "negative evidence lacks complete accepted action binding"
        if state == "NO_EFFECT":
            self.no_effect_streak += 1
            if self.no_effect_streak == 6:
                self.handoff = "six completed attributable NO_EFFECT actions"
            self.bad[key] = self.bad.get(key, 0) + 1
            if self.bad[key] >= 2 and p.get("cycle_kind") != "shop" and len(p["ops"]) == 1 and p["ops"][0]["op"] == "click":
                x, y = p["ops"][0]["xy"]
                self.cooling[(x//35, y//35)] = self.frame + 10*self.grid
        elif state == "EFFECT":
            self.no_effect_streak = 0
            self.bad.pop(key, None)
        else:
            self.no_effect_streak = 0  # an unknown interrupts a consecutive run
        # Historical bad counts remain; uncertainty never adds a penalty.
        self._calibration_result(p, self.result)
        if self.macro and self.macro.get("seq") == p["seq"]:
            if not completed or state == "NO_EFFECT":
                self.handoff = "macro blocked/uncertain: " + reason
                self.macro = None
            else:
                self.macro["index"] += 1
                if self.macro["index"] >= len(self.macro["commands"]):
                    self.handoff = "macro completed"
                    self.macro = None
        _r21_remember_evidence(self)
        return self.result

    def _window(self, first, last):
        hashes = [self._hashes.get(f) for f in range(first,last+1)]
        complete = bool(hashes) and all(hashes)
        return complete, complete and hashes.count(hashes[0]) == len(hashes)

    def observe(self, obs, pixels, crop, player=None, shift=(0., 0., 0.), buttons=(), frame_hashes=None):
        # One privately owned immutable snapshot per observed endpoint.
        # All retained windows share it; caller mutation cannot alter history.
        pixels = pixels.copy()
        pixels.setflags(write=False)
        now = int(obs.frame); self.grid = int(obs.info.get("grid_frames", 4))
        self.frame = now; old = self.previous; receipt = obs.last_action or {}
        external_epoch = (obs.info.get('scene_epoch'), obs.info.get('reset_epoch'))
        if self._external_epoch is not None and external_epoch != self._external_epoch:
            self.invalidate('explicit epoch boundary'); old = None
        self._external_epoch = external_epoch
        bucket = now//(30*self.grid)
        if bucket != self._release_bucket:
            self.cooling.clear(); self.bad.clear(); self._release_bucket = bucket
        self.cooling = {k:v for k,v in self.cooling.items() if v > now}
        if old and (crop != self.crop or now <= old[0]
                    or self.mask(old[1], pixels).sum() > .45 * (pixels.shape[0] * pixels.shape[1])):
            self.invalidate("scene/crop boundary")
            old = None
        elif old and now-old[0] != self.grid:
            self.decision_gaps += max(0, (now-old[0])//max(1,self.grid)-1)
            self.invalidate("decision-grid gap: pending window discarded", bump=False, preserve_scene=True)
            old = None
        self.crop = crop
        for f,v in (frame_hashes or {}).items():
            f = int(f)
            if not now-30*self.grid <= f <= now: continue
            if not v or (f in self._hashes and self._hashes[f] != v):
                self._hash_conflicts.add(f); self._hashes.pop(f,None)
            elif f not in self._hash_conflicts:
                self._hashes[f] = str(v)
        lower = now - 30*self.grid
        for stale in [f for f in self._hashes if f < lower or f > now]:
            del self._hashes[stale]
        if self._hash_conflicts:
            self._hash_conflicts.difference_update(
                [f for f in self._hash_conflicts if f < lower or f > now])
        self._spatial_observe(obs, pixels, crop, frame_hashes, _owned=True)
        p = self.pending
        if p:
            if not _be_receipt_identity_matches(p, receipt):
                self.finish("INSUFFICIENT_EVIDENCE", "explicit receipt action mismatch", False)
            elif p["epoch"] != self.epoch or p["crop"] != crop or not self.accepted(receipt):
                self.finish("INSUFFICIENT_EVIDENCE", "receipt or view mismatch", False)
            elif p["start"] is None:
                received, start = receipt.get("received_frame"), receipt.get("frame")
                exact = (type(received) is int and type(start) is int
                         and p["sent"] <= received < start == now
                         and start == (received//self.grid+1)*self.grid
                         and receipt.get("tool") == p["tool"])
                if exact:
                    p.update(start=start, before=pixels, player=player)
                else:
                    self.finish("INSUFFICIENT_EVIDENCE", "no unique effective-frame receipt", False)
            else:
                if receipt.get("tool") != "skip" and receipt.get("frame") != p["start"]:
                    self.finish("INSUFFICIENT_EVIDENCE", "another input owns the interval", False)
                elif now > p["start"]:
                    if shift[2] >= .5:
                        p["shift"][0] += shift[0]; p["shift"][1] += shift[1]
                    if obs.program_left_s <= 0:
                        if obs.held.get("keys") or obs.held.get("buttons"):
                            self.finish("INSUFFICIENT_EVIDENCE", "input is still held", False)
                        else:
                            self._classify(p, pixels, player, now-p["start"])
        elif (self.accepted(receipt) and receipt.get("tool") in ("skip", "wait")
              and not obs.held.get("keys") and not obs.held.get("buttons") and obs.program_left_s == 0):
            for at, a in self.idle:
                if now-at <= 12*self.grid:
                    self.baselines.append((at, now, a, pixels, self.epoch, crop, self._window(at,now)[1]))
            self.idle.append((now, pixels))
        else:
            self.idle.clear()
        self.previous = (now, pixels)
        self.baselines = _BEDeque((b for b in self.baselines if now-b[1] <= 30*self.grid), maxlen=48)
        if self.macro and now > self.macro["until"]:
            self.macro = None; self.handoff = "macro TTL expired"
        self.buttons = tuple(buttons) if not self.cooling else tuple(b for b in buttons if not any(
            max(abs(b[0]//35-k[0]), abs(b[1]//35-k[1])) <= 1 for k in self.cooling))
        return self.result

    def _classify(self, p, pixels, player, duration):
        self.dirs = ()
        changed = self.mask(p['before'], pixels)
        visual = int(changed.sum())
        covered, static_window = self._window(p['start'], self.frame)
        if not covered:
            return self.finish('INSUFFICIENT_EVIDENCE', 'missing continuous 20FPS window frames', True, visual)
        if not p.get('representation_complete', True):
            return self.finish('INSUFFICIENT_EVIDENCE', 'compiled action only partially represents requested command', True, visual)
        if p.get('neutral'):
            self.baselines.append((p['start'], self.frame, p['before'], pixels.copy(), self.epoch, self.crop, static_window))
            return self.finish('INSUFFICIENT_EVIDENCE', 'neutral calibration, not a tested action', True, visual)
        records = [b for b in self.baselines if b[4:6] == (self.epoch, self.crop)
                   and self.frame - b[1] <= 30 * self.grid and b[1] < p['start']
                   and b[1] - b[0] == duration and (not b[6] or self.same(b[2], p['before']))]
        if len(p['ops']) != 1:
            return self.finish('INSUFFICIENT_EVIDENCE', 'missing independent background or mixed actions', True, visual)
        dynamic = any(not b[6] for b in records)
        certificate = self._background_certificate(p, pixels, player, records) if dynamic else None
        if dynamic and certificate is None:
            return self.finish('INSUFFICIENT_EVIDENCE', 'dynamic baseline lacks a complete isolated spatial certificate', True, visual)
        if certificate is not None:
            background, action_support, windows = certificate
            p['spatial_certificate'] = dict(neutral_windows=windows, mask_pixels=int(background.sum()),
                max_share=.02, roi_disjoint=True, dense_action_frames=True,
                scope='observable RGB state outside a recurring exogenous local mask')
            observable_static = not (action_support & ~background).any()
        else:
            candidates = [b for b in records if b[6]]
            pair = next(((a, b) for a in candidates for b in candidates if a[1] < b[0]), None)
            if pair is None:
                return self.finish('INSUFFICIENT_EVIDENCE', 'missing independent background or mixed actions', True, visual)
            background = self.mask(pair[0][2], pair[0][3]) | self.mask(pair[1][2], pair[1][3])
            if background.any():
                return self.finish('INSUFFICIENT_EVIDENCE', 'dynamic baseline cannot mask an action', True, visual, int((changed & ~background).sum()))
            observable_static = static_window
        net_mask = changed & ~background
        net = int(net_mask.sum())
        op = p['ops'][0]
        before_player = p['player']
        key = op.get('key') if op['op'] == 'tap' else None
        if key in self.DIRECTIONS and player and before_player and player[2] == before_player[2]:
            dx = player[0] - before_player[0] - p['shift'][0]
            dy = player[1] - before_player[1] - p['shift'][1]
            ux, uy = ((0, -1), (1, 0), (0, 1), (-1, 0))[self.DIRECTIONS.index(key)]
            height, width = changed.shape
            px0, py0 = before_player[0] * width / 1000, before_player[1] * height / 1000
            px1, py1 = player[0] * width / 1000, player[1] * height / 1000
            x0, x1 = max(0, int(min(px0, px1)) - 2), min(width, int(max(px0, px1)) + 3)
            y0, y1 = max(0, int(min(py0, py1)) - 2), min(height, int(max(py0, py1)) + 3)
            local_witness = bool(net_mask[y0:y1, x0:x1].any())
            if dx * ux + dy * uy >= 6 and abs(dx * uy - dy * ux) <= 3 and net and local_witness:
                self.dirs = (key,)
                return self.finish('EFFECT', 'aligned tracked-object displacement above neutral baseline', True, visual, net)
        if op['op'] in ('click', 'clicks', 'drag'):
            points = [op['xy']] + ([op['xy2']] if op['op'] == 'drag' else [])
            local_mask = _be_pointer_local_mask(changed.shape, points)
            local_area = int(local_mask.sum())
            local_net = int((net_mask & local_mask).sum())
            total_area = changed.shape[0] * changed.shape[1]
            if local_net >= max(8, int(.03 * local_area)) or net >= max(45, int(.015 * total_area)):
                reason = ('calibrated pointer transition outside certified neutral background' if certificate is not None
                          else 'calibrated click/drag visual transition above two static neutral windows')
                return self.finish('EFFECT', reason, True, visual, net)
        if net == 0 and observable_static:
            reason = ('complete observable window unchanged outside certified neutral background' if certificate is not None
                      else 'complete raw-frame window unchanged after two static neutral windows')
            return self.finish('NO_EFFECT', reason, True, visual, net)
        return self.finish('INSUFFICIENT_EVIDENCE', 'visual change without attributable state witness', True, visual, net)


    def _spatial_observe(self, obs, pixels, crop, frame_hashes, *, _owned=False):
        """Retain bounded raw evidence; decode history only when a clock proof needs it.

        The current pixels come from the one shared current-frame decode. Raw
        hashes certify frame identity, never spatial constancy by themselves.
        """
        now = int(obs.frame)
        lower = now - 30 * self.grid
        hashes = frame_hashes or {}
        raw_now = getattr(obs, 'image', None)
        digest = hashes.get(now)
        if digest and isinstance(raw_now, (bytes, bytearray)):
            raw_now = bytes(raw_now)
            cached = self._spatial_cache.get(digest)
            if cached is None or cached[0] != raw_now:
                owned = pixels if _owned else pixels.copy()
                owned.setflags(write=False)
                self._spatial_cache[digest] = (raw_now, owned)
            self._spatial_cache.move_to_end(digest)
        fps = int(obs.info.get('fps', 20))
        history = getattr(obs, 'history', ()) or ()
        frames = getattr(obs, 'frames', ()) or ()
        current = ((now / fps, raw_now),) if raw_now is not None and fps > 0 else ()
        evidence = self._spatial_raw
        conflicts = self._hash_conflicts
        for samples in (history, frames, current):
            for item in samples:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    continue
                timestamp, raw = item
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                frame = round(float(timestamp) * fps)
                dig = hashes.get(frame)
                if lower <= frame <= now and dig and frame not in conflicts:
                    existing = evidence.get(frame)
                    if existing is None or existing[0] != dig or existing[1] is not raw:
                        evidence[frame] = (dig, bytes(raw))
        stale = []
        raw_bytes = 0
        for frame, (_, raw) in evidence.items():
            if lower <= frame <= now and frame not in conflicts:
                raw_bytes += len(raw)
            else:
                stale.append(frame)
        for frame in stale:
            del evidence[frame]
        if raw_bytes > 24 * 1024 * 1024:
            for frame in sorted(self._spatial_raw):
                if raw_bytes <= 24 * 1024 * 1024:
                    break
                raw_bytes -= len(self._spatial_raw.pop(frame)[1])
        while len(self._spatial_cache) > 16:
            self._spatial_cache.popitem(last=False)

    def _spatial_window(self, first, last, *, limit=None):
        """Exact RGB support over every frame, or None if any proof is missing."""
        hashes = [self._hashes.get(f) for f in range(first, last + 1)]
        if not hashes or not all(hashes):
            return None
        images = []
        seen = {}
        for frame, digest in zip(range(first, last + 1), hashes):
            raw_entry = self._spatial_raw.get(frame)
            if raw_entry is None or raw_entry[0] != digest:
                return None
            raw = raw_entry[1]
            if digest in seen:
                if seen[digest] != raw:
                    return None
                continue
            seen[digest] = raw
            cached = self._spatial_cache.get(digest)
            if cached is not None and cached[0] == raw:
                pixels = cached[1]
                self._spatial_cache.move_to_end(digest)
            elif raw_entry is not None and raw_entry[0] == digest:
                try:
                    pixels = _evidence_pixels(_decode_rgb(raw_entry[1]), self.crop)
                except Exception:
                    return None
                self.spatial_history_decodes += 1
                pixels.setflags(write=False)
                self._spatial_cache[digest] = (raw_entry[1], pixels)
                while len(self._spatial_cache) > 16:
                    self._spatial_cache.popitem(last=False)
            else:
                return None
            images.append(pixels)
        reference = images[0]
        support = _BENP.zeros(reference.shape[:2], dtype=bool)
        for pixels in images[1:]:
            if pixels.shape != reference.shape:
                return None
            support |= _BENP.any(pixels != reference, axis=2)
            if limit is not None and int(support.sum()) > limit:
                return None
        return reference, support

    def _background_certificate(self, p, pixels, player, records):
        """Two disjoint dense neutral windows with identical small spatial support.

        This certifies observable locality, conditional on the documented
        exogeneity model. It cannot identify arbitrary hidden causal mechanisms.
        """
        area = pixels.shape[0] * pixels.shape[1]
        limit = int(.02 * area)
        roi = _be_action_roi(p, player, pixels.shape[:2])
        if roi is None:
            return None
        certified = []
        for record in records:
            if record[6]:
                continue
            if int(_BENP.any(record[2] != record[3], axis=2).sum()) > limit:
                continue
            window = self._spatial_window(record[0], record[1], limit=limit)
            if window is None:
                continue
            reference, support = window
            count = int(support.sum())
            if not 0 < count <= limit or (support & roi).any():
                continue
            if not _BENP.array_equal(reference[~support], p['before'][~support]):
                continue
            for previous, previous_support in certified:
                if (previous[1] < record[0] or record[1] < previous[0]) and _BENP.array_equal(previous_support, support):
                    action_window = self._spatial_window(p['start'], self.frame)
                    if action_window is None:
                        return None
                    _, action_support = action_window
                    return support, action_support, (previous[:2], record[:2])
            certified.append((record, support))
        return None

    def _calibration_result(self, pending, result):
        plan = self._calibration
        if pending.get("calibration"):
            full = bool(result.get("frame_coverage") and result["frame_coverage"]["full"])
            start, end = result.get("effective_frame"), result.get("end_frame")
            valid = bool(plan and result["completed"] and result["input_accepted"] and full
                         and plan["epoch"] == self.epoch and plan["crop"] == self.crop
                         and start is not None and end-start == plan["duration"]
                         and end <= plan["until"]
                         and (plan["last_end"] is None or start > plan["last_end"]))
            self.calibration_log.append(dict(start=start, end=end, valid=valid, full=full,
                                              seq=result["seq"], epoch=self.epoch, crop=self.crop))
            del self.calibration_log[:-16]
            if valid:
                plan["remaining"] -= 1
                plan["last_end"] = end
                if plan["remaining"] <= 0:
                    self._calibration = None
            else:
                self._calibration = None
            return
        if (result["attributable_action_effect"] != "INSUFFICIENT_EVIDENCE"
                or result["reason"] != "missing independent background or mixed actions"
                or not result["completed"] or not result["input_accepted"]
                or len(pending["ops"]) != 1 or pending.get("neutral")):
            if not pending.get("neutral"):
                self._missing_trial = None
            return
        op = pending["ops"][0]
        short = (op["op"] == "click" or (op["op"] == "tap" and op.get("n",1) == 1)
                 or (op["op"] == "hold" and op.get("ms") is not None and 0 < op["ms"] <= 300))
        duration = self.frame-pending["start"]
        fps = max(1,pending.get("fps",20))
        if (not short or duration <= 0 or duration*1000 > 300*fps
                or (result.get("visual_response") or 0) > .02*pending["before"].shape[0]*pending["before"].shape[1]):
            self._missing_trial = None
            return
        key = (pending["command"], self.epoch, self.crop, duration)
        prior = self._missing_trial
        count = prior[1]+1 if prior and prior[0] == key and self.frame-prior[2] <= 15*self.grid else 1
        self._missing_trial = (key,count,self.frame)
        if count >= 2 and self._calibration is None and self.frame-self._last_calibration >= 30*self.grid:
            self._last_calibration = self.frame
            self._calibration = dict(remaining=2,duration=duration,fps=fps,last_end=None,
                                     epoch=self.epoch,crop=self.crop,until=self.frame+12*self.grid)
            self._missing_trial = None

    def calibration_command(self):
        plan = self._calibration
        if plan is None or self.pending is not None or self.handoff:
            return None
        earliest_end = self.frame + plan["remaining"]*(self.grid+plan["duration"])
        if (plan["epoch"] != self.epoch or plan["crop"] != self.crop or earliest_end > plan["until"]):
            self._calibration = None
            return None
        return "wait %d" % ((plan["duration"]*1000+plan["fps"]-1)//plan["fps"])

    def blocked(self, command):
        return self.bad.get(command, 0) >= 2

    def feedback(self):
        if not self.result:
            return "No completed attributable-action window yet."
        r = self.result
        return (f"Action {r['command']!r}; seq {r['seq']}; epoch {r['scene_epoch']}; "
                f"receipt {r['effective_frame']}; end {r['end_frame']}; "
                f"{r['attributable_action_effect']}: {r['reason']}. "
                "NO_EFFECT concerns observable state only; hidden progress is unknown. "
                "For repeated verified failure, revise the controller's assumption and next bounded action.")


def _be_rgb_int16(rgb):
    """Round and saturate sampled RGB before any gradient arithmetic."""
    np = _BENP
    if rgb.dtype.kind == 'f':
        rgb = np.nan_to_num(np.rint(rgb), copy=False, nan=0, posinf=255, neginf=0)
    if rgb.dtype == np.int16 and int(rgb.view(np.uint16).max(initial=0)) <= 255:
        return rgb
    bounded = rgb if rgb.dtype == np.uint8 else rgb.clip(0, 255)
    return bounded.astype(np.int16, copy=False)


def _be_grid_candidates(cur):
    """Validate two-axis lattice cells, reusing sparse raw RGB differences."""
    np = _BENP
    H, W = cur.shape[:2]
    probes = [(i*0.618033988749895+0.381966011250105)%1.0 for i in range(9)]
    ystart = H*0.12
    xs, ys = [int(p*W) for p in probes], [int(ystart+p*(H-ystart)) for p in probes]

    def signature(d):
        # Equal-magnitude channels retain the first RGB channel's polarity.
        mag = abs(d)
        red, green, blue = mag[..., 0], mag[..., 1], mag[..., 2]
        rg = np.where(red >= green, d[..., 0], d[..., 1])
        return np.where(np.maximum(red, green) >= blue, rg, d[..., 2])

    def projection(indices, axis):
        strip = cur[:, indices, :3] if axis == 0 else cur[indices, :, :3]
        raw = _be_rgb_int16(strip)
        signed = signature(np.diff(raw, axis=axis))
        return signed if axis == 0 else signed.T

    def periodic(signed, start, contrast):
        first = max(1, int(np.ceil(start)))
        votes = np.count_nonzero(signed > contrast, axis=1)
        center, after = votes[first-1:-1], votes[first:]
        before = np.empty_like(center)
        if center.size:
            before[0] = votes[first-2] if first > 1 else 0
            before[1:] = votes[first-1:-2]
        ix = np.flatnonzero((center >= before) & (center > after)
                            & (center > 3*np.minimum(before, after))) + first
        if ix.size < 6:
            return ()
        gap = ix[1:] - ix[:-1]
        ordered = gap.copy()
        left, right = ((gap.size - 1) // 2, gap.size // 2)
        ordered.partition((left, right))
        median = (float(ordered[left]) + float(ordered[right])) * 0.5
        tolerance = max(1.0, 0.25 * median)
        best_length, best_end, run = (1, 0, 1)
        for end, distance in enumerate(gap.tolist(), 1):
            run = run + 1 if distance >= 3 and abs(distance - median) <= tolerance else 1
            if run > best_length:
                best_length, best_end = (run, end)
        return ix[best_end - best_length + 1:best_end + 1] if best_length >= 6 else ()
    base = [projection(xs, 0), projection(ys, 1)]
    aliased = np.count_nonzero(base[0].any(axis=1)) == 2
    if not aliased and all(np.count_nonzero((axis > 2).any(axis=1)) < 6 for axis in base):
        return ()
    recovery, starts = {}, (ystart, 0)
    primary_hits = False
    cached_x = {}
    for phase, contrast in ((0, 22), (0, 2), (1, 22), (1, 2)):
        if phase and contrast == 22:
            if primary_hits or not aliased:
                break
            base[0] = projection([min(x+1, W-1) for x in xs], 0)
        raw = base.copy()
        if contrast not in cached_x:
            cached_x[contrast] = periodic(raw[1], 0, contrast)
        lattice = [periodic(raw[0], ystart, contrast), cached_x[contrast]]
        if not any(map(len, lattice)):
            continue
        primary_hits = True
        for axis in range(2):
            if len(lattice[axis]) >= 6:
                continue
            opposite = lattice[1-axis]
            i = len(opposite)//2
            low, high = opposite[i-1:i+1]
            key = (axis, low, high)
            if key not in recovery:
                recovery[key] = projection(np.linspace(low+1, high-1, min(13, high-low-1), dtype=int), axis)
            raw[axis] = recovery[key]
            lattice[axis] = periodic(raw[axis], starts[axis], contrast)
        gy, gx = lattice
        nr, nc = raw
        if min(len(gy), len(gx)) < 6:
            continue
        nrow, ncol = (len(gy) - 1, len(gx) - 1)
        center_r, center_c = ((nrow - 3) // 2, (ncol - 3) // 2)
        core = [(r, c) for r in range(max(1, center_r), min(nrow - 1, center_r + 3)) for c in range(max(1, center_c), min(ncol - 1, center_c + 3))]
        slots = np.linspace(0, (nrow - 2) * (ncol - 2) - 1, 14, dtype=int)
        extra = [(1 + int(z) // (ncol - 2), 1 + int(z) % (ncol - 2)) for z in slots]
        selected = list(dict.fromkeys(core + extra))[:14]
        ry, cx = np.asarray(selected).T

        def bounded(required, low, high):
            if high - low < 16:
                return np.arange(low, high + 1)
            return np.unique(np.r_[required, np.linspace(low, high, 16 - len(required), dtype=int)])
        rl = bounded(np.unique(np.r_[ry, ry + 1]), 1, len(gy) - 2)
        cl = bounded(np.unique(np.r_[cx, cx + 1]), 1, len(gx) - 2)
        rg = bounded(np.unique(ry), 0, nrow - 1)
        cg = bounded(np.unique(cx), 0, ncol - 1)
        vx = (gx[cg, None] + (gx[cg + 1] - gx[cg])[:, None] * np.array((0.25, 0.5, 0.75))).astype(int)
        vy = (gy[rg, None] + (gy[rg + 1] - gy[rg])[:, None] * np.array((0.25, 0.5, 0.75))).astype(int)
        ry_probe, cx_probe = gy[rl, None, None], gx[None, cl, None]
        rr = (_be_rgb_int16(cur[ry_probe, vx[None, :, :], :3])
              - _be_rgb_int16(cur[ry_probe - 1, vx[None, :, :], :3]))
        cc = (_be_rgb_int16(cur[vy[:, None, :], cx_probe, :3])
              - _be_rgb_int16(cur[vy[:, None, :], cx_probe - 1, :3]))
        horizontal = (signature(rr) > contrast).any(2)
        vertical = (signature(cc) > contrast).any(2)
        if np.median(horizontal.mean(1)) < 0.8 or np.median(vertical.mean(0)) < 0.8:
            continue
        top, bottom = (np.searchsorted(rl, ry), np.searchsorted(rl, ry + 1))
        left, right = (np.searchsorted(cl, cx), np.searchsorted(cl, cx + 1))
        rows, columns = (np.searchsorted(rg, ry), np.searchsorted(cg, cx))
        if not (horizontal[top, columns] & horizontal[bottom, columns] & vertical[rows, left] & vertical[rows, right]).all():
            continue
        y, x = (gy[rl, None], gx[None, cl])
        nw = _be_rgb_int16(cur[y - 1, x - 1, :3])
        ne = _be_rgb_int16(cur[y - 1, x, :3])
        sw = _be_rgb_int16(cur[y, x - 1, :3])
        se = _be_rgb_int16(cur[y, x, :3])

        def edge(a, b):
            return np.median(np.max(abs(a - b), axis=2))

        def line_centers(lines, signed, backwards):
            opposite = np.flatnonzero((signed < -contrast).any(axis=1)) + 1
            if not opposite.size:
                return lines
            indices = opposite.searchsorted(lines)
            if backwards:
                indices -= 1
            in_bounds = (indices >= 0) & (indices < opposite.size)
            delta = opposite[indices.clip(0, opposite.size - 1)] - lines
            max_width = max(3, 0.35 * np.median(np.diff(lines)))
            return lines + np.where(in_bounds & (abs(delta) <= max_width), delta * 0.5, 0)

        gy2 = line_centers(gy, nr, edge(nw, ne) < edge(sw, se))
        gx2 = line_centers(gx, nc, edge(nw, sw) < edge(ne, se))
        boxes = np.column_stack((gx2[cx], gy2[ry], gx2[cx + 1], gy2[ry + 1]))
        centers = (boxes[:, :2] + boxes[:, 2:]) * 999 // (2 * np.array((W, H)))
        packed = np.column_stack((centers, boxes * 999 // (W, H, W, H))).clip(0, 999)
        return tuple(tuple(map(int, b)) for b in packed)
    return ()


def _be_foreground_components(mask):
    """Exact CTL_CELL 8-connectivity for the bounded UI mask, with original tie order."""
    np = _BENP
    yb, xb = np.nonzero(mask)
    if len(yb) < 3:
        return []
    h, w = mask.shape
    C = CTL_CELL
    gh, gw = (h+C-1)//C, (w+C-1)//C
    cy, cx = yb//C, xb//C
    cells = np.zeros((gh, gw), dtype=bool)
    cells[cy, cx] = True
    ys, xs = np.nonzero(cells)
    remaining = int.from_bytes(np.packbits(cells.ravel(), bitorder='little').tobytes(), 'little')
    first_column = ((1 << (gh*gw))-1) // ((1 << gw)-1)
    last_column = first_column << (gw-1)
    component = remaining & -remaining
    while True:
        spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
        spread = (spread | (spread << gw) | (spread >> gw)) & remaining
        if spread == component:
            break
        component = spread
    if component == remaining:
        count = len(xb)
        gx, gy = 1000.0/w, 1000.0/h
        x0, y0, x1, y1 = xb.min(), yb.min(), xb.max(), yb.max()
        return [Blob(int((xb.sum()/count+0.5)*gx), int((yb.sum()/count+0.5)*gy),
                     max(1,int((x1-x0+1)*gx)), max(1,int((y1-y0+1)*gy)), count,
                     int(x0*gx), int(y0*gy), int((x1+1)*gx)-1, int((y1+1)*gy)-1, 0, 0, 0, static=False)]
    labels = np.zeros(gh*gw, dtype=np.int16)
    n = 0
    # This is the same tuple-set traversal used to prioritize equal-sized
    # components in _ctl_blob_pixels, independent of flood expansion order.
    for y, x in set(zip(ys.tolist(), xs.tolist())):
        component = 1 << (y*gw+x)
        if not remaining & component:
            continue
        while True:
            spread = component | ((component & ~first_column) >> 1) | ((component & ~last_column) << 1)
            spread = (spread | (spread << gw) | (spread >> gw)) & remaining
            if spread == component:
                break
            component = spread
        remaining ^= component
        n += 1
        while component:
            bit = component & -component
            labels[bit.bit_length()-1] = n
            component ^= bit
    lb = labels[cy*gw+cx]
    cnt = np.bincount(lb, minlength=n+1)
    order = [int(i) for i in (-cnt[1:]).argsort(kind='stable')+1 if cnt[i] >= 3][:14]
    if not order:
        return []
    sx = np.bincount(lb, weights=xb, minlength=n+1)
    sy = np.bincount(lb, weights=yb, minlength=n+1)
    x0, y0 = np.full(n+1, w), np.full(n+1, h)
    x1, y1 = np.zeros(n+1, int), np.zeros(n+1, int)
    np.minimum.at(x0, lb, xb)
    np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb)
    np.maximum.at(y1, lb, yb)
    gx, gy = 1000.0/w, 1000.0/h
    return [Blob(int((sx[i]/cnt[i]+0.5)*gx), int((sy[i]/cnt[i]+0.5)*gy),
                 max(1,int((x1[i]-x0[i]+1)*gx)), max(1,int((y1[i]-y0[i]+1)*gy)), int(cnt[i]),
                 int(x0[i]*gx), int(y0[i]*gy), int((x1[i]+1)*gx)-1, int((y1[i]+1)*gy)-1,
                 0, 0, 0, static=False) for i in order]


def _be_normalize_box(box, sx, sy, width, height):
    left, top, right, bottom = box
    x0, x1 = left * sx * 999, right * sx * 999
    y0, y1 = top * sy * 999, bottom * sy * 999
    return ((x0+x1) // (2*width), (y0+y1) // (2*height),
            x0 // width, y0 // height, x1 // width, y1 // height)


def _be_rectangle_scan(dv, dh, hud, min_width, min_height, sx, sy, W, H, percent, relaxed, peaks):
    np = _BENP
    axes = []
    for gradient, start, minimum, scale, extent, low, high in (
        (dv, max(0, hud-1), min_width, sy, H, 22, 480),
        (dh.T, 0, min_height, sx, W, 32, 520),
    ):
        edges = gradient > percent
        lines = peaks(edges, start, (percent*minimum+99)//100)
        delta = (lines-lines[:, None]) * (scale*999)
        lo, hi = np.nonzero((delta >= max(3*scale*999, low*extent)) & (delta <= high*extent))
        if not lo.size:
            return ()
        axes.append((edges[lines-1], lines, lo, hi))
    (row_edges, rows, ri, rj), (col_edges, cols, ci, cj) = axes
    t, b, l, r = rows[ri], rows[rj], cols[ci], cols[cj]
    width, height = r-l+1, b-t+1

    def check(edges, lines, lo, hi, start, end):
        prefix = edges.cumsum(axis=1, dtype=np.int16)
        counts = prefix[:, end] - prefix[:, start-1]
        support = 100*counts >= percent*(end-start+1)
        starts = support.copy()
        starts[1:] &= ~support[:-1] | ((lines[1:]-lines[:-1]) > 1)[:, None]
        elapsed = starts.cumsum(axis=0, dtype=np.int16)
        return counts, support[lo] & support[hi] & (elapsed[hi]-elapsed[lo]-starts[hi] <= relaxed)

    hc, horizontal = check(row_edges, rows, ri, rj, l, r)
    nh, nw = (height-1)*(sy*W), (width-1)*(sx*H)
    horizontal &= (10*nw >= 3*nh[:, None]) & (2*nw <= 19*nh[:, None])
    live = np.flatnonzero(horizontal.any(axis=1))
    if not live.size:
        return ()
    vc, vertical = check(col_edges, cols, ci, cj, t[live], b[live])
    active, j = np.nonzero(horizontal[live] & vertical.T)
    if not active.size:
        return ()
    i = live[active]
    if len(i) > 1:
        dy, dx = height[i]-1, width[j]-1
        hmin = np.minimum(hc[ri[i], j], hc[rj[i], j])
        vmin = np.minimum(vc[ci[j], active], vc[cj[j], active])
        strong = (4*hmin >= 3*np.maximum(1, dx-relaxed)) & (4*vmin >= 3*np.maximum(1, dy-relaxed))
        order = np.lexsort((-(dy*dx), -strong.astype(int)))
        i, j = i[order], j[order]
    return l[j].tolist(), t[i].tolist(), r[j].tolist(), b[i].tolist()


def be_ui_candidates(cur):
    """Shared bounded gradients, validated grid cells, vector rectangles and foreground."""
    if cur is None or getattr(cur, 'ndim', 0) != 3 or cur.shape[2] < 3 or min(cur.shape[:2]) < 3:
        return ()
    H, W = cur.shape[:2]
    sy, sx = (H + 63) // 64, (W + 95) // 96
    np = _BENP
    sub = _be_rgb_int16(cur[::sy, ::sx, :3])
    sh = sub.shape[0]
    hud = sh * 12 // 100
    dv, dh = _rgb_abs_max(sub[1:], sub[:-1]), _rgb_abs_max(sub[:, 1:], sub[:, :-1])
    grid = _be_grid_candidates(cur)
    if grid:
        return grid

    def dedup(boxes, packed=False):
        out = []
        for box in boxes:
            b = tuple(box) if packed else _be_normalize_box(box, sx, sy, W, H)
            if any(abs(b[0]-p[0]) <= 35 and abs(b[1]-p[1]) <= 35 for p in out):
                continue
            out.append(b)
            if len(out) == 10:
                break
        return out

    min_width = max(3, (32*W+sx*999-1)//(sx*999))+1
    min_height = max(3, (22*H+sy*999-1)//(sy*999))+1

    def peaks(edges, start, lower):
        edges = edges[start:]
        counts = edges.sum(1)
        if counts.max(initial=0) < lower:
            return np.empty(0, dtype=np.intp)
        counts[:-1] *= (edges[:-1] != edges[1:]).any(1)
        top = (-counts).argsort(kind='stable')[:12]
        return np.sort(top[counts[top] >= lower]) + start + 1

    scan_args = (dv, dh, hud, min_width, min_height, sx, sy, W, H)
    strict = _be_rectangle_scan(*scan_args, 34, False, peaks)
    first = dedup(zip(*strict))
    if len(first) >= 3:
        return tuple(first)
    relaxed = _be_rectangle_scan(*scan_args, 22, True, peaks)
    ordered = (box for batch in (relaxed, strict) for box in zip(*batch))
    second = dedup(ordered) if relaxed else first
    if len(second) >= 3:
        return tuple(second)
    q = sub[hud::2, ::2]
    code = ((q[..., 0] >> 4) << 8) | ((q[..., 1] >> 4) << 4) | (q[..., 2] >> 4)
    histogram = np.bincount(code.ravel(), minlength=4096)
    modal = histogram.argmax()
    # Only a pixel outside the modal 16-level bin can exceed distance 22.
    if code.size - histogram[modal] < 3:
        return tuple(second)
    bg = q[code == modal].mean(0).astype(np.int16)
    distance = _BENP.maximum(_BENP.maximum(abs(q[...,0]-bg[0]), abs(q[...,1]-bg[1])), abs(q[...,2]-bg[2]))
    blobs = []
    for b in _be_foreground_components(distance > 22):
        if not (20 <= b.w <= 520 and 16 <= b.h <= 480 and .25 <= b.w/float(b.h) <= 10):
            continue
        area = b.w*q.shape[1]/1000. * b.h*q.shape[0]/1000.
        if b.n < max(3, .12*area):
            continue
        ys0 = [(hud*1000+v*(sh-hud))*999//(sh*1000) for v in (b.y, b.y0, b.y1)]
        blobs.append((min(999,b.x), ys0[0], min(999,b.x0), ys0[1], min(999,b.x1), ys0[2]))
    return tuple(dedup(second + blobs, packed=True)) if blobs else tuple(second)

"""[提案] Notebook integration; installed only by GGA_BORROWED_EYES_CTL=1."""
BE_HELP = """
Host interfaces (screen-derived proposals, never game internals):
s.ui_buttons: up to 14 candidate center pairs (x,y), each coordinate on 0..999.
s.unblocked_dirs: only directions with a completed, calibrated attributable displacement.
s.grid_explore_step(): one bounded direction tap; rotates after verified NO_EFFECT.
s.step_macro(cmds): 3..8 single-command steps, each <=300ms; host advances only after
the step's receipt and complete interval. It hands back on verified blockage,
interruption, completion, or an 8-second TTL. Repeated calls retain its cursor.
s.request_handoff(reason): finish the active program, release inputs, ask Coach.
Unknown evidence never bans an action. Pixel motion is not a score/progress claim.
"""

_be_ui_cache = None
_be_ui_cache_last_hit = False


def be_production_ui_cache_clear():
    global _be_ui_cache, _be_ui_cache_last_hit
    _be_ui_cache = None
    _be_ui_cache_last_hit = False


def be_production_ui_episode(obs, host):
    info = getattr(obs, 'info', None) or {}
    return (info.get('scene_epoch'), info.get('reset_epoch'), host.epoch)


def be_production_ui_visual_id(obs, cur, frame_hashes):
    if cur is None:
        return None
    digest = (frame_hashes or {}).get(int(obs.frame))
    if digest:
        return ('jpeg', digest)
    # C-order bytes alone can alias a different shape or dtype.
    return ('pixels', tuple(cur.shape), cur.dtype.str, cur.tobytes())


def be_production_ui_candidates(cur, *, episode, crop, visual_id):
    """UI candidates only; ledger click cooling remains in observe()."""
    global _be_ui_cache, _be_ui_cache_last_hit
    if cur is None:
        _be_ui_cache_last_hit = False
        return ()
    key = (episode, crop, visual_id, tuple(cur.shape), cur.dtype.str)
    if _be_ui_cache is not None and _be_ui_cache['key'] == key:
        _be_ui_cache_last_hit = True
        return _be_ui_cache['buttons']
    _be_ui_cache_last_hit = False
    buttons = be_ui_candidates(cur)
    _be_ui_cache = dict(key=key, buttons=buttons)
    return buttons


def _be_after_view(self, obs, frame, frame_hashes):
    h = self._be_host
    crop = tuple(self.fbox or (0, 0, *frame.size))
    episode = be_production_ui_episode(obs, h)
    visual = be_production_ui_visual_id(obs, self.ctl_vnow, frame_hashes)
    return be_production_ui_candidates(
        self.ctl_vnow, episode=episode, crop=crop, visual_id=visual)


"""Borrowed Eyes r4: pair-interact and work/shop bounded cycles (overlay after C2 integration)."""

import os

_R4_BE_HELP = """
r4 host cycles (GGA_EYES_R4=1, bounded, one proposal per call):
s.pair_interact_cycle(sources=None, targets=None, end_btn=None, use_drag=False):
  Ordinary (x,y) points keep point semantics on the 0..999 screenshot grid.
  Select visible candidates in a y band explicitly: {"yband":[lo,hi]} or ("yband",lo,hi).
  A list/tuple of these selectors is accepted; empty explicit selectors select no points.
  Without role selectors, use bounded geometric pairs; screen height never implies a game role.
  A returned command is only a proposal. Host send/receipt binds its command, sequence, epoch and crop.
  Unknowns advance without negative penalties; end_btn requires this target/drag's confirmed EFFECT.
s.work_and_shop_cycle(primary_cmd, shop_buttons=None, work_burst=8):
  Work counts only actual emitted operations; clicks allows 1..20.
  Settled unknown shops advance once and resume work without cooldown; unsent shops retry the same point.
  Confirmed NO_EFFECT cools only that exact point for 15 decision grids.
An exhausted pair sweep hands back explicitly. Empty candidates produce no click or negative evidence.
"""

_R4_MAX_UI = 14
_R4_SHOP_COOLDOWN_GRIDS = 15
_R4_TARGET_Y0 = 250
_R4_TARGET_Y1 = 650
_R4_GRID_CELL = 35


def _r4_reset_host(h):
    if h is None:
        return
    h._r4 = None
    if hasattr(h, "_r4_shop_cd"):
        h._r4_shop_cd.clear()
    h._r4_proposal = None


def _r4_bucket(h, key):
    root = getattr(h, "_r4", None)
    if root is None:
        root = {}
        h._r4 = root
    if key not in root:
        root[key] = {}
    return root[key]


def _r4_int(v, default=None):
    if isinstance(v,bool):
        return default
    try:
        return int(round(float(v)))
    except (TypeError,ValueError,OverflowError):
        return default


def _r4_is_point(item):
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        return False
    a, b = _r4_int(item[0]), _r4_int(item[1])
    if a is None or b is None:
        return False
    return 0 <= a <= 999 and 0 <= b <= 999


def _r4_is_yband(item):
    return _r4_yband(item) is not None


def _r4_norm_buttons(buttons):
    if not isinstance(buttons,(list,tuple)):
        return []
    out=[]
    for b in buttons[:_R4_MAX_UI]:
        if not isinstance(b,(list,tuple)) or len(b)<2:
            continue
        x,y=_r4_int(b[0]),_r4_int(b[1])
        if x is not None and y is not None and 0<=x<=999 and 0<=y<=999:
            out.append((x,y))
    return sorted(set(out),key=lambda p:(p[1],p[0]))


def _r4_expand_spec(spec, buttons):
    if _r4_yband(spec) is not None or _r4_is_point(spec):
        spec=(spec,)
    if not isinstance(spec,(list,tuple)):
        return []
    out=[]
    for item in spec[:_R4_MAX_UI]:
        if _r4_is_point(item):
            points=[(_r4_int(item[0]),_r4_int(item[1]))]
        else:
            band=_r4_yband(item)
            points=[p for p in _r4_norm_buttons(buttons) if band[0]<=p[1]<=band[1]] if band else []
        for point in points:
            if point not in out:
                out.append(point)
            if len(out)>=_R4_MAX_UI:
                return out
    return out


def _r4_grid_cell_key(p, origin=(0,0)):
    return ((p[0]-origin[0])//_R4_GRID_CELL,(p[1]-origin[1])//_R4_GRID_CELL)


def _r4_grid_by_cell(pts):
    if not pts:
        return {}
    origin=(min(p[0] for p in pts),min(p[1] for p in pts))
    buckets={}
    for point in pts:
        buckets.setdefault(_r4_grid_cell_key(point,origin),[]).append(point)
    return {cell:min(points,key=lambda p:(p[0]-origin[0]-(cell[0]+.5)*_R4_GRID_CELL)**2
                     +(p[1]-origin[1]-(cell[1]+.5)*_R4_GRID_CELL)**2)
            for cell,points in buckets.items()}


def _r4_grid_points_adjacent(a, b, origin=(0,0)):
    ca,cb=_r4_grid_cell_key(a,origin),_r4_grid_cell_key(b,origin)
    return abs(ca[0]-cb[0])+abs(ca[1]-cb[1])==1


def _r4_grid_adjacent_edges(buttons):
    """Nearest visible right/down neighbours; no assumed normalized cell pitch."""
    pts = _r4_norm_buttons(buttons)
    if len(pts) < 2:
        return []
    edges = []
    for a in sorted(pts):
        right = [b for b in pts if b[1] == a[1] and b[0] > a[0]]
        down = [b for b in pts if b[0] == a[0] and b[1] > a[1]]
        neighbours = right or down
        if neighbours:
            b = min(neighbours, key=lambda p: (p[0]-a[0])**2+(p[1]-a[1])**2)
            edges.append((a, b))
    if edges:
        return edges[:_R4_MAX_UI]
    # With no observed axis structure, propose nearest points without claiming
    # an inferred lattice or inventing unobserved intermediate cell centres.
    seen = set()
    for a in pts:
        b = min((p for p in pts if p != a),
                key=lambda p: ((p[0]-a[0])**2+(p[1]-a[1])**2, p[1], p[0]))
        pair = tuple(sorted((a, b), key=lambda p: (p[1], p[0])))
        if pair not in seen:
            seen.add(pair)
            edges.append(pair)
    return edges[:_R4_MAX_UI]


def _r4_board_shaped_defaults(buttons):
    # No absolute screen band implies a game role. With no explicit role
    # selectors, use the same bounded geometric pairs at every screen position.
    return len(_r4_norm_buttons(buttons))>=2


def _r4_overlap_same_grid(srcs, tgts):
    if not srcs or not tgts:
        return False
    points=srcs+tgts
    origin=(min(p[0] for p in points),min(p[1] for p in points))
    return bool({_r4_grid_cell_key(p,origin) for p in srcs}
                & {_r4_grid_cell_key(p,origin) for p in tgts})


def _r4_explicit_adjacent_edges(srcs, tgts):
    """Role-filtered consecutive visible row/column points, at any cell pitch."""
    rows, cols, adjacent = {}, {}, set()
    for point in sorted(set(srcs + tgts)):
        rows.setdefault(point[1], []).append(point)
        cols.setdefault(point[0], []).append(point)
    for line in list(rows.values()) + list(cols.values()):
        for a, b in zip(line, line[1:]):
            adjacent.add((a, b))
            adjacent.add((b, a))
    return [(s, t) for s in srcs for t in tgts if (s, t) in adjacent][:_R4_MAX_UI]


def _r4_default_sources(buttons):
    edges=_r4_grid_adjacent_edges(buttons)
    return [edge[0] for edge in edges]


def _r4_default_targets(buttons):
    edges=_r4_grid_adjacent_edges(buttons)
    return [edge[1] for edge in edges]


def _r4_resolve_role(spec, buttons, role):
    if spec is not None:
        out = _r4_expand_spec(spec, buttons)
        return out if out else []
    if role == "source":
        return _r4_default_sources(buttons)
    return _r4_default_targets(buttons)


def _r4_click_cmd(x, y):
    return "click %d %d" % (_r4_int(x), _r4_int(y))


def _r4_settled_effect(h, expect_cmd, expect_seq, state=None):
    if h is None or not expect_cmd:
        return "unresolved"
    if expect_seq is None:
        return "unsent"
    p = getattr(h,"pending",None)
    if p and p.get("seq") == expect_seq:
        return "wait"
    r = getattr(h,"result",None)
    if (not isinstance(r,dict) or r.get("command") != expect_cmd or r.get("seq") != expect_seq
            or r.get("scene_epoch") != h.epoch):
        return "unresolved"
    if state and (r.get("scene_epoch") != state.get("sent_epoch")
                  or r.get("crop_box") != state.get("sent_crop")):
        return "unresolved"
    if r.get("input_accepted") is not True:
        return "rejected"
    if not r.get("completed"):
        return "insufficient"
    return {"EFFECT":"effect","NO_EFFECT":"no_effect",
            "INSUFFICIENT_EVIDENCE":"insufficient"}.get(r.get("attributable_action_effect"),"unresolved")


def _r4_drag_supported():
    try:
        ops = parse_program("drag 0 0 1 1")
    except Exception:
        return False
    return (
        len(ops) == 1
        and isinstance(ops[0], dict)
        and ops[0].get("op") == "drag"
        and ops[0].get("xy")
        and ops[0].get("xy2")
    )


def _r4_record_send(h, st, cmd):
    # A returned string is a proposal. Only EvidenceLedger.begin binds actual send.
    st["last_cmd"],st["last_seq"] = cmd,None
    st["after_seq"] = h.seq
    st["proposed_at"] = h.frame
    h._r4_proposal = dict(state=st,command=cmd,after_seq=h.seq,epoch=h.epoch,crop=h.crop)


def _r4_clear_pending(st, phase_next):
    st["phase"] = phase_next
    st["last_cmd"] = None
    st["last_seq"] = None


def _r4_pair_clear_frozen(st):
    st.pop("pair_tx", None)
    st.pop("pair_ty", None)


def pair_interact_cycle(self, sources=None, targets=None, end_btn=None, use_drag=False):
    h = getattr(self,"_be_host",None)
    if h is None or h.handoff or h.pending:
        return ""
    st = _r4_bucket(h,"pair")
    phase = st.get("phase","source")
    if st.get("last_cmd"):
        seq = st.get("last_seq")
        gate = _r4_settled_effect(h,st["last_cmd"],seq,st)
        if gate == "wait":
            return ""
        r = h.result if isinstance(h.result,dict) else {}
        accepted_complete = bool(r.get("input_accepted") is True and r.get("completed")
                                 and gate in ("effect","no_effect","insufficient"))
        if phase == "source" and accepted_complete:
            _r4_clear_pending(st,"target")
        elif phase in ("target","drag") and gate == "effect":
            st["target_success_seq"] = seq
            if _r4_is_point(end_btn):
                _r4_clear_pending(st,"end")
            else:
                _r4_pair_finished(st)
        else:
            _r4_pair_finished(st,attempted=gate != "unsent")
        phase = st.get("phase","source")
    if phase == "target":
        frozen = st.get("pair")
        if not frozen:
            _r4_pair_finished(st)
            return ""
        cmd = _r4_click_cmd(*frozen[1])
        _r4_record_send(h,st,cmd)
        return cmd
    if phase == "end":
        if (not _r4_is_point(end_btn) or st.get("target_success_seq") is None
                or st.get("end_sent_for") == st.get("target_success_seq")):
            _r4_pair_finished(st)
            return ""
        cmd = _r4_click_cmd(*end_btn)
        _r4_record_send(h,st,cmd)
        return cmd
    buttons = tuple(getattr(self,"ui_buttons",()) or ())
    srcs = _r4_resolve_role(sources,buttons,"source")
    tgts = _r4_resolve_role(targets,buttons,"target")
    if sources is None and targets is None and _r4_board_shaped_defaults(buttons):
        choices = _r4_grid_adjacent_edges(buttons)
    elif sources is not None and targets is not None and _r4_overlap_same_grid(srcs,tgts):
        choices = _r4_explicit_adjacent_edges(srcs,tgts)
    else:
        choices = [(s,t) for s in srcs for t in tgts if s != t][:_R4_MAX_UI*_R4_MAX_UI]
    if not choices:
        return ""
    st.setdefault("sweep_budget", len(choices))
    tried = set(st.get("attempted", ()))
    available = [(pair, _r4_pair_identity(st, pair, h.crop)) for pair in choices]
    available = [(pair, identity) for pair, identity in available if identity not in tried]
    if st.get("attempts", 0) >= st["sweep_budget"]:
        available = []
    if not available:
        h.handoff = "r4 pair completed one candidate sweep"
        return ""
    ((sx,sy),(tx,ty)), st["pair_identity"] = available[0]
    st["pair"] = ((sx,sy),(tx,ty))
    st["pair_tx"],st["pair_ty"] = tx,ty
    if use_drag and _r4_drag_supported():
        cmd = "drag %d %d %d %d" % (sx,sy,tx,ty)
        parsed = parse_program(cmd)
        if len(parsed)==1 and parsed[0].get("op")=="drag":
            st["phase"] = "drag"
            cmd=fmt_program(parsed)
            _r4_record_send(h,st,cmd)
            return cmd
    st["phase"] = "source"
    cmd = _r4_click_cmd(sx,sy)
    _r4_record_send(h,st,cmd)
    return cmd


def _r4_shop_points(shop_buttons, ui_buttons):
    if shop_buttons is None:
        return _r4_norm_buttons(ui_buttons)
    return _r4_expand_spec(shop_buttons,ui_buttons)


def _r4_shop_cooldown_touch(self, h, cd):
    h._r4_shop_cd = cd
    setattr(self, "_r4_shop_cooldown_until", dict(cd))


def _r4_next_shop(shops, start_i, cd, now):
    n = len(shops)
    for off in range(n):
        i = (start_i + off) % n
        cmd = _r4_click_cmd(shops[i][0], shops[i][1])
        if cd.get(cmd, 0) > now:
            continue
        return i, cmd
    return None, None


def work_and_shop_cycle(self, primary_cmd, shop_buttons=None, work_burst=8):
    h = getattr(self,"_be_host",None)
    if h is None or h.handoff or h.pending or not isinstance(primary_cmd,str):
        return ""
    try:
        ops=parse_program(primary_cmd)
        if len(ops)!=1 or ops[0]["op"] not in ("tap","click","clicks","wait","hold"):
            return ""
        if ops[0]["op"]=="clicks" and not 1<=ops[0].get("n",0)<=20:
            return ""
        burst=max(1,min(int(work_burst),8))
        command=fmt_program(ops)
    except (TypeError,ValueError,OverflowError,KeyError):
        return ""
    ui=tuple(getattr(self,"ui_buttons",()) or ())
    shops=_r4_shop_points(shop_buttons,ui)
    st=_r4_bucket(h,"shop")
    now=int(h.frame); grid=max(1,int(h.grid or 4))
    cd={k:v for k,v in (getattr(h,"_r4_shop_cd",{}) or {}).items() if v>now}
    _r4_shop_cooldown_touch(self,h,cd)
    if st.get("last_cmd"):
        last_cmd,phase=st["last_cmd"],st.get("phase")
        gate=_r4_settled_effect(h,last_cmd,st.get("last_seq"),st)
        if gate=="wait":
            return ""
        _r4_clear_pending(st,phase)
        if phase=="shop" and gate!="unsent":
            st["shop_i"]=st.get("shop_i",0)+1
            if gate=="no_effect":
                cd[last_cmd]=now+_R4_SHOP_COOLDOWN_GRIDS*grid
                _r4_shop_cooldown_touch(self,h,cd)
            st["work_left"]=burst
            st["phase"]="work"
            # Settled unknowns resume work without penalty; unsent proposals retain the shop cursor.
    if st.get("primary")!=command:
        st["primary"],st["work_left"],st["phase"]=command,burst,"work"
    if st.get("work_left") is None:
        st["work_left"],st["phase"]=burst,"work"
    if st.get("phase")=="work" and st["work_left"]>0:
        _r4_record_send(h,st,command)
        return command
    if shops:
        index,cmd=_r4_next_shop(shops,st.get("shop_i",0)%len(shops),cd,now)
        if cmd is not None:
            st["shop_i"],st["phase"]=index,"shop"
            _r4_record_send(h,st,cmd)
            return cmd
    st["work_left"],st["phase"]=burst,"work"
    _r4_record_send(h,st,command)
    return command


def _be_action_identity(action):
    payload = next((getattr(action,name) for name in ("arguments","payload","params","args")
                    if isinstance(getattr(action,name,None),dict)), {})
    return dict(tool=action.tool, params=json.loads(json.dumps(payload,sort_keys=True)))


def _be_representation_complete(action, ops, fps=20):
    if action.tool == "sequence":
        counts = {"click":3,"move":1,"drag":10,"hold":1,"wait":1}
        expected = sum((1+2*o.get("n",0) if o["op"] == "clicks" else
                        2*o.get("n",1) if o["op"] == "tap" else
                        2*len(o.get("text","")) if o["op"] == "type" else
                        counts.get(o["op"],1000000)) for o in ops)
        steps = _be_action_identity(action)["params"].get("steps",())
        def requested_ms(op,index):
            kind=op["op"]
            if kind=="click": return 110
            if kind=="clicks": return 20+60*op["n"]
            if kind=="tap": return 110*op.get("n",1)
            if kind=="move": return max(40,op.get("ms",0))
            if kind=="drag": return 360
            if kind=="hold": return op["ms"] if op.get("ms") is not None else (TRAIL_HOLD_MS if index==len(ops)-1 else 300)
            if kind=="wait": return op["ms"]
            if kind=="type": return 80*len(op.get("text",""))
            return -1000000
        wanted=sum(requested_ms(op,i) for i,op in enumerate(ops))
        observed=sum(s.get("duration_ms",s.get("duration_frames",0)*1000/max(1,fps)) for s in steps)
        keys={k for s in steps for k in s.get("keys",())}
        buttons={b for s in steps for b in s.get("buttons",())}
        for op in ops:
            if op["op"]=="tap" and op["key"] not in keys: return False
            if op["op"]=="hold" and (not set(op["keys"])<=keys or not set(op["buttons"])<=buttons): return False
            if op["op"] in ("click","clicks","drag") and op.get("b","left") not in buttons: return False
        return len(steps)>=expected+1 and abs(observed-wanted)<.001
    if len(ops) != 1:
        return False
    op = ops[0]
    return ((op["op"] == "click" and action.tool == "click")
            or (op["op"] == "tap" and op.get("n",1) == 1 and action.tool == "press_key")
            or (op["op"] == "drag" and action.tool == "drag")
            or (op["op"] == "move" and not op.get("ms") and action.tool == "move")
            or (op["op"] == "wait" and action.tool == "wait")
            or (op["op"] == "hold" and action.tool == "hold_keys"))


def _be_receipt_identity_matches(pending, receipt):
    # SDK 1.3 evidence has no seq/command. Local seq belongs to the actual
    # non-skip action; optional explicit identity is checked if a runner adds it.
    if "command" in receipt and receipt["command"] != pending["command"]:
        return False
    if "host_seq" in receipt and receipt["host_seq"] != pending["seq"]:
        return False
    if receipt.get("tool") == pending["tool"]:
        for key in ("arguments","params","payload"):
            if key in receipt and receipt[key] != pending["action_identity"]["params"]:
                return False
    return True


def _r4_bind_sent(host, pending):
    proposal = getattr(host,"_r4_proposal",None)
    if not proposal:
        return
    host._r4_proposal = None
    st = proposal["state"]
    if (proposal["command"] != pending["command"] or proposal["after_seq"] != pending["seq"]-1
            or proposal["epoch"] != pending["epoch"] or proposal["crop"] != pending["crop"]):
        return
    st["last_seq"] = pending["seq"]
    st["sent_epoch"],st["sent_crop"] = pending["epoch"],pending["crop"]
    pending["cycle_kind"] = ("shop" if st is (getattr(host,"_r4",{}) or {}).get("shop")
                              and st.get("phase")=="shop" else "other")
    if st.get("phase") == "work":
        st["work_left"] = max(0,st.get("work_left",0)-1)
    if st.get("phase") == "end":
        st["end_sent_for"] = st.get("target_success_seq")


def _r4_pair_finished(st, attempted=True):
    pair = st.get("pair")
    if pair is not None and attempted:
        st.setdefault("attempted", []).append(st.get("pair_identity", pair))
        st["attempts"] = st.get("attempts", 0) + 1
    st.pop("pair",None)
    st.pop("pair_identity",None)
    st.pop("target_success_seq",None)
    st.pop("end_sent_for",None)
    _r4_pair_clear_frozen(st)
    _r4_clear_pending(st,"source")


def _r4_yband(item):
    if isinstance(item,dict) and set(item)=={"yband"}:
        band=item["yband"]
    elif isinstance(item,(list,tuple)) and len(item)==3 and item[0]=="yband":
        band=item[1:]
    else:
        return None
    if not isinstance(band,(list,tuple)) or len(band)!=2:
        return None
    low,high=_r4_int(band[0]),_r4_int(band[1])
    return (low,high) if low is not None and high is not None and 0<=low<=high<=999 else None

def _be_pointer_local_mask(shape, points):
    """Union of +/-14% pointer rectangles on the current evidence image.

    Normalized coordinates use the Compiler's endpoint mapping: nearest integer
    round(v*(side-1)/999). Each half-span is ceil(0.14*side) pixels; both endpoints
    are included, clipped to the image. Overlapping drag regions count once.
    """
    height, width = shape
    local = _BENP.zeros((height, width), dtype=bool)
    rx, ry = int(_BENP.ceil(0.14*width)), int(_BENP.ceil(0.14*height))
    for x, y in points:
        cx, cy = round(x*(width-1)/999), round(y*(height-1)/999)
        local[max(0,cy-ry):min(height,cy+ry+1),
              max(0,cx-rx):min(width,cx+rx+1)] = True
    return local


def _decode_rgb(raw):
    """One full image decode; derived PIL/NumPy representations share its pixels.

    Only frames created here are treated as immutable inside the perception
    pipeline.  Ordinary caller-owned PIL images retain uncached behavior.
    """
    image = Image.open(io.BytesIO(raw))
    image.load()
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image._r21_decoded = True
    return image


def _rgb_abs_max(a, b):
    """Exact three-channel abs-difference maximum, including input dtype rules."""
    a, b = _np.asarray(a), _np.asarray(b)
    result = _np.abs(a[..., 0] - b[..., 0])
    if _np.ndim(result) == 0:
        return _np.maximum(_np.maximum(result, _np.abs(a[..., 1] - b[..., 1])), _np.abs(a[..., 2] - b[..., 2]))
    _np.maximum(result, _np.abs(a[..., 1] - b[..., 1]), out=result)
    _np.maximum(result, _np.abs(a[..., 2] - b[..., 2]), out=result)
    return result


def _small_jpeg(raw):
    """A history endpoint uses the identical full-decode luminance pipeline."""
    return _small(_decode_rgb(raw))


def _small_motion(agent, obs, frame):
    """Identical bytes short-circuit before history decoding, with exact endpoints."""
    previous = agent.prev_small
    prior_raw = getattr(agent, '_prev_obs_bytes', None)
    if previous is not None and obs.image == prior_raw:
        small = previous
        if getattr(frame, '_r21_decoded', False):
            frame._r21_small = small
    else:
        small = _small(frame)
    delta = 1.0 if previous is None else float(np.abs(small - previous).mean())
    motion = 0.0
    recent = list(getattr(obs, 'frames', None) or [])
    if len(recent) >= 2:
        a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
        # Equality is tested before either endpoint can take a decoding path.
        if a and b and a != b:
            def endpoint(raw):
                if raw == obs.image:
                    return small
                if previous is not None and raw == prior_raw:
                    return previous
                return _small_jpeg(raw)
            motion = float(np.abs(endpoint(b) - endpoint(a)).mean())
    active = max(delta, motion) if previous is not None else 1.0
    agent._prev_obs_bytes = obs.image if isinstance(obs.image,bytes) else bytes(obs.image)
    return small, delta, motion, active


_be_frame_hash_cache = _collections.OrderedDict()


def be_frame_hash_cache_clear():
    _be_frame_hash_cache.clear()


def _frame_rgb(frame):
    """The one uint8 NumPy RGB materialization of an owned decoded frame."""
    if isinstance(frame, _np.ndarray):
        return frame
    owned = getattr(frame, '_r21_decoded', False)
    cached = getattr(frame, '_r21_rgb', None) if owned else None
    if cached is None:
        cached = _np.asarray(frame if frame.mode == 'RGB' else frame.convert('RGB'))
        if owned:
            cached.flags.writeable = False
            frame._r21_rgb = cached
    return cached


def _evidence_pixels(frame, fbox=None):
    """Original evidence area statistics: exact box reduction then bilinear.

    The PIL image is already RGB-decoded.  This performs no JPEG open/load and
    never reads the max-contrast tracker representation.
    """
    owned = getattr(frame, '_r21_decoded', False)
    key = tuple(fbox) if fbox else None
    cache = getattr(frame, '_r21_evidence', {}) if owned else {}
    if key in cache:
        return cache[key]
    if isinstance(frame, _np.ndarray):
        frame = Image.fromarray(frame)
    # Integer in-bounds box reduction equals crop then reduce, without the full crop copy.
    box = tuple(map(int, key)) if (frame.mode == "RGB" and key and len(key) == 4
        and all(isinstance(v, (int, _BENP.integer)) and not isinstance(v, bool) for v in key)) else None
    valid = box is not None and 0 <= box[0] < box[2] <= frame.width and 0 <= box[1] < box[3] <= frame.height
    factor = max(1, min(box[2]-box[0], box[3]-box[1]) // 80) if valid else 1
    if factor > 1:
        reduced = frame.reduce(factor, box=box)
    else:
        cur = frame if not fbox or tuple(fbox) == (0, 0, *frame.size) else frame.crop(fbox)
        factor = max(1, min(cur.size) // 80)
        reduced = cur if factor == 1 else cur.reduce(factor)
    resized = reduced if reduced.size == (112, 80) else reduced.resize((112, 80), Image.Resampling.BILINEAR)
    pixels = _BENP.asarray(resized, dtype=_BENP.int16)
    if owned:
        if len(cache) >= 4:
            cache = {}
        pixels.flags.writeable = False
        cache[key] = pixels
        frame._r21_evidence = cache
    return pixels


def _ctl_blob_pixels(yb, xb, shape, limit=40, min_n=1, img=None, static=None):
    """8-connected CTL_CELL components from one already grouped pixel bucket.

    A NumPy union-find hooks larger component roots to smaller roots, then
    compresses all parents in parallel. Labels are finally ordered by the
    original tuple-set seed traversal, preserving equal-size blob ties.
    """
    h, w = shape
    if not len(yb):
        return []
    C = CTL_CELL
    gh, gw = -(-h // C), -(-w // C)
    cm = _np.zeros((gh, gw), dtype=bool)
    cy, cx = yb // C, xb // C
    cm[cy, cx] = True
    ys, xs = _np.nonzero(cm)
    size = len(ys)
    lab = _np.zeros(cm.shape, dtype=_np.int32)
    lab[ys, xs] = _np.arange(1, size + 1, dtype=_np.int32)
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:]),
                 (lab[:-1, :-1], lab[1:, 1:]), (lab[:-1, 1:], lab[1:, :-1])):
        joined = (a != 0) & (b != 0)
        left.append(a[joined]); right.append(b[joined])
    edge_a, edge_b = _np.concatenate(left), _np.concatenate(right)
    parent = _np.arange(size + 1, dtype=_np.int32)
    while len(edge_a):
        a, b = parent[edge_a], parent[edge_b]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        _np.minimum.at(parent, _np.maximum(a, b), _np.minimum(a, b))
        while True:
            compressed = parent[parent]
            if _np.array_equal(compressed, parent):
                break
            parent = compressed
    seeds = _np.asarray(list(set(zip(ys.tolist(), xs.tolist()))), dtype=_np.intp)
    in_seed_order = parent[lab[seeds[:,0], seeds[:,1]]]
    components, first = _np.unique(in_seed_order, return_index=True)
    priority = components[_np.argsort(first, kind='stable')]
    n = len(priority)
    renumber = _np.zeros(size + 1, dtype=_np.int32)
    renumber[priority] = _np.arange(1, n + 1, dtype=_np.int32)
    lb = renumber[parent[lab[cy, cx]]]
    cnt = _np.bincount(lb, minlength=n + 1)
    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    sx = _np.bincount(lb, weights=xb, minlength=n + 1)
    sy = _np.bincount(lb, weights=yb, minlength=n + 1)
    x0, y0 = _np.full(n + 1, w), _np.full(n + 1, h)
    x1, y1 = _np.zeros(n + 1, int), _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb); _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb); _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img[yb, xb]
        colour = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        colour = None
    stc = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        count = cnt[i]
        rgb = tuple(int(c[i] / count) for c in colour) if colour is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / count + 0.5) * gx), int((sy[i] / count + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(count),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= .9 * count)))
    return out


def _ctl_all_colour_components(cm):
    """Union all colours' horizontal-run graphs with vectorized compression.

    Horizontal adjacency is encoded by the run label itself. Only the three
    adjacent-row offsets can add an 8-neighbour edge. Consecutive duplicate
    run pairs represent the very same edge and are removed before union.
    """
    starts = cm.copy()
    starts[:, :, 1:] &= ~cm[:, :, :-1]
    lab = _np.cumsum(starts,dtype=_np.int32).reshape(cm.shape)
    size = int(lab.flat[-1]) if lab.size else 0
    lab *= cm
    left, right = [], []
    for a, b in ((lab[:, :-1], lab[:, 1:]),
                 (lab[:, :-1, :-1], lab[:, 1:, 1:]), (lab[:, :-1, 1:], lab[:, 1:, :-1])):
        joined = (a != 0) & (b != 0)
        joined[:, :, 1:] &= ((a[:, :, 1:] != a[:, :, :-1])
                            | (b[:, :, 1:] != b[:, :, :-1]))
        left.append(a[joined]); right.append(b[joined])
    ea, eb = _np.concatenate(left), _np.concatenate(right)
    parent = _np.arange(size + 1, dtype=_np.int32)
    while len(ea):
        a, b = parent[ea], parent[eb]
        different = a != b
        if not different.any():
            break
        a, b = a[different], b[different]
        ea, eb = a, b
        _np.minimum.at(parent, _np.maximum(a,b), _np.minimum(a,b))
        while True:
            compressed = parent[parent]
            if _np.array_equal(compressed,parent):
                break
            parent = compressed
    return parent[lab], size


def _ctl_geometry_objects(tracker, cache):
    """Reconstruct fresh Blobs; immutable geometry never freezes static clocks."""
    _, geometry, yb, xb, lb, size = cache
    static = tracker.static_mask()
    counts = (_np.bincount(lb, weights=static[yb, xb].astype(_np.float64), minlength=size+1)
              if static is not None else None)
    return [Blob(*fields, static=bool(counts is not None and counts[label] >= .9*fields[4]))
            for label, fields in geometry]


def _be_action_roi(pending, player, shape):
    """Conservative local footprint; the complete swept drag corridor is included."""
    if len(pending['ops']) != 1:
        return None
    op = pending['ops'][0]
    if op['op'] in ('click', 'clicks'):
        return _be_pointer_local_mask(shape, [op['xy']])
    if op['op'] == 'drag':
        points = [op['xy'], op['xy2']]
    elif op['op'] == 'tap' and op.get('key') in EvidenceLedger.DIRECTIONS:
        before = pending.get('player')
        if not before or not player or before[2] != player[2] or any(pending['shift']):
            return None
        points = [before[:2], player[:2]]
    else:
        return None
    height, width = shape
    rx, ry = int(_BENP.ceil(.14 * width)), int(_BENP.ceil(.14 * height))
    xs = [round(x * (width - 1) / 999) for x, _ in points]
    ys = [round(y * (height - 1) / 999) for _, y in points]
    mask = _BENP.zeros(shape, dtype=bool)
    mask[max(0, min(ys) - ry):min(height, max(ys) + ry + 1),
         max(0, min(xs) - rx):min(width, max(xs) + rx + 1)] = True
    return mask


def _r4_pair_identity(st, pair, crop):
    """Anchor to the first sweep geometry, including a two-source-pixel tolerance.

    Anchors never drift with the observations. A monotone first-sweep budget also
    bounds adversarial accumulated drift and changing candidate sets.
    """
    width, height = (crop[2] - crop[0], crop[3] - crop[1]) if crop else (1000, 1000)
    rx, ry = max(2, 2 * 999 / max(1, width)), max(2, 2 * 999 / max(1, height))
    anchors = st.setdefault('point_anchors', [])
    result = []
    for point in pair:
        matches = [(abs(point[0] - anchor[0]) / rx + abs(point[1] - anchor[1]) / ry, index)
                   for index, anchor in enumerate(anchors)
                   if abs(point[0] - anchor[0]) <= rx and abs(point[1] - anchor[1]) <= ry]
        if matches:
            result.append(min(matches)[1])
        elif len(anchors) < 2 * _R4_MAX_UI:
            result.append(len(anchors))
            anchors.append(point)
        else:
            result.append(('unmatched', tuple(point)))
    return tuple(result)


def _r21_external_start(agent, obs, action):
    """One ownership boundary for StartStep actions outside QwenAgent._send."""
    host = getattr(agent, '_be_host', None)
    if host is not None:
        host.invalidate('external StartStep input')
        agent._be_obs = None
    if RTC_PREFETCH:
        agent.rtc_actor.invalidate()
    if RTC_PREFETCH or RTC_OPEN_HOLD_FIX or host is not None:
        agent._rtc_program = None
        agent._rtc_obs = obs
        agent.run_entry = agent.next_entry = None
        agent.commit_until = -1.0
        agent.last_tool = action.tool
        payload = _rtc_action_payload(action)
        final = (payload.get('steps') or [payload])[-1]
        if final.get('x') is not None and final.get('y') is not None:
            agent.pointer = (final['x'], final['y'])

def _ctl_reset_convo(agent):
    old = getattr(agent, 'convo', None)
    if old is not None:
        old.close()
    agent.convo = CoachConvo()

BORROWED_EYES_CTL = os.environ.get('GGA_BORROWED_EYES_CTL', '0') == '1'
EYES_R4 = BORROWED_EYES_CTL and os.environ.get('GGA_EYES_R4', '0') == '1'
DEFEAT_MODAL_HANDOFF = os.environ.get('GGA_DEFEAT_MODAL_HANDOFF', '0') == '1'

if EYES_R4:
    BE_HELP += _R4_BE_HELP

class CtlState:
    """What a controller call gets as `s`."""

    def __init__(self, cur, prev, mem, t, n, last, tracker=None):
        self._cur, self._prev, self._cache = cur, prev, {}
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = 1000
        self.seen = {}                                # query -> blobs it found in this call (trace)
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)   # camera moved
        if BORROWED_EYES_CTL:
            h = getattr(self._tracker, '_be_host', None)
            self._be_host = h
            self.ui_buttons = tuple(b[:2] for b in h.buttons) if h else ()
            self.unblocked_dirs = h.dirs if h else ()

    def find(self, rgb, tol=CTL_TOL, min_n=1):
        key = ('f', tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
        if key not in self._cache:
            d = _np.abs(self._cur - _np.array(key[1], dtype=_np.int16)).max(-1)
            self._cache[key] = ctl_blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('find', key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol=CTL_TOL, min_n=1):
        key = ('m', int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(_np.abs(self._cur - self._prev).max(-1) > tol, min_n=min_n,
                                             img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('moving', key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        """The player: the object that has been moving along the held movement keys, or None."""
        if 'me' not in self._cache:
            self._cache['me'] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache['me']
            self.seen[('me',)] = [b] if b is not None else []
        return self._cache['me']

    @staticmethod
    def _xy(a):
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b):
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return _math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None

    def pixel(self, x, y):
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])

    if BORROWED_EYES_CTL:
        def grid_explore_step(self):
            h = self._be_host
            if h is None:
                return ''
            r = h.result
            if r and r['attributable_action_effect'] == 'NO_EFFECT' and getattr(h, '_rotated_seq', None) != r['seq']:
                h.explore = (h.explore+1) % 4; h._rotated_seq = r['seq']
            return 'tap ' + h.DIRECTIONS[h.explore]

        def step_macro(self, cmds):
            h = self._be_host
            if h is None:
                return ''
            if not isinstance(cmds, (list, tuple)) or not 3 <= len(cmds) <= 8:
                raise ValueError('macro requires 3..8 bounded single commands')
            normalized = []
            for cmd in cmds:
                if not isinstance(cmd, str) or len(cmd) > 90 or any(c in cmd for c in '\n;|'):
                    raise ValueError('single command required')
                ops = parse_program(cmd)
                if len(ops) != 1 or ops[0]['op'] not in ('tap','click','wait','hold'):
                    raise ValueError('tap/click/wait/hold only')
                op = ops[0]
                if (op['op'] == 'tap' and op['n'] != 1) or ('ms' in op and (op['ms'] is None or not 0 <= op['ms'] <= 300)):
                    raise ValueError('one tap, at most 300ms')
                normalized.append(fmt_program(ops))
            if h.handoff or h.pending:
                return ''
            if h.macro is None:
                h.macro = dict(commands=normalized, index=0, seq=None, until=h.frame+40*h.grid)
            elif h.macro['commands'] != normalized:
                h.handoff = 'macro changed before completion'
                return ''
            return h.macro['commands'][h.macro['index']]

        def request_handoff(self, reason):
            if EYES_R4:
                _r4_reset_host(self._be_host)
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('a nonempty handoff reason is required')
            if self._be_host:
                self._be_host.handoff = ' '.join(reason.split())[:180]
            return ''

        if EYES_R4:
            pair_interact_cycle = pair_interact_cycle
            work_and_shop_cycle = work_and_shop_cycle

class QwenAgent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def _new_game(self):
        self._coach_episode = getattr(self, "_coach_episode", 0) + 1
        self._coach_scene_serial = 0
        self._coach_last_decision = None
        if BORROWED_EYES_CTL:
            epoch = getattr(getattr(self, '_be_host', None), 'epoch', -1)+1
        if RTC_PREFETCH:
            if hasattr(self, 'rtc_actor'):
                self.rtc_actor.invalidate()
            else:
                self.rtc_actor = RTCActor()
            _rtc_cancel_owned_coach(self)
        self._rtc_program = self._rtc_obs = None
        self._ctl_none_count = 0
        self._ctl_generation = 0
        self._ctl_trusted_score = None
        self._ctl_progress_generation = self._ctl_none_progress_seen = 0
        print('coach thinking so far:', COACH_STATS)
        self.steps = 0
        self.notes = ''
        self.big_before = None
        _ctl_reset_convo(self)
        self.journal = []
        self.plan_t = None
        self.pending_plan = None
        self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', 'active', 'key', 'ops', 'commit'}
        self.frames = deque(maxlen=48)      # (elapsed, jpeg bytes)
        self.prev_small = None
        self._prev_obs_bytes = None
        self._r21_frame_cache = None
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.noop = {}                      # screen_key -> set of commands that changed nothing there
        self.unstick_i = 0
        self.last_action = 'none'
        self.thought_s = 0.0
        self.mode = ''
        self.run_entry = None               # log entry whose program ran during the last interval
        self.next_entry = None              # sent last step; it starts at the next observation
        self.commit_until = -1.0
        self.lat_est = 0.4                  # game seconds from a model step to its program's start
        self.win_active = 0.0               # largest change since the last model step
        self.union, self.full = None, False
        self.box = self.fbox = None         # crop box in screen px / frame px, None = whole frame
        self.view_box = None
        self.ctl = None                     # the coach's running controller (Controller) or None
        self.ctl_cur = self.ctl_prev = None # controller views of this and the previous observation
        self.ctl_note = ''                  # why the last controller was rejected or dropped (told to the coach)
        self.ctl_events = []                # start / stop / reject events (diagnostic logs)
        self.ctl_track = CtlTracker()       # objects of the game area: the player (s.me()), static pixels
        self.ctl_vnow = None
        if BORROWED_EYES_CTL:
            be_production_ui_cache_clear()
            be_frame_hash_cache_clear()
            self._be_host = EvidenceLedger(epoch)
            self._be_obs = None
            if EYES_R4:
                _r4_reset_host(self._be_host)

    # -- public interface ------------------------------------------------------------------------------
    def step(self, obs, tools):
        t0 = time.time()
        pad = T('ACT_SECONDS')
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        self.thought_s = time.time() - t0
        if not RTC_PREFETCH:
            time.sleep(max(0.0, pad - self.thought_s))
        return action

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        if el < self.last_elapsed - 0.5 or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        self.last_elapsed = el
        self._rtc_obs = obs
        _ctl_observe_progress(self, obs)
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        frame = self._frame_for(obs)
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # screen change in the interval that just ended
        small, delta, motion, active = _small_motion(self, obs, frame)
        # A reply takes effect at the grid point of the NEXT observation, so the change seen now belongs to the
        # program that was running before this point, not to the one sent last step (that one starts now).
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e['change'] = max(e['change'] or 0.0, delta)
            e['active'] = max(e['active'], active)
        ran = self.run_entry
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)
            self.commit_until = el + self.run_entry['commit']
        self.win_active = max(self.win_active, active)
        self.prev_small = small
        skey = _screen_key(small)

        refused = _refusal(getattr(obs, 'last_action', None))
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False      # harness keeps refusing programs: degrade to single tools
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        self._update_crop(frame, W, H)
        if delta > BIG_CHANGE:
            self._coach_scene_serial += 1
        if delta > BIG_CHANGE and self.frames and self.steps > 2:
            self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change
        self.frames.append((el, obs.image))
        # When there is neither a live controller nor advice to accept or start,
        # this frame has no consumer for the controller representation.
        tracking_needed = (not RTC_PREFETCH or (self.ctl is not None and self.ctl.on)
                           or self.pending_plan is not None or BACKGROUND_COACH.available())
        self.ctl_vnow = None
        if tracking_needed:
            try:
                held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None
                self.ctl_vnow = ctl_view(frame, self.fbox)
                self.ctl_track.update(self.ctl_vnow, el, held, scene_change=delta > BIG_CHANGE)
            except Exception as e:
                print('ctl tracker error:', repr(e)[:160])
        else:
            ACTOR_DEADLINE_STATS['tracker_skipped'] += 1
        self.steps += 1
        if hasattr(self, "_be_host"):
            self._be_observe(obs, frame)
            if self._be_host.pending is not None and is_open_tail_replaceable(self, obs):
                self._be_host.finish('INSUFFICIENT_EVIDENCE', 'replaceable open tail; not a completed causal trial', False)

        _ctl_context_guard(self, obs, el)

        if RTC_PREFETCH:
            self.rtc_actor.observe(_rtc_committed_obs(self, obs), self.box, changed=delta > BIG_CHANGE)
            self.rtc_actor.poll(_rtc_committed_obs(self, obs), self.box) if self.rtc_actor.pending is not None and self.rtc_actor.pending['token'].cancelled.is_set() else None
            if not MANAGER.ready() and committed_left_s(self, obs) > 0:
                self.mode = 'commit'
                return Action('skip'), 0.0

        if RTC_OPEN_HOLD_FIX and not RTC_PREFETCH and committed_left_s(self, obs) > 0:
            self.mode = 'commit'
            return Action('skip'), 0.0

        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model
            self.mode = 'no-model'
            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= (CTL_PLAN_EVERY_S if self.ctl is not None and self.ctl.on
                                               else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self.pending_plan is not None and self.pending_plan.done():
            pending = self.pending_plan
            self.pending_plan = None
            if not _ctl_adopt_coach(self, pending, obs, el):
                self.plan_t = None
                need_plan = True
        if (need_plan and self.pending_plan is None and BACKGROUND_COACH.available()
                and not getattr(getattr(self, '_be_host', None), 'handoff', '')):
            self.pending_plan = _ctl_start_coach(self, self._plan_request(info, el, refused), obs, el)
            self.plan_t = el

        if RTC_PREFETCH and committed_left_s(self, obs) > 0:
            prefix = rtc_program(_rtc_committed_obs(self, obs))
            controller_healthy = self.ctl is not None and self.ctl.on and self.ctl.errors < CTL_MAX_ERR
            if (prefix is not None and not controller_healthy and not refused
                    and 0 < committed_left_s(self, obs) <= RTC_LEAD_S and self.rtc_actor.pending is None):
                self.rtc_actor.submit(rtc_request(self, frame, info, el, refused, skey, prefix, obs.frame),
                                      self.box, obs.frame, prefix)
            self.mode = 'commit'
            ACTOR_DEADLINE_STATS['protected'] += 1
            return Action('skip'), 0.0

        if hasattr(self, "_be_host"):
            if committed_left_s(self, obs) > 0 or self._be_host.pending is not None:
                return Action("skip"), 0.0
            if self._be_host.handoff:
                return self._be_release(W,H,el,skey)

        # The coach's controller plays every grid point between model replies (variant C).
        if self.ctl is not None and self.ctl.on:
            res = self._ctl_step(frame, el, delta, refused, W, H, skey)
            if res is not None:
                if RTC_PREFETCH and res[0].tool != 'skip':
                    self.rtc_actor.invalidate()
                return res

        # Let the timed part of the running program finish: a reply now would cut it (the model plans
        # "move, then jump"; without this only the first ~0.4 s of every program ever ran).
        if (not RTC_PREFETCH and self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05
                and delta <= BIG_CHANGE and not refused):
            self.mode = 'commit'
            return Action('skip'), 0.0

        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if (self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0
                and (coach_reads_menu(self.notes) or (self.frozen >= 60 and self.frozen % 8 == 0))):
            self.mode = 'unstick'
            text = UNSTICK[self.unstick_i % len(UNSTICK)]
            self.unstick_i += 1
        else:
            self.mode = 'act'
            if RTC_PREFETCH:
                text = self.rtc_actor.poll(_rtc_committed_obs(self, obs), self.box)
                if text is None:
                    if self.rtc_actor.pending is None:
                        self.rtc_actor.submit(rtc_request(self, frame, info, el, refused, skey, None, obs.frame),
                                              self.box, obs.frame)
                    self.mode = 'rtc-pending'
                    return Action('skip'), 0.0
            else:
                img = self._view(frame)
                try:
                    text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',
                                            T('ACT_MAX_TOKENS'), 'line')
                except Exception as e:
                    print('actor error:', repr(e)[:160])
                    text = ''

        ops = parse_program(text)
        if self.mode == 'act' and not ops and self.frozen < 3:
            good = self._last_good()
            if good:
                ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen
        action = self._send(ops, W, H, el, skey)
        # Submit only after compiling the accepted Actor reply. Doing it before
        # _send would invalidate this request as soon as the tap is issued.
        if (RTC_PREFETCH and self.mode == 'act' and not refused and obs.frame is not None
                and delta <= BIG_CHANGE and self.rtc_actor.pending is None
                and (self.ctl is None or not self.ctl.on)
                and action.tool == 'press_key' and self.next_entry['commit'] == 0
                and len(ops) == 1 and ops[0]['op'] == 'tap'):
            request = rtc_request(self, frame, info, el, refused, skey, None, obs.frame,
                                  tap=self.next_entry['cmd'])
            if self.rtc_actor.submit(request, self.box, obs.frame):
                ACTOR_DEADLINE_STATS['tap_prefetched'] += 1
        return action, T('ACT_SECONDS')

    def _send(self, ops, W, H, el, skey):
        if RTC_OPEN_HOLD_FIX and not BORROWED_EYES_CTL:
            obs = self._rtc_obs
            if obs is not None and committed_left_s(self, obs) > 0:
                return Action('skip')
        if BORROWED_EYES_CTL:
            h, obs = self._be_host, self._be_obs
            left = committed_left_s(self, obs) if obs is not None else 0
            if obs is not None and left > 0:
                return Action("skip")
            if h.pending:
                replaceable = (obs is not None and is_open_tail_replaceable(self,obs))
                if not replaceable:
                    return Action("skip")
                h.finish("INSUFFICIENT_EVIDENCE","replaced accepted open hold tail",False)
            if h.handoff:
                return self._be_release(W,H,el,skey)[0]
            command = fmt_program(ops)
            calibration_command = h.calibration_command()
            if calibration_command:
                ops = parse_program(calibration_command)
                command = fmt_program(ops)
                if EYES_R4:
                    h._r4_proposal = None
        comp = Compiler(W, H, self.table, self.pointer, self.box)
        action = comp.compile(ops, self.use_sequence)
        _rtc_record_action(self, action, comp)
        if RTC_PREFETCH and action.tool != 'skip' and self.rtc_actor.pending is not None:
            self.rtc_actor.invalidate()  # any new non-RTC owner also invalidates its queued suffix
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,
                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,
                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}
        self.log.append(entry)
        self.next_entry = entry
        if BORROWED_EYES_CTL:
            if obs is not None:
                h.begin(obs,action,ops,command,calibration=bool(calibration_command))
            if calibration_command and action.tool == "skip":
                h._calibration = None
        return action

    def _finish(self, e):
        if BORROWED_EYES_CTL:
            return  # only calibrated ledger results penalize actions
        """A program was replaced: if the screen never moved while it ran, remember it did nothing here."""
        if e is not None and e['key'] and e['change'] is not None and e['active'] < FROZEN_EPS:
            self.noop.setdefault(e['key'], set()).add(e['cmd'])

    def _last_good(self):
        for e in reversed(list(self.log)[-5:]):
            if e['ops'] and e['change'] is not None and e['active'] >= FROZEN_EPS:
                return e['ops']
        return None

    # -- game-area crop --------------------------------------------------------------------------------
    def _update_crop(self, frame, W, H):
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = content_box(frame)
        if b is None:                          # the game reaches the page edge: whole frame for this game
            self.full, self.box, self.fbox = True, None, None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (x1 - x0 < CROP_MIN_SIDE * fw or y1 - y0 < CROP_MIN_SIDE * fh
                or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def _view(self, frame):
        """What the model sees: the game area (or the whole frame), at least UPSCALE_TO px, grid on top."""
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        im.thumbnail((IMG_SIDE, IMG_SIDE))
        self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY else im

    def _looping(self):
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e['cmd'] for e in last}) == 1
        changes = [e['change'] for e in last if e['change'] is not None]
        return same and bool(changes) and max(changes) < 0.02

    # -- prompts ---------------------------------------------------------------------------------------
    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return '\n'.join(parts)

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            ch = 'not seen yet' if e['change'] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: {ch}")
        return '\n'.join(rows) if rows else '  (none yet)'

    def _warnings(self, refused, skey):
        if BORROWED_EYES_CTL:
            return ('Input refused: '+refused if refused else '')
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if self.frozen >= 3:
            w.append(f'The screen has not changed for {self.frozen} replies: your inputs are not working. '
                     'Try something different (click a visible button, Enter, Space, other keys).')
        if self._looping():
            w.append('You repeated the same input 4 times with almost no effect. Change it.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append('On this screen these inputs did nothing: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.')

    def _act_prompt(self, info, el, refused, skey):
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append('NOTES from your coach:\n' + self.notes)
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        if BORROWED_EYES_CTL:
            text.append(_r21_actor_context(self))
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _plan_request(self, info, el, refused):
        imgs = self._plan_images(el)
        if self.convo.turns:
            imgs = imgs[-2:]      # earlier screenshots are already in the conversation
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass                  # the conversation holds the coach's earlier replies
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append('Your previous notes:\n' + self.notes)
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append('Recent inputs (oldest first):\n' + self._log_text(8))
        w = self._warnings(refused, _screen_key(self.prev_small))
        if w:
            text.append('WARNING: ' + w)
        text.append(self._ctl_brief(el))
        bb = self.big_before
        if bb is not None and (self.plan_t is None or bb[2] > self.plan_t):
            if all(abs(t - bb[0]) > 0.5 for t, _ in imgs):
                try:
                    imgs = [(bb[0], self._view(Image.open(io.BytesIO(bb[1])).convert('RGB')))] + imgs
                    text.append(f'The screen changed completely at t={bb[2]:.0f}s (a game over, a new level or a '
                                f'menu?). The FIRST image is the screen just before that, at t={bb[0]:.0f}s: '
                                'check it for what happened - what ended the run, or what was completed.')
                except Exception as e:
                    print('death frame error:', repr(e)[:120])
            self.big_before = None
        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW, then a CHANGES image: the pixels '
                        'that changed from the screenshot before NOW to NOW in their own colours, everything '
                        'unchanged dark grey.')
            imgs = imgs + [(el, diff)]
        else:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).'
                        + (' Nothing changed between the last two.' if len(imgs) >= 2 else ''))
        self._convo_trim(info, el)
        stall = _ctl_stall_prompt(self)
        if stall:
            text.append(stall)
        args = list((SYSTEM_PLAN + _CTL_GENERIC_EXAMPLES, [im for _, im in imgs], '\n'.join(text), 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan',
                None, self.convo))
        if BORROWED_EYES_CTL:
            old = ('Menus, puzzles that need thought, idle / clicker and management games: CODE: none '
                   '(2048-like merge puzzles are the exception: a controller cycling the keys plays them fast).')
            args[0] = args[0].replace(old,
                'For puzzles, cards, menus and management, first reason about the next bounded interaction. '
                'Use a short state machine through the host interfaces when its observations and transitions are defined. '
                'Request handoff on completion, blocked input or missing evidence. Use CODE: none when no grounded '
                'controller can yet be written; explain the missing observation.')
            args[0] = args[0].replace('(fast real-time games only)', '(all mechanisms; bounded and observation-grounded)')
            args[0] += BE_HELP
            args[2] += '\n' + _r21_ui_context(self)
            args[2] += '\nUNBLOCKED_DIRS: ' + repr(list(self._be_host.dirs))
            evidence = _r21_coach_evidence_context(self)
            args[2] += '\n' + evidence
        return tuple(args)

    def _convo_trim(self, info, el):
        """Cut a long conversation back to its last exchanges (one prefill, then appends are cached again)."""
        c = self.convo
        with c._lock:
            if c._closed:
                return
            if c.tokens < CONVO_TRIM_AT or len(c.messages) < 2 * (CONVO_KEEP_PAIRS + 1):
                return
            kept = [json.loads(json.dumps(m)) for m in c.messages[-2 * CONVO_KEEP_PAIRS:]]
            for m in kept[:-2]:
                if m['role'] == 'user' and isinstance(m['content'], list):
                    m['content'] = [p for p in m['content'] if p.get('type') == 'text']
            head = (self._brief(info) + '\n' + self._journal_text(el) + '\n(The earlier turns of this game were '
                    'dropped to save memory; the replies listed above are yours from them.)\n\n')
            first = kept[0]
            if isinstance(first['content'], list):
                for p in first['content']:
                    if p.get('type') == 'text':
                        p['text'] = head + p['text']
                        break
            else:
                first['content'] = head + str(first['content'])
            c.messages, c.tokens = kept, 0
            c.trims += 1
            c._revision += 1
            COACH_STATS['trims'] += 1

    def _diff_image(self, prev, cur):
        """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
        try:
            a = np.asarray(prev.convert('RGB'), dtype=np.int16)
            b = np.asarray(cur.convert('RGB'), dtype=np.int16)
            if a.shape != b.shape:
                return None
            mask = np.abs(a - b).max(axis=2) > DIFF_EPS
            if mask.mean() < DIFF_MIN_SHARE:
                return None
            out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
            out[mask] = b[mask].astype(np.uint8)
            return Image.fromarray(out)
        except Exception as e:
            print('diff image error:', repr(e)[:120])
            return None

    def _journal_text(self, el):
        """The coach's memory of this game: its last replies, oldest first, with their age."""
        rows = []
        for t, f in self.journal:
            parts = [f'{k}: {f[k]}' for k in ('SCREEN', 'SCORE', 'LEARNED', 'PLAN', 'MODE', 'ACT') if f.get(k)]
            rows.append(f'[{max(0.0, el - t):.0f} s ago] ' + ' | '.join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return ('Your replies so far in this game (oldest first; this is your memory of the game: build on '
                'what you established, and change it where the screenshots now contradict it):\n' + '\n'.join(rows))

    def _read_advice(self, out, el):
        fields = {}
        for line in out.splitlines():
            m = re.match(r'\s*(SCREEN|SCORE|LEARNED|PLAN|ACT)\s*:\s*(.*)', line)
            if m:
                fields[m.group(1)] = m.group(2).strip()
        notes = [f'{k}: {fields[k][:JOURNAL_NOTE_MAX]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        kept = {k: fields[k][:JOURNAL_FIELD_MAX] for k in ('SCREEN', 'SCORE', 'LEARNED', 'PLAN', 'MODE', 'ACT')
                if fields.get(k)}
        if kept:
            self.journal.append((el, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = '\n'.join(notes)
        self._ctl_advice(out)
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?':
            self.scores.append((el, sc[:24]))

    # -- coach-written controllers (variant C) ---------------------------------------------------------
    def _ctl_step(self, frame, el, delta, refused, W, H, skey):
        """One controller call; (action, pad) while it plays, None once it has handed back to the actor."""
        if _ctl_context_guard(self, getattr(self, "_rtc_obs", None), el):
            if hasattr(self, "_be_host"):
                return self._be_release(W, H, el, skey)
            return None
        c = self.ctl
        why = ('scene change' if delta > BIG_CHANGE and not hasattr(self, '_be_host') else
               'input refused: ' + refused[:60] if refused else
               'not renewed by the coach' if el - c.renewed > CTL_MAX_S else '')
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None
                                                        else ctl_view(frame, self.fbox))
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.frozen, self.win_active = c.still, 0.0
            if c.still >= CTL_STILL and not hasattr(self, '_be_host'):
                why = 'frozen screen'
        if not why:
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)
            if hasattr(self, "_be_host") and self._be_host.handoff:
                return self._be_release(W,H,el,skey)
            self.mode = 'ctl'
            if fail:
                _ctl_audit(self, 'runtime_failed', error_type=fail.split(':', 1)[0][:64])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] error: ' + fail[:100]
                    return Action('skip'), 0.0
                why = 'error: ' + fail
            elif text.upper().startswith('DONE'):
                why = 'it returned DONE'
            elif not text:
                self.last_action = '[ctl] (keep) ' + c.last
                return Action('skip'), 0.0
            else:
                ops = parse_program(text)
                if ops:
                    if _ctl_open_hold(ops) and fmt_program(ops) == c.last and el - c.last_t < CTL_RESEND_S:
                        self.last_action = '[ctl] (keep) ' + c.last
                        return Action('skip'), 0.0
                    action = self._send(ops, W, H, el, skey)
                    if action.tool != 'skip':
                        c.last, c.last_t = fmt_program(ops), el
                    return action, 0.0
                c.errors += 1
                c.err = 'unreadable command ' + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] ' + c.err
                    return Action('skip'), 0.0
                why = 'error: ' + c.err
        self._ctl_stop(why, el, drop=why.startswith('error'))
        return None

    def _ctl_stop(self, why, el, drop=False):
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.ctl_events.append(f'stop {el:.1f}s after {c.n} calls: {why}')
        c.on, c.stopped, c.stop_t = False, why, el
        self.ctl_cur = self.ctl_prev = None
        if drop:
            self.ctl_note = f'your last controller was dropped: {why}'
            self.ctl = None

    def _ctl_advice(self, out):
        """The coach's CODE field: none / keep / a new controller."""
        m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:', out)
        if not m:
            _ctl_audit(self, 'not_generated')
            return
        rest = out[m.end():]
        head = rest.strip().lower()
        el = self.last_elapsed
        if 'def control' not in rest:
            if head.startswith(('none', 'no', 'stop', 'n/a', '-')):
                _ctl_record_none(self)
            if head.startswith('keep') and self.ctl is not None:
                if (getattr(self.ctl, '_gga_context', _controller_context(self)) != _controller_context(self)
                        or getattr(self.ctl, '_gga_context_blocked', False)):
                    self._ctl_stop('controller keep crossed its coordinate context', el, drop=True)
                    return
                self.ctl._gga_context = _controller_context(self)
                if not self.ctl.on:
                    self.ctl_events.append(f'resume {el:.1f}s')
                    self.ctl.still = 0
                self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            elif head.startswith(('none', 'no', 'stop', 'n/a', '-')) and self.ctl is not None:
                self._ctl_stop('the coach said none', el)
                self.ctl = None
            return
        code = ctl_source(rest)
        fn, err = ctl_compile(code)
        if fn is None:
            _ctl_audit(self, 'compile_failed', source_sha256=hashlib.sha256(code.encode()).hexdigest(), error_type='rejected')
            self.ctl_note = f'your last controller was rejected: {err}'
            self.ctl_events.append(f'reject {el:.1f}s: {err}\n{code[:1500]}')
            return
        self._ctl_none_count = 0
        self._ctl_none_progress_seen = self._ctl_progress_generation
        self._ctl_generation += 1
        _ctl_audit(self, 'mounted', source_sha256=hashlib.sha256(code.encode()).hexdigest())
        if self.ctl is not None and self.ctl.src == code:
            self.ctl._gga_context = _controller_context(self)
            self.ctl._gga_context_blocked = False
            if not self.ctl.on:
                self.ctl_events.append(f'resume {el:.1f}s (same code)')
                self.ctl.still = 0
            self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            return
        self.ctl = Controller(fn, code, el)
        self.ctl._gga_context = _controller_context(self)
        self.ctl_note = ''
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f'start {el:.1f}s:\n{code}')

    def _ctl_brief(self, el):
        """Coach request text: colours and blobs of the game area now, and the controller's state."""
        parts = []
        try:
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert('RGB'), self.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert('RGB'), self.fbox) if len(fr) >= 2 else None
            parts.append('COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the '
                         '0-999 grid; static = unchanged for 5 s):\n' + ctl_palette(cur, prev, tracker=tr))
        except Exception as e:
            print('ctl palette error:', repr(e)[:160])
        if self.ctl is not None:
            parts.append('CONTROLLER: ' + self.ctl.status(el) + '\n' + self.ctl.src)
        else:
            parts.append('CONTROLLER: none' + (f' ({self.ctl_note})' if self.ctl_note else ''))
        return '\n'.join(parts)

    def _plan_images(self, el):
        """Frames ~8 s and ~3 s ago and now, all cut to the CURRENT game area, so every image (and the
        coordinates in the coach's notes) share one frame of reference with the actor's screenshot."""
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return [(t, self._view(Image.open(io.BytesIO(j)).convert('RGB'))) for t, j in chosen + [now]]

    def _frame_for(self, obs):
        """Share this observation's one full RGB decode across wrapper and agent."""
        cached = getattr(self, '_r21_frame_cache', None)
        raw = obs.image
        if (cached is not None and cached[0] == obs.frame and isinstance(raw, bytes)
                and cached[1] is raw):
            return cached[2]
        frame = _decode_rgb(raw)
        if (cached is not None and isinstance(raw, bytes) and isinstance(cached[1], bytes)
                and raw == cached[1]):
            # Equal immutable encoded bytes imply equal decoded RGB. Reuse only
            # pure representations; tracker clocks and state are still updated.
            for name in ('_r21_rgb', '_r21_small', '_r21_ctl_views', '_r21_evidence', '_r21_content_box'):
                if hasattr(cached[2], name):
                    setattr(frame, name, getattr(cached[2], name))
        self._r21_frame_cache = (obs.frame, raw, frame)
        return frame

    if BORROWED_EYES_CTL:
        def _be_observe(self, obs, frame):
            self._be_obs = obs
            h = self._be_host
            self.ctl_track._be_host = h
            pixels = _evidence_pixels(frame, self.fbox)
            tracker = self.ctl_track
            t = tracker.me_track()
            player = (t['blob'].x, t['blob'].y, id(t)) if t and t['seen'] == tracker.t else None
            prior_seq = h.result['seq'] if h.result else None
            hashes = be_frame_hashes(obs)
            h.observe(obs, pixels, tuple(self.fbox or (0,0,*frame.size)), player, tracker.shift,
                      _be_after_view(self, obs, frame, hashes), hashes)
            if h.result and h.result['seq'] != prior_seq:
                self.ctl_events.append('evidence ' + json.dumps(h.result, separators=(',',':')))

        def _be_release(self, W, H, el, skey):
            h = self._be_host
            obs = self._be_obs
            if obs is not None and committed_left_s(self, obs) > 0:
                return Action('skip'), 0.0
            if self.table.has('wait') and 'release_inputs' in self.table.props('wait'):
                action = Action('wait', {'duration_ms': 0, 'release_inputs': True})
            elif self.table.has('sequence'):
                fields = self.table.step_fields
                duration = 'duration_ms' if not fields or 'duration_ms' in fields else 'duration_frames'
                if fields and duration not in fields:
                    h.handoff = 'release unavailable; no duration field in sequence schema'
                    return Action('skip'), 0.0
                action = Action('sequence', {'steps': [{'keys': [], 'buttons': [], duration: 0}]})
            else:
                h.handoff = 'release unavailable; retain handoff request'
                return Action('skip'), 0.0
            reason, h.handoff = h.handoff or 'controller handoff', ''
            old = self.ctl.src if self.ctl else ''
            self._ctl_stop(reason, el, drop=True)
            self.ctl_note = reason + '\n' + h.feedback() + '\nPrevious controller:\n' + old[:1400]
            h.macro = None
            if h.pending is not None:
                h.finish('INSUFFICIENT_EVIDENCE', 'handoff before causal completion', False)
            _ctl_handoff_coach(self, el)
            self._rtc_program = None
            self.mode = 'ctl-handoff'
            self.last_action = '[ctl] handoff: ' + reason
            # Actor owns an independent single-flight slot: handoff never cancels it.
            return action, 0.0

    def _coach_evidence_ticket(self):
        return _r21_coach_evidence_ticket(self)

    def _coach_evidence_accepted(self, evidence):
        _r21_ack_coach_evidence(self, evidence)

_be_send = QwenAgent._send
_be_plan = QwenAgent._plan_request
if BORROWED_EYES_CTL:
    _be_observe = QwenAgent._be_observe
    _be_release = QwenAgent._be_release

# This is a delivery history, not a new causal classifier or score reader.
_R21_CONTEXT_HISTORY_LIMIT = 12
_R21_CONTEXT_BATCH_LIMIT = 4
_R21_ACTOR_CONTEXT_LIMIT = 800


def _r21_remember_evidence(host):
    result = host.result
    if not isinstance(result, dict):
        return
    event_id = (result.get('scene_epoch'), result.get('seq'))
    history = host._r21_evidence_history
    if any((r['scene_epoch'], r['seq']) == event_id for r in history):
        return
    # Copy the actual four-layer result after finish() has downgraded any
    # unsupported NO_EFFECT.  An interrupted window remains completed=False.
    fields = ('scene_epoch', 'seq', 'crop_box', 'sent_frame', 'effective_frame',
              'end_frame', 'input_accepted', 'visual_response',
              'attributable_action_effect', 'score_or_progress_delta',
              'completed', 'command', 'reason', 'frame_coverage', 'calibration')
    row = json.loads(json.dumps({key: result.get(key) for key in fields}, allow_nan=False))
    if len(history) == _R21_CONTEXT_HISTORY_LIMIT:
        host._r21_evidence_evicted += 1
        oldest = history[0]
        old_id = (oldest['scene_epoch'], oldest['seq'])
        if old_id not in host._r21_coach_acked:
            host._r21_evidence_evicted_before_ack += 1
    history.append(row)
    live_ids = {(r['scene_epoch'], r['seq']) for r in history}
    host._r21_coach_acked.intersection_update(live_ids)


def _r21_ui_context(agent):
    host = agent._be_host
    buttons = tuple(host.buttons)
    # Preserve detector order and every center/bound.  Do not sort, deduplicate,
    # infer roles, or map these crop-local coordinates into the full viewport.
    rows = [[i, *button] for i, button in enumerate(buttons[:_R4_MAX_UI])]
    packet = dict(scene_epoch=host.epoch, observation_frame=host.frame,
                  crop_box_frame_px=host.crop, coordinate_space='CURRENT_CROP_0_999',
                  id_base=0, order='CtlState.ui_buttons',
                  columns=['id', 'cx', 'cy', 'x0', 'y0', 'x1', 'y1'], rows=rows,
                  overflow=max(0, len(buttons) - _R4_MAX_UI))
    return ('UI_CANDIDATES ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            + '\nCandidate centers and bounds use the NOW screenshot crop and the command 0..999 grid. '
              'IDs apply only to this frame/epoch; older screenshots and full-viewport pixels are different coordinates.')


def _r21_actor_number(value):
    # Render exact bounded scalars only.  Unrepresentable diagnostic values are
    # explicitly unshown (null), never rounded into invented progress/effect.
    if type(value) is int:
        return value if -999999999 <= value <= 999999999 else None
    if type(value) is float and _math.isfinite(value):
        return value if len(json.dumps(value, allow_nan=False)) <= 12 else None
    return None


def _r21_actor_context(agent):
    host = agent._be_host
    rows = []
    for i, button in enumerate(host.buttons[:_R4_MAX_UI]):
        # The detector already owns the geometry.  Do not clamp or reproject a
        # center; retain its zero-based slot even if a future schema is invalid.
        center = [int(v) if isinstance(v, (int, _np.integer)) and not isinstance(v, bool)
                  and 0 <= v <= 999 else None for v in button[:2]]
        rows.append([i, *center])
    chosen = list(host._r21_evidence_history)[-_R21_CONTEXT_BATCH_LIMIT:]
    events = []
    for result in chosen:
        raw = result['attributable_action_effect']
        # Preserve all production raw states, especially INSUFFICIENT_EVIDENCE.
        # Unknown future enums cannot be upgraded into EFFECT or NO_EFFECT.
        raw = raw if raw in ('EFFECT', 'NO_EFFECT', 'INSUFFICIENT_EVIDENCE', 'UNKNOWN') else 'UNKNOWN'
        accepted, completed = result['input_accepted'], result['completed']
        events.append([raw, accepted if type(accepted) is bool else None,
                       _r21_actor_number(result['visual_response']),
                       _r21_actor_number(result['score_or_progress_delta']),
                       completed if type(completed) is bool else None,
                       result['scene_epoch'] == host.epoch
                       and result['crop_box'] == (list(host.crop) if host.crop is not None else None), ''])
    packet = dict(space='CURRENT_CROP_0_999', ui=rows, ev=events)
    legend = ('\nui=[id,cx,cy] NOW;ev=latest4 oldest-first[raw_effect,accepted,visual,score,completed,same_scene,cmd_prefix]. '
              'UNKNOWN/INSUFFICIENT_EVIDENCE!=NO_EFFECT;visual!=score;null=unknown/unshown;old scene=history.')

    def render():
        return 'ACTOR_CONTEXT ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + legend

    # The fixed schema fits with all fourteen centers and four raw events.  Only
    # optional command prefixes spend the remaining serialized ASCII budget;
    # never slice the JSON, discard an event, or drop the final UI candidates.
    remaining = _R21_ACTOR_CONTEXT_LIMIT - len(render())
    if remaining < 0:
        raise ValueError('Actor context fixed schema exceeds its ASCII budget')
    for index, (row, result) in enumerate(zip(events, chosen)):
        budget = remaining // (len(events) - index)
        command = result['command'] if isinstance(result['command'], str) else ''
        prefix, used = [], 0
        for char in command[:64]:
            width = len(json.dumps(char, ensure_ascii=True)) - 2
            if used + width > budget:
                break
            prefix.append(char)
            used += width
        row[-1] = ''.join(prefix)
        remaining -= used
    text = render()
    if not text.isascii() or len(text) > _R21_ACTOR_CONTEXT_LIMIT:
        raise ValueError('Actor context serialization escaped its ASCII budget')
    return text


def _r21_evidence_context(host, consumer):
    if consumer not in ('actor', 'coach'):
        raise ValueError('unknown evidence consumer')
    history = list(host._r21_evidence_history)
    if consumer == 'coach':
        eligible = [r for r in history if (r['scene_epoch'], r['seq']) not in host._r21_coach_acked]
        chosen = eligible[:_R21_CONTEXT_BATCH_LIMIT]
    else:
        # Actor requests have no conversation memory.  Seeing an event once
        # must not remove it from the next Actor request.
        eligible = history
        chosen = eligible[-_R21_CONTEXT_BATCH_LIMIT:]
    ids = tuple((r['scene_epoch'], r['seq']) for r in chosen)
    rows = []
    for result in chosen:
        raw_state = result['attributable_action_effect']
        # Do not copy arbitrary nested diagnostic fields into model prompts.
        # The retained ledger row is exact; this is an explicit projection.
        row = dict(event_id=[result['scene_epoch'], result['seq']],
                   frames=[result['sent_frame'], result['effective_frame'], result['end_frame']],
                   input_accepted=result['input_accepted'], visual_response=result['visual_response'],
                   attributable_action_effect=raw_state,
                   effect_state=raw_state if raw_state in ('EFFECT', 'NO_EFFECT') else 'UNKNOWN',
                   score_or_progress_delta=result['score_or_progress_delta'], completed=result['completed'],
                   current_scene=(result['scene_epoch'] == host.epoch
                                  and result['crop_box'] == (list(host.crop) if host.crop is not None else None)))
        score = row['score_or_progress_delta']
        if score is not None and (type(score) not in (int, float) or not _math.isfinite(score)):
            # Current production results are null.  A future structured score
            # needs its own bounded, trusted schema; never turn it into pixels.
            row['score_or_progress_delta'] = None
            row['score_or_progress_not_rendered'] = True
        if consumer == 'coach':
            coverage = result['frame_coverage']
            row['frame_coverage'] = ({key: coverage.get(key) for key in ('expected', 'present', 'full')}
                                     if isinstance(coverage, dict) else None)
            row['crop_box'] = result['crop_box']
            row['calibration'] = result['calibration']
        # Bound model-facing text only; the retained result keeps exact values.
        limits = (('command', 96), ('reason', 96)) if consumer == 'actor' else (('command', 160), ('reason', 180))
        for key, limit in limits:
            value = str(result[key] or '')
            row[key] = value[:limit]
            if len(value) > limit:
                row[key + '_truncated'] = True
        rows.append(row)
    packet = dict(consumer=consumer, events=rows, retained=len(history),
                  pending_not_shown=max(0, len(eligible) - len(chosen)),
                  history_evicted_total=host._r21_evidence_evicted,
                  evicted_before_coach_ack_total=host._r21_evidence_evicted_before_ack)
    text = ('FINALIZED_ACTION_EVIDENCE ' + json.dumps(packet, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
            + '\nKeep input acceptance, visible pixels, attributable effect and score/progress separate. '
              'UNKNOWN (including INSUFFICIENT_EVIDENCE) is not NO_EFFECT. '
              'Visual response is not score/progress; null score/progress is unknown. '
              'An event from an older scene/crop is historical evidence, not a current click target.')
    return text, (host, ids)


def _r21_coach_evidence_ticket(agent):
    snapshot = getattr(agent, '_r21_coach_evidence_snapshot', None)
    if (snapshot is None or snapshot[0] is not getattr(agent, '_be_host', None)
            or snapshot[2] is not agent.convo):
        return None
    return snapshot


def _r21_coach_evidence_context(agent):
    host = agent._be_host
    if host._r21_coach_convo is not agent.convo:
        # An accepted reply belonged to the old conversation.  A new, empty
        # conversation must be able to see the retained evidence again.
        host._r21_coach_convo = agent.convo
        host._r21_coach_acked.clear()
    text, (_, ids) = _r21_evidence_context(host, 'coach')
    agent._r21_coach_evidence_snapshot = (host, ids, agent.convo)
    return text


def _r21_ack_coach_evidence(agent, snapshot):
    if snapshot is None:
        return False
    host, ids, convo = snapshot
    if host is not getattr(agent, '_be_host', None) or convo is not agent.convo:
        return False
    # A reply may race with later finalized events.  Acknowledge only the IDs
    # actually rendered into its request, never the current history frontier.
    live_ids = {(r['scene_epoch'], r['seq']) for r in host._r21_evidence_history}
    host._r21_coach_acked.update(event_id for event_id in ids if event_id in live_ids)
    return True


from dataclasses import replace
MODEL_AGENT = QwenAgent   # any agent with step(obs, tools), last_action, thought_s

import time
from o1_actions import starter_options
from o1_agent import MENU_MATCH, START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import GRID, MIN_INK, Scene


class _NoPicker:   # TwoTierAgent calls new_game() on its picker; Gemma decides in step() instead
    def new_game(self):
        pass


class Agent(TwoTierAgent):
    """The start step from o1_agent in front of the starter's Gemma agent (GemmaAgent above)."""
    def __init__(self):
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = MODEL_AGENT()   # the model slot

    def _new_game(self, info):
        super()._new_game(info)
        self.opening_started_at = 0.0
        self._opening_ink = None
        self._known_menu_return = False
        if getattr(self, 'gemma', None) is not None:
            pending = getattr(self.gemma, 'pending_plan', None)
            if pending is not None:
                pending.cancel()
            self.gemma._new_game()

    def _needs_menu_scene(self, menu_obs, frame=None):
        """Reproduce the opening's exact Scene.ink_match without constructing Scene.

        Background changes cannot hide an otherwise matching menu. The sentinel
        only requests full layout processing; it never authorizes an input.
        """
        known = getattr(self, '_opening_ink', None)
        returned = False
        if frame is not None and known is not None:
            indices, buckets = known
            current = np.asarray(frame.resize(GRID, Image.Resampling.NEAREST), dtype=np.uint8).reshape(-1, 3)
            matches = int(np.count_nonzero(np.all((current[indices] >> 5) == buckets, axis=1)))
            returned = matches / len(indices) >= MENU_MATCH
        ctl = getattr(self.gemma, 'ctl', None)
        return (self.opening is None or returned
                or ((menu_obs.elapsed_s <= PROBE_OPEN_S
                     or coach_reads_menu(getattr(self.gemma, 'notes', '')))
                    and not (ctl is not None and ctl.on)))

    def _observe_menu(self, menu_obs, frame):
        self._known_menu_return = False
        if not self._needs_menu_scene(menu_obs, frame):
            self.on_menu = False
            self.menu_now = None
            return None
        scene = Scene(frame)
        self.static_steps = (self.static_steps + 1 if self.last_scene is not None
                             and scene.distance(self.last_scene) < STATIC_DISTANCE else 0)
        self.last_scene = scene
        self._menu_state(menu_obs, scene)
        if self.opening is scene:
            indices = np.asarray(scene.ink(), dtype=np.intp)
            if len(indices) >= MIN_INK * len(scene.buckets):
                self._opening_ink = (indices, np.asarray(scene.buckets, dtype=np.uint8)[indices])
        self._known_menu_return = bool(self.on_menu and self.menu_now is self.opening
                                      and menu_obs.elapsed_s > PROBE_OPEN_S)
        return scene

    def step(self, obs, tools):
        began = time.time()
        receipt = obs.last_action or {}
        restarted = any(drop.get('code') in {'reload', 'relaunch'}
                        for drop in (receipt.get('dropped') or ()))
        if restarted or obs.elapsed_s < self.last_elapsed:
            self._new_game(obs.info)
            if restarted:
                self.opening_started_at = obs.elapsed_s
            self.gemma.last_elapsed = obs.elapsed_s
            self.gemma.desc = str(obs.info.get('description', ''))
        self.last_elapsed = obs.elapsed_s
        menu_obs = (replace(obs, elapsed_s=obs.elapsed_s - self.opening_started_at)
                    if self.opening_started_at else obs)
        self.steps += 1
        frame = self.gemma._frame_for(obs)
        scene = self._observe_menu(menu_obs, frame)
        ctl = getattr(self.gemma, 'ctl', None)
        if self._known_menu_return and ctl is not None and ctl.on:
            host = getattr(self.gemma, '_be_host', None)
            if host is not None:
                host.handoff = 'known opening menu returned'
            else:
                self.gemma._ctl_stop('known opening menu returned', obs.elapsed_s, drop=True)
                ctl = None
        if (self.on_menu and not ((RTC_PREFETCH or RTC_OPEN_HOLD_FIX or BORROWED_EYES_CTL)
                              and committed_left_s(self.gemma, obs) > 0)
                and not (hasattr(self.gemma, "_be_host") and
                (committed_left_s(self.gemma, obs) > 0 or self.gemma._be_host.pending is not None))
                and not (ctl is not None and ctl.on)   # no menu probes while a controller plays
                and (self._known_menu_return or menu_obs.elapsed_s <= PROBE_OPEN_S
                     or coach_reads_menu(getattr(self.gemma, 'notes', '')))):
            option = self._start_candidate(menu_obs)
            if option is not None:
                action = self.inputs.play(option, obs.info['width'], obs.info['height'], scene, self.world)
                _r21_external_start(self.gemma, obs, action)
                self.previous = option.label
                self.step_s = time.time() - began
                return action
            if menu_obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action('skip')            # between two candidates: let the last one take effect
        action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    # what the Play cell prints
    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)

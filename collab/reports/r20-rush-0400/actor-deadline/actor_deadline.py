# Actor inference is the only changed policy path in this experiment.
from concurrent.futures import TimeoutError as ActorWaitTimeout

ACTOR_WAIT_BUDGET_S = 0.100
ACTOR_MAX_REPLY_AGE_S = 1.200
ACTOR_MAX_SCREEN_DELTA = 0.045
ACTOR_DEADLINE_STATS = dict(submitted=0, busy=0, timed_out=0, applied=0, stale=0, errors=0)

class DeadlineActor:
    """One in-flight reply; a deadline miss preserves the active input program."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gga-actor')
        self.pending = None
        self.epoch = 0

    def reset(self):
        self.epoch += 1
        # Keep a running request in its slot until it exits, even across reset.
        if self.pending is not None and self.pending[0].cancel():
            self.pending = None

    def poll(self, small, crop):
        if self.pending is None:
            return None
        future, epoch, issued, observed, requested_crop = self.pending
        if not future.done():
            return None
        self.pending = None
        try:
            text = future.result()
        except Exception as exc:
            ACTOR_DEADLINE_STATS['errors'] += 1
            print('actor error:', repr(exc)[:160])
            return None
        if (epoch != self.epoch or time.monotonic() - issued > ACTOR_MAX_REPLY_AGE_S
                or crop != requested_crop
                or small.shape != observed.shape
                or float(np.abs(small - observed).mean()) > ACTOR_MAX_SCREEN_DELTA):
            ACTOR_DEADLINE_STATS['stale'] += 1
            return None
        ACTOR_DEADLINE_STATS['applied'] += 1
        return text

    def decide(self, request, small, crop, deadline):
        text = self.poll(small, crop)
        if text is not None:
            return text
        if self.pending is not None:
            ACTOR_DEADLINE_STATS['busy'] += 1
            return None
        now = time.monotonic()
        if now >= deadline:
            ACTOR_DEADLINE_STATS['timed_out'] += 1
            return None
        future = self.pool.submit(MANAGER.generate, *request())
        self.pending = (future, self.epoch, now, small.copy(), crop)
        ACTOR_DEADLINE_STATS['submitted'] += 1
        try:
            # Bounded local wait; this never waits on a previous inference call.
            future.result(timeout=max(0.0, deadline - time.monotonic()))
        except ActorWaitTimeout:
            ACTOR_DEADLINE_STATS['timed_out'] += 1
            return None
        except Exception:
            # poll() owns logging and clears the slot on a backend error.
            pass
        return self.poll(small, crop)

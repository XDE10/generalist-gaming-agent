import asyncio
import gzip
import hashlib
import json
import time

class TimingTrace:
    def __init__(self, goal_frame):
        self.goal_frame = goal_frame
        self.decisions = []
        self.checkpoints = []
        self.errors = []
        self.sample_ms = 0.0

    def install(self, stack, game):
        from src.game_forge.lockstep_adapter import _TRUTH_JS, _scoped_attribute
        browser = game._browser
        pictured = browser._run_pictured_frame
        next_frame = 0

        async def sample():
            nonlocal next_frame
            result = await pictured()
            frame = browser.episode_frame
            if frame < next_frame and frame != self.goal_frame:
                return result
            next_frame = frame + 100
            began = time.perf_counter()
            try:
                score = await asyncio.wait_for(browser.page.evaluate(_TRUTH_JS), timeout=.35)
                self.checkpoints.append(dict(frame=frame,phase=score.get('phase'),
                    score=score.get('score'),best_score=score.get('best_score')))
            except Exception as exc:
                self.errors.append(dict(frame=frame,error=type(exc).__name__))
            finally:
                self.sample_ms += 1000*(time.perf_counter()-began)
            return result

        stack.enter_context(_scoped_attribute(browser, '_run_pictured_frame', sample))

    def decision(self, obs, action, params, receipt, agent, stats, elapsed_ms):
        model = getattr(agent, 'gemma', None)
        self.decisions.append(dict(frame=obs.frame,last_receipt=obs.last_action,
            tool=action.tool,params=params,receipt=receipt,policy_route=getattr(model,'mode',None),
            action_note=str(getattr(model,'last_action',''))[:180],
            coach_pending=getattr(model,'pending_plan',None) is not None,
            coach_counters={k:stats.get(k,0) for k in ('calls','fallbacks','errors','prompt_tokens')},
            actor_step_ms=round(elapsed_ms,2)))

    def save(self, path, arm, game, seed):
        body=dict(arm=arm,game=game,seed=seed,frames=self.goal_frame,
                  decisions=self.decisions,score_checkpoints=self.checkpoints,
                  read_errors=self.errors,score_probe_total_ms=round(self.sample_ms,2))
        zipped = gzip.compress(json.dumps(body,allow_nan=False,separators=(',',':')).encode(),mtime=0)
        temp=path.with_suffix('.tmp')
        temp.write_bytes(zipped)
        temp.replace(path)
        return dict(sha256=hashlib.sha256(zipped).hexdigest(),decisions=len(self.decisions),
                    checkpoints=len(self.checkpoints),read_errors=len(self.errors),
                    probe_total_ms=round(self.sample_ms,2))

from pathlib import Path
import ast

here = Path(__file__).resolve().parent
deadline = here.parent
fixture = deadline / 'cpu-shape-130'
source = (fixture / 'candidate/agent.py').read_text(encoding='utf-8')

def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)

actor_path = deadline / 'actor_deadline.py'
original_actor = actor_path.read_text(encoding='utf-8').strip()
actor = replace_once(original_actor, 'ACTOR_MAX_REPLY_AGE_S = 1.200', '''ACTOR_PREFETCH_WINDOW_S = 0.350
ACTOR_MAX_REPLY_AGE_S = 1.200''')
actor = replace_once(actor, 'stale=0, errors=0)', 'stale=0, errors=0, prefetched=0)')
old = '''        now = time.monotonic()
        future = self.pool.submit(MANAGER.generate, *request())
        self.pending = (future, self.epoch, now, small.copy(), crop)
        ACTOR_DEADLINE_STATS['submitted'] += 1'''
actor = replace_once(actor, old, '        future = self._submit(request, small, crop)')
new = '''    def _submit(self, request, small, crop):
        now = time.monotonic()
        future = self.pool.submit(MANAGER.generate, *request())
        self.pending = (future, self.epoch, now, small.copy(), crop)
        ACTOR_DEADLINE_STATS['submitted'] += 1
        return future

    def prefetch(self, request, small, crop):
        if self.pending is not None:
            return
        self._submit(request, small, crop)
        ACTOR_DEADLINE_STATS['prefetched'] += 1

'''
actor = replace_once(actor, '    def decide(self, request, small, crop, deadline):', new + '    def decide(self, request, small, crop, deadline):')
source = replace_once(source, original_actor, actor)
request = '''        def request():
            return (SYSTEM_ACT, [self._view(frame)], self._act_prompt(info, el, refused, skey),
                    '', T('ACT_MAX_TOKENS'), 'line')
'''
old = '''            def request():
                return (SYSTEM_ACT, [self._view(frame)], self._act_prompt(info, el, refused, skey),
                        '', T('ACT_MAX_TOKENS'), 'line')
'''
source = replace_once(source, old, '')
old = '        # Let the timed part of the running program finish: a reply now would cut it (the model plans'
new = request + '''
        # Leave the SDK's active program alone while warming its next Actor reply.
        program_left = getattr(obs, 'program_left_s', 0.0)
        if 0.0 < program_left <= ACTOR_PREFETCH_WINDOW_S and not refused:
            self.actor.prefetch(request, small, self.box)
            self.mode = 'commit'
            return Action('skip'), 0.0

'''
source = replace_once(source, old, new + old)
ast.parse(source)
(here / 'agent.py').write_text(source, encoding='utf-8')
(here / 'actor_deadline.py').write_text(actor + '\n', encoding='utf-8')

runner = (fixture / 'g4-game.py').read_text(encoding='utf-8')
runner = replace_once(runner, "root/arm/'agent.py'", "Path(os.environ['RUSH_PREFETCH_AGENT']) if arm == 'prefetch' else root/arm/'agent.py'")
runner = replace_once(runner, "non_agent_s=enter-ready,", "program_left_s=obs.program_left_s, non_agent_s=enter-ready,")
ast.parse(runner)
(here / 'g4-game.py').write_text(runner, encoding='utf-8')


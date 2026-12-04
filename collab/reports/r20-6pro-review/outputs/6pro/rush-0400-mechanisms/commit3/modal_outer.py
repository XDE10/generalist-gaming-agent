"""[提案] Reuse the existing StartStep after an acknowledged release, at most three probes."""
def _md_agent_step(self, obs, tools):
    g = self.gemma
    gate = g._modal_gate
    host = _md_host(g)
    receipt = obs.last_action or {}
    if (obs.elapsed_s < self.last_elapsed
            or any(x.get('code') in ('reload','relaunch') for x in receipt.get('dropped',[]) or [])):
        return _md_old_agent_step(self,obs,tools)
    if gate.release_sent is not None:
        if gate.released(obs) and _md_same_release_view(gate,obs):
            gate.release_sent = None
            gate.open_until = obs.frame + 12*4
            gate.probes = 0
            self.opening_started_at = obs.elapsed_s
            self.start_index = 0
            self.menu_since = 0.0
            self.inputs = type(self.inputs)()
        else:
            gate.release_sent = None
            return _md_old_agent_step(self,obs,tools)
    if obs.frame < gate.open_until:
        if not _md_same_release_view(gate,obs):
            gate.open_until = -1
            g.plan_t = None
            return _md_old_agent_step(self,obs,tools)
        if obs.program_left_s > 0:
            return Action('skip')
        scene = Scene(obs.image)
        local = replace(obs,elapsed_s=obs.elapsed_s-self.opening_started_at)
        self.steps += 1
        option = self._start_candidate(local) if gate.probes < 3 and self.candidates else None
        if option is not None:
            gate.probes += 1
            action = self.inputs.play(option,obs.info['width'],obs.info['height'],scene,self.world)
            host.invalidate('bounded StartStep modal probe')
            actor = getattr(g,'rtc_actor',None)
            if actor is not None: actor.invalidate()
            return action
        # Normal planner gets a chance to run between the bounded probes.
        return _md_old_agent_step(self,obs,tools)
    action = _md_old_agent_step(self,obs,tools)
    # The core just observed a completed interval. Replace only this not-yet-sent
    # proposal, never a program already owned by the SDK.
    if gate.eligible(host,obs):
        gate.reason = 'six calibrated completed NO_EFFECT windows after scene jump; fresh '+gate.hint[2]
        gate.release_view = (gate.previous[0].copy(),gate.previous[1])
        g._ctl_stop(gate.reason,obs.elapsed_s,drop=True)
        if g.pending_plan is not None:
            g.pending_plan.cancel(); g.pending_plan=None
        token = getattr(BACKGROUND_COACH,'rtc_token',None)
        if token is not None: token.cancel()
        g.convo = CoachConvo(); g.plan_t=None
        actor = getattr(g,'rtc_actor',None)
        if actor is not None: actor.invalidate()
        g.ctl_events.append('modal handoff '+gate.reason)
        host.invalidate('modal release')
        g.ctl_note = gate.reason
        if g.table.has('wait') and 'release_inputs' in g.table.props('wait'):
            release = Action('wait',{'duration_ms':0,'release_inputs':True})
        elif g.table.has('sequence'):
            release = Action('sequence',{'steps':[{'keys':[],'buttons':[],'duration_ms':0}]})
        else:
            gate.reason = 'release tool unavailable'
            return Action('skip')
        gate.release_sent = (obs.frame,release.tool)
        gate.cool_until=obs.frame+30*4
        gate.count=0
        return release
    return action


if MODAL_HANDOFF:
    _md_old_agent_step = Agent.step
    Agent.step = _md_agent_step

"""Independent Commit-3 builder. Shared passive evidence, independent policy switch."""
from pathlib import Path
HERE=Path(__file__).resolve().parent

def apply_to_cells(nb):
    s=''.join(nb['cells'][13]['source'])
    # When composed, the Eyes observer must run before this single passive consumer.
    anchor='            self._be_observe(obs, frame)\n' if '            self._be_observe(obs, frame)\n' in s else '        self.steps += 1\n'
    if s.count(anchor)!=1: raise ValueError('modal observation hook mismatch')
    s=s.replace(anchor,anchor+'        if hasattr(self, "_modal_gate"):\n            self._modal_observe(obs, frame)\n',1)
    anchor="        # The coach's controller plays every grid point between model replies (variant C)."
    if s.count(anchor)!=1: raise ValueError('modal completion hook mismatch')
    s=s.replace(anchor,'        if hasattr(self,"_modal_gate"):\n            if self._modal_gate.eligible(_md_host(self),obs):\n                return Action("skip"), 0.0\n            if obs.program_left_s > 0 or _md_host(self).pending is not None:\n                return Action("skip"), 0.0\n\n'+anchor,1)
    if 'class EvidenceLedger:' not in s:
        s+='\n'+(HERE/'evidence.py').read_text(encoding='utf-8')+'\n'
    s+='\n'+(HERE/'modal_runtime.py').read_text(encoding='utf-8')+'\n'
    nb['cells'][13]['source']=s.splitlines(keepends=True)
    s=''.join(nb['cells'][19]['source'])
    anchor='        if (self.on_menu and '
    if s.count(anchor)!=1: raise ValueError('modal outer guard mismatch')
    s=s.replace(anchor,"        if (not (hasattr(self.gemma,'_modal_gate') and getattr(obs,'program_left_s',0)>0)\n                and self.on_menu and ",1)
    s+='\n'+(HERE/'modal_outer.py').read_text(encoding='utf-8')+'\n'
    nb['cells'][19]['source']=s.splitlines(keepends=True)
    return nb

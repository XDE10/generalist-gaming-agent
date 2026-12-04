"""Build an independent off-by-default Commit-2 notebook from restart-only base."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path


def apply_to_cells(nb):
    here = Path(__file__).resolve().parent
    def change(index, before, after):
        source = ''.join(nb['cells'][index]['source'])
        if source.count(before) != 1:
            raise ValueError(f'cell {index}: expected one anchor: {before[:100]!r}')
        nb['cells'][index]['source'] = source.replace(before,after).splitlines(keepends=True)
    change(13, '        self.steps += 1\n',
           '        self.steps += 1\n        if hasattr(self, "_be_host"):\n'
           '            self._be_observe(obs, frame)\n')
    change(13, "        # The coach's controller plays every grid point between model replies (variant C).",
           '        if hasattr(self, "_be_host"):\n'
           '            if obs.program_left_s > 0 or self._be_host.pending is not None:\n'
           '                return Action("skip"), 0.0\n'
           '            if self._be_host.handoff:\n'
           '                return self._be_release(W,H,el,skey)\n\n'
           "        # The coach's controller plays every grid point between model replies (variant C).")
    change(13, "        why = ('scene change' if delta > BIG_CHANGE else",
           "        why = ('scene change' if delta > BIG_CHANGE and not hasattr(self, '_be_host') else")
    change(13, '            if c.still >= CTL_STILL:',
           "            if c.still >= CTL_STILL and not hasattr(self, '_be_host'):")
    change(13, '            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)\n',
           '            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)\n'
           '            if hasattr(self, "_be_host") and self._be_host.handoff:\n'
           '                return self._be_release(W,H,el,skey)\n')
    change(19, '            if option is not None:\n',
           '            if option is not None:\n'
           '                if hasattr(self.gemma, "_be_host"):\n'
           '                    self.gemma._be_host.invalidate("external StartStep input")\n')
    change(19, '        if (self.on_menu and not (ctl is not None and ctl.on)',
           '        if (self.on_menu and not (hasattr(self.gemma, "_be_host") and\n'
           '                (obs.program_left_s > 0 or self.gemma._be_host.pending is not None))\n'
           '                and not (ctl is not None and ctl.on)')
    code = ''.join(nb['cells'][13]['source']) + '\n' + (here/'evidence.py').read_text(encoding='utf-8') + '\n' + (here/'integration.py').read_text(encoding='utf-8')
    ast.parse(code)
    nb['cells'][13]['source'] = code.splitlines(keepends=True)
    return nb


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path); parser.add_argument('output',type=Path)
    args = parser.parse_args()
    before = args.baseline.read_text(encoding='utf-8')
    after = json.dumps(apply_to_cells(json.loads(before)),ensure_ascii=False,indent=1)+'\n'
    args.output.write_text(after,encoding='utf-8')
    args.output.with_suffix('.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                    fromfile='a/entry.ipynb',tofile='b/entry.ipynb')),encoding='utf-8')
    print(json.dumps({'baseline_sha256':hashlib.sha256(before.encode()).hexdigest(),
                      'candidate_sha256':hashlib.sha256(after.encode()).hexdigest()}))

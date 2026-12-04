"""G2/G3 follow-up to the pinned R21 source, applied after rtc/causal patches.

Only current Coach UI context, bounded UI proposals and controller string/set
methods change here. No assets, model calls, ledger classification or G4 timing
code is read or executed. Each edit requires the exact previously reviewed node.
"""
from __future__ import annotations

import ast
import hashlib


BASE_CANDIDATE_SHA256 = 'a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea'
ANCHORS = {
    '_CTL_CONTAINER_CALLS': 'eb90507b9e00aa565c854d8260ebed8b51734f86eb460a218362977252ad16c8',
    '_ctl_call_error': '211fee6310e6326cf2b57b4a1054e4de1cdcff1e4026d73210d9d898167940ae',
    '_CTL_GENERIC_EXAMPLES': '44ca312d9ed2023545f99f3370f89a78c06c60d6b16885bf6f57d19867e2333d',
    'be_ui_candidates': '3c75a46ef0ed83714ea3557bd0da31a3a9d9d3fefa17915f8046e9e7f57f64f1',
    'BE_HELP': 'aefe414d6382333bc3c703ff401c6a0438e7a551683ec3bed1a3fdbaa35e4b1f',
    '_be_plan': '958062dc200c4b2b5c67c8e8758f5be1246c770ae369d5797c7f4e8c2911e479',
}


UI_CANDIDATES = '''def be_ui_candidates(cur):
    """Bounded edge-pair proposals; a relaxed scan runs only below three boxes."""
    rgb = cur[::max(1, cur.shape[0]//40), ::max(1, cur.shape[1]//56)].astype(_BENP.int16)
    h, w = rgb.shape[:2]
    result, seen = [], set()

    def centers(indices):
        if not len(indices): return []
        groups = _BENP.split(indices, _BENP.flatnonzero(_BENP.diff(indices)>1)+1)
        return [int((g[0]+g[-1])//2) for g in groups[:20]]

    def scan(threshold, min_edge, relaxed):
        edge = _BENP.zeros((h, w), dtype=bool)
        edge[1:] |= _BENP.max(_BENP.abs(rgb[1:]-rgb[:-1]), axis=2) > threshold
        edge[:,1:] |= _BENP.max(_BENP.abs(rgb[:,1:]-rgb[:,:-1]), axis=2) > threshold
        rows = centers(_BENP.flatnonzero(edge.sum(axis=1)>=max(4, w//14)))
        for i, top in enumerate(rows):
            if relaxed and top < int(.12*h):
                continue
            # Strict keeps adjacent edges; relaxed may cross one internal line.
            for j in range(i+1, min(i+(3 if relaxed else 2), len(rows))):
                bottom = rows[j]
                if not 26 <= (bottom-top)*1000/h <= 480: continue
                cols = centers(_BENP.flatnonzero(edge[top:bottom+1].sum(axis=0)>=max(3, (bottom-top)*.5)))
                for k, left in enumerate(cols):
                    for m in range(k+1, min(k+(3 if relaxed else 2), len(cols))):
                        right = cols[m]
                        if (not 38 <= (right-left)*1000/w <= 510 or
                                not .35 <= ((right-left)/w)/((bottom-top)/h) <= 9): continue
                        if min(edge[top,left:right+1].mean(), edge[bottom,left:right+1].mean()) < min_edge:
                            continue
                        box = ((left+right)*999//(2*w), (top+bottom)*999//(2*h),
                               left*999//w, top*999//h, right*999//w, bottom*999//h)
                        cell = (box[0]//35, box[1]//35)
                        if cell in seen:
                            continue
                        seen.add(cell)
                        result.append(box)
                        if len(result) == 10:
                            return

    scan(38, .35, False)
    if len(result) >= 3:
        return tuple(result)
    scan(22, .22, True)
    return tuple(result)'''


EXAMPLES_ADDITION = '''Use the current screenshot text to confirm what each UI proposal means; avoid Reset, Credits and Quit.
Explicit coordinates below illustrate syntax only: replace them with observed, intended controls before use.
def control(s): return s.pair_interact_cycle(sources=[(180,720)], targets=[(650,420)], end_btn=(880,850))
def control(s): return s.work_and_shop_cycle('clicks 450 600 12', shop_buttons=[(780,340),(780,510)], work_burst=4)
'''


def once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError('G23 replacement anchor mismatch: ' + old[:100])
    return source.replace(old, new, 1)


def apply(nb):
    source = ''.join(nb['cells'][13]['source'])
    nodes = {}
    for node in ast.parse(source).body:
        name = (node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                node.targets[0].id if isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) else None)
        if name in ANCHORS:
            if name in nodes:
                raise ValueError('duplicate G23 source anchor: ' + name)
            nodes[name] = node
    edits = []
    for name, expected in ANCHORS.items():
        if name not in nodes:
            raise ValueError('missing G23 source anchor: ' + name)
        node = nodes[name]
        original = ast.get_source_segment(source, node)
        actual = hashlib.sha256(original.replace('\r\n', '\n').encode()).hexdigest()
        if actual != expected:
            raise ValueError('changed G23 source anchor: ' + name + ' ' + actual)
        if name == 'be_ui_candidates':
            replacement = UI_CANDIDATES
        elif name == '_CTL_CONTAINER_CALLS':
            replacement = original[:-1] + ",\n                        'join', 'startswith', 'endswith', 'strip', 'split', 'lower', 'upper', 'add', 'discard'}"
        elif name == '_ctl_call_error':
            # Python 3.12 except* is also an exception-handler construct.
            replacement = once(original, '(_ast.Try, _ast.Raise)', '(_ast.Try, _ast.TryStar, _ast.Raise)')
        elif name == '_CTL_GENERIC_EXAMPLES':
            replacement = original[:-3] + EXAMPLES_ADDITION + '"""'
        elif name == 'BE_HELP':
            replacement = once(original, 'up to 14 candidate center pairs', 'up to 10 candidate center pairs')
        elif name == '_be_plan':
            replacement = once(original,
                "    args[2] += '\\nCompleted action evidence:\\n' + self._be_host.feedback()",
                "    buttons = [(cx, cy, x1-x0, y1-y0) for cx, cy, x0, y0, x1, y1 in self._be_host.buttons[:10]]\n"
                "    args[2] += '\\nUI_BUTTONS(0..999): ' + repr(buttons)\n"
                "    args[2] += '\\nUNBLOCKED_DIRS: ' + repr(list(self._be_host.dirs))\n"
                "    args[2] += '\\nCompleted action evidence:\\n' + self._be_host.feedback()")
        else:
            raise AssertionError(name)
        edits.append((node.lineno-1, node.end_lineno, replacement+'\n'))
    lines = source.splitlines(keepends=True)
    for first, last, replacement in sorted(edits, reverse=True):
        lines[first:last] = [replacement]
    updated = ''.join(lines)
    compile(updated, 'G23:cell13', 'exec')
    nb['cells'][13]['source'] = updated.splitlines(keepends=True)
    return nb

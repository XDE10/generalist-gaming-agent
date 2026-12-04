from pathlib import Path
import ast, hashlib, json
ROOT=Path(__file__).resolve().parents[3]
p=ROOT/'review-fixes/eyes-r4-fix/entry.ipynb'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea'
s=''.join(json.loads(p.read_bytes())['cells'][13]['source'])
t=ast.parse(s)
def find(name):
 for n in t.body:
  if name=='EvidenceLedger._classify' and isinstance(n,ast.ClassDef) and n.name=='EvidenceLedger':
   return next(x for x in n.body if isinstance(x,ast.FunctionDef) and x.name=='_classify')
  if isinstance(n,ast.FunctionDef) and n.name==name:return n
  if isinstance(n,ast.Assign) and any(isinstance(a,ast.Name) and a.id==name for a in n.targets):return n
 raise AssertionError(name)
def source(n):return ''.join(s.splitlines(True)[n.lineno-1:n.end_lineno])
old_classify=source(find('EvidenceLedger._classify'))
new_classify=old_classify.replace('        net = int((changed & ~background).sum())\n','        net_mask = changed & ~background\n        net = int(net_mask.sum())\n',1)
anchor='        if net == 0 and static_window:\n'
addition='''        if op["op"] in ("click", "clicks", "drag"):
            points = [op["xy"]] + ([op["xy2"]] if op["op"] == "drag" else [])
            local_mask = _be_pointer_local_mask(changed.shape, points)
            local_area = int(local_mask.sum())
            local_net = int((net_mask & local_mask).sum())
            total_area = changed.shape[0] * changed.shape[1]
            if (local_net >= max(8, int(0.03 * local_area))
                    or net >= max(45, int(0.015 * total_area))):
                return self.finish("EFFECT", "calibrated click/drag visual transition above two static neutral windows",
                                   True, visual, net)
'''
assert new_classify.count(anchor)==1
new_classify=new_classify.replace(anchor,addition+anchor)
old_shop=source(find('work_and_shop_cycle'))
new_shop=old_shop.replace('        if phase=="shop":\n','        if phase=="shop" and gate!="unsent":\n',1)
shop_old='''            if gate in ("effect","no_effect"):
                st["work_left"]=burst
                st["phase"]="work"
            # Unknown only rotates the poll cursor. It never starts a cooldown.
'''
shop_new='''            st["work_left"]=burst
            st["phase"]="work"
            # Settled unknowns resume work without penalty; unsent proposals retain the shop cursor.
'''
assert new_shop.count(shop_old)==1
new_shop=new_shop.replace(shop_old,shop_new)
old_help=source(find('_R4_BE_HELP'))
new_help=old_help.replace('  Unknown shops poll onward; confirmed NO_EFFECT cools only that exact point for 15 decision grids.\n','  Settled unknown shops advance once and resume work without cooldown; unsent shops retry the same point.\n  Confirmed NO_EFFECT cools only that exact point for 15 decision grids.\n')
assert new_help!=old_help
helper='''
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
'''
changes=[('EvidenceLedger._classify',old_classify,new_classify),('work_and_shop_cycle',old_shop,new_shop),('_R4_BE_HELP',old_help,new_help)]
header='''"""G1: calibrated pointer visual transitions and shop work recovery.

Apply after the frozen rtc_patch and causal_patch. Strict per-node source hashes
reject any unexpected predecessor; this module never edits the source baseline.
The result records visual transition only, never score or progress attribution.
"""
from __future__ import annotations
import ast
import hashlib

'''
body=header+'REPLACEMENTS = [\n'
for name,old,new in changes:
 body+='    ('+repr(name)+', '+repr(hashlib.sha256(old.encode()).hexdigest())+', '+repr(new)+'),\n'
body+=']\n\nHELPER = '+repr(helper)+'\n\n'
body+='''def _node(tree, name):
    for node in tree.body:
        if name == "EvidenceLedger._classify" and isinstance(node, ast.ClassDef) and node.name == "EvidenceLedger":
            return next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "_classify")
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node
    raise AssertionError("G1 source anchor missing: " + name)


def apply(nb):
    source = "".join(nb["cells"][13]["source"])
    assert "def _be_pointer_local_mask(" not in source, "G1 already applied or conflicting helper"
    tree, lines = ast.parse(source), source.splitlines(keepends=True)
    edits = []
    for name, expected, replacement in REPLACEMENTS:
        node = _node(tree, name)
        original = "".join(lines[node.lineno-1:node.end_lineno])
        actual = hashlib.sha256(original.encode()).hexdigest()
        assert actual == expected, f"G1 anchor changed for {name}: {actual} != {expected}"
        edits.append((node.lineno-1, node.end_lineno, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    source = "".join(lines).rstrip() + "\\n\\n" + HELPER.lstrip()
    compile(source, "g1:cell13", "exec")
    nb["cells"][13]["source"] = source.splitlines(keepends=True)
    return nb
'''
# Render multiline source constants as readable literals.
for name,old,new in changes:
 body=body.replace(repr(new),"r'''"+new+"'''")
body=body.replace(repr(helper),"r'''"+helper+"'''")
out=ROOT/'review-fixes/patches/g1_patch.py';out.write_text(body)
print(out,hashlib.sha256(out.read_bytes()).hexdigest())

"""G1: calibrated pointer visual transitions and shop work recovery.

Apply after the frozen rtc_patch and causal_patch. Strict per-node source hashes
reject any unexpected predecessor; this module never edits the source baseline.
The result records visual transition only, never score or progress attribution.
"""
from __future__ import annotations
import ast
import hashlib

REPLACEMENTS = [
    ('EvidenceLedger._classify', 'a0a49b1fc022aef840fc7cd3c8a73fe0d94cbca5c616c4d34010311a9a7dfab2', r'''    def _classify(self, p, pixels, player, duration):
        self.dirs = ()
        changed = self.mask(p["before"], pixels)
        visual = int(changed.sum())
        covered, static_window = self._window(p['start'],self.frame)
        if not covered:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing continuous 20FPS window frames", True, visual)
        if not p.get("representation_complete", True):
            return self.finish("INSUFFICIENT_EVIDENCE", "compiled action only partially represents requested command", True, visual)
        if p.get("neutral"):
            self.baselines.append((p["start"], self.frame, p["before"], pixels.copy(), self.epoch, self.crop,
                                   self._window(p["start"],self.frame)[1]))
            return self.finish("INSUFFICIENT_EVIDENCE", "neutral calibration, not a tested action", True, visual)
        covered, static_window = self._window(p['start'],self.frame)
        if not covered:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing continuous 20FPS window frames", True, visual)
        candidates = [b for b in self.baselines if b[4:6] == (self.epoch, self.crop) and b[6]
                      and self.frame-b[1] <= 30*self.grid and b[1] < p["start"]
                      and b[1]-b[0] == duration and self.same(b[2], p["before"])]
        pair = next(((a,b) for a in candidates for b in candidates if a[1] < b[0]), None)
        if pair is None or len(p["ops"]) != 1:
            return self.finish("INSUFFICIENT_EVIDENCE", "missing independent background or mixed actions",
                               True, visual)
        background = self.mask(pair[0][2], pair[0][3]) | self.mask(pair[1][2], pair[1][3])
        net_mask = changed & ~background
        net = int(net_mask.sum())
        if background.any():
            return self.finish("INSUFFICIENT_EVIDENCE", "dynamic baseline cannot mask an action", True, visual, net)
        op = p["ops"][0]; before_player = p["player"]
        key = op.get("key") if op["op"] == "tap" else None
        if key in self.DIRECTIONS and player and before_player and player[2] == before_player[2]:
            dx = player[0]-before_player[0]-p["shift"][0]
            dy = player[1]-before_player[1]-p["shift"][1]
            ux, uy = ((0,-1),(1,0),(0,1),(-1,0))[self.DIRECTIONS.index(key)]
            height,width = changed.shape
            px0,py0 = before_player[0]*width/1000,before_player[1]*height/1000
            px1,py1 = player[0]*width/1000,player[1]*height/1000
            x0,x1 = max(0,int(min(px0,px1))-2),min(width,int(max(px0,px1))+3)
            y0,y1 = max(0,int(min(py0,py1))-2),min(height,int(max(py0,py1))+3)
            local_witness = bool((changed & ~background)[y0:y1,x0:x1].any())
            if dx*ux+dy*uy >= 6 and abs(dx*uy-dy*ux) <= 3 and net and local_witness:
                self.dirs = (key,)
                return self.finish("EFFECT", "aligned tracked-object displacement above neutral baseline",
                                   True, visual, net)
        if op["op"] in ("click", "clicks", "drag"):
            points = [op["xy"]] + ([op["xy2"]] if op["op"] == "drag" else [])
            local_mask = _be_pointer_local_mask(changed.shape, points)
            local_area = int(local_mask.sum())
            local_net = int((net_mask & local_mask).sum())
            total_area = changed.shape[0] * changed.shape[1]
            if (local_net >= max(8, int(0.03 * local_area))
                    or net >= max(45, int(0.015 * total_area))):
                return self.finish("EFFECT", "calibrated click/drag visual transition above two static neutral windows",
                                   True, visual, net)
        if net == 0 and static_window:
            return self.finish("NO_EFFECT", "complete raw-frame window unchanged after two static neutral windows",
                               True, visual, net)
        return self.finish("INSUFFICIENT_EVIDENCE", "visual change without attributable state witness",
                           True, visual, net)
'''),
    ('work_and_shop_cycle', '92e906f4a8806bbb51162208debd4605f59c67fe3031bb8422fec956f768c41f', r'''def work_and_shop_cycle(self, primary_cmd, shop_buttons=None, work_burst=8):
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
'''),
    ('_R4_BE_HELP', '2f9ab85a1f65dff9ff441582a2aa01fa5c5d554ba50fa0b1b8dd83270dc16ff3', r'''_R4_BE_HELP = """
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
'''),
]

HELPER = r'''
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

def _node(tree, name):
    for node in tree.body:
        if name == "EvidenceLedger._classify" and isinstance(node, ast.ClassDef) and node.name == "EvidenceLedger":
            return next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "_classify")
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node
    raise ValueError("G1 source anchor missing: " + name)


def apply(nb):
    source = "".join(nb["cells"][13]["source"])
    if "def _be_pointer_local_mask(" in source:
        raise ValueError("G1 already applied or conflicting helper")
    tree, lines = ast.parse(source), source.splitlines(keepends=True)
    edits = []
    for name, expected, replacement in REPLACEMENTS:
        node = _node(tree, name)
        original = "".join(lines[node.lineno-1:node.end_lineno])
        actual = hashlib.sha256(original.encode()).hexdigest()
        if actual != expected:
            raise ValueError(f"G1 anchor changed for {name}: {actual} != {expected}")
        edits.append((node.lineno-1, node.end_lineno, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    source = "".join(lines).rstrip() + "\n\n" + HELPER.lstrip()
    compile(source, "g1:cell13", "exec")
    nb["cells"][13]["source"] = source.splitlines(keepends=True)
    return nb

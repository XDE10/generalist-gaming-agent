"""Prepare a stronger G23 contract test without changing frozen repository files."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path('/workspace/scratch/e877fab8152f')
FIXES=ROOT/'repo/collab/r21-02-6pro-review/review-fixes'
OUT=ROOT/'c3_g23_candidate';OUT.mkdir(exist_ok=True)
old=(FIXES/'tests/test_g23.py').read_text()
if hashlib.sha256(old.encode()).hexdigest()!='02182ecf2d8ee1236b0b25de9d45b3f6b87630cdb68742aa6bc213f8edf7455e':
 raise RuntimeError('C2 frozen G23 source changed')
replaced="    require('up to 10 candidate center pairs' in ns['BE_HELP'], 'host help has stale candidate bound')\n    return {'additional_examples':pair+shop,'guidance':text,'real_mount_rate_claimed':False}\n"
replacement="    candidate_bounds = generic_candidate_bounds(ns)\n    return {'additional_examples':pair+shop,'guidance':text,'real_mount_rate_claimed':False,\n            'actual_candidate_bounds':candidate_bounds}\n"
if old.count(replaced)!=1:raise RuntimeError('expected exactly one stale bound assertion')
source=old.replace(replaced,replacement)
helper='''def generic_candidate_bounds(ns):
    """Bind the help bound to real grid detection, controller state and Coach."""
    declaration = 's.ui_buttons: up to 14 candidate center pairs (x,y), each coordinate on 0..999.'
    help_rows = [line for line in ns['BE_HELP'].splitlines() if line.startswith('s.ui_buttons:')]
    require(help_rows == [declaration], 'host help must declare the unique actual fourteen-candidate bound')
    height, width, cells, pitch, left, top = 80, 112, 15, 4, 18, 12
    pixels = np.full((height, width, 3), 20, dtype=np.int16)
    for k in range(cells+1):
        pixels[top+k*pitch, left:left+cells*pitch+1] = 100
        pixels[top:top+cells*pitch+1, left+k*pitch] = 100
    boxes = ns['be_ui_candidates'](pixels)
    require(isinstance(boxes, tuple) and len(boxes) == 14, 'real lattice must exercise all fourteen detector candidates')
    require(all(len(b) == 6 and all(type(v) is int and 0 <= v <= 999 for v in b)
                and b[2] <= b[0] <= b[4] and b[3] <= b[1] <= b[5] for b in boxes),
            'lattice candidates must retain bounded integer center/enclosure geometry')
    centers = tuple(b[:2] for b in boxes)
    matched = set()
    for x, y in centers:
        px, py = x*width/999, y*height/999
        column, row = int((px-left)//pitch), int((py-top)//pitch)
        require(1 <= column < cells-1 and 1 <= row < cells-1,
                'candidate must be inside an independently generated interior grid cell')
        require(abs(px-(left+(column+.5)*pitch)) < .4*pitch
                and abs(py-(top+(row+.5)*pitch)) < .4*pitch,
                'candidate is a line/border rather than an interior cell center')
        matched.add((row,column))
    require(len(matched) == 14, 'fourteen proposals must represent fourteen distinct real cells')
    agent, info = new_agent(ns, command='')
    q = agent.gemma
    controller = "def control(s):\\n    s.mem['ui'] = list(s.ui_buttons)\\n    return ''"
    q._ctl_advice('CODE:\\n'+controller)
    require(q.ctl is not None and q.ctl.src == controller,
            'coordinate observer must mount through the real controller advice parser')
    agent.step(fixture_observation(400, info, pixels), TOOLS)
    require(np.array_equal(q.ctl_vnow, pixels), 'production controller view differs from the known lattice')
    require(q._be_host.buttons == boxes, 'production ledger lost or remapped a real lattice candidate')
    observed = tuple(q.ctl.mem.get('ui', ()))
    require(observed == centers and len(observed) == 14,
            'real Controller.call/CtlState must preserve all fourteen centers in order')
    request = q._plan_request(info, 20., '')
    coach = request_field(request, 'UI_BUTTONS(0..999)')
    expected = [(x,y,x1-x0,y1-y0) for x,y,x0,y0,x1,y1 in boxes[:10]]
    require(len(coach) == 10 and coach == expected,
            'actual Coach request must keep exactly the first ten centers and extents')
    require(tuple((b[0],b[1]) for b in coach) == observed[:10],
            'controller and Coach coordinates are on different grids or in a different order')
    require(declaration in request[0], 'actual Coach system prompt lacks the verified controller declaration')
    require(q._be_host.buttons == boxes and tuple(q.ctl.mem['ui']) == centers,
            'constructing the Coach request must not truncate or mutate controller evidence')
    return {'declared_controller_cap':14, 'real_grid_candidates':boxes,
            'distinct_interior_cells':len(matched), 'actual_controller_centers':observed,
            'actual_coach_first_ten':coach, 'coach_cap':10,
            'entry_path':'synthetic grid -> Agent.step -> ledger -> Controller.call/CtlState -> mounted _plan_request',
            'candidate_or_state_injection':False, 'real_model_called':False}


'''
if source.count('CASES=[\n')!=1:raise RuntimeError('unexpected case registration')
source=source.replace('CASES=[\n',helper+'CASES=[\n')
compile(source,'c3_g23_candidate/test_g23.py','exec')
baseline_nodes={n.name:n for n in ast.parse(old).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
new_nodes={n.name:n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
preserved=[name for name in baseline_nodes if name!='generic_examples']
if any(ast.dump(baseline_nodes[name])!=ast.dump(new_nodes[name]) for name in preserved):
 raise RuntimeError('changed an existing unrelated function')
old_generic=baseline_nodes['generic_examples'];new_generic=new_nodes['generic_examples']
if [ast.dump(n) for n in old_generic.body[:-2]]!=[ast.dump(n) for n in new_generic.body[:-2]]:
 raise RuntimeError('changed another generic_examples assertion')
old_cases=next(n for n in ast.parse(old).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CASES' for t in n.targets))
new_cases=next(n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CASES' for t in n.targets))
if ast.dump(old_cases)!=ast.dump(new_cases):raise RuntimeError('changed case names/order')
(OUT/'test_g23.py').write_text(source)
(OUT/'runtime_loader.py').write_bytes((FIXES/'tests/runtime_loader.py').read_bytes())
candidate=(FIXES/'eyes-r4-fix/entry.ipynb').read_bytes()
if hashlib.sha256(candidate).hexdigest()!='942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c':
 raise RuntimeError('runtime is not frozen C2 notebook')
(OUT/'candidate-c2.ipynb').write_bytes(candidate)
identity=dict(frozen_runtime_commit='bc624bae8d2b89e9d848940b32cba49dddd24851',
 candidate_notebook_sha256=hashlib.sha256(candidate).hexdigest(),
 original_test_sha256=hashlib.sha256(old.encode()).hexdigest(),
 proposed_test_sha256=hashlib.sha256(source.encode()).hexdigest(),
 runtime_loader_sha256=hashlib.sha256((OUT/'runtime_loader.py').read_bytes()).hexdigest(),
 preserved_function_count=len(preserved),preserved_functions=preserved,
 generic_examples_other_assertions_ast_equal=True,case_registration_ast_equal=True,
 replacement_statement_line=new_generic.body[-2].lineno,
 helper_start=new_nodes['generic_candidate_bounds'].lineno,helper_end=new_nodes['generic_candidate_bounds'].end_lineno,
 release_evidence_eligible=False)
(OUT/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
print(json.dumps(identity,indent=2))

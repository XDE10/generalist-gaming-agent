"""Non-release mutation checks of the proposed G23 semantic replacement."""
import hashlib,json,sys,traceback
from pathlib import Path
ROOT=Path('/workspace/scratch/e877fab8152f/c3_g23_candidate')
sys.path.insert(0,str(ROOT))
from runtime_loader import load_notebook,cleanup
from test_g23 import generic_examples
source=(ROOT/'candidate-c2.ipynb').read_bytes()
mutations=[
 ('controller_truncated_to_ten',
  'self.ui_buttons = tuple(b[:2] for b in h.buttons) if h else ()',
  'self.ui_buttons = tuple(b[:2] for b in h.buttons[:10]) if h else ()',
  'real Controller.call/CtlState must preserve all fourteen centers in order'),
 ('controller_order_reversed',
  'self.ui_buttons = tuple(b[:2] for b in h.buttons) if h else ()',
  'self.ui_buttons = tuple(b[:2] for b in reversed(h.buttons)) if h else ()',
  'real Controller.call/CtlState must preserve all fourteen centers in order'),
 ('coach_expanded_to_fourteen',
  'self._be_host.buttons[:10]',
  'self._be_host.buttons[:14]',
  'actual Coach request must keep exactly the first ten centers and extents'),
 ('coach_center_shifted_one',
  'buttons = [(cx, cy, x1-x0, y1-y0)',
  'buttons = [(cx+1, cy, x1-x0, y1-y0)',
  'actual Coach request must keep exactly the first ten centers and extents'),
]
rows=[]
for name,before,after,expected in mutations:
 nb=json.loads(source);cell=''.join(nb['cells'][13]['source'])
 if cell.count(before)!=1:raise RuntimeError(('mutation anchor count',name,cell.count(before)))
 nb['cells'][13]['source']=cell.replace(before,after).splitlines(keepends=True)
 path=ROOT/(name+'.ipynb');path.write_text(json.dumps(nb)+'\n')
 ns=load_notebook(path)
 try:
  generic_examples(ns)
 except AssertionError as error:
  row=dict(name=name,status='REJECTED' if str(error)==expected else 'WRONG_FAILURE',error=str(error))
 except Exception as error:
  row=dict(name=name,status='WRONG_FAILURE',error=repr(error),traceback=traceback.format_exc())
 else:
  row=dict(name=name,status='ACCEPTED')
 finally:
  cleanup(ns)
 row['runtime_mutation_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();rows.append(row)
 print(name,row['status'],flush=True)
report=dict(scope='scratch source mutations only; no release or performance evidence',
 frozen_runtime_commit='bc624bae8d2b89e9d848940b32cba49dddd24851',
 baseline_notebook_sha256=hashlib.sha256(source).hexdigest(),
 proposed_test_sha256=hashlib.sha256((ROOT/'test_g23.py').read_bytes()).hexdigest(),
 optimization=sys.flags.optimize,mutations=rows,
 passed=all(row['status']=='REJECTED' for row in rows))
out=ROOT/('mutations-optimized.json' if sys.flags.optimize else 'mutations-normal.json')
out.write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(0 if report['passed'] else 1)

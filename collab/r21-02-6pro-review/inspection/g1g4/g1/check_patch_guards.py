#!/usr/bin/env python3
"""Strict G1 patch guards, deliberately valid under normal Python and -O."""
from pathlib import Path
import ast, copy, hashlib, importlib.util, json, sys
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'inspection/g1g4/g1/predecessor-a4dc.ipynb'
PATCH=ROOT/'review-fixes/patches/g1_patch.py'
spec=importlib.util.spec_from_file_location('g1_guard_patch',PATCH)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=json.loads(SOURCE.read_bytes())
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!='a4dcf7f51c1acc8d2deba02597a8f89daa7b00aca020657ae875d17caa1dabea':
    raise RuntimeError('Guard fixture predecessor unexpectedly changed')
checks=[]
a=m.apply(copy.deepcopy(base));b=m.apply(copy.deepcopy(base))
if a!=b:raise RuntimeError('G1 application is not deterministic')
checks.append(dict(check='two_independent_applies_identical',status='PASS'))
for name,expected,replacement in m.REPLACEMENTS:
    bad=copy.deepcopy(base);s=''.join(bad['cells'][13]['source']);lines=s.splitlines(True)
    node=m._node(ast.parse(s),name)
    # A comment changes exact source without relying on a semantic parser error.
    lines[node.lineno-1]=lines[node.lineno-1].rstrip('\n')+' # deliberate anchor tamper\n'
    bad['cells'][13]['source']=lines
    try:m.apply(bad)
    except ValueError as exc:
        if 'anchor changed for '+name not in str(exc):raise
        checks.append(dict(check='tampered_'+name,status='PASS',rejection=str(exc)))
    else:raise RuntimeError('Tampered node accepted: '+name)
try:m.apply(a)
except ValueError as exc:
    if 'already applied' not in str(exc):raise
    checks.append(dict(check='double_apply_rejected',status='PASS',rejection=str(exc)))
else:raise RuntimeError('Double application accepted')
result=dict(python_optimized=bool(sys.flags.optimize),patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(),
            predecessor_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),checks=checks,passes=len(checks),failures=0)
print(json.dumps(result,ensure_ascii=False,indent=2))

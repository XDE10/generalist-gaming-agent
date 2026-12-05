"""Deterministic build, application of patch, and CPU-only attestation checks."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_review import build, BASELINE_SHA, HERE, PREVIOUS_CANDIDATE_SHA, PREDECESSOR_PATH, INCREMENTAL_PATCH
from preflight import REQUIRED_ENV
from source_audit import check_identity


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_export(root: Path, manifest: dict, reference: dict) -> None:
    expected = {'agent.py': reference['agent_export_sha256']}
    expected.update({'agent_modules/' + name + '.py': sha
                     for name, sha in reference['emitted_module_sha256'].items()})
    declared = {'agent.py': manifest['agent_export_sha256']}
    declared.update({'agent_modules/' + name + '.py': sha
                     for name, sha in manifest['emitted_module_sha256'].items()})
    if declared != expected:
        raise ValueError('export declarations differ from independent rebuild')
    for relative, sha in expected.items():
        path = root / relative
        if not path.is_file() or path.is_symlink() or digest(path) != sha:
            raise ValueError('actual export bytes differ: ' + relative)


def readiness_attestation(baseline: Path, candidate: Path, manifest: dict) -> dict:
    """Keep B0's original attestation, then independently attest the new layer.

    Cell 20 remains byte-frozen. Its prefix hashes are historical B0 provenance;
    the current prefix is independently rebuilt and bound by readiness_proof.
    """
    import build_g4_readiness as readiness
    frozen = readiness.DEFAULT_SOURCE_BUNDLE
    if (digest(frozen / 'entry.ipynb') != readiness.DEFAULT_NOTEBOOK_SHA256 or
            digest(frozen / 'manifest.json') != readiness.DEFAULT_MANIFEST_SHA256 or
            json.loads((frozen / 'manifest.json').read_bytes()).get('build_method') == 'R21_G4_readiness_postbuild'):
        raise ValueError('readiness attestation requires exact legacy B0 before recursion')
    parent = run(baseline, frozen / 'entry.ipynb')
    rows = [dict(row, name='b0/' + row['name']) for row in parent['checks']]
    expected = digest(candidate)
    stage = manifest['readiness_stage']
    if stage not in ('freshness', 'combined'):
        raise ValueError('unknown readiness stage')
    with tempfile.TemporaryDirectory(prefix='r21-readiness-attestation-') as tmp:
        roots = [Path(tmp) / name for name in ('first', 'second')]
        rebuilt = [readiness.build(frozen, root, readiness.DEFAULT_NOTEBOOK_SHA256,
                                  readiness.DEFAULT_PARENT_COMMIT,
                                  readiness.DEFAULT_MANIFEST_SHA256, stage=stage)
                   for root in roots]
        def closure(root):
            return {p.relative_to(root).as_posix(): digest(p)
                    for p in root.rglob('*') if p.is_file()}
        closures = [closure(root) for root in roots]
        actual = closure(candidate.parent)
        rows.append(dict(name='readiness_two_clean_builds_and_committed_closure',
                         passed=closures[0] == closures[1] == actual,
                         files=len(actual), expected_sha256=expected))
        verify_export(candidate.parent, manifest, rebuilt[0])
        rows.append(dict(name='readiness_actual_exports_consistent', passed=True))
        rejected = []
        for relative in ['agent.py'] + ['agent_modules/' + n + '.py' for n in readiness.MODULES]:
            path = roots[0] / relative
            original = path.read_bytes()
            try:
                path.write_bytes(original + b'\n# synthetic readiness tamper\n')
                verify_export(roots[0], rebuilt[0], rebuilt[1])
            except ValueError:
                rejected.append(relative)
            finally:
                path.write_bytes(original)
        rows.append(dict(name='readiness_export_tampering_rejected',
                         passed=len(rejected) == 5, rejected=rejected))
    before = json.loads((frozen / 'entry.ipynb').read_bytes())
    after = json.loads(candidate.read_bytes())
    changed = [i for i, (a, b) in enumerate(zip(before['cells'], after['cells'])) if a != b]
    rows.append(dict(name='readiness_changes_only_decision_cells',
                     passed=changed == [10, 13] and len(before['cells']) == len(after['cells'])
                     and all({k:v for k,v in before['cells'][i].items() if k != 'source'} ==
                             {k:v for k,v in after['cells'][i].items() if k != 'source'} for i in changed),
                     changed_cells=changed))
    cell20 = readiness.source(after, 20)
    rows.append(dict(name='readiness_cell20_byte_frozen',
                     passed=cell20 == readiness.source(before, 20)
                     and readiness.digest_bytes(cell20.encode()) == manifest['frozen_cell20_sha256']))
    current = [{'cell':i, 'sha256':readiness.digest_bytes(readiness.source(after, i).encode())}
               for i, c in enumerate(after['cells'][:20]) if c['cell_type'] == 'code']
    proof = manifest['readiness_proof']
    rows.append(dict(name='readiness_external_prefix_hashes_current',
                     passed=current == proof['retained_code_sha256']
                     and proof['input_notebook_sha256'] == readiness.DEFAULT_NOTEBOOK_SHA256
                     and proof['input_manifest_sha256'] == readiness.DEFAULT_MANIFEST_SHA256
                     and proof['input_bundle_commit_claim'] == readiness.DEFAULT_PARENT_COMMIT
                     and proof['frozen_cell20_sha256'] == manifest['frozen_cell20_sha256']))
    rows.append(dict(name='readiness_hot_functions_byte_identical',
                     passed=readiness.protected_geometry(readiness.source(before, 13)) ==
                            readiness.protected_geometry(readiness.source(after, 13))))
    check_identity(candidate, manifest)
    rows.append(dict(name='readiness_source_manifest_identity', passed=True))
    return dict(candidate_sha256=expected, test_sha256=digest(__file__), checks=rows,
                passed=sum(row['passed'] for row in rows), total=len(rows),
                scope='B0 original checks plus frozen Cell20 and independent readiness rebuild; CPU source only')


def run(baseline: Path, candidate: Path) -> dict:
    rows=[]
    expected=digest(candidate)
    manifest=json.loads(candidate.with_name('manifest.json').read_text())
    if manifest.get('build_method') == 'R21_G4_readiness_postbuild':
        return readiness_attestation(baseline, candidate, manifest)
    with tempfile.TemporaryDirectory(prefix='r21-build-test-') as tmp:
        root=Path(tmp)
        first=build(baseline,root/'first')
        second=build(baseline,root/'second')
        rows.append(dict(name='two_clean_builds_byte_identical',passed=first['candidate_sha256']==second['candidate_sha256']==expected,
                         sha256=expected))
        try:
            verify_export(root/'first', first, second)
            verify_export(candidate.parent, manifest, second)
            exports_ok=True
            export_error=None
        except ValueError as error:
            exports_ok=False
            export_error=str(error)
        rows.append(dict(name='source_and_actual_exports_consistent',passed=exports_ok,error=export_error))
        tamper_caught=[]
        for relative in ['agent.py'] + ['agent_modules/'+name+'.py' for name in first['emitted_module_sha256']]:
            path=root/'first'/relative
            untouched=path.read_bytes()
            try:
                path.write_bytes(untouched+b'\n# harmless synthetic tamper\n')
                verify_export(root/'first', first, second)
            except ValueError:
                tamper_caught.append(relative)
            finally:
                path.write_bytes(untouched)
        rows.append(dict(name='actual_export_tampering_rejected',passed=len(tamper_caught)==5,rejected=tamper_caught))
        try:
            build(baseline,root/'first')
        except ValueError as error:
            rejects_nonempty='nonempty' in str(error)
        else:
            rejects_nonempty=False
        rows.append(dict(name='nonempty_output_rejected',passed=rejects_nonempty))
        patchroot=root/'patch-application';patchroot.mkdir()
        shutil.copyfile(baseline,patchroot/'entry.ipynb')
        proc=subprocess.run(['git','apply','--check',str((root/'first/entry.ipynb.patch').resolve())],cwd=patchroot,capture_output=True,text=True)
        if proc.returncode==0:
            proc=subprocess.run(['git','apply',str((root/'first/entry.ipynb.patch').resolve())],cwd=patchroot,capture_output=True,text=True)
        valid_patch = proc.returncode==0 and digest(patchroot/'entry.ipynb')==expected
        tampered_baseline=root/'tampered-baseline.ipynb'
        tampered_baseline.write_bytes(baseline.read_bytes()+b' ')
        try:
            build(tampered_baseline, root/'refuse-tampered')
        except ValueError as error:
            baseline_rejected='unrecognized baseline' in str(error)
        else:
            baseline_rejected=False
        shutil.copyfile(baseline,patchroot/'entry.ipynb')
        corrupt_patch=root/'corrupt.patch'
        patch_bytes=(root/'first/entry.ipynb.patch').read_bytes()
        corrupt_patch.write_bytes(patch_bytes.replace(b'@@ -',b'@@ invalid -',1))
        negative=subprocess.run(['git','apply','--check',str(corrupt_patch)],cwd=patchroot,capture_output=True,text=True)
        shutil.copyfile(HERE/PREDECESSOR_PATH,patchroot/'entry.ipynb')
        incremental=subprocess.run(['git','apply','--check',str((root/'first'/INCREMENTAL_PATCH).resolve())],cwd=patchroot,capture_output=True,text=True)
        if incremental.returncode==0:
            incremental=subprocess.run(['git','apply',str((root/'first'/INCREMENTAL_PATCH).resolve())],cwd=patchroot,capture_output=True,text=True)
        incremental_ok=incremental.returncode==0 and digest(patchroot/'entry.ipynb')==expected
        rows.append(dict(name='unified_patch_applies_to_isolated_baseline_copy',passed=valid_patch and incremental_ok and baseline_rejected and negative.returncode!=0,
                         exit_code=proc.returncode,stderr=proc.stderr,tampered_baseline_rejected=baseline_rejected,
                         corrupt_patch_rejected=negative.returncode!=0,corrupt_patch_stderr=negative.stderr,
                         incremental_patch_applied=incremental_ok,predecessor_sha256=PREVIOUS_CANDIDATE_SHA))
    before=json.loads(baseline.read_bytes());after=json.loads(candidate.read_bytes())
    changed=[i for i,(a,b) in enumerate(zip(before['cells'],after['cells'])) if a!=b]
    rows.append(dict(name='only_expected_source_cells_changed',passed=changed==[6,10,13,15,19,20]
                     and len(before['cells'])==len(after['cells'])
                     and all({k:v for k,v in before['cells'][i].items() if k!='source'}=={k:v for k,v in after['cells'][i].items() if k!='source'} for i in changed),changed_cells=changed))
    first20=[(i,hashlib.sha256(''.join(c['source']).encode()).hexdigest()) for i,c in enumerate(after['cells'][:20]) if c['cell_type']=='code']
    tree=ast.parse(''.join(after['cells'][20]['source']))
    proof=ast.literal_eval(tree.body[0].value)
    declared=[(r['cell'],r['sha256']) for r in proof['retained_code_sha256']]
    rows.append(dict(name='cell20_prefix_hashes_current',passed=declared==first20))
    # Exercise only the literal config guard, with no module import, filesystem
    # lookup, health request, server startup, or notebook cell execution.
    guard_fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_r21_require')
    config_check=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and len(n.value.args)>1 and isinstance(n.value.args[1],ast.Constant) and n.value.args[1].value=='R21 environment drift')
    guard=ast.Module(body=[guard_fn,config_check],type_ignores=[])
    prior={k:os.environ.get(k) for k in REQUIRED_ENV}
    caught=[]
    try:
        os.environ.update(REQUIRED_ENV)
        exec(compile(guard,'cell20:environment_assert','exec'),dict(os=os,generic_proof=proof))
        for key,value in REQUIRED_ENV.items():
            os.environ[key]='0' if value=='1' else '1'
            try:
                exec(compile(guard,'cell20:environment_assert','exec'),dict(os=os,generic_proof=proof))
            except RuntimeError:
                caught.append(key)
            os.environ[key]=value
    finally:
        for key,value in prior.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
    rows.append(dict(name='six_environment_drift_negatives_rejected',passed=set(caught)==set(REQUIRED_ENV),rejected=caught))
    check_identity(candidate,manifest)
    rows.append(dict(name='frozen_baseline_unchanged',passed=digest(baseline)==BASELINE_SHA))
    return dict(candidate_sha256=expected,test_sha256=digest(__file__),checks=rows,passed=sum(r['passed'] for r in rows),total=len(rows),
                scope='CPU compilation/source attestation only; full Cell20 model/runtime verification was not executed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=run(a.baseline,a.candidate);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));raise SystemExit(r['passed']!=r['total'])

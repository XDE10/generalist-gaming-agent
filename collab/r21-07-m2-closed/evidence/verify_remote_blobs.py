"""Read an explicit authorized Git object union from a network-only clone.

Usage: python verify_remote_blobs.py TARGET_SHA OUTPUT.json
Optional --audit, --base, --local, --remote-clone allow later C2/D verification.
Only changed paths in the two authorized review directories, plus exact frozen
artifact pins, are selected. No whole-tree recursive enumeration, blob-name
discovery, checkout, push, or sealed-content access is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path('/workspace/scratch/e877fab8152f')
BASE = '0aca786d82c85077809b7ad34b66ac287003dd1e'
REVIEW = 'collab/r21-02-6pro-review/review-fixes/'
OUT = 'collab/r21-07-m2-closed/'
DIRECTORIES = (REVIEW, OUT)
EXPLICIT_PIN_EXCEPTIONS = {
    'collab/r21-02-6pro-review/frozen-source/eyes-r4/candidate.ipynb',
}
SEALED = re.compile(
    r'wild_holdout_primary|replicated_holdout|'
    r'(?<![A-Za-z0-9])s(?:2[4-9]|30)(?![A-Za-z0-9])|pulse', re.I)
HEX40 = re.compile(r'[0-9a-f]{40}\Z')
HEX64 = re.compile(r'[0-9a-f]{64}\Z')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def authorize(path, *, pin=False):
    require(isinstance(path, str) and path, 'path must be a nonempty string')
    require(not SEALED.search(path), 'sealed path rejected before blob access: '+path)
    p = PurePosixPath(path)
    require(not p.is_absolute() and str(p) == path and
            all(x not in ('.', '..') for x in p.parts) and
            '\\' not in path and '\0' not in path,
            'noncanonical repository path: '+repr(path))
    require(path.startswith(DIRECTORIES) or (pin and path in EXPLICIT_PIN_EXCEPTIONS),
            'unauthorized path: '+path)
    return path


def environment():
    require(not os.environ.get('GIT_ALTERNATE_OBJECT_DIRECTORIES'),
            'alternate object-store environment is forbidden')
    require(not os.environ.get('GIT_OBJECT_DIRECTORY'),
            'object-directory override is forbidden')
    env = os.environ.copy()
    for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR'):
        env.pop(key, None)
    env['GIT_NO_LAZY_FETCH'] = '1'
    env['GIT_NO_REPLACE_OBJECTS'] = '1'
    env['GIT_TERMINAL_PROMPT'] = '0'
    return env


ENV = environment()


def git(repo, *args, input_bytes=None, check=True):
    return subprocess.run(
        ['git', '--literal-pathspecs', '-C', str(repo),
         '-c', 'gc.auto=0', '-c', 'maintenance.auto=false', *args],
        input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=ENV, check=check)


def output(repo, *args):
    return git(repo, *args).stdout


def config(repo, name):
    result = git(repo, 'config', '--get', name, check=False)
    require(result.returncode in (0, 1), 'cannot read configuration: '+name)
    return result.stdout.decode().strip()


def entries(repo, commit, paths):
    """Exact path lookup; no recursive or wildcard whole-repository scan."""
    paths = sorted(paths)
    result = {}
    if not paths:
        return result
    raw = output(repo, 'ls-tree', '-z', '--full-name', commit, '--', *paths)
    for item in raw.split(b'\0'):
        if not item:
            continue
        head, name = item.split(b'\t', 1)
        mode, kind, oid = head.decode().split()
        path = name.decode()
        require(path in paths, 'unexpected tree lookup result: '+path)
        require(kind == 'blob' and mode in ('100644', '100755'),
                'expected an ordinary file blob: '+path)
        result[path] = (mode, kind, oid)
    return result


def blob_bytes(repo, oids):
    """Batch-read only explicitly admitted object IDs, with lazy fetch disabled."""
    ordered = sorted(set(oids))
    if not ordered:
        return {}
    raw = git(repo, 'cat-file', '--batch',
              input_bytes=(''.join(x+'\n' for x in ordered)).encode()).stdout
    result = {}
    pos = 0
    for expected in ordered:
        end = raw.index(b'\n', pos)
        fields = raw[pos:end].decode().split()
        require(len(fields) == 3 and fields[0] == expected and fields[1] == 'blob',
                'missing or invalid explicit blob: '+expected)
        size = int(fields[2])
        data = raw[end+1:end+1+size]
        require(len(data) == size and raw[end+1+size:end+2+size] == b'\n',
                'invalid Git batch boundary')
        result[expected] = data
        pos = end+2+size
    require(pos == len(raw), 'unexpected trailing batch content')
    return result


def changed_paths(local, base, commit):
    # Name/status only, with rename detection and external content transforms off.
    raw = output(local, 'diff-tree', '--no-commit-id', '--name-status', '-z',
                 '-r', '--no-renames', '--no-ext-diff', '--no-textconv',
                 base, commit, '--', *DIRECTORIES)
    fields = raw.rstrip(b'\0').split(b'\0') if raw else []
    require(len(fields) % 2 == 0, 'unexpected name/status metadata')
    live, deleted = set(), []
    for index in range(0, len(fields), 2):
        status, path = fields[index].decode(), fields[index+1].decode()
        authorize(path)
        require(status in ('A', 'M', 'D', 'T'), 'unexpected change kind: '+status)
        if status == 'D':
            deleted.append(path)
        else:
            live.add(path)
    return live, sorted(deleted)


def no_alternates(remote):
    require(not (remote/'objects/info/alternates').exists(),
            'local alternate store is forbidden')
    require(not (remote/'objects/info/http-alternates').exists(),
            'HTTP alternate store is forbidden')
    require((remote/'objects').resolve().is_relative_to(remote.resolve()),
            'object store resolves outside independent clone')
    require(output(remote, 'rev-parse', '--is-bare-repository').strip() == b'true',
            'expected the independent bare clone')
    origin = config(remote, 'remote.origin.url')
    require(origin.rstrip('/').removesuffix('.git') ==
            'https://github.com/XDE10/generalist-gaming-agent',
            'unexpected network origin')
    require(config(remote, 'remote.origin.promisor') == 'true' and
            config(remote, 'remote.origin.partialclonefilter') == 'blob:none',
            'expected the network blob:none partial clone')
    return origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--base', default=BASE)
    parser.add_argument('--local', type=Path, default=ROOT/'repo')
    parser.add_argument('--remote-clone', type=Path,
                        default=ROOT/'remote-readback-a4e6984.git')
    parser.add_argument('--audit', type=Path,
                        default=ROOT/'repo'/OUT/'audit.json')
    args = parser.parse_args()
    require(HEX40.fullmatch(args.commit) and HEX40.fullmatch(args.base),
            'explicit 40-hex commit IDs required')
    require(not args.destination.exists(), 'refusing to overwrite prior receipt')
    started = datetime.now(timezone.utc).isoformat()
    audit_bytes = args.audit.read_bytes()
    audit = json.loads(audit_bytes)
    code_commit = audit['tested_code_commit']
    require(HEX40.fullmatch(code_commit), 'invalid frozen code identity')
    pins = audit['frozen_artifact_blobs']
    require(isinstance(pins, list) and pins, 'frozen artifact pins are required')
    canonical = json.dumps(pins, sort_keys=True, separators=(',', ':'),
                           ensure_ascii=False).encode()
    require(sha(canonical) ==
            audit['source_lineage']['frozen_source_blob_manifest_sha256'],
            'frozen pin-list canonical hash mismatch')
    pin_map = {}
    for pin in pins:
        path = authorize(pin['path'], pin=True)
        require(path not in pin_map, 'duplicate frozen artifact path')
        require(pin['git_type'] == 'blob' and
                pin['git_mode'] in ('100644', '100755') and
                HEX40.fullmatch(pin['git_blob_oid']) and
                HEX64.fullmatch(pin['sha256']), 'invalid frozen pin: '+path)
        pin_map[path] = pin

    # All pin identities and byte hashes are checked before any remote fetch.
    local_pins = entries(args.local, code_commit, pin_map)
    require(len(local_pins) == len(pin_map), 'frozen artifact absent from code commit')
    pin_data = blob_bytes(args.local, [pin['git_blob_oid'] for pin in pins])
    for path, pin in pin_map.items():
        require(local_pins[path] ==
                (pin['git_mode'], 'blob', pin['git_blob_oid']),
                'frozen mode/OID mismatch: '+path)
        require(sha(pin_data[pin['git_blob_oid']]) == pin['sha256'],
                'frozen SHA256 mismatch: '+path)
    code_tree = output(args.local, 'rev-parse', code_commit+'^{tree}').decode().strip()
    require(code_tree == audit['tested_code_tree_sha'], 'frozen code-tree mismatch')
    if args.commit != code_commit:
        require(git(args.local, 'merge-base', '--is-ancestor',
                    code_commit, args.commit, check=False).returncode == 0,
                'delivery commit is not a descendant of pinned tested code')

    changed, deleted = changed_paths(args.local, args.base, args.commit)
    paths = changed | set(pin_map)
    local_entries = entries(args.local, args.commit, paths)
    require(len(local_entries) == len(paths), 'missing authorized target blob')
    for path, pin in pin_map.items():
        require(local_entries[path] == local_pins[path],
                'target changes pinned tested artifact: '+path)
    wanted = sorted({item[2] for item in local_entries.values()})
    local_data = blob_bytes(args.local, wanted)
    origin = no_alternates(args.remote_clone)
    print(json.dumps({'stage':'pins_verified_before_remote_access',
                      'frozen_paths':len(pins), 'changed_paths':len(changed),
                      'union_paths':len(paths), 'unique_blobs':len(wanted)}), flush=True)

    log_path = ROOT/(args.destination.stem+'.fetch.log')
    require(not log_path.exists(), 'refusing to overwrite prior fetch log')
    commands = []
    with log_path.open('xb') as log:
        # If a future C2/D commit is absent, retrieve only its metadata graph.
        present = git(args.remote_clone, 'cat-file', '-e',
                      args.commit+'^{commit}', check=False).returncode == 0
        if not present:
            command = ['git', '-C', str(args.remote_clone), '-c', 'gc.auto=0',
                       '-c', 'maintenance.auto=false', 'fetch', '--filter=blob:none',
                       '--no-tags', '--no-write-fetch-head', '--no-recurse-submodules',
                       'origin', args.commit]
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           env=ENV, check=True, timeout=120)
            commands.append({'purpose':'explicit target metadata', 'returncode':0,
                             'requested_commit':args.commit, 'filter':'blob:none'})
        command = ['git', '-C', str(args.remote_clone), '-c', 'gc.auto=0',
                   '-c', 'maintenance.auto=false', 'fetch', '--no-tags',
                   '--no-write-fetch-head', '--no-recurse-submodules', 'origin',
                   *wanted]
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                       env=ENV, check=True, timeout=120)
        commands.append({'purpose':'explicit authorized blobs', 'returncode':0,
                         'requested_oids':wanted})
    no_alternates(args.remote_clone)
    remote_entries = entries(args.remote_clone, args.commit, paths)
    require(remote_entries == local_entries, 'remote authorized tree differs')
    require(not entries(args.remote_clone, args.commit, deleted),
            'deleted target paths exist remotely')
    remote_tree = output(args.remote_clone, 'rev-parse',
                         args.commit+'^{tree}').decode().strip()
    require(remote_tree == output(args.local, 'rev-parse',
                                  args.commit+'^{tree}').decode().strip(),
            'remote target tree identity differs')
    remote_data = blob_bytes(args.remote_clone, wanted)
    rows = []
    for path, (mode, kind, oid) in sorted(local_entries.items()):
        data = remote_data[oid]
        require(data == local_data[oid], 'remote blob byte mismatch: '+path)
        digest = sha(data)
        if path in pin_map:
            require(digest == pin_map[path]['sha256'], 'remote pinned digest mismatch')
        rows.append({'path':path, 'git_mode':mode, 'git_blob_oid':oid,
                     'size_bytes':len(data), 'sha256':digest, 'byte_equal':True,
                     'selected_by':[s for s, selected in (
                         ('changed', path in changed), ('frozen_artifact', path in pin_map))
                                    if selected]})

    # Explain current working reports separately; do not imply they were in C1.
    report_names = [OUT+x for x in ('AUDIT.md', 'audit.json', 'CHANGELOG.md',
                                    'README.md', 'evidence/invariants_audit.md',
                                    'evidence/test_assertion_changes.md')]
    current_reports = []
    for path in report_names:
        if path not in local_entries:
            continue
        working = args.local/path
        if working.is_file():
            _, _, oid = local_entries[path]
            current_digest = sha(working.read_bytes())
            current_reports.append({'path':path,
                                    'verified_commit_sha256':sha(remote_data[oid]),
                                    'current_working_sha256':current_digest,
                                    'current_bytes_equal_verified_commit':
                                        current_digest == sha(remote_data[oid])})
    results_tree_present = bool(output(args.remote_clone, 'ls-tree',
                                       args.commit, '--', OUT+'results'))
    receipt = {
        'schema':'gga.r21-07.remote-blob-readback.v2',
        'commit':args.commit, 'tree_sha':remote_tree,
        'tested_code_commit':code_commit, 'tested_code_tree_sha':code_tree,
        'method':'Existing independent network bare blob:none clone, no alternates; '
                 'explicit authorized-object fetch; complete byte comparison of '
                 'changed-path union frozen-artifact objects',
        'remote_repository':'https://github.com/XDE10/generalist-gaming-agent',
        'remote_origin_url':origin, 'remote_clone':str(args.remote_clone),
        'local_alternates':False, 'http_alternates':False,
        'object_environment_overrides':False, 'implicit_lazy_fetch_disabled':True,
        'baseline_commit':args.base, 'changed_path_scope':list(DIRECTORIES),
        'whole_repository_tree_walk':False,
        'changed_paths':len(changed), 'frozen_artifact_paths':len(pins),
        'changed_and_frozen_overlap':len(changed & set(pin_map)),
        'added_frozen_dependency_paths':sorted(set(pin_map)-changed),
        'authorized_paths':len(rows), 'unique_blobs':len(wanted),
        'frozen_pins_verified_before_remote_fetch':True,
        'frozen_pins_retained_in_target_commit':True,
        'frozen_artifact_input':{'audit_path':str(args.audit),
                                 'audit_document_sha256':sha(audit_bytes),
                                 'canonical_pin_list_sha256':sha(canonical)},
        'all_byte_equal':True, 'mismatches':[], 'sealed_blob_reads':0,
        'deleted_paths_absent':deleted,
        'fetches':commands, 'fetch_log':{'path':str(log_path),
                                       'sha256':sha(log_path.read_bytes())},
        'source_script_sha256':sha(Path(__file__).read_bytes()),
        'git_version':output(args.local, '--version').decode().strip(),
        'started_utc':started,
        'completed_utc':datetime.now(timezone.utc).isoformat(),
        'current_working_report_comparison':current_reports,
        'results_directory_present_in_verified_commit':results_tree_present,
        'delivery_scope_note':'This receipt verifies exactly the listed immutable '
                              'target objects, including all frozen artifact pins. '
                              'Changed current reports and post-freeze results are '
                              'not thereby published or remotely verified.',
        'rows':rows,
    }
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({'verified_paths':len(rows), 'unique_blobs':len(wanted),
                      'frozen_pins_verified':len(pins),
                      'added_dependencies':len(set(pin_map)-changed),
                      'receipt':str(args.destination),
                      'sha256':sha(args.destination.read_bytes())}), flush=True)


if __name__ == '__main__':
    main()

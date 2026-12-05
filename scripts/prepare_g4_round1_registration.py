#!/usr/bin/env python3
"""Mechanically register exactly the four games authorized for R21-08 round 1.

No game HTML/JS is decoded, parsed, imported, evaluated, or displayed. Runtime
files are opened in binary mode solely for SHA-256. Metadata readers select the
four named records; they do not parse the mixed clean pool or load a holdout
catalog. The two historical Forge inventory labels are retained as conflicts,
with the current user directive plus pinned four-ID manifest as the authority.

Aggregate format: SHA256(UTF8(JSON([[rel_posix_path,size,sha256], ...],
ensure_ascii=False,separators=(',',':')))); rows sort by exact relative POSIX path,
then size, then hash. There is no trailing newline in the aggregated byte string.

Example (run only by the authorized closeout owner, not during source review):
  python -B scripts/prepare_g4_round1_registration.py \
    --repo-root D:/Projects/generalist-gaming-agent \
    --sdk-root D:/Codex/Artifacts/gga-r19-gates/rush-0400/deadline/cpu-shape-130/official \
    --inventory D:/Codex/Artifacts/gga-external-references/ARGON_GGA_GAME_INVENTORY-verified.csv \
    --authorization-ref user-current-directive:P1.4-four-runtime-trees-mechanical-only \
    --output <clean-worktree>/collab/r21-08-g4-readiness/g4_round1_games_registration.json

Mechanical PASS does not grant scoring readiness, CPU release, G4 execution or
submission permission. Public SDK scoring readers are unavailable in the audited
fixture; Forge bench scoring still needs a runtime probe and a registered reader.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import unicodedata


ALLOWED_IDS = ('s22_sigil_deck', 'asteroid_capitalist', 's21_survivor_draft', 'blarglike')
ORDER = (('A', 'B'), ('B', 'A'), ('B', 'A'), ('A', 'B'))
ADMISSION_REL = 'collab/r21-07-m2-closed/handoff/m2/admission-gate-manifest.json'
ADMISSION_SHA256 = '923f0c19f06cabbee94008ca159bd55a1e92442e55e5479210c14ed01924c989'
FORGE_ENTRIES = {
    's22_sigil_deck': 'games/S22_sigil_deck/index.html',
    's21_survivor_draft': 'games/S21_survivor_draft/index.html',
}
PUBLIC_ENTRIES = {
    'asteroid_capitalist': ('Action/asteroid-capitalist/web_build', 'dist/index.html'),
    'blarglike': ('Adventure/blarglike/web_build', 'index.html'),
}
DENIED = re.compile(
    r'wild_holdout_primary|replicated_holdout|forge_holdout_blindspot'
    r'|(?:^|[/_:@\\-])s(?:2[4-9]|30)(?=$|[/_:@\\.\-])'
    r'|family[:_/\\-]pulse|(?:^|[/\\])pulse(?:$|[/\\])', re.I)
HEX64 = re.compile(r'[0-9a-f]{64}')


class RegistrationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise RegistrationError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def check_path_text(value):
    text = unicodedata.normalize('NFKC', str(value)).replace('\\', '/')
    require(not any(ord(c) < 32 for c in text), 'control character in path')
    require(not DENIED.search(text), 'sealed runtime/source path refused')
    require('data' not in (part.casefold() for part in text.split('/')), 'data path refused')


def is_link_or_reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400))


def checked_path(value, *, exists=True):
    """Check lexical path and every extant component before following a link."""
    path = Path(os.path.abspath(os.fspath(value)))
    check_path_text(path)
    cursor = Path(path.anchor)
    for part in path.parts[1:]:
        cursor /= part
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            require(not exists, 'required path missing: ' + str(path))
            break
        require(not is_link_or_reparse(info), 'symlink/reparse path refused: ' + str(cursor))
    resolved = path.resolve(strict=exists)
    check_path_text(resolved)
    require(resolved == path, 'noncanonical path refused')
    return resolved


def relative_posix(value):
    require(isinstance(value, str) and value and '\\' not in value, 'relative POSIX entry required')
    path = PurePosixPath(value)
    require(not path.is_absolute() and not path.drive and path.as_posix() == value,
            'noncanonical relative entry')
    require(all(part not in ('', '.', '..') and ':' not in part for part in path.parts),
            'entry traversal/alternate stream refused')
    check_path_text(value)
    return path


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, getattr(info, 'st_birthtime_ns', info.st_ctime_ns) if os.name == 'nt' else info.st_ctime_ns)


def directory_identity(info):
    # Directory allocation size is not stable on Windows (0 versus 4096).
    # Identity/timestamps plus an exact member-set recheck bind the directory.
    value = identity(info)
    return value[:2] + value[3:]


def hash_binary(path, expected=None):
    """The only runtime-content operation: stream raw bytes into SHA-256."""
    path = checked_path(path)
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode), 'not a regular file: ' + str(path))
    require(expected is None or identity(before) == expected, 'file changed before hashing: ' + str(path))
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == identity(before), 'opened a different file')
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(chunk)
            digest.update(chunk)
        require(identity(os.fstat(stream.fileno())) == identity(before), 'file changed while hashing')
    require(identity(path.lstat()) == identity(before) and size == before.st_size, 'file changed after hashing')
    return size, digest.hexdigest()


def metadata_pin(path, ranges, kind):
    path = checked_path(path)
    size, digest = hash_binary(path)
    return dict(path=str(path), bytes=size, sha256=digest, selected_line_ranges=ranges, kind=kind)


def four_permissions(path, expected_sha):
    pin = metadata_pin(path, [], 'four_game_permission_prefix')
    require(pin['sha256'] == expected_sha, 'independent admission-manifest SHA mismatch')
    decoder, prefix, opening = json.JSONDecoder(), '', None
    with checked_path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        for line_no, line in enumerate(stream, 1):
            prefix += line
            require(len(prefix) <= 32768, 'permission prefix is not bounded')
            if opening is None:
                match = re.search(r'"g4_allowed_games"\s*:\s*(\[)', prefix)
                if match:
                    opening = match.start(1)
            if opening is not None:
                try:
                    rows, _ = decoder.raw_decode(prefix[opening:])
                except json.JSONDecodeError:
                    continue
                break
        else:
            raise RegistrationError('four-ID permission list absent')
    require(isinstance(rows, list) and [r.get('game_id') for r in rows] == list(ALLOWED_IDS),
            'permission list must name exactly the four ordered games')
    require(all(r.get('holdout') is False and r.get('lane') == 'b_g4' and r.get('order') == i
                for i, r in enumerate(rows, 1)), 'four-game permission fields differ')
    pin['selected_line_ranges'] = [[1, line_no]]
    return rows, pin


def selected_inventory(path):
    """Parse only CSV physical lines matching the two permitted Forge IDs."""
    pin = metadata_pin(path, [], 'two_exact_forge_inventory_records')
    selected, ranges = {}, []
    names = re.compile(r'S22_sigil_deck|S21_survivor_draft', re.I)
    with checked_path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader([stream.readline()]))
        require({'scope', 'group', 'game', 'split', 'mechanism', 'entry'} <= set(header), 'inventory schema drift')
        for line_no, line in enumerate(stream, 2):
            if not names.search(line):
                continue
            values = next(csv.reader([line]))
            require(len(values) == len(header), 'selected inventory row is not a single complete CSV line')
            row = dict(zip(header, values))
            game_id = row['game'].casefold()
            if game_id not in FORGE_ENTRIES:
                continue
            require(game_id not in selected, 'duplicate selected inventory record')
            require(row['scope'] == 'repo_forge' and row['entry'] == FORGE_ENTRIES[game_id],
                    'Forge inventory entry binding differs: ' + game_id)
            require(row.get('file_present') == 'True', 'inventory does not declare a present entry')
            selected[game_id] = dict(record=row, lines=[line_no, line_no])
            ranges.append([line_no, line_no])
    require(set(selected) == set(FORGE_ENTRIES), 'missing exact Forge metadata records')
    require(hash_binary(path)[1] == pin['sha256'], 'inventory changed during selected read')
    pin['selected_line_ranges'] = ranges
    return selected, pin


def public_records(path):
    """Decode only the two selected SDK game objects, never the whole catalog."""
    pin = metadata_pin(path, [], 'two_exact_public_sdk_game_records')
    selected, ranges = {}, []
    start = re.compile(r'^\s*"(asteroid_capitalist|blarglike)"\s*:\s*(\{)')
    decoder = json.JSONDecoder()
    current = None
    buffer = ''
    first = 0
    with checked_path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        for line_no, line in enumerate(stream, 1):
            if current is None:
                match = start.match(line)
                if not match:
                    continue
                current, first = match.group(1), line_no
                require(current not in selected, 'duplicate selected SDK game')
                buffer = line[match.start(2):]
            else:
                buffer += line
            require(len(buffer) <= 32768, 'selected SDK game object too large')
            try:
                row, _ = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                continue
            require(isinstance(row, dict), 'SDK game must be an object')
            runtime, entry = PUBLIC_ENTRIES[current]
            require(row.get('entry') == runtime + '/' + entry, 'SDK entry differs from the permitted runtime')
            require(row.get('split') == 'public' and row.get('published') is True, 'SDK public admission fields differ')
            selected[current] = dict(record=row, lines=[first, line_no])
            ranges.append([first, line_no])
            current, buffer = None, ''
    require(current is None and set(selected) == set(PUBLIC_ENTRIES), 'missing/incomplete selected SDK records')
    require(hash_binary(path)[1] == pin['sha256'], 'SDK metadata changed during selected read')
    pin['selected_line_ranges'] = ranges
    return selected, pin


def runtime_inventory(root, entry):
    root = checked_path(root)
    require(root.is_dir(), 'runtime root must be a directory')
    entry = relative_posix(entry).as_posix()
    pending, files, directories, aliases = [root], [], [], set()
    # Validate every path in this already-authorized tree before reading content.
    while pending:
        directory = pending.pop()
        require(checked_path(directory).is_relative_to(root), 'directory escaped its approved root')
        before = directory.lstat()
        with os.scandir(directory) as items:
            children = sorted(items, key=lambda item: item.name)
        directories.append((directory, directory_identity(before), tuple(child.name for child in children)))
        for child in children:
            path = Path(child.path)
            relative = path.relative_to(root).as_posix()
            relative_posix(relative)
            # Windows DirEntry.stat may cache zero dev/ino; lstat retrieves the
            # same non-following file identity used again before binary hashing.
            info = path.lstat()
            require(not is_link_or_reparse(info), 'runtime symlink/reparse entry refused')
            require(checked_path(path).is_relative_to(root), 'runtime path escaped root')
            alias = unicodedata.normalize('NFKC', relative).casefold()
            require(alias not in aliases, 'case/Unicode alias collision')
            aliases.add(alias)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            else:
                require(stat.S_ISREG(info.st_mode), 'nonregular runtime object refused')
                files.append((relative, path, identity(info)))
    require(files and any(relative == entry for relative, _, _ in files), 'entry absent from runtime inventory')
    rows = []
    for relative, path, expected in sorted(files):
        size, digest = hash_binary(path, expected)
        rows.append([relative, size, digest])
    for directory, expected, members in directories:
        require(directory_identity(directory.lstat()) == expected, 'runtime directory changed while hashing: ' + str(directory))
        with os.scandir(directory) as items:
            current_members = tuple(sorted(child.name for child in items))
        require(current_members == members, 'runtime directory membership changed while hashing: ' + str(directory))
    for _, path, expected in files:
        require(identity(path.lstat()) == expected, 'runtime file changed after collection')
    entry_row = next(row for row in rows if row[0] == entry)
    return dict(runtime_dir=str(root), entry_relative_path=entry, entry_sha256=entry_row[2],
                file_count=len(rows), total_bytes=sum(row[1] for row in rows),
                path_scan=dict(directory_count=len(directories), file_count=len(files),
                               checked_relative_paths=len(directories) - 1 + len(files),
                               denied_hit_count=0, denied_hits=[],
                               symlink_or_reparse_hit_count=0),
                aggregate_sha256=sha_bytes(canonical(rows)),
                aggregate_encoding='sha256(utf8(json(rows,ensure_ascii=False,separators=(comma,colon)))) without trailing newline',
                file_columns=['relative_posix_path', 'size', 'sha256'], files=rows,
                scope='all regular files in the exact authorized runtime subtree; external network dependencies are not claimed')


def prepare(repo_root, sdk_root, inventory, output, authorization_ref, admission=None,
            admission_sha256=ADMISSION_SHA256):
    require(isinstance(authorization_ref, str) and authorization_ref.strip(), 'current directive reference required')
    require(HEX64.fullmatch(admission_sha256) is not None, 'full admission SHA-256 required')
    repo, sdk = checked_path(repo_root), checked_path(sdk_root)
    output = checked_path(output, exists=False)
    require(not output.exists(), 'output already exists; use a new file')
    admission = checked_path(admission or repo / ADMISSION_REL)
    permissions, permission_pin = four_permissions(admission, admission_sha256)
    forge, inventory_pin = selected_inventory(inventory)
    public, sdk_pin = public_records(sdk / 'games.json')
    readers_path = sdk / 'gga/readers/__init__.py'
    reader_pin = metadata_pin(readers_path, [[1, 26]], 'audited_sdk_reader_availability_source')
    with checked_path(readers_path).open('r', encoding='utf-8-sig') as stream:
        readers_source = stream.read(16385)
    require(len(readers_source) <= 16384
            and 'withheld from the participant dataset for official titles' in readers_source
            and re.search(r'^READERS\s*:\s*dict\s*=\s*\{\}', readers_source, re.M),
            'public SDK reader availability changed; register the new reader explicitly')
    require(hash_binary(readers_path)[1] == reader_pin['sha256'], 'SDK reader source changed during selected read')
    truth_pin = metadata_pin(repo / 'src/game_forge/lockstep_adapter.py', [[223, 238]], 'generic_forge_evaluator_protocol_source')
    evaluator_pin = metadata_pin(repo / 'scripts/run_wave16_g4_ab_suite.py', [[127, 152], [272, 280]],
                                 'generic_terminal_score_protocol_source_only_never_executed')
    metadata = [permission_pin, inventory_pin, sdk_pin, reader_pin, truth_pin, evaluator_pin]
    plans = []
    for index, game_id in enumerate(ALLOWED_IDS):
        if game_id in FORGE_ENTRIES:
            item = forge[game_id]
            row = item['record']
            relative = relative_posix(row['entry'])
            runtime = checked_path(repo.joinpath(*relative.parts[:-1]))
            entry = relative.name
            conflict = row['group'] == 'forge_holdout_blindspot' or row['split'] == 'forge_holdout_blindspot'
            meta = dict(kind='selected_inventory_row', path=str(checked_path(inventory)),
                        sha256=inventory_pin['sha256'], lines=item['lines'], original_record=row)
            score = dict(score_reader_mode='forge_terminal_truth_best_score', score_readiness='pending_runtime_probe',
                         score=None, normalization_reference=None, actual_reader_receipt=None,
                         observation_only_to_evaluator=True)
        else:
            item = public[game_id]
            runtime_relative, entry = PUBLIC_ENTRIES[game_id]
            runtime = checked_path(sdk / 'assets' / runtime_relative)
            conflict = False
            meta = dict(kind='selected_public_sdk_row', path=str(sdk / 'games.json'), sha256=sdk_pin['sha256'],
                        lines=item['lines'], original_record=item['record'])
            score = dict(score_reader_mode='official_reader_unavailable',
                         score_readiness='requires_registered_production_reader', score=None,
                         catalog_scoring_definition=item['record'].get('scoring'), actual_reader_receipt=None,
                         observation_only_to_evaluator=True)
        require(not output.is_relative_to(runtime) and not runtime.is_relative_to(output), 'output overlaps runtime tree')
        require(checked_path(runtime / entry).is_file(), 'registered entry is absent')
        plans.append(dict(game_id=game_id, runtime=runtime, entry=entry, metadata=meta,
                          historical_inventory_conflict=conflict, score=score, order=list(ORDER[index])))
    roots = [plan['runtime'] for plan in plans]
    require(len(set(roots)) == 4, 'four distinct runtime roots required')
    require(all(not a.is_relative_to(b) and not b.is_relative_to(a)
                for i, a in enumerate(roots) for b in roots[i + 1:]), 'runtime roots overlap')
    games = []
    for plan in plans:
        mechanical = runtime_inventory(plan['runtime'], plan['entry'])
        games.append(dict(game_id=plan['game_id'], permission=permissions[len(games)],
            admission_authority=dict(current_user_directive=authorization_ref,
                                     manifest_sha256=permission_pin['sha256'],
                                     scope='exact named runtime tree mechanical hashing only'),
            historical_inventory_conflict=plan['historical_inventory_conflict'],
            metadata_binding=plan['metadata'], mechanical_registration='PASS', **mechanical, **plan['score'],
            arm_order=plan['order'], seed=42, episode_game_s=600, episode_wall_cap_s=660))
    for pin in metadata:
        require(hash_binary(pin['path'])[1] == pin['sha256'], 'metadata changed while registering')
    result = dict(schema='gga.r21-08.round1-mechanical-registration.v1',
        mechanical_registration='PASS', scoring_readiness='NOT_CLOSED',
        gpu_execution_authorized_by_this_receipt=False, cpu_release_status='NOT_EVALUATED',
        allowed_game_ids=list(ALLOWED_IDS), metadata_sources=metadata, games=games,
        aggregate_sha256=sha_bytes(canonical([[g['game_id'], g['aggregate_sha256'], g['file_count'],
                                             g['entry_relative_path']] for g in games])),
        sealed_runtime_paths_read=0, data_paths_read=0, game_source_text_parsed=0,
        runtime_path_policy=dict(sealed_regex=DENIED.pattern, case_insensitive=True,
            unicode_normalization='NFKC', denied_path_components=['data'],
            policy_scope='actual absolute/relative runtime paths, entries and every path component; metadata explanatory fields are not paths',
            symlinks_and_windows_reparse_points='BLOCK before content read',
            denied_hit_count=0, denied_hits=[],
            checked_relative_paths=sum(g['path_scan']['checked_relative_paths'] for g in games)),
        historical_inventory_conflicts=[g['game_id'] for g in games if g['historical_inventory_conflict']],
        boundary_note='Historical inventory labels are retained. Current explicit four-ID authorization supersedes those labels only for these exact mechanical runtime reads. No other split entry is enumerated.',
        input_scope='selected permission/SDK/inventory records and their mechanical file hashes; no mixed clean-pool parse or holdout catalog load',
        scorer_note='Neon final runtime registration must bind the actual reader. Mechanical PASS supplies no game score.')
    output.parent.mkdir(parents=True, exist_ok=True)
    checked_path(output.parent)
    with output.open('xb') as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8') + b'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--sdk-root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--admission-manifest', type=Path)
    parser.add_argument('--admission-sha256', default=ADMISSION_SHA256)
    parser.add_argument('--authorization-ref', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.repo_root, args.sdk_root, args.inventory, args.output,
                     args.authorization_ref, args.admission_manifest, args.admission_sha256)
    print(json.dumps(dict(mechanical_registration=result['mechanical_registration'],
        scoring_readiness=result['scoring_readiness'], game_count=len(result['games']),
        historical_inventory_conflicts=result['historical_inventory_conflicts'],
        aggregate_sha256=result['aggregate_sha256'], output=str(args.output)), ensure_ascii=False))


if __name__ == '__main__':
    main()

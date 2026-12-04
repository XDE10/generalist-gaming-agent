"""[提案] Shared strict schemas for the offline G4 evaluation harness."""
import hashlib
import json
import math
import re
from pathlib import Path

GAMES = ('survivor_draft', 'cavebots', 'crate_vault', 'sigil_deck', 'blarglike', 'asteroid')
SEEDS = (42, 314159)
SCORE_GAMES = tuple(game for game in GAMES if game != 'cavebots')
FORGE_IDS = {'survivor_draft': 's21_survivor_draft', 'crate_vault': 's23_crate_vault',
             'sigil_deck': 's22_sigil_deck'}
PUBLIC_IDS = {'cavebots': ('cavebots',), 'blarglike': ('blarglike',),
              'asteroid': ('asteroid', 'asteroid_capitalist')}
FLAGS = {'rtc': 'GGA_RTC_PREFETCH', 'eyes': 'GGA_BORROWED_EYES_CTL',
         'modal': 'GGA_DEFEAT_MODAL_HANDOFF'}
TARGETS = {'survivor_draft': 2050, 'crate_vault': 540, 'sigil_deck': 24,
           'blarglike': 5, 'asteroid': 1260}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def integer(value, low=0, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


def valid_hash(value, length=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{%d}' % length, value) is not None


def load_json(path):
    def reject(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=reject)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def flags(factors, baseline=False):
    return {flag: ('1' if factor in factors and not baseline else '0') for factor, flag in FLAGS.items()}


def descriptor(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return {'path': path.relative_to(root).as_posix(), 'sha256': sha(path)}


def artifact_path(desc, root):
    if not isinstance(desc, dict) or not valid_hash(desc.get('sha256')):
        raise ValueError('artifact needs an exact SHA256')
    if root is None or not isinstance(desc.get('path'), str) or not desc['path']:
        raise ValueError('artifact needs an evidence root and relative path')
    root = Path(root).resolve()
    rel = Path(desc['path'])
    if rel.is_absolute():
        raise ValueError('artifact path must be relative to evidence root')
    path = (root / rel).resolve()
    path.relative_to(root)
    if not path.is_file() or path.stat().st_size == 0 or sha(path) != desc['sha256']:
        raise ValueError('artifact missing, empty, or SHA256 mismatch: ' + desc['path'])
    return path


def normalized(raw, spec):
    if not finite(raw) or not isinstance(spec, dict) or spec.get('method') != 'clipped_linear':
        return None
    floor, reference = spec.get('floor'), spec.get('reference')
    if not finite(floor) or not finite(reference) or reference <= floor or spec.get('direction') != 'maximize':
        return None
    return min(1., max(0., (raw - floor) / (reference - floor)))


def cpu_errors(cpu, factors, candidate_hash=None, evidence_root=None):
    errors = []
    if not isinstance(cpu, dict):
        return ['CPU gate must be a JSON object']
    required = ['all_independence_tests_passed', 'unknown_never_penalized',
                'no_midprogram_cut', 'stale_reply_rejected']
    reports = ['common', 'independence']
    if 'rtc' in factors:
        required.append('server_slot_reclaimed'); reports += ['rtc_fixture', 'server_cancel']
        if cpu.get('rtc_grids') != 59 or cpu.get('rtc_injected_actor_ms') != 350:
            errors.append('RTC fixture is not the pinned 350ms/59-grid experiment')
        missed, acted = cpu.get('rtc_missed'), cpu.get('rtc_non_skip')
        if not integer(missed, 0, 59) or not integer(acted, 0, 59):
            errors.append('RTC counters missing/invalid')
        elif missed > 12 or acted < 28 or missed + acted > 59:
            errors.append('RTC joint gate failed: missed<=12, non-skip>=28, disjoint counts required')
        if not valid_hash(cpu.get('rtc_fixture_sha256')):
            errors.append('RTC fixture source hash missing')
    if 'eyes' in factors:
        reports.append('eyes'); p95 = cpu.get('eyes_full_p95_ms')
        if not finite(p95) or not 0 <= p95 < 2:
            errors.append('Eyes full host path p95 must be finite and <2ms')
        if cpu.get('eyes_profile_scope') != 'full_incremental_host_path':
            errors.append('Eyes timing must cover decode/history/calibration/hash/UI integration')
    if 'modal' in factors:
        required.append('modal_false_positive_zero'); reports.append('modal')
    for key in required:
        if cpu.get(key) is not True:
            errors.append('CPU property missing/failed: ' + key)
    if not valid_hash(cpu.get('candidate_notebook_sha256')):
        errors.append('CPU validation not bound to candidate notebook SHA256')
    elif candidate_hash is not None and cpu['candidate_notebook_sha256'] != candidate_hash:
        errors.append('CPU validation belongs to a different candidate artifact')
    if cpu.get('factor_flags') != flags(factors):
        errors.append('CPU validation factor switches do not match the requested candidate')
    for name in reports:
        try:
            artifact_path(cpu.get('evidence', {}).get(name), evidence_root)
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            errors.append('CPU evidence ' + name + ': ' + str(exc))
    return errors

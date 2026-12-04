"""[提案] Fail-closed six-game paired gate; never launches GPU or submits to Kaggle."""
import argparse
import math
from pathlib import Path
from common import (GAMES, SCORE_GAMES, SEEDS, FLAGS, TARGETS, artifact_path, canonical_sha, cpu_errors,
                    finite, flags, integer, load_json, normalized, valid_hash, write_json)

PAIR_FIXED = ('model_manifest_sha256', 'wheel_manifest_sha256', 'harness_sha',
              'gpu_uuid', 'gpu_name', 'coach_think', 'coach_output_tokens', 'coach_max_tokens', 'sampling_config_sha256',
              'model_settings', 'game_source_sha256', 'normalization_spec_sha256',
              'score_metric', 'score_unit', 'score_source', 'max_running_requests',
              'concurrent_games', 'cache_policy', 'trace_config_sha256')
ARM_FIXED = ('source_sha', 'notebook_sha256', 'agent_sha256', 'factor_flags',
             'model_manifest_sha256', 'wheel_manifest_sha256', 'harness_sha',
             'gpu_uuid', 'gpu_name', 'coach_think', 'coach_output_tokens', 'coach_max_tokens',
             'sampling_config_sha256', 'model_settings', 'trace_config_sha256')
HASH_FIELDS = ('notebook_sha256', 'agent_sha256', 'model_manifest_sha256', 'wheel_manifest_sha256',
               'sampling_config_sha256', 'game_source_sha256', 'normalization_spec_sha256',
               'trace_config_sha256')


def evaluate(records, cpu_gate, factors=('rtc', 'eyes', 'modal'), candidate_arm='combined', evidence_root=None,
             score_games=SCORE_GAMES):
    errors, index, identities = [], {}, {}
    factors = tuple(factors)
    score_games = tuple(score_games)
    if score_games not in (SCORE_GAMES, GAMES):
        errors.append('predeclare exactly the five score-readable games or all six; no post-hoc exclusion')
    if not factors or len(set(factors)) != len(factors) or any(f not in FLAGS for f in factors):
        errors.append('factors must be a nonempty unique subset of rtc/eyes/modal')
    if not isinstance(candidate_arm, str) or not candidate_arm or candidate_arm == 'baseline':
        errors.append('candidate arm must be a distinct nonempty name')
    if not isinstance(records, list):
        records = []; errors.append('runs must be a JSON list')
    if len(records) != 24:
        errors.append('confirmation requires exactly 24 episodes / 12 pairs')
    for row_number, r in enumerate(records):
        if not isinstance(r, dict):
            errors.append(f'row {row_number}: not an object'); continue
        arm, game, seed = r.get('arm'), r.get('game'), r.get('seed')
        if arm not in ('baseline', candidate_arm) or game not in GAMES or type(seed) is not int or seed not in SEEDS:
            errors.append(f'row {row_number}: unknown arm/game/seed'); continue
        key = (arm, game, seed); label = '/'.join(map(str, key))
        if key in index: errors.append('duplicate run: ' + label)
        index[key] = r
        if r.get('evidence_state') != '开发对照': errors.append('wrong evidence state: ' + label)
        for name in HASH_FIELDS:
            if not valid_hash(r.get(name)): errors.append('invalid hash ' + name + ': ' + label)
        for name in ('source_sha', 'harness_sha'):
            if not valid_hash(r.get(name), 40): errors.append('invalid Git SHA ' + name + ': ' + label)
        if r.get('source_dirty') is not False or r.get('sample_routing') is not False:
            errors.append('source dirty or sample routing not disabled: ' + label)
        if r.get('factor_flags') != flags(factors, baseline=arm == 'baseline'):
            errors.append('wrong factor flags: ' + label)
        if (r.get('frames'), r.get('actual_frames'), r.get('fps'), r.get('cadence')) != (12000, 12000, 20, 4):
            errors.append('not an observed full 600s/20FPS/4-frame episode: ' + label)
        if r.get('eligible_grids') != 2999 or not integer(r.get('missed_grids'), 0, 2999):
            errors.append('invalid decision-grid denominator/count: ' + label)
        if not (integer(r.get('steps'), 0, 2999) and integer(r.get('missed_grids'), 0, 2999)
                and r['steps'] + r['missed_grids'] == 2999):
            errors.append('grid accounting mismatch: ' + label)
        if r.get('completed') is not True or type(r.get('errors')) is not int or r['errors'] != 0:
            errors.append('run incomplete/error: ' + label)
        if r.get('missing_evidence'): errors.append('runner reports missing evidence: ' + label)
        if not isinstance(r.get('gpu_uuid'), str) or not r['gpu_uuid'].startswith('GPU-'):
            errors.append('GPU identity missing: ' + label)
        if not isinstance(r.get('gpu_name'), str) or not r['gpu_name'] or 'H100' in r['gpu_name'].upper():
            errors.append('GPU identity invalid or H100 forbidden: ' + label)
        if r.get('max_running_requests') != 2 or r.get('concurrent_games') != 1:
            errors.append('MAXREQ/concurrency mismatch: ' + label)
        if (r.get('coach_think'),r.get('coach_output_tokens'),r.get('coach_max_tokens')) != (2000,1000,3000):
            errors.append('Coach must keep 2000 thinking + 1000 output = 3000 max_tokens: ' + label)
        settings = r.get('model_settings')
        if (not isinstance(settings, dict) or settings.get('family') != 'Qwen3.8-Flash-Next'
                or settings.get('weights') != 'W4A16' or settings.get('drafting') != 'NEXTN'):
            errors.append('model family/precision/drafting changed: ' + label)
        if r.get('cache_policy') not in ('persistent_server_counterbalanced', 'flushed_between_episodes'):
            errors.append('cache policy missing: ' + label)
        scored = game in score_games
        if r.get('normalized_games') != list(score_games):
            errors.append('normalization denominator differs from preregistration: '+label)
        for name in ('run_id', 'pair_id') + (('score_metric', 'score_unit') if scored else ()):
            if not isinstance(r.get(name), str) or not r[name]: errors.append('missing ' + name + ': ' + label)
        for name in ('raw_best', 'normalized'):
            if scored and not finite(r.get(name)): errors.append('non-finite/missing ' + name + ': ' + label)
            if not scored and r.get(name) is not None and not finite(r.get(name)):
                errors.append('invalid excluded-game score: '+label)
        if not scored and r.get('normalized') is not None:
            errors.append('excluded CaveBots must not contribute a normalized score: '+label)
        if finite(r.get('normalized')) and not 0 <= r['normalized'] <= 1:
            errors.append('normalized score outside [0,1]: ' + label)
        spec = r.get('normalization_spec'); computed = normalized(r.get('raw_best'), spec)
        if scored and (computed is None or not finite(r.get('normalized')) or abs(computed-r['normalized']) > 1e-9):
            errors.append('normalization inconsistent/unregistered: ' + label)
        try:
            if canonical_sha(spec) != r.get('normalization_spec_sha256'):
                errors.append('normalization specification hash mismatch: ' + label)
        except (ValueError, TypeError): errors.append('normalization specification invalid: ' + label)
        if scored and r.get('score_source') not in ('official_sdk', 'audited_evaluator', 'hud_independently_verified'):
            errors.append('score source unverified: ' + label)
        for name in ('unknown_penalties', 'midprogram_cuts', 'stale_reply_attaches', 'modal_false_positives'):
            if arm == candidate_arm and (type(r.get(name)) is not int or r[name] != 0):
                errors.append('nonzero/unmeasured safety counter ' + name + ': ' + label)
        for name in ('manifest', 'timing_trace', 'causal_trace', 'score_audit', 'safety_audit'):
            try:
                path = artifact_path(r.get('artifacts', {}).get(name), evidence_root)
                if name in ('score_audit', 'safety_audit'):
                    audit = load_json(path)
                    expected_status = ('EXCLUDED_BY_PREREGISTERED_CONTRACT' if name == 'score_audit' and not scored
                                       else 'REFERENCE_BASELINE_UNASSESSED' if name == 'safety_audit' and arm == 'baseline'
                                       else 'VERIFIED')
                    if name == 'safety_audit' and arm == 'baseline' and audit.get('status') == 'VERIFIED':
                        expected_status='VERIFIED'
                    if audit.get('status') != expected_status or audit.get('run_id') != r.get('run_id'):
                        raise ValueError('audit is not VERIFIED for this run_id')
                    if name == 'score_audit' and any(audit.get(k) != r.get(k) for k in
                            ('raw_best', 'score_metric', 'score_unit', 'score_source')):
                        raise ValueError('score audit and run row disagree')
                    if name == 'safety_audit' and any(audit.get(k) != r.get(k) for k in
                            ('unknown_penalties', 'midprogram_cuts', 'stale_reply_attaches', 'modal_false_positives',
                             'confirmed_defeat_opportunities', 'recovered_confirmed_defeats')):
                        raise ValueError('safety audit and run row disagree')
            except (ValueError, OSError, TypeError, AttributeError) as exc:
                errors.append('evidence ' + name + ' ' + label + ': ' + str(exc))
        identity = [r.get(k) for k in ARM_FIXED]
        if arm in identities and identities[arm] != identity: errors.append('rolling source/config within arm: ' + arm)
        identities[arm] = identity
    candidate_hashes = {r.get('notebook_sha256') for (a, _, _), r in index.items() if a == candidate_arm
                        and isinstance(r.get('notebook_sha256'), str)}
    errors += cpu_errors(cpu_gate, factors, next(iter(candidate_hashes)) if len(candidate_hashes) == 1 else None,
                         evidence_root)
    if len(candidate_hashes) != 1: errors.append('candidate notebook is missing or not fixed across runs')
    deltas, recoveries, opportunities = [], 0, 0
    for game in GAMES:
        for seed in SEEDS:
            b, c = index.get(('baseline', game, seed)), index.get((candidate_arm, game, seed))
            if b is None or c is None:
                errors.append(f'missing paired case: {game}/{seed}'); continue
            for name in PAIR_FIXED:
                if b.get(name) != c.get(name): errors.append(f'confounded {name}: {game}/{seed}')
            if b.get('pair_id') != c.get('pair_id') or b.get('run_id') == c.get('run_id'):
                errors.append(f'pair/run identity mismatch: {game}/{seed}')
            expected_order = ['baseline', candidate_arm]
            if (GAMES.index(game) + SEEDS.index(seed)) % 2: expected_order.reverse()
            if b.get('pair_order') != expected_order or c.get('pair_order') != expected_order:
                errors.append(f'pair not counterbalanced as preregistered: {game}/{seed}')
            bs, cs = b.get('raw_best'), c.get('raw_best')
            if finite(cs) and game in TARGETS and cs < TARGETS[game]:
                errors.append(f'{game}/{seed} below raw threshold {TARGETS[game]}')
            if game in ('sigil_deck', 'blarglike', 'asteroid') and finite(bs) and finite(cs) and cs <= bs:
                errors.append(f'no paired breakthrough: {game}/{seed}')
            if game == 'cavebots':
                if not integer(c.get('missed_grids'), 0, 2999) or c['missed_grids']/2999 >= .20:
                    errors.append(f'CaveBots/{seed} missed grids >=20% or unmeasured')
                if 'modal' in factors:
                    observed, recovered = c.get('confirmed_defeat_opportunities'), c.get('recovered_confirmed_defeats')
                    if not integer(observed) or not integer(recovered) or recovered > observed:
                        errors.append(f'CaveBots/{seed} recovery denominator absent/invalid')
                    else: opportunities += observed; recoveries += recovered
            if game in score_games and finite(b.get('normalized')) and finite(c.get('normalized')):
                d = c['normalized']-b['normalized']; deltas.append(d)
                if d < -.02: errors.append(f'normalized regression worse than -.02: {game}/{seed}')
    if 'modal' in factors and (opportunities < 1 or recoveries < 1):
        errors.append('modal factor has no independently confirmed non-reload defeat recovery across CaveBots pairs')
    mean = math.fsum(deltas)/len(deltas) if deltas else None
    expected_score_pairs = len(score_games)*len(SEEDS)
    if len(deltas) != expected_score_pairs or mean is None or mean < .02:
        errors.append('preregistered paired development mean gain <.02 or incomplete')
    return dict(evidence_state='开发对照' if records else '提案', status='PASS' if not errors else 'BLOCKED',
                eligible_for_official_packaging=not errors, candidate_arm=candidate_arm, factors=list(factors),
                errors=sorted(set(errors)), development_delta=mean, completed_score_pairs=len(deltas),
                score_denominator_games=list(score_games), expected_score_pairs=expected_score_pairs,
                required_episode_pairs=12, cavebots_score_included='cavebots' in score_games,
                official_score=None, score_claim='Development thresholds are not a leaderboard prediction; no submission was made.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True); p.add_argument('--cpu-gate', type=Path, required=True)
    p.add_argument('--evidence-root', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--factors', nargs='+', choices=tuple(FLAGS), default=list(FLAGS))
    p.add_argument('--candidate-arm', default='combined')
    p.add_argument('--normalized-games',nargs='+',choices=GAMES,default=list(SCORE_GAMES))
    a = p.parse_args()
    try: result = evaluate(load_json(a.runs), load_json(a.cpu_gate), a.factors, a.candidate_arm, a.evidence_root,a.normalized_games)
    except (ValueError, OSError, TypeError, AttributeError, KeyError) as exc:
        result = {'evidence_state': '提案', 'status': 'BLOCKED', 'eligible_for_official_packaging': False,
                  'errors': ['invalid input: ' + str(exc)], 'official_score': None}
    write_json(a.out, result); print(result['status'])
    raise SystemExit(0 if result['eligible_for_official_packaging'] else 2)

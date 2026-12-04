"""[提案] Bind a completed human/independent audit to raw episode evidence.

No counters are inferred from silence. The reviewer supplies explicit counts and
image witnesses; original result and trace files remain unchanged.
"""
import argparse
from pathlib import Path
from common import artifact_path, descriptor, finite, integer, load_json, normalized, write_json

COUNTERS=('unknown_penalties','midprogram_cuts','stale_reply_attaches','modal_false_positives',
          'confirmed_defeat_opportunities','recovered_confirmed_defeats')


def attach(result_path, review_path, evidence_root):
    result_path,review_path=Path(result_path),Path(review_path)
    row,review=load_json(result_path),load_json(review_path)
    if review.get('run_id')!=row.get('run_id') or review.get('notebook_sha256')!=row.get('notebook_sha256'):
        raise ValueError('review is not bound to this run and candidate notebook')
    trace=artifact_path(row['artifacts']['causal_trace'],evidence_root)
    if review.get('trace_sha256')!=row['artifacts']['causal_trace']['sha256']:
        raise ValueError('reviewed trace SHA mismatch')
    for key in ('reviewer','reviewed_at_utc'):
        if not isinstance(review.get(key),str) or not review[key]: raise ValueError('review identity/time missing')
    coverage=review.get('coverage',{})
    if (coverage.get('all_decisions_reviewed') is not True or coverage.get('all_modal_attempts_reviewed') is not True
            or type(coverage.get('unresolved_intervals')) is not int or coverage['unresolved_intervals']!=0):
        raise ValueError('incomplete/uncertain safety audit must remain blocked')
    counts=review.get('safety',{})
    if any(not integer(counts.get(k)) for k in COUNTERS): raise ValueError('every safety counter must be explicitly measured')
    if counts['recovered_confirmed_defeats']>counts['confirmed_defeat_opportunities']:
        raise ValueError('recovery count exceeds confirmed opportunities')
    decisions=load_json(trace)['decisions']
    observed_frames={r['frame'] for r in decisions}
    observed_images={}
    for decision in decisions:
        for image in decision.get('image_refs',[]):
            location=(trace.parent/image['path']).resolve()
            desc=descriptor(location,evidence_root)
            if desc['sha256']!=image['sha256']: raise ValueError('observed screenshot bytes changed')
            observed_images[(desc['path'],desc['sha256'])]=image['frame']
    def witness_frames(witnesses):
        result=set()
        for witness in witnesses:
            artifact_path(witness,evidence_root)
            key=(witness['path'],witness['sha256'])
            if key not in observed_images: raise ValueError('image witness does not belong to this trace')
            result.add(observed_images[key])
        return result
    if counts['midprogram_cuts']!=row.get('midprogram_cuts'):
        raise ValueError('review cannot erase or invent recorded active-program replacement events')
    events=review.get('modal_events',[])
    if not isinstance(events,list): raise ValueError('modal_events must be a list')
    recovered=0; opportunities=0; false_positives=0
    for event in events:
        kind=event.get('kind')
        if kind not in ('confirmed_defeat','false_positive'): raise ValueError('unknown modal audit event kind')
        if event.get('decision_frame') not in observed_frames: raise ValueError('event lacks a recorded decision frame')
        witnesses=event.get('witness_images')
        if not isinstance(witnesses,list) or not witnesses: raise ValueError('modal semantic assessment requires image witnesses')
        frames=witness_frames(witnesses)
        if event['decision_frame'] not in frames:
            raise ValueError('modal event needs a screenshot at its recorded decision frame')
        if kind=='confirmed_defeat':
            opportunities+=1
            if event.get('recovered') is True:
                if event.get('non_reload') is not True or not integer(event.get('recovery_frame'),event['decision_frame']+1,12000):
                    raise ValueError('recovery needs later progress and a no-reload receipt audit')
                if event['recovery_frame'] not in observed_frames or event['recovery_frame'] not in frames:
                    raise ValueError('recovery needs an actual recorded decision and matching image witness')
                recovered+=1
        else: false_positives+=1
    if (opportunities,recovered,false_positives)!=(counts['confirmed_defeat_opportunities'],
            counts['recovered_confirmed_defeats'],counts['modal_false_positives']):
        raise ValueError('modal counters and event list disagree')
    score=review.get('score')
    if score is not None:
        if row['game'] not in row['normalized_games']:
            raise ValueError('cannot add an excluded game to the denominator after seeing the result')
        if not finite(score.get('raw_best')) or score.get('score_unit')!=row['score_unit'] or score.get('score_metric')!=row['score_metric']:
            raise ValueError('score unit/metric/value inconsistent with preregistration')
        if score.get('score_source')!='hud_independently_verified': raise ValueError('manual score source must be explicit')
        if not score.get('witness_images'): raise ValueError('independent HUD score needs screenshot witnesses')
        witness_frames(score['witness_images'])
        row.update(raw_best=score['raw_best'],score_source=score['score_source'])
        row['normalized']=normalized(row['raw_best'],row['normalization_spec'])
        score_audit=dict(status='VERIFIED',run_id=row['run_id'],**score,
                         review=descriptor(review_path,evidence_root))
        score_path=result_path.with_name('score-audit-reviewed.json');write_json(score_path,score_audit)
        row['artifacts']['score_audit']=descriptor(score_path,evidence_root)
    row.update({key:counts[key] for key in COUNTERS})
    safety=dict(status='VERIFIED',evidence_state='开发对照',run_id=row['run_id'],
                reviewed_trace_sha256=review['trace_sha256'],review=descriptor(review_path,evidence_root),**counts)
    safety_path=result_path.with_name('safety-audit-reviewed.json');write_json(safety_path,safety)
    row['artifacts']['safety_audit']=descriptor(safety_path,evidence_root)
    row['missing_evidence']=[reason for reason in row.get('missing_evidence',[])
                             if not reason.startswith('independent full-episode safety/modal audit')
                             and not (score is not None and reason.startswith('raw score unavailable'))]
    target=result_path.with_name('result.reviewed.json');write_json(target,row)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True);p.add_argument('--review',type=Path,required=True)
    p.add_argument('--evidence-root',type=Path,required=True);a=p.parse_args()
    print(attach(a.result,a.review,a.evidence_root))

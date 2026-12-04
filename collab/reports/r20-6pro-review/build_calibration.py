import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def render(row, corpus, dest):
    roles = [('before',row['pre'])] + list(zip(('X1','X2','X3','Y1','Y2','Y3'), row['stacks']))
    image = Image.new('RGB', (720, 330), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((8, 5), f"{row['review_id']}   {row['tool']} {row['params']}   {row['horizons_ms']} ms", fill='black')
    for index, (name, relative) in enumerate(roles):
        path = (corpus / relative).resolve()
        assert path.is_relative_to((corpus/'frames').resolve())
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == path.stem
        with Image.open(path) as handle:
            frame = handle.convert('RGB')
        frame.thumbnail((170,130),Image.Resampling.LANCZOS)
        x, y = (index%4)*180+5, (index//4)*157+25
        image.paste(frame,(x,y+16))
        draw.text((x,y),name,fill='black')
    image.save(dest/f"{row['review_id']}.png")

def classify(row):
    delta = row['rgb_delta_vs_no_input']
    receipt = row['receipt']
    if delta[2]>0.001 and max(delta[:2])<=0.001:
        return 'delayed_candidate'
    if row['pre']!=row['no_input_after'][-1] and max(delta)<=0.001:
        return 'moving_no_input_control'
    if receipt['tool'] in ('click','press_key','sequence') and max(delta)<=0.001:
        return 'dead_zone_candidate'
    if receipt['tool']=='click':
        return 'short_click'
    if receipt['tool'] in ('press_key','sequence'):
        return 'key_input'
    return 'other'

def checkpoint(events):
    types = defaultdict(list)
    first = next((i for i,e in enumerate(events) if e.get('verified_effect') is True), None)
    repeated = 0
    last = None
    for i, event in enumerate(events):
        frame = event['frame']
        if event.get('bootstrap_uncertain') is True or (frame < 500 and first is None and event.get('run_observed_to_frame',0)>=500):
            types['CP_GATE_STALL'].append(frame)
        if first is not None and first-5 <= i <= first-3:
            types['CP_PRE_FIRST_EFFECT'].append(frame)
        action = event.get('action_key')
        repeated = 1 + (repeated if action==last else 0) if action and event.get('effect')=='NO_EFFECT' else 0
        if repeated>=3:
            types['CP_REPEATED_NO_EFFECT'].append(frame)
        if event.get('handoff') in ('POLICY_ACCEPTED','CONTROL_ATTACH','CONTROL_DETACH'):
            types['CP_CONTROLLER_HANDOFF'].append(frame)
        if i and events[i-1].get('verified_prime') is True and event.get('effect')=='NO_EFFECT':
            types['CP_POST_PRIME_FAIL'].append(frame)
        last = action
    order=('CP_CONTROLLER_HANDOFF','CP_POST_PRIME_FAIL','CP_REPEATED_NO_EFFECT','CP_PRE_FIRST_EFFECT','CP_GATE_STALL')
    selected=[]
    for kind in order:
        if types[kind]:
            selected.append({'kind':kind,'frame':types[kind][0]})
    return selected[:4]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('corpus',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    dest=args.dest
    images=dest/'blind'
    images.mkdir(exist_ok=True)
    approved={e['canonical_id']:e for e in json.loads((args.corpus/'cloud-source-audit.json').read_bytes())['selected']}
    eligible=[]
    for row in rows(args.corpus/'paired-windows.jsonl'):
        source=approved.get(row['game'])
        if not (source and source['sha256']==row['source_sha256'] and row['paired_before_identical'] and
                row['no_input_receipt']['repeat_identical'] and not row['no_input_receipt']['observed_trusted_events'] and
                row['receipt']['delivered'] and row['receipt']['protocol_validated']):
            continue
        eligible.append(row)
    limits={'short_click':25,'key_input':25,'delayed_candidate':20,'moving_no_input_control':25,'dead_zone_candidate':25}
    sampled=Counter()
    groups=Counter()
    public=[]
    private=[]
    for row in sorted(eligible,key=lambda row:row['window_id']):
        kind=classify(row)
        if sampled[kind]>=limits.get(kind,0):
            continue
        sampled[kind]+=1
        groups[row['game']]+=1
        role=row['window_id'][0] in '01234567'
        ordered=[row['action_after'],row['no_input_after']] if role else [row['no_input_after'],row['action_after']]
        review_id=f"cal-{len(public)+1:03}"
        public.append(dict(review_id=review_id, pre=row['pre'],stacks=ordered[0]+ordered[1],tool=row['receipt']['tool'],
                           params=row['receipt']['params'],horizons_ms=row['horizons_ms']))
        private.append(dict(review_id=review_id,window_id=row['window_id'],game=row['game'],group=row['source_family'],
                            stratum_proxy=kind,action_arm='X' if role else 'Y',
                            effect_score=max(row['rgb_delta_vs_no_input'])))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda row:render(row,args.corpus,images),public))
    (dest/'review-key.json').write_text(json.dumps(private,indent=2),encoding='utf-8')
    (dest/'labels-to-complete.jsonl').write_text(''.join(json.dumps(dict(review_id=row['review_id'],reviewer=None,
        label=None, action_arm_guess=None, evidence=None))+'\n' for row in public),encoding='utf-8')
    report=dict(available_windows=len(eligible),blind_packets=len(public),groups=len(groups),strata=dict(sampled),
                heldout_opened=False, human_labels=0, ranker_approved=False)
    (dest/'calibration-summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))
    fixture=[dict(frame=4,bootstrap_uncertain=True),dict(frame=8,handoff='POLICY_ACCEPTED'),
             dict(frame=12,verified_prime=True),dict(frame=16,effect='NO_EFFECT',action_key='a'),
             dict(frame=20,effect='NO_EFFECT',action_key='a'),dict(frame=24,effect='NO_EFFECT',action_key='a'),
             dict(frame=28,verified_effect=True)]
    assert {row['kind'] for row in checkpoint(fixture)} == {'CP_CONTROLLER_HANDOFF','CP_POST_PRIME_FAIL',
        'CP_PRE_FIRST_EFFECT','CP_REPEATED_NO_EFFECT'}
    assert checkpoint([dict(frame=4,bootstrap_uncertain=True)])==[{'kind':'CP_GATE_STALL','frame':4}]

if __name__=='__main__':
    main()

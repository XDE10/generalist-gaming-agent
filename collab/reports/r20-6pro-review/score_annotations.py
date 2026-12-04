import argparse
from collections import Counter
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('key',type=Path)
parser.add_argument('labels',type=Path)
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
key={row['review_id']:row for row in json.loads(args.key.read_text(encoding='utf-8-sig'))}
labels=[json.loads(line) for line in args.labels.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
valid={'ATTRIBUTABLE_EFFECT','NO_EFFECT','INSUFFICIENT_EVIDENCE'}
reviewed={}
for row in labels:
    if row.get('label') is None:
        continue
    reviewer=row.get('reviewer')
    if not reviewer or row['label'] not in valid or not row.get('evidence') or row['review_id'] not in key:
        raise ValueError(f"Invalid annotation at {row['review_id']}")
    if not args.pilot and reviewer.startswith('codex_'):
        raise ValueError('Model annotations belong in the pilot only')
    if row['review_id'] in reviewed:
        raise ValueError('Supply one adjudicated label per window')
    reviewed[row['review_id']]=row

stats=Counter(row['label'] for row in reviewed.values())
joined=[(key[id_],row) for id_,row in reviewed.items()]
positive_arm_errors=sum(row.get('action_arm_guess')!=record['action_arm'] for record,row in joined
                        if row['label']=='ATTRIBUTABLE_EFFECT')
background_total=sum(record['stratum_proxy']=='moving_no_input_control' and row['label']=='NO_EFFECT'
                     for record,row in joined)
print(json.dumps(dict(annotated=len(joined),classes=dict(stats),positive_arm_errors=positive_arm_errors,
                      verified_background_negatives=background_total,
                      source_families=sorted({record['group'] for record,_ in joined}),
                      calibration_ready=len(joined)>=120 and stats['ATTRIBUTABLE_EFFECT']>0
                      and background_total>0 and not args.pilot,
                      ordering_authorized=False,model_assisted_pilot=args.pilot),indent=2))

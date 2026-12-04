import json
from pathlib import Path
import re
import sys
from build_calibration import checkpoint

base=Path(sys.argv[1])
dest=Path(__file__).resolve().parent
findings=[]
for file in sorted(base.glob('trace-pr17-final-?.log')):
    events=[]
    lines={}
    for number,line in enumerate(file.read_text(encoding='utf-8',errors='replace').splitlines(),1):
        row=re.match(r'^grid (\d+) (\w+) (\S+) BOOT (True|False) (True|False) phase (\w+)',line)
        if row is None:
            continue
        frame,tool,reason,_,_,phase=row.groups()
        frame=int(frame)
        if phase=='BOOTSTRAP' and tool=='skip' and reason in {'wait_fresh_ocr','verify_transition','movement_controls_unknown'}:
            events.append({'frame':frame,'bootstrap_uncertain':True})
            lines[frame]=number
    for actual in checkpoint(events):
        findings.append({**actual,'trace':file.name,'line':lines[actual['frame']],
                         'anchor_status':'observed_bootstrap_wait',
                         'counterfactual_replay_status':'requires_original_input_prefix'})
coverage={name:0 for name in ('CP_GATE_STALL','CP_PRE_FIRST_EFFECT','CP_REPEATED_NO_EFFECT',
                              'CP_CONTROLLER_HANDOFF','CP_POST_PRIME_FAIL')}
for row in findings:
    coverage[row['kind']]+=1
(dest/'checkpoint-coverage.json').write_text(json.dumps(dict(observed_anchors=findings,validated_anchors_by_type=coverage,
    matched_replays_at_these_anchors=0,
    missing='Frame-indexed effect, matched replay provenance and controller lifecycle records are required to count the other types.'),
    indent=2),encoding='utf8')
p=dest/'corpus-source-audit.json'
source=json.loads(p.read_bytes())
p.write_text(json.dumps({'selected':source['selected'],'excluded_count':len(source.get('excluded',[]))},
                       indent=2,ensure_ascii=False),encoding='utf8')

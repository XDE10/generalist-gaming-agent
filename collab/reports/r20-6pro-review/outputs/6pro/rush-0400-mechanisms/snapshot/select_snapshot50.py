"""[提案] Metadata-only pre-registration; never opens or executes game sources."""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, re
from pathlib import Path

OPEN21 = {
 '01_2048':'grid_puzzle_tactics', '02_another-gentlemans-adventure':'platform_jump_rhythm',
 '03_astray':'grid_puzzle_tactics', '05_breakout':'shooter_evade_arcade',
 '07_chrome-dino':'platform_jump_rhythm', '08_core-ball':'other_arcade',
 '09_cubefield':'racing_driving', '11_edge-surf':'racing_driving',
 '14_geodash':'platform_jump_rhythm', '16_hextris':'grid_puzzle_tactics',
 '19_minesweeper':'grid_puzzle_tactics', '21_ns-shaft':'platform_jump_rhythm',
 '23_pacman':'grid_puzzle_tactics', '25_rocket-league-2d':'racing_driving',
 '26_run-3':'platform_jump_rhythm', '28_temple-run-2':'racing_driving',
 '29_tetris':'grid_puzzle_tactics', '30_vex-3':'platform_jump_rhythm',
 '31_wolf3d':'shooter_evade_arcade', '32_wordle':'grid_puzzle_tactics',
 '33_worlds-hardest-game':'grid_puzzle_tactics',
}
MECHANISMS = ['shooter_evade_arcade','platform_jump_rhythm','grid_puzzle_tactics',
              'card_draft_shop','incremental_economy','racing_driving','tower_defense_base']

def key(row):
    return '|'.join(row.get(k,'') for k in ('scope','group','game'))

def sealed(row):
    split=row.get('split','').lower()
    if split in {'wild_holdout_primary','replicated_holdout'}: return True
    return split=='forge_holdout_blindspot' and bool(re.search(r'(?:^|:)s(?:2[4-9]|30)(?:_|$)',row['game'],re.I))

def proposed_family(row):
    g=row['game'].lower().split(':')[-1]
    if g in {'pulse','pulse_fredygames'}: return 'pulse-shared-source'
    return 'metadata-'+re.sub(r'[^a-z0-9]+','-',g).strip('-')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--family-map',type=Path)
    ap.add_argument('--runtime-admissions',type=Path,help='Metadata-only JSON dict keyed by inventory key')
    a=ap.parse_args()
    raw=a.inventory.read_bytes()
    rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    if len({key(r) for r in rows})!=len(rows): raise ValueError('duplicate inventory identity')
    a.out.mkdir(parents=True,exist_ok=False)
    supplied=json.loads(a.family_map.read_text(encoding='utf-8')) if a.family_map else {}
    fm=supplied.get('entries',{})
    admissions=json.loads(a.runtime_admissions.read_text(encoding='utf-8')) if a.runtime_admissions else {}
    template={key(r):{'family_cluster_id':proposed_family(r),'verified':False,
                      'evidence':'user-declared-pulse-alias' if proposed_family(r)=='pulse-shared-source' else '',
                      'sealed':sealed(r)} for r in rows}
    blocked_families={fm.get(key(r),template[key(r)]).get('family_cluster_id') for r in rows if sealed(r)}
    blocked_families.add('pulse-shared-source')
    blocked_hashes={r.get('recorded_sha256') for r in rows if sealed(r) and r.get('recorded_sha256')}
    by_game={r['game']:r for r in rows}
    candidates=[]
    for r in rows:
        if r['split']=='replicated_dev' and r['audit_status']=='ready' and r['file_present'].lower()=='true':
            if proposed_family(r)!='pulse-shared-source': candidates.append((r,r['mechanism'],'inventory'))
    if len(candidates)!=29: raise ValueError(f'expected29_ready_dev_without_pulse,got{len(candidates)}')
    for slug,mechanism in OPEN21.items():
        r=by_game.get('gameworld:'+slug)
        if not r or r['group']!='open_gameworld' or r['file_present'].lower()!='true':
            raise ValueError('missing_open_candidate:'+slug)
        if r['audit_status'] not in {'ready','conditional'}: raise ValueError('excluded_open_candidate:'+slug)
        candidates.append((r,mechanism,'proposal_from_public_game_metadata'))
    selected=[]
    for r,mechanism,m_source in candidates:
        k=key(r); f=fm.get(k,template[k]); reasons=[]
        if sealed(r) or proposed_family(r)=='pulse-shared-source' or f.get('family_cluster_id') in blocked_families:
            reasons.append('SEALED_FAMILY')
        if r.get('recorded_sha256') in blocked_hashes: reasons.append('SEALED_HASH_COLLISION')
        if not f.get('verified') or not f.get('evidence'): reasons.append('FAMILY_NOT_VERIFIED')
        admit=admissions.get(k,{})
        if r['audit_status']=='conditional' and not (
            admit.get('offline_launch_passed') is True and admit.get('source_sha256')==r['recorded_sha256']
            and admit.get('artifact_sha256') and admit.get('source_dirty') is False):
            reasons.append('CONDITIONAL_RUNTIME_ADMISSION_REQUIRED')
        selected.append({**r,'inventory_key':k,'mechanism':mechanism,'mechanism_source':m_source,
                         'family_cluster_id':f.get('family_cluster_id'),'family_verified':bool(f.get('verified')), 'family_evidence':f.get('evidence',''),
                         'runtime_admission_sha256':admit.get('artifact_sha256') or hashlib.sha256(raw).hexdigest(),'runnable':not reasons,
                         'blocked_reasons':reasons})
    # All sealed rows must be mapped, otherwise an unknown alias cannot be proved disjoint.
    incomplete=[key(r) for r in rows if sealed(r) and not (fm.get(key(r),{}).get('verified') and fm.get(key(r),{}).get('evidence'))]
    counts=collections.Counter(x['mechanism'] for x in selected)
    report={'evidence_state':'[提案]','status':'READY_FOR_CPU_CAPTURE' if all(x['runnable'] for x in selected) and not incomplete else 'PREREGISTERED_WITH_OPEN_GATES',
      'inventory_sha256':hashlib.sha256(raw).hexdigest(),'inventory_rows':len(rows),
      'family_map_sha256':hashlib.sha256(a.family_map.read_bytes()).hexdigest() if a.family_map else None,
      'runtime_admissions_sha256':hashlib.sha256(a.runtime_admissions.read_bytes()).hexdigest() if a.runtime_admissions else None,'source_files_opened':0,
      'selected_count':len(selected),'replicated_dev_count':29,'open_gameworld_count':21,
      'open_inventory_status_counts':dict(collections.Counter(r['audit_status'] for r in rows if r['group']=='open_gameworld')),
      'mechanism_counts':dict(counts),'uncovered_required_mechanisms':[m for m in MECHANISMS if counts[m]==0],
      'unverified_sealed_metadata_count':len(incomplete),'selected':selected,
      'omitted_open_nonexcluded':{'06_captaincallisto':'reserve; SIGame reports scorer/runtime issue, no score claim here',
                                 '12_fireboy-and-watergirl':'reserve; avoid enlarging first-stage role interface',
                                 '18_minecraft-clone-glm':'reserve; first stage prioritizes simple CPU rendering'},
      'capture_contract':{'deadline_seconds':900,'workers':4,'game_seconds':25,'state_frames':20,
                          'tick_seconds':0.2,'fps':20,'sample_routes':False,'gpu_devices':0},
      'gpu_contract':{'deadline_seconds':90,'max_concurrent_requests':2,'arms':['C2_OFF','C2_ON'],
                      'same_snapshots':True,'coach_think_unchanged':True,'forbidden_gpu':'H100',
                      'incomplete_jobs':'CENSORED_NOT_FAILURE_OR_SUCCESS'}}
    (a.out/'snapshot50-plan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.out/'family-map-template.json').write_text(json.dumps({'inventory_sha256':report['inventory_sha256'],'entries':template},ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.out/'snapshot50-selected.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['inventory_key','group','game','split','audit_status','mechanism','family_cluster_id','entry','recorded_sha256','runnable','blocked_reasons']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(selected)
    print(json.dumps({k:report[k] for k in ['evidence_state','status','selected_count','open_inventory_status_counts','mechanism_counts','uncovered_required_mechanisms']},ensure_ascii=False))

if __name__=='__main__': main()

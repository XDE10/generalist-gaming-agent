from pathlib import Path
import ast,json,zipfile
base=Path(__file__).resolve().parent
all_rows=json.loads((base/'cpu/cases-with-replicated-raw.json').read_bytes())
reasons={
 's23_crate_vault':'Push puzzle and largest prior regression',
 's26_prism_paddle':'Fast visual tracking and reactions',
 's21_survivor_draft':'Continuous survival and builds',
 's22_sigil_deck':'Discrete planning and cards',
 's24_gem_cascade':'Grid reading and matching',
 's28_lore_gate':'Tutorial transition, walking and hazards',
}
source={row['game']:row for row in all_rows}
cases=[dict(source[key],frames=3600) for key in reasons]
assert all(row['split']=='blindspot' for row in cases)
(base/'fast-cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
(base/'fast-selection.json').write_text(json.dumps(dict(seconds=180,seed=42,selection=reasons,
    scope='Screening only; check material changes at full 600 seconds.'),indent=2),encoding='utf-8')

def repl(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new,1)

with zipfile.ZipFile(base/'cpu/payload-with-replicated-raw.zip') as pack:
    remote=pack.read('evaluate.py').decode('utf-8')
remote=repl(remote,'full_pool_ab_20261204','full_pool_fast180_20261204')
remote=repl(remote,'timeout=850,check=True)',"timeout=case['frames']/20+180,check=True)")
ast.parse(remote)
(base/'evaluate-fast.py').write_text(remote,encoding='utf-8')
s=(base/'coordinate-recovery.py').read_text(encoding='utf-8')
s=repl(s,"(base/'cpu'/'cases-with-replicated-raw.json')","(base/'fast-cases.json')")
s=repl(s,"slots={f'{account}{n}':f'colab-{account}' for account in ('e','b') for n in (1,2,3)}",
       "slots={'e3':'colab-e','b3':'colab-b'}")
s=s.replace("root/'jobs'","root/'fast-jobs'").replace("root/'evaluate.py'","root/'evaluate-fast.py'").replace("base/'results'","base/'fast-results'")
s=repl(s,"    running={}\n    ready_by=",
       "    remote(account,session,'upload',f'{wbase}/evaluate-fast.py',f'{root}/evaluate-fast.py')\n    running={}\n    ready_by=")

s=repl(s,"folder='collab/reports/r20-full-pool-ab'","folder='collab/reports/r20-full-pool-ab/rapid-sprint'")
s=repl(s,"scope='600 s, paired seed 42, both arms no public routes. Forge normalized; replicated raw deltas by game.',",
       "scope='180-second Forge screening, seed 42, both arms no public routes. Confirm at 600 seconds.',")
s=repl(s,"files={**rows,'cases':cases,'summary':summary}","files={**rows,'cases':cases,'summary':summary,'selection':json.loads((base/'fast-selection.json').read_bytes())}")
s=repl(s,"for name in ('build.py','evaluate.py','bootstrap.py','coordinate.py','allocate.sh','allocation-watch.sh'):",
       "for name in ('build-fast-sprint.py','evaluate-fast.py','coordinate-fast.py'):")
start=s.index("    for name in ('add_replicated_to_payload.py','smoke_replicated_merged_payload.py'):")
end=s.index("    tree=api('git/trees'",start)
s=s[:start]+s[end:]
s=repl(s,"Archive full-pool paired benchmark","Archive rapid paired Forge screen")
s=repl(s,"save(base/'summary.json'","save(base/'fast-summary.json'")
s=repl(s,"len(rows)-last>=5","len(rows)-last>=1")
s=repl(s,"30 款 Forge 与 48 款原始分对照已核验并归档。","六款 Forge 的 180 秒配对已核验并归档。")
s=repl(s,"/collab/reports/r20-full-pool-ab/summary.json","/collab/reports/r20-full-pool-ab/rapid-sprint/summary.json")
ast.parse(s)
(base/'coordinate-fast.py').write_text(s,encoding='utf-8')
assert len(cases)==6
print('six 180-second matched pairs',flush=True)


import csv,gzip,itertools,json,pathlib
here=pathlib.Path(__file__).parent
info=json.loads((here/'trace-schema.json').read_bytes())
out=[]
for row in info:
 game,arm=row['game'],row['arm']
 o=dict(game=game,arm=arm,controller_active_grids=row['count'],first_controller_grid=None,controller_drop_count=None)
 p=here/f'{game}-{arm}.trace.json.gz'
 if not p.exists():
  out.append(o|dict(proxy_available=False)); continue
 trace=json.loads(gzip.decompress(p.read_bytes()))
 decisions=trace['decisions']
 controls=[x for x in decisions if x.get('policy_route')=='ctl']
 if not all(x['frame']%4==0 for x in decisions): raise ValueError('unknown grid cadence')
 frames=[x['frame']//4 for x in controls]
 runs=[list(g) for _,g in itertools.groupby(decisions,lambda x:x['policy_route']=='ctl')]
 runs=[g for g in runs if g[0]['policy_route']=='ctl']
 intervals=[[g[0]['frame']//4,g[-1]['frame']//4,len(g)] for g in runs]
 adjacent=[[x['frame']//4,y['frame']//4,y['policy_route']] for x,y in itertools.pairwise(decisions) if x['policy_route']=='ctl' and y['policy_route']!='ctl' and y['frame']-x['frame']==4]
 all_exits=[[x['frame']//4,y['frame']//4,y['policy_route']] for x,y in itertools.pairwise(decisions) if x['policy_route']=='ctl' and y['policy_route']!='ctl']
 spans=[[f[0],f[-1]] for _,seq in itertools.groupby(enumerate(frames),lambda iv:iv[1]-iv[0]) for f in [[v for _,v in seq]]]
 assert len(controls)==row['count']
 o.update(proxy_available=True,proxy_first_routed_grid=frames[0],proxy_last_routed_grid=frames[-1],
          proxy_controller_route_count=len(controls),observed_decisions=len(decisions),proxy_runs_with_gaps=intervals,
          proxy_contiguous_intervals=spans,proxy_route_exit_observed_count=len(all_exits),proxy_route_exits=all_exits,
          proxy_route_exit_adjacent_count=len(adjacent),proxy_adjacent_route_exits=adjacent,
          trace_sha256=row['trace_sha256'])
 out.append(o)
(here/'controller-timeaxis.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
with (here/'controller-timeaxis.csv').open('w',encoding='utf-8-sig',newline='') as f:
 keys=['game','arm','controller_active_grids','first_controller_grid','controller_drop_count','proxy_first_routed_grid','proxy_last_routed_grid','proxy_route_exit_observed_count','proxy_route_exit_adjacent_count','proxy_runs_with_gaps','proxy_contiguous_intervals']
 writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(out)
for x in out: print(x['game'],x['arm'],x['controller_active_grids'],x.get('proxy_first_routed_grid'),x.get('proxy_last_routed_grid'),x.get('proxy_runs_with_gaps'),x.get('proxy_route_exits'))

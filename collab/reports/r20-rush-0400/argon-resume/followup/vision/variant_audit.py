from concurrent.futures import ThreadPoolExecutor
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from PIL import Image, ImageDraw
from rectangle_variant import rectangle_candidates

HERE = Path(__file__).resolve().parent
RUSH = HERE.parents[1]
ROOT = Path(r'D:/Projects/generalist-gaming-agent/local_game_pool/dev_snapshots')
SRC = RUSH/'argon-g4-v2/agent.py'
SDK = RUSH/'deadline/cpu-shape-130'
sys.path[:0] = [str(SDK/'official'), str(SDK/'harness'), str(SDK/'upstream/o1')]
os.environ.update(GGA_RTC_PREFETCH='1',GGA_BORROWED_EYES_CTL='1',GGA_DIR_COOLDOWN='1',
                  GGA_CONTROLLER_AUDIT='1',GGA_SAFE_CONTROLLER='0')
spec = importlib.util.spec_from_file_location('tested_rush', SRC)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
TARGET = ('01_2048','19_minesweeper','cruel_mines','gomoku','hanafuda_koi_koi','S39_relic_draft')

def mapped(b, box):
    x,y,x1,y1 = box
    w,h = x1-x,y1-y
    return (round(x+b[0]*w/1000), round(y+b[1]*h/1000))

def run(game):
    state = SimpleNamespace(full=False, union=None, box=None, fbox=None)
    tracker = m.CtlTracker()
    eyes = m.BorrowedEyes()
    stats, tiles = [], []
    for p in sorted(game.glob('t*/F_curr.jpg')):
        image = Image.open(p).convert('RGB')
        w,h = image.size
        t = int(p.parent.name[1:])
        m.QwenAgent._update_crop(state,image,w,h)
        box=state.fbox or (0,0,w,h)
        view=m.ctl_view(image,state.fbox)
        prev=tracker.view
        tracker.update(view,t)
        s=m.CtlState(view,prev,{},t,len(stats),'',tracker,(eyes,t*5))
        blobs=tracker._objects(view)
        buttons=rectangle_candidates(image.crop(box))
        stats.append(dict(game=game.name,time_s=t,crop=list(box),controller_view_shape=list(view.shape),
                          blobs_count=len(blobs),s_has_blobs_attr=hasattr(s,'blobs'),
                          buttons_count=len(buttons),buttons_0_999=buttons,
                          buttons_centers_px=[mapped(b,box) for b in buttons]))
        if not any(game.name.endswith(target) for target in TARGET):
            continue
        canvas=image.copy()
        draw=ImageDraw.Draw(canvas)
        draw.rectangle(box,outline='cyan',width=2)
        for i,b in enumerate(buttons,1):
            a0=mapped(b[2:4],box)
            a1=mapped(b[4:],box)
            center=mapped(b,box)
            draw.rectangle((*a0,*a1),outline='yellow',width=2)
            draw.ellipse((center[0]-4,center[1]-4,center[0]+4,center[1]+4),fill='red')
            draw.text((center[0]+5,center[1]),str(i),fill='red',stroke_width=1,stroke_fill='white')
        canvas.thumbnail((480,270))
        tiles.append((t,canvas,len(buttons)))
    if len(stats)!=2:
        raise ValueError(f'Expected 2 snapshots, got {len(stats)} in {game}')
    return stats,tiles

if __name__=='__main__':
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs=list(pool.map(run,sorted(x for x in ROOT.iterdir() if x.is_dir())))
    rows=[row for stats,_ in runs for row in stats]
    assert len(runs)==34 and len(rows)==68
    grouped=collections.defaultdict(list)
    for row in rows:
        grouped[row['game']].append(row['buttons_count'])
    report=dict(
        agent_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),snapshot_scope='startstep_only',
        crop_assumptions='Real crop method, union over the two sampled current frames only; full live history unavailable.',
        blob_metric='Real CtlTracker._objects; CtlState has no s.blobs attribute. Public query calls include s.find and s.moving.',
        games=len(runs),frames=len(rows),games_any_empty=sum(any(n==0 for n in ns) for ns in grouped.values()),
        games_all_empty=sum(all(n==0 for n in ns) for ns in grouped.values()),
        frames_empty=sum(r['buttons_count']==0 for r in rows),
        games_any_above_25=sum(any(n>25 for n in ns) for ns in grouped.values()),
        frames_above_25=sum(r['buttons_count']>25 for r in rows),
        frames_in_3_16=sum(3<=r['buttons_count']<=16 for r in rows),
        button_max=max(r['buttons_count'] for r in rows),button_frames_hist=dict(collections.Counter(r['buttons_count'] for r in rows)),
        blob_min=min(r['blobs_count'] for r in rows),blob_max=max(r['blobs_count'] for r in rows),
        frames_game_crop=sum(r['crop']!=[0,0,960,540] for r in rows),
        elapsed_s=round(time.perf_counter()-start,3),per_game=dict(grouped),per_frame=rows)
    (HERE/'variant.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    selected=[(stats[0]['game'],tiles) for stats,tiles in runs if tiles]
    im=Image.new('RGB',(960,len(selected)*294),'black')
    draw=ImageDraw.Draw(im)
    for i,(game,tiles) in enumerate(selected):
        for j,(t,tile,n) in enumerate(tiles):
            x,y=480*j,294*i
            im.paste(tile,(x,y+24))
            draw.text((x+5,y+4),f'{game} t={t} buttons={n}',fill='white')
    im.save(HERE/'variant-targets.jpg',quality=91)
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_game','per_frame')},indent=2))


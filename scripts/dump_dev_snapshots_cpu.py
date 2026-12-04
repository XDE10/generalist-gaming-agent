"""Export model-free StartStep observation packs for the approved development games."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

GAMEWORLD = {'01_2048','19_minesweeper','05_breakout','23_pacman','29_tetris'}
SCREEN = {'width': 960, 'height': 540}
TICK_MS = 200
HOST = 'http://gga-dev-snapshot.local'

def approved(csv_path, pool):
    with csv_path.open(encoding='utf-8-sig',newline='') as handle:
        rows = list(csv.DictReader(handle))
    games = []
    for row in rows:
        tag = row['game'].partition(':')[2]
        path = row['entry'].replace('\\','/')
        replicated = (row['scope']=='local_game_pool' and row['split']=='replicated_dev'
                      and row['audit_status']=='ready'
                      and path.startswith(('replicated/','synthetic_batch2/')))
        gameworld = (row['scope']=='local_game_pool' and row['group']=='open_gameworld'
                     and tag in GAMEWORLD and path==
                     f'open_gameworld/open_gameworld/benchmark/{tag}/index.html')
        if not (replicated or gameworld) or 'pulse_fredygames' in (path+row['game']).lower():
            continue
        source = (pool/path).resolve()
        if not source.is_relative_to(pool) or not source.is_file():
            raise ValueError(f'Invalid approved source: {row["game"]}')
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if row.get('recorded_sha256') and source_sha.lower()!=row['recorded_sha256'].strip().lower():
            raise ValueError(f'Inventory hash mismatch: {row["game"]}')
        game_id = re.sub(r'[^a-zA-Z0-9_-]+','_',row['game'])
        games.append((game_id,row['game'],source,source_sha))
    if len({game[0] for game in games}) != len(games):
        raise ValueError('Duplicate output paths')
    return games

def jpeg(picture):
    return Image.open(io.BytesIO(picture)).convert('RGB')

def save_pack(output, time_s, pictures, controls, meta):
    directory = output/f't{time_s:02d}'
    directory.mkdir(parents=True,exist_ok=True)
    now = jpeg(pictures[time_s])
    older = [jpeg(pictures[when]) for when in (time_s-8,time_s-3)]
    sheet = Image.new('RGB',(now.width,now.height))
    for index, picture in enumerate(older):
        picture=picture.copy()
        picture.thumbnail((now.width//2,now.height))
        sheet.paste(picture,(index*now.width//2,(now.height-picture.height)//2))
    sheet.save(directory/'F_hist.jpg',quality=88)
    now.save(directory/'F_curr.jpg',quality=90)
    ImageChops.difference(older[-1],now).save(directory/'F_changes.jpg',quality=88)
    (directory/'controls.txt').write_text(controls+'\n',encoding='utf-8')
    (directory/'pack.json').write_text(json.dumps(dict(meta,time_s=time_s,historical_s=[time_s-8,time_s-3]),
                                                   indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def capture(game, args):
    from gga.protocol import Observation
    from o1_agent import STATIC_DISTANCE, TwoTierAgent
    from o1_perception import Scene

    class DisabledPicker:
        def new_game(self):
            pass

    slug, game_id, source, checksum = game
    target = args.output/slug
    keep = {7,12,15,17,20}
    pictures = {}
    blocked = deque(maxlen=12)
    errors = deque(maxlen=12)
    history = []
    with sync_playwright() as driver:
        launch = {'headless':True}
        if args.chromium:
            launch['executable_path']=str(args.chromium)
        browser = driver.chromium.launch(**launch)
        context = browser.new_context(viewport=SCREEN,device_scale_factor=1,service_workers='block')
        home = source.parent.resolve()

        def local_only(route):
            u=urlsplit(route.request.url)
            candidate=(home/unquote(u.path).lstrip('/')).resolve()
            if (u.netloc=='gga-dev-snapshot.local' and candidate.is_relative_to(home) and
                    candidate.is_file()):
                route.fulfill(path=str(candidate))
            else:
                blocked.append(u.netloc+u.path)
                route.abort()

        context.route('**/*',local_only)
        page = context.new_page()
        page.set_default_timeout(8000)
        page.on('pageerror',lambda error:errors.append(str(error)[:220]))
        clock_start = datetime(2026,1,1,tzinfo=timezone.utc)
        page.clock.install(time=clock_start)
        page.clock.pause_at(clock_start+timedelta(seconds=1))
        page.goto(f'{HOST}/{source.name}?seed=42',wait_until='domcontentloaded',timeout=10000)
        text=page.locator('body').inner_text(timeout=4000)
        lines=[line.strip()[:240] for line in text.splitlines()
               if re.search(r'\b(arrow|press|click|key|space|start|tap|controls?)\b',line,re.I)]
        controls = '\n'.join(lines[:10]) or 'Controls unavailable from visible HTML text. StartStep default probes used.'
        info = dict(SCREEN,controls=controls,description=game_id)
        starter = TwoTierAgent(None,DisabledPicker())
        starter._new_game(info)
        held = set()
        carry_ms=0
        for ms in range(TICK_MS,20001,TICK_MS):
            page.clock.run_for(TICK_MS-carry_ms)
            carry_ms=0
            seconds=ms/1000
            probe_active=ms<=15000
            if not probe_active and seconds not in keep:
                continue
            picture=page.screenshot(type='jpeg',quality=87,timeout=7000)
            if seconds in keep:
                pictures[int(seconds)]=picture
            if not probe_active or ms==15000:
                for key in sorted(held):
                    page.keyboard.up(key)
                held.clear()
                continue
            obs=Observation(picture,seconds,info)
            scene=Scene(picture)
            starter.steps+=1
            is_static=starter.last_scene is not None and scene.distance(starter.last_scene)<STATIC_DISTANCE
            starter.static_steps=starter.static_steps+1 if is_static else 0
            starter.last_scene=scene
            starter._menu_state(obs,scene)
            option=starter._start_candidate(obs) if starter.on_menu else None
            if option is None:
                if not starter.on_menu:
                    for key in sorted(held):
                        page.keyboard.up(key)
                    held.clear()
                continue
            action=starter.inputs.play(option,SCREEN['width'],SCREEN['height'],scene,starter.world)
            if action.tool=='click':
                page.mouse.click(action.params['x'],action.params['y'])
            elif action.tool=='sequence':
                for step in action.params['steps']:
                    keys=set(step['keys'])
                    for key in sorted(held-keys):
                        page.keyboard.up(key)
                    for key in sorted(keys-held):
                        page.keyboard.down(key)
                    held=keys
                    if step['duration_ms']:
                        page.clock.run_for(step['duration_ms'])
                        carry_ms+=step['duration_ms']
            history.append(dict(t=seconds,label=option.label,tool=action.tool))
        browser.close()
    meta=dict(game=game_id,entry=source.relative_to(args.pool).as_posix(),sha256=checksum,
              seed_query=42,clock='virtual_browser',scope='startstep_only',viewport=SCREEN,
              input_history=history,blocked_requests=list(blocked),page_errors=list(errors))
    for second in (15,20):
        save_pack(target,second,pictures,controls,meta)
    return dict(game=game_id,ok=True,packs=2,probes=len(history),page_errors=list(errors),
                blocked_requests=list(blocked))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',required=True,type=Path)
    p.add_argument('--pool',required=True,type=Path)
    p.add_argument('--starter-root',required=True,type=Path)
    p.add_argument('--sdk-root',required=True,type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--chromium',type=Path)
    p.add_argument('--jobs',type=int,default=3,choices=range(1,5))
    p.add_argument('--game',action='append')
    args=p.parse_args()
    args.pool=args.pool.resolve()
    args.output=(args.output or args.pool/'dev_snapshots').resolve()
    if not args.output.is_relative_to(args.pool):
        p.error('Output must be within the local game pool')
    sys.path[:0]=[str(args.sdk_root.resolve()),str(args.starter_root.resolve())]
    games=approved(args.inventory,args.pool)
    if args.game:
        wanted=set(args.game)
        games=[game for game in games if game[1] in wanted or game[0] in wanted]
        if len(games)!=len(wanted):
            p.error('A requested game is absent from the approved set')
    if not games:
        p.error('No approved games')
    def run(game):
        try:
            return capture(game,args)
        except Exception as error:
            return dict(game=game[1],ok=False,reason=f'{type(error).__name__}: {error}'[:400])
    args.output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results=[]
        for result in pool.map(run,games):
            results.append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
    (args.output/'snapshot-summary.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return int(any(not row['ok'] for row in results))

if __name__=='__main__':
    raise SystemExit(main())


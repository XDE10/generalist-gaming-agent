import io
import re
from collections import Counter, deque
from functools import lru_cache
from .vision import ctl_blobs
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .actions import _action_text, _command_line, fmt_program, parse_program

TURN_SETTLE_S, TURN_SETTLE_MAX_S, TURN_QUIET_S, TURN_LIVE_EPS = .8, 3., 3., .008

def _center(grid, x, y):
    if not grid or any(not 0 <= i < len(axis)-1 for axis,i in zip(grid,(x,y))):
        raise ValueError('cell outside grid; for screen points use ("click",x,y) or ("drag",x1,y1,x2,y2)')
    return tuple(round(999*(axis[i]+axis[i+1])/2) for axis,i in zip(grid,(x,y)))

def _cell_command(grid, coords, verb=None):
    start = _center(grid,*coords[:2])
    if len(coords)==2:
        return (verb or 'click')+' %d %d'%start
    end = _center(grid,*coords[2:])
    if end==start:
        raise ValueError('drag needs different endpoints')
    return 'drag %d %d %d %d'%(start+end)

def _map_cells(act, board):
    def convert(m):
        coords = m[2].lower().replace(' cell ',' ').split()
        if len(coords)!=(4 if (m[1] or '').lower()=='drag' else 2):
            raise ValueError('expected cell col row or drag cell c1 r1 c2 r2')
        return _cell_command(board,list(map(int,coords)),m[1])
    return re.sub(r'(?i)(?:^|(?<=[;|]))\s*(?:(drag|click|rclick|move)\s+)?cell\b([^;|]*)',convert,_command_line(act))

class _GridPlan(str):
    policy = pending = memory = None
    def __new__(cls, plan, grid, board, note, *, sequence=False, cell_indices=True):
        steps = []
        uses_board = not sequence
        for move, prediction in plan:
            uses_board |= prediction is not None
            if isinstance(move,list) and len(move) in (2,4) and all(type(v) is int for v in move):
                if grid and cell_indices:
                    uses_board = True
                    cmd = _cell_command(grid,move)
                elif all(0<=v<=999 for v in move):
                    if len(move)==4 and move[:2]==move[2:]:
                        raise ValueError('drag needs different endpoints')
                    cmd = ('click %d %d' if len(move)==2 else 'drag %d %d %d %d') % tuple(move)
                else:
                    raise ValueError('screen coordinates must be in 0..999')
            else:
                cmd = _action_text(move)
                if re.search(r"\bcell\b",cmd,re.I):
                    uses_board = True
                    cmd = _map_cells(cmd,grid)
            if prediction is not None and (not isinstance(prediction,list) or len(prediction)!=len(board) or
                    any(not isinstance(r,list) or len(r)!=len(board[0]) or any(type(i)!=int for i in r) for r in prediction)):
                raise ValueError('each prediction must match board dimensions and contain integer IDs')
            issues = []
            ops = parse_program('ACT: '+cmd, issues, tap_keys=True)
            if issues or not ops or len(ops)!=1 and (not sequence or prediction is not None):
                raise ValueError(issues[0] if issues else 'Pass each command as one list entry')
            steps.extend((op,prediction) for op in ops)
        prefix = f'{len(steps)} steps. {note[:180]} ' if len(steps)>64 else ''
        suffix = '. '+note if note and note!='No output; use print or result.' else ''
        obj = super().__new__(cls,'Python proposed '+prefix+fmt_program([o for o,_ in steps[:64]])+suffix)
        obj.steps,obj.start = steps,board if uses_board else None
        return obj

    def batch(self):
        return [op for op,_ in self.steps[self.index:self.index+64]]

    def progress(self):
        return f'Plan: {self.sent} sent, {self.index} checked, {len(self.steps)-self.sent} unsent of {len(self.steps)}.'

def _board_overlay(im,xs,ys):
    d = ImageDraw.Draw(im,'RGBA')
    x,y = [np.rint(np.array(axis)*(n-1)).astype(int) for axis,n in zip((xs,ys),im.size)]
    font = ImageFont.load_default(size=max(10,min(15,(x[1]-x[0])//2,(y[1]-y[0])//2)))
    for lines,cross,limit in ((x,y,im.height),(y,x,im.width)):
        off = cross[-1]+10 if cross[-1]+19<limit else cross[0]-10
        for i,v in enumerate(lines):
            d.line((v,cross[0],v,cross[-1]) if lines is x else (cross[0],v,cross[-1],v),(50,235,226,115))
            if i:
                mid = (v+lines[i-1])//2
                d.text((mid,off) if lines is x else (off,mid),str(i-1),font=font,anchor='mm',fill='gold',stroke_width=1,stroke_fill='black')

@lru_cache(8)
def _overlay(w,h):
    layer = Image.new('RGBA',(w,h))
    d = ImageDraw.Draw(layer)
    fs = max(10,min(w,h)//45)
    font = ImageFont.load_default(size=fs)
    for v in range(100,1000,100):
        x,y = (round(v*(n-1)/999) for n in (w,h))
        d.line((x,0,x,h),fill=(255,0,255,46))
        d.line((0,y,w,y),fill=(255,0,255,46))
        for i,j in ((x+2,1),(1,y+1)):
            d.rectangle((i-1,j-1,i+fs*1.86,j+fs+1),fill=(0,0,0,120))
            d.text((i,j),str(v),fill=(255,255,255,220),font=font)
    return layer

def grid_overlay(img):
    return Image.alpha_composite(img.convert('RGBA'),_overlay(*img.size)).convert('RGB')

def _cells(image,grid,size):
    x,y = grid
    w,h = len(x)-1,len(y)-1
    box = tuple(round(q*n) for q,n in zip((x[0],y[0],x[-1],y[-1]),image.size*2))
    im = image.crop(box).resize((w*size,h*size),Image.BILINEAR)
    return np.asarray(im,np.float32).reshape(h,size,w,size,3).transpose(0,2,1,3,4)

def _regular(bounds,pitch,minimum=3):
    spans = np.diff(bounds).ravel()
    count = np.rint(spans/pitch).astype(int)
    if min(count)>=minimum and max(count)<=48 and max(abs(spans/count-pitch))<pitch*.04:
        return tuple(np.linspace(*pair,n+1) for pair,n in zip(bounds,count))

def _lattice(a):
    axes,power = [],np.ones(min(240,min(a.shape[:2])//4))
    for b in (a,a.transpose(1,0,2)):
        pixels = b[::max(1,len(b)//96),:,1].astype(np.int16)
        sig = np.r_[0,(abs(np.diff(pixels,axis=1))>10).mean(0)]
        v = (sig-np.convolve(sig,np.ones(9)/9,'same')).clip(0)
        power *= np.correlate(v,v,'full')[len(v)-1:][:len(power)]/max(.05,v@v)
        axes.append((sig,v))
    edges = [np.flatnonzero(s>(.6 if s.max()>.6 else .2)) for s,v in axes]
    if all(len(e)>=2 and abs(e[0]+e[-1]-len(s))<24 for e,(s,v) in zip(edges,axes)):
        for j in power[40:].argsort()[:-4:-1]+40:
            grid = _regular([e[[0,-1]] for e in edges],j/2,6)
            if grid and power[j]>.15 and power[round(j/2)]>.1 and abs(np.diff(grid[0])[0]-np.diff(grid[1])[0])<.2:
                return grid
    pitch = 20+power[20:].argmax()
    if power[pitch]>.045:
        bounds = []
        for sig,v in axes:
            bands = np.pad(v,(0,-len(v)%pitch)).reshape(-1,pitch)
            col = bands.sum(0).argmax()
            peaks = np.flatnonzero(bands[:,col]>.035)*pitch+col
            if len(peaks)<5 or len(peaks)<.6*(1+(peaks[-1]-peaks[0])/pitch):
                break
            inner = [sig[x+3:x+pitch-2].mean() for x in np.arange(peaks[0],peaks[-1],pitch)]
            limit = max(.03,3*np.median(inner))
            l,r = peaks[0]+pitch*(inner[0]>limit),peaks[-1]-pitch*(inner[-1]>limit)
            if min(sig[l],sig[r])<.25 or (max(inner)>.03 and max(sig[l+pitch]/sig[l],sig[r-pitch]/sig[r])>=.9):
                break
            bounds.append((l,r))
        if len(bounds)==2 and (grid:=_regular(bounds,pitch,4)):
            return grid
    small = a[::3,::3].astype(np.int16)
    active = np.maximum.reduce([abs(c-c[0,0]) for c in small.transpose(2,0,1)])>32
    bands = [np.flatnonzero(np.diff(np.pad(active.any(i).astype(int),1))) for i in (0,1)]
    if all(6<=len(e)<=32 for e in bands):
        centers = [e.reshape(-1,2).mean(1)*3 for e in bands]
        pitch = np.diff(centers[0]).mean()
        if pitch>=22 and all(max(abs(np.diff(c)-pitch))<pitch*.07 for c in centers):
            return _regular([c[[0,-1]]+np.array([-.5,.5])*pitch for c in centers],pitch)

    z = a[::4,::4].astype(np.int16)
    codes = (z//16) @ np.array([256,16,1],np.int16)
    for key in np.flatnonzero(np.bincount(codes.ravel())>=codes.size*.12):
        color = ((key//np.array([256,16,1])%16)*16+8).astype(np.int16)
        if abs(z[0,0]-color).max()<16:
            continue
        bg = (abs(z[:,:,0]-color[0])<=18) & (abs(z[:,:,1]-color[1])<=18) & (abs(z[:,:,2]-color[2])<=18)
        (u,v),(l,r) = [(np.percentile(idx,(1,99)).astype(int)+[0,1])*4 for idx in np.where(bg)]
        if min(l,u)<8 or min(r-l,v-u)<min(a.shape[:2])*.25:
            continue
        for stride,threshold in ((4,.4),(2,.45)):
            area = a[u:v:stride,l:r:stride].astype(np.int16)
            if stride==2:
                color = np.median(area[abs(area-color).max(2)<=20],axis=0).astype(np.float32)
            flat = abs(area-color).max(2)<=(18 if stride==4 else 8)
            spans = [np.flatnonzero(flat.mean(i)>=threshold) for i in (0,1)]
            if min(map(len,spans))*stride<80:
                break
            (l,r),(u,v) = [p+stride*np.array([s[0],s[-1]+1]) for p,s in zip((l,u),spans)]
        if min(map(len,spans))*stride<80:
            continue
        mask = abs(a[u:v:4,l:r:4]-color).max(2)>22
        tiles = [p for p in ctl_blobs(mask,cell=1,min_n=16) if p.fill>.65 and .74<p.w*(r-l)/(p.h*(v-u))<1.35]
        if len(tiles)>=2:
            unit = np.median([min(p.w*(r-l),p.h*(v-u)) for p in tiles])/1000
            centers = np.array([(p.x0+p.x1,p.y0+p.y1) for p in tiles])*[(r-l)/2000,(v-u)/2000]
            for k in range(3,17):
                pitch = (r-l)/k
                if unit*.95<=pitch<=unit*1.5 and np.max(abs(centers/pitch%1-.5))<.15:
                    return _regular([(l,r),(u,v)],pitch)

class _GutterGrid(tuple):
    def visible(self,frame):
        a = np.asarray(frame)
        for im,(edges,minimum) in zip((a,a.transpose(1,0,2)),self.edges):
            diff = im[::3,edges].astype(np.int16)-im[::3,edges-1]
            if (abs(diff).max(2)>8).sum(0).min()<minimum:
                return False
        return True

def _gutters(a,shape):
    axes,checks = [],[]
    for im,n in zip((a,a.transpose(1,0,2)),shape):
        s = np.r_[0,(abs(np.diff(im[::3].astype(np.int16),axis=1)).max(2)>8).sum(0)]
        edges = np.sort(s.argsort()[-8*n:])
        edges = edges[s[edges]>.04*len(im)]
        left,right = edges[np.array(np.triu_indices(len(edges),1))]
        p = (right-left)[:,None]/n
        widths = np.arange(2,round(.24*p.max(initial=0))+1)
        pairs,k = np.where((widths>=.05*p)&(widths<=.24*p)&(p>=24))
        if not k.size:
            return
        gap = widths[k,None]
        step = (right[pairs,None]-left[pairs,None]-gap)/n
        starts = np.rint(np.arange(n+1)*step+left[pairs,None]).astype(int)
        edges = np.c_[starts,starts+gap]
        votes = np.lib.stride_tricks.sliding_window_view(np.pad(s,2),5).max(1)[edges]
        scores = votes.sum(1)*(votes.min(1)>=.26*step[:,0]*n/3)
        i = scores.argmax()
        if not scores[i]:
            return
        axes.append(starts[i]+gap[i]/2)
        near = (edges[i,:,None]+np.arange(-2,3)).clip(1,len(s)-1)
        checks.append((near[np.arange(len(near)),s[near].argmax(1)],.26*step[i,0]*n/3))
    if abs(np.diff(axes[0]).mean()/np.diff(axes[1]).mean()-1)<.08:
        return axes,checks

def _board(frame,crop,cache,description=None):
    key = frame.size,crop
    sig = np.asarray(frame.resize((96,64),Image.NEAREST),np.int16)
    prior = cache[2] if cache and cache[0]==key else None
    if cache and cache[0]==key and (abs(sig-cache[1]).max(2)>24).mean()<(.016 if prior else .002):
        return prior,cache
    a = np.asarray(frame)
    shape = re.search(r'\b(\d+)\s*[x×]\s*(\d+)\s+(?:grid|board)\b',description or '',re.I)
    dims = tuple(map(int,shape.groups())) if shape else ()
    gap = dims and 3<=min(dims)<=max(dims)<=20 and _gutters(a,dims)
    raw = gap[0] if gap else _lattice(a) if min(frame.size)>=120 else None
    l,t,r,b = crop or (0,0,*frame.size)
    result = None
    if raw and l<=raw[0][0]<raw[0][-1]<=r and t<=raw[1][0]<raw[1][-1]<=b:
        result = (_GutterGrid if gap else tuple)(tuple(map(float,(v-lo)/(hi-lo))) for v,lo,hi in zip(raw,(l,t),(r,b)))
        if gap:
            result.edges = gap[1]
        if prior and any(len(x)==len(y) and abs(x[0]-y[0])>(x[1]-x[0])/2 for x,y in zip(result,prior)):
            return None,None
    return result,(key,sig,result)

class BoardReader:
    def __init__(self):
        self.shape,self.tiles,self.comparison = None,[],''
        self.history,self.moves,self.boundaries = (deque(maxlen=160) for _ in range(3))
        self.pending = deque(maxlen=3)

    def ingest(self,raw,box,grid):
        while self.pending:
            cmd,a,b,old,new,crop = self.pending.popleft()
            if grid and box==crop and all(len(x)==len(y)==len(z) for x,y,z in zip(grid,old,new)):
                before,after = self.read(raw(a),old),self.read(raw(b),new)
                if before and after:
                    self.record(cmd,before,after,old)

    def _boundary(self,before,after,expected):
        if not before or not after or after==before or after==expected:
            return False
        bg,n = Counter(v for row in before for v in row).most_common(1)[0]
        old,new,pred = (np.asarray(b)!=bg for b in (before,after,expected or after))
        changed = n*2>old.size and (new & ~old).sum()>=max(2,new.sum()/2)
        rebuilt = new.sum()>pred.sum() and (new & ~pred).sum()>=2 and (old & (np.asarray(before)!=after)).any()
        return bool(changed and (rebuilt or new.sum()>old.sum() and any(after==prev for _,prev,_ in self.history)))

    def record(self,cmd,before,after,grid,expected=None):
        move = cmd[4:] if re.fullmatch(r'tap \S+',cmd) else None
        if grid and re.fullmatch(r'click \d+ \d+|drag \d+ \d+ \d+ \d+',cmd):
            pos = tuple(int(np.searchsorted(a,int(v)/999,'right'))-1 for a,v in zip(grid*2,cmd.split()[1:]))
            if all(0<=i<len(a)-1 for a,i in zip(grid*2,pos)):
                move = pos
        boundary = self._boundary(before,after,expected)
        for log,value in zip((self.history,self.moves,self.boundaries),((cmd,before,after),move,boundary)):
            while before and len(log)>=max(1,24000//(len(before)*len(before[0]))):
                log.popleft()
            log.append(value)
        self.comparison = ''
        if not boundary and isinstance(move,tuple) and len(move)==2:
            x,y = move
            start = max((i+1 for i,v in enumerate(self.boundaries) if v),default=0)
            for k in range(len(self.history)-2,start-1,-1):
                prior = self.moves[k]
                if isinstance(prior,tuple) and len(prior)==2 and self.history[k][1][prior[1]][prior[0]]==before[y][x]:
                    self.comparison = f'Same clicked ID {before[y][x]}. Compare changes({k}) and changes({len(self.history)-1}) relative to each click.'
                    break

    def describe(self,board):
        poses,objects,ids = {},{},np.asarray(board)
        keys = np.unique(ids).tolist()
        for k in keys:
            xy = list(zip(*(a.tolist() for a in np.where(ids==k)[::-1])))
            tile = self.tiles[k]
            shape = tile[:-3].reshape(18,18)
            family,rot = k,0
            if len(keys)<=32 and shape.std()>10:
                ink = np.abs(shape-np.median(shape))
                y,x = np.where(ink>ink.max()*.5)
                glyph = ink[y.min():y.max()+1,x.min():x.max()+1]
                norm = np.asarray(Image.fromarray(glyph).resize((12,12),Image.BILINEAR))
                norm = norm/max(1,float(np.sqrt(np.mean(norm**2))))
                for other,template in poses.items():
                    errors = [np.mean((np.rot90(template,-i)-norm)**2) for i in range(4)]
                    if min(errors)<.16:
                        family,rot = other,90*int(np.argmin(errors))
                        break
                else:
                    poses[k] = norm
            objects[k] = dict(cells=xy,rgb=tuple(map(round,tile[-3:])),shape=family,rotation=rot)
        return objects

    def read(self,image,grid):
        xs,ys = grid
        h,w = len(ys)-1,len(xs)-1
        if self.shape!=(h,w):
            self.tiles,self.history,self.moves,self.boundaries = [],deque(maxlen=160),deque(maxlen=160),deque(maxlen=160)
            self.shape,self.comparison = (h,w),''
        gutter = isinstance(grid,_GutterGrid)
        cells = _cells(image,grid,24)
        if h*w<=144 and not gutter:
            bg = np.median(cells[:,:,::4,::4].reshape(-1,3),axis=0)
            diff = abs(cells-bg).max(-1)
            if (diff<12).mean()>.35:
                cells = cells.copy()
                for j,i in np.argwhere((diff>18).mean((2,3))>.2):
                    l,t,r,b = (round(p*n) for p,n in zip((xs[i],ys[j],xs[i+1],ys[j+1]),image.size*2))
                    dx,dy = (r-l)//8,(b-t)//8
                    tile = image.crop((l-dx,t-dy,r+dx,b+dy))
                    d = abs(np.asarray(tile)-bg).max(2)
                    mask = d>max(18,.4*np.median(d[dy:dy+b-t,dx:dx+r-l]))
                    def central(axis):
                        ids = np.flatnonzero(mask.mean(axis)>.35)
                        return max(np.split(ids,np.flatnonzero(np.diff(ids)>1)+1),key=len)
                    x,y = central(0),central(1)
                    if len(x)>.4*tile.width and len(y)>.4*tile.height:
                        cells[j,i] = tile.crop((x[0],y[0],x[-1]+1,y[-1]+1)).resize((24,24),Image.BILINEAR)
        core = cells[:,:,3:-3,3:-3].reshape(h*w,-1,3)
        colors,patches = core.mean(1),core.mean(2)
        if gutter:
            a = cells[:,:,2:-2,2:-2].mean(4)
            a = (a[:,:,:-2]+2*a[:,:,1:-1]+a[:,:,2:])*.25
            patches = ((a[:,:,:,:-2]+2*a[:,:,:,1:-1]+a[:,:,:,2:])*.25).reshape(h*w,-1)
        patches -= patches.mean(1,keepdims=True)
        bank = np.empty((1024,327),np.float32)
        bank[:len(self.tiles)] = np.asarray(self.tiles).reshape(-1,327)
        labels = []
        for p,col,contrast in zip(patches,colors,patches.std(1)):
            n = len(self.tiles)
            candidates = np.flatnonzero(np.abs(bank[:n,-3:]-col).max(1)<20)
            if len(candidates):
                templates = bank[candidates,:-3]
                err = ((templates-p)**2).mean(1)
                shift = h*w<=144 and contrast>3
                limit = max(2,contrast*.30) if shift else max(5,contrast*.20)
                if shift and err.min()>limit**2:
                    shifts = np.lib.stride_tricks.sliding_window_view(p.reshape(18,18),(16,16))
                    if gutter:
                        shifts = np.concatenate((shifts,(shifts[1:]+shifts[:-1])*.5))
                        shifts = np.concatenate((shifts,(shifts[:,1:]+shifts[:,:-1])*.5),axis=1)
                    delta = templates.reshape(-1,18,18)[:,None,None,1:-1,1:-1]-shifts
                    err = (delta*delta).mean((-2,-1)).min((1,2))
                best = int(err.argmin())
                if err[best]<limit**2:
                    labels.append(int(candidates[best]))
                    continue
            if n==len(bank):
                return None
            bank[n,:-3],bank[n,-3:] = p,col
            self.tiles.append(bank[n].copy())
            labels.append(n)
        return [labels[i:i+w] for i in range(0,len(labels),w)]

class TurnExperience:
    def __init__(self):
        self.probes,self.contrasts = deque(maxlen=4),deque(maxlen=3)
        self.pending,self.panel = [],None

    def sent(self,entry,frame,grid,crop):
        self.pending.append(entry)
        self.probes.append((entry,frame,grid,crop))

    def between(self, since, crop):
        moves = [(e['t'], frame) for e, frame, grid, box in self.probes
                 if not grid and box == crop and e['t'] >= since and e['source'] == 'Python'
                 and e.get('ack') == 'accepted' and not e.get('replaced') and e.get('accepted') is not False
                 and any(not cmd.startswith('wait ') for cmd in e['cmd'].split('; '))]
        return moves[-1] if len(moves) > 1 else None

    def feedback(self,frame,grid,crop):
        self.panel,lines = None,[]
        prev = frame.crop(crop) if grid and self.probes else None
        for e,data,old,box in reversed(self.probes):
            if not grid or not old or box!=crop or e.get('ack')!='accepted' or e.get('accepted') is False or e.get('replaced') or e.get('change') is None:
                break
            if any(len(a)!=len(b) or not np.allclose(a,b,atol=.01) for a,b in zip(old,grid)):
                break
            view = Image.open(io.BytesIO(data)).crop(box).convert('RGB')
            if view.size!=prev.size:
                break
            a,b = (_cells(im,grid,12)[:,:,1:-1,1:-1] for im in (view,prev))
            changed = np.argwhere(abs(a-b).mean((2,3,4))>16)[:10]
            facts = []
            for y,x in changed:
                tile = a[y,x]
                ink = abs(tile-np.median(tile,axis=(0,1))).max(2)
                rgb = tile[ink>=np.percentile(ink,95)].mean(0).round().astype(int)
                hits = (abs(b-rgb).max(-1)<32).sum((2,3))>=3
                near = [(int(j),int(i)) for i,j in np.argwhere(hits) if max(abs(i-y),abs(j-x))<=1]
                facts.append(f'{rgb.tolist()}@{x},{y}>{near[:2] or "lost"}')
            line = f"{e['t']:.1f}s {e['cmd']}: "+(' '.join(facts) or 'no clear cell change')
            lines.append(line+(' Prior PLAN: '+e['hypothesis'] if e.get('hypothesis') else ''))
            if '>lost' in line:
                self.contrasts.append(line)
            xs,ys = grid
            d = abs(np.asarray(view,dtype=np.int16)-np.asarray(prev)).max(2)>55
            d[round(ys[0]*view.height):round(ys[-1]*view.height),round(xs[0]*view.width):round(xs[-1]*view.width)] = False
            if self.panel is None and 4<=d.sum()<d.size*.18 and e['cmd'].startswith('tap '):
                x,y,r,bottom = Image.fromarray(d).getbbox()
                rect = max(0,x-140),max(0,y-10),min(view.width,r+40),min(view.height,bottom+10)
                self.panel = Image.fromarray(np.vstack([np.asarray(im.crop(rect)) for im in (view,prev)]))
                self.panel.thumbnail((1024,384))
            prev = view
        self.probes.clear()
        self.pending.clear()
        return 'Accepted inputs, possible RGB@col,row>next (lost = no nearby match).\n'+'\n'.join(reversed(lines)) if lines else ''

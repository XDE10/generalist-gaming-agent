"""G4 CPU equivalence/boundary tests; never a performance release gate.

The baseline is the pinned prior candidate. All images, blobs, observations and
protocol schedules here are synthetic. Exact claims cover structural operations and the restored original luminance/evidence
representations. Historical G4 drift reports remain frozen in inspection/g1g4/.
"""
from __future__ import annotations
import argparse
import ast
import copy
import gc
import hashlib
import io
import json
import math
import platform
import traceback
from collections import deque
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
from PIL import Image, ImageDraw
from runtime_loader import load_notebook, new_agent, observation, cleanup, TOOLS


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def blob_tuple(b):
    return tuple(getattr(b,x) for x in ('x','y','w','h','n','x0','y0','x1','y1','r','g','b','static'))


def track_snapshot(t):
    return [dict((k,blob_tuple(v) if k=='blob' else list(v) if k=='hist' else v)
                 for k,v in tr.items()) for tr in t.tracks]


def encoded(image, fmt='PNG'):
    f=io.BytesIO();image.save(f,format=fmt,**({'quality':85} if fmt=='JPEG' else {}));return f.getvalue()


def observe_image(frame, info, raw):
    o=observation(frame,info)
    o.image=raw;o.frames=tuple((f/20,raw) for f in range(max(0,frame-3),frame+1))
    return o


def run_tests(old,new):
    cases=[]
    def case(name,fn,scope):
        try:
            details=fn();cases.append(dict(name=name,status='PASS',scope=scope,details=details))
        except Exception as e:
            cases.append(dict(name=name,status='FAIL',scope=scope,error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc()))

    def rgb_exact():
        rng=np.random.default_rng(104)
        count=0
        for dtype in (np.uint8,np.int8,np.int16,np.int32,np.int64,np.float32,np.float64):
            for shape in ((3,),(1,3),(7,11,3),(9,13,3)):
                a=rng.integers(0,128,size=shape).astype(dtype)
                b=rng.integers(0,128,size=shape).astype(dtype)
                variants=[(a,b),(a,np.array([12,34,56],dtype=dtype))]
                if len(shape)==3:variants.append((a[::-1,::2],b[::-1,::2]))
                for x,y in variants:
                    expected=np.abs(x-y).max(-1)
                    got=new['_rgb_abs_max'](x,y)
                    require(np.array_equal(got,expected,equal_nan=True),'rgb max values changed')
                    require(np.asarray(got).dtype==np.asarray(expected).dtype,'rgb max dtype changed')
                    count+=1
        for dtype in (np.float32,np.float64):
            a=np.array([[np.nan,1,2],[np.inf,0,-np.inf],[0.,-0.,0.]],dtype=dtype)
            with np.errstate(invalid='ignore'):
                require(np.array_equal(new['_rgb_abs_max'](a,a),np.abs(a-a).max(-1),equal_nan=True),'nan/inf difference')
        for dtype in (np.int8,np.int16):
            a=np.array([[np.iinfo(dtype).min,0,1]],dtype=dtype);b=np.zeros_like(a)
            require(np.array_equal(new['_rgb_abs_max'](a,b),np.abs(a-b).max(-1)),'signed abs overflow rule changed')
        return dict(exact_value_dtype_cases=count,nan_inf_and_signed_overflow_preserved=True)
    case('rgb_abs_max_exact_dtypes_noncontiguous',rgb_exact,'exact valid RGB array contract, including old dtype arithmetic')

    def decode_exact():
        rng=np.random.default_rng(112);fixtures=[];errors=[]
        for size in ((1,1),(113,81),(321,243)):
            w,h=size
            source=Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))
            for mode,formats in (('RGB',('JPEG','PNG')),('L',('JPEG','PNG')),
                                 ('P',('PNG',)),('RGBA',('PNG',)),('CMYK',('JPEG',))):
                im=source.convert(mode)
                if mode=='RGBA':
                    im.putalpha(Image.fromarray(rng.integers(0,256,(h,w),dtype=np.uint8)))
                for fmt in formats:
                    raw=encoded(im,fmt)
                    expected=Image.open(io.BytesIO(raw)).convert('RGB')
                    actual=new['_decode_rgb'](raw)
                    require(actual.mode==expected.mode=='RGB' and actual.size==expected.size==size,'full decoder mode/size changed')
                    require(actual.tobytes()==expected.tobytes(),'full decoder pixel changed '+mode+'/'+fmt)
                    # No source-buffer context manager may invalidate the returned
                    # image. Exercise both storage reads and derived images.
                    gc.collect()
                    require(actual.getpixel((w-1,h-1))==expected.getpixel((w-1,h-1)),'decoder returned unusable image storage')
                    require(actual.copy().tobytes()==expected.tobytes(),'decoder image copy invalid after return')
                    fixtures.append(dict(mode=mode,format=fmt,size=list(size),raw_sha256=hashlib.sha256(raw).hexdigest(),pixel_exact=True))
                    actual.close();expected.close()
        # Header failures and failures after successful open must both preserve
        # error types; object-address text in UnidentifiedImageError is unstable.
        jpeg=encoded(Image.fromarray(rng.integers(0,256,(81,113,3),dtype=np.uint8)),'JPEG')
        png=encoded(Image.fromarray(rng.integers(0,256,(81,113,3),dtype=np.uint8)),'PNG')
        for label,raw in (('empty',b''),('unidentified',b'not an encoded image'),
                          ('jpeg_header',jpeg[:12]),('jpeg_payload',jpeg[:len(jpeg)//2]),
                          ('png_header',png[:12]),('png_payload',png[:len(png)//2])):
            outcomes=[]
            for fn in (lambda data:Image.open(io.BytesIO(data)).convert('RGB'),new['_decode_rgb']):
                try:
                    image=fn(raw);image.close();outcomes.append(('success',None))
                except Exception as exc:outcomes.append((type(exc).__name__,str(exc)))
            require(outcomes[0][0]!='success' and outcomes[0][0]==outcomes[1][0],'decoder failure type changed '+label)
            if outcomes[0][0]!='UnidentifiedImageError':require(outcomes[0][1]==outcomes[1][1],'decoder payload failure message changed '+label)
            errors.append(dict(fixture=label,old_type=outcomes[0][0],new_type=outcomes[1][0]))
        # The real Agent -> QwenAgent._step must use the shared production helper.
        # The wrapper only records its byte argument; the actual decoder runs.
        actual_decode=new['_decode_rgb'];calls=[]
        def counted(raw):
            calls.append(raw)
            return actual_decode(raw)
        new['_decode_rgb']=counted
        try:
            agent,info=new_agent(new);raw=encoded(Image.new('RGB',(112,80),(25,25,25)),'JPEG')
            action=agent.step(observe_image(400,info,raw),TOOLS)
            require(len(calls)==1 and calls[0] is raw,'actual Agent.step did not call shared full decoder exactly once')
            require(action.tool in {'sequence','press_key','click','skip'},'actual decode caller did not complete')
        finally:new['_decode_rgb']=actual_decode
        return dict(pixel_size_mode_exact_cases=len(fixtures),fixtures=fixtures,error_type_cases=errors,
                    returned_storage_valid=True,actual_agent_shared_decoder_calls=len(calls),
                    metadata_object_identity_equivalence_claim=False)
    case('full_decode_rgb_pixels_errors_and_actual_caller',decode_exact,'full JPEG/PNG decode pixels and dimensions; one shared decode per observation; metadata identity not claimed')

    def view_and_crop_exact():
        rng=np.random.default_rng(111);view_cases=0;crop_cases=0;empty_errors=0
        def outcome(fn,*args):
            try:return ('value',fn(*args))
            except Exception as exc:return ('error',type(exc).__name__,str(exc))
        sizes=((1,1),(1,257),(257,1),(2,257),(257,2),(255,256),(256,256),(257,257),(321,243),(1280,720))
        for w,h in sizes:
            pictures=[Image.new('RGB',(w,h),(16,32,48)),Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))]
            # High-frequency checker geometry; observable sampled-mode and
            # first-dy/dx ties are constructed explicitly below.
            y,x=np.indices((h,w));tied=np.where(((x+y)%2)[...,None],np.array([0,0,0]),np.array([240,240,240])).astype(np.uint8)
            pictures.append(Image.fromarray(tied))
            for picture in pictures:
                for box in (None,(0,0,max(1,w-1),max(1,h-1))):
                    left=outcome(old['ctl_view'],picture,box);right=outcome(new['ctl_view'],picture,box)
                    require(left[0]==right[0],f'ctl_view result/error changed {picture.size},crop={box}')
                    if left[0]=='error':
                        require(left[1:]==right[1:],'empty-sample error type/message changed');empty_errors+=1
                    else:require(np.array_equal(left[1],right[1]) and left[1].dtype==right[1].dtype,'ctl_view mode/argmax/crop output changed')
                    view_cases+=1
        # Deterministic, observable ties: sampled mode bins are exactly tied,
        # and mutations below avoid all sampling-grid positions.
        y,x=np.indices((257,257))
        pixels=np.repeat((((x//4+y//4)%2)*240).astype(np.uint8)[...,None],3,axis=2)
        pixels[2:4,2:4]=0;pixels[2,3]=240  # correct background chooses white
        pixels[2:4,4:6]=0;pixels[2,4]=(240,0,0);pixels[2,5]=(0,240,0)
        pixels[4:6,2:4]=0;pixels[4,3]=(240,0,0);pixels[5,2]=(0,0,240)
        sampled=pixels[:256:4,:256:4]
        require(int(np.count_nonzero(sampled[...,0]==0))==int(np.count_nonzero(sampled[...,0]==240))==2048,'mode tie fixture not balanced')
        tied_image=Image.fromarray(pixels);got=new['ctl_view'](tied_image)
        require(np.array_equal(got,old['ctl_view'](tied_image)),'explicit mode/argmax tie changed')
        require(tuple(got[1,1])==(240,240,240),'mode tie did not choose lowest colour bin')
        require(tuple(got[1,2])==(240,0,0) and tuple(got[2,1])==(240,0,0),'argmax did not choose first dy then dx')
        view_cases+=1
        for mode in ('L','RGBA','P'):
            picture=Image.new(mode,(321,243))
            require(np.array_equal(old['ctl_view'](picture),new['ctl_view'](picture)),'ctl_view nonRGB conversion changed')
            view_cases+=1
        frames=[]
        tol=int(old['CROP_TOL'])
        for w,h in ((3,3),(112,80),(320,240),(401,403),(1280,720)):
            for intensity in (0,tol,tol+1,255):
                picture=Image.new('RGB',(w,h),'black')
                ImageDraw.Draw(picture).rectangle((w//4,h//4,max(w//4,3*w//4),max(h//4,3*h//4)),fill=(intensity,)*3)
                frames.append(picture)
            frames.append(Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8)))
        frames.extend((Image.new('L',(3,3)),Image.new('RGBA',(3,3)),Image.new('RGBA',(4,4))))
        for picture in frames:
            left=outcome(old['content_box'],picture);right=outcome(new['content_box'],picture)
            require(left==right,f'content_box changed for {picture.mode}/{picture.size}: {left[0]} {right[0]}')
            crop_cases+=1
        # Consumers preserve union/full/crop state, not only one bounding box.
        ao,_=new_agent(old);an,_=new_agent(new);prior=(old['CROP'],new['CROP']);old['CROP']=new['CROP']=True
        try:
            for picture in frames:
                if picture.mode!='RGB':continue
                ao.gemma._update_crop(picture,*picture.size);an.gemma._update_crop(picture,*picture.size)
                for attr in ('full','union','box','fbox'):require(getattr(ao.gemma,attr)==getattr(an.gemma,attr),'crop consumer state changed '+attr)
        finally:old['CROP'],new['CROP']=prior
        return dict(view_exact_cases=view_cases,empty_sampling_errors_preserved=empty_errors,crop_exact_cases=crop_cases,lowest_mode_and_pixel_argmax_ties=True,crop_union_and_full_state=True)
    case('ctl_view_mode_copy_and_content_box_exact',view_and_crop_exact,'strict old/new pixels, crop state, and extreme-image error compatibility')

    def blobs_exact():
        rng=np.random.default_rng(105);count=0;ties=0
        masks=[np.zeros((0,0),bool),np.zeros((1,1),bool),np.ones((1,1),bool),np.ones((9,13),bool)]
        tie=np.zeros((37,53),bool)
        for y,x in ((1,1),(1,24),(20,1),(20,24)):tie[y:y+2,x:x+2]=True
        masks.append(tie)
        # Coarse-cell topology fixtures: diagonal joins, row-wrap traps, holes,
        # a snake, and one broad previous run bridging several current runs.
        diagonal=np.zeros((37,53),bool)
        for i in range(9):diagonal[4*i,4*i]=True
        wrap=np.zeros((9,53),bool);wrap[0,-1]=True;wrap[4,0]=True
        ring=np.zeros((37,53),bool);ring[0,:]=ring[-1,:]=True;ring[:,0]=ring[:,-1]=True
        snake=np.zeros((37,53),bool)
        for row in range(0,37,8):
            snake[row,:]=True
            if row+8<37:snake[row:row+9,-1 if row%16==0 else 0]=True
        bridge=np.zeros((12,44),bool);bridge[0,:]=True;bridge[4,::8]=True;bridge[8,::8]=True
        masks.extend((diagonal,wrap,ring,snake,bridge,np.ones((1,113),bool),np.ones((113,1),bool)))
        for h,w in ((3,5),(9,13),(80,112),(192,256)):
            for share in (0.,.002,.02,.2,.8,1.):masks.append(rng.random((h,w))<share)
        for mask in masks:
            h,w=mask.shape
            for dtype in (np.uint8,np.int16,np.float32):
                img=rng.integers(0,256,size=(h,w,3)).astype(dtype)
                if dtype==np.float32:img=img/3.0
                st=rng.random((h,w))<.9
                for limit,min_n in ((40,1),(0,1),(2,2),(-1,1),(999,5)):
                    for image,static in ((None,None),(img,st)):
                        expected=[blob_tuple(b) for b in old['ctl_blobs'](mask,limit,min_n,image,static)]
                        got=[blob_tuple(b) for b in new['ctl_blobs'](mask,limit,min_n,image,static)]
                        require(got==expected,f'blob difference shape={mask.shape},dtype={dtype},limit={limit},min_n={min_n}')
                        count+=1
            if mask is tie:ties=len(new['ctl_blobs'](mask))
        # Non-contiguous data and exact 90% static boundary.
        mask=np.zeros((20,40),bool);mask[2:4,2:7]=True
        img=rng.integers(0,256,size=(40,80,3)).astype(np.int16)[::2,::2]
        static=np.zeros(mask.shape,bool);static[2:4,2:7]=True;static[2,2]=False
        for missing in (False,True):
            if missing:static[2,3]=False
            got=[blob_tuple(b) for b in new['ctl_blobs'](mask,img=img,static=static)]
            exp=[blob_tuple(b) for b in old['ctl_blobs'](mask,img=img,static=static)]
            require(got==exp and got[0][-1] is (not missing),'static exact 90% boundary changed')
        return dict(exact_comparisons=count,equal_size_components=ties,all_blob_fields_and_order=True,static_90_percent=True)
    case('ctl_blobs_sparse_exact_outputs_order_ties',blobs_exact,'exact old/new Blob field tuples and stable list order')

    def matching_exact():
        rng=np.random.default_rng(106);count=0
        def b(ns,x,y,n,rgb,static=False):return ns['Blob'](x,y,25,25,n,x-12,y-12,x+12,y+12,*rgb,static)
        for trial in range(90):
            ot,nt=old['CtlTracker'](),new['CtlTracker']()
            ntr=int(rng.integers(0,151));nob=int(rng.integers(0,81))
            if trial<8:ntr,nob=3,4
            if trial==8:ntr,nob=150,80
            tracks=[];objects=[]
            for i in range(ntr):
                x,y=int(rng.integers(0,1000)),int(rng.integers(0,1000));n=int(rng.integers(1,200))
                rgb=tuple(int(v) for v in rng.integers(0,256,3));bl=b(old,x,y,n,rgb)
                tracks.append(dict(x=x,y=y,n=n,rgb=rgb,blob=bl,seen=10.-float(rng.choice([0.,.5,1.,1.01])),known=bool(i%2),hist=deque([(0.,0.,1.,-1.,0.,0.,False)],maxlen=24),mt=1.))
            for j in range(nob):
                if tracks and j%2==0:
                    tr=tracks[j%len(tracks)];x=tr['x']+int(rng.integers(-121,122));y=tr['y']+int(rng.integers(-121,122))
                    n=max(1,int(tr['n']*rng.choice([.5,1.,2.,2.1])));rgb=tr['rgb']
                else:x,y,n=int(rng.integers(0,1000)),int(rng.integers(0,1000)),int(rng.integers(1,200));rgb=tuple(int(v) for v in rng.integers(0,256,3))
                objects.append(b(old,x,y,n,rgb,bool(j%7==0)))
            if trial<8:
                tracks=[dict(x=100,y=100,n=10,rgb=(80,80,80),blob=b(old,100,100,10,(80,80,80)),seen=10.,known=False,hist=deque(maxlen=24),mt=-1e9) for _ in range(3)]
                objects=[b(old,100+dx,100,n,(80+colour,80,80)) for dx,n,colour in ((0,5,48),(0,20,48),(120,10,0),(121,10,49))]
            ot.tracks=copy.deepcopy(tracks);nt.tracks=copy.deepcopy(tracks)
            shift=(float(rng.choice([0,20,-20])),float(rng.choice([0,15,-15])),float(rng.choice([0.,.119999,.12,1.])))
            for tr in (ot,nt):tr.t=10.;tr.shift=shift;tr.u_prev=(0.,1.);tr.prior=((80,80,80),10)
            u=(1.,0.) if trial%2 else (0.,0.)
            oldobjs=copy.deepcopy(objects);newobjs=copy.deepcopy(objects)
            ot._match(oldobjs,u);nt._match(newobjs,u)
            require(track_snapshot(ot)==track_snapshot(nt),f'greedy match difference trial{trial},shift{shift}')
            count+=1
        return dict(exact_tracker_snapshots=count,includes_150x80=True,ratio_colour_distance_shift_boundaries=True,tie_greedy_history_age_order=True)
    case('tracker_match_prefilter_exact_greedy_ties',matching_exact,'old scalar acceptance calculations preserved after vector rejection')

    def tracker_path_exact():
        rng=np.random.default_rng(107);a=old['CtlTracker']();b=new['CtlTracker']();count=0
        for i in range(12):
            view=np.zeros((80,112,3),np.int16);view[20:28,20+i:28+i]=(200,70,50)
            view[55:60,80-i:85-i]=(20,220,50)
            if i in (5,9):view=np.roll(view,3,axis=1)
            cmd=('hold ArrowRight','hold ArrowLeft','hold ArrowUp')[i%3]
            a.update(view.copy(),i*.2,cmd,scene_change=(i==8));b.update(view.copy(),i*.2,cmd,scene_change=(i==8))
            require(track_snapshot(a)==track_snapshot(b),'tracker update changed matching/history')
            require(np.array_equal(a.changed_t,b.changed_t),'changed-time mask changed')
            require(a.shift==b.shift and list(a.ghist)==list(b.ghist),'scene shift evidence changed')
            count+=1
        for dtype in (np.uint8,np.int16,np.float32):
            x=rng.integers(0,128,(80,112,3)).astype(dtype);y=x.copy();y[0,0]=50
            require(old['ctl_still'](x,y)==new['ctl_still'](x,y),'still threshold changed')
        return dict(consecutive_real_tracker_updates=count,scene_shift_and_static_masks_equal=True)
    case('tracker_update_scene_shift_exact_sequence',tracker_path_exact,'real tracker update with unchanged input view; excludes resampling')

    def static_time_threshold_exact():
        a=old['CtlTracker']();b=new['CtlTracker']();frames=[]
        view=np.zeros((80,112,3),np.int16);view[20:28,40:48]=(200,100,40)
        for t in (0.,.2,4.8,5.0,5.2,5.4):
            image=view.copy()
            a.update(image.copy(),t,'hold ArrowRight',False);b.update(image.copy(),t,'hold ArrowRight',False)
            require(np.array_equal(a.static_mask(),b.static_mask()),'static mask time threshold changed')
            require(track_snapshot(a)==track_snapshot(b),'static-time crossing track/history state changed')
            require(a.t==b.t==t and a.moves==b.moves and a.u_prev==b.u_prev and list(a.ghist)==list(b.ghist),'same-frame update skipped state')
            fraction=float(b.static_mask().mean());frames.append(dict(t=t,static_fraction=fraction,track_count=len(b.tracks)))
            require(fraction==(0. if t<5. else 1.),'exact unchanged-view static boundary drifted')
        return dict(sequence=frames,all_updates_preserved=True)
    case('tracker_unchanged_pixels_still_updates_static_clock',static_time_threshold_exact,'no caching/skipping of tracker; 4.8/5.0/5.2 seconds explicitly checked')

    def hash_cache():
        rng=np.random.default_rng(108);new['be_frame_hash_cache_clear']();count=0
        for i in range(30):
            raws=[rng.bytes(37+j) for j in range(4)]
            hist=[(t/20,raws[j%4]) for j,t in enumerate((0,1,2,2,3,4,4,5,125,126,127,128))]
            obs=S(info={'fps':20},frame=128,history=hist,frames=[(128/20,raws[0]),(128/20,raws[1])],image=raws[0])
            require(old['be_frame_hashes'](obs)==new['be_frame_hashes'](obs),'frame conflict/window changed')
            require(new['be_frame_hashes'](obs)[128] is None,'same-frame conflict became digest')
            count+=1
        held=[rng.bytes(100+i) for i in range(150)]
        for raw in held:new['be_frame_hashes'](S(info={'fps':20},frame=4,history=(),frames=(),image=raw))
        cache=new['_be_frame_hash_cache'];require(len(cache)==128,'hash cache not bounded128')
        require(all(key==id(value[0]) for key,value in cache.items()),'cache lacks identity strong refs')
        raw=held[-1];cache[id(raw)]=(b'different object','wrong digest')
        got=new['be_frame_hashes'](S(info={'fps':20},frame=4,history=(),frames=(),image=raw))[4]
        require(got==hashlib.sha256(raw).hexdigest() and cache[id(raw)][0] is raw,'id reuse guard failed')
        mutable=bytearray(b'abc');o=S(info={'fps':20},frame=4,history=(),frames=(),image=mutable)
        first=new['be_frame_hashes'](o);mutable[0]=ord('z');second=new['be_frame_hashes'](o)
        require(first!=second and second==old['be_frame_hashes'](o),'mutable buffer reused old digest')
        a,info=new_agent(new);require(not cache,'new game did not clear hash cache')
        a.gemma._prev_obs_bytes=b'old';a.gemma.prev_small=np.zeros((54,96),np.float32)
        new['be_frame_hashes'](S(info={'fps':20},frame=4,history=(),frames=(),image=raw))
        a.gemma._be_host.invalidate('synthetic reset');require(not cache,'ledger reset did not clear hash cache')
        a.gemma._new_game();require(a.gemma._prev_obs_bytes is None and a.gemma.prev_small is None,'new game retained motion bytes/small')
        return dict(old_new_conflict_cases=count,capacity128=True,strong_refs_and_wrong_identity_guard=True,mutable_buffer_rehashed=True,new_game_and_ledger_reset_clear=True)
    case('frame_hash_cache_conflict_capacity_mutable_reset',hash_cache,'exact hashes/conflicts, bounded immutable-object optimization')

    def sampling_pixels():
        rng=np.random.default_rng(109);a,info=new_agent(new);q=a.gemma
        class Recorder:
            epoch=0;result=None
            def observe(self,*args):self.args=args
        details=[]
        for h,w in ((80,112),(53,93),(192,256)):
            view=rng.integers(0,256,(h,w,3)).astype(np.int16)
            frame=Image.fromarray(rng.integers(0,256,(h*2,w*2,3),dtype=np.uint8))
            q.ctl_vnow=view;q.fbox=(2,3,frame.width-2,frame.height-3);q._be_host=Recorder()
            obs=observe_image(4,info,encoded(frame));q._be_observe(obs,frame)
            got=q._be_host.args[1]
            cur=frame.crop(q.fbox)
            expected=np.asarray(cur.reduce(max(1,min(cur.size)//80)).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
            require(np.array_equal(got,expected) and got.dtype==np.int16,'evidence must be exact RGB box/bilinear representation')
            require(q._be_host.args[2]==q.fbox,'crop coordinate identity changed')
            require(not np.array_equal(got,view) if got.shape==view.shape else True,'evidence reused max-contrast tracker pixels')
            details.append(dict(view_shape=[h,w],RGB_box_bilinear_exact=True))
        frame=Image.fromarray(rng.integers(0,256,(240,320,3),dtype=np.uint8));q.ctl_vnow=None;q.fbox=(15,20,290,220);q._be_host=Recorder()
        q._be_observe(observe_image(8,info,encoded(frame)),frame)
        cur=frame.crop(q.fbox);expected=np.asarray(cur.reduce(max(1,min(cur.size)//80)).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
        require(np.array_equal(q._be_host.args[1],expected),'PIL fallback changed')
        return dict(fast_samples=details,fallback_exact=True,fast_vs_old_bilinear_claim='EXACT')
    case('be_observe_view_sampling_and_exact_pil_fallback',sampling_pixels,'actual observe representation with capture-only ledger consumer')

    def motion_order():
        raw0=encoded(Image.new('RGB',(320,240),(20,30,40)),'JPEG');raw1=encoded(Image.new('RGB',(320,240),(60,70,80)),'JPEG')
        previous=new['_small'](Image.open(io.BytesIO(raw0)).convert('RGB'))
        a=S(prev_small=previous,_prev_obs_bytes=raw0)
        o=S(image=raw1,frames=((0,raw0),(.2,raw1)))
        saved=new['_small_jpeg'];called=[]
        def spy(raw):called.append(raw);return saved(raw)
        new['_small_jpeg']=spy
        try:
            small,delta,motion,active=new['_small_motion'](a,o,Image.open(io.BytesIO(raw1)).convert('RGB'))
            require(not called,'identical prior/current endpoints decoded unnecessarily')
            require(a.prev_small is previous and a._prev_obs_bytes is raw1,'previous/current mutation order changed')
            expected=float(np.abs(small-previous).mean());require(delta==motion==active==expected,'cached endpoints wrong delta/motion')
            o2=S(image=raw1,frames=((0,raw1),(.2,raw0)));a._prev_obs_bytes=b'not endpoint';a.prev_small=previous
            result=new['_small_motion'](a,o2,Image.open(io.BytesIO(raw1)).convert('RGB'))
            require(called==[raw0],'only the uncached history endpoint may decode')
            a=S(prev_small=None,_prev_obs_bytes=raw0)
            result=new['_small_motion'](a,o,Image.open(io.BytesIO(raw1)).convert('RGB'))
            require(result[1]==result[3]==1.0,'first observation active/delta must remain1')
        finally:new['_small_jpeg']=saved
        modes=[]
        for mode in ('1','P','L','RGB','RGBA','I','F'):
            im=Image.new(mode,(320,240))
            arr=new['_small'](im)
            require(arr.shape==(54,96) and arr.dtype==np.float32 and np.isfinite(arr).all(),'small mode fallback failed: '+mode)
            if mode in ('1','P'):
                fallback=new['_small_jpeg'](encoded(im,'PNG'))
                require(np.array_equal(arr,fallback),'packed/palette endpoint fallback inconsistent')
            modes.append(mode)
        return dict(exact_endpoint_reuse=True,previous_small_updated_by_caller_only=True,current_bytes_after_endpoint_selection=True,first_frame_delta_and_active=1.0,pillow_modes_accepted=modes)
    case('small_motion_cache_order_and_endpoint_reuse',motion_order,'exact original luminance pipeline for all endpoints; identical bytes short-circuit')

    def scene_guards():
        a,info=new_agent(new);o=observation(300,info);a.opening=object();a.gemma.ctl=None
        o.elapsed_s=new['PROBE_OPEN_S'];require(a._needs_menu_scene(o),'opening threshold must be inclusive')
        o.elapsed_s=new['PROBE_OPEN_S']+1e-6;require(not a._needs_menu_scene(o),'post-opening gameplay still constructs Scene')
        a.gemma.notes='SCREEN: main menu';require(a._needs_menu_scene(o),'coach menu must enable Scene')
        a.gemma.ctl=S(on=True);require(not a._needs_menu_scene(o),'active controller enabled menu Scene')
        a.opening=None;require(a._needs_menu_scene(o),'unrecorded opening must still be observed')
        # Exercise actual Agent.step guard with real menu/StartStep consumers.
        b,info=new_agent(new,start=0.);b.gemma.ctl=None;b.gemma.step=lambda obs,tools:new['Action']('wait',{'duration_ms':7})
        b.gemma.last_action='synthetic model fallback';info.update(width=320,height=240)
        image=Image.new('RGB',(320,240),'black');ImageDraw.Draw(image).rectangle((100,100,180,125),fill='white')
        raw=encoded(image);counter=[];original=new['Scene']
        def scene(raw):counter.append(raw);return original(raw)
        new['Scene']=scene
        try:
            first=b.step(observe_image(4,info,raw),TOOLS)
            require(b.opening is not None and b.on_menu and first.tool=='skip','first opening/StartStep wait changed')
            second=b.step(observe_image(8,info,raw),TOOLS)
            require(second.tool!='skip' and b.previous!='synthetic model fallback','StartStep did not dispatch real candidate')
            require(b.gemma._be_host.pending is None and not b.gemma._be_host.bad,'StartStep must invalidate evidence, not invent attribution')
            c=len(counter);b.on_menu=True;b.gemma.notes='SCREEN: playing'
            play_raw=encoded(Image.new('RGB',(320,240),(20,80,190)))
            got=b.step(observe_image(320,info,play_raw),TOOLS)
            require(len(counter)==c and not b.on_menu and got.tool=='wait','gameplay guard/on_menu clear wrong')
            b.gemma.notes='SCREEN: main menu';b.step(observe_image(324,info,raw),TOOLS)
            require(len(counter)==c+1,'coach menu request failed to re-enable actual Scene')
            b.gemma.notes='SCREEN: playing'
            b.gemma.ctl=S(on=True);c=len(counter);b.step(observe_image(328,info,play_raw),TOOLS)
            require(len(counter)==c and not b.on_menu,'active gameplay controller did not suppress Scene/StartStep')
            b.step(observe_image(332,info,raw),TOOLS)
            require(len(counter)==c+1 and b.on_menu and b._known_menu_return,'known opening return was suppressed behind active controller')
            require(b.gemma._be_host.handoff=='known opening menu returned','known menu did not request safe handoff')
        finally:new['Scene']=original
        return dict(inclusive_opening_boundary=True,unrecorded_opening_preserved=True,coach_menu_guard=True,active_controller_guard=True,actual_startstep_first=first.tool,actual_startstep_second=second.tool)
    case('scene_guard_opening_menu_active_ctl_startstep',scene_guards,'real Agent.step/Scene/StartStep, model fallback deliberately inert')

    def resampling_drift():
        rng=np.random.default_rng(110);rows=[]
        for w,h in ((112,80),(320,240),(1280,720)):
            ims={}
            ims['solid']=Image.new('RGB',(w,h),(40,80,120))
            yy,xx=np.indices((h,w));grad=np.stack([xx*255//max(1,w-1),yy*255//max(1,h-1),(xx+yy)%256],axis=2).astype(np.uint8)
            ims['gradient']=Image.fromarray(grad)
            checker=np.repeat((((xx//3+yy//3)%2)*255).astype(np.uint8)[...,None],3,axis=2);ims['checker']=Image.fromarray(checker)
            clock=np.zeros((h,w,3),np.uint8);clock[0,0]=255;ims['one_pixel_clock']=Image.fromarray(clock)
            ims['random']=Image.fromarray(rng.integers(0,256,(h,w,3),dtype=np.uint8))
            for label,im in ims.items():
                raw=encoded(im,'JPEG');decoded=Image.open(io.BytesIO(raw)).convert('RGB')
                before=np.asarray(decoded.convert('L').resize((96,54),Image.Resampling.BILINEAR),dtype=np.float32)/255.0
                after=new['_small'](decoded);draft=new['_small_jpeg'](raw)
                row=dict(size=[w,h],kind=label)
                for name,arr in (('reduce',after),('draft',draft)):
                    diff=np.abs(arr-before);row[name]=dict(mae=float(diff.mean()),max_abs=float(diff.max()),changed_pixels=int(np.count_nonzero(diff)),screen_key_equal=old['_screen_key'](before)==new['_screen_key'](arr))
                oldpix=np.asarray(decoded.reduce(max(1,min(decoded.size)//80)).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
                fast=new['_evidence_pixels'](decoded)
                dd=np.abs(oldpix-fast);row['ledger_representation']=dict(mae=float(dd.mean()),max_abs=int(dd.max()),changed_channels=int(np.count_nonzero(dd)))
                rows.append(row)
        # Quantify changes around the actual frozen and scene-change thresholds.
        base=np.full((240,320,3),80,np.uint8);im0=Image.fromarray(base)
        reference=lambda im:np.asarray(im.convert('L').resize((96,54),Image.Resampling.BILINEAR),dtype=np.float32)/255.0
        o0=reference(im0);n0=new['_small'](im0);boundaries=[]
        for pixels in (1, *range(384, 497, 4), *range(24200, 25121, 16)):
            changed=base.copy();changed.reshape(-1,3)[:pixels]=255;im=Image.fromarray(changed)
            od=float(np.abs(reference(im)-o0).mean());nd=float(np.abs(new['_small'](im)-n0).mean())
            boundaries.append(dict(changed_pixels=pixels,old_delta=od,new_delta=nd,old_frozen=od<old['FROZEN_EPS'],new_frozen=nd<new['FROZEN_EPS'],old_scene=od>old['BIG_CHANGE'],new_scene=nd>new['BIG_CHANGE']))
        # The same raw current endpoints can take cached RGB-small vs draft-L
        # paths. Report the resulting motion, including any frozen-side change.
        same_raw=[]
        for size in ((320,240),(1280,720)):
            im=Image.fromarray(rng.integers(0,256,(size[1],size[0],3),dtype=np.uint8))
            raw=encoded(im,'JPEG');decoded=Image.open(io.BytesIO(raw)).convert('RGB')
            previous=new['_small'](decoded);obs=S(image=raw,frames=((0.,raw),(.2,raw)))
            cached=S(prev_small=previous,_prev_obs_bytes=raw)
            uncached=S(prev_small=previous,_prev_obs_bytes=b'earlier endpoint absent')
            cache_result=new['_small_motion'](cached,obs,decoded)
            other_result=new['_small_motion'](uncached,obs,decoded)
            same_raw.append(dict(size=list(size),cached_motion=cache_result[2],draft_fallback_motion=other_result[2],cached_frozen=cache_result[3]<new['FROZEN_EPS'],fallback_frozen=other_result[3]<new['FROZEN_EPS']))
        # A thin visual change can survive ctl_view's extreme-pixel selection but
        # be averaged below the ledger's unchanged >16 mask threshold by PIL.
        representation_edges=[]
        blank=Image.new('RGB',(320,240),'black')
        def old_pixels(im):return np.asarray(im.reduce(3).resize((112,80),Image.Resampling.BILINEAR),dtype=np.int16)
        def fast_pixels(im):
            return new['_evidence_pixels'](im)
        ob,nb=old_pixels(blank),fast_pixels(blank)
        for intensity in (16,17,18,32):
            im=blank.copy();draw=ImageDraw.Draw(im)
            for x in (120,124):draw.line((x,0,x,239),fill=(intensity,)*3,width=1)
            oc=int(new['EvidenceLedger'].mask(ob,old_pixels(im)).sum())
            nc=int(new['EvidenceLedger'].mask(nb,fast_pixels(im)).sum())
            representation_edges.append(dict(intensity=intensity,old_changed_pixels_gt16=oc,new_changed_pixels_gt16=nc,global_effect_threshold=max(45,int(.015*80*112)),old_crosses_global_effect_threshold=oc>=max(45,int(.015*80*112)),new_crosses_global_effect_threshold=nc>=max(45,int(.015*80*112))))
        require(all(row['reduce']['changed_pixels']==row['draft']['changed_pixels']==row['ledger_representation']['changed_channels']==0 for row in rows),'sampling pixels drifted from original exact pipeline')
        require(all(x['old_frozen']==x['new_frozen'] and x['old_scene']==x['new_scene'] for x in boundaries),'threshold flips remain')
        require(all(x['cached_motion']==x['draft_fallback_motion']==0.0 for x in same_raw),'identical JPEG motion not exactly zero')
        require(all(x['old_changed_pixels_gt16']==x['new_changed_pixels_gt16']==0 for x in representation_edges),'thin lines contaminate G1')
        return dict(pixel_equivalence=True,fixtures=rows,threshold_samples=boundaries,threshold_side_changes=[x for x in boundaries if x['old_frozen']!=x['new_frozen'] or x['old_scene']!=x['new_scene']],same_raw_cache_history_motion=same_raw,ledger_gt16_representation_boundaries=representation_edges,interpretation='Original luminance and area representations restored exactly on all fixtures, with no observed threshold flips; historical failed reports are retained unchanged.')
    case('resampling_exactness_and_threshold_repairs',resampling_drift,'original pipeline exactness and the four former threshold-flip families')

    def simple_action_regression():
        rows=[]
        for command in ('hold ArrowRight','tap ArrowUp','click 500 500'):
            ao,io_=new_agent(old,command=command);an,in_=new_agent(new,command=command)
            # Both use same declared SDK outputs and the exact same raw pixels.
            raw=encoded(Image.new('RGB',(112,80),(25,25,25)))
            actions=[]
            for frame in (400,404,408):
                oo=observe_image(frame,io_,raw);on=observe_image(frame,in_,raw)
                a=ao.step(oo,TOOLS);b=an.step(on,TOOLS)
                require(a.tool==b.tool and a.arguments==b.arguments,f'action changed {command}@{frame}')
                actions.append(dict(frame=frame,tool=a.tool,arguments=a.arguments))
            rows.append(dict(command=command,actions=actions))
        return dict(traces=rows,scope='only these synthetic low-contrast/static traces, not universal action equivalence')
    case('simple_action_trace_regression',simple_action_regression,'actual Agent.step on a small fixed set; approximation limits remain')
    return cases


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True,type=Path);p.add_argument('--candidate',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    old=load_notebook(a.baseline);new=load_notebook(a.candidate)
    try:
        cases=run_tests(old,new)
        report=dict(scope='G4 exact structural equivalence and explicit resampling/Scene boundaries; CPU synthetic only',baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(a.candidate.read_bytes()).hexdigest(),test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runtime_loader_sha256=hashlib.sha256(Path(__file__).with_name('runtime_loader.py').read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,cases=cases,passed=sum(x['status']=='PASS' for x in cases),failed=sum(x['status']=='FAIL' for x in cases),pixel_equivalence_claim=True,zero_semantic_drift_claim='SCOPED_TO_RESTORED_LUMINANCE_EVIDENCE_AND_TRACKER',performance_acceptance_run=False,semantic_equivalence_status='PASS_SCOPED_IF_ALL_CASES_PASS',diagnostic_pass_meaning='All explicit fixed fixtures compare exact original resampling pixels and threshold sides; global behavior changes such as menu recovery have separate tests.')
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(passed=report['passed'],failed=report['failed'],failures=[(x['name'],x.get('error')) for x in cases if x['status']=='FAIL']),ensure_ascii=False,indent=2))
        return bool(report['failed'])
    finally:cleanup(old);cleanup(new)


if __name__=='__main__':raise SystemExit(main())

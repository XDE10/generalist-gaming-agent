import hashlib,json
from pathlib import Path
p=Path(__file__).parent/'cpu-fixture-v1'
p.mkdir(exist_ok=False)
assets=p/'assets';assets.mkdir()
html="""<!DOCTYPE html><html><body style="margin:0;background:#1f2530"><canvas id="c" width="960" height="540"></canvas><script>
const c=document.getElementById('c'),g=c.getContext('2d');let started=false,x=480,y=350,k=new Set(),ticks=0;
document.addEventListener('keydown',e=>{e.preventDefault();k.add(e.key);if(e.key==='Enter'||e.key===' ')started=true;});
document.addEventListener('keyup',e=>k.delete(e.key));
c.addEventListener('click',()=>{started=true;});
function draw(){g.fillStyle='#1f2530';g.fillRect(0,0,960,540);g.fillStyle='#eef2f6';g.font='36px sans-serif';g.fillText('CPU protocol fixture',280,90);
if(!started){g.fillStyle='#237d5e';g.fillRect(330,210,300,100);g.fillStyle='white';g.fillText('START',420,275);}else{
ticks++;if(k.has('ArrowLeft'))x-=3;if(k.has('ArrowRight'))x+=3;if(k.has('ArrowUp'))y-=3;if(k.has('ArrowDown'))y+=3;
x=Math.max(30,Math.min(930,x));y=Math.max(140,Math.min(500,y));g.fillStyle='#df853d';g.fillRect(x-20,y-20,40,40);g.fillStyle='#cdd9ee';g.fillText('Active '+Math.floor(ticks/20),50,150);}
requestAnimationFrame(draw);}requestAnimationFrame(draw);
</script></body></html>"""
entry=assets/'index.html';entry.write_text(html,encoding='utf-8')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
model=dict(served_model='fixture-not-a-model',model_sha256='0'*64,baseline_model_sha256='0'*64,coach_think=2000,baseline_coach_think=2000,plan_max_tokens=1000,fixture_only=True)
(p/'model.json').write_text(json.dumps(model),encoding='utf-8')
row=dict(entry='assets/index.html',recorded_sha256=sha(entry),split='cpu_authored_fixture',family_cluster_id='new-authored-protocol-fixture',
family_verified=True,family_evidence='New self-authored HTML protocol fixture; no source derives from any game corpus',
runtime_admission_sha256=sha(entry),runnable=True,blocked_reasons=[],mechanism='other_arcade')
(p/'plan.json').write_text(json.dumps(dict(evidence_state='[CPU 功能验证]',status='READY_FOR_CPU_CAPTURE',inventory_sha256=sha(entry),selected=[row],fixture_only=True),indent=2),encoding='utf-8')
print(p)

"""Synthetic controller/API fixture only, not a model-generated-controller rate."""
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw
from dryrun import run


def main():
    root=Path(sys.argv[3]);root.mkdir(exist_ok=False)
    image=Image.new('RGB',(640,480),(30,30,30))
    ImageDraw.Draw(image).rectangle((160,180,430,290),fill=(230,230,230))
    image.save(root/'frame.png')
    image_hash=hashlib.sha256((root/'frame.png').read_bytes()).hexdigest()
    package=dict(case_id='cpu_fixture:one',family_cluster_id='synthetic_fixture_one',sealed_family=False,
                 capture={'status':'COMPLETE'},s_seq=[dict(image=dict(path='frame.png',sha256=image_hash),
                     frame=4*i,elapsed_s=.2*i,scene_epoch=0,crop_box=None) for i in range(20)])
    (root/'package.json').write_text(json.dumps(package),encoding='utf-8')
    package_hash=hashlib.sha256((root/'package.json').read_bytes()).hexdigest()
    manifest={'cases':[dict(case_id=package['case_id'],family_cluster_id=package['family_cluster_id'],
                family_verified=True,sealed_family=False,mechanism='grid_puzzle_tactics',
                snapshot_file='package.json',snapshot_sha256=package_hash)]}
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    code={'C2_OFF':'def control(s):\n    return "tap ArrowRight"',
          'C2_ON':'def control(s):\n    return s.grid_explore_step()'}
    (root/'results.jsonl').write_text('\n'.join(json.dumps(dict(case_id=package['case_id'],arm=arm,status='COMPLETE',
            snapshot_sha256=package_hash,output='SCREEN: synthetic fixture\nCODE: \n```python\n'+src+'\n```'))
            for arm,src in code.items())+'\n',encoding='utf-8')
    result=run(root/'manifest.json',root/'results.jsonl',Path(sys.argv[1]),Path(sys.argv[2]))
    assert len(result['controllers'])==2
    assert all(r['static_api_compatible'] and r['frames']==20 for r in result['controllers']),result
    result['scope']='SYNTHETIC_CONTROLLER_FIXTURE; no browser gameplay and no model requests'
    (root/'cpu-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'fixture':'synthetic','arms':2,'states_per_arm':20,'passed':True}))


if __name__ == "__main__":
    main()

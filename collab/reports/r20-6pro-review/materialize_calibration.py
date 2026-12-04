import hashlib
import shutil
import sys
import zipfile
from pathlib import Path
base = Path(sys.argv[1])
corpus = Path(sys.argv[2])
staging = base/'staging'
staging.mkdir(exist_ok=True)
shutil.copyfile(corpus/'merged/paired-index.jsonl',staging/'paired-windows.jsonl')
shutil.copyfile(corpus/'cloud-source-audit.json',staging/'cloud-source-audit.json')
for path in (corpus/'frames').rglob('*.png'):
    target=staging/path.relative_to(corpus)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(path,target)
for i in range(2):
    with zipfile.ZipFile(base/f'frames-{i}.zip') as z:
        for name in z.namelist():
            target=(staging/name).resolve()
            if not target.is_relative_to((staging/'frames').resolve()) or target.suffix!='.png':
                raise ValueError(name)
            payload=z.read(name)
            if hashlib.sha256(payload).hexdigest()!=target.stem:
                raise ValueError(name)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(payload)

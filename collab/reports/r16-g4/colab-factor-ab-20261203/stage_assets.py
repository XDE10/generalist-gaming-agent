import concurrent.futures, hashlib, json, os, shutil, subprocess, time, zipfile
from pathlib import Path
import requests
ROOT=Path("/content/r16-ab")
BASE="https://www.kaggle.com/api/v1"
TARGET="dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1"
DRAFT="dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1"
PENNY=Path("/content/r16-ab/assets/datasets/dfranzen/pennyroyal-v253")
def download(url, dest, size, sha=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+".part")
    def check(p):
        return p.stat().st_size==size and (not sha or size>50_000_000 or hashlib.sha256(p.read_bytes()).hexdigest()==sha)
    if dest.exists():
        if check(dest): return
        raise ValueError(f"inconsistent complete destination: {dest.name}")
    attempts=0
    while attempts<8:
        offset=part.stat().st_size if part.exists() else 0
        try:
            if offset==size:
                if not check(part): raise ValueError(f"source content mismatch: {dest.name}")
                part.replace(dest)
                print(f"READY {dest.name} {size}",flush=True)
                return
            end=min(size-1,offset+128*1024**2-1)
            with requests.get(url,headers={"Range":f"bytes={offset}-{end}"},stream=True,timeout=(12,35)) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {offset}-{end}/{size}":
                    raise ValueError(f"Unexpected range for {dest.name}: {r.status_code} {r.headers.get('Content-Range')}")
                with part.open("ab") as out:
                    for chunk in r.iter_content(4*1024**2):
                        out.write(chunk)
            actual=part.stat().st_size
            if not offset<actual<=end+1:
                raise ValueError(f"invalid transfer size for {dest.name}")
            if offset==0 or offset//(512*1024**2)!=actual//(512*1024**2):
                print(f"BYTES {dest.name} {actual}/{size}",flush=True)
            attempts=0
        except requests.RequestException as error:
            attempts+=1
            print(f"RETRY {dest.name} {attempts} {type(error).__name__}",flush=True)
            time.sleep(5)
    raise RuntimeError(f"download incomplete: {dest.name}")
def runtime():
    archive=ROOT/"pennyroyal-v253.zip"
    marker=PENNY/".r16-stage-complete"
    if marker.exists(): return
    download(f"{BASE}/datasets/download/dfranzen/pennyroyal-v253",archive,6640272567)
    PENNY.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(PENNY)
    marker.touch()
    archive.unlink()
    print("READY Pennyroyal extracted",flush=True)
def main():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    jobs=[]
    for kind, handle in (("target",TARGET),("draft",DRAFT)):
        for name, checks in manifest["model" if kind=="target" else "draft"]["files"].items():
            if Path(name).name!=name:
                raise ValueError("unsafe asset filename")
            jobs.append((f"{BASE}/models/{handle}/download/{name}",Path("/content/r16-ab/assets/models")/handle/name,
                         checks["size"],checks["sha256"]))
    jobs.sort(key=lambda item:item[2],reverse=True)
    required=sum(size for _,path,size,_ in jobs if not path.exists())
    print("STAGE_BYTES", required, "DISK_AVAILABLE",shutil.disk_usage(ROOT).free,flush=True)
    if required+30_000_000_000>shutil.disk_usage(ROOT).free:
        raise OSError("insufficient disk for the model and runtime")
    with concurrent.futures.ThreadPoolExecutor(max_workers=13) as pool:
        futures=[pool.submit(runtime)]+[pool.submit(download,*job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    print("STAGE_COMPLETE",flush=True)
if __name__=="__main__":
    main()

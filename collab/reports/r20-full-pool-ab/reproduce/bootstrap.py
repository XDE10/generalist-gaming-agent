from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

root=Path('/content/gga-public-pair')
root.mkdir(exist_ok=True)
pid=root/'prepare.pid'
if not pid.exists() or not (Path('/proc')/pid.read_text().strip()).exists():
    credentials=Path('/content/gga-public-pair.drive.conf')
    if credentials.exists():
        credentials.chmod(0o600)
        credentials.replace(root/'drive.conf')
    with zipfile.ZipFile('/content/gga-public-pair-payload.zip') as bundle:
        bundle.extractall(root)
    with (root/'prepare.log').open('ab') as log:
        process=subprocess.Popen([sys.executable,'-B','-u',str(root/'prepare_remote.py')],
                                 stdout=log,stderr=log,start_new_session=True,cwd=root)
    pid.write_text(str(process.pid))
if not globals().get('_gga_fullpool_heartbeat') or not _gga_fullpool_heartbeat.is_alive():
    def _fullpool_beat():
        while not (root/'release.requested').exists():
            (root/'kernel-heartbeat').write_text(str(time.time()))
            time.sleep(45)
    _gga_fullpool_heartbeat=threading.Thread(target=_fullpool_beat,daemon=True)
    _gga_fullpool_heartbeat.start()
print('PREPARATION_STARTED',pid.read_text(),flush=True)

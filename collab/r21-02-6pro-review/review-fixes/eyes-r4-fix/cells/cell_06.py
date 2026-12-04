import os
R21_ACCEPTANCE_ENV = {'GGA_RTC_PREFETCH': '1', 'GGA_RTC_OPEN_HOLD_FIX': '1', 'GGA_BORROWED_EYES_CTL': '1', 'GGA_EYES_R4': '1', 'GGA_DEFEAT_MODAL_HANDOFF': '0', 'GGA_CONTROLLER_AUDIT': '1'}
for _r21_key, _r21_value in R21_ACCEPTANCE_ENV.items():
    os.environ.setdefault(_r21_key, _r21_value)
# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 1. Config + common setup (GGA kit, Chromium, Xvfb). Nothing here touches the GPU.
import os, sys, time
NOTEBOOK_START_TIME = time.time()
os.environ.setdefault('PYTHONHASHSEED', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import contextlib, io, json, random, subprocess, threading, warnings
from pathlib import Path

RERUN = os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').strip().lower() in {'1', 'true'}
FULL_COMMIT = True   # True: start the model server in the commit run too (a full smoke test)
WORKING_DIR = Path('/kaggle/working')
WORKING_DIR.mkdir(parents=True, exist_ok=True)

# ---- startup budget (seconds from notebook start) -------------------------------------------------------
SERVE_AT_S = 13.0 * 60              # start the GGA server by then, ready or not (hard limit is 15 min)

# ---- inputs: the ARC-AGI-3 milestone-2 notebook's paths first, then a search by name --------------------
root = Path('/kaggle/input')


def _find_dir(preferred, *patterns):
    if preferred and Path(preferred).is_dir():
        return Path(preferred)
    for pat in patterns:
        hits = sorted({p.parent for p in root.rglob(pat)})
        if hits:
            return hits[0]
    return None


WHEELHOUSE_DIR = _find_dir('/kaggle/input/datasets/dfranzen/pennyroyal-v253')
if WHEELHOUSE_DIR is None:   # any attached dataset whose path mentions pennyroyal and that holds a requirements.lock
    WHEELHOUSE_DIR = next((p for p in sorted(root.glob('**/*pennyroyal*'))
                           if p.is_dir() and any(p.rglob('requirements.lock'))), None)
FLASH_MODEL_DIR = _find_dir('/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1',
                            '*flash-next-w4a16*/**/model.safetensors.index.json')
FLASH_DRAFT_DIR = _find_dir('/kaggle/input/models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1',
                            '*flash-next-drafter*/**/model.safetensors.index.json')
SERVED_MODEL_NAME = 'flashnext'
SERVED_MODEL_PORT = 8001
FLASH_URL = f'http://127.0.0.1:{SERVED_MODEL_PORT}'

harness = next(root.rglob('gga/protocol.py')).parents[1]
kit = next(root.rglob('kit/wheels')).parent
print(f'rerun={RERUN}\nwheelhouse={WHEELHOUSE_DIR}\nflash={FLASH_MODEL_DIR}\ndraft={FLASH_DRAFT_DIR}')
if not (WHEELHOUSE_DIR and FLASH_MODEL_DIR):
    raise RuntimeError('Attach dfranzen/pennyroyal-v253 and dfranzen/intel-qwen3.8-flash-next-w4a16-autoround')
if FLASH_DRAFT_DIR is None:
    print('warning: MTP drafter not attached -> no speculative decoding (slower replies)')

# ---- GGA kit: Chromium (background), Playwright, virtual display ----------------------------------------
chromium = subprocess.Popen(f'cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers'
                            f' && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1', shell=True)
subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels playwright',
               shell=True, check=True)
subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1920x1080x24'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.path.insert(0, str(harness))
os.environ.update(GGA_ROOT=str(harness), GGA_SEED='0', DISPLAY=':99', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers')

import numpy as np
random.seed(0)
np.random.seed(0)
warnings.filterwarnings('ignore')
print(f'common setup done at {time.time() - NOTEBOOK_START_TIME:.0f}s')

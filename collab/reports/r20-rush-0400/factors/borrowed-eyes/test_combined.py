import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
borrow=here.parent/'borrowed-eyes/verify.py'
local=here/'combined-agent.py'
os.environ['GGA_RTC_PREFETCH']='1'
ns={'__name__':'combined_checks','__file__':str(borrow)}
before=borrow.read_text(encoding='utf-8')
old="here/'agent.py'"
assert before.count(old)==1
exec(compile(before.replace(old,f'Path({str(local)!r})'),str(borrow),'exec'),ns)
checks=[name for name in ns if name in
        ('test_visual_logic','handoff_on_exact_crate_receipts','test_gameover','test_calibration')]
assert len(checks)>=3
for check in checks:
    print(check,ns[check](),flush=True)

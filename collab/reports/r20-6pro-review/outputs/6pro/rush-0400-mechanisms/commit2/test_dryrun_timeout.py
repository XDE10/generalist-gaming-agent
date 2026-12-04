"""CPU fixture: native factorial cannot keep a dry-run worker alive past its cap."""
import argparse
import json
from pathlib import Path
import time
import sys
from dryrun import isolated_one
from test_notebook import load


def main():
    p=argparse.ArgumentParser()
    for name in ['baseline','sdk','package','out']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.sdk));package=json.loads(a.package.read_text())
    code='def control(s):\n    x = math.factorial(10000000)\n    return "tap ArrowLeft"'
    ns=load(a.baseline,True)[1];fn,error=ns['ctl_compile'](code)
    assert fn and not error,error
    started=time.monotonic()
    result=isolated_one(a.baseline,a.sdk,True,package,a.package.parent,'CODE: '+code,3)
    elapsed=time.monotonic()-started
    assert result['status']=='CPU_PREPROCESS_OR_CONTROLLER_TIMEOUT',result
    assert elapsed<7,elapsed
    a.out.write_text(json.dumps(dict(evidence_state='[CPU 功能验证]',fixture='synthetic native factorial',
        controller_compiled=True,wall_cap_s=3,observed_elapsed_s=elapsed,result=result),indent=2)+'\n')
    print(result['status'],round(elapsed,3))


if __name__=='__main__':main()

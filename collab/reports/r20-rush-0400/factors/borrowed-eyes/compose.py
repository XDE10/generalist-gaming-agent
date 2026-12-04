"""Compose two targeted edits against their shared 130 ms fixture."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

def compose(rtc, base, eyes, out):
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        for name, source in [('rtc',rtc),('base',base),('eyes',eyes)]:
            (work/name).write_bytes(source.read_text(encoding='utf-8-sig').encode())
        proc = subprocess.run(['git','merge-file','-p','-L','rtc','-L','base','-L','eyes','rtc','base','eyes'],
                              cwd=work,capture_output=True,timeout=15)
    text = proc.stdout.decode()
    if proc.returncode == 1:
        conflict = r'^<<<<<<< rtc\n(.*?)^=======\n(.*?)^>>>>>>> eyes\n'
        matches = list(re.finditer(conflict,text,flags=re.M|re.S))
        if len(matches) != 1:
            raise ValueError(text.count('<<<<<<<'))
        left, right = matches[0].groups()
        if not (left.lstrip().startswith('rtc_frame =') and 'self.actor.observe_prefix' in left and
                right.lstrip().startswith('if self.borrowed is not None:') and 'self.borrowed.observe(' in right):
            raise ValueError('Unexpected overlapping changes')
        text = text[:matches[0].start()]+left+'\n'+right+text[matches[0].end():]
    elif proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors='replace') or f'{proc.returncode} conflicts')
    if '<<<<<<< rtc' in text or '>>>>>>> eyes' in text:
        raise ValueError('Unresolved merge')
    assert text.count('GGA_RTC_PREFETCH') >= 1 and text.count('GGA_BORROWED_EYES_CTL') >= 1
    ast.parse(text)
    out.write_bytes(text.encode())

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rtc',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('eyes',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compose(a.rtc,a.base,a.eyes,a.out)

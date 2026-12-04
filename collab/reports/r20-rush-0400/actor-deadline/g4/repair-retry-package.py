from pathlib import Path
import ast,os,zipfile
d=Path(__file__).resolve().parent
p=d/'g4-game.py'
s=p.read_text(encoding='utf-8')
old="m.MANAGER.flash._converse=timed('coach',m.MANAGER.flash._converse)"
new="""coach_backend=m.BACKGROUND_COACH.client
coach_backend._converse=timed('coach',coach_backend._converse)"""
assert s.count(old)==1
s=s.replace(old,new,1)
ast.parse(s)
p.write_text(s,encoding='utf-8')
for name in ('g4-overlay.zip','g4-base.zip'):
    path=d/name
    tmp=path.with_suffix('.repair')
    with zipfile.ZipFile(path) as a,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as b:
        for info in a.infolist():
            blob=a.read(info)
            if info.filename=='g4-game.py':
                blob=p.read_bytes()
            if info.filename=='prepare_remote.py':
                text=blob.decode()
                old='timeout=45)'
                assert text.count(old)==1
                line=next(l for l in text.splitlines() if old in l)
                repl=(line.replace('    run(', '        run(').replace(old,'timeout=100)'))
                text=text.replace(line,'    for attempt in range(3):\n        try:\n'+repl.replace('        run(', '            run(',1)+
                   '\n            break\n        except subprocess.SubprocessError:\n            if attempt == 2:\n                raise\n            time.sleep(5)',1)
                ast.parse(text)
                blob=text.encode()
            b.writestr(info,blob)
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    os.replace(tmp,path)
print('Rebuilt cloud payloads, verified CRC and Python syntax')

from pathlib import Path
import zipfile,json,ast
out=Path(__file__).resolve().parent
repo=Path('D:/Projects/generalist-gaming-agent')
base=out.parent/'full-pool-ab'
with zipfile.ZipFile(base/'cpu/payload-with-replicated-raw.zip') as src, zipfile.ZipFile(out/'g4-base.zip','w',zipfile.ZIP_DEFLATED) as dest:
    for entry in src.infolist():
        name=entry.filename
        if name.startswith(('replicated_raw/','harness/replicated_raw/')): continue
        data=src.read(entry)
        if name=='prepare_remote.py':
            code=data.decode()
            start=code.index('def browser():')
            end=code.index('def copy(group):',start)
            browser=code[start:end].replace("(r/'","(root/'").replace("private=r/'","private=root/'")
            data=(code[:start]+browser+code[end:]).encode()
            ast.parse(data)
        dest.writestr(entry,data)
    for path in (repo/'data/assets').rglob('*'):
        if path.is_file(): dest.write(path,'official/'+path.relative_to(repo/'data').as_posix())
    dest.write(repo/'data/games.json','official/games.json')
assert (out/'g4-base.zip').stat().st_size<50_000_000
print((out/'g4-base.zip').stat().st_size)

import argparse
import ast
from pathlib import Path

def names(path):
    return {node.name:node for node in ast.parse(path.read_text(encoding='utf-8-sig')).body
            if isinstance(node,(ast.FunctionDef,ast.ClassDef))}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('control',type=Path)
    p.add_argument('rtc',type=Path)
    p.add_argument('only_eyes',type=Path)
    p.add_argument('both',type=Path)
    a=p.parse_args()
    ctrl, rtc, eyes, both = [names(path) for path in (a.control,a.rtc,a.only_eyes,a.both)]
    assert 'BorrowedEyes' not in ctrl and 'BorrowedEyes' not in rtc
    assert 'BorrowedEyes' in eyes and 'BorrowedEyes' in both
    assert ast.dump(eyes['BorrowedEyes']) == ast.dump(both['BorrowedEyes'])
    assert ast.dump(rtc['DeadlineActor']) == ast.dump(both['DeadlineActor'])
    assert all(ast.dump(ctrl[name]) == ast.dump(eyes[name]) for name in ('DeadlineActor', 'ctl_view'))
    for path in (a.control,a.rtc,a.only_eyes,a.both):
        source=path.read_text(encoding='utf-8-sig')
        compile(source,str(path),'exec')
        assert 'solvers.dispatch' not in source
    print('Isolated helper/class implementations and all four compiled sources verified',flush=True)

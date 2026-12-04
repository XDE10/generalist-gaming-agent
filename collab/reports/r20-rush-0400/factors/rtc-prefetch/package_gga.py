"""Assemble the exact tested G4 agent and the matching generic notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEADLINE = HERE.parent / 'deadline'
SOURCE_CELL_IDS = (10, 13, 19)
FACTOR_FLAGS = ('GGA_RTC_PREFETCH', 'GGA_BORROWED_EYES_CTL')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def source(notebook, index):
    return ''.join(notebook['cells'][index]['source'])

def package(agent_path, dest, label):
    template_path = DEADLINE / 'entry.ipynb'
    template = json.loads(template_path.read_bytes())
    control = (DEADLINE/'cpu-shape-130/candidate/agent.py').read_text(encoding='utf-8')
    agent = agent_path.read_text(encoding='utf-8')
    ast.parse(agent)
    prefix, _, _ = control.partition(source(template, 10))
    if not agent.startswith(prefix):
        raise ValueError('Combined SDK bootstrap changed')
    originals = [source(template, i) for i in SOURCE_CELL_IDS]
    anchors = [original.split('\n', 5)[0:5] for original in originals]
    starts = [agent.index('\n'.join(parts)) for parts in anchors]
    if starts != sorted(starts) or starts[0] != len(prefix):
        raise ValueError('Cannot match tested source cells')
    ends = starts[1:] + [len(agent)]
    reconstructed = []
    for index, start, end in zip(SOURCE_CELL_IDS, starts, ends):
        text = agent[start:end]
        if index != 19:
            if not text.endswith('\n\n'):
                raise ValueError(f'Cell boundary lost {index}')
            text = text[:-2]
        ast.parse(text)
        reconstructed.append(text)
        template['cells'][index]['source'] = text.splitlines(keepends=True)
    if prefix + '\n\n'.join(reconstructed) != agent:
        raise ValueError('Source cell round trip differs from tested agent')
    proof, remaining = source(template,20).split('\n',1)
    data = ast.literal_eval(proof.split(' = ',1)[1])
    data.update(
        arm=label, factor_flags=list(FACTOR_FLAGS),
        tested_agent_sha256=digest(agent_path.read_bytes()),
        retained_code_sha256=[digest(''.join(cell['source']).encode()) for cell in template['cells'][:20]
                              if cell['cell_type']=='code'],
    )
    template['cells'][20]['source'] = (f'generic_proof = {data!r}\n'+remaining).splitlines(keepends=True)
    for index, cell in enumerate(template['cells']):
        if cell['cell_type'] == 'code':
            text = source(template,index)
            ast.parse(text.split('\n',1)[1] if text.startswith('%%writefile ') else text)
            if 'solvers.dispatch' in text:
                raise ValueError('Public sample routing reached the generic comparison')
    remote_prefix = prefix.replace((DEADLINE/'cpu-shape-130/upstream/o1').as_posix(),
                                   '/content/gga-public-pair/upstream/o1')
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'entry.ipynb').write_text(json.dumps(template),encoding='utf-8')
    (dest/'agent.py').write_text(remote_prefix+'\n\n'.join(reconstructed),encoding='utf-8')
    return dict(label=label, local_agent_sha256=data['tested_agent_sha256'],
                notebook_sha256=digest((dest/'entry.ipynb').read_bytes()),
                g4_agent_sha256=digest((dest/'agent.py').read_bytes()))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('agent', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('label')
    args = p.parse_args()
    print(json.dumps(package(args.agent,args.dest,args.label)))

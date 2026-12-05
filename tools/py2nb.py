import json, sys, re
src = open(sys.argv[1]).read()
cells = []
for chunk in re.split(r'^# %%', src, flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(' [markdown]'):
        body = chunk[len(' [markdown]'):].strip('\n')
        lines = [re.sub(r'^# ?', '', l) for l in body.split('\n')]
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': '\n'.join(lines)})
    else:
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': chunk.strip('\n')})
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(sys.argv[2], 'w'), indent=1)
print(len(cells), 'cells')

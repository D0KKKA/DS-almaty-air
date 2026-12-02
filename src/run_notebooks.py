from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
    print('Run All:',path.name,flush=True)
    nb=nbformat.read(path,as_version=4)
    NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(nb,path)
    assert all(not any(o.output_type=='error' for o in c.get('outputs',[])) for c in nb.cells)
print('All five notebooks executed successfully.')

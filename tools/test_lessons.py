from pathlib import Path
import nbformat, sys
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
for arg in sys.argv[1:] or ['START.ipynb','Teaching/*.ipynb','Exercises/*.ipynb','Experiments/lessons/*/*/Perceptron.ipynb']:
    paths=list(root.glob(arg))
    assert paths, arg
    for p in paths:
        n=nbformat.read(p,4)
        nbformat.validate(n)
        NotebookClient(n,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(p.parent)}}).execute()
        cells=[c for c in n.cells if c.cell_type=='code']
        print(p.name,len(cells),'code cells OK',sum('image/png' in o.get('data',{}) for c in cells for o in c.outputs),'PNG',flush=True)
        for c in cells:
            for o in c.outputs:
                if o.get('name')=='stdout': print(o.text[:120].strip())

"""Run a clean kernel per lesson without saving outputs over student work."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
os.environ['JUPYTER_PREFER_ENV_PATH'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

def run(p):
    doc = nbformat.read(p, 4)
    # Never run student answer cells as part of the supplied examples.
    doc.cells = [c for c in doc.cells if 'example' in c.metadata.get('tags', [])]
    assert len(doc.cells) >= 2, p
    NotebookClient(doc, timeout=120, kernel_name='python3',
                   resources={'metadata': {'path': str(p.parent)}}).execute()
    figures = sum('image/png' in o.get('data', {}) for c in doc.cells for o in c.outputs)
    print(p.stem, len(doc.cells), figures, 'OK', flush=True)

if __name__ == '__main__':
    files = [root/'Course'/f'{key}.ipynb' for key in sys.argv[1:]]
    if not files:
        files = sorted(p for p in (root/'Course').glob('*.ipynb') if p.stem != 'INDEX')
        assert len(files) == 29
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, files))

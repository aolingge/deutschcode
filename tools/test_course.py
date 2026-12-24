from pathlib import Path
import nbformat, re
from urllib.parse import unquote
root=Path(__file__).resolve().parents[1]
guides=list((root/'Course').glob('*.ipynb'))
assert len(guides)==30
targets=set()
for f in [root/'START.ipynb',*guides]:
    doc=nbformat.read(f,4)
    nbformat.validate(doc)
    for c in doc.cells:
        if c.cell_type!='markdown': continue
        for u in re.findall(r"""(?:\]\(|(?:src|href)=["'])([^"'\s)]+)""",c.source):
            if ':' in u or u.startswith('#'): continue
            path=(f.parent/unquote(u.split('#')[0])).resolve()
            assert path.is_relative_to(root) and path.exists(),(f,path)
            targets.add(path)
assert all(f in targets for f in guides)
orig=root/'01-AI-For-Beginners'
books=[p for p in (orig/'lessons').rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts]
assert len(books)==59
for p in books:
    assert root/'Experiments'/p.relative_to(orig) in targets,p
print('OK',len(targets),'local targets, 29 lessons, 59 workbooks')

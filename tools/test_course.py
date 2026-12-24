"""检查讲义之间的链接、微软原版副本数量，以及每课的可运行结构和作答区。

这个脚本只读文件、不执行 Notebook，因此几秒内就能检查“骨架”是否完整：

1. 30 个课程相关 Notebook（1 个课程地图 + 29 课）的 JSON 结构是否合法；
2. Markdown 里指向本地文件的链接是否真的存在，并且不会跳出项目目录；
3. 29 本课程都从课程地图或首页被链接到，59 份微软原版实验副本也都被链接到；
4. 每课都选择 Python 3 内核，至少有两个 example 代码格、有 exercise 格，
   并且包含“我的作答与复习”区。

它不检查注释覆盖率和代码安全，那两项分别由 ``check_comments.py`` 与
``run_course.py`` 负责。全部通过时末尾打印 OK。
"""
from pathlib import Path
import nbformat, re
from urllib.parse import unquote
# 从 tools/ 回到项目根目录，后面统一用绝对路径拼出 START、Course、Experiments。
root=Path(__file__).resolve().parents[1]
# Course 下应有 29 份编号讲义和 1 份 INDEX.ipynb，共 30 个。
guides=list((root/'Course').glob('*.ipynb'))
assert len(guides)==30
# targets 记录首页和课程地图实际链接到的全部本地文件，最后用来检查覆盖情况。
targets=set()
# 首页也要检查，所以把它和 30 份课程一起遍历。
for f in [root/'START.ipynb',*guides]:
    # 先读成 Notebook 对象，validate 会核对 JSON 模式和各字段类型。
    doc=nbformat.read(f,4)
    nbformat.validate(doc)
    for c in doc.cells:
        # 文件链接只可能写在 Markdown 格；代码格和输出不参与链接检查。
        if c.cell_type!='markdown': continue
        # 同时匹配 Markdown 的 [文字](地址) 和 HTML 的 src="地址" / href='地址'。
        for u in re.findall(r"""(?:\]\(|(?:src|href)=["'])([^"'\s)]+)""",c.source):
            # 带冒号的（http:、mailto: 等）是外部地址；# 开头的是页内锚点，都跳过。
            if ':' in u or u.startswith('#'): continue
            # 去掉 #锚点、把 %20 之类的 URL 编码还原，再相对于当前 Notebook 解析。
            path=(f.parent/unquote(u.split('#')[0])).resolve()
            # 个人进度文件是首次启动时从模板生成的，不随公开仓库分发；
            # 全新克隆尚未启动时允许它的链接暂时落空，其余链接仍必须存在。
            personal_progress=(root/'Progress'/'学习进度.md').resolve()
            if path==personal_progress and not path.exists() and (root/'Progress'/'学习进度模板.md').exists():
                continue
            # 微软上游原库体积较大、默认不随公开仓库分发；未单独克隆时跳过指向它的链接，
            # 克隆后再运行本脚本会照常逐条检查这些链接。
            upstream=(root/'01-AI-For-Beginners').resolve()
            if not upstream.exists() and path.is_relative_to(upstream):
                continue
            # 必须指向项目内部且确实存在的文件，防止失效链接或指向仓库外的本机路径。
            assert path.is_relative_to(root) and path.exists(),(f,path)
            targets.add(path)
# 每份课程、地图和首页都至少要被链接到一次（通常由 INDEX 和相邻课导航提供）。
assert all(f in targets for f in guides)
# 微软原版仓库和 Experiments 的工作副本一一对应。
orig=root/'01-AI-For-Beginners'
# 排除 .ipynb_checkpoints，避免把 Jupyter 自动保存的检查点当成原版实验。
workbooks=[p for p in (root/'Experiments'/'lessons').rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts]
assert len(workbooks)==59
if orig.exists():
    books=[p for p in (orig/'lessons').rglob('*.ipynb') if '.ipynb_checkpoints' not in p.parts]
    # 原版正好 59 份；少一份可能表示复制不完整，多一份可能是误放了临时文件。
    assert len(books)==59
    for p in books:
        # 每份原版在 Experiments 下都要有同相对路径的副本，且被课程里的链接指向。
        assert root/'Experiments'/p.relative_to(orig) in targets,p
else:
    # 公开仓库默认不带 1.9 GB 的微软上游原库；此时仍核对 59 份实验副本本身。
    print('Hinweis: 01-AI-For-Beginners 未克隆，跳过上游双向映射；仍检查 59 份 Experiments 副本。')
print('OK',len(targets),'local targets, 29 lessons, 59 workbooks')
# 逐个检查 29 份编号讲义的运行结构和作答区；INDEX 只是导航，不需要内核。
for f in guides:
    if f.stem == 'INDEX':
        continue
    doc = nbformat.read(f,4)
    # 有代码的课必须明确选择 python3 内核，避免学生打开后选到 No Kernel 或其他语言。
    assert doc.metadata.kernelspec.name == 'python3', f
    # 至少两个 example 代码格，而且它们必须都是 code 类型（不能误标在文字格上）。
    examples = [c for c in doc.cells if 'example' in c.metadata.get('tags', [])]
    assert len(examples) >= 2 and all(c.cell_type == 'code' for c in examples), f
    # 至少有一个 exercise 格供学生自己写代码。
    assert any('exercise' in c.metadata.get('tags', []) for c in doc.cells), f
    # 必须存在标题为“我的作答与复习”的作答区，学生才能写下预测和疑问。
    assert any('我的作答与复习' in c.source for c in doc.cells), f
print('OK: executable content and review sections in all 29 lessons')

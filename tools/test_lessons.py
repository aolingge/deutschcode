# 执行 START、讲解型讲义、练习和感知机原版实验等 Notebook，确认它们都能真的跑完。
# 与 run_course.py 不同，这里执行的是整份 Notebook 的全部代码格（包括空白练习格），
# 并且只用于本地讲义的手工验收；输出只在内存里，不写回文件。
from pathlib import Path
import nbformat, sys
from nbclient import NotebookClient
# 从 tools/ 回到项目根目录，后面用 root.glob 解析参数里的通配符。
root=Path(__file__).resolve().parents[1]
# 没传参数时混用通配符：首页、Teaching/Exercises 下的全部 Notebook、
# 以及各课 lab 里的 Perceptron 实验副本；传了参数就只跑指定的模式。
for arg in sys.argv[1:] or ['START.ipynb','Teaching/*.ipynb','Exercises/*.ipynb','Experiments/lessons/*/*/Perceptron.ipynb']:
    # 注意 glob 可能匹配不到；至少应有一个文件，否则说明路径写错或文件被移走。
    paths=list(root.glob(arg))
    assert paths, arg
    for p in paths:
        # 先读成 v4 Notebook 并检查结构，再为它启动独立内核按顺序执行所有代码格。
        n=nbformat.read(p,4)
        nbformat.validate(n)
        # timeout=240 秒，适合包含训练/绘图的小 Notebook；工作目录为文件所在目录。
        NotebookClient(n,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(p.parent)}}).execute()
        # 统计代码格和输出里的 PNG 图数量，打印文件名和 OK；任何格抛异常都会中止并报错。
        cells=[c for c in n.cells if c.cell_type=='code']
        print(p.name,len(cells),'code cells OK',sum('image/png' in o.get('data',{}) for c in cells for o in c.outputs),'PNG',flush=True)
        # 再打印每个 stdout 输出的前 120 个字符，并去掉首尾空白，方便一眼看出打印结果。
        for c in cells:
            for o in c.outputs:
                if o.get('name')=='stdout': print(o.text[:120].strip())

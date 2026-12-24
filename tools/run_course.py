"""自动运行课程里的示例代码，但绝不把运行结果写回讲义。

用途：改完讲义或注释后，用干净内核实际跑一遍每课的 ``example`` 代码格，
确认没有语法错误、缺少依赖或运行时报错，并统计生成了多少张图。

为什么只跑 ``example``：每课的 ``exercise`` 格里可能有学生的作答和自己写的代码，
它们本来就要由学生动手运行；自动验证不应替学生执行，也不应因空白练习格而失败。
为什么不用 ``nbclient`` 的保存功能：执行在内存中的 Notebook 副本上完成，
这里没有调用写文件，所以原始讲义里的代码、答案、输出和运行编号都保持原样。

用法（在项目根目录、已激活 ``.venv`` 时）::

    .venv/Scripts/python.exe tools/run_course.py        # 依次跑全部 29 课
    .venv/Scripts/python.exe tools/run_course.py 01 05  # 只跑第 01、05 课
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, sys
import nbformat
from nbclient import NotebookClient

# parents[1] 从 tools/ 回到项目根目录；下面所有相对路径都以这个根为基准。
root = Path(__file__).resolve().parents[1]
# 把当前解释器所在的目录放到 PATH 最前面，让 Jupyter 优先找到同一套 Python，
# 避免系统里另一个 Python 抢先提供内核，导致“明明装了包却导入失败”。
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
# 让 Jupyter 优先用当前虚拟环境里的内核配置，而不是全局用户目录里登记的旧内核。
os.environ['JUPYTER_PREFER_ENV_PATH'] = '1'
# 矩阵乘法等实验可能占用多个 CPU 线程，限成 1 个可以降低三课并行时的资源争抢。
os.environ['OMP_NUM_THREADS'] = '1'

def run(p):
    """在内存中执行一课的全部示例格；任一格报错都会抛出异常并让整体失败。"""
    # 读取为 nbformat v4 的内存对象；后面的筛选只改这个对象，不影响磁盘文件。
    doc = nbformat.read(p, 4)
    # 只留下 tags 里带 example 的代码格，绝不替学生执行 exercise 作答格。
    # 注意：这里直接替换 doc.cells，所以变量 cells 的长度就是实际执行的示例格数。
    doc.cells = [c for c in doc.cells if 'example' in c.metadata.get('tags', [])]
    # 每课至少要有两个可运行示例；数量太少通常说明生成脚本漏切了代码块。
    assert len(doc.cells) >= 2, p
    # 创建独立内核依次执行：timeout=120 秒防止某格卡死整个验证；
    # 工作目录设为这本讲义所在目录，这样相对路径的图片和数据才能按预期找到；
    # .execute() 只改内存里的 outputs，不会调用 nbformat.write 覆盖原文件。
    NotebookClient(doc, timeout=120, kernel_name='python3',
                   resources={'metadata': {'path': str(p.parent)}}).execute()
    # 统计所有示例格输出里带 PNG 图片的数量：每张图在输出里有一个 image/png 键。
    # 这只是验证时打印的诊断数字，不会被写回 Notebook。
    figures = sum('image/png' in o.get('data', {}) for c in doc.cells for o in c.outputs)
    # flush=True 让三线程并行时每课的完成行立刻出现在日志里，方便定位卡在哪一课。
    print(p.stem, len(doc.cells), figures, 'OK', flush=True)

if __name__ == '__main__':
    # 命令行传入的课程编号（如 01、23）写成对应的 Course/编号.ipynb。
    files = [root/'Course'/f'{key}.ipynb' for key in sys.argv[1:]]
    # 没传参数就默认跑全部课程，但排除只是导航目录的 INDEX。
    if not files:
        files = sorted(p for p in (root/'Course').glob('*.ipynb') if p.stem != 'INDEX')
        # 固定检查课程总数是 29；新增或删除课程时要同步确认这个数字。
        assert len(files) == 29
    # 最多同时跑 3 个内核：既缩短等待时间，又不至于把纯 CPU 环境拖得太慢。
    with ThreadPoolExecutor(max_workers=3) as pool:
        # list() 把 map 的惰性结果全部消费掉，任一课抛错都会在这里向上传播。
        list(pool.map(run, files))

# 学习代码中文注释规范

这份规范适用于 `E:\codemain\projects\deutschcode` 里的所有学习代码：29 课交互讲义（`Course/` 及其源文件 `tools/lessons/*.md`）、入门与练习 Notebook（`START.ipynb`、`Teaching/`、`Exercises/`、`Visualizations/`）、58 份微软实验副本（`Experiments/lessons/`，其中 `2-Symbolic/` 下有 3 份，共 58 份；另 1 份 `Diophantine.ipynb` 无代码格）以及实验目录中的 Python 辅助模块和测试。

**唯一目标：让第一次学人工智能的读者，只看代码和注释就能明白每一段在做什么、为什么这么做、数据发生了什么变化、哪里容易出错。** 不是机械地“每行加一句翻译”。

## 1. 注释写什么

每条中文注释尽量回答至少一个问题：

- **目的**：这段/这行为什么存在？在整个实验里承担什么角色？
- **做法**：这行调用了什么、参数是什么意思、为什么选这个参数或这个顺序？
- **数据**：变量是什么类型、形状/维度/单位是什么，经过这一步后变成什么？
- **直觉**：公式或算法为什么这样写。例如矩阵乘法为什么得到 `(N, N)`、梯度为什么要清零、softmax 前为什么要减去最大值。
- **易错点**：常见误解、边界条件、离线/在线差异、为什么这里要断言或取整。

风格要求（与已经完成的 `Course/01.ipynb` 保持一致）：

- 简体中文；专业术语第一次出现时可保留英文/德文原词，例如“词元（token）”“过拟合（overfitting）”。
- 一个代码格开头先用 1–2 条注释说明**整格目标**；关键行在行首或行尾补充解释；函数、类、循环、条件分支、张量变形、训练/推理步骤、断言都应有解释。
- 一个代码格如果有 10 行以上，通常不应只有两条泛泛的注释。**目标密度：Notebook 中文注释条数 / 非空代码行数 ≥ 50%（验收底线 40%）；Python 实验模块约 30%（验收底线 20%）；测试文件每个测试类/测试函数前说明“验证什么行为、为什么重要”，断言处的关键输入/边界值也要解释（底线 20%）。**
- 用自然、具体的语言，不要每条都写“设置变量”“调用函数”“打印结果”。短行可合并一组写一段块注释；不要把长注释硬塞成一行。
- 原有英文注释和 docstring 是上游内容：**docstring/字符串绝对不能改**；英文注释可以保留，并在旁边补中文说明，不要删掉有价值的信息。中文注释不要只写英文的直译，要补充原理。
- 不写与内容无关的套话、不写“这里我们……”，直接说清作用即可。

对比示例（同样的代码，后一种更符合要求）：

```python
# 弱：只说了“做了什么”
delta = p[None, :, :] - p[:, None, :]

# 好：说清形状、广播规则和物理意义
# p 形状是 (N, 2)。None 分别插入一维后变成 (1, N, 2) 和 (N, 1, 2)；
# 广播相减得到 (N, N, 2)：第 i 行第 j 列是“从个体 i 指向个体 j”的向量。
delta = p[None, :, :] - p[:, None, :]
```

## 2. 绝对不能改变的东西

**只能增加/修改中文注释和必要的空行；不得改动任何可执行代码。**

- 不能改变代码 token、缩进、行序、数值、变量名、字符串、f-string、正则、docstring、类型注解、导入、装饰器、`__main__` 入口、参数默认值、Jupyter 魔法命令或 shell 命令。
- 不能改变 Notebook 的单元格数量/顺序/类型、`metadata`、`outputs`、`execution_count`、Markdown 正文；不能执行 Notebook 把新输出写回去；不能新增或删除文件（临时脚本放系统临时目录，不要放进 `Experiments/`）。
- **魔法/非 Python 代码格**（含 `%matplotlib`、`!pip install`、`!`、`%%`、`@` 命令行等导致 `ast.parse` 失败、验收器按原文逐行比较的格）**只能加整行 # 注释，不能加行尾注释**，也不能改动魔法/命令行的任何字符。纯 Python 格可加行尾注释，但建议优先用行首整行注释，更好读、更安全。
- 三个反引号是 Markdown 围栏，不要写进 Notebook 的代码格；Markdown 讲义（`tools/lessons/*.md`）本轮任务不改（代码围栏必须与课程格保持同步变化，本轮只改 `Course/*.ipynb`——见各组任务说明）。
- 不得运行需要联网下载、安装、调用云端/付费模型、访问凭证的代码。微软实验只做静态注释和本仓库已有离线测试；不要为了让测试通过而改代码。

## 3. 编辑 Notebook 的安全方式

`tools/comment_edit.py` 提供最小工具：`load(path)`、`code_sources(doc)`（按顺序取代码格全文）、`set_code(doc, index, text)`（index 只数代码格，从 0 开始）、`save(path, doc)`（保留原缩进/换行格式，只改 source）。

参考脚本结构（放在 `%TEMP%` 下的个人临时目录，路径用绝对/项目相对均可）：

```python
import sys
from pathlib import Path
ROOT = Path(r"E:\codemain\projects\deutschcode")
sys.path.insert(0, str(ROOT / "tools"))
from comment_edit import load, save, code_sources, set_code

rel = "Experiments/lessons/2-Symbolic/Animals.ipynb"
p = ROOT / rel
doc = load(p)
srcs = code_sources(doc)        # 先完整打印/保存一份原始代码，逐格阅读后再写注释
assert len(srcs) == 8
new = list(srcs)                 # 复制一份原文本，逐格改好后统一 set_code
# 对每个代码格：new[i] = 改好的整段源码（只加中文注释和注释行）
for i, text in new.items():
    set_code(doc, i, text)
save(p, doc)
```

更省力的做法：直接读 JSON（或 `code_sources`），为每个代码格写新的完整文本，再一次性 `set_code` + `save`。不要用字符串全局替换去改注释（可能误改字符串/正则/docstring）；不要用自动翻译逐行硬贴（语义质量不够，容易破坏魔法格）。

改完立刻用项目验收器检查本人范围：

```powershell
cd E:\codemain\projects\deutschcode
.\.venv\Scripts\python.exe -X utf8 tools\check_comments.py --strict --paths <你负责的文件或目录...>
```

`--strict` 会把密度不足、函数/类附近缺中文注释也当失败。请反复修到本人范围**全部 PASS、0 errors、0 warnings**。若某条告警与魔法格/特殊结构有关，不要绕过或改验收器，先看清告警内容再把注释补到合适位置；确实像工具误报时在完成消息里给出文件、格号和原因，由主代理处理。

重复文件（`pytorchcv.py`×2、`tfcv.py`×2、`nlpdata.py`×6、`torchnlp.py`×4）内容必须保持一致：先注释好一份，再把注释后的文本同样应用到每一份（它们的代码在原版中逐字节相同，注释也保持一致最美观）。改完用哈希核对。

## 4. 每组的交付与回报

1. 在共享任务板用 `team_task_update` 认领（claim）分配给你的任务（先 `team_task_get` 取最新 revision）。
2. 按文件清单逐个阅读原代码、补写详细中文注释；建议先完成 1–2 个文件就运行检查，确认方法正确后再批量处理。
3. 全部写完后运行本人范围的 `check_comments.py --strict`，并把完整汇总行（文件数/失败数/警告数）记下来。
4. 再用一次简短脚本复核：Notebook 的 Markdown/输出/元数据未被改动（验收器已自动比对上游），Python 文件哈希分组与要求一致。
5. 汇报：完成文件数、代码格数/代码行数、中文注释条数、验收器汇总结果、任何未解决或不确定的点；在共享任务板把任务标为完成并给主代理发消息。
6. 不要触碰别人范围的文件、不要 git commit、不要改 README/AGENTS/tools（除非任务明确分给你）。

> 后续新增课程同样按本规范附详细中文注释，并在交付前运行 `check_comments.py`。

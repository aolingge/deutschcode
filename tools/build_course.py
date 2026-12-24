"""生成 29 课中文交互讲义和课程地图；只创建缺失文件，绝不覆盖已有学习文件。

工作分三部分：

1. 把微软原版仓库 ``01-AI-For-Beginners/lessons`` 里的实验复制到 ``Experiments``
   （只补缺失的副本，不覆盖已经在用的文件）。
2. 读取 ``tools/lessons/*.md`` 的 Markdown 和 ```python 围栏，拆成“文字格 + 代码格”，
   拼上导航、延伸阅读、我的作答与复习区，生成 ``Course/01.ipynb`` 到 ``Course/29.ipynb``。
3. 根据 ``tools/课程路线.txt`` 生成 ``Course/INDEX.ipynb`` 导航地图。

注意事项：
- 所有学习文件都“只建不改”：目标 Notebook 只要已存在就直接跳过，所以重新运行本脚本
  不会覆盖学生写下的答案、运行输出或手工修改。要更新已有课的内容，应先设计迁移方案
  或手动编辑并备份，而不是删掉讲义重跑。
- 改 ``tools/lessons/*.md`` 后重新运行本脚本，并不会自动同步到已经存在的 ``Course/*.ipynb``；
  同步旧讲义需要另外按章节更新，避免误伤学生作答。
- 每段围栏代码会变成一个独立代码格；以 ``y_new =`` 开头的练习围栏打上 exercise 标签，
  其余打上 example 标签。运行验证脚本只自动执行 example 格。
"""
from pathlib import Path
import json, os, re, shutil
import nbformat as nb
from urllib.parse import unquote,quote

# 从 tools/ 回到项目根目录；随后切换工作目录，让相对路径都相对项目根解析。
root = Path(__file__).resolve().parents[1]
os.chdir(root)
# repo 是微软原版教材的只读参考仓库；zh 是仓库里自带的简体中文译文目录。
repo = Path('01-AI-For-Beginners')
zh = repo/'translations/zh-CN'
# Experiments 是留给学生运行的原版实验副本；Course 是自编交互讲义的输出目录。
work = Path('Experiments')
guide = Path('Course')
guide.mkdir(exist_ok=True)
# 收集每课编号到相对目录的映射：例如 lessons/1-Intro/README.md 的父目录名以 1- 开头，
# 取第一个连字符前的部分作为编号（1 会变成 '1'，后面用 paths[k] 保持原样）。
paths = {p.parent.name.split('-')[0]:p.parent.relative_to(repo)
         for p in (repo/'lessons').glob('*/*/README.md')}
# 这几课的目录编号和课程编号并不一致，需要手工映射到正确的微软目录。
paths.update({'01':Path('lessons/1-Intro'),'02':Path('lessons/2-Symbolic'),
              '24':Path('lessons/7-Ethics'),'25':Path('lessons/X-Extras/X1-MultiModal'),
              '12a':Path('lessons/4-ComputerVision/X1-MAIVision')})
# 复制微软原版实验：遍历 lessons 下的文件，跳过目录和 Jupyter 自动检查点；
# 目标已存在就保留原文件，只给不存在的副本创建父目录并复制。
for p in (repo/'lessons').rglob('*'):
    if not p.is_file() or '.ipynb_checkpoints' in p.parts:
        continue
    dest=work/p.relative_to(repo)
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
# MNIST 数据不是放在 lessons 下，而是单独的 data/mnist.npz；同样只补缺失文件。
if not (work/'data/mnist.npz').exists():
    (work/'data').mkdir(exist_ok=True)
    shutil.copyfile(repo/'data/mnist.npz',work/'data/mnist.npz')

# 生成入口：各课共用同一个 save 函数，按 sections 组装新 Notebook，已存在则完全不碰。
def save(p, sections):
    """把生成好的 sections 写成一课 Notebook；目标已存在就原样跳过，返回 None。"""
    # 这就是“重新运行构建脚本不会覆盖学习文件”的关键保护：先检查、再写。
    if p.exists():
        return
    # 所有新格子先放进 cells 列表，最后一并组装成 Notebook，保证顺序和 id 规则一致。
    cells=[]
    # 内部小工具：创建 Markdown 格；strip 去掉首尾空行，id 用 section-序号 便于排查。
    def md(text):
        cells.append(nb.v4.new_markdown_cell(text.strip(), id=f'section-{len(cells)}'))
    # 内部小工具：创建代码格，metadata 的 tags 决定它是自动验证的 example
    # 还是留给学生的 exercise；id 用“标签-当前格数”保证同一本内唯一。
    def code(text,tag):
        cells.append(nb.v4.new_code_cell(text.strip(), id=f'{tag}-{len(cells)}',metadata={'tags':[tag]}))
    # 课程地图由独立的章节列表组成，每段就是一段 Markdown；它不需要内核。
    if p.stem=='INDEX':
        for section in sections:
            md(section)
        doc=nb.v4.new_notebook(cells=cells)
    # 普通课：sections 固定为 [header 导航/目标, exp 延伸阅读, body 正文, footer 收尾]。
    else:
        header, exp, body, footer=sections
        # 先放开头导航、课程目标和本课总提示；这一行告诉学生选 Python 3 并先预测再运行。
        md(header+'\n\n**边读边跑**　选择 Python 3 (ipykernel)，按 Shift + Enter 顺序运行。先预测再看输出。下面的小实验可以离线跑，课末有作答区和微软原课资料。')
        # 读取本课 Markdown 源文件；utf-8-sig 能兼容带 BOM 的 UTF-8 文件。
        source=(root/'tools/lessons'/f'{p.stem}.md').read_text(encoding='utf-8-sig')
        # 以“行首 ```python ... 行首 ```”为非贪婪分隔符切开源码：
        # parts 的偶数下标是 Markdown 文字，奇数下标是 python 代码块的内容。
        parts=re.split(r'^```python[ \t]*\n(.*?)^```[ \t]*$',source,flags=re.M|re.S)
        # 至少应包含：开头文字、一个代码块、结尾文字（共 5 段）；不足说明讲义源格式不对。
        assert len(parts)>=5, p
        # 奇数下标 i%2 是代码块：按首行是否为 y_new = 区分练习代码和示例代码；
        # 偶数下标是 Markdown 区域：先按二级标题 ## 切段，再让每个非空段单独成格，
        # 这样学生可以一小节一小节地往下运行，而不是面对一大段无法定位的长文字。
        for i,part in enumerate(parts):
            if i%2:
                code(part,'exercise' if part.lstrip().startswith('y_new =') else 'example')
            else:
                for section in re.split(r'(?m)(?=^## )',part):
                    if section.strip():
                        md(section)
        # 统一的作答区：先说明如何写字、如何保存和恢复排版，再给一块 Markdown 格填预测。
        md('## 我的作答与复习\n\n双击下一格写答案，Shift + Enter 恢复排版。下方代码格留给自己的实验。按 Ctrl + S 保存，重启内核后要从上往下重新运行。')
        md('**我的预测和理由**　\n\n**实际结果**　\n\n**需要再想想的地方**　')
        # 空白代码格标成 exercise，学生可以直接写代码；自动验证不会替学生执行它。
        code('# 在这里写自己的代码。需要更多单元格时，按 Esc 再按 B。','exercise')
        # 结尾依次是：目的/疑问提醒、微软延伸实验与作业、正文译文或说明、再次收尾。
        # 注：footer 在开头和结尾各出现一次，是刻意的首尾导航，方便长讲义滚到底后直接翻页。
        md(footer)
        md(exp)
        md(body)
        md(footer)
        # 指定 Python 3 内核，学生打开讲义后就能直接运行代码，无需再选 No Kernel。
        doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3 (ipykernel)'}})
    # 写盘前先用 nbformat 校验 JSON 结构与字段类型，防止生成损坏的 Notebook。
    nb.validate(doc)
    # 只有校验通过才会真正写文件；目标已存在的情况已经在函数开头返回。
    nb.write(doc,p)

def link(label,p):
    """生成从 Course/ 指向项目内文件 p 的相对 Markdown 链接，并确认目标存在。"""
    # assert 在生成阶段就暴露“链接指向不存在文件”的问题，避免学生点到死链。
    assert p.exists(),p
    # os.path.relpath 计算相对路径，as_posix 把 Windows 反斜杠换成 URL 用的 /。
    return f'[{label}]({Path(os.path.relpath(p,guide)).as_posix()})'

def reading(p):
    """把微软中文译文里的图片、附件和 Notebook 链接改写成 Course 下可用的相对路径。"""
    # 译文原来位于 01-AI-For-Beginners/translations/zh-CN/...，直接搬进 Course 后相对
    # 链接会失效；这里按原始位置解析出真实文件，再换算成相对于 Course 的路径。
    # Rebase local images and references for Jupyter's Markdown renderer.
    def replace(m):
        # 正则捕获组：m[1] 是链接前缀（如 ]( 或 src="），m[2] 是地址本身。
        url=m[2]
        # 页内锚点、绝对路径、带协议的网址都保持原样，不参与本地文件重定位。
        if url.startswith(('#','/')) or ':' in url:
            return m[0]
        # 本地地址可能带 #锚点或 URL 编码（空格写作 %20 等），先拆出文件名再还原。
        name=unquote(url.split('#')[0])
        # 微软仓库里有改过名的 Notebook，链接仍写着旧名；补一条映射纠正。
        if name=='ObjectDetection-TF.ipynb':
            name='ObjectDetection.ipynb'
        # 以图片所在目录为基准解析相对路径；resolve() 统一成绝对路径便于判断范围。
        dest=(p.parent/name).resolve()
        # DALL·E 图片文件名在仓库里可能被截断或用不同变体，找不到就按前 26 个字符找 WebP。
        if dest.name.startswith('DALL·E ') and not dest.exists():
            dest=next(dest.parent.glob(dest.name[:26]+'*.webp'))
        # 如果指向中文译文目录里的另一本 Notebook，就改指向 Experiments 下的可运行副本，
        # 这样点开能看到实际代码，而不是只读的翻译文件。
        if dest.suffix=='.ipynb' and dest.is_relative_to(zh.resolve()):
            candidate=work/dest.relative_to(zh.resolve())
            if candidate.exists():
                dest=candidate.resolve()
        # 只有解析结果在项目内且确实存在才改写；否则保留原地址，避免伪造不存在的路径。
        if not dest.is_relative_to(root) or not dest.exists():
            return m[0]
        # 重新计算相对于 Course/ 的 URL 路径并做 URL 编码；保留原地址中的 #锚点部分。
        return m[1]+quote(Path(os.path.relpath(dest,guide)).as_posix())+url[len(url.split('#')[0]):]
    # 一次匹配 Markdown 的 ](地址) 以及 HTML 的 src=、href= 三类本地引用并逐条替换。
    return re.sub(r"""(\]\(|(?:src|href)=["'])([^"'\s)]+)""",replace,p.read_text(encoding='utf-8-sig'))

# 对部分微软实验给出的中文导读提示：这些实验可能依赖外部环境或云端服务，
# 用一句话告诉学生先看什么，避免直接被下载、安装或付费步骤卡住。
notes={
'IntroPyTorchLightning':'把普通训练循环与 LightningModule 对照，定位 training_step 和优化器配置。',
'ObjectDetectionPyTorch':'先看输入图的尺寸，再看 boxes、labels 和 scores 如何一一对应。',
'Embeddings-Gensim':'从分词后的句子训练词向量，观察 most_similar 返回的邻近词。',
'NER-PyTorch':'按顺序对照原词、子词和标签编号，留意哪些位置被忽略。',
'CartPole-DQN-PyTorch':'从经验回放中取一批转移样本，区分动作价值估计和目标值。',
'MAIImageFoundry':'云端付费实验。先读配置和输入输出，跳过实际请求也能继续主课。',
'X2-FoundryLocal':'需单独准备本地模型。先找到启动服务、加载模型和发出推理请求的步骤。'}
# 当一课有多个微软实验时，优先把哪个放在最前面（值为文件名主干）：
# 例如第 2 课先看 Animals，第 8 课先看迁移学习；未列出的课按默认排序规则选。
first={2:'Animals',5:'IntroPyTorch',8:'TransferLearningPyTorch',10:'GANPyTorch',
       11:'ObjectDetectionPyTorch',15:'CBoW-PyTorch',21:'Genetic',22:'CartPole-RL-PyTorch'}
# 课程路线文件每行是“编号 标题|先看什么|学完试一试”，用竖线分成三列。
rows=Path('tools/课程路线.txt').read_text(encoding='utf8').splitlines()
# 每行第一列里“编号 标题”以空格分开，编号列表后面用于生成上一课/下一课导航。
ids=[s.split()[0] for s in rows]
# 课程地图的开头说明：从 01 开始、回首页、看进度，并解释地图可不选内核、具体课要选 Python 3。
index=['# 微软 AI 课程　/　学习地图\n\n**[从第 01 课开始](01.ipynb)**　·　[返回首页](../START.ipynb)　·　[学习记录](../Progress/学习进度.md)\n\n29 课都可以在讲义里直接运行。地图本身可选 No Kernel，进入具体课程选 Python 3。每课先读一段、运行一格，再集中做题。想复习某一节，用左侧目录跳转。\n\n“原版”指另附的微软实验副本，可能需要联网或其他资源。选修 12a、X3 的本地示例不收费，实际云端操作可能产生费用。']
# 课程地图的分组标题：只在指定编号出现前插入一次，把 29 课分成六大主题方便查找。
groups={'01':'基础与推理','03':'神经网络','06':'计算机视觉','13':'自然语言处理','21':'算法、智能体与伦理','25':'选修 · 多模态与模型服务'}
# 逐行生成课程地图条目和每课的导航、实验链接列表。
for i,row in enumerate(rows):
    # 拆三列：title 含编号和标题，goal 是学习目标，task 是学完后的自测任务。
    title,goal,task=row.split('|')
    # 把标题拆成“课程编号”和“课程名称”，例如 “01 人工智能导论” → “01”、“人工智能导论”。
    k,name=title.split(' ',1)
    # 找到该课在微软原版仓库的目录，后续据此定位 README、中文译文和实验 Notebook。
    d=paths[k]
    src=repo/d
    # 原版目录下必须有 README.md，否则说明课程路线里的编号或映射写错了。
    assert (src/'README.md').exists(),src
    # 中文译文不一定存在：存在就附上译文，否则在课程地图标注“附英文原文”。
    cn=zh/d/'README.md'
    # 列出该课目录（含子目录 lab）里的全部微软实验 Notebook，作为延伸阅读素材。
    books=list(src.rglob('*.ipynb'))
    # 选修课编号可能是 12a/X3 这类非纯数字，转不成 int 时用 0，取不到首选就按默认排序。
    pref=first.get(int(k) if k.isdecimal() else 0)
    # 排序目标：实验 lab 优先；首选的先做实验最前；PyTorch 版本优先；最后按文件名字典序。
    books.sort(key=lambda p:('lab' in p.parts,p.stem!=pref,'pytorch' not in p.stem.lower(),p.name))
    # 遇到新的主题分组编号，就在课程地图里插入一个二级标题。
    if k in groups:
        index.append('## '+groups[k])
    # 地图条目摘要：是否含本地实验、原版数量，以及中文译文/原文和是否涉及云端可选操作。
    kind='含本地实验' + (f' · 原版 {len(books)} 份' if books else '')
    index[-1]+=f'\n\n**[{k}　{name}]({k}.ipynb)**　{kind}　·　'+('附中文译文' if cn.exists() else '附英文原文')+'　'+(' · 云端可选' if k in ('12a','X3') else '')
    # 每课顶部的三到五项导航：课程地图、进度，以及上一课/下一课（首尾课自动省略一端）。
    nav=['[课程地图](INDEX.ipynb)','[进度](../Progress/学习进度.md)']
    if i: nav.append(f'[上一课]({ids[i-1]}.ipynb)')
    if i+1<len(ids): nav.append(f'[下一课]({ids[i+1]}.ipynb)')
    # 课程头部：导航、一级标题、先看什么、学完试一试，全部来自课程路线文件。
    header='　·　'.join(nav)+f'\n\n# {title}\n\n**先看什么**　{goal}\n\n**学完试一试**　{task}'
    # 第 03 课额外给感知机学习三件套入口：中文入门、可拖动分类线、独立练习。
    if k=='03':
        header+='\n\n[中文入门](../Teaching/01-感知机.ipynb) → [拖动分类线](../Visualizations/分类边界.ipynb) → [独立练习](../Exercises/01-感知机练习.ipynb)'
    # 延伸阅读区的说明：有原版实验时解释如何运行副本，没有时说明上方是自编补充实验。
    exp='## 延伸阅读 · 微软实验与作业\n\n'
    if books:
        exp+='如需完整原课实验，点运行副本，按 Shift + Enter 逐格跑，Ctrl + S 保存。中文对照只用于阅读。涉及下载、安装或云端调用时先看说明。'
    else:
        exp+='微软本节未提供独立 Notebook。上方为本地补充实验。'
    # 逐个实验列出“运行副本”和“中文对照/英文说明”两个入口，并按位置标成先做/拓展/动手练习。
    for j,p in enumerate(books):
        # rel 是相对微软原版仓库的路径，Experiments 和 translations/zh-CN 都按它拼出。
        rel=p.relative_to(repo)
        z=zh/rel
        # lab 子目录是实验要求配套的 Notebook，标为“动手练习”；其余第一个标“先做”，后面标“拓展”。
        label='动手练习' if 'lab' in p.parts else ('先做' if not j else '拓展')
        exp+='\n\n- **'+label+'**　'+link('运行副本 · '+p.stem,work/rel)
        # 有中文译文就给中文对照链接；没有就附英文说明并提示用上面的导读 notes。
        exp+='　'+(link('中文对照',z) if z.exists() else '英文代码与说明。'+notes[p.stem])
    # 如果该课还有实验要求或课后作业 Markdown，也给出中文版优先的链接。
    for f,label in [('lab/README.md','实验要求'),('assignment.md','课后作业')]:
        if (src/f).exists():
            doc=zh/d/f
            exp+='\n\n'+(link(label+'（中文）',doc) if doc.exists() else link(label+'（英文）',src/f))
    # 正文部分：先给英文原版 README 链接；有中文译文就把译文重新定位后嵌入，否则说明是自编内容。
    body='## 讲义　'+link('英文原文',src/'README.md')
    if cn.exists():
        body+='\n\n以下为微软仓库中的简体中文译文。文内实验链接供参考，实际运行请用上方副本。\n\n'+reading(cn)
    else:
        body+='\n\n上方为自编中文讲义。微软暂未提供对应中文译文，英文原文含环境要求。'
    # 组装本课四个部分并写盘；save 会检查目标是否存在，已存在则完整保留学生版本。
    save(guide/(k+'.ipynb'),[header,exp,body,'**收尾**　记下预测、结果和一个疑问。\n\n'+'　·　'.join(nav)])
# 最后生成课程地图；同样只在不存在时创建，已有地图（含学习标记）不会被覆盖。
save(guide/'INDEX.ipynb',index)

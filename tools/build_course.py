"""Build the Chinese guide once. Never replace existing study files."""
from pathlib import Path
import json, os, re, shutil
import nbformat as nb
from urllib.parse import unquote,quote

root = Path(__file__).resolve().parents[1]
os.chdir(root)
repo = Path('01-AI-For-Beginners')
zh = repo/'translations/zh-CN'
work = Path('Experiments')
guide = Path('Course')
guide.mkdir(exist_ok=True)
paths = {p.parent.name.split('-')[0]:p.parent.relative_to(repo)
         for p in (repo/'lessons').glob('*/*/README.md')}
paths.update({'01':Path('lessons/1-Intro'),'02':Path('lessons/2-Symbolic'),
              '24':Path('lessons/7-Ethics'),'25':Path('lessons/X-Extras/X1-MultiModal'),
              '12a':Path('lessons/4-ComputerVision/X1-MAIVision')})
for p in (repo/'lessons').rglob('*'):
    if not p.is_file() or '.ipynb_checkpoints' in p.parts:
        continue
    dest=work/p.relative_to(repo)
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
if not (work/'data/mnist.npz').exists():
    (work/'data').mkdir(exist_ok=True)
    shutil.copyfile(repo/'data/mnist.npz',work/'data/mnist.npz')

def save(p, sections):
    if p.exists():
        return
    cells=[]
    def md(text):
        cells.append(nb.v4.new_markdown_cell(text.strip(), id=f'section-{len(cells)}'))
    def code(text,tag):
        cells.append(nb.v4.new_code_cell(text.strip(), id=f'{tag}-{len(cells)}',metadata={'tags':[tag]}))
    if p.stem=='INDEX':
        for section in sections:
            md(section)
        doc=nb.v4.new_notebook(cells=cells)
    else:
        header, exp, body, footer=sections
        md(header+'\n\n**边读边跑**　选择 Python 3 (ipykernel)，按 Shift + Enter 顺序运行。先预测再看输出。下面的小实验可以离线跑，课末有作答区和微软原课资料。')
        source=(root/'tools/lessons'/f'{p.stem}.md').read_text(encoding='utf-8-sig')
        parts=re.split(r'^```python[ \t]*\n(.*?)^```[ \t]*$',source,flags=re.M|re.S)
        assert len(parts)>=5, p
        for i,part in enumerate(parts):
            if i%2:
                code(part,'exercise' if part.lstrip().startswith('y_new =') else 'example')
            else:
                for section in re.split(r'(?m)(?=^## )',part):
                    if section.strip():
                        md(section)
        md('## 我的作答与复习\n\n双击下一格写答案，Shift + Enter 恢复排版。下方代码格留给自己的实验。按 Ctrl + S 保存，重启内核后要从上往下重新运行。')
        md('**我的预测和理由**　\n\n**实际结果**　\n\n**需要再想想的地方**　')
        code('# 在这里写自己的代码。需要更多单元格时，按 Esc 再按 B。','exercise')
        md(footer)
        md(exp)
        md(body)
        md(footer)
        doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3 (ipykernel)'}})
    nb.validate(doc)
    nb.write(doc,p)

def link(label,p):
    assert p.exists(),p
    return f'[{label}]({Path(os.path.relpath(p,guide)).as_posix()})'

def reading(p):
    # Rebase local images and references for Jupyter's Markdown renderer.
    def replace(m):
        url=m[2]
        if url.startswith(('#','/')) or ':' in url:
            return m[0]
        name=unquote(url.split('#')[0])
        if name=='ObjectDetection-TF.ipynb':
            name='ObjectDetection.ipynb'
        dest=(p.parent/name).resolve()
        if dest.name.startswith('DALL·E ') and not dest.exists():
            dest=next(dest.parent.glob(dest.name[:26]+'*.webp'))
        if dest.suffix=='.ipynb' and dest.is_relative_to(zh.resolve()):
            candidate=work/dest.relative_to(zh.resolve())
            if candidate.exists():
                dest=candidate.resolve()
        if not dest.is_relative_to(root) or not dest.exists():
            return m[0]
        return m[1]+quote(Path(os.path.relpath(dest,guide)).as_posix())+url[len(url.split('#')[0]):]
    return re.sub(r"""(\]\(|(?:src|href)=["'])([^"'\s)]+)""",replace,p.read_text(encoding='utf-8-sig'))

notes={
'IntroPyTorchLightning':'把普通训练循环与 LightningModule 对照，定位 training_step 和优化器配置。',
'ObjectDetectionPyTorch':'先看输入图的尺寸，再看 boxes、labels 和 scores 如何一一对应。',
'Embeddings-Gensim':'从分词后的句子训练词向量，观察 most_similar 返回的邻近词。',
'NER-PyTorch':'按顺序对照原词、子词和标签编号，留意哪些位置被忽略。',
'CartPole-DQN-PyTorch':'从经验回放中取一批转移样本，区分动作价值估计和目标值。',
'MAIImageFoundry':'云端付费实验。先读配置和输入输出，跳过实际请求也能继续主课。',
'X2-FoundryLocal':'需单独准备本地模型。先找到启动服务、加载模型和发出推理请求的步骤。'}
first={2:'Animals',5:'IntroPyTorch',8:'TransferLearningPyTorch',10:'GANPyTorch',
       11:'ObjectDetectionPyTorch',15:'CBoW-PyTorch',21:'Genetic',22:'CartPole-RL-PyTorch'}
rows=Path('tools/课程路线.txt').read_text(encoding='utf8').splitlines()
ids=[s.split()[0] for s in rows]
index=['# 微软 AI 课程　/　学习地图\n\n**[从第 01 课开始](01.ipynb)**　·　[返回首页](../START.ipynb)　·　[学习记录](../Progress/学习进度.md)\n\n29 课都可以在讲义里直接运行。地图本身可选 No Kernel，进入具体课程选 Python 3。每课先读一段、运行一格，再集中做题。想复习某一节，用左侧目录跳转。\n\n“原版”指另附的微软实验副本，可能需要联网或其他资源。选修 12a、X3 的本地示例不收费，实际云端操作可能产生费用。']
groups={'01':'基础与推理','03':'神经网络','06':'计算机视觉','13':'自然语言处理','21':'算法、智能体与伦理','25':'选修 · 多模态与模型服务'}
for i,row in enumerate(rows):
    title,goal,task=row.split('|')
    k,name=title.split(' ',1)
    d=paths[k]
    src=repo/d
    assert (src/'README.md').exists(),src
    cn=zh/d/'README.md'
    books=list(src.rglob('*.ipynb'))
    pref=first.get(int(k) if k.isdecimal() else 0)
    books.sort(key=lambda p:('lab' in p.parts,p.stem!=pref,'pytorch' not in p.stem.lower(),p.name))
    if k in groups:
        index.append('## '+groups[k])
    kind='含本地实验' + (f' · 原版 {len(books)} 份' if books else '')
    index[-1]+=f'\n\n**[{k}　{name}]({k}.ipynb)**　{kind}　·　'+('附中文译文' if cn.exists() else '附英文原文')+'　'+(' · 云端可选' if k in ('12a','X3') else '')
    nav=['[课程地图](INDEX.ipynb)','[进度](../Progress/学习进度.md)']
    if i: nav.append(f'[上一课]({ids[i-1]}.ipynb)')
    if i+1<len(ids): nav.append(f'[下一课]({ids[i+1]}.ipynb)')
    header='　·　'.join(nav)+f'\n\n# {title}\n\n**先看什么**　{goal}\n\n**学完试一试**　{task}'
    if k=='03':
        header+='\n\n[中文入门](../Teaching/01-感知机.ipynb) → [拖动分类线](../Visualizations/分类边界.ipynb) → [独立练习](../Exercises/01-感知机练习.ipynb)'
    exp='## 延伸阅读 · 微软实验与作业\n\n'
    if books:
        exp+='如需完整原课实验，点运行副本，按 Shift + Enter 逐格跑，Ctrl + S 保存。中文对照只用于阅读。涉及下载、安装或云端调用时先看说明。'
    else:
        exp+='微软本节未提供独立 Notebook。上方为本地补充实验。'
    for j,p in enumerate(books):
        rel=p.relative_to(repo)
        z=zh/rel
        label='动手练习' if 'lab' in p.parts else ('先做' if not j else '拓展')
        exp+='\n\n- **'+label+'**　'+link('运行副本 · '+p.stem,work/rel)
        exp+='　'+(link('中文对照',z) if z.exists() else '英文代码与说明。'+notes[p.stem])
    for f,label in [('lab/README.md','实验要求'),('assignment.md','课后作业')]:
        if (src/f).exists():
            doc=zh/d/f
            exp+='\n\n'+(link(label+'（中文）',doc) if doc.exists() else link(label+'（英文）',src/f))
    body='## 讲义　'+link('英文原文',src/'README.md')
    if cn.exists():
        body+='\n\n以下为微软仓库中的简体中文译文。文内实验链接供参考，实际运行请用上方副本。\n\n'+reading(cn)
    else:
        body+='\n\n上方为自编中文讲义。微软暂未提供对应中文译文，英文原文含环境要求。'
    save(guide/(k+'.ipynb'),[header,exp,body,'**收尾**　记下预测、结果和一个疑问。\n\n'+'　·　'.join(nav)])
save(guide/'INDEX.ipynb',index)

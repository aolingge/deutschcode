# 深度学习实验室使用手册

## 每次怎么开始

1. 按 Win + E，在地址栏粘贴 E:\codemain\projects\deutschcode 并回车。双击「开始学习.cmd」。保留弹出的窗口，浏览器打开的是本机 JupyterLab。无需先启动 Anaconda、Colab 或另开终端。
2. 如果上次的标签页还在，点左侧文件夹图标，回到根目录，双击 [START.ipynb](START.ipynb)。课程地图和讲义弹出内核选择框时点 No Kernel（无内核），首页和运行副本选 Python 3 (ipykernel)。内核就是实际执行代码、保存变量的 Python 进程。
3. 单击代码格，Shift + Enter 运行并前进，Ctrl + Enter 原地重跑。星号表示忙碌，数字是执行顺序。双击文字格可编辑，Shift + Enter 恢复排版。Ctrl + S 保存文件。保存不会保留内存里的变量。
4. 一次只改一个数。例如把首页的第二个权重从 −0.5 改成 −1，先猜总分再运行。要恢复原来的实验，就改回并重跑。运行顺序乱了，用「内核 → 重启内核并运行所有单元格」。只运行自己了解的代码。
5. 下课前把自己的解释写进 [学习进度](Progress/学习进度.md)，保存后用「文件 → 关闭并停止服务器」并确认。也可以在启动窗口按 Ctrl+C，按提示确认退出。

## 本地、GitHub 和 Colab 怎么选

GitHub 适合查原文和新版代码，网页预览中的输出可能是作者保存的。Colab 把代码送到远程运行时，适合需要更多算力的实验，文件和依赖要另外准备。本地 Jupyter 的网页是操作界面，执行代码的是本机 .venv。保存到 Experiments 的修改不会自动同步到 GitHub 或 Colab。

## 怎么按课学习

打开 [课程地图](Course/INDEX.ipynb)。01–24 为主线，25 和最后四项为选修。零基础从 [01](Course/01.ipynb) 开始，感知机从 [03](Course/03.ipynb) 继续。中文讲义来自仓库自动翻译，术语或实验步骤可能和英文原版有差异。四项无译文的选修只有中文导读。测验是外部网页，可能为英文。

1. 读每课的「先看什么」和「学完试一试」，带着问题看下方讲义。
2. 回到「实验与作业」，点「先做」旁的运行副本。PyTorch 与 TensorFlow 先选一条。纯阅读课直接完成思考题。中文对照用于理解说明，实际操作以副本代码为准。
3. 每次只运行一格。先猜输出，再按 Shift + Enter，观察形状、数值或图像。遇到下载、安装包、云服务或密钥先读说明，不要盲目全部运行。
4. 单独完成任务，在 Progress/学习进度.md 写下「原来以为／实际看到／我能解释／下次继续」。保存后点下一课。进度由你或 Codex 根据真实作答更新，打开页面不会自动标记学会。
5. 可以说「读第 03 课运行副本，先带我看生成 X、Y 的那一格，等我回答再继续」。有报错时先保存，再说明课号和报错位置。

运行副本在 Experiments/lessons，保留上游目录关系。课程地图和副本可用 .venv/Scripts/python.exe tools/build_course.py 补齐缺失文件，已存在的文件不会被覆盖。先将微软仓库放在 01-AI-For-Beginners，版本见下方。下载的原库、副本和本地笔记不计入导航工具的 Git 提交。

## 先学什么

| 顺序 | 打开什么 | 做到哪一步可以继续 |
|---|---|---|
| 第一次 | [感知机中文课](Teaching/01-感知机.ipynb) → [练习](Exercises/01-感知机练习.ipynb) | 能手算得分，解释分错时每个权重为何改变 |
| 第二次 | [原版实验副本](Experiments/lessons/3-NeuralNetworks/03-Perceptron/Perceptron.ipynb) 的前半段 | 找到 50 个样本如何分成 40 个训练、10 个测试，拖动滑块看分类线 |
| 第三次 | 同一个实验的 MNIST 和 PCA 部分 | 比较 1 与 0、2 与 5 的分类结果，区分训练数据和测试数据 |
| 第四次 | [神经网络章节](01-AI-For-Beginners/lessons/3-NeuralNetworks) 的下一课 | 画出单层模型为何无法分开 XOR，再尝试隐藏层 |
| 后续 | [课程总目录](01-AI-For-Beginners/translations/zh-CN/README.md) | 依次做图像分类、文本表示、注意力与 Transformer，再做小项目 |

数学遇到哪里补哪里。先学点积和直线，再学矩阵维度、导数和链式法则。每课用 5 分钟回忆、15 分钟运行、10 分钟独立改代码、5 分钟讲给自己听。隔天不看答案重做一小题。

## 东西放在哪里

- 01-AI-For-Beginners 是微软上游仓库。保留原版，改代码用 Experiments。副本需要数据时留意相对路径，直接拖到桌面会找不到 MNIST。
- Teaching 放讲义，Exercises 放你的作答，Visualizations 放图，Notes 放推导和错题，Progress 放下次起点。
- 02-Mathematics 到 08-Projects 是预留的个人目录，分别用于数学、机器学习、深度学习、Transformer、大模型、论文和项目。现有微软教材集中在 01。
- .venv 是独立运行环境。不要把笔记放在这里。备份时优先复制练习、笔记、实验和进度。其他课程的模型、外部数据和云端服务可能需要另行下载或授权。

## 怎样用 VS Code 和 Codex

VS Code 中「文件 → 打开文件夹」选整个 deutschcode。打开 .ipynb 后点右上角「选择内核 → Python 环境」，选本目录 .venv\Scripts\python.exe。打开 .py 用右上角运行。终端可直接输入：

    .\.venv\Scripts\python.exe tools\check.py

Codex 在同一文件夹下可直接读文件。先保存，然后任选一句：

- 继续学习深度学习，先读 Progress/学习进度.md，从下一道未完成的题开始。
- 带我看微软感知机副本生成数据的那一格。先解释 X 和 Y 的形状，等我预测再运行。
- 检查我保存的感知机练习，指出第一个出错的中间值，只提示一步，不替我写答案。
- 根据我刚才的回答更新进度，区分独立完成和提示后完成，留下明天的复习题。

## 遇到问题

- 浏览器没有打开时，在本目录 PowerShell 运行 .\.venv\Scripts\jupyter.exe server list，在本机打开对应链接。不要分享带令牌的地址。
- 变量未定义时，从顶部重新运行。模块缺失时，先在代码格运行 import sys 并用 print(sys.executable) 确认路径包含 deutschcode\.venv。
- 显存不足时先保存并关闭其他内核，再减小 batch_size。双击「检查环境.cmd」可单独测试显卡。NumPy 感知机使用 CPU 属于正常现象。PyTorch 代码需要把模型和输入都放在同一设备。
- 重启电脑后双击启动即可。移动整个目录或重装 Miniconda 后，按 tools 中的版本清单重建环境，不要直接复制旧虚拟环境到另一台电脑。



## 维护与恢复（正常学习无需操作）

原仓库提交 46ee499a1，Windows x64、Python 3.12.13，项目使用 Miniconda 提供的 Python 和 uv 创建的 .venv。版本清单见 tools/requirements-win.lock。如在新位置恢复且没有 .venv，可在项目根目录执行以下 PowerShell 命令。先安装同版本 Python 和 uv，保持 NVIDIA 驱动可用。

    uv venv --python 3.12 .venv
    uv pip install --index-url https://download.pytorch.org/whl/cu128 --no-deps torch==2.10.0+cu128 torchvision==0.25.0+cu128
    uv pip install -r tools/requirements-win.lock
    uv pip check
    .\.venv\Scripts\python.exe -X utf8 tools/check.py

如果界面仍显示英文，选择 Settings → Language → 简体中文，保存文件后刷新。项目只在本机 127.0.0.1 运行，按需启动。测试记录见 tools/tests.log。

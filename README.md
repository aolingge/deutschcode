# 人工智能导论 · 深度学习实验室使用手册

> 公开仓库：<https://github.com/aolingge/deutschcode>  
> 把 29 堂交互式中文课程、224 页 PDF 教材和 59 份带详细中文注释的微软实验副本，收进同一个可以本地运行的学习项目。

## 从 GitHub 获取并首次安装

公开仓库保存课程、讲义源码、实验副本、工具和教材；不包含本机虚拟环境 `.venv`、1.9 GB 的微软上游原库 `01-AI-For-Beginners/`，也不包含你的个人学习记录。第一次在另一台电脑使用时：

1. 安装 Git、Python 3.12 和 [uv](https://docs.astral.sh/uv/)（Windows x64；GPU 实验还需要可用的 NVIDIA 驱动）。
2. 克隆仓库并进入项目目录：

       git clone https://github.com/aolingge/deutschcode.git
       cd deutschcode

3. 创建独立环境并安装锁定依赖（与本机验证过的环境一致，含 CUDA 版 PyTorch）：

       uv venv --python 3.12 .venv
       uv pip install --index-url https://download.pytorch.org/whl/cu128 --no-deps torch==2.10.0+cu128 torchvision==0.25.0+cu128
       uv pip install -r tools/requirements-win.lock
       .\.venv\Scripts\python.exe -X utf8 tools\check.py

4. 双击 `开始学习.cmd`。首次启动会自动从 `Progress/学习进度模板.md` 生成你的个人进度文件 `Progress/学习进度.md`。
5. 可选：如果希望打开课末“英文原文”链接和完整微软上游目录，再单独克隆上游原库（体积较大，不随本仓库分发）：

       git clone https://github.com/microsoft/AI-For-Beginners.git 01-AI-For-Beginners
       git -C 01-AI-For-Beginners checkout 46ee499a1a394a39e0dede586361d477fa982d25

环境说明：本项目在 Windows x64 + Python 3.12 + NVIDIA GPU 上验证。没有 NVIDIA 显卡的读者可以跳过 `tools/check.py` 的 GPU 检查，先按 `tools/base.txt` 安装核心依赖运行 NumPy／PyTorch CPU 示例；完整 CUDA、TensorFlow 实验及其他操作系统未在本项目验证。依赖较大，请预留足够磁盘空间和下载时间。

## 公开仓库里有什么

- **课程**：`Course/` 中的 29 份交互式讲义和课程地图；对应中文源稿在 `tools/lessons/`。
- **教材**：根目录的 [人工智能导论：从符号推理到大语言模型](人工智能导论_完整教材.pdf)，224 页，可离线阅读和打印。
- **实验**：`Experiments/lessons/` 中 59 份带详细中文注释的微软实验副本与离线教学数据；`Teaching/`、`Exercises/`、`Visualizations/` 中的入门讲解、练习模板和可视化。
- **工具**：课程构建、注释检查、教材排版与质量检查、离线测试脚本。
- **不包含**：`.venv/`、`01-AI-For-Beginners/`、`build/`、个人进度 `Progress/学习进度.md`、`Notes/`、运行日志和本机 Jupyter 工作区设置。

许可：本项目原创部分采用 MIT License；微软课程衍生材料遵循 Microsoft AI for Beginners 的 MIT License。详见 [LICENSE](LICENSE) 与 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

## 每次怎么开始

1. 打开项目文件夹，双击「开始学习.cmd」。保留弹出的窗口，浏览器打开的是本机 JupyterLab。无需先启动 Anaconda、Colab 或另开终端。
2. 如果上次的标签页还在，点左侧文件夹图标，回到根目录，双击 [START.ipynb](START.ipynb)。只有课程地图可点 No Kernel（无内核），讲义、首页和运行副本选 Python 3 (ipykernel)。内核就是实际执行代码、保存变量的 Python 进程。
3. 单击代码格，Shift + Enter 运行并前进，Ctrl + Enter 原地重跑。星号表示忙碌，数字是执行顺序。双击文字格可编辑，Shift + Enter 恢复排版。Ctrl + S 保存文件。保存不会保留内存里的变量。
4. 一次只改一个数。例如把首页的第二个权重从 −0.5 改成 −1，先猜总分再运行。要恢复原来的实验，就改回并重跑。运行顺序乱了，用「内核 → 重启内核并运行所有单元格」。只运行自己了解的代码。
5. 下课前把自己的解释写进个人进度文件 `Progress/学习进度.md`，保存后用「文件 → 关闭并停止服务器」并确认。也可以在启动窗口按 Ctrl+C，按提示确认退出。首次启动会自动从 [学习进度模板](Progress/学习进度模板.md) 生成该文件；个人进度不会被提交到公开仓库。

## PDF 教材

[人工智能导论：从符号推理到大语言模型](人工智能导论_完整教材.pdf) 是把全部 29 课、4 份附录与学习指南装订成的完整教材（224 页，约 3 MB），适合离线通读、复习和打印；代码实验仍需回到本地 Jupyter 讲义运行。

- 结构：封面、目录、前言与使用指南、六个部分（29 课）、附录 A 术语表、附录 B 核心公式速查、附录 C 实验与延伸学习指南、附录 D 综合自测。
- 内容：每课保留中文讲解、数学公式、带详细中文注释的示例代码与练习；01–25 课另附微软原版中文译文。
- 重新生成（源码改过后）：

      .\.venv\Scripts\python.exe -X utf8 tools\build_textbook.py

- 成品检查（字形、断行、书签、29 章落页、代码行覆盖）：

      .\.venv\Scripts\python.exe -X utf8 tools\qa_textbook.py

- 源文件在 tools/textbook（前言、部分导读、四份附录），排版在 tools/textbook_render.py，构建与检查在 tools/build_textbook.py、tools/qa_textbook.py。原始微软配图未嵌入 PDF，完整图文与可运行副本仍以 Course/ 与 Experiments/ 为准。

## 本地、GitHub 和 Colab 怎么选

GitHub 适合查原文和新版代码，网页预览中的输出可能是作者保存的。Colab 把代码送到远程运行时，适合需要更多算力的实验，文件和依赖要另外准备。本地 Jupyter 的网页是操作界面，执行代码的是本机 .venv。保存到 Experiments 的修改不会自动同步到 GitHub 或 Colab。

## 怎么按课学习

从 [第一课](Course/01.ipynb) 开始或在 [课程地图](Course/INDEX.ipynb) 选课。01–24 为主线，25、12a、X2、X3、X4 为选修。全部 29 课都有本地中文讲解、离线示例和集中练习。后附的微软译文与实验为延伸材料，可能需要额外资源或联网。四项无官方中文译文的选修也提供自编中文讲解，云端案例用离线示范替代实际调用。

1. 进入具体课程，选 Python 3。左侧目录可以跳转到各节。初学按顺序看，先猜再按 Shift + Enter 跑例子。重启后需先运行依赖的上方单元格。
2. 在「我的作答与复习」双击文字格填写预测和理由，代码格做自己的实验，按 Ctrl + S。重跑全部代码也会执行自己添加的内容。下课后可在「运行中的终端和内核」面板关闭不用的内核释放内存。
3. 下次告诉 Codex「检查第 01 课的作答」或「按本地讲义一次讲完第 02 课，最后集中练习」。打开课程不会自动标记掌握。
4. 只需在想深入时打开课末原版实验。中文对照由上游自动翻译，实际代码以运行副本为准。外部测验可能是英文。

运行副本在 Experiments/lessons，保留上游目录关系。课程地图和副本可用 .venv/Scripts/python.exe tools/build_course.py 补齐缺失文件，已存在的文件不会被覆盖。公开仓库已经附带 `Course/` 与 `Experiments/lessons/`；`01-AI-For-Beginners/` 上游原库、个人进度、个人笔记和本机虚拟环境不进入公开仓库，可按上面的“从 GitHub 获取并首次安装”单独准备。

本地讲解源文件在 tools/lessons。恢复前备份整个 Course，尤其是写过答案的讲义。构建脚本只补缺失文件。校验链接用 .venv/Scripts/python.exe tools/test_course.py。确认讲义代码可信后用 .venv/Scripts/python.exe tools/run_course.py 01 试跑单课示例，不带课号检查全部。测试不回写输出，跳过练习格。

## 代码里的中文注释

所有给读者运行的学习代码都写了详细中文注释：29 课讲义、入门与练习 Notebook、微软实验副本（Experiments/lessons）以及其中的 Python 辅助模块和测试。注释按“这段代码做什么 → 为什么这样做 → 数据形状或值怎么变 → 哪里容易错”来写；只增加注释和空行，不改变可执行代码、输出、说明文字或你的作答。01-AI-For-Beginners 是只读上游原版，保持原样。

以后新增或修改课程代码也按 tools/COMMENT_GUIDE.md 的规范写中文注释，并在交付前运行：

    .\.venv\Scripts\python.exe -X utf8 tools\check_comments.py --strict

它会核对：中文注释是否覆盖每个代码格和函数、密度是否足够；Notebook 的说明文字、输出和元数据是否保持原样；去掉注释后的 Python 代码是否与上游或 tools/lessons 源讲义一致。只检查某一课或某个目录时加 --paths，例如 --paths Course/02.ipynb Experiments/lessons/2-Symbolic。编辑 Notebook 时可用 tools/comment_edit.py 安全地只改代码格源码；临时脚本不要放进 Experiments。

## 第 03 课起的建议路线

**第 04 课互动实验**　下载仓库后，双击 [XOR 隐藏层实验](Visualizations/xor-lab/index.html) 即可离线使用。预测输入 11 的结果，再切换激活函数观察两幅图。开发者可运行 `node --test tools/test_xor_lab.cjs` 检查计算。

| 顺序 | 打开什么 | 做到哪一步可以继续 |
|---|---|---|
| 第一次 | [感知机中文课](Teaching/01-感知机.ipynb) → [练习](Exercises/01-感知机练习.ipynb) | 能手算得分，解释分错时每个权重为何改变 |
| 第二次 | [原版实验副本](Experiments/lessons/3-NeuralNetworks/03-Perceptron/Perceptron.ipynb) 的前半段 | 找到 50 个样本如何分成 40 个训练、10 个测试，拖动滑块看分类线 |
| 第三次 | 同一个实验的 MNIST 和 PCA 部分 | 比较 1 与 0、2 与 5 的分类结果，区分训练数据和测试数据 |
| 第四次 | [神经网络章节](https://github.com/microsoft/AI-For-Beginners/tree/46ee499a1a394a39e0dede586361d477fa982d25/lessons/3-NeuralNetworks) 的下一课 | 画出单层模型为何无法分开 XOR，再尝试隐藏层 |
| 后续 | [课程总目录](https://github.com/microsoft/AI-For-Beginners/blob/46ee499a1a394a39e0dede586361d477fa982d25/translations/zh-CN/README.md) | 依次做图像分类、文本表示、注意力与 Transformer，再做小项目 |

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

## C.1 本地实验怎样运行

本地实验从项目根目录的 `开始学习.cmd` 开始。双击后会弹出一个需要保持打开的启动窗口，浏览器随即打开本机 JupyterLab；如果浏览器已经开着上次的页面，可以点左侧文件图标回到根目录，打开 `START.ipynb` 或 `Course/INDEX.ipynb`。不需要先启动 Anaconda、Colab，也不需要另开终端。

课程地图可以选 No Kernel（无内核）；进入具体讲义、首页或运行副本时，要选 Python 3 (ipykernel)。内核是真正执行代码、保存变量的 Python 进程。代码格左边的星号表示忙碌，数字表示执行顺序；如果运行顺序乱了，用「内核 → 重启内核并运行所有单元格」。只运行自己看得懂的代码。保存文件不会保留内存里的变量。

| 操作 | 按键或菜单 | 作用 |
| --- | --- | --- |
| 运行并前进 | Shift+Enter | 执行当前格，跳到下一格 |
| 原地重跑 | Ctrl+Enter | 执行当前格并停在原处 |
| 保存 | Ctrl+S | 保存文件，不保存内存中的变量 |
| 重新开始 | 「内核 → 重启内核并运行所有单元格」 | 清空变量后按顺序重跑全部代码格 |

讲义中的代码格分两类：`example` 是可直接运行的示例；`exercise` 留给你作答，多数只有提示注释或空白。30 个练习代码格中，只有 01 课有一行非注释的赋值代码，其余主要靠你自己补全，系统不会自动评分。每课末尾的「我的作答与复习」以及 01 课的预测区，就是写预测、理由、实际结果和疑问的地方；它们会和代码一起保存在讲义里。

建议每一格都先停一下：先写下或说出预测，再按 Shift+Enter。改参数时一次只改一个，例如只改学习率或只改温度，其余保持原样，才能把结果差异归因到这一个变化。如果某格依赖前面的变量，重启后要先运行上方的依赖格。

课程附带两个维护脚本。`tools/run_course.py` 只把 `example` 代码格放在内存里执行，跳过 `exercise` 代码格，不回写 Notebook，也不检查你的作答；不带参数时检查全部 29 课，带课号如 `.\.venv\Scripts\python.exe tools\run_course.py 01` 时只跑一课。它只能说明示例还能跑通，不能代替你做练习。`tools/test_course.py` 是只读检查、不执行代码：核对 30 个 Notebook 的 JSON 是否合法、本地链接是否指向存在的文件、29 课与 59 份原版副本是否都有链接，以及内核名、示例格与练习格、作答区是否齐全。改过讲义或链接后，可以先用它自检。

书上的 PDF 只展示排版后的代码，不能在其中运行。要动手时，请打开与 PDF 同名的本地讲义 `Course/<课号>.ipynb`，例如 `Course/01.ipynb`、`Course/12a.ipynb`、`Course/X4.ipynb`；查看原版实验同理，要到 `Experiments/lessons/` 里打开对应副本。

下课前把解释写进 `Progress/学习进度.md` 并保存，然后用「文件 → 关闭并停止服务器」结束 JupyterLab，或在启动窗口按 Ctrl+C 并确认。只关闭浏览器标签页不会停止内核；暂时不用的内核可以在「运行中的终端和内核」面板关闭，以释放内存。

## C.2 29 课实验地图

29 课包括 01–25 与 12a、X2、X3、X4；其中 01–24 为主线，25、12a、X2、X3、X4 为选修。每课都有一份同名本地讲义 `Course/<课号>.ipynb`。下表第三列概括本地讲义中的示例与练习重点，只使用离线数据、手工向量或规则模拟；第四列是 `Experiments/lessons` 下对应的微软原版 Notebook 副本，括号内为份数。短横线表示没有独立 Notebook（X3、X4 的原版材料是脚本，不计入 59，见 C.3 与 C.4）。副本合计 59 份。

| 课 | 主题 | 本地讲义中的实验重点 | 微软原版实验副本（文件名/数量） |
| --- | --- | --- | --- |
| 01 | 人工智能与历史 | 手写规则入门，训练决策树并看根节点特征 | — |
| 02 | 知识表示与专家系统 | 前向链专家系统推理与亲属关系推导 | `Animals.ipynb`、`FamilyOntology.ipynb`、`MSConceptGraph.ipynb`（3 份） |
| 03 | 感知机 | 手算感知机权重更新、训练 AND 与观察分类边界 | `Perceptron.ipynb`、`PerceptronMultiClass.ipynb`（2 份） |
| 04 | 多层网络与自建框架 | 手写 Dense 层与反向传播，用均方误差训练 XOR | `OwnFramework.ipynb`、`MyFW_MNIST.ipynb`（2 份） |
| 05 | 深度学习框架 | PyTorch 训练循环、训练/测试曲线与过拟合观察 | `IntroKeras.ipynb`、`IntroKerasTF.ipynb`、`IntroPyTorch.ipynb`、`IntroPyTorchLightning.ipynb`、`LabFrameworks.ipynb`（5 份） |
| 06 | 计算机视觉入门 | 读图与灰度化，两帧差分定位运动区域 | `OpenCV.ipynb`、`MovementDetection.ipynb`（2 份） |
| 07 | 卷积网络 | 卷积核找边缘，比较 ReLU、步幅与池化尺寸变化 | `ConvNetsPyTorch.ipynb`、`ConvNetsTF.ipynb`、`PetFaces.ipynb`（3 份） |
| 08 | 迁移学习 | PCA 冻结特征提取，只训练新分类头作对比 | `AdversarialCat_TF.ipynb`、`Dropout.ipynb`、`TransferLearningPyTorch.ipynb`、`TransferLearningTF.ipynb`、`OxfordPets.ipynb`（5 份） |
| 09 | 自编码器 | 瓶颈自编码器重建手写数字，用噪声检查保留内容 | `AutoEncodersPyTorch.ipynb`、`AutoencodersTF.ipynb`（2 份） |
| 10 | 生成对抗网络 | 一维 GAN 交替训练，观察生成分布均值与直方图 | `GANPyTorch.ipynb`、`GANTF.ipynb`、`StyleTransfer.ipynb`、`StyleTransfer_Keras.ipynb`（4 份） |
| 11 | 目标检测 | 手算 IoU 并实现 NMS，比较阈值对重复框的筛选 | `ObjectDetection.ipynb`、`ObjectDetectionPyTorch.ipynb`（2 份） |
| 12 | 图像分割 | 构造语义与实例掩码，比较准确率、Dice 与 IoU | `SemanticSegmentationPytorch.ipynb`、`SemanticSegmentationTF.ipynb`、`BodySegmentation.ipynb`（3 份） |
| 12a | 云端图像生成与编辑 | 本地校验生成/编辑计划的张数、像素与编辑外溢 | `MAIImageFoundry.ipynb`（1 份） |
| 13 | 文本表示 | 词袋向量、n-gram 与 TF-IDF 权重比较 | `TextRepresentationPyTorch.ipynb`、`TextRepresentationTF.ipynb`（2 份） |
| 14 | 词嵌入 | 词向量查表、余弦相似度与上下文共现构造 | `EmbeddingsPyTorch.ipynb`、`EmbeddingsTF.ipynb`（2 份） |
| 15 | 语言建模 | 构造 CBOW/Skip-gram 样本并做单步梯度更新 | `CBoW-PyTorch.ipynb`、`CBoW-TF.ipynb`、`Embeddings-Gensim.ipynb`（3 份） |
| 16 | 循环神经网络 | 隐藏状态记忆衰减，比较长句首词信息保留 | `RNNPyTorch.ipynb`、`RNNTF.ipynb`（2 份） |
| 17 | 文本生成 | 二元语法计数、温度采样与自动续写 | `GenerativePyTorch.ipynb`、`GenerativeTF.ipynb`（2 份） |
| 18 | Transformer 与注意力 | 缩放点积注意力、因果掩码与注意力热图 | `TransformersPyTorch.ipynb`、`TransformersTF.ipynb`（2 份） |
| 19 | 命名实体识别 | BIO 标签转实体区间与子词标签对齐 | `NER-PyTorch.ipynb`、`NER-TF.ipynb`（2 份） |
| 20 | 大语言模型 | 困惑度计算、查表续写与可检查提示设计 | `GPT-PyTorch.ipynb`（1 份） |
| 21 | 遗传算法 | 丢番图方程求解：适应度、交叉变异与变异率对照 | `Genetic.ipynb`、`Diophantine.ipynb`（2 份） |
| 22 | 深度强化学习 | 折扣回报、CartPole 随机与角度策略、TD 目标 | `CartPole-DQN-PyTorch.ipynb`、`CartPole-RL-PyTorch.ipynb`、`CartPole-RL-TF.ipynb`、`MountainCar.ipynb`、`notebook.ipynb`（5 份） |
| 23 | 多智能体系统 | 邻居矩阵、Boids 群集与对齐强度对照 | — |
| 24 | 负责任的人工智能 | 同准确率下分组召回、阈值与漏报误报代价 | — |
| 25 | 多模态网络与 CLIP | 图文余弦矩阵、温度 softmax 与候选项变化 | `Clip.ipynb`（1 份） |
| X2 | 本地语言模型 | 离线标签评分、错例复盘与参数校验查表 | `X2-FoundryLocal.ipynb`（1 份） |
| X3 | 云端 Foundry | 直接调用与智能体路线的计划、准确率和虚拟成本 | — |
| X4 | 本地嵌入模型 | 同义词映射、句子向量余弦与留一法检索 | — |

## C.3 微软原版实验副本索引

按课程顺序，下面列出 `Experiments/lessons` 里的全部 59 份原版实验 Notebook。所列路径均相对 `Experiments/lessons/`；例如 `2-Symbolic/Animals.ipynb` 的完整位置是 `Experiments/lessons/2-Symbolic/Animals.ipynb`。每项开头的课号表示它对应哪份本地讲义，冒号后说明这份 Notebook 练什么以及运行前要留意什么。

清点范围只算 `.ipynb` 文件，并排除 `.ipynb_checkpoints` 中的检查点副本。X3、X4 的原版材料是 Python 脚本与 README，不是 Notebook，因此不出现在这 59 项里；同目录的 `pytorchcv.py`、`tfcv.py`、`nlpdata.py`、`torchnlp.py`、`foundry_local_labeller.py`、`mai_image_client.py` 等辅助模块，以及数据、权重、图片和测试文件，也都不计入 59。副本保留了微软课程的相对目录结构；单独复制某份 Notebook 时，要连同它引用的辅助模块和数据一起保留。

### C.3.1 符号推理与神经网络（02–05 课，12 份）

- **02 课** · `2-Symbolic/Animals.ipynb`：用自建规则和反向推理判断动物，再用 Experta 前向链规则引擎实现专家系统；运行前需安装 `experta`。
- **02 课** · `2-Symbolic/FamilyOntology.ipynb`：解析 GEDCOM 家谱并生成家族本体，用 rdflib 与 OWL-RL 做推理，再查询祖辈等亲属关系；需安装 `python-gedcom`、`rdflib`、`OWL-RL`。
- **02 课** · `2-Symbolic/MSConceptGraph.ipynb`：通过 ConceptNet 的 is-a 查询做概念关系推理，并演示用 TextBlob 从新闻标题抽概念；新闻部分需要联网和可选的 NewsAPI 密钥，无密钥可跳过。
- **03 课** · `3-NeuralNetworks/03-Perceptron/Perceptron.ipynb`：在二维合成数据上训练感知机，拖动学习率滑块观察分类边界；再对比 MNIST 的 1 对 0、2 对 5，并用 PCA 降到二维观察。
- **03 课** · `3-NeuralNetworks/03-Perceptron/lab/PerceptronMultiClass.ipynb`：把 MNIST 的 one-vs-other 示例扩展成 10 个 one-vs-all 感知机，补全分类函数并计算准确率与混淆矩阵。
- **04 课** · `3-NeuralNetworks/04-OwnFramework/OwnFramework.ipynb`：用 NumPy 从零实现 Dense 层、MSE/交叉熵与 Softmax、反向传播，在二维分类数据上训练并比较单层与多层网络。
- **04 课** · `3-NeuralNetworks/04-OwnFramework/lab/MyFW_MNIST.ipynb`：把自建框架用于 `mnist.npz`，训练单层、两层与三层感知机并比较训练/验证准确率；框架代码与训练部分需自己补全。
- **05 课** · `3-NeuralNetworks/05-Frameworks/IntroKeras.ipynb`：Keras 入门，在二维合成数据上做单层感知机、二分类、多分类与多标签分类，并比较不同损失函数。
- **05 课** · `3-NeuralNetworks/05-Frameworks/IntroKerasTF.ipynb`：TensorFlow 入门，练习张量、变量、GradientTape、线性回归与 `tf.data`，再用 Keras 训练二维分类网络。
- **05 课** · `3-NeuralNetworks/05-Frameworks/IntroPyTorch.ipynb`：PyTorch 入门，练习张量、autograd、梯度下降与线性回归，再用顺序容器、`nn.Module` 或 Lightning 定义网络并在合成数据上分类。
- **05 课** · `3-NeuralNetworks/05-Frameworks/IntroPyTorchLightning.ipynb`：在 MNIST 上把纯 PyTorch 手写训练循环逐步改写为 `LightningModule`、`LightningDataModule` 与 `Trainer`。
- **05 课** · `3-NeuralNetworks/05-Frameworks/lab/LabFrameworks.ipynb`：Part 1 用 Iris 数据做预处理、划分并搭 PyTorch/TensorFlow 分类网络；Part 2 的 MNIST 训练只给标题，需要自己完成。

### C.3.2 计算机视觉（06–12a 课，22 份）

- **06 课** · `4-ComputerVision/06-IntroCV/OpenCV.ipynb`：OpenCV 基础，读写图像、处理盲文点图像、用帧差检测运动，并尝试从视频提取光流。
- **06 课** · `4-ComputerVision/06-IntroCV/lab/MovementDetection.ipynb`：手掌运动识别填空实验：读视频，计算稠密光流并转极坐标，用方向直方图和幅值阈值判断手掌往哪边动。
- **07 课** · `4-ComputerVision/07-ConvNets/ConvNetsPyTorch.ipynb`：PyTorch 卷积网络：先看卷积核与特征图，在 MNIST 上训练单层/多层 CNN，再尝试在 CIFAR-10 上用 LeNet 训练真实图片。
- **07 课** · `4-ComputerVision/07-ConvNets/ConvNetsTF.ipynb`：TensorFlow/Keras 版卷积网络：可视化卷积核与特征图，在 MNIST 上训练单层/多层 CNN，并在 CIFAR-10 真实图片上观察卷积效果。
- **07 课** · `4-ComputerVision/07-ConvNets/lab/PetFaces.ipynb`：宠物脸识别实验：整理 37 个品种的 Oxford-IIIT 宠物图，补全训练 CNN 的代码并完成品种分类，选做 Top-3 准确率与猫狗二分类。
- **08 课** · `4-ComputerVision/08-TransferLearning/AdversarialCat_TF.ipynb`：用预训练 VGG16 的梯度反复修改随机图像，生成网络眼中的“理想暹罗猫”，并加入全变分损失，比较 ResNet、优化器与对抗扰动的影响。
- **08 课** · `4-ComputerVision/08-TransferLearning/Dropout.ipynb`：在 MNIST 卷积网络上试验不同 Dropout 率，画出训练与验证曲线，观察 Dropout 对过拟合的影响。
- **08 课** · `4-ComputerVision/08-TransferLearning/TransferLearningPyTorch.ipynb`：PyTorch 迁移学习：下载猫狗数据与预训练 VGG16，先作特征提取训练新分类头，再解冻全部层微调并比较。
- **08 课** · `4-ComputerVision/08-TransferLearning/TransferLearningTF.ipynb`：TensorFlow/Keras 迁移学习：载入猫狗数据与 VGG16，训练新分类头、保存和加载模型，并部分解冻微调。
- **08 课** · `4-ComputerVision/08-TransferLearning/lab/OxfordPets.ipynb`：真实宠物图片分类实验：整理数据集，先训练自定义 CNN，再用预训练网络做迁移学习并比较，选做 Top-3 准确率。
- **09 课** · `4-ComputerVision/09-Autoencoders/AutoEncodersPyTorch.ipynb`：PyTorch 自编码器：在 MNIST 上做重建、去噪和超分辨率，并实现变分自编码器 VAE 与对抗自编码器 AAE。
- **09 课** · `4-ComputerVision/09-Autoencoders/AutoencodersTF.ipynb`：TensorFlow/Keras 自编码器：在 MNIST 上做重建、去噪和超分辨率，并实现变分自编码器 VAE。
- **10 课** · `4-ComputerVision/10-GANs/GANPyTorch.ipynb`：PyTorch GAN：在 MNIST 上训练全连接 GAN 与 DCGAN，比较生成数字的演化过程；关于绘画数据集的训练只有文字讨论。
- **10 课** · `4-ComputerVision/10-GANs/GANTF.ipynb`：TensorFlow/Keras GAN：在 MNIST 上训练全连接 GAN 与 DCGAN，观察生成效果；关于绘画数据集的训练只有文字讨论。
- **10 课** · `4-ComputerVision/10-GANs/StyleTransfer.ipynb`：TensorFlow 2 神经风格迁移：冻结预训练 VGG16，以内容损失、Gram 矩阵风格损失和变差损失约束生成图，用梯度下降更新像素。
- **10 课** · `4-ComputerVision/10-GANs/StyleTransfer_Keras.ipynb`：Keras 3 版神经风格迁移：同样用 VGG16 的内容、风格与变差损失，改用 SciPy 的 L-BFGS 优化生成图像。
- **11 课** · `4-ComputerVision/11-ObjectDetection/ObjectDetection.ipynb`：用 Keras 加载预训练 VGG16，先做滑窗式朴素目标检测，再尝试在真实图片上定位物体。
- **11 课** · `4-ComputerVision/11-ObjectDetection/ObjectDetectionPyTorch.ipynb`：从零实现 IoU、NMS 与 AP 计算，再用 torchvision 预训练检测器观察置信度阈值、NMS 以及速度与精度的权衡。
- **12 课** · `4-ComputerVision/12-Segmentation/SemanticSegmentationPytorch.ipynb`：PyTorch 语义分割：在 PH² 皮肤镜图像与掩码上实现 SegNet 和 U-Net 并训练。
- **12 课** · `4-ComputerVision/12-Segmentation/SemanticSegmentationTF.ipynb`：TensorFlow/Keras 语义分割：在 PH² 皮肤镜数据集上实现并训练 SegNet 与 U-Net。
- **12 课** · `4-ComputerVision/12-Segmentation/lab/BodySegmentation.ipynb`：人体分割实验：先读取并可视化身体分割图像与掩码，训练分割网络的部分留白，需要自己准备数据集并补全训练代码。
- **12a 课** · `4-ComputerVision/X1-MAIVision/MAIImageFoundry.ipynb`：通过环境变量连接 MAI 图像部署，在预算内完成文生图、编辑自己的图片并比较设置；需要真实部署与凭据，可能产生费用，缺少设置时会明确报错。

### C.3.3 自然语言处理（13–20 课，16 份）

- **13 课** · `5-NLP/13-TextRep/TextRepresentationPyTorch.ipynb`：用 PyTorch 在 AG News 上做文本分类：分词、词袋、n-gram 与 TF-IDF 表示，并训练分类器。
- **13 课** · `5-NLP/13-TextRep/TextRepresentationTF.ipynb`：用 TensorFlow/Keras 做 AG News 文本向量化与分类：限制词表、词袋与 n-gram、TF-IDF，并比较单网络端到端训练。
- **14 课** · `5-NLP/14-Embeddings/EmbeddingsPyTorch.ipynb`：用 PyTorch 训练嵌入分类器与 EmbeddingBag，加载 Word2Vec 或 GloVe 预训练词向量，并了解上下文嵌入。
- **14 课** · `5-NLP/14-Embeddings/EmbeddingsTF.ipynb`：用 Keras 的 Embedding 层做文本分类，加载 Word2Vec 预训练权重并比较两种词表映射方式，最后了解上下文嵌入。
- **15 课** · `5-NLP/15-LanguageModeling/CBoW-PyTorch.ipynb`：在 AG News 上构造上下文样本，用 Embedding 加线性层训练 CBOW，并用 gensim Word2Vec 做对照。
- **15 课** · `5-NLP/15-LanguageModeling/CBoW-TF.ipynb`：用 Keras 的 TextVectorization、Embedding 与 Dense 训练 CBOW 词向量，再试用 gensim Word2Vec 对照。
- **15 课** · `5-NLP/15-LanguageModeling/Embeddings-Gensim.ipynb`：用 gensim 在 AG News 上训练 Word2Vec 的 CBoW 与 Skip-Gram，探索相似词、词类比、超参数、FastText 和嵌入可视化。
- **16 课** · `5-NLP/16-RNN/RNNPyTorch.ipynb`：用 PyTorch 在 AG News 上做文本分类，比较简单 RNN、LSTM、变长序列处理、双向与多层 RNN。
- **16 课** · `5-NLP/16-RNN/RNNTF.ipynb`：用 TensorFlow/Keras 在 AG News 上比较简单 RNN、LSTM、双向与多层 RNN，并处理变长序列。
- **17 课** · `5-NLP/17-GenerativeNetworks/GenerativePyTorch.ipynb`：在 AG News 文本上训练字符级 LSTM，比较贪心生成与不同温度的随机采样，观察温度对文本的影响。
- **17 课** · `5-NLP/17-GenerativeNetworks/GenerativeTF.ipynb`：用 TensorFlow/Keras 训练字符级 LSTM 生成新闻标题，比较训练中采样、贪心解码和不同温度的软文本生成。
- **18 课** · `5-NLP/18-Transformers/TransformersPyTorch.ipynb`：用 Hugging Face 的预训练 BERT 在 AG News 上微调文本分类，训练若干步并评估准确率。
- **18 课** · `5-NLP/18-Transformers/TransformersTF.ipynb`：先用 TensorFlow/Keras 搭建并训练一个小型 Transformer 分类器，再加载预训练 BERT 做迁移分类。
- **19 课** · `5-NLP/19-NER/NER-PyTorch.ipynb`：用 CoNLL-2003 子集微调 DistilBERT 做词元分类，重点理解子词与 BIO 标签对齐、训练评估及对新句子的预测；需安装依赖并下载模型与数据。
- **19 课** · `5-NLP/19-NER/NER-TF.ipynb`：用 TensorFlow/Keras 在 `ner_dataset.csv` 上训练 Embedding、双向 LSTM 与时间分布 Dense 组成的 NER 模型，并用掩码计算词元准确率。
- **20 课** · `5-NLP/20-LangModels/GPT-PyTorch.ipynb`：加载 SmolLM2-360M 小语言模型，试验提示工程、不同的采样策略与微调，比较生成结果。

### C.3.4 算法、强化学习与多模态（21–25 课及 X2，9 份）

- **21 课** · `6-Other/21-GeneticAlgorithms/Genetic.ipynb`：两个遗传算法实验：把价值不等的宝藏均分为两半使价值差最小，以及用进化搜索解 N 皇后；包含选择、交叉、变异与适应度曲线。
- **21 课** · `6-Other/21-GeneticAlgorithms/Diophantine.ipynb`：丢番图方程作业：求满足 a+2b+3c+4d=30 的非负整数解，需要自己写基因编码、适应度和进化循环并验证结果。
- **22 课** · `6-Other/22-DeepRL/CartPole-DQN-PyTorch.ipynb`：用 PyTorch 实现深度 Q 网络：为 CartPole 建立 Q 网络、经验回放与 epsilon-greedy 探索，完成训练循环、画出回报曲线并评估。
- **22 课** · `6-Other/22-DeepRL/CartPole-RL-PyTorch.ipynb`：在 CartPole 上分别实现策略梯度与 Actor-Critic 两种强化学习算法，比较训练回报并总结要点。
- **22 课** · `6-Other/22-DeepRL/CartPole-RL-TF.ipynb`：用 TensorFlow/Keras 在 CartPole 上实现并比较策略梯度与 Actor-Critic，观察训练回报。
- **22 课** · `6-Other/22-DeepRL/lab/MountainCar.ipynb`：山地车实验：先跑随机动作基线，再补全训练代码，用策略梯度、Actor-Critic 或 DQN 尝试让小车到达山顶，并比较不同随机种子。
- **22 课** · `6-Other/22-DeepRL/notebook.ipynb`：CartPole 的 Q-learning 入门：把连续状态离散成桶，建立并训练 Q 表，调整超参数、画出回报曲线并渲染 GIF。
- **25 课** · `X-Extras/X1-MultiModal/Clip.ipynb`：加载 CLIP ViT-B/32，对宠物图片做零样本分类，再按文本描述检索最匹配的猫图；需安装 CLIP、下载权重与图片。
- **X2 课** · `X-Extras/X2-FoundryLocal/X2-FoundryLocal.ipynb`：在本机用 Foundry Local 小语言模型做问答与打标签：先查看模型卡并决定是否下载，再按规则评分、看混淆矩阵、复盘错例，并尝试只读的课表查表工具；需安装 `foundry-local-sdk` 并下载模型。

## C.4 运行条件与边界

**本地离线示例不是原版实验。** `Course/*.ipynb` 的示例以合成数据、手工向量或规则模拟为主，按课程随附的环境即可运行，通常不需要联网、GPU 或云账号；这是理解原理的主要练习。`Experiments/lessons` 里的微软原版 Notebook 是延伸材料，不是必做项，也不保证在本机直接跑通。它们保留上游的实验代码与安装说明，可能需要额外的 Python 包、下载数据与模型、访问外网，或有 GPU 会快得多；没有 GPU 时，有些小规模训练仍可完成，但大图像、预训练模型或长训练可能很慢甚至内存不足。

**原版副本的额外条件。** 常见额外依赖包括 `experta`、`gensim`、`transformers`、`torchvision`、`opencv-python`、`scikit-learn`、CLIP 与 Foundry Local SDK；常见下载包括 Oxford-IIIT Pet、Kaggle Cats vs Dogs、ImageNet 预训练权重、PH²、AG News、CoNLL-2003、SmolLM2 等。请先看该实验目录的 README、`requirements.txt` 和 Notebook 开头的安装格，缺什么再补什么；下载地址、数据许可与版本可用性可能变化。有些格子的代码只写到“加载数据集”或“开始训练”，前面的数据整理、模型定义或训练循环需要你补全；有些地方会直接因为缺少文件、内核不匹配或 API 变化而报错。遇到这种情况，先记录缺失条件，不要盲目重复运行。

**选修课把离线示例与真实调用分开。** 12a、X3 的本地示例不收费：12a 只在本机检查生成/编辑计划的张数、像素量与掩码外溢，不发送请求；X3 只用本地字典模拟请求计划、两条路线的结果与虚拟点数，不连接云。X2、X4 的本地示例同样是离线模拟：X2 用预先写好的回答字符串练习格式与类别判定、错例查看与只读查表；X4 用同义词表和词频向量练习余弦相似度与留一法，没有运行真实嵌入模型。这些示例能帮你理解概念和验收标准，但不能代替真实调用，也不要把模拟分数、虚拟成本或离线演示的“回答”当作真实模型或服务的表现。

**云端与本地模型的实际门槛。** 12a 的原版 `MAIImageFoundry.ipynb` 需要 Azure 账号、已部署的 MAI 图像模型与相应权限，按图计费；它默认尝试 5 张图片，并在 10 张处硬性停止，模型可用性、区域、价格与限流都要在运行前查清。X3 的原版材料是 `.py` 脚本和说明而不是 Notebook，需要 Azure 订阅、Microsoft Foundry 项目与模型部署，按用量计费，可能产生费用；它通过 Microsoft Entra ID 登录和角色授权，还会创建、调用并删除一个临时提示智能体。X2、X4 的原版路线则在本地运行 Foundry Local，不上云；所需路径不需要账号、密钥或付款，但要另外安装 `foundry-local-sdk` 等包（约 300 MB），并同意下载模型（X2 约 822 MB，X4 约 495 MB），文档记录的内存峰值约 1.6 GB，且要求 Python 3.11–3.14。没有 Azure 订阅、没有可部署的模型或不想产生费用时，跳过 12a、X3 的真实云端操作；只有在本机磁盘、网络和时间允许时，再尝试 X2、X4 的本地模型路线。

**不要提交密钥。** 不要把 API 密钥、访问令牌、`.env` 文件或云服务凭据提交到 Git、发到公开仓库或贴到聊天截图里；分享 Notebook 前先清空可能含密钥、端点或账号信息的输出。JupyterLab 地址栏里的访问令牌是操作本机服务的凭据，同样不要公开。需要云端凭据时，按对应实验的 README 使用本机环境变量或登录会话，把真实值留在本机。

**先本地、后原版。** 微软原版实验是延伸材料，不是必做项；先把当前课的本地 `example` 跑懂，完成 `exercise` 并在「我的作答与复习」里写下预测和解释，再决定是否打开原版实验。不要因为 59 份副本看起来很多就逐份打卡，也不要在没有网络、GPU 或账户时被下载和部署卡住。

## C.5 做完实验以后

**把预测、结果和疑问写在一起。** 每做一格或一份实验，先写下预测，运行后补上实际结果，再写一句“为什么”和“还想验证什么”。可以按这个顺序写：

> 我的预测是……；运行后看到……；与预测不同的地方是……；我猜原因是……；下次想只改……再试一次。

重点不是抄下完整输出，而是留下数字、形状、曲线趋势或报错原文中能支持判断的部分。如果一个结果与预期不符，先检查随机种子、数据划分、变量形状、学习率与运行顺序，再判断是代码错了还是理解错了。

**回填学习进度。** 每次学习结束后，在 `Progress/学习进度.md` 里补上日期、课号、做过的示例与练习、现在能独立解释的内容，以及下次的起点。只把能讲清、能重做、能改一个参数并预测结果的内容标为掌握；点开讲义、看过输出或照着提示补完代码，都不等于掌握。打开课程本身不会自动记录进度；拿不准时，可以请老师按「检查第 NN 课的作答」来核对。

**选择下一个实验。** 先看当前课：如果概念还模糊，就回到本地讲义重跑关键示例，只改一个参数并做 `exercise`，不必急着做原版。如果已经能用自己的话解释，再从 C.2 和 C.3 挑一份与当前疑问最相关的原版实验，例如学完 03 做 `Perceptron.ipynb`，学完 04 做 `MyFW_MNIST.ipynb`，学完 05 做 `LabFrameworks.ipynb`，学完 22 做 `CartPole-DQN-PyTorch.ipynb`。先读它的 README 和开头几格，估计依赖、数据与时间成本，一次只开一份，做完记录后再选下一份。选修 25 用到图像数组、词嵌入与余弦相似度；12a 接在检测、分割与生成之后；X2、X3 承接第 20 课；X4 建议先学第 14 课。没有把握或没有条件时，留在本地离线示例，把基础做扎实。

**错题本与复盘。** 错题本不只抄正确答案，记下四件事：现象（预测了什么、实际看到什么）、原因类别、修正后的理解、再测一题。原因至少区分：概念没懂、公式或索引写错、数组形状不匹配、数据划分或训练/测试泄漏、参数或随机种子设置不当、环境或依赖缺失。对每次失败，隔一段时间遮住答案重做一遍，或换一个数据、换一个参数向别人解释一遍；能预测结果并说明边界，才算真正过关。对于没能运行的实验，也应如实记下报错与缺少的条件，把状态写成“未运行”，不要写成“已掌握”。

实验的目的不是把示例刷出一遍输出，而是能预测、解释，并据此设计下一次小实验。附录给出的是地图，手感和判断力来自你亲手改过的参数、写下的预测和复盘过的错误。

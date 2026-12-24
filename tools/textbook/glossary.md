## A.1 基础与推理

本部分对应第 01–02 课：先厘清人工智能、机器学习与深度学习的关系，再看事实、规则与推理如何构成符号路线。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| künstliche Intelligenz (KI) | Artificial Intelligence (AI) | 人工智能 | 让机器完成感知、推理、学习和决策等智能任务的研究领域总称。 |
| maschinelles Lernen (ML) | Machine Learning (ML) | 机器学习 | 让计算机从数据样本中自动找出规律，而不是由人逐条手写规则。 |
| tiefes Lernen (DL) | Deep Learning (DL) | 深度学习 | 使用多层神经网络自动学习从低级到高级特征表示的机器学习分支。 |
| neuronales Netz | neural network | 神经网络 | 由多层加权求和与激活函数构成的模型，权重通过数据训练得到。 |
| Algorithmus | algorithm | 算法 | 解决某类问题的一系列有限、明确的步骤，如训练模型或排序。 |
| Modell | model | 模型 | 从数据中学到的规律或参数集合，训练完成后用来对新样本作预测。 |
| Daten · Merkmal | data · feature | 数据 · 特征 | 数据是用于训练或评估的样本；特征是描述样本的输入属性，如邮件是否含某词。 |
| Gewicht | weight | 权重 | 神经元对每个输入赋予的重要程度，训练时按误差反复调整的数值参数。 |
| Vorhersage | prediction | 预测 | 模型对新样本给出的判断结果，可以是类别、概率或数值。 |
| Klassifikation | classification | 分类 | 把输入划分到预设类别中的任务，例如判断一封邮件是否为垃圾邮件。 |
| Entscheidungsbaum | decision tree | 决策树 | 按特征逐层提问并分叉，用叶节点给出类别判断的树形模型。 |
| Training · Optimierung | training · optimization | 训练 · 优化 | 训练是用数据调整参数以减小误差；优化是寻找更优参数或解的过程。 |
| Rechenleistung | computing power | 算力 | 计算机完成运算的能力与规模，训练大模型往往需要大量这样的资源。 |
| Generalisierung | generalization | 泛化 | 模型在没见过的数据上仍表现良好，而不只是记住训练集的能力。 |
| Turing-Test | Turing test | 图灵测试 | 让人通过对话判断机器能否表现得像人；会接话并不等于真正理解。 |
| Wissensrepräsentation | knowledge representation | 知识表示 | 把事实、关系与规则组织成机器可推理的形式，如语义网络或知识图谱。 |
| Expertensystem · Produktionsregel | expert system · production rule | 专家系统 · 产生式规则 | 专家系统靠人给的事实与“如果—那么”规则推理；这类规则称为产生式规则。 |
| Schlussfolgern · Inferenz | inference | 推理 | 从已有事实和规则推出新结论的过程，分前向链接与后向链接两种方向。 |

## A.2 神经网络

本部分对应第 03–05 课：从单个感知机走到多层网络，理解前向计算、反向传播与防止过拟合的基本手段。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| Perzeptron | perceptron | 感知机 | 最简单的神经元模型：把输入乘权重求和，再按结果正负分成两类。 |
| Bias | bias | 偏置 | 加到神经元加权和上的可学习常数，用来平移决策边界。 |
| Lernrate | learning rate | 学习率 | 控制每次参数更新步幅的超参数；太小收敛慢，太大可能震荡或发散。 |
| Entscheidungsgrenze | decision boundary | 决策边界 | 分类器把特征空间划分为不同类别的分界线或分界面，如一条直线。 |
| XOR-Problem | XOR problem | 异或问题 | 异或运算无法用一条直线分开，单层感知机因此学不会，需要隐藏层。 |
| Aktivierungsfunktion | activation function | 激活函数 | 对神经元加权和作非线性变换的函数，如 ReLU，使多层网络能拟合复杂模式。 |
| versteckte Schicht | hidden layer | 隐藏层 | 输入层与输出层之间的神经元层，通过非线性变换学习输入的内部表示。 |
| ReLU | Rectified Linear Unit (ReLU) | 线性整流单元 | 把负值置零、正值原样输出的激活函数，计算简单且能缓解梯度消失。 |
| Vorwärtspropagation · Backpropagation | forward propagation · backpropagation | 前向传播 · 反向传播 | 前向传播逐层计算预测与损失；反向传播用链式法则把梯度传回各层以更新参数。 |
| Gradient | gradient | 梯度 | 函数对各参数偏导数组成的向量，指向函数增长最快的方向，用于更新参数。 |
| Verlustfunktion | loss function | 损失函数 | 衡量模型预测与真实标签差距的函数，训练的目标就是让它尽量小。 |
| Softmax | softmax | 归一化指数函数 | 把一组原始得分变成和为 1 的概率分布，多用于多分类任务的输出层。 |
| automatische Differenzierung (Autograd) | automatic differentiation (Autograd) | 自动微分 | PyTorch 等框架自动记录运算图并计算梯度的机制，省去手写反向传播。 |
| Überanpassung | overfitting | 过拟合 | 模型把训练集的噪声也记住，训练误差很低，但在新数据上表现变差。 |
| Regularisierung · Dropout | regularization · dropout | 正则化 · 随机失活 | 正则化限制模型复杂度以防过拟合；随机失活训练时随机丢弃神经元，是其中常用的一种。 |
| Early Stopping | early stopping | 早停 | 在验证误差开始上升时提前停止训练，避免继续过拟合，并保存最佳参数。 |
| Validierungsset | validation set | 验证集 | 从训练数据中划出、用于调参和选择模型的样本，不参与梯度更新。 |

## A.3 计算机视觉

本部分对应第 06–12 课：从像素和卷积出发，依次看迁移学习、自编码器、生成对抗网络、目标检测与图像分割。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| Pixel · Farbkanal | pixel · color channel | 像素 · 颜色通道 | 像素是图像的最小网格单元；颜色通道是其颜色分量，常见的有红绿蓝三通道。 |
| Schwellenwert | threshold | 阈值 | 按分数或像素值划界的临界值，可决定是否报警、二值化或保留检测框。 |
| Faltungsnetzwerk (CNN) | Convolutional Neural Network (CNN) | 卷积神经网络 | 用卷积核在图像上滑动提取局部特征、并让同一核在各位置共享权重的网络。 |
| Faltungskern · Filter | convolution kernel · filter | 卷积核 · 滤波器 | 小尺寸权重矩阵，在图像上滑动做加权求和，用来检测边缘、纹理等局部模式。 |
| Feature-Map | feature map | 特征图 | 卷积层输出的二维响应图，记录某种特征在图像各位置的强弱。 |
| Padding · Schrittweite (Stride) | padding · stride | 填充 · 步幅 | 填充在图像边缘补像素以免卷积后尺寸缩小；步幅是卷积核每次滑动的像素数。 |
| Pooling | pooling | 池化 | 在局部区域取最大值或平均值来降采样，缩小特征图、减少计算并保留显著特征。 |
| Transferlernen | transfer learning | 迁移学习 | 把在大数据集上预训练得到的知识迁移到新任务，减少对新数据量和算力的需求。 |
| Feinabstimmung (Fine-Tuning) | fine-tuning | 微调 | 在预训练网络上用新任务数据继续训练部分或全部层，并在末尾接上新的分类头。 |
| Autoencoder | autoencoder | 自编码器 | 由编码器和解码器组成，把输入压缩到低维潜在空间再重建，用于降维与特征学习。 |
| generatives adversarisches Netzwerk (GAN) | Generative Adversarial Network (GAN) | 生成对抗网络 | 让生成器造样本、判别器辨真假的对抗训练框架，能生成逼真的图像。 |
| Generator · Diskriminator | generator · discriminator | 生成器 · 判别器 | 生成对抗网络中把噪声变成假样本的网络，和判断样本真假的网络，二者对抗训练。 |
| Objekterkennung · Bounding Box | object detection · bounding box | 目标检测 · 边界框 | 目标检测既要判断物体类别，也要用边界框标出位置；边界框是圈住目标的矩形。 |
| Intersection over Union (IoU) · Non-Maximum Suppression (NMS) | Intersection over Union (IoU) · Non-Maximum Suppression (NMS) | 交并比 · 非极大值抑制 | 交并比衡量两框重叠程度；非极大值抑制据此删去重叠过多的候选框，只留最高分框。 |
| You Only Look Once (YOLO) | You Only Look Once (YOLO) | 单阶段目标检测模型 | 把检测当成一次回归、单次前向就输出边界框与类别的实时检测器。 |
| Bildsegmentierung | image segmentation | 图像分割 | 为图像中的每个像素分配类别或对象标签，比边界框更精细地刻画出物体形状。 |
| U-Net | U-Net | U 型分割网络 | 带跳跃连接的编码器—解码器分割网络，把浅层的空间细节与深层的语义信息结合。 |
| Dice-Koeffizient | Dice coefficient | Dice 系数 | 衡量预测掩码与真实掩码重合程度的指标，对类别不平衡的分割更稳健。 |

## A.4 自然语言处理

本部分对应第 13–20 课：从分词与词袋一路走到词嵌入、循环网络、Transformer 和大语言模型。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| Token · Tokenisierung | token · tokenization | 词元 · 分词 | 词元是模型处理的最小文本单位；分词就是把文本切成词元的预处理步骤。 |
| Bag-of-Words | bag of words (BoW) | 词袋模型 | 只统计每个词出现次数、忽略词序的文本表示，简单但会丢失语序信息。 |
| Termfrequenz–inverse Dokumentfrequenz (TF-IDF) | Term Frequency–Inverse Document Frequency (TF-IDF) | 词频—逆文档频率 | 用词在本文档中的频率乘以它在语料中的稀有程度，衡量该词对文档的重要性。 |
| Wortembedding | word embedding | 词嵌入 | 把词映射成稠密向量，让语义相近的词在向量空间中彼此靠近，可作模型输入。 |
| Word2Vec | Word2Vec | Word2Vec 模型 | 用上下文预测任务学习词向量的方法，包含连续词袋与跳字两种结构。 |
| Continuous Bag of Words (CBOW) | Continuous Bag of Words (CBOW) | 连续词袋模型 | 用中心词周围若干上下文词的向量平均来预测中心词，从而学习词嵌入。 |
| Skip-Gram | skip-gram | 跳字模型 | 用中心词预测周围上下文词的词嵌入结构，与连续词袋的预测方向正好相反。 |
| rekurrentes neuronales Netz (RNN) | Recurrent Neural Network (RNN) | 循环神经网络 | 通过隐藏状态在时间步之间传递信息、处理序列数据的神经网络。 |
| Long Short-Term Memory (LSTM) | Long Short-Term Memory (LSTM) | 长短期记忆网络 | 用输入门、遗忘门和输出门控制信息保留与遗忘，缓解梯度消失的循环网络。 |
| Teacher Forcing | teacher forcing | 教师强制 | 训练生成模型时把真实的上一个词而非模型自己的预测作为下一步输入，加快收敛。 |
| Temperatur | temperature | 温度 | 调整概率分布尖锐程度的参数：温度越低输出越保守，越高则采样越随机。 |
| Transformer | Transformer | Transformer 模型 | 完全基于自注意力、可并行处理序列的架构，加入位置编码后成为现代大模型的基础。 |
| Selbstaufmerksamkeit (Self-Attention) | self-attention | 自注意力 | 让序列中每个位置按相关性关注其他位置，从而聚合上下文的机制；可多组并行。 |
| Bidirectional Encoder Representations from Transformers (BERT) | Bidirectional Encoder Representations from Transformers (BERT) | 双向编码器表示 | 双向预训练编码器模型，能同时利用上下文，常用于文本分类与实体识别。 |
| Eigennamenerkennung (NER) · BIO-Tagging | Named Entity Recognition (NER) · BIO tagging | 命名实体识别 · BIO 标注 | 从文本中识别人名、地名、机构等实体并分类；BIO 标注把实体边界转成逐词分类。 |
| großes Sprachmodell (LLM) | Large Language Model (LLM) | 大语言模型 | 参数量大、经海量文本预训练的模型，按提示词续写或作答，也可能编造看似合理的内容。 |
| Generative Pre-trained Transformer (GPT) | Generative Pre-trained Transformer (GPT) | 生成式预训练 Transformer | 自回归地用上文依次预测下一个词元的生成式预训练模型，是许多聊天机器人的基础。 |
| Perplexität (PPL) | perplexity (PPL) | 困惑度 | 衡量语言模型预测下一个词不确定性的指标，数值越低说明模型对测试文本预测得越准。 |

## A.5 算法、智能体与伦理

本部分对应第 21–24 课：从遗传算法与强化学习，到多智能体、评估指标与负责任的人工智能。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| genetischer Algorithmus (GA) | genetic algorithm (GA) | 遗传算法 | 模拟自然选择，用选择、交叉、变异迭代改进候选解的全局搜索算法，适合难解优化问题。 |
| Chromosom · Gen | chromosome · gene | 染色体 · 基因 | 遗传算法中一个候选解编码成一条染色体，染色体上的每个位置是一个基因。 |
| Fitness-Funktion | fitness function | 适应度函数 | 给每个候选解打分，分数越高越接近目标，是选择亲本的依据。 |
| Selektion · Crossover · Mutation | selection · crossover · mutation | 选择 · 交叉 · 变异 | 选择按适应度留优；交叉交换亲本基因片段产生新解；变异随机改动基因以引入新值。 |
| Elitismus | elitism | 精英保留 | 把当代最优个体不经改变直接带入下一代，保证最优解的质量不会因随机操作退化。 |
| bestärkendes Lernen (RL) | Reinforcement Learning (RL) | 强化学习 | 智能体在环境中通过试错获得奖励，学习在什么状态下采取什么动作以最大化长期回报。 |
| Agent · Umgebung | agent · environment | 智能体 · 环境 | 智能体是感知并行动的主体；环境是它交互的外部世界，接收动作并返回新状态和奖励。 |
| Zustand · Aktion · Belohnung | state · action · reward | 状态 · 动作 · 奖励 | 状态描述当前情境，动作是智能体可选的行为，奖励是环境给出的即时反馈信号。 |
| Q-Funktion · Q-Lernen | Q-function · Q-learning | Q 函数 · Q 学习 | Q 值估计某状态下采取某动作的长期回报；Q 学习用下一状态最大 Q 值迭代更新。 |
| Deep Q-Network (DQN) | Deep Q-Network (DQN) | 深度 Q 网络 | 用神经网络近似 Q 函数的强化学习方法，常配合经验回放与目标网络稳定训练。 |
| Experience Replay · Zielnetz | experience replay · target network | 经验回放 · 目标网络 | 经验回放把旧经历存入缓冲区随机抽样；目标网络提供较稳定的目标值。 |
| Multiagentensystem (MAS) | multi-agent system (MAS) | 多智能体系统 | 多个只掌握局部信息的智能体在同一环境中交互，全局行为可能从局部规则中涌现。 |
| Emergenz | emergence | 涌现 | 个体只遵循简单的局部规则，群体层面却产生出协调有序的整体行为或模式。 |
| verantwortungsvolle KI | Responsible AI | 负责任的人工智能 | 在系统设计、部署与使用中兼顾公平、可靠、隐私、包容、透明和问责的人工智能实践。 |
| Konfusionsmatrix | confusion matrix | 混淆矩阵 | 按真实类别与预测类别统计真正例、假正例、假负例和真负例的表，是计算指标的基础。 |
| Fairness · Inklusivität | fairness · inclusiveness | 公平性 · 包容性 | 按群体检查错误率差异，避免系统性不公；并让不同能力和背景的用户都能使用系统。 |
| Transparenz · Rechenschaftspflicht | transparency · accountability | 透明度 · 问责制 | 向用户说明系统依据、数据局限与退出方式；并明确谁对结果负责、谁有权暂停系统。 |
| Datenschutz · Zuverlässigkeit | data protection · reliability | 数据保护 · 可靠性 | 只收集必需数据并限制访问；系统在数据缺失或误用时仍可靠，并能安全停止。 |

## A.6 选修：多模态与模型服务

本部分对应选修第 25、12a、X2、X3、X4 课：看图文多模态模型、云端生成与编辑，以及本地和云端模型服务的基本概念。

| 德语术语 | 英语术语 | 中文 | 简明解释 |
|---|---|---|---|
| multimodales Modell | multimodal model | 多模态模型 | 能同时处理文本、图像等多种输入形式的模型，可完成跨模态检索与匹配。 |
| Contrastive Language-Image Pre-training (CLIP) | Contrastive Language-Image Pre-training (CLIP) | 对比语言—图像预训练模型 | 用图像编码器和文本编码器把图文映射到同一向量空间、按相似度配对的模型。 |
| Bildencoder · Textencoder | image encoder · text encoder | 图像编码器 · 文本编码器 | 分别把图像与文本压缩成向量的两个网络；输出维度相同，可直接计算余弦相似度。 |
| kontrastives Lernen | contrastive learning | 对比学习 | 训练时拉近相配图文向量的方向、推远不相配的组合，让模型学会图文对应关系。 |
| Zero-Shot-Klassifikation | zero-shot classification | 零样本分类 | 不重新训练模型，直接用候选文本描述与图片的相似度给图片分类的做法。 |
| Vector Quantized Generative Adversarial Network (VQGAN) | Vector Quantized Generative Adversarial Network (VQGAN) | 矢量量化生成对抗网络 | 用离散潜在表示生成图像的模型，常与图文匹配分数配合，按文字描述调整生成结果。 |
| Text-zu-Bild | text-to-image | 文本生成图像 | 根据文字提示生成图像的任务；提示词、模型能力和预算都会影响输出质量。 |
| Bildbearbeitung · Maske | image editing · mask | 图像编辑 · 掩码 | 只修改图像指定区域的编辑方式；掩码标出允许改动的像素范围，其余部分保持不变。 |
| Rate Limit | rate limit | 速率限制 | 服务对单位时间内请求次数或生成量的上限，超出后会被拒绝或要求稍后再试。 |
| Modellgewichte · lokale Inferenz | model weights · local inference | 模型权重 · 本地推理 | 权重是训练得到的参数文件；本地推理是在本机加载权重计算输出，数据不出本机。 |
| Werkzeugaufruf (Tool Calling) | tool calling | 工具调用 | 模型提出工具名与参数，客户端核对能力清单后执行真实函数，再把结果交回模型。 |
| Deployment | deployment | 部署 | 把训练好的模型发布为可供请求调用的云端实例，决定请求交给哪个模型。 |
| Agent-Version | agent version | 智能体版本 | 记录可复用任务说明与工具配置的版本；按版本号调用才能追溯每次请求实际用的指令。 |
| Satzembedding | sentence embedding | 句向量 | 把整句话编码成一个稠密向量，语义相近的句子在向量空间中方向接近。 |
| Kosinusähnlichkeit | cosine similarity | 余弦相似度 | 两个向量夹角的余弦值，越接近 1 方向越一致，常用于词向量、句向量和图文匹配。 |

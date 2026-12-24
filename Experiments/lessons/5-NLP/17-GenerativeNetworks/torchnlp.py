# ============================================================================
# torchnlp.py —— 5-NLP 课程（14/16/17/18 课）共用的 PyTorch 训练工具集。
# 它把“加载 AG News -> 建词表 -> 编码句子 -> 组成批次 -> 训练一轮”串成一条流水线，
# 供各课的 Notebook 直接 import 使用。每个使用它的课程目录都有一份逐字节相同的副本。
#
# 两条典型数据路径：
#   A. 普通批处理（padify，固定长度补 0，用于普通 RNN/MLP/Transformer）：
#        DataLoader -> (labels, features) -> train_epoch
#        其中 labels 形状 (B,)，features 形状 (B, L)，L 是本批最长句子的词元数；
#        features 中 0 是 '<pad>' 的编号，由模型里的 padding_idx 忽略。
#   B. 变长打包（offsetify，把所有句子首尾相接成一条长序列，用于词嵌入/RNN 打包）：
#        DataLoader -> (labels, text, off) -> train_epoch_emb
#        其中 text 形状 (total_tokens,)，off 形状 (B,) 是每句在 text 中的起始位置；
#        use_pack_sequence=True 时模型内部会用 pack_padded_sequence 处理变长序列。
# ============================================================================
import builtins  # 上游保留的导入（本文件未直接使用），不影响功能
import torch
import collections  # collections.Counter 用来统计词频
import os  # 上游保留的导入（本文件未直接使用）
# 从同目录的 nlpdata.py 导入纯 Python 的数据工具：数据集加载、分词、n-gram 生成、词表构造。
# 注意：必须能 import nlpdata，所以运行时当前目录/工作路径要包含本课目录（Notebook 就在该目录里）。
from nlpdata import load_ag_news, get_tokenizer, ngrams_iterator, make_vocab

# 设备选择：有 NVIDIA GPU 且装好 CUDA 版 PyTorch 就用 'cuda'，否则用 'cpu'。
# 之后所有张量、模型、损失函数都要放到同一个 device 上，否则会报“张量不在同一设备”的错。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模块级全局变量：当前词表（load_dataset 之后才有值）和默认分词器。
# 默认分词器在 import 时就创建好，后面 encode/padify 的默认参数会引用它。
vocab = None
tokenizer = get_tokenizer('basic_english')


# 加载 AG News 数据集并构建词表。参数 ngrams 控制是否把 2-gram、3-gram...也当作词元加入词表
# （例如 ngrams=2 时 "new york" 也会成为一个独立词元）；min_freq 是入词表的最低词频。
# 返回值：(train_dataset, test_dataset, classes, vocab)
#   train/test_dataset：[(标签 1..4, 文本字符串), ...]，各约 12 万 / 7600 条；
#   classes：4 个类别名（字符串列表）；vocab：nlpdata.Vocab，编号 0 是 '<pad>'、1 是 '<unk>'。
# 副作用：给模块全局变量 vocab 赋值，后续 encode/padify 默认使用它。
def load_dataset(ngrams=1,min_freq=1):
    global vocab, tokenizer  # 声明要修改模块级全局变量，而不是创建同名局部变量
    print("Loading dataset...")
    # 从 ./data/ag_news/ 读取；首次运行会下载并校验 SHA-256，之后直接复用本地缓存
    train_dataset, test_dataset = load_ag_news(root='./data')
    classes = ['World', 'Sports', 'Business', 'Sci/Tech']  # 标签 1..4 对应下标 0..3 的顺序
    print('Building vocab...')
    counter = collections.Counter()  # 词元 -> 出现次数的计数器
    # 只用训练集统计词频：测试集里的词不应影响词表，否则等于偷看了测试数据（数据泄漏）。
    for (label, line) in train_dataset:
        # tokenizer(line) 把整句切成词元列表；ngrams_iterator 再把它展开成 1-gram..ngrams-gram；
        # counter.update 逐项累加频次（对列表/生成器都会逐元素计数）。
        counter.update(ngrams_iterator(tokenizer(line),ngrams=ngrams))
    # 构造词表：保留频次 >= min_freq 的词元；'<pad>'（填充）排 0 号、'<unk>'（未登录词）排 1 号。
    # 特殊词元无论频次多少都会被保留，且排在最前面，所以编号 0/1 的含义永远不变。
    vocab = make_vocab(counter, min_freq=min_freq, specials=['<pad>', '<unk>'])
    return train_dataset,test_dataset,classes,vocab


# 缓存：词表对象 -> 它的“词元到编号”字典。每次 encode 都取 stoi；若每次都重建字典会很慢，
# 所以按词表对象缓存。Vocab 对象默认按身份哈希（可作字典键），不同词表不会串用缓存。
stoi_hash = {}

# 把一句文本 x 编码成整数编号列表。参数：
#   x：原始字符串（例如一条新闻标题+摘要）；
#   voc：使用哪个词表，None 表示用全局 vocab（需先调用 load_dataset）；
#   unk：未登录词的替换编号，None 表示自动查词表里的 '<unk>'；
#   tokenizer：切词函数，默认 basic_english；
# 返回 list[int]，长度等于分词后的词元数；词表里没有且 unk 也为 None 的未知词会抛 ValueError。
# 容错设计：同时支持 nlpdata.Vocab（有 get_stoi 方法）和 GloVe 风格对象（有 stoi 属性）。
def encode(x,voc=None,unk=None,tokenizer=tokenizer):
    global stoi_hash
    v = vocab if voc is None else voc  # 决定用传入的词表还是全局词表
    if v in stoi_hash.keys():
        stoi = stoi_hash[v]  # 命中缓存：直接取出“词元 -> 编号”字典
    else:
        # Accept vocabularies with a get_stoi() method (see nlpdata.Vocab) and GloVe-style objects with a stoi dictionary
        # 两种词表接口的兼容处理：nlpdata.Vocab 用 get_stoi() 返回副本，GloVe 风格对象直接有 .stoi 字典。
        if hasattr(v, 'get_stoi'):
            stoi = v.get_stoi()
        else:
            stoi = v.stoi
        stoi_hash[v]=stoi  # 写入缓存，下次同一词表可直接复用
    if unk is None:
        unk = stoi.get('<unk>')  # 自动找 '<unk>' 的编号；词表没有它时得到 None
    result = []
    for token in tokenizer(x):
        if token in stoi:
            result.append(stoi[token])  # 认识的词：查表得到编号
        elif unk is not None:
            result.append(unk)  # 不认识的词：统一替换成 <unk> 的编号（通常是 1）
        else:
            # 既没有该词也没有 <unk>：直接报错，提醒调用方补 unk 参数并同步扩大嵌入层
            raise ValueError("Vocabulary has no <unk> token. Pass encode(..., unk=index) and add a matching row to your embedding layer.")
    return result


# 把“一个批次的平均损失”换算成“整个批次的总损失”，使训练循环里
# total_loss / count 始终等于“每个样本的平均损失”。
# 原因：PyTorch 的 CrossEntropyLoss 默认 reduction='mean'，loss.item() 已经是批内平均，
# 直接累加会随批次大小变化、且不能直接除以样本总数；乘 batch_size 回到总和就一致了。
# 参数：loss 是标量张量；loss_fn 是损失函数（读它的 reduction 属性）；batch_size 是本批样本数。
# 返回：float（该批的总损失）。若损失函数既不是 mean 也不是 sum 则抛 ValueError。
def _batch_loss_total(loss, loss_fn, batch_size):
    """Return the batch's total loss, so that total_loss / count is the average loss per example."""
    reduction = getattr(loss_fn, 'reduction', 'mean')  # 默认按 'mean' 处理没有该属性的自定义损失
    if reduction == 'mean':
        return loss.item() * batch_size  # 平均值 × 样本数 = 总和
    if reduction == 'sum':
        return loss.item()  # 已经是总和，直接用
    raise ValueError("Loss reporting requires a scalar loss with mean or sum reduction.")


# 训练一轮（一个 epoch），适用于“定长填充”的批次（dataloader 产出 (labels, features)）。
# 参数：
#   net：PyTorch 模型，接收 features 返回形状 (B, 类别数) 的 logits；
#   dataloader：产出 (labels, features) 的批次迭代器，features 形状 (B, L)、标签为 0 起类别下标；
#   lr：学习率（只有未传 optimizer 时才用来新建 Adam 优化器）；
#   optimizer：自定义优化器，None 则用 torch.optim.Adam(net.parameters(), lr=lr)；
#   loss_fn：损失函数，默认交叉熵 CrossEntropyLoss（内部会对 logits 做 softmax，再取正确类别的负对数）；
#   epoch_size：若给定，看过的样本数超过它就提前结束本轮（用来做快速实验）；
#   report_freq：每多少个批次打印一次累计准确率。
# 返回 (平均损失, 准确率)，均为 Python float；准确率按样本（而不是按词元）统计。
def train_epoch(net,dataloader,lr=0.01,optimizer=None,loss_fn = torch.nn.CrossEntropyLoss(),epoch_size=None, report_freq=200):
    optimizer = optimizer or torch.optim.Adam(net.parameters(),lr=lr)  # 没传优化器就现建一个 Adam
    loss_fn = loss_fn.to(device)  # 损失函数（可能含权重）也放到对应设备
    net.train()  # 切到训练模式：启用 dropout / BatchNorm 的训练行为
    total_loss,acc,count,i = 0,0,0,0  # 累计总损失、累计正确数、累计样本数、批次计数器
    for labels,features in dataloader:
        optimizer.zero_grad()  # 清空上一步的梯度，否则梯度会累加（PyTorch 默认不清零）
        features, labels = features.to(device), labels.to(device)  # 数据搬到与模型同一设备
        out = net(features)  # 前向传播：out 形状 (B, 类别数)，是未归一化的分数 logits
        loss = loss_fn(out,labels) #cross_entropy(out,labels)  # 计算批内平均交叉熵损失（标量）
        loss.backward()  # 反向传播：对每个参数求梯度
        optimizer.step()  # 按梯度更新参数（Adam 会自适应调整每个参数步长）
        total_loss += _batch_loss_total(loss, loss_fn, len(labels))  # 累加“本批总损失”
        _,predicted = torch.max(out,1)  # 沿类别维取最大值：第 1 个返回值是分数，第 2 个是预测类别下标
        acc+=(predicted==labels).sum()  # 本批预测正确的样本数（标量张量，留在原设备上避免反复同步）
        count+=len(labels)  # 累计已处理的样本数
        i+=1  # 批次数加一
        if i%report_freq==0:
            print(f"{count}: acc={acc.item()/count}")  # 每隔 report_freq 批汇报一次累计准确率
        if epoch_size and count>epoch_size:
            break  # 达到设定的样本上限就提前结束本轮（最后一轮可能略超 epoch_size）
    # 平均损失 = 累计总损失 / 样本数；准确率 = 累计正确数 / 样本数。
    # 注意：返回 total_loss/count 而不是 total_loss/i，否则不同批大小的权重会算错。
    return total_loss/count, acc.item()/count


# 把一批样本（变长文本）整理成“定长填充”的两个张量，供普通 RNN/Transformer 使用。
# 参数 b：长度 batch_size 的列表，每个元素是 (标签 1..4, 文本字符串)；
#   voc/tokenizer 透传给 encode，决定词表与切词方式。
# 返回 (labels, features)：
#   labels：LongTensor，形状 (B,)，值是 标签-1（变成 0..3 的类别下标，因为 CrossEntropy 要求 0 起）；
#   features：LongTensor，形状 (B, L)，L = 本批最长句子的词元数；
#             短句在右侧用 0 补齐（0 是 '<pad>' 的编号），模型需用 padding_idx=0 或 mask 忽略它们。
def padify(b,voc=None,tokenizer=tokenizer):
    # b is the list of tuples of length batch_size
    #   - first element of a tuple = label, 
    #   - second = feature (text sequence)
    # build vectorized sequence
    # 第一步：把每条文本分别编码成整数列表 v，得到长度不一的 list[list[int]]
    v = [encode(x[1],voc=voc,tokenizer=tokenizer) for x in b]
    # compute max length of a sequence in this minibatch
    # 第二步：算出本批最长序列的长度 l，所有句子都向右补 0 到这个长度。
    l = max(map(len,v))
    return ( # tuple of two tensors - labels and features
        # 标签张量：x[0] 是 1..4，减 1 后变成 0..3 的类别下标，类型为 64 位整数
        torch.LongTensor([t[0]-1 for t in b]),
        # 特征张量：每个句子先转成 1 维张量，右边补 l-len(t) 个 0（mode='constant', value=0），
        # 再用 torch.stack 沿新维度堆成 (B, L)。拼错或长度不一致时 stack 会报错，可当作形状检查。
        torch.stack([torch.nn.functional.pad(torch.tensor(t),(0,l-len(t)),mode='constant',value=0) for t in v])
    )


# 把一批样本整理成“变长拼接”的三元组，供需要打包序列（pack_padded_sequence）的模型使用。
# 与 padify 的区别：不做填充、不浪费计算，而是把所有句子首尾相接成一条长向量。
# 参数 b：[(标签 1..4, 文本字符串), ...]；voc 透传给 encode。
# 返回 (labels, text, o)：
#   labels：LongTensor，形状 (B,)，值 = 标签 - 1（0..3）；
#   text：LongTensor，形状 (total_tokens,)，所有句子编码后的编号首尾相接；
#   o：LongTensor，形状 (B,)，每句在 text 中的起始下标（offsets），第 0 句为 0。
# 注意：这里没有显式传长度，长度 = 相邻 offset 之差（最后一句 = len(text) - o[-1]）。
def offsetify(b,voc=None):
    # first, compute data tensor from all sequences
    # 逐条编码并转成张量；x 是 list[Tensor]，每个元素是一句的编号序列（长度可以不同）
    x = [torch.tensor(encode(t[1],voc=voc)) for t in b]
    # now, compute the offsets by accumulating the tensor of sequence lengths
    # 先在长度列表前补一个 0，得到 [0, len0, len1, ...]；去掉最后一个元素后做累加，
    # 得到 [0, len0, len0+len1, ...]：正是每句的起始下标。
    o = [0] + [len(t) for t in x]
    o = torch.tensor(o[:-1]).cumsum(dim=0)
    return ( 
        torch.LongTensor([t[0]-1 for t in b]), # labels  # 标签转成 0..3 的类别下标
        torch.cat(x), # text  # 把各句编号张量沿第 0 维拼成一条长向量（变长，无填充）
        o  # 每句的起始偏移量，形状 (B,)，供模型切分或 pack_padded_sequence 使用
    )


# 训练一轮（一个 epoch），适用于“变长拼接”的批次（dataloader 产出 (labels, text, off)）。
# 与 train_epoch 的区别在于前向调用：net(text, off) 接收长向量 + 偏移量，
# 模型内部自己做嵌入、切分/打包、池化后再分类（常见于 14-Embeddings、16/17/18 课）。
# 参数含义：
#   net：模型，forward 签名 (text, off)，输出 logits 形状 (B, 类别数)；
#   use_pack_sequence：True 时把 offsets 留在 CPU——因为 PyTorch 的 pack_padded_sequence
#     要求 lengths 必须是 CPU 上的整数张量；False 时 offsets 跟其它张量一起搬到 GPU/CPU 设备；
#   其余 lr/optimizer/loss_fn/epoch_size/report_freq 与 train_epoch 完全一致。
# 返回 (平均损失, 准确率)。
def train_epoch_emb(net,dataloader,lr=0.01,optimizer=None,loss_fn = torch.nn.CrossEntropyLoss(),epoch_size=None, report_freq=200,use_pack_sequence=False):
    optimizer = optimizer or torch.optim.Adam(net.parameters(),lr=lr)  # 未指定优化器时新建 Adam
    loss_fn = loss_fn.to(device)  # 损失函数搬到计算设备
    net.train()  # 训练模式
    total_loss,acc,count,i = 0,0,0,0  # 累计总损失、正确数、样本数、批次数
    for labels,text,off in dataloader:
        optimizer.zero_grad()  # 梯度清零
        labels,text = labels.to(device), text.to(device)  # 标签与拼接后的长向量搬到设备
        if use_pack_sequence:
            off = off.to('cpu')  # 打包序列时 lengths/offsets 必须在 CPU（张量索引/元数据也用得到）
        else:
            off = off.to(device)  # 不打包时 offsets 参与设备上的索引运算，跟模型放在同一设备
        out = net(text, off)  # 前向：模型把长向量按 offsets 还原成 B 条句子并分类，out 形状 (B, 类别数)
        loss = loss_fn(out,labels) #cross_entropy(out,labels)  # 批内平均交叉熵损失
        loss.backward()  # 求梯度
        optimizer.step()  # 更新参数
        total_loss += _batch_loss_total(loss, loss_fn, len(labels))  # 把批平均损失换算成批总损失再累加
        _,predicted = torch.max(out,1)  # 取每行最大 logit 的下标作为预测类别
        acc+=(predicted==labels).sum()  # 累计预测正确的样本数
        count+=len(labels)  # 累计样本数
        i+=1  # 批次数加一
        if i%report_freq==0:
            print(f"{count}: acc={acc.item()/count}")  # 定期汇报累计准确率
        if epoch_size and count>epoch_size:
            break  # 达到样本上限提前结束本轮
    return total_loss/count, acc.item()/count  # (平均损失, 准确率)

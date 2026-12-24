"""Lightweight regression tests for the NLP lessons.

They need only Python and NumPy (no PyTorch, TensorFlow or datasets). To run them, change to
the lessons/5-NLP folder and use: python -m unittest test_nlp_regressions -v
"""

# 整格说明：本文件是纯离线回归测试，只用 Python 标准库与 NumPy（不导入 PyTorch / TensorFlow，也不下载数据），
# 验证 4 份 torchnlp.py 的辅助函数、NER notebook 的数据划分/掩码处理，以及 GloVe 初始化的边界行为。
# 运行方式见模块 docstring：在 lessons/5-NLP 目录下执行 python -m unittest test_nlp_regressions -v。
import ast
import contextlib
import json
import pathlib
import unittest
from types import SimpleNamespace

import numpy as np


# ROOT：本测试文件所在目录（5-NLP）；下面用它定位各课目录里的 torchnlp.py 与 notebook。
ROOT = pathlib.Path(__file__).parent
# HELPERS：需要检查的 4 份 torchnlp.py 路径（14-Embeddings、16-RNN、17-GenerativeNetworks、18-Transformers）；这些副本内容一致，每个相关测试都会逐一测试它们。
HELPERS = [
    ROOT / lesson / "torchnlp.py"
    for lesson in ("14-Embeddings", "16-RNN", "17-GenerativeNetworks", "18-Transformers")
]


# 测试替身之一：Scalar 模拟标量张量，支持 .item() / .backward() / 加法，用来在不导入 torch 的情况下驱动训练循环里的损失累加逻辑。
class Scalar:
    # 保存标量数值。
    def __init__(self, value):
        self.value = value

    # 模拟 Tensor.item()：返回 Python 数值。
    def item(self):
        return self.value

    # 模拟 Tensor.backward()：桩函数，调用即通过（这里不需要真实反向传播）。
    def backward(self):
        pass

    # 支持 sum() 累加：Python 的 sum 从 0 开始，0 + Scalar 会走 __radd__，返回新的 Scalar。
    def __radd__(self, other):
        return Scalar(other + self.value)

    # Scalar + Scalar：返回新的 Scalar，让训练循环里 total_loss += loss 能持续累加。
    def __add__(self, other):
        return Scalar(self.value + other.value)


# Vector 模拟标签/预测张量：记录列表 values，支持 len、.to(device)、逐元素比较和 .sum()，用于检验训练循环的正确数统计。
class Vector:
    # 保存列表 values。
    def __init__(self, values):
        self.values = values

    # 返回元素个数，驱动 len(labels) 等写法。
    def __len__(self):
        return len(self.values)

    # 模拟 .to(device)：原样返回自身。
    def to(self, device):
        return self

    # 逐元素比较：返回新的 Vector，元素是布尔值（模拟张量比较得到布尔张量）。
    def __eq__(self, other):
        return Vector([a == b for a, b in zip(self.values, other.values)])

    # 求和并包成 Scalar，模拟 (predicted == labels).sum()。
    def sum(self):
        return Scalar(sum(self.values))


# Loss 模拟损失函数：带 reduction 属性（'mean' 或 'sum'）；__call__ 根据 output.losses 求和，并按 reduction 决定是否除以样本数。
class Loss:
    # 记录 reduction 方式（默认 'mean'）。
    def __init__(self, reduction="mean"):
        self.reduction = reduction

    # 模拟 .to(device)：原样返回自身。
    def to(self, device):
        return self

    # 计算批损失：把 output.losses 求和；mean 模式除以样本数 len(labels)，sum 模式直接返回总和。
    def __call__(self, output, labels):
        total = sum(output.losses)
        return Scalar(total / len(labels) if self.reduction == "mean" else total)


# Model 模拟模型：只有空的 train() 与直通 __call__，让训练循环能跑通且不依赖真实网络。
class Model:
    # 模拟 net.train()：桩函数。
    def train(self):
        pass

    # 模拟前向：直接返回 features（features 本身就是带 losses/predictions 属性的对象）。
    def __call__(self, features, *args):
        return features


# Optimizer 模拟优化器：zero_grad() / step() 都是空操作。
class Optimizer:
    # 模拟清空梯度：桩函数。
    def zero_grad(self):
        pass

    # 模拟参数更新：桩函数。
    def step(self):
        pass


# helper_namespace(path)：只从指定 torchnlp.py 抽取 4 个函数（encode、_batch_loss_total、train_epoch、train_epoch_emb）的源码，在隔离命名空间里执行；
# 用极简的 fake torch（torch.nn.CrossEntropyLoss=Loss、torch.max 返回 (None, Vector(predictions))）驱动它们，从而无需安装或导入真实 PyTorch。
def helper_namespace(path):
    # 把源文件解析成 AST。
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # 想要抽取的函数名集合（训练循环依赖的辅助函数一并在内）。
    names = {"encode", "_batch_loss_total", "train_epoch", "train_epoch_emb"}
    # 只保留模块顶层、名字在集合内的函数定义节点（不执行模块其它 import/常量）。
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    # 构造 fake torch 命名空间：
    torch = SimpleNamespace(
        # nn.CrossEntropyLoss 指向 Loss 类；
        nn=SimpleNamespace(CrossEntropyLoss=Loss),
        # torch.max(output, dim) 返回 (最大值占位 None, Vector 预测下标)，训练循环只取第二项。
        max=lambda output, dim: (None, Vector(output.predictions)),
    )
    # 基础命名空间：device='cpu'、tokenizer=str.split、vocab=None、stoi_hash={}，供抽取的函数引用。
    ns = {"torch": torch, "device": "cpu", "tokenizer": str.split, "vocab": None, "stoi_hash": {}}
    # 只编译并执行抽取到的函数定义，执行结果写入 ns。
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), ns)
    # 返回包含这些函数的命名空间供测试调用。
    return ns


# Vocabulary 模拟词表：只实现 get_stoi() 返回“词 -> 下标”映射，供 encode 等函数查询。
class Vocabulary:
    # 保存 mapping 字典。
    def __init__(self, mapping):
        self.mapping = mapping

    # 返回词到下标映射。
    def get_stoi(self):
        return self.mapping


# HelperTests：验证 4 份 torchnlp.py 里共享辅助函数的行为——未登录词处理、按样本加权平均损失、词表特殊词元下标。
class HelperTests(unittest.TestCase):
    # test_unknown_tokens_are_not_confused_with_real_words：验证 encode 对未登录词的处理不会和真实词混淆：
    # - 使用本地词表时，缺失的词映射到 <unk> 的下标；
    # - 使用外部词表（带 stoi、可哈希的 GloVe 对象）且显式传 unk=2 时，缺失词映射到 2 而不是 0（0 是真实词 'first' 的下标——把 OOV 误当 0 就会和真实词混淆）；
    # - 外部词表没有 <unk> 且没传 unk 时应抛 ValueError 提示。
    def test_unknown_tokens_are_not_confused_with_real_words(self):
        # 对 4 份 torchnlp.py 逐份测试。
        for path in HELPERS:
            # subTest 标注是哪个文件失败。
            with self.subTest(path=path):
                # 抽取辅助函数到 ns。
                ns = helper_namespace(path)
                # 构造本地词表：<pad>=0、<unk>=1、known=2。
                vocab = Vocabulary({"<pad>": 0, "<unk>": 1, "known": 2})
                # 'known missing' 编码为 [2, 1]：known 查表得 2，missing 不在词表走 <unk>=1。
                self.assertEqual(ns["encode"]("known missing", voc=vocab), [2, 1])
                # 构造外部词表：stoi 中 'first'=0、'other'=1（注意 0 是真实词的下标，不能当 OOV 默认值）。
                external = SimpleNamespace(stoi={"first": 0, "other": 1})
                # 原注释：真实 GloVe 对象可哈希而 SimpleNamespace 不可哈希，所以下面动态建一个可哈希的 External 类来模拟真实对象。
                # The actual GloVe object is hashable, unlike SimpleNamespace.
                # 用 type 动态创建可哈希的小类 External，只带 stoi 属性。
                external = type("External", (), {"stoi": external.stoi})()
                # 'first missing' 中 first 已知为 0，missing 应映射到显式传入的 unk=2 → [0, 2]。
                self.assertEqual(ns["encode"]("first missing", voc=external, unk=2), [0, 2])
                # 外部词表没有 <unk> 映射且不传 unk：应抛 ValueError，错误消息包含 'no <unk>'。
                with self.assertRaisesRegex(ValueError, "no <unk>"):
                    # assertRaisesRegex 用正则匹配异常消息，确保错误原因清晰可诊断。
                    ns["encode"]("missing", voc=external)

    # test_batch_means_and_sums_produce_sample_weighted_loss：验证 train_epoch 与 train_epoch_emb 在 loss_fn 的 reduction 为 'mean' 或 'sum' 时，
    # 都能把批损失累积成“按样本加权”的总损失并算出准确率。
    # 数据：批 1 有 2 个样本、损失 [1, 3]；批 2 有 1 个样本、损失 [9]；总损失 1+3+9=13、总样本 3 → 平均损失 13/3；预测正确 2 个 → 准确率 2/3。
    def test_batch_means_and_sums_produce_sample_weighted_loss(self):
        # 对 4 份 torchnlp.py。
        for path in HELPERS:
            # 分别测试两个训练循环函数。
            for name in ("train_epoch", "train_epoch_emb"):
                # 分别测试 mean 与 sum 两种 reduction（验证 _batch_loss_total 的换算逻辑）。
                for reduction in ("mean", "sum"):
                    # subTest 标明文件、函数、reduction，便于定位失败。
                    with self.subTest(path=path, function=name, reduction=reduction):
                        # 加载辅助函数。
                        ns = helper_namespace(path)
                        # 第一批：2 个样本，损失 1+3=4，预测 [0, 1]。
                        first = SimpleNamespace(losses=[1, 3], predictions=[0, 1])
                        # 第二批：1 个样本，损失 9，预测 [1]。
                        second = SimpleNamespace(losses=[9], predictions=[1])
                        # pairs：每批 (标签 Vector, 批次结果对象)；train_epoch 按 (labels, features) 解包，这里 features 就是带 losses/predictions 的对象。
                        pairs = [(Vector([0, 1]), first), (Vector([0]), second)]
                        # train_epoch_emb 需要三元组 (labels, features, third)：每对后面补一个 Vector([0]) 占位。
                        if name == "train_epoch_emb":
                            # 把每对扩展为三元组，第三项占位 Vector([0])。
                            pairs = [(labels, features, Vector([0])) for labels, features in pairs]
                        # 原注释：features 需要模拟张量的 .to(device)。
                        # Features mimic tensors with a device transfer.
                        # 遍历每批，取 labels 与 features（其余项忽略）。
                        for _, features, *_ in pairs:
                            # 给 features 挂一个返回自身的 to 方法（模拟设备搬运）。
                            features.to = lambda device, features=features: features
                        # 调用被测试的训练循环：Model() 直通模型、Optimizer() 空优化器、Loss(reduction) 作为损失函数；
                        loss, accuracy = ns[name](
                            # 第二个位置参数传 pairs 当 dataloader。
                            Model(), pairs, optimizer=Optimizer(), loss_fn=Loss(reduction)
                        # 返回 (平均损失, 准确率)。
                        )
                        # 无论 reduction 是 mean 还是 sum，平均损失都应为 13/3：说明批损失先被还原成总损失，再按总样本数平均（若直接累加批均值会得到 (2+9)/2=5.5）。
                        self.assertAlmostEqual(loss, 13 / 3)
                        # 准确率 = 预测正确的 2 个 / 总样本 3。
                        self.assertAlmostEqual(accuracy, 2 / 3)

    # test_dataset_vocabulary_reserves_distinct_special_ids：验证每份 torchnlp.py 的 load_dataset 在构建词表时，把 <pad> 与 <unk> 放在两个不同的保留下标（0 与 1），不会互相覆盖或与真实词冲突。
    def test_dataset_vocabulary_reserves_distinct_special_ids(self):
        # 对 4 份文件。
        for path in HELPERS:
            # subTest 标注文件。
            with self.subTest(path=path):
                # 解析 AST 以取出 load_dataset 函数。
                tree = ast.parse(path.read_text(encoding="utf-8"))
                # 找到顶层名为 load_dataset 的函数定义。
                load = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_dataset")
                # 替身 build_vocab：按 specials 顺序 + counter 中词的顺序分配下标，模拟真实 make_vocab 保留特殊词元的行为。
                def build_vocab(counter, min_freq, specials):
                    # 返回 Vocabulary({词: 下标})。
                    return Vocabulary({word: i for i, word in enumerate(specials + list(counter))})
                # 局部导入 collections 供 load_dataset 内部使用。
                import collections
                # 拼装隔离命名空间：
                ns = {
                    # collections 模块（Counter 计数）；
                    "collections": collections,
                    # 分词器用 str.split；
                    "tokenizer": str.split,
                    # 假 load_ag_news：训练、测试各 1 条样本，内容足够触发词表构建；
                    "load_ag_news": lambda root: ([(1, "known word")], [(1, "unknown")]),
                    # ngrams_iterator 透传词元（忽略 ngrams 参数）；
                    "ngrams_iterator": lambda tokens, ngrams: tokens,
                    # make_vocab 用上面的 build_vocab 替身。
                    "make_vocab": build_vocab,
                }
                # 只执行 load_dataset 这一个函数定义。
                exec(compile(ast.Module(body=[load], type_ignores=[]), str(path), "exec"), ns)
                # 调用 load_dataset()，取返回元组的第 4 项（下标 3）即词表。
                vocab = ns["load_dataset"]()[3]
                # 断言 <pad> 的下标为 0。
                self.assertEqual(vocab.get_stoi()["<pad>"], 0)
                # 断言 <unk> 的下标为 1——两者不同，未登录词不会覆盖到 padding 上。
                self.assertEqual(vocab.get_stoi()["<unk>"], 1)


# The tests below select notebook code cells by index (NER-TF.ipynb and EmbeddingsPyTorch.ipynb).
# If you insert or delete cells in those notebooks, update the indexes used here.
# notebook_cell(path, index)：读取 notebook JSON，返回第 index 个单元格（cells[index]，0 起始，含 markdown 与代码格）的源码拼接字符串，让测试可以直接 exec 指定代码格。
def notebook_cell(path, index):
    # 读入 notebook 文件并解析 JSON。
    notebook = json.loads(path.read_text(encoding="utf-8"))
    # 把选中单元格的 source 行列表拼成一个字符串返回。
    return "".join(notebook["cells"][index]["source"])


# pad_sequences(sequences, maxlen, padding, truncating)：用 NumPy 手写 Keras pad_sequences 的“后置截断/后置补齐”版本作为测试替身；仅支持 padding=truncating='post'，其它模式直接断言失败。
def pad_sequences(sequences, maxlen, padding, truncating):
    # 断言只支持 post 方式，防止 notebook 改成 pre 后测试静默失真。
    assert padding == truncating == "post"
    # 每行先截到 maxlen，再在右侧补 0 到 maxlen，最后堆成二维数组。
    return np.array([list(seq[:maxlen]) + [0] * max(0, maxlen - len(seq)) for seq in sequences])


# NerTests：验证 19-NER/NER-TF.ipynb 的数据划分、掩码权重与验证集标签逻辑——只用训练集建词表、测试集未登录词映射到 UNK、padding 位置权重为 0、不泄漏测试集。
class NerTests(unittest.TestCase):
    # test_sentence_split_train_only_vocab_and_padding_weights：执行 NER-TF.ipynb 的第 8、12、14 个代码格（0 起始索引），验证：
    # - 训练/测试索引互不相交，且随机划分种子固定、可复现；
    # - 词表只用训练集构建，所以测试集里的词全部映射为 UNK；
    # - 掩码权重与 PAD_ID 对应，且训练/测试的 X、Y 行确实取自对应划分（防止把训练/测试数据对调）。
    def test_sentence_split_train_only_vocab_and_padding_weights(self):
        # 定位 NER-TF.ipynb。
        path = ROOT / "19-NER" / "NER-TF.ipynb"
        # 原注释：每个句子用一个唯一词，所以测试集（留出集）里的所有词必然映射为 UNK。
        # Each sentence has a unique word, so all held-out words must map to UNK.
        # 构造 10 个句子：第 i 句重复长度 1+i%3 的同一个词 word{i}。
        words = [[f"word{i}"] * (1 + i % 3) for i in range(10)]
        # 所有词的标签都是 'O'（非实体）。
        tags = [["O"] * len(sentence) for sentence in words]
        # 构造 Keras 替身：只提供 preprocessing.sequence.pad_sequences，指向上面手写的 pad_sequences。
        keras = SimpleNamespace(preprocessing=SimpleNamespace(sequence=SimpleNamespace(pad_sequences=pad_sequences)))
        # 隔离命名空间：np、keras、原始数据 X/Y、标签映射 tag2id（只有 O->0）。
        ns = {"np": np, "keras": keras, "X": words, "Y": tags, "tag2id": {"O": 0}}
        # 按顺序执行 notebook 第 8、12、14 格：后面的格依赖前面格的变量，所以共享同一 ns 依次 exec。
        for index in (8, 12, 14):
            exec(notebook_cell(path, index), ns)
        # 测试集约占 20%：10 句 → 2 句。
        self.assertEqual(len(ns["test_indices"]), 2)
        # 训练/测试索引集合没有交集，确保没有数据泄漏。
        self.assertFalse(set(ns["train_indices"]) & set(ns["test_indices"]))
        # 对每个测试集样本 i：
        for i in ns["test_indices"]:
            # 测试集词的编号全部是 UNK_ID（因为词表只见过训练集里的词）。
            self.assertEqual(ns["Xv"][i], [ns["UNK_ID"]] * len(words[i]))
        # 分别检查训练集与测试集。
        for data, weights in ((ns["X_train"], ns["train_weights"]), (ns["X_test"], ns["test_weights"])):
            # 掩码权重应逐元素等于 (数据 != PAD_ID)：真实词为 1、padding 为 0。
            np.testing.assert_array_equal(weights, data != ns["PAD_ID"])
        # 每行至少有一个非 padding 词元（权重和 > 0），保证没有整行 padding 的无效样本。
        self.assertTrue(np.all(ns["train_weights"].sum(axis=1) > 0))
        # 原注释：下面检查行确实来自对应划分——只检查权重无法发现把训练/测试对调的错误。
        # Rows must come from the matching split; swapping train and test would still satisfy the weight checks above.
        # 分别对 train、test 两个划分：
        for name, indices in (("train", ns["train_indices"]), ("test", ns["test_indices"])):
            # X_train / X_test 必须逐元素等于 X_data 按对应索引取出的行。
            np.testing.assert_array_equal(ns[f"X_{name}"], ns["X_data"][indices])
            # Y_train / Y_test 同理取自 Y_data 的对应索引。
            np.testing.assert_array_equal(ns[f"Y_{name}"], ns["Y_data"][indices])
        # 保存第一次运行得到的测试索引副本。
        first_split = ns["test_indices"].copy()
        # 重新执行第 12 格（数据划分格）。
        exec(notebook_cell(path, 12), ns)
        # 第二次得到的测试索引应与第一次完全相同，说明随机种子固定、划分可复现。
        np.testing.assert_array_equal(first_split, ns["test_indices"])

    # test_training_and_evaluation_use_masks_as_weights：执行 NER-TF.ipynb 第 16、18 格，验证：
    # - 模型第一层 Embedding 开启 mask_zero=True；
    # - compile 时使用了 weighted_metrics；
    # - fit / evaluate 分别把 train_weights / test_weights 作为 sample_weight 传入，且训练/测试数据没有对调；
    # - evaluate 时 return_dict=True，以便返回字典形式的指标。
    def test_training_and_evaluation_use_masks_as_weights(self):
        # 定位 NER-TF.ipynb。
        path = ROOT / "19-NER" / "NER-TF.ipynb"
        # calls 字典记录替身模型收到的全部调用参数。
        calls = {}

        # FakeModel：模拟 keras.Sequential，记录构造时的各层与 compile/fit/evaluate 的参数，不真正训练。
        class FakeModel:
            # __init__：记录传入的层列表。
            def __init__(self, layers):
                calls["layers"] = layers

            # compile：记录关键字参数（检查 weighted_metrics 是否传入）。
            def compile(self, **kwargs):
                calls["compile"] = kwargs

            # summary：空实现。
            def summary(self):
                pass

            # fit：记录训练数据与 sample_weight（训练掩码）。
            def fit(self, x, y, **kwargs):
                calls["train_data"] = (x, y)
                calls["train_weights"] = kwargs["sample_weight"]

            # evaluate：记录测试数据与 sample_weight，并记录 return_dict；返回假指标字典。
            def evaluate(self, x, y, **kwargs):
                calls["test_data"] = (x, y)
                calls["test_weights"] = kwargs["sample_weight"]
                self.assert_return_dict = kwargs["return_dict"]
                return {"token_accuracy": 0.5}

        # layer(name)：生成一个替身层工厂，调用时返回 (name, args, kwargs) 便于检查传入参数（如 Embedding 的 mask_zero）。
        def layer(name):
            # lambda 返回记录三元组，*args / **kwargs 原样保存。
            return lambda *args, **kwargs: (name, args, kwargs)

        # 构造 keras 替身：models.Sequential 指向 FakeModel；
        keras = SimpleNamespace(
            # layers 命名空间提供 Embedding / Bidirectional / LSTM / TimeDistributed / Dense 五个替身层；
            models=SimpleNamespace(Sequential=FakeModel),
            # metrics.SparseCategoricalAccuracy 也是替身。
            layers=SimpleNamespace(**{name: layer(name) for name in ("Embedding", "Bidirectional", "LSTM", "TimeDistributed", "Dense")}),
            metrics=SimpleNamespace(SparseCategoricalAccuracy=layer("SparseCategoricalAccuracy")),
        )
        # 训练样本权重（掩码）：形状 [1, 3]，与下面 X/Y 形状匹配。
        train_weights = np.array([[1, 1, 0]], dtype="float32")
        # 测试权重也是独立数组，便于区分传进 fit / evaluate 的到底是哪一个。
        test_weights = np.array([[1, 0, 0]], dtype="float32")
        # 原注释：训练与测试用互不相同的数组，这样测试能分辨哪份数据进了 fit、哪份进了 evaluate。
        # Distinct arrays, so the test can tell which split reaches fit and evaluate.
        # 训练输入：真实词编号 2、3 与 padding 0；标签全 0。
        X_train, Y_train = np.array([[2, 3, 0]]), np.array([[0, 0, 0]])
        # 测试输入：只有 4 与 padding 0；标签全 0。
        X_test, Y_test = np.array([[4, 0, 0]]), np.array([[0, 0, 0]])
        # 隔离命名空间：keras 替身、word2id（<PAD>=0、<UNK>=1）、tags=['O']，以及 X_train / Y_train / X_test / Y_test 和两份权重。
        ns = {
            "keras": keras, "word2id": {"<PAD>": 0, "<UNK>": 1}, "tags": ["O"],
            "X_train": X_train, "Y_train": Y_train, "X_test": X_test, "Y_test": Y_test,
            "train_weights": train_weights, "test_weights": test_weights,
        }
        # 执行模型构建格（第 16 格）。
        exec(notebook_cell(path, 16), ns)
        # 执行编译/训练/评估格（第 18 格）。
        exec(notebook_cell(path, 18), ns)
        # 第一层（Embedding）必须带 mask_zero=True，LSTM 才会跳过 padding。
        self.assertTrue(calls["layers"][0][2]["mask_zero"])
        # compile 必须包含 weighted_metrics（如逐 token 准确率这类加权指标）。
        self.assertIn("weighted_metrics", calls["compile"])
        # fit 收到的 sample_weight 必须就是 train_weights 这个对象。
        self.assertIs(calls["train_weights"], train_weights)
        # evaluate 收到的 sample_weight 必须就是 test_weights。
        self.assertIs(calls["test_weights"], test_weights)
        # fit 的输入 x 必须是 X_train。
        self.assertIs(calls["train_data"][0], X_train)
        # fit 的标签 y 必须是 Y_train。
        self.assertIs(calls["train_data"][1], Y_train)
        # evaluate 的输入 x 必须是 X_test。
        self.assertIs(calls["test_data"][0], X_test)
        # evaluate 的标签 y 必须是 Y_test。
        self.assertIs(calls["test_data"][1], Y_test)
        # evaluate 调用时 return_dict=True（供 notebook 以字典访问 token_accuracy）。
        self.assertTrue(ns["model"].assert_return_dict)


# GloveTests：验证 EmbeddingsPyTorch.ipynb 中 GloVe 词向量初始化的片段——在预训练矩阵末尾追加一个全零行作为未知词行，且不改动原有预训练向量。
class GloveTests(unittest.TestCase):
    # test_unknown_row_is_added_without_replacing_pretrained_vectors：用 numpy 替身模拟 torch.cat / zeros / no_grad 和 EmbedClassifier，执行 notebook 第 32、34 格，验证：
    # - glove_unk = len(vocab) = 2（未知词行的下标）；
    # - 新嵌入矩阵形状为 (3, 2)：原有 2 行预训练向量 + 1 行零向量；
    # - 前两行与原始预训练向量完全一致，最后一行全为 0。
    def test_unknown_row_is_added_without_replacing_pretrained_vectors(self):
        # 定位 EmbeddingsPyTorch.ipynb。
        path = ROOT / "14-Embeddings" / "EmbeddingsPyTorch.ipynb"
        # 原始预训练矩阵：2 个词、2 维（数值任意，用来验证没被改动）。
        original = np.array([[1.0, 2.0], [3.0, 4.0]])

        # FakeWeight：模拟 embedding.weight，只实现 copy_(values) 记录写入的矩阵。
        class FakeWeight:
            # copy_：把传入的矩阵存到 self.values。
            def copy_(self, values):
                self.values = values

        # FakeClassifier：模拟 EmbedClassifier，记录 (行数, 维度) 形状并创建 FakeWeight 作为 embedding.weight。
        class FakeClassifier:
            # __init__：接收词表大小 size、维度 dimension、类别数 classes。
            def __init__(self, size, dimension, classes):
                # 记录形状并创建权重对象（weight 为空壳，等 copy_ 填充）。
                self.shape = (size, dimension)
                self.embedding = SimpleNamespace(weight=FakeWeight())

            # to(device)：原样返回自身（模拟模型搬到 CPU/GPU）。
            def to(self, device):
                return self

        # FakeVocab：模拟 GloVe 词表对象，只需要 vectors 与 __len__。
        class FakeVocab:
            # vectors 指向原始预训练矩阵（形状 [2, 2]）。
            vectors = original

            # __len__ 返回词表大小 2，供 len(vocab) 使用。
            def __len__(self):
                return len(self.vectors)

        # torch 替身：
        torch = SimpleNamespace(
            # cat 用 np.concatenate 模拟张量拼接；
            cat=lambda rows: np.concatenate(rows),
            # zeros(*shape) 用 np.zeros(shape) 生成零行；
            zeros=lambda *shape: np.zeros(shape),
            # no_grad 用 contextlib.nullcontext 模拟上下文管理器。
            no_grad=contextlib.nullcontext,
        )
        # 隔离命名空间：torch 替身、vocab=FakeVocab()、classes=[0,1]、device='cpu'、EmbedClassifier=FakeClassifier。
        ns = {"torch": torch, "vocab": FakeVocab(), "classes": [0, 1],
              "device": "cpu", "EmbedClassifier": FakeClassifier}
        # 执行 notebook 第 32 格（构造 glove_unk 与拼接 weights）。
        exec(notebook_cell(path, 32), ns)
        # 执行第 34 格（用拼接后的权重初始化 net 并 copy_ 进 embedding）。
        exec(notebook_cell(path, 34), ns)
        # glove_unk 应等于词表大小 2，即未知词行下标。
        self.assertEqual(ns["glove_unk"], 2)
        # 新嵌入矩阵形状 (3, 2)：2 个预训练词 + 1 个未知词行，维度保持 2。
        self.assertEqual(ns["net"].shape, (3, 2))
        # 前两行必须与原始预训练矩阵完全相同（预训练向量没有被替换）。
        np.testing.assert_array_equal(ns["net"].embedding.weight.values[:2], original)
        # 最后一行（未知词行）必须是全零向量。
        np.testing.assert_array_equal(ns["net"].embedding.weight.values[2], [0, 0])


# 直接运行本文件时启动 unittest 主入口，执行 HelperTests、NerTests、GloveTests 中的全部用例。
if __name__ == "__main__":
    # unittest.main() 运行当前模块里的所有 TestCase。
    unittest.main()

"""Small helpers for the NLP lessons: AG News loader, tokenizer, n-grams and vocabulary.

These replace `torchtext`, which is no longer developed and has no wheels for current
Python versions. The module uses only the Python standard library, so it works with any
Python 3.8+ and does not need PyTorch.

Every lesson folder that uses it keeps its own identical copy, so a lesson still runs
on its own (for example in Binder or Codespaces). `test_nlp_data.py` checks that the
copies stay identical.
"""

# ============================================================================
# 模块总览：本文件是 5-NLP 各课共用的“数据准备工具箱”，只依赖 Python 标准库。
# 它替代已停止维护的 torchtext，负责四件事：
#   1. 下载并校验 AG News 新闻分类数据集（download_file / load_ag_news）；
#   2. 把一句话切成词元（tokenizer：basic_english）；
#   3. 生成 n-gram（ngrams_iterator），供 13-TextRep 等课做词袋、词频类特征；
#   4. 建立“词元 <-> 整数编号”的对照表（Vocab / make_vocab），把文本变成模型能吃的数字。
# 每个使用它的课程目录里都放着一份逐字节相同的副本，这样单独打开某一课也能运行；
# test_nlp_data.py 会检查这些副本是否仍然一致，所以修改本文件后必须同步所有副本。
# ============================================================================

# 标准库导入：csv 读表格、hashlib 算 SHA-256 校验和、os 处理路径与文件替换、
# re 做正则替换（分词用）、urllib 负责联网下载。
# 这里刻意不 import torch / numpy，保证没装深度学习框架的环境也能先整理好数据。
import csv
import hashlib
import os
import re
import urllib.error
import urllib.request

# ---- AG News 数据集的“远程位置 + 完整性指纹 + 类别名” ----------------------
# AG News（Zhang et al., 2015）由新闻标题和摘要组成，共 4 类：World/Sports/Business/Sci-Tech。
# 数据源说明：语料仅供研究等非商业用途，详见源目录里的 readme.txt。
# 下面 URL 固定到 GitHub 仓库的某一个 commit（不可变版本），避免以后文件被改动导致结果漂移；
# 每个文件下载后还要和 SHA-256 哈希比对，确认内容没有损坏或被替换。
# （原有英文说明保留在上方，这里补充它的作用与约束。）
AG_NEWS_URL = (
    "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/"
    "03836ce08fce38daac53e9b4255ef16e0b9f6303/data/ag_news_csv/"
)
# 划分名 -> (文件名, 期望的 SHA-256)。训练集约 12 万条，测试集约 7600 条。
# 字典的键 "train" / "test" 在 load_ag_news 里按固定顺序取用。
AG_NEWS_FILES = {
    "train": ("train.csv", "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"),
    "test": ("test.csv", "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699"),
}
# 4 个类别的显示名。注意：CSV 文件里的标签是 1..4，类别下标 = 标签 - 1，
# 例如标签 1 对应 "World"；后面 torchnlp.padify 会把标签减 1 变成 0..3 的类别下标。
AG_NEWS_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


# 计算任意文件的 SHA-256 十六进制摘要，用来判断“本地文件是否就是期望的那一份”。
# 采用分块读取（每次 1 MiB = 1 << 20 字节），避免把上百 MB 的文件一次性读进内存。
def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # iter(callable, sentinel) 会反复调用 f.read，直到返回空字节串 b"" 为止；
        # 这种写法比 while True 更紧凑，也保证大文件不会撑爆内存。
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)  # 逐块喂给哈希对象；顺序必须与文件内容一致
    return digest.hexdigest()  # 返回 64 个十六进制字符的字符串


# 下载 url 到 path；如果本地已有哈希正确的文件就直接复用，避免重复下载。
# sha256=None 表示不校验，此时只要文件存在就复用。
# 返回值为实际可用的文件路径 path；下载或校验失败会抛出异常而不是返回坏文件。
def download_file(url, path, sha256=None):
    """Download `url` to `path` unless a file with the right hash is already there."""
    # 已有文件：先看是否给了校验和，再决定是直接返回还是重新下载。
    if os.path.exists(path):
        if sha256 is None or _sha256(path) == sha256:
            return path  # 本地文件与期望完全一致，直接用
        print(f"{path} does not match the expected hash, downloading it again.")
    # 确保目标目录存在；path 可能只有文件名（dirname 为空），所以用 abspath 补全。
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    print(f"Downloading {os.path.basename(path)} ...")
    # 先写到同目录的 .part 临时文件，全部成功后再原子替换成正式文件名：
    # 这样中途断网不会留下“看起来下载好了、其实只写了一半”的坏文件。
    part = path + ".part"
    try:
        # urlopen 打开网络连接，timeout=60 表示 60 秒没有响应就报错，防止一直卡住。
        with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
            while True:
                block = response.read(1 << 20)  # 每次最多读 1 MiB 二进制数据
                if not block:
                    break  # 读到空串说明数据已经结束
                out.write(block)
    except (urllib.error.URLError, OSError) as error:
        # 网络异常或磁盘写入失败：清理半成品文件，并把错误包装成带“手动作法”的 RuntimeError。
        if os.path.exists(part):
            os.remove(part)
        raise RuntimeError(
            f"Could not download {url}\n({error}). Check your internet connection, or download "
            f"the file in a browser and save it as {path}."
        ) from error
    # 下载完再校验一次哈希：不匹配就删掉临时文件并抛错，绝不把坏数据当成好数据。
    if sha256 is not None and _sha256(part) != sha256:
        os.remove(part)
        raise ValueError(f"The downloaded file for {path} does not have the expected SHA-256 hash.")
    # os.replace 在同一磁盘上通常是原子操作：.part 一瞬间变成正式文件。
    os.replace(part, path)
    return path


# 读取一个 AG News CSV 文件，返回列表：每个元素是 (标签整数, 整句文本)。
# CSV 没有表头，每行格式为：标签(1..4), 标题, 摘要；标签是字符串，需要 int() 转成整数。
def read_ag_news_csv(path):
    """Read an AG News CSV file into a list of (label, text) pairs, with label in 1..4."""
    data = []
    # newline="" 是 csv 模块推荐写法，避免 Windows 下把换行符翻译两次；
    # encoding="utf-8"：语料里有非 ASCII 字符（如重音字母），必须按 UTF-8 解码。
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if row:  # 跳过完全空白的行，防止索引越界
                # 与 torchtext 的处理保持一致：把标题和摘要拼成一段文本（用空格连接）。
                # row[0] 是标签字符串 "1".."4"，row[1:] 是可能包含逗号的正文列。
                data.append((int(row[0]), " ".join(row[1:])))
    return data


# 加载完整的 AG News：返回 (train, test)，两者都是 [(标签 1..4, 文本), ...] 的列表。
# root 是数据根目录（默认 ./data），实际文件放在 <root>/ag_news/ 下；
# base_url 和 files 允许替换数据源（一般用默认值即可，测试时也可传入本地/自定义配置）。
def load_ag_news(root="./data", base_url=AG_NEWS_URL, files=None):
    """Return (train, test): two lists of (label, text) pairs, label 1..4 as in torchtext."""
    files = files or AG_NEWS_FILES  # 调用方没给文件表时使用内置的官方文件与哈希
    folder = os.path.join(root, "ag_news")  # 所有文件统一放进 <root>/ag_news 子目录
    result = []
    for split in ("train", "test"):  # 固定顺序：先训练集，后测试集
        name, sha256 = files[split]  # 解出文件名、期望哈希
        # 拼接远程 URL 与本地路径，交给 download_file 完成“存在即复用、否则下载并校验”
        path = download_file(base_url + name, os.path.join(folder, name), sha256)
        result.append(read_ag_news_csv(path))  # 读成 (label, text) 列表
    return tuple(result)  # 元组解包后正好是 train, test


# ---- 英文分词器 basic_english 的替换规则 -----------------------------------
# 把标点统一“拆出来并加空格”，这样后面 line.split() 才能把标点当成独立词元。
# 注意顺序很重要：先把单引号和双引号处理掉，再处理句点、逗号、括号、感叹号、问号、分号、冒号，
# 最后把连续空白（\s+）压成一个空格。
# 与 torchtext 的 basic_english 规则一致，例如 "I'm" -> "I ' m"，"U.S." -> "U . S ."。
_patterns = [r"\'", r"\"", r"\.", r"<br \/>", r",", r"\(", r"\)", r"\!", r"\?", r"\;", r"\:", r"\s+"]
# 与上面的模式一一对应：单引号两边加空格、双引号直接删掉、句点/逗号等两边加空格、HTML 换行符去掉。
_replacements = [" '  ", "", " . ", " ", " , ", " ( ", " ) ", " ! ", " ? ", " ", " ", " "]
# 预编译正则：每条模式只编译一次，反复调用时更省时间。
# zip 把模式与替换串配对成 (已编译正则, 替换串) 的列表，供 basic_english 循环使用。
_patterns_dict = [(re.compile(p), r) for p, r in zip(_patterns, _replacements)]


# 英文分词器：先把整行转小写，再按上面的规则给标点加空格，最后按空白切开返回词元列表。
# 输入 line: str（一句话）；输出 list[str]（词元列表，标点也算独立词元）。
def basic_english(line):
    """Lowercase a line, put spaces around punctuation and split it into tokens."""
    line = line.lower()  # 统一小写，这样 "The" 和 "the" 会映射到同一个词表编号
    for pattern_re, replaced_str in _patterns_dict:
        line = pattern_re.sub(replaced_str, line)  # 依次应用每条正则替换
    return line.split()  # 按任意空白切分，自动去掉多余空格与空串


# 按名字取分词器，调用方式模仿 torchtext.data.utils.get_tokenizer。
# 这里只实现了 'basic_english' 一种；name 不是它时直接抛 ValueError，避免悄悄返回错误的函数。
def get_tokenizer(name="basic_english"):
    """Same call as `torchtext.data.utils.get_tokenizer`; only 'basic_english' is supported."""
    if name != "basic_english":
        raise ValueError("Only the 'basic_english' tokenizer is available here.")
    return basic_english  # 返回函数对象本身，后面用 tokenizer(x) 调用


# 把词元序列扩展成 n-gram 序列的生成器（惰性产出，不一次性建大列表）。
# token_list: list[str]；ngrams: 最大 n（例如 2 表示 1-gram + 2-gram）。
# 产出顺序：先原样产出每个单词（即 1-gram），再依次产出 2-gram、3-gram……直到 n-gram；
# 每个 n-gram 用空格拼成一个字符串，例如 ["i", "love", "ai"] 的 2-gram 是 "i love"、"love ai"。
def ngrams_iterator(token_list, ngrams):
    """Yield every token, then every 2-gram, up to `ngrams`-grams, joined with a space."""
    # 1-gram：就是每个词元本身，保持原有顺序
    for token in token_list:
        yield token
    # n = 2..ngrams：n 个切片错位后 zip，得到所有长度为 n 的连续窗口
    for n in range(2, ngrams + 1):
        # token_list[i:] 表示从第 i 个词开始的后缀；把 0..n-1 号后缀 zip 起来，
        # 第 k 组就是 (token[k], token[k+1], ..., token[k+n-1])，即一个连续的 n-gram。
        for gram in zip(*[token_list[i:] for i in range(n)]):
            yield " ".join(gram)  # 元组拼成空格分隔字符串，作为一个“词元”交给词表


# 词表类：负责“词元 <-> 整数编号”的双向映射，接口模仿 torchtext.vocab.Vocab。
# 关键约定：
#   - 用 self._itos（index to string，列表）保存“编号 -> 词元”；
#   - 用 self._stoi（string to index，字典）保存“词元 -> 编号”；
#   - 两者下标严格对应，且词元必须唯一；
#   - _default_index 是可选的“未知词回退编号”（通常是 '<unk>' 的编号），None 表示没有回退。
class Vocab:
    """Maps tokens to integer ids and back, with the methods the lessons use."""

    # 构造词表：tokens 是按“编号顺序”排好的词元序列（例如 ['<pad>', '<unk>', 'the', ...]）。
    # 同一词元不能出现两次，否则查编号时会有歧义，所以这里断言唯一性并抛错。
    def __init__(self, tokens):
        self._itos = list(tokens)  # 转成列表并复制一份，避免外部修改影响词表内部状态
        # 用 enumerate 建立“词元 -> 编号”的字典；编号就是它在列表里的位置 0,1,2,...
        self._stoi = {token: index for index, token in enumerate(self._itos)}
        # 若列表里有重复词元，字典长度会比列表短，说明输入不合法。
        if len(self._stoi) != len(self._itos):
            raise ValueError("Tokens must be unique.")
        self._default_index = None  # 默认没有“未知词回退”，查不到就报错

    # 让 len(vocab) 返回词表大小（词元个数）。
    def __len__(self):
        return len(self._itos)

    # 让 `token in vocab` 能判断某个词元是否在词表里（用于 if/成员检查）。
    def __contains__(self, token):
        return token in self._stoi

    # 让 vocab[token] 返回该词元的整数编号；查不到时若设过默认编号就返回它，否则抛 RuntimeError。
    # 这是把文本转成编号最常用的入口；小心：没设默认值时拼写错误或未登录词会直接报错。
    def __getitem__(self, token):
        if token in self._stoi:
            return self._stoi[token]  # 查到了，返回 0..len-1 的整数编号
        if self._default_index is None:
            raise RuntimeError(f"Token {token} not found and default index is not set")
        return self._default_index  # 未登录词回退到默认编号（通常是 <unk> 的下标）

    # 设置“查不到词时返回的编号”，例如 make_vocab 之后执行 vocab.set_default_index(vocab['<unk>'])。
    def set_default_index(self, index):
        self._default_index = index

    # 读取当前默认编号；没设置时返回 None。
    def get_default_index(self):
        return self._default_index

    # 返回“词元 -> 编号”字典的副本（复制一份，外部修改不会污染词表内部状态）。
    # torchnlp.encode 依赖这个方法把整句词元一次性映射成编号列表。
    def get_stoi(self):
        return dict(self._stoi)

    # 返回“编号 -> 词元”列表的副本；方便按编号查词或做打印/调试。
    def get_itos(self):
        return list(self._itos)

    # 已知编号反查词元：index 是 int，必须在 [0, len) 之内，否则抛 RuntimeError。
    # 注意越界检查写成 `not 0 <= index < len(...)`，负数也会被拒绝。
    def lookup_token(self, index):
        if not 0 <= index < len(self._itos):
            raise RuntimeError("Index out of range")
        return self._itos[index]

    # 批量查编号：tokens 是词元列表，返回等长的整数编号列表。
    # 内部逐项调用 self[token]，因此同样受 _default_index 影响：设过默认编号
    # 就把未登录词映射到默认编号，没设就会对未登录词抛 RuntimeError。
    def lookup_indices(self, tokens):
        return [self[token] for token in tokens]


# 从计数器（Counter：词元 -> 出现次数）构造 Vocab，行为模仿 torchtext.vocab.vocab。
# 参数含义：
#   counter：通常是 collections.Counter，键是词元、值是频次；
#   min_freq：最低频次阈值，出现次数小于它的词会被丢弃（用来砍掉只出现一两次的噪声词）；
#   specials：特殊词元列表（如 '<pad>'、'<unk>'），它们不管频次多少都会被保留；
#   special_first：True 时特殊词元放在编号最前面（默认），False 时放最后。
# 返回一个 Vocab 对象。注意：词表顺序 = 特殊词元 + counter 中首次出现的顺序（不是按频率排序）。
def make_vocab(counter, min_freq=1, specials=None, special_first=True):
    """Build a Vocab from a Counter, like `torchtext.vocab.vocab`.

    Tokens keep the order in which they first appeared in `counter`. Tokens that occur
    fewer than `min_freq` times are dropped. Special tokens such as '<pad>' go first
    (or last if `special_first` is False).
    """
    specials = list(specials or [])  # None 当作空列表；复制一份，避免修改调用方传入的列表
    # 先按“频次达标 且 不是特殊词元”过滤，special_first 为 True 时特殊词元排在最前；
    # 同时排除已经在 specials 里的词，防止重复（Vocab 构造时会因重复词元而报错）。
    # 保留 counter 的插入顺序（Python 3.7+ 字典/计数器的迭代顺序是确定的），所以结果可复现。
    tokens = [t for t, freq in counter.items() if freq >= min_freq and t not in specials]
    return Vocab(specials + tokens if special_first else tokens + specials)

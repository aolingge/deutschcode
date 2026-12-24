# 本文件：X4 嵌入实验的纯 Python 工具库（不依赖 Foundry Local SDK、不联网、不需要模型）。
# 单元测试可以直接离线验证这里的数学与数据逻辑。包含：
#   1) 读取并校验问题集 / 句子对 JSON；
#   2) 余弦相似度；
#   3) 词袋（bag of words）基线（第 13 课的思路）；
#   4) 留一法最近邻评分与错题复盘；
#   5) 句子对评估表与报告文本格式化；
#   6) 把 SDK 的张量字节解码成浮点向量。
"""Plain-Python helpers for the embeddings lab (X4).

Nothing in this file needs the Foundry Local SDK, the network or a model, so the unit tests can run anywhere.
It holds the maths (cosine similarity), the bag-of-words baseline, the leave-one-out nearest-neighbour scorer
and the text of the report.
"""

# 让类型注解延迟求值，避免运行时的前向引用问题（本文件用到的注解并不多，保持与脚本风格一致）。
from __future__ import annotations

# 标准库：json 解析数据文件，math 开平方，re 做正则分词，struct 解包小端 float32，Path 处理路径。
import json
import math
import re
import struct
from pathlib import Path

# 当前文件所在目录（X4-Embeddings）；默认数据文件都相对它定位，所以从任何工作目录运行都能找到。
HERE = Path(__file__).resolve().parent
# 默认问题集 JSON：20 条手工编写的技术支持问题，每条带一个主题标签。
DEFAULT_QUESTIONS = HERE / "support_questions.json"
# 默认句子对 JSON：8 对句子，用来直观比较两种方法的余弦相似度。
DEFAULT_PAIRS = HERE / "pairs.json"

# 问题标签的合法取值：安装设置、笔记本、概念、伦理、其他。校验与能力测试都会用到这个白名单。
LABELS = ("setup", "notebook", "concept", "ethics", "other")
# 句子对的两类关系：同义改写（same_meaning）与仅共享一些词（shared_words）。
PAIR_KINDS = ("same_meaning", "shared_words")
# 单句最大长度（字符数）；校验时防止把整段文章误当句子，也限制数据文件体积。
MAX_PAIR_TEXT = 200

# 词袋分词正则：连续的字母/数字算一个词；标点与空白都是分隔符，所以 "It's" 会被切成 it 与 s。
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------------------
# Part 1: reading the data files
# --------------------------------------------------------------------------------------


# 校验问题集结构：必须是非空列表；每项是含 id/text/label 的字典；id 不能重复；label 必须在白名单；
# text 必须是非空字符串。校验通过则原样返回 dataset；出错时抛出带中文可读说明的 ValueError（原文消息为英文）。
def check_dataset(dataset):
    """Return the list of questions after checking its shape. Raises ValueError with a plain message."""
# 先检查顶层类型与非空：空文件，或 {"questions": [...]} 这种错误包装，都会被拒绝（本实验要求顶层直接是列表）。
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("the questions file must hold a non-empty list")
# seen 记录已经出现过的 id，用来发现重复。
    seen = set()
# 逐条检查每个问题记录。
    for item in dataset:
# 必须是字典且至少包含 id、text、label 三个键（集合的 <= 判断子集）；多出来的键允许存在。
        if not isinstance(item, dict) or not {"id", "text", "label"} <= set(item):
            raise ValueError("every question needs an id, a text and a label")
# id 重复会让留一法和错题复盘对错行，必须拒绝。
        if item["id"] in seen:
            raise ValueError(f"duplicate question id {item['id']!r}")
# 登记该 id，供后续记录查重。
        seen.add(item["id"])
# 标签必须是五个主题之一；拼写错误会被尽早发现。
        if item["label"] not in LABELS:
            raise ValueError(f"question {item['id']!r} has an unknown label {item['label']!r}")
# 文本必须是非空字符串；纯空白也算“没有文字”。
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"question {item['id']!r} has no text")
# 全部通过后返回原列表，调用方可以直接使用。
    return dataset


# 读取问题 JSON 文件（UTF-8）并交给 check_dataset 校验；默认读同目录的 support_questions.json。
def load_dataset(path=DEFAULT_QUESTIONS):
# with open 保证文件关闭；json.load 解析后直接校验并返回。
    with open(path, encoding="utf-8") as handle:
        return check_dataset(json.load(handle))


# 校验句子对文件：非空列表；每项含 id/kind/a/b；id 唯一；kind 是两种关系之一；a、b 都是 1~200 字符的非空文本。
def check_pairs(pairs):
    """Return the list of sentence pairs after checking its shape. Raises ValueError with a plain message."""
# 顶层必须是非空列表。
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("the pairs file must hold a non-empty list")
# seen 用于 id 查重。
    seen = set()
    for pair in pairs:
# 必填字段检查：缺 a、b 或 kind 都会被拒。
        if not isinstance(pair, dict) or not {"id", "kind", "a", "b"} <= set(pair):
            raise ValueError("every pair needs an id, a kind, an a and a b")
# 重复 id 拒绝。
        if pair["id"] in seen:
            raise ValueError(f"duplicate pair id {pair['id']!r}")
        seen.add(pair["id"])
# kind 只接受 same_meaning / shared_words，防止新增类别绕过评分口径。
        if pair["kind"] not in PAIR_KINDS:
            raise ValueError(f"pair {pair['id']!r} has an unknown kind {pair['kind']!r}")
# 逐侧检查 a 与 b：必须是字符串、strip 后非空、长度不超过 MAX_PAIR_TEXT。
        for side in ("a", "b"):
# 取出该侧文本，便于两侧复用同一段校验逻辑。
            text = pair[side]
# 空白文本、非字符串或超长都报同一个清晰错误，指出是哪个 pair 的哪一侧。
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_PAIR_TEXT:
                raise ValueError(f"pair {pair['id']!r}: {side} must be text of 1 to {MAX_PAIR_TEXT} characters")
# 校验通过，原样返回列表。
    return pairs


# 读取句子对 JSON 并校验，默认读同目录的 pairs.json。
def load_pairs(path=DEFAULT_PAIRS):
    with open(path, encoding="utf-8") as handle:
        return check_pairs(json.load(handle))


# --------------------------------------------------------------------------------------
# Part 2: cosine similarity
# --------------------------------------------------------------------------------------


# 计算两个向量的余弦相似度：点积 / (模长之积)，衡量方向是否一致，与向量长度（缩放）无关。
def cosine(a, b):
    """Cosine similarity of two vectors: 1.0 points the same way, 0.0 is unrelated, -1.0 is opposite.

    A zero vector has no direction, so its similarity with anything is defined here as 0.0.
    Vectors of different lengths cannot be compared and raise ValueError.
    """
# 长度必须相同；不同长度的向量无法逐分量相乘，直接抛 ValueError 并说明两边各自的长度。
    if len(a) != len(b):
        raise ValueError(f"vectors must have the same length, got {len(a)} and {len(b)}")
# 点积：对应分量相乘再求和；zip 在等长前提下逐对取元素。
    dot = sum(x * y for x, y in zip(a, b))
# 两个向量的 L2 模长（欧氏长度）：各分量平方和开根号。
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
# 零向量没有方向，无法归一化；约定它与任何向量的相似度为 0.0，而不是抛除零异常。
    if norm_a == 0 or norm_b == 0:
        return 0.0
# 公式结果理论上落在 [-1, 1]；浮点舍入可能得到 1.0000000000000002，用 max/min 夹紧以兑现契约。
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))  # rounding can push the result a hair outside [-1, 1]


# --------------------------------------------------------------------------------------
# Part 3: the bag-of-words baseline (the idea from lesson 13)
# --------------------------------------------------------------------------------------


# 把文本切成词序列：先转小写，再用正则找出所有字母/数字片段；没有停用词表、没有词干提取，是最朴素的基线。
def tokenize(text):
    """Lower-case words made of letters and digits. No stop-word list, no stemming: this is the plain baseline."""
# re.findall 返回所有匹配子串："Hello," -> "hello"，"2026." -> "2026"。
    return TOKEN_PATTERN.findall(text.lower())


# 用集合收集所有文本中出现过的不同词，再排序成词表（list）；排序保证列顺序确定、可复现。
def build_vocabulary(texts):
    """Every distinct word in `texts`, in alphabetical order."""
# 两层循环展平所有文本的词，集合去重，sorted 返回按字母序排列的列表。
    return sorted({word for text in texts for word in tokenize(text)})


# 把单条文本转成计数向量：向量长度等于词表大小，第 i 维是词表第 i 个词在文本里出现的次数；词表外的词忽略。
def bag_of_words(text, vocabulary):
    """Count how often each vocabulary word occurs in `text`. Words outside the vocabulary are ignored."""
# 词 -> 列下标的映射；每次调用重建一次，实现简单，词表很小时足够快。
    index = {word: position for position, word in enumerate(vocabulary)}
# 初始化全 0 的计数列表，长度与词表一致。
    counts = [0] * len(vocabulary)
# 遍历文本切出的每个词，只统计词表内的词。
    for word in tokenize(text):
# 命中则对应位置加 1。
        if word in index:
            counts[index[word]] += 1
# 返回计数列表（Python int 列表）。
    return counts


# 把多段文本都编码成计数向量：所有向量共用同一份由这些文本构建的词表，维度一致才能互相比较。
def bag_of_words_vectors(texts):
    """One count vector per text, all over the same vocabulary (built from these texts)."""
# 先构建统一词表（按字母序），再逐条统计。
    vocabulary = build_vocabulary(texts)
    return [bag_of_words(text, vocabulary) for text in texts]


# --------------------------------------------------------------------------------------
# Part 4: leave-one-out 1-nearest-neighbour scoring
# --------------------------------------------------------------------------------------


# 在 vectors 中找与 vectors[index] 最相似的另一条（留一法）：返回 (最近邻下标, 相似度)。
# 并列时取列表里靠前的；至少需要两个向量。
def nearest_neighbour(vectors, index):
    """Position and similarity of the vector most similar to vectors[index], never counting itself.

    A tie goes to the neighbour that comes first in the list. Needs at least two vectors.
    """
# 少于两个向量时没有“另一条”可比，抛 ValueError。
    if len(vectors) < 2:
        raise ValueError("a nearest neighbour needs at least two vectors")
# best/best_similarity 从 None 开始：即使所有相似度都是负数，也会取到最大的那个（不能用 0 作初值）。
    best, best_similarity = None, None
# 遍历所有候选位置。
    for position, vector in enumerate(vectors):
# 跳过自己，确保留一法不会把样本本身当成邻居（否则相似度恒为 1，评分虚高）。
        if position == index:
            continue
# 计算当前候选与目标向量的余弦相似度。
        similarity = cosine(vectors[index], vector)
# 严格大于才替换：因此并列时保留先遇到（列表靠前）的候选。
        if best is None or similarity > best_similarity:
            best, best_similarity = position, similarity
# 返回候选下标与对应相似度。
    return best, best_similarity


# 留一法评估：对每条问题，用“除它自己外最相似的问题”的标签来预测它的标签，
# 统计预测正确数与总数，并返回逐条明细，供报告与错题复盘使用。
def leave_one_out(vectors, dataset):
    """For each question, find its nearest neighbour among the *other* questions and compare the gold labels.

    Returns {"correct": int, "total": int, "rows": [...]}. `total` is always the number of questions.
    """
# 向量数与问题数必须一致，否则下标对不上，直接报错。
    if len(vectors) != len(dataset):
        raise ValueError(f"{len(vectors)} vectors for {len(dataset)} questions")
# rows 收集每条问题的结果字典。
    rows = []
# 逐条问题：先找最近邻，再取邻居的标签与自身标签比较。
    for index, item in enumerate(dataset):
# 返回 (最近邻下标, 相似度)；当前问题本身不参与候选。
        position, similarity = nearest_neighbour(vectors, index)
# 通过下标取回邻居的问题记录（含 id、标签）。
        neighbour = dataset[position]
# 记录 id、真实标签、邻居 id 与标签、相似度、是否预测正确（布尔）。
        rows.append(
            {
                "id": item["id"],
                "label": item["label"],
                "neighbour_id": neighbour["id"],
                "neighbour_label": neighbour["label"],
                "similarity": similarity,
                "correct": neighbour["label"] == item["label"],
            }
        )
# correct 统计正确条数，total 恒等于问题总数（即使全错分母也不变），rows 是逐条明细。
    return {"correct": sum(row["correct"] for row in rows), "total": len(rows), "rows": rows}


# 把评分结果格式化成 "正确数 of 总数" 的易读字符串。
def format_score(score):
    return f"{score['correct']} of {score['total']}"


# 挑出最近邻标签与真实标签不一致的题（错题），并附上本题与邻居的原文，供人工复盘。
def review_errors(score, dataset):
    """The questions whose nearest neighbour has a different label, with both texts, for review by hand."""
# 先建立 id -> 原文 的映射。
    texts = {item["id"]: item["text"] for item in dataset}
# 遍历所有行，只保留 correct 为 False 的；{**row, ...} 复制原字段并补充两段文本。
    return [
        {**row, "text": texts[row["id"]], "neighbour_text": texts[row["neighbour_id"]]}
        for row in score["rows"]
        if not row["correct"]
    ]


# --------------------------------------------------------------------------------------
# Part 5: the pairs table and the report text
# --------------------------------------------------------------------------------------


# 对每个句子对分别算两种方法的余弦相似度。约定两个向量列表都按文件顺序、每对两个向量排列：
# [a0, b0, a1, b1, ...]（a0 表示第 0 对的句子 a 的向量，b0 同理）。
def score_pairs(pairs, embed_vectors, bow_vectors):
    """Cosine similarity of each pair under both methods.

    The two lists hold two vectors per pair, in file order: [a0, b0, a1, b1, ...].
    """
# 每个句子对需要 a、b 两个向量，所以长度必须恰好是 2 × 对数，否则说明调用方传错了数据。
    if len(embed_vectors) != 2 * len(pairs) or len(bow_vectors) != 2 * len(pairs):
        raise ValueError("expected two vectors per pair for each method")
# rows 保存每对的结果。
    rows = []
# enumerate 给出序号 number，对应向量下标 left=2*number、right=2*number+1。
    for number, pair in enumerate(pairs):
        left, right = 2 * number, 2 * number + 1
# 记录 pair 的 id、kind，以及词袋向量与嵌入向量各自的余弦值。
        rows.append(
            {
                "id": pair["id"],
                "kind": pair["kind"],
                "bag_of_words": cosine(bow_vectors[left], bow_vectors[right]),
                "embedding": cosine(embed_vectors[left], embed_vectors[right]),
            }
        )
    return rows


# 把句子对评分渲染成对齐的文本表格：表头 + 每对一个行（pair、kind、两种相似度，保留三位小数）。
def format_pairs_table(rows):
# 表头字符串：用格式化宽度控制列对齐（< 左对齐，> 右对齐）。
    lines = [f"  {'pair':<6} {'kind':<13} {'bag of words':>12} {'embedding':>10}"]
# 逐行追加：id 与 kind 左对齐，数值右对齐并格式化为三位小数。
    for row in rows:
        lines.append(f"  {row['id']:<6} {row['kind']:<13} {row['bag_of_words']:>12.3f} {row['embedding']:>10.3f}")
# 用换行符连接所有行，形成整张表。
    return "\n".join(lines)


# 把留一法的逐条明细渲染成文本：每条显示 问题 id、真实标签 -> 邻居 id、邻居标签、余弦相似度、ok/ERR 标记。
def format_neighbours(score):
    lines = []
# 逐行生成；按 rows 的顺序遍历。
    for row in score["rows"]:
# 正确标 "ok "，错误标 "ERR"；补空格让两列对齐。
        mark = "ok " if row["correct"] else "ERR"
# 相邻字符串字面量在括号内会自动拼接成一行（行尾的空格保留在结果里）。
        lines.append(
            f"  {row['id']} {row['label']:<8} -> {row['neighbour_id']} {row['neighbour_label']:<8} "
            f"cosine {row['similarity']:.3f}  {mark}"
        )
    return "\n".join(lines)


# 把错题明细渲染成可读文本；若没有错题，打印一句说明表示所有最近邻标签都一致。
def format_errors(errors, method):
# 空列表是正常情况（全部判对），不是错误。
    if not errors:
        return f"  {method}: no questions to review (every nearest neighbour had the same label)"
# 有错题时逐条输出：本题 id 与真实标签、邻居 id 与标签，再各起一行附上原文，方便对照。
    lines = []
    for error in errors:
# 第一行摘要：说明哪道题被哪道邻居题“带偏”了。
        lines.append(f"  {method}: {error['id']} (gold {error['label']}) had {error['neighbour_id']} "
                     f"(gold {error['neighbour_label']}) as its nearest neighbour")
# 接着两行分别是本题原文与邻居原文；行首用 id 作为前缀标签。
        lines.append(f"      {error['id']}: {error['text']}")
        lines.append(f"      {error['neighbour_id']}: {error['neighbour_text']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Part 6: reading a vector out of the SDK's tensor
# --------------------------------------------------------------------------------------


# 把 SDK 返回的张量（shape 元组 + 小端 float32 原始字节）解码成 Python 浮点数列表。
# 只接受一维张量：一个输入文本对应一个向量。
def decode_float32(shape, data):
    """Turn the SDK's tensor (a shape and raw little-endian float32 bytes) into a list of floats.

    Only a one-dimensional tensor is accepted: one vector per input text.
    """
# shape 必须是一维且长度至少为 1；否则报错并附上实际 shape，避免把多维数组误解成多个向量。
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError(f"expected a one-dimensional embedding, got shape {list(shape)}")
# float32 每个数占 4 字节，字节数必须精确等于 4 × 元素个数；数据被截断或错位时能立刻发现。
    expected = 4 * shape[0]
    if len(data) != expected:
# struct.unpack 按小端（"<"）格式解析 shape[0] 个 float32（"f" 是 4 字节浮点）；返回 list 而不是 tuple，方便后续计算。
        raise ValueError(f"expected {expected} bytes for shape {list(shape)}, got {len(data)}")
    return list(struct.unpack(f"<{shape[0]}f", data))

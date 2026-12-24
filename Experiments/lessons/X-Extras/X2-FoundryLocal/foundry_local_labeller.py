"""Label course-support questions with a small local model, using Foundry Local.

This is the helper code for the optional lesson X2-FoundryLocal. Everything the lesson
needs for scoring and for the lookup tool is plain Python that runs without any model.
Only the `FoundryLocalModel` class talks to the Foundry Local SDK, and it imports the
SDK when you start it, so the unit tests in `tests/test_scorer.py` run without it.

Run it from this folder (use `--list` first to see the models on your machine):

    python foundry_local_labeller.py --list
    python foundry_local_labeller.py --alias <alias> [--cache-dir <folder>]

The script never downloads a model unless you add `--consent-download`.

Exit codes: 0 finished, 1 failed, 2 skipped (for example: alias missing or model not
downloaded and no consent given).
"""

from __future__ import annotations

# 导入说明：argparse 解析命令行；json 读写结果与工具参数；platform 记录运行环境；re 归一化答案/整词匹配；
# statistics 求中位数；sys 退出码与标准输出；time 计时；dataclass/asdict 定义 Completion；metadata 查 SDK 版本；
# Path 定位文件。全部是标准库，导入本模块不会联网，也不会导入 Foundry Local SDK。
import argparse
import json
import platform
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

# HERE 是本文件所在目录（X2-FoundryLocal）；默认题库等文件都在它旁边，因此脚本从哪个目录启动都能找到。
HERE = Path(__file__).resolve().parent
# 默认题库路径：20 道带标准答案的合成支持问题（本地只读 JSON，含 id/text/label 三个字段）。
DEFAULT_QUESTIONS = HERE / "support_questions.json"

# The five labels every question must get, and the extra column used for answers that are not a label.
# 五个合法标签（顺序固定）：setup 安装配置、notebook 具体笔记本问题、concept 概念原理、ethics 公平/隐私/责任、other 其它课程问题。
LABELS = ("setup", "notebook", "concept", "ethics", "other")
# 额外的“无效”列：回答为空或不属于五个标签时归到这里；它不是合法标签，只参与统计与混淆矩阵。
INVALID = "invalid"

# 传给 Foundry Local SDK 的应用名（默认配置的 app_name，用于本地缓存与遥测标识）；本实验只跑本地模型，不连接云端 Foundry 项目。
APP_NAME = "ai-for-beginners-x2"
# 只允许宽松开源许可证（Apache-2.0 或 MIT）的模型变体；专有或未知许可证一律拒绝，避免法律风险。
ALLOWED_LICENCES = ("apache-2.0", "mit")
# 允许的任务类型：文本进、文本出的聊天/编码模型；语音识别、嵌入、视觉等模型不能做本课的标签问答，不纳入选择。
CHAT_TASKS = ("chat-completion", "coding")  # text-in, text-out models; speech and embedding models cannot chat
# 工具参数 topic 最大长度（60 字符）：限制模型把整段话塞进工具参数，也让查课匹配保持在短主题范围内。
MAX_TOPIC_LENGTH = 60
# 固定版 SDK 支持的 Python 范围：>=3.11 且 <3.15（左闭右开，元组比较）；超出范围在导入 SDK 之前就给出明确提示。
SUPPORTED_PYTHON = ((3, 11), (3, 15))  # 3.11 up to, but not including, 3.15

# 三个退出码：0 成功；1 失败（运行期错误、空回答、工具往返未完成）；2 跳过（SDK 未安装/版本不符、别名不在目录、模型未下载且未同意下载）。
EXIT_OK, EXIT_FAILED, EXIT_SKIPPED = 0, 1, 2

# 标签任务的系统提示词：定义五个标签 + 要求只输出一个小写标签词；每次 complete 时作为 system 消息发给本地模型。
# 它与 X3-Foundry 的 RUBRIC 含义一致，只是这一课完全在本机推理，不经过 Azure。
SYSTEM_PROMPT = """You sort questions from learners of an AI course into exactly one label.
Labels:
setup - installing or configuring software, environments, kernels, hardware or cloud workspaces
notebook - a problem or question about running a specific lesson notebook
concept - a question about how an AI idea works
ethics - fairness, privacy, responsibility, or safe and honest use of AI
other - anything else about the course itself
Reply with the label only: one lowercase word and nothing else."""

# 普通聊天演示的问题（不带工具）：确认模型能正常生成文本，而不只是回一个标签。
CHAT_PROMPT = "Explain what a perceptron is in one sentence."
# 工具往返演示的问题：明确要求模型调用 lookup_lesson 查“哪一课讲感知机”。
TOOL_QUESTION = "Which lesson in the course covers the perceptron? Use the tool to find it."


# 自定义异常：表示“这台机器上跑不了本课”（没装 SDK、Python 版本不符、别名不在目录、没有 CPU 变体、模型未下载、许可证/任务不合规）。
# 这是“跳过”而不是程序 bug：main() 捕获它后打印 SKIPPED 并返回退出码 2，单元测试也用它验证各条拒绝路径。
class ModelUnavailable(Exception):
    """The lesson cannot run on this machine (no SDK, alias missing, not downloaded). A skip, not a bug."""


# 自定义异常：模型生成的 lookup_lesson 参数不符合 schema 时抛出；run_tool_call 捕获后转成 error 字典返回给模型。
class ToolArgumentError(ValueError):
    """The model produced tool arguments that do not match the tool's schema."""


# --------------------------------------------------------------------------------------
# Part 1: the labelled questions and the scorer (no model needed)
# --------------------------------------------------------------------------------------


# 函数说明：校验题库结构，不合格就抛 ValueError 并指出问题项；通过时静默返回。
# 要求：非空 list；每项是含 id、text、label 的 dict；id 唯一且非空字符串；text 去空白后非空；label 属于五个标签。
# 为什么严格：评分要求题目与预测一一对应，结构错误若不拦截，可能悄悄算错分数或漏题。
def check_dataset(dataset):
    """Raise ValueError unless `dataset` is a list of {"id", "text", "label"} items with unique ids."""
    # 最外层：必须是列表（不能是字典/字符串/None），且至少有一道题。
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("dataset must be a non-empty list")
    # seen 记录已经出现的 id，用于发现重复；问题 id 在报错里用 repr 展示，便于发现空白字符。
    seen = set()
    # 逐项检查：字典且含三个键；id 为非空且未出现过的字符串；text 非空白字符串；label 在五个合法标签内；最后登记 id。
    for item in dataset:
        if not isinstance(item, dict) or not {"id", "text", "label"} <= set(item):
            raise ValueError('every dataset item needs "id", "text" and "label"')
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in seen:
            raise ValueError(f"ids must be unique, non-empty strings (problem with {item['id']!r})")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"question {item['id']} has no text")
        if item["label"] not in LABELS:
            raise ValueError(f"question {item['id']} has a label that is not one of {LABELS}")
        seen.add(item["id"])


# 函数说明：读取本地题库 JSON 并校验结构。输入 path（默认同目录 support_questions.json）；输出 [{id, text, label}, ...]。
# 只读本地文件，不联网；文件缺失/JSON 损坏会抛 OSError / JSONDecodeError，结构不合法由 check_dataset 抛 ValueError。
def load_dataset(path=DEFAULT_QUESTIONS):
    """Read the labelled questions from a JSON file and check their shape."""
    # 用 UTF-8 打开并 json.load 解析；校验交给 check_dataset，不合法时异常向上抛给调用方（main 会转成 FAILED）。
    with open(path, encoding="utf-8") as handle:
        dataset = json.load(handle)
    check_dataset(dataset)
    return dataset


# 函数说明：把模型原始回答归一化成可比较的标签候选。输入任意类型；输出小写字母串（可能为空串）。
# 做法：非字符串 -> 空串；否则去首尾空白、转小写，取第一段连续小写字母 [a-z]+。
# 例：' Setup. ' 与 '**Setup**' 都变 setup；'Label: setup' 变 label（不是标签 -> invalid，体现“只回一个标签词”的要求）；'123' 变空串。
def normalise_answer(raw):
    """Turn a raw model answer into a comparable label.

    Strip, lower-case, then take the first run of letters, so "Setup." and "**Setup**" both
    become "setup". Anything with no letters, or that is not a string, becomes "".
    """
    # 非字符串（None、数字等）不能当标签，返回空串；后续在 _judge 里统一记为 invalid。
    if not isinstance(raw, str):
        return ""
    # 搜索第一段连续小写字母；找不到（空串、纯数字、纯符号）时 match 为 None，返回空串。
    match = re.search(r"[a-z]+", raw.strip().lower())
    return match.group(0) if match else ""


# 评分内部生成器：把两种输入形态统一成按数据集顺序的 (item, 原始回答, 归一化标签或 invalid) 三元组。
# predictions 可以是 {题目 id: 原始回答} 字典（缺 id 视为 invalid，多出未知 id 报错），也可以是与 dataset 等长的 list/tuple（长度不符报错）；
# 其它类型抛 TypeError。先校验题库，保证分母与标签列都可靠。
def _judge(predictions, dataset):
    """Yield (item, raw answer, normalised answer or "invalid") for every question, in dataset order."""
    # 先校验 dataset：后面直接信任 item['id']/['label']/['text'] 的存在与合法性。
    check_dataset(dataset)
    # 字典形态：按 dataset 的顺序用 get 取回答（缺失 id 得到 None -> invalid），未知 id 报错而不悄悄忽略。
    if isinstance(predictions, dict):
        unknown = set(predictions) - {item["id"] for item in dataset}
        if unknown:
            raise ValueError(f"predictions for ids that are not in the dataset: {sorted(unknown)}")
        raw_answers = [predictions.get(item["id"]) for item in dataset]  # a missing id counts as invalid
    # 列表/元组形态：位置即对应关系，数量必须和题目数一致；其它类型（例如直接传字符串）抛 TypeError。
    elif isinstance(predictions, (list, tuple)):
        if len(predictions) != len(dataset):
            raise ValueError(f"got {len(predictions)} predictions for {len(dataset)} questions")
        raw_answers = list(predictions)
    else:
        raise TypeError("predictions must be a dict {id: answer} or a list in dataset order")
    # 逐题归一化：只有落在五个合法标签里才算预测标签，否则（空串、'label'、'i' 等）一律记为 INVALID。
    for item, raw in zip(dataset, raw_answers):
        predicted = normalise_answer(raw)
        yield item, raw, predicted if predicted in LABELS else INVALID


# 函数说明：评分主函数——确定性、无随机、无 I/O。输入 predictions（dict 或 list）与 dataset；
# 输出 {correct, total, invalid, confusion}：correct 为归一化后与期望标签相等的数量；total 恒为 len(dataset)；
# invalid 为空回答或非标签回答的数量（仍计入 total）；confusion[期望][预测] 为计数，行列为五标签 + invalid，每格都存在。
def score_labels(predictions, dataset):
    """Score predicted labels against the labelled dataset. Deterministic: no randomness, no I/O.

    `predictions` is a dict {question id: raw answer} or a list of raw answers in dataset order.
    Returns {"correct", "total", "invalid", "confusion"}:
      correct   answers that equal the expected label after normalising,
      total     the number of questions (the denominator, always len(dataset)),
      invalid   answers that were empty or not one of the five labels (also counted in the total),
      confusion confusion[expected][predicted] = how many questions, with every cell present.
    """
    # 预填完整混淆矩阵：每个期望标签一行，每行六列（五个标签 + invalid）初始为 0，保证任何格子都能查到。
    confusion = {expected: {predicted: 0 for predicted in (*LABELS, INVALID)} for expected in LABELS}
    correct = invalid = 0
    # 逐题计数：先给 confusion[期望][预测] 加一；correct 用 if 明确累计；invalid 单独累计；total 不因无效回答而缩小。
    for item, _raw, predicted in _judge(predictions, dataset):
        confusion[item["label"]][predicted] += 1
        if predicted == item["label"]:
            correct += 1
        if predicted == INVALID:
            invalid += 1
    # 返回四个约定键；total 永远是题目总数，即使有缺失或无效回答也不变。
    return {"correct": correct, "total": len(dataset), "invalid": invalid, "confusion": confusion}


# 函数说明：列出所有未答对题目的明细，供人工复盘。输入同 score_labels；输出按数据集顺序的列表，
# 每项 {id, text, expected, raw, predicted}；能看到模型原始回答与最终判定（如把 setup 答成 notebook），便于分析错误模式。
def review_errors(predictions, dataset):
    """List the questions that were not answered correctly, with the raw answer, for manual review."""
    return [
        {"id": item["id"], "text": item["text"], "expected": item["label"], "raw": raw, "predicted": predicted}
        for item, raw, predicted in _judge(predictions, dataset)
        if predicted != item["label"]
    ]


# 函数说明：把分数格式化成一行，总是显示分母，故意不打印百分比——题目只有 20 道时百分比会夸大一两题的差异。
def format_score(score):
    """One line that always shows the denominator. It deliberately prints no percentage."""
    return (
        f"{score['correct']} of {score['total']} correct; "
        f"{score['invalid']} of {score['total']} answers were empty or not one of the five labels"
    )


# 函数说明：把混淆矩阵格式化成纯文本表。行 = 期望标签，列 = 模型预测（五个标签 + invalid）；
# 对角线是答对数，非对角线能看出系统性偏差（例如总把 setup 看成 notebook）。
def format_confusion(score):
    """A plain-text table: one row per expected label, one column per predicted label."""
    # 列固定为五标签 + invalid；表头占 21 列左对齐，数据列各占 9 列右对齐，让数字对齐易读。
    columns = (*LABELS, INVALID)
    lines = ["expected \\ predicted".ljust(21) + "".join(column.rjust(9) for column in columns)]
    for expected in LABELS:
        row = score["confusion"][expected]
        lines.append(expected.ljust(21) + "".join(str(row[column]).rjust(9) for column in columns))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Part 2: the read-only lookup tool (no model needed, no file or network access)
# --------------------------------------------------------------------------------------

# 查课工具的唯一数据源：每项是 (根 README 里的课程标题, 相对仓库根的路径, 额外关键词元组)。
# (title as written in the course README, path from the repository root, extra keywords).
# A topic matches a lesson when it contains one of the keywords as whole words; a trailing "s" is ignored.
# 匹配规则：主题小写归一化后，标题/关键词作为整词出现（允许词尾一个 s 表复数）就按短语长度加分；
# 长短语更具体、得分更高；主题与标题小写完全相等时先得 1000 分（精确标题永远优先）；同分保留靠前的课程。
LESSONS = (
    # --- 0-课程准备：安装与运行环境 ---
    ("Course Setup", "lessons/0-course-setup/setup.md",
     ("course setup", "setup", "install", "installation", "conda", "miniconda")),
    ("Setup Your Development Environment", "lessons/0-course-setup/how-to-run.md",
     ("development environment", "environment", "how to run", "codespaces", "binder")),
    # --- 1-入门：人工智能简介与历史 ---
    ("Introduction and History of AI", "lessons/1-Intro/README.md",
     ("introduction", "history", "history of ai")),
    # --- 2-符号主义：知识表示与专家系统 ---
    ("Knowledge Representation and Expert Systems", "lessons/2-Symbolic/README.md",
     ("knowledge representation", "expert system", "symbolic", "ontology", "concept graph")),
    # --- 3-神经网络：感知机 → 多层感知机 → 框架与过拟合 ---
    ("Perceptron", "lessons/3-NeuralNetworks/03-Perceptron/README.md",
     ("perceptron",)),
    ("Multi-Layered Perceptron and Creating our own Framework", "lessons/3-NeuralNetworks/04-OwnFramework/README.md",
     ("multi-layered perceptron", "multilayer perceptron", "multi-layer perceptron", "own framework", "mlp")),
    ("Intro to Frameworks (PyTorch/TensorFlow) and Overfitting", "lessons/3-NeuralNetworks/05-Frameworks/README.md",
     ("framework", "pytorch", "tensorflow", "keras", "overfitting")),
    # --- 4-计算机视觉：OpenCV → CNN → 迁移学习 → 自编码器 → GAN → 目标检测 → 语义分割 ---
    ("Intro to Computer Vision. OpenCV", "lessons/4-ComputerVision/06-IntroCV/README.md",
     ("computer vision", "opencv", "intro to computer vision")),
    ("Convolutional Neural Networks", "lessons/4-ComputerVision/07-ConvNets/README.md",
     ("convolutional", "convolution", "cnn", "convnet", "cnn architecture")),
    ("Pre-trained Networks and Transfer Learning", "lessons/4-ComputerVision/08-TransferLearning/README.md",
     ("transfer learning", "pre-trained", "pretrained", "training tricks")),
    ("Autoencoders and VAEs", "lessons/4-ComputerVision/09-Autoencoders/README.md",
     ("autoencoder", "vae")),
    ("Generative Adversarial Networks & Artistic Style Transfer", "lessons/4-ComputerVision/10-GANs/README.md",
     ("generative adversarial", "adversarial", "gan", "style transfer")),
    ("Object Detection", "lessons/4-ComputerVision/11-ObjectDetection/README.md",
     ("object detection", "detection")),
    ("Semantic Segmentation. U-Net", "lessons/4-ComputerVision/12-Segmentation/README.md",
     ("semantic segmentation", "segmentation", "u-net", "unet")),
    # --- 5-自然语言处理：文本表示 → 词嵌入 → 语言模型 → RNN → 生成网络 → Transformer → NER → 大语言模型 ---
    ("Text Representation. Bow/TF-IDF", "lessons/5-NLP/13-TextRep/README.md",
     ("text representation", "bag of words", "bow", "tf-idf", "tfidf")),
    ("Semantic word embeddings. Word2Vec and GloVe", "lessons/5-NLP/14-Embeddings/README.md",
     ("embedding", "word2vec", "glove")),
    ("Language Modeling. Training your own embeddings", "lessons/5-NLP/15-LanguageModeling/README.md",
     ("language modeling", "language modelling", "language model", "own embedding")),
    ("Recurrent Neural Networks", "lessons/5-NLP/16-RNN/README.md",
     ("recurrent", "rnn")),
    ("Generative Recurrent Networks", "lessons/5-NLP/17-GenerativeNetworks/README.md",
     ("generative recurrent", "generative network")),
    ("Transformers. BERT.", "lessons/5-NLP/18-Transformers/README.md",
     ("transformer", "bert")),
    ("Named Entity Recognition", "lessons/5-NLP/19-NER/README.md",
     ("named entity", "entity recognition", "ner")),
    ("Large Language Models, Prompt Programming and Few-Shot Tasks", "lessons/5-NLP/20-LangModels/README.md",
     ("large language model", "llm", "prompt", "few-shot", "few shot")),
    # --- 6-其它主题：遗传算法、深度强化学习、多智能体系统 ---
    ("Genetic Algorithms", "lessons/6-Other/21-GeneticAlgorithms/README.md",
     ("genetic algorithm", "genetic")),
    ("Deep Reinforcement Learning", "lessons/6-Other/22-DeepRL/README.md",
     ("reinforcement learning", "reinforcement", "deep rl")),
    ("Multi-Agent Systems", "lessons/6-Other/23-MultiagentSystems/README.md",
     ("multi-agent", "multiagent", "multi agent")),
    # --- 7-人工智能伦理与负责任的人工智能 ---
    ("AI Ethics and Responsible AI", "lessons/7-Ethics/README.md",
     ("ethic", "responsible ai", "responsible")),
    # --- X-扩展：多模态网络（CLIP、VQGAN） ---
    ("Multi-Modal Networks, CLIP and VQGAN", "lessons/X-Extras/X1-MultiModal/README.md",
     ("multi-modal", "multimodal", "clip", "vqgan")),
)

# 工具名常量：提示词、工具定义、本地执行校验三处都用同一个 lookup_lesson，避免名字不一致导致调用被拒。
TOOL_NAME = "lookup_lesson"
# 工具描述：告诉模型这个工具查课程目录且只读；这是模型判断何时该调用工具的重要依据。
TOOL_DESCRIPTION = "Find the lesson of the AI for Beginners course that covers a topic. Read-only."
# 手工写出的工具 JSON Schema：要求一个对象，只含必填字符串字段 topic，且不允许额外属性；
# SDK 的 add_tool_definition 用它告诉本地模型该传什么参数（本课不依赖 Pydantic，保持纯标准库）。
TOOL_SCHEMA = {
    "type": "object",
    "properties": {"topic": {"type": "string", "description": "A short topic, for example: perceptron"}},
    "required": ["topic"],
    "additionalProperties": False,
}


# 整词匹配短语：前后用负向断言禁止紧邻字母/数字，re.escape 让连字符和点按字面匹配，末尾 s? 允许一个复数 s。
# 输入 text 应已小写归一化；输出 bool。例如 'gan' 不会命中 'organ'，但会命中 'gans'。
def _contains_phrase(text, phrase):
    """True when `phrase` appears in `text` as whole words (an optional plural "s" is allowed)."""
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}s?(?![a-z0-9])", text) is not None


# 函数说明：本地只读查课。输入 topic（任意类型）；输出 {'title', 'path'}（最匹配的课）或 {'error': 原因}。
# 保证：从不抛异常、不读写文件、不联网、不在结果里重复模型给的 topic 文本（防止不可信文本回流到下一次请求）。
def lookup_lesson(topic):
    """Return {"title", "path"} for the lesson that best matches `topic`, or {"error": ...}.

    Reads only the in-file table above. It never raises: a topic that is not a string of 1 to 60
    characters gets an error result instead.
    """
    # 参数边界：不是字符串、长度不在 1..60、或去空白后为空，都返回 error 字典而不是抛异常。
    if not isinstance(topic, str) or not 1 <= len(topic) <= MAX_TOPIC_LENGTH or not topic.strip():
        return {"error": f"topic must be a string of 1 to {MAX_TOPIC_LENGTH} characters"}
    # 归一化：转小写，并用 split/join 把连续空白压成一个空格，方便整词短语匹配（多词短语不被多个空格/换行打断）。
    wanted = " ".join(topic.lower().split())
    # 给每门课打分：主题与标题小写完全相等先得 1000 分（精确标题永远优先）；再加上每个整词命中的关键词长度。
    # 只有严格大于当前最高分才替换，因此同分保留课程表里靠前的课程（结果确定，不依赖遍历顺序之外的因素）。
    best, best_score = None, 0
    for title, path, keywords in LESSONS:
        score = 1000 if wanted == title.lower() else 0  # an exact title always wins
        score += sum(len(keyword) for keyword in keywords if _contains_phrase(wanted, keyword))
        if score > best_score:  # only a strictly better score replaces it, so ties keep the earlier lesson
            best, best_score = (title, path), score
    # 没有任何命中：返回 error 字典；命中：只返回 title 和 path 两个键。
    if best is None:
        return {"error": "no lesson found for that topic"}
    return {"title": best[0], "path": best[1]}


# 函数说明：校验模型生成的工具参数，返回 {'topic': 字符串}；不合法时抛 ToolArgumentError（不执行查课）。
# 输入 raw 可以是已解析 dict 或 JSON 文本；要求是对象且键集合恰好为 {'topic'}（不允许多余键或大小写不同的 Topic），
# topic 必须是非空白字符串且长度 1–60。两种入口最终都只返回干净的 {'topic': topic}。
def parse_tool_arguments(raw):
    """Check the arguments the model produced. Return {"topic": ...} or raise ToolArgumentError."""
    # 已是 dict 直接用；否则用 json.loads 解析文本；解析失败统一转成 ToolArgumentError（from None 隐藏底层细节）。
    if isinstance(raw, dict):
        arguments = raw
    else:
        try:
            arguments = json.loads(raw)
        except (TypeError, ValueError):
            raise ToolArgumentError("arguments are not valid JSON") from None
    # 必须是 dict 且恰好只有 topic 一个键：多余字段、缺失 topic、拼错大小写都拒绝。
    if not isinstance(arguments, dict) or set(arguments) != {"topic"}:
        raise ToolArgumentError('arguments must be an object with exactly one key, "topic"')
    # topic 必须是非空白字符串且长度 1–60；通过后只返回 {'topic': topic}，不携带任何额外内容。
    topic = arguments["topic"]
    if not isinstance(topic, str) or not 1 <= len(topic) <= MAX_TOPIC_LENGTH or not topic.strip():
        raise ToolArgumentError(f"topic must be a string of 1 to {MAX_TOPIC_LENGTH} characters")
    return {"topic": topic}


# 函数说明：执行模型请求的一次工具调用。输入 name（工具名）与 arguments_json（参数）；只有名字是 lookup_lesson 且参数通过校验才真正查课。
# 任何一步不合法都返回 {'error': ...} 固定文案，不执行查询；错误信息不回显模型给的原始文本，防止提示注入回流。
def run_tool_call(name, arguments_json):
    """Run one tool call the model asked for. The lookup only runs when the name and arguments are valid."""
    # 工具名不是 lookup_lesson：直接拒绝；错误里最多展示模型给的名字前 40 字符（截断后的展示，不执行）。
    if name != TOOL_NAME:
        return {"error": f"unknown tool: {str(name)[:40]!r}"}
    # 参数不合法（JSON 解析失败/键不对/topic 超长或空白）：返回 bad arguments 错误，不调用 lookup_lesson。
    try:
        arguments = parse_tool_arguments(arguments_json)
    except ToolArgumentError as problem:
        return {"error": f"bad arguments: {problem}"}
    # 名称与参数都合法才用解析出的 topic 查课；返回 {'title','path'} 或查无结果的 {'error'}。
    return lookup_lesson(arguments["topic"])


# 函数说明：判断回答是否提到工具返回的课程（大小写不敏感）。输入 text 任意类型、result 任意类型；输出 bool。
# 判定标记有两个：完整路径的小写，以及路径倒数第二段（如 03-Perceptron、07-ConvNets 这样的目录名）。
# 为什么两个都认：本地小模型可能只说课程文件夹名而不写完整路径；没有合法 path 的结果（如 error 字典）返回 False。
def answer_uses_result(text, result):
    """True when the answer mentions the lesson folder or path that the tool returned (case-insensitive)."""
    # 类型守卫：text 必须是字符串，result 必须是含 path 键的字典；否则直接 False，避免异常。
    if not isinstance(text, str) or not isinstance(result, dict) or "path" not in result:
        return False
    # 拆出路径的目录名（倒数第二段，若路径只有一段则用整段）与完整路径组成标记集合；任一标记作为子串出现在回答里就为 True。
    parts = result["path"].lower().split("/")
    markers = {result["path"].lower(), parts[-2] if len(parts) > 1 else parts[-1]}
    return any(marker in text.lower() for marker in markers)


# --------------------------------------------------------------------------------------
# Part 3: choosing a model variant (metadata only; nothing is downloaded here)
# --------------------------------------------------------------------------------------


# 函数说明：读取模型变体的设备类型。输入 variant；输出大写设备名（CPU/GPU/NPU），元数据缺失时返回空串。
# 实现要点：variant.info.runtime.device_type 可能是带 .value 的枚举，也可能是字符串；统一转字符串再 upper()。
def device_name(variant):
    """The device a model variant runs on, upper-case ("CPU", "GPU", "NPU"), or "" when unknown."""
    # 逐层 getattr 容错缺少字段的元数据；getattr(device, 'value', device) 同时兼容枚举与普通字符串。
    runtime = getattr(variant.info, "runtime", None)
    device = getattr(runtime, "device_type", None)
    return str(getattr(device, "value", device) or "").upper()


# 函数说明：读取变体的许可证并归一化：缺失/None -> 空串；否则转字符串、去首尾空白、转小写。
# 这样 'MIT'、' Apache-2.0 ' 都能与允许列表（apache-2.0/mit）正确比较；空串不会匹配任何允许项。
def licence_of(variant):
    # 用空串兜底后 strip().lower()；返回空串表示“未知许可证”，admission_problems 会据此拒绝。
    return str(getattr(variant.info, "license", "") or "").strip().lower()


# 函数说明：读取模型变体的文件大小（MB）；元数据没有该字段时返回 None（排序时当 0，展示时按未知处理）。
def size_mb(variant):
    # getattr 默认 None；正常值是数字（int/float），但也可能是 None，调用方需自行兜底。
    return getattr(variant.info, "file_size_mb", None)


# 函数说明：读取变体的任务类型（如 chat-completion、coding、automatic-speech-recognition）；未知返回 None，会被准入检查拒绝。
def task_of(variant):
    # 直接读取 info.task，不做任何猜测；None 表示元数据未提供。
    return getattr(variant.info, "task", None)


# 函数说明：从目录条目的多个变体里挑出本课使用的 CPU 变体。输入 model（含 variants）；输出变体对象或 None。
# 规则：只考虑设备为 CPU 的变体；排序键 (not is_cached, size_mb or 0, id) —— 已下载的优先（not True=False 排最前），
# 其次体积小者优先，最后按 id 字典序打破平局，保证结果确定。为什么选 CPU：普通无专用加速器的机器也能复现实验，不依赖 GPU/NPU。
def choose_variant(model):
    """Pick the CPU variant of a catalogue entry: one that is already downloaded, then the smallest."""
    # 先只保留 CPU 设备变体；一个都没有就返回 None，让 start() 明确报告“没有 CPU 变体”。
    cpu_variants = [variant for variant in model.variants if device_name(variant) == "CPU"]
    if not cpu_variants:
        return None
    # min 的排序键：未缓存=True 排在后面（已缓存即 False 优先），大小 None 当 0，最后按 id 字典序保证确定性。
    return min(cpu_variants, key=lambda variant: (not variant.is_cached, size_mb(variant) or 0, variant.id))


# 函数说明：检查变体是否被本课接纳：许可证必须在 ALLOWED_LICENCES（apache-2.0 / mit），任务必须在 CHAT_TASKS（chat-completion / coding）。
# 输入 variant；输出问题描述列表（空表示允许）。两项检查独立，两个都不满足会返回两条原因。
def admission_problems(variant):
    """Reasons this variant is not allowed in the lesson. An empty list means it is allowed."""
    # 许可证检查：不在允许列表就追加原因，写明实际值（未知显示 unknown）与允许范围；任务检查同理。
    # 返回的问题列表既用于 list_cpu_models 过滤，也用于 start() 构造“为什么这个别名不允许”的异常信息。
    problems = []
    if licence_of(variant) not in ALLOWED_LICENCES:
        problems.append(f"its licence is {licence_of(variant) or 'unknown'}, not one of {', '.join(ALLOWED_LICENCES)}")
    if task_of(variant) not in CHAT_TASKS:
        problems.append(f"its task is {task_of(variant) or 'unknown'}, not one of {', '.join(CHAT_TASKS)}")
    return problems


# 函数说明：检查 Python 版本是否满足固定 SDK 的要求（>=3.11 且 <3.15）。输入 version_info（测试可传元组，默认 sys.version_info）；
# 通过返回 None，否则返回一句说明。为什么在导入 SDK 之前检查：版本不符时 SDK 可能根本导入失败，先给明确提示更友好。
def python_problem(version_info=None):
    """None when this Python version is supported by the pinned SDK, otherwise a message."""
    # 默认取当前解释器版本信息；取前两项组成 (major, minor) 元组与左右边界做包含比较（左闭右开）。
    version_info = version_info or sys.version_info
    if not SUPPORTED_PYTHON[0] <= tuple(version_info[:2]) < SUPPORTED_PYTHON[1]:
        return (
            f"Python {version_info[0]}.{version_info[1]} is not supported by the pinned SDK "
            "(it needs Python 3.11 to 3.14)."
        )
    return None


# --------------------------------------------------------------------------------------
# Part 4: the Foundry Local adapter (the only code that needs the SDK)
# --------------------------------------------------------------------------------------


# 数据类：一次模型回答的结果。text 是回答文本；seconds 是本次调用耗时；prompt_tokens/completion_tokens 与 finish_reason 是
# SDK 上报的元数据，未上报时为 None。@dataclass 自动生成 __init__、repr 与相等比较；asdict 用于写入结果 JSON 记录。
@dataclass
class Completion:
    """One answer from the model, plus what the SDK reported about it (None when not reported)."""

    # 字段依次为：回答文本（必填）、秒数（必填）、提示 token（可选）、生成 token（可选）、结束原因（可选）。
    text: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


# 类说明：本文件中唯一真正接触 Foundry Local SDK 的类——在进程内启动 SDK 管理器，从实时目录选择 CPU 变体，
# 在用户同意后下载/加载模型，聊天并按需执行一次工具往返。其余函数都是纯 Python，所以离线单元测试无需 SDK 或模型。
# 生命周期：构造（只存参数）→ start()（解析别名、选变体）→ download()/load() → complete()/ask_with_tool() → close()（或 with）。
class FoundryLocalModel:
    """Start Foundry Local in this process, pick a CPU variant of an alias, chat and call a tool."""

# 构造函数：只保存配置（别名、可选缓存目录、应用名）并把 SDK/管理器/变体句柄初始化为 None；不导入 SDK、不联网、不下载。
# 真正的启动发生在 start() -> _start_sdk()；这样测试可以创建对象而不触发任何外部动作。
    def __init__(self, alias, cache_dir=None, app_name=APP_NAME):
        # alias 是目录里的模型别名（--list 可查）；cache_dir=None 表示使用 SDK 默认缓存目录；句柄稍后才赋值。
        self.alias = alias
        self.cache_dir = cache_dir
        self.app_name = app_name
        self._sdk = None
        self._manager = None
        self._variant = None

    # -- starting ------------------------------------------------------------------

# 函数说明：导入 SDK 并启动（或复用）进程级管理器；不下载模型、不加载模型。输入无；输出无（副作用是设置 _sdk/_manager）。
# 先检查 Python 版本，再延迟导入 foundry_local_sdk：版本不符或未安装都转成 ModelUnavailable（跳过而非崩溃）。
# 管理器是单例：只有 instance 为 None 时才用 Configuration(...) 初始化，之后复用同一实例，避免重复启动后台进程。
    def _start_sdk(self):
        """Import the SDK and start (or reuse) its manager. Nothing is downloaded or loaded."""
        # 版本检查在导入 SDK 之前：版本不支持时给出比 ImportError 更准确的提示。
        problem = python_problem()
        if problem:
            raise ModelUnavailable(problem)
        # 延迟导入 SDK：只有真正要跑本地模型时才需要它；缺包时提示安装 requirements.txt 并抛 ModelUnavailable。
        try:
            import foundry_local_sdk as sdk
        except ImportError as error:
            raise ModelUnavailable("foundry-local-sdk is not installed. Run: pip install -r requirements.txt") from error
        # 保存模块句柄（后面用 sdk.TextItem 等类型）；管理器未初始化时用配置创建：app_name 标识应用，
        # model_cache_dir=None 用 SDK 默认缓存目录，disable_nonessential_telemetry=True 关闭非必要遥测；已初始化则直接复用。
        self._sdk = sdk
        if sdk.FoundryLocalManager.instance is None:
            configuration = sdk.Configuration(
                app_name=self.app_name,
                model_cache_dir=self.cache_dir,  # None means the SDK's own default cache
                disable_nonessential_telemetry=True,
            )
            sdk.FoundryLocalManager.initialize(configuration)
        self._manager = sdk.FoundryLocalManager.instance

# 函数说明：按别名解析模型并选定变体。输入无（用 self.alias）；输出 describe() 的说明字典。
# 步骤：_start_sdk() → 实时目录 get_model(alias) → choose_variant 选 CPU 变体 → admission_problems 检查许可/任务；
# 任一步不满足都抛 ModelUnavailable（由 main 打印 SKIPPED 并返回 2）。注意：start 只查询目录元数据，不下载模型。
    def start(self):
        """Resolve the alias against the live catalogue and return a description of the chosen variant."""
        self._start_sdk()
        # 别名不在实时目录里：抛 ModelUnavailable，提示用 --list 查看可用别名；不尝试模糊匹配其它模型。
        model = self._manager.catalog.get_model(self.alias)
        if model is None:
            raise ModelUnavailable(f"alias {self.alias!r} is not in the live catalogue (try --list)")
        # 没有 CPU 变体（例如只有 GPU/NPU 版）：跳过，不做跨设备回退。
        variant = choose_variant(model)
        if variant is None:
            raise ModelUnavailable(f"alias {self.alias!r} has no CPU variant")
        # 许可证或任务类型不合规：把 admission_problems 的原因拼进异常，告诉用户为什么这个模型不允许在这里用。
        problems = admission_problems(variant)
        if problems:
            raise ModelUnavailable(f"alias {self.alias!r} is not allowed here: {'; '.join(problems)}")
        # 选中后记下变体句柄；返回说明字典（含别名、变体 id、设备、大小、是否已缓存、是否支持工具调用），供 run_lesson 记录。
        self._variant = variant
        return self.describe()

# 函数说明：列出目录里所有“有合规 CPU 聊天变体”的条目，只读不下载。输入无；输出按大小升序的说明字典列表。
# 遍历 catalog.list_models()，对每个模型用 choose_variant + admission_problems 过滤；最后按 (size_mb or 0, alias) 排序。
    def list_cpu_models(self):
        """Describe every catalogue entry that has an allowed CPU chat variant, smallest first (read-only)."""
        # 启动 SDK 后取到目录；对每个目录条目选出 CPU 变体，没有变体或被准入检查拒绝的就跳过。
        self._start_sdk()
        rows = []
        for model in self._manager.catalog.list_models():
            variant = choose_variant(model)
            if variant is not None and not admission_problems(variant):
                rows.append(self._describe(variant, model.alias))
        return sorted(rows, key=lambda row: (row["size_mb"] or 0, row["alias"]))

# 内部函数：把选中的变体整理成报告/记录用的字典：alias、variant id、task、device、execution_provider、size_mb、licence、
# publisher、cached、supports_tool_calling。输入 variant 与 alias；输出键固定的 dict（缺失字段用 None 兜底，不抛异常）。
    def _describe(self, variant, alias):
        # runtime 可能缺失；execution_provider、publisher 用 getattr 容错；cached 与 supports_tool_calling 直接来自变体元数据。
        runtime = getattr(variant.info, "runtime", None)
        return {
            "alias": alias,
            "variant": variant.id,
            "task": task_of(variant),
            "device": device_name(variant),
            "execution_provider": getattr(runtime, "execution_provider", None),
            "size_mb": size_mb(variant),
            "licence": licence_of(variant),
            "publisher": getattr(variant.info, "publisher", None),
            "cached": variant.is_cached,
            "supports_tool_calling": variant.supports_tool_calling,
        }

# 返回当前已选变体的说明字典（委托给 _describe(self._variant, self.alias)）；必须在 start() 成功之后调用，
# 此时 _variant 已设置；若还没 start，_variant 为 None 会读属性报错，调用方负责先启动。
    def describe(self):
        # 委托给 _describe；只是组装字典，不改变任何状态、不触发下载或加载。
        return self._describe(self._variant, self.alias)

    # -- downloading and loading (always explicit) -----------------------------------

# property：当前变体是否已经下载到本地缓存。调用前必须先 start() 选定变体（_variant 为 None 时会报 AttributeError）。
# run_lesson 用它决定是否要征求下载同意；这里只读取 SDK 的本地状态，不联网。
    @property
    def is_cached(self):
        # 直接读取变体的 is_cached 字段（SDK 根据本地缓存目录判断是否已下载）。
        return self._variant.is_cached

# 函数说明：下载选中的变体到缓存目录（可能耗时且占磁盘，需要网络）。输入 progress 可选回调，SDK 以 0–100 的百分比调用它。
# 只在用户明确同意（--consent-download）后才应调用；本函数本身不检查同意，由 run_lesson 负责把守这个边界。
    def download(self, progress=None):
        """Download the chosen variant. Only call this after the learner has agreed to the download."""
        # 同步阻塞直到下载结束；progress(percent) 由 SDK 在进度变化时调用，progress_printer 把它节流成每 10% 一行。
        self._variant.download(progress)  # progress(percent) is called with a number from 0 to 100

# 函数说明：把已下载的模型加载进内存（到 CPU 设备）。不下载任何东西：未缓存时直接抛 ModelUnavailable。
# 这是“未经同意绝不下载”的硬边界；调用前需先 start() 选定变体。
    def load(self):
        """Load the model into memory. Refuses to run when the model is not downloaded."""
        # 尚未下载：抛 ModelUnavailable，绝不自作主张触发下载；已下载才调用变体的 load() 把模型加载到设备。
        if not self.is_cached:
            raise ModelUnavailable("the model is not downloaded yet, and this lesson only downloads with your consent")
        self._variant.load()

# 函数说明：关闭本地模型资源——已加载的变体先 unload()，再关闭管理器；把句柄置 None 使重复调用安全（幂等）。
# 一般在 finally 中调用；即使从未 start() 过，两个句柄都是 None 也能安全返回。
    def close(self):
        """Unload the model and shut the SDK down. Safe to call more than once."""
        # 先把句柄保存到局部变量并清空 self 上的引用（避免重复关闭/重入）；只卸载确实已加载的变体；管理器非空则 close()。
        variant, manager = self._variant, self._manager
        self._variant = self._manager = None
        if variant is not None and variant.is_loaded:
            variant.unload()
        if manager is not None:
            manager.close()

# 上下文管理器协议：with FoundryLocalModel(...) as model 时返回对象自身；退出 with 时由 __exit__ 调用 close() 释放资源。
    def __enter__(self):
        return self

# 退出 with 时无论块内是否异常都调用 close() 释放模型与 SDK 管理器；返回 None 表示不吞异常，异常继续向外传播。
    def __exit__(self, *_):
        self.close()

    # -- chatting --------------------------------------------------------------------

# 生成器：递归产出响应里的每个条目，包括 MessageItem 内部的 parts（SDK 把文本、工具调用、推理等包在消息分片里）。
# 输入 items（可迭代的响应条目）；输出逐个条目。为什么递归：文本和 ToolCallItem 可能在嵌套的 message.parts 里，不展开就会漏掉。
    def _nested_items(self, items):
        """Yield every item of a response, including the parts inside each message."""
        # 先产出自条；如果是 MessageItem，再递归产出它的 parts（可能多层嵌套）。
        for item in items:
            yield item
            if isinstance(item, self._sdk.MessageItem):
                yield from self._nested_items(item.parts)

# 函数说明：拼接响应里的“普通回答文本”并去首尾空白。输入 items；输出字符串。
# 只收集递归展开后是 TextItem 且 type 为 DEFAULT 的条目：跳过推理（reasoning）等非最终回答的文本，避免把内部思考当答案。
    def _text_of(self, items):
        """Join the plain answer text of a response (reasoning parts are left out)."""
        sdk = self._sdk
        # 遍历嵌套条目：isinstance(item, sdk.TextItem) 过滤文本；type == TextItemType.DEFAULT 排除推理等其它类型；
        # 把文本片段 join 起来再 strip()，空响应得到空串。
        return "".join(
            item.text
            for item in self._nested_items(items)
            if isinstance(item, sdk.TextItem) and getattr(item, "type", None) == sdk.TextItemType.DEFAULT
        ).strip()

# 构造请求选项：temperature=0.0（贪心解码，尽量可复现）+ max_output_tokens（限制回答长度、耗时与资源占用）；
# tool_choice 为 None 时不设置工具选择（普通聊天），否则写入 ToolChoice（如 REQUIRED 强制调工具、NONE 禁止调工具）。
# 输入 max_output_tokens 与可选 tool_choice；输出 sdk.RequestOptions。
    def _options(self, max_output_tokens, tool_choice=None):
        sdk = self._sdk
        # SearchOptions 承载温度与最大输出 token；有 tool_choice 时一并放入 RequestOptions，否则只带搜索选项。
        search = sdk.SearchOptions(temperature=0.0, max_output_tokens=max_output_tokens)  # temperature 0: repeatable
        if tool_choice is None:
            return sdk.RequestOptions(search=search)
        return sdk.RequestOptions(search=search, tool_choice=tool_choice)

# 函数说明：一次普通问答（不带工具）。输入 system（可为 None）、user、max_output_tokens（标签题默认 16，足够一个标签词）；输出 Completion。
# 关键边界：每次新建 ChatSession，所以每道题都是全新对话、历史不会泄漏；模型在本地推理，本函数不访问网络。
# 流程：建会话 → 设选项 → 组装 system/user 消息 → 在 with 块内读取文本、用量、结束原因 → 组装 Completion 返回。
    def complete(self, system, user, max_output_tokens=16):
        """Ask one question and return a Completion. Each call uses a fresh chat session, so no history leaks."""
        # 取 SDK 模块句柄；开始计时。ChatSession(self._variant) 创建新会话（退出 with 时释放），随后设置温度和最大 token。
        sdk = self._sdk
        started = time.perf_counter()
        with sdk.ChatSession(self._variant) as session:
            session.set_options(self._options(max_output_tokens))
            # 构造 Request：system 非空时先加系统消息，再加用户消息；在 with request, session.process_request(request) as response
            # 块内读取结果——响应只在块内有效，离开块后不能再访问。
            request = sdk.Request()
            if system:
                request.add_item(sdk.MessageItem.system(system))
            request.add_item(sdk.MessageItem.user(user))
            with request, session.process_request(request) as response:
                # Read everything inside this block: the response only lives until the block ends.
                # 必须在 with 块内读完：普通文本、usage、finish_reason 都在这里取出，离开块后 response 可能失效。
                text = self._text_of(response)
                usage = response.get_usage()
                finish = response.finish_reason
        # 组装 Completion：seconds 是 perf_counter 差值；token 用 getattr 容错 None；finish_reason 可能是带 .name 的枚举或 None。
        return Completion(
            text=text,
            seconds=time.perf_counter() - started,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=finish.name.lower() if hasattr(finish, "name") else None,
        )

# 函数说明：一次工具往返演示（只回答第一个工具调用）：(1) 强制模型先调用 lookup_lesson（ToolChoice.REQUIRED），找到第一个 ToolCallItem；
# (2) 本地用 run_tool_call 校验参数并执行查课（坏参数不会执行）；(3) 把 ToolResultItem 发回同一会话并禁止再调工具（ToolChoice.NONE），取最终文本。
# 输入 question 与 max_output_tokens；输出 {question, tool_call, tool_result, final_text, steps}。
# 若模型元数据明确不支持工具调用（supports_tool_calling is False），直接抛 ModelUnavailable，让主流程跳过演示而不是失败。
    def ask_with_tool(self, question, max_output_tokens=200):
        """Run the tool round trip once and return what happened at each step.

        Step 1: the model must call the tool (we force that, so the demo always shows the call).
        Step 2: we check the arguments, run the lookup ourselves, and send the result back.
        Step 3: the model writes the final answer. Only the first tool call is answered.
        """
        sdk = self._sdk
        # 只有明确为 False 才拒绝；None 表示元数据未知，仍尝试调用。
        if self._variant.supports_tool_calling is False:
            raise ModelUnavailable("the model's metadata says it does not support tool calling")
        # outcome 初始结构：tool_call/tool_result 为 None 表示没发生；steps 记录每一步的耗时与 token。
        outcome = {"question": question, "tool_call": None, "tool_result": None, "final_text": "", "steps": []}
        # 新建会话并注册工具定义（名字、描述、JSON Schema 序列化为字符串）；开始第一段计时。
        with sdk.ChatSession(self._variant) as session:
            session.add_tool_definition(
                name=TOOL_NAME, description=TOOL_DESCRIPTION, json_schema=json.dumps(TOOL_SCHEMA)
            )
            started = time.perf_counter()
            # 第一段请求：只含用户问题；tool_choice=REQUIRED 强制模型先调用工具（演示需要；真实应用可让模型自选）。
            first = sdk.Request().add_item(sdk.MessageItem.user(question))
            first.set_options(self._options(max_output_tokens, sdk.ToolChoice.REQUIRED))
            call = None
            # 在响应块内找第一个 ToolCallItem：arguments 统一成 JSON 字符串（字符串原样、dict 则 dumps）；
            # 记录 call_id/name/arguments 到局部 call；把第一阶段耗时与 token 写进 steps。
            with first, session.process_request(first) as response:
                for item in self._nested_items(response):
                    if isinstance(item, sdk.ToolCallItem):
                        arguments = item.arguments if isinstance(item.arguments, str) else json.dumps(item.arguments)
                        call = {"call_id": item.call_id, "name": item.name, "arguments": arguments}
                        break
                outcome["steps"].append(self._step("tool_call", started, response))
            # 模型没按强制要求给出工具调用（异常情况）：保留 steps 直接返回，tool_call 仍为 None，上层据此判失败。
            if call is None:
                return outcome
            # 记录工具调用的名字与参数原文到 outcome；随后本地执行 run_tool_call（内部先校验再查课），结果记为 tool_result。
            outcome["tool_call"] = {"name": call["name"], "arguments": call["arguments"]}
            outcome["tool_result"] = run_tool_call(call["name"], call["arguments"])

            # 第二段请求：把工具结果包装成 ToolResultItem（call_id 与前面调用对应，result 为 JSON 字符串）；
            # tool_choice=NONE 禁止再调工具，确保这次只要最终回答文本；同时开始第二段计时。
            started = time.perf_counter()
            follow_up = sdk.Request().add_item(
                sdk.ToolResultItem(call_id=call["call_id"], result=json.dumps(outcome["tool_result"]))
            )
            follow_up.set_options(self._options(max_output_tokens, sdk.ToolChoice.NONE))
            # 在同一会话里处理 follow_up，取最终文本；记录第二阶段耗时与 token；退出 ChatSession 时释放会话。
            with follow_up, session.process_request(follow_up) as final_response:
                outcome["final_text"] = self._text_of(final_response)
                outcome["steps"].append(self._step("final_answer", started, final_response))
        return outcome

# 静态方法：构造一步的统计字典 {step, seconds, prompt_tokens, completion_tokens}。输入 name、started 时间戳、response；输出 dict。
# usage 从 response.get_usage() 取；字段用 getattr 默认 None，保证结果可 JSON 序列化；不需要 self 所以用 staticmethod。
    @staticmethod
    def _step(name, started, response):
        # usage 可能缺失部分字段；getattr 默认 None，未知用量如实记为 None。
        usage = response.get_usage()
        return {
            "step": name,
            "seconds": time.perf_counter() - started,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }


# --------------------------------------------------------------------------------------
# Part 5: the labelling loop and the report (works with any object that has `complete`)
# --------------------------------------------------------------------------------------


# 把题目文本包装成用户消息：'Question: <题目>' 换行后接 'Label:'，末尾的 Label: 引导模型直接续写一个标签词。
# 输入 question 字符串；输出字符串。每道题都用同一模板，与系统提示词配合保证标注格式一致。
def build_user_message(question):
        # 用真实的换行符把题目与 Label: 分成两行；模型只需在冒号后补一个标签词。
    return f"Question: {question}\nLabel:"


# 函数说明：标注循环——对数据集中每道题调用一次 model.complete(system_prompt, 用户消息, max_output_tokens)，收集原始回答与每次调用统计。
# 输入 model（任何实现 complete 的对象，测试可用 FakeModel 代替真实 SDK）、dataset、system_prompt、max_output_tokens、可选 on_result 回调；
# 输出 {'answers': {id: 原始回答}, 'calls': [{id, raw, seconds, prompt_tokens, completion_tokens, finish_reason}, ...]}。
def label_questions(model, dataset, system_prompt=SYSTEM_PROMPT, max_output_tokens=16, on_result=None):
    """Ask `model` for a label for every question. Returns {"answers": {id: raw}, "calls": [...]}."""
    # answers 与 calls 一一对应：answers 交给评分器，calls 交给 summarise_calls 汇总并写入结果 JSON。
    answers, calls = {}, []
        # 逐题独立调用 complete（没有会话状态传递）：原始文本直接作为答案保存；空文本也会被评分器记为 invalid，不做修补。
    for item in dataset:
        completion = model.complete(system_prompt, build_user_message(item["text"]), max_output_tokens)
        answers[item["id"]] = completion.text
        # 记录每次调用的完整信息：题目 id、原始回答、秒数、prompt/completion token（未上报为 None）、finish_reason。
        call = {
            "id": item["id"],
            "raw": completion.text,
            "seconds": completion.seconds,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "finish_reason": completion.finish_reason,
        }
        calls.append(call)
        # 若传入回调，就立刻把 (item, call) 交给它展示（run_lesson 用它打印每题期望标签、原始回答与耗时）。
        if on_result:
            on_result(item, call)
    return {"answers": answers, "calls": calls}


# 函数说明：汇总一组 call 的延迟与 token。输入 calls 列表；输出 {calls, total_seconds, median_seconds, max_seconds, prompt_tokens, completion_tokens}。
# 延迟：总和/中位数/最大值（保留两位小数，空列表时中位数与最大值为 None）；token：只有每次调用都上报了该字段才求和，否则 None。
def summarise_calls(calls):
    """Latency in seconds, plus token totals only when every call reported them."""
    # 延迟统计取 seconds 列表：sum 后 round 两位；statistics.median 对偶数个取中间两数平均；空列表用 None 避免报错。
    seconds = [call["seconds"] for call in calls]
    summary = {
        "calls": len(calls),
        "total_seconds": round(sum(seconds), 2),
        "median_seconds": round(statistics.median(seconds), 2) if seconds else None,
        "max_seconds": round(max(seconds), 2) if seconds else None,
    }
    # token 总量：列表非空且每个值都非 None 才 sum，否则 None——不把“部分调用缺失”当成完整总量。
    for key in ("prompt_tokens", "completion_tokens"):
        values = [call[key] for call in calls]
        summary[key] = sum(values) if values and all(value is not None for value in values) else None
    return summary


# 函数说明：把 summarise_calls 的结果格式化成一行：调用次数、总耗时、中位数、最慢耗时、token（提示 + 生成）。
# 只有 prompt_tokens 与 completion_tokens 都非 None 才显示具体数字，否则说明 tokens not reported。
def format_summary(summary):
    # 默认文案 tokens not reported；两类 token 都完整上报时才显示“prompt + completion tokens”。
    tokens = "tokens not reported"
    if summary["prompt_tokens"] is not None and summary["completion_tokens"] is not None:
        tokens = f"{summary['prompt_tokens']} prompt + {summary['completion_tokens']} completion tokens"
    return (
        f"{summary['calls']} calls, {summary['total_seconds']} s in total "
        f"(median {summary['median_seconds']} s, slowest {summary['max_seconds']} s); {tokens}"
    )


# 读取已安装的 foundry-local-sdk 版本字符串；未安装时返回 'not installed'（不抛异常）。
# 用于启动时打印环境信息和写入结果记录，方便复现问题；只读本地包元数据，不联网。
def sdk_version():
    # metadata.version 从已安装包的元数据读取版本；包不存在抛 PackageNotFoundError，这里捕获并返回提示文本。
    try:
        return metadata.version("foundry-local-sdk")
    except metadata.PackageNotFoundError:
        return "not installed"


# 函数说明：生成“下载前须知”的事实文本：别名、变体 id、设备、大小（未知则写 an unknown size）、许可证、存储位置。
# 输入 card 字典与 cache_dir；输出多行字符串。隐私细节：只说“你选择的缓存文件夹”或“SDK 默认缓存目录”，不显示实际完整路径。
# 读取这段文字不会下载任何东西；它由 consent_message 在未同意下载时展示。
def download_facts(card, cache_dir):
    """What a download would involve, in plain text. Reading it downloads nothing."""
    # size 缺失时写 an unknown size；cache_dir 非空只说“你选的缓存文件夹”（不暴露路径），否则说 SDK 默认缓存目录。
    size = f"{card['size_mb']} MB" if card["size_mb"] else "an unknown size"
    where = "the cache folder you chose" if cache_dir else "the SDK's default model cache folder"
    return (
    # 按固定顺序拼出多行说明，供同意提示嵌入；每行两个空格缩进，便于阅读。
        f"  alias:    {card['alias']}\n"
        f"  variant:  {card['variant']}\n"
        f"  device:   {card['device']}\n"
        f"  download: {size}\n"
        f"  licence:  {card['licence']}\n"
        f"  stored in: {where}"
    )


# 函数说明：模型尚未下载且用户没给 --consent-download 时显示的同意请求。输入 card 字典与 cache_dir；输出字符串。
# 内容：先说明“尚未下载任何东西”，列出 download_facts 的事实（大小/许可证/存储位置），再告诉用户同意方式（加 --consent-download 重跑）。
def consent_message(card, cache_dir):
    # 首行说明未下载；插入 facts；最后一行明确“尚未下载”与如何同意；run_lesson 返回 EXIT_SKIPPED 前打印它。
    return (
        "This model is not downloaded yet.\n"
        f"{download_facts(card, cache_dir)}\n"
        "Nothing has been downloaded. To agree to the download, run again with --consent-download."
    )


# 函数说明：返回一个给 FoundryLocalModel.download 用的进度回调。输入无；输出函数 show(percent)。
# SDK 每报告一次百分比就调用 show，show 按每 10% 的整数档只打印一行（0%、10%、…、100%），避免刷屏。
def progress_printer():
    """A progress callback for `FoundryLocalModel.download` that prints one line per 10 percent."""
    # shown 字典保存上次打印过的档位（-1 表示还没打印）；用可变容器让内层 show 能更新它。
    shown = {"step": -1}

    # 内层进度回调：把百分比归到 0..10 档（int(percent // 10)）；只有跨档才打印。
    def show(percent):
        # step 是档位；与上次相同就跳过；min(percent, 100) 防止 SDK 报告超过 100；flush=True 让进度立即显示。
        step = int(percent // 10)
        if step != shown["step"]:
            shown["step"] = step
            print(f"  downloaded {min(percent, 100):.0f}%", flush=True)

    return show


# 构造命令行解析器：--alias（必填除非 --list）、--list、--cache-dir、--consent-download、--questions、--system-prompt-file、
# --limit、--skip-tool、--results-json；返回 argparse.ArgumentParser。这里只定义参数，不读文件、不联网、不下载。
def build_parser():
    parser = argparse.ArgumentParser(description="Label support questions with a small local model.")
    # 模型选择与列出：--alias 没有默认值；--list 只列目录后退出，不下载模型。
    parser.add_argument("--alias", help="Foundry Local model alias to use (see --list); there is no default")
    parser.add_argument("--list", action="store_true", help="list models that this lesson can use, then stop")
    # 缓存目录与下载同意：--consent-download 是唯一会触发下载的开关（默认绝不下载）；--cache-dir 省略时用 SDK 默认目录。
    parser.add_argument("--cache-dir", help="folder with your downloaded models (omit to use the SDK default)")
    parser.add_argument("--consent-download", action="store_true",
                        help="agree to download the model if it is not downloaded yet")
    # 题库、系统提示词、题数上限：--limit 只取前 N 题，评分分母随之变为 N（结果里会体现）。
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="labelled questions JSON file")
    parser.add_argument("--system-prompt-file", help="text file with your own system prompt (omit to use the built-in one)")
    parser.add_argument("--limit", type=int, help="only use the first N questions (the score then uses N as the total)")
    # 输出控制：--skip-tool 跳过工具演示；--results-json 把原始回答、计时与评分写进指定文件。
    parser.add_argument("--skip-tool", action="store_true", help="skip the tool round trip")
    parser.add_argument("--results-json", help="write the raw answers, timings and score to this JSON file")
    return parser


# 打印模型说明卡片（== Model == 下的键值列表），键顺序固定：alias、variant、task、device、execution_provider、size_mb、
# licence、publisher、cached、supports_tool_calling。输入 card 字典；无返回值。让人一眼看清实际用了哪个变体、是否已下载。
def _print_card(card):
    # 按固定键顺序打印；card 中不含敏感信息（只有“是否已缓存”，没有本地路径）。
    print("== Model ==")
    for key in ("alias", "variant", "task", "device", "execution_provider", "size_mb", "licence", "publisher", "cached",
                "supports_tool_calling"):
        print(f"  {key}: {card[key]}")


# 处理 --list：调用 model.list_cpu_models() 获取所有有合规 CPU 聊天变体的模型（只读目录、不下载），打印数量与每个模型的
# 别名、大小、是否已下载、是否支持工具调用（yes/no/unknown 三态）。输入 model；输出 EXIT_OK（0）。
def run_list(model):
    # 先打印总数说明与允许的许可证范围；再逐行打印：别名左对齐 30 列、大小右对齐 6 列、下载状态与工具调用能力。
    rows = model.list_cpu_models()
    print(f"{len(rows)} chat models have a CPU variant with licence {' or '.join(ALLOWED_LICENCES)} (smallest first):")
    for row in rows:
        tools = {True: "yes", False: "no", None: "unknown"}.get(row["supports_tool_calling"], "unknown")
        print(f"  {row['alias']:<30} {str(row['size_mb']):>6} MB  downloaded={'yes' if row['cached'] else 'no':<3}  tool calling={tools}")
    return EXIT_OK


# 读取系统提示词：path 为空/None 时返回内置 SYSTEM_PROMPT；否则从 UTF-8 文件读取并去掉首尾空白。输入 path；输出提示词字符串。
# 文件为空（或全是空白）抛 ValueError，防止把空系统提示发给模型；文件不存在会抛 OSError（由 main 的通用异常处理转成 FAILED）。
def load_system_prompt(path=None):
    """The built-in system prompt, or the text of the file you pass (it must not be empty)."""
    # 未指定文件就用内置提示；指定了则读取并 strip；结果为空字符串时抛 ValueError，在模型启动前就拦下。
    if not path:
        return SYSTEM_PROMPT
    prompt = Path(path).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("the system prompt file is empty")
    return prompt


# 函数说明：完整的本地标注实验流程。输入 model 与命令行参数 args；输出 EXIT_OK / EXIT_FAILED / EXIT_SKIPPED。
# 流程：读题库与提示词 → 启动 SDK 并选变体 → 未下载时征求同意（无同意打印事实并返回 EXIT_SKIPPED）→ 下载/加载 →
#       一次普通聊天 → 逐题标注并评分 → 可选的工具往返演示 → 可选写结果 JSON。
# 边界：只有用户给了 --consent-download 才会下载模型；所有推理都在本机进行，不连接云端 Foundry 项目；仅首次下载可能访问网络。
def run_lesson(model, args):
    # 读取题库并按 --limit 截取前 N 题（评分分母随之变化）；读取系统提示词（空文件会在这里先抛 ValueError，模型还没启动）。
    dataset = load_dataset(args.questions)
    if args.limit:
        dataset = dataset[: args.limit]
    system_prompt = load_system_prompt(args.system_prompt_file)
    # record 是最终写入 results-json 的报告：Python/平台/SDK 版本、别名、系统提示词，后续再补模型卡片、聊天、逐题调用、评分、计时、错题与工具往返。
    record = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sdk": sdk_version(),
        "alias": args.alias,
        "system_prompt": system_prompt,
    }
    # 打印提示词来源（内置或文件名）；model.start() 解析别名并选 CPU 变体，结果写入 record 并打印模型卡片；
    # 别名缺失、无 CPU 变体或许可证/任务不合规都会抛 ModelUnavailable，由 main 转成 SKIPPED。
    print(f"System prompt: {'built-in' if not args.system_prompt_file else 'from ' + Path(args.system_prompt_file).name}")
    card = model.start()
    record["model"] = card
    _print_card(card)

    # 下载同意门槛：模型未缓存且没有 --consent-download -> 打印同意说明（大小/许可证/存储位置）并返回 EXIT_SKIPPED，
    # 此时下载 0 次、加载 0 次；只有显式同意才调用 download(progress_printer()) 并按缓存状态加载。
    if not model.is_cached:
        if not args.consent_download:
            print(consent_message(card, args.cache_dir))
            return EXIT_SKIPPED
        print("You agreed to the download with --consent-download. Downloading ...")
        model.download(progress_printer())
    model.load()

    # 一次普通聊天演示（不带工具）：max_output_tokens=80；打印提示、回答、耗时、token 与结束原因；
    # 用 asdict 把 Completion 转成字典存进 record['chat']；回答为空视为失败，返回 EXIT_FAILED（1）。
    print("\n== One chat completion ==")
    chat = model.complete(None, CHAT_PROMPT, max_output_tokens=80)
    print(f"  prompt: {CHAT_PROMPT}")
    print(f"  answer: {chat.text!r}")
    print(f"  {chat.seconds:.2f} s, tokens: {chat.prompt_tokens} prompt + {chat.completion_tokens} completion, "
          f"finish: {chat.finish_reason}")
    record["chat"] = asdict(chat)
    if not chat.text:
        print("FAILED: the chat answer was empty")
        return EXIT_FAILED

    # 进入标注阶段：定义 show 回调打印每题 id、期望标签、原始回答（repr 让空白可见）和耗时；label_questions 逐题调用 complete（每题新会话）。
    print(f"\n== Labelling {len(dataset)} questions ==")

    def show(item, call):
        print(f"  {item['id']} expected={item['label']:<8} raw={call['raw']!r:<14} {call['seconds']:.2f} s")

    run = label_questions(model, dataset, system_prompt=system_prompt, on_result=show)
    # 用 score_labels 评分（归一化后比对），用 summarise_calls 汇总耗时与 token；打印分数、混淆矩阵与计时；用 review_errors 取出错题。
    score = score_labels(run["answers"], dataset)
    summary = summarise_calls(run["calls"])
    print(f"\nScore: {format_score(score)}")
    print(format_confusion(score))
    print(f"Timing: {format_summary(summary)}")
    errors = review_errors(run["answers"], dataset)
    # 打印所有需要人工复盘的题目（期望 vs 预测 vs 原始回答 + 题目文本）；把全部结果补进 record，供 --results-json 写盘。
    print(f"\nQuestions to review by hand ({len(errors)} of {score['total']}):")
    for error in errors:
        print(f"  {error['id']} expected={error['expected']} got={error['predicted']} raw={error['raw']!r}")
        print(f"      {error['text']}")
    record.update(calls=run["calls"], score=score, timing=summary, errors=errors)

    # 先假定成功；工具往返演示默认执行；若模型不支持工具调用（ModelUnavailable），只打印 skipped，不影响整体成功状态。
    status = EXIT_OK
    if not args.skip_tool:
        print("\n== Tool round trip ==")
        try:
            tool = model.ask_with_tool(TOOL_QUESTION)
        except ModelUnavailable as problem:
            print(f"  skipped: {problem}")
        else:
            # 成功拿到工具 outcome：写进 record；用 answer_uses_result 判断最终文本是否提到工具返回的课程路径或文件夹名；
            # 打印调用、结果、最终文本与两步统计；若没有工具调用、工具结果是 error、或最终文本为空，则判失败（退出码 1）。
            record["tool"] = tool
            used = answer_uses_result(tool["final_text"], tool["tool_result"])
            print(f"  question:    {TOOL_QUESTION}")
            print(f"  tool call:   {tool['tool_call']}")
            print(f"  tool result: {tool['tool_result']}")
            print(f"  final text:  {tool['final_text']!r}")
            for step in tool["steps"]:
                print(f"  {step['step']}: {step['seconds']:.2f} s, tokens: "
                      f"{step['prompt_tokens']} prompt + {step['completion_tokens']} completion")
            print(f"  answer mentions the lesson folder or path from the tool result: {used}")
            record["tool"]["answer_uses_result"] = used
            if tool["tool_call"] is None or "error" in (tool["tool_result"] or {}) or not tool["final_text"]:
                print("FAILED: the tool round trip did not complete")
                status = EXIT_FAILED
    # 可选：把 record 以 UTF-8、缩进 2、保留非 ASCII 字符的 JSON 写入 --results-json 指定文件（末尾换行）；目录不存在等错误由 main 捕获为 FAILED。
    if args.results_json:
        with open(args.results_json, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    # 返回最终状态码（0 或 1）；SKIPPED 只可能在更早的下载同意检查处返回。
    return status


# 命令行主入口：解析参数 → 校验（必须给 --alias 除非 --list；--limit >= 1）→ 配置标准输出编码容错 → 打印 Python 与 SDK 版本 →
# 创建 FoundryLocalModel → 分派 run_list 或 run_lesson → 统一捕获异常 → finally 关闭模型。输入 argv（测试可传）；输出退出码 0/1/2。
def main(argv=None):
    # 解析参数；既没 --list 也没 --alias 时 parser.error 打印用法并以退出码 2 结束；--limit 给了但小于 1 同样由 parser.error 拒绝。
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.list and not args.alias:
        parser.error("--alias is required (run with --list to see the aliases you can use)")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    # 标准输出若支持 reconfigure，把编码错误从“抛异常”改为“替换字符”，避免模型输出里的特殊字符让程序崩溃；
    # 打印 Python 与 SDK 版本，便于复现实验环境。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(f"Python {platform.python_version()}, foundry-local-sdk {sdk_version()}")
    # 创建适配器对象：此时还未启动 SDK、不下载模型；alias 为空只在 --list 时出现（列目录不需要别名）。
    model = FoundryLocalModel(args.alias or "", cache_dir=args.cache_dir)
    # 分派：--list 列模型；否则跑完整流程。ModelUnavailable 统一打印 SKIPPED 并返回 2（跳过不是错误）。
    try:
        return run_list(model) if args.list else run_lesson(model, args)
    except ModelUnavailable as problem:
        print(f"SKIPPED: {problem}")
        return EXIT_SKIPPED
    # 其它异常（文件读取失败、JSON 解析错误、SDK 内部错误等）打印类型与消息并返回 1；不打印长 traceback，初学者也能看懂。
    except Exception as error:  # noqa: BLE001 - show any other failure plainly instead of a long traceback
        print(f"FAILED: {type(error).__name__}: {error}")
        return EXIT_FAILED
    # finally 保证无论成功失败都调用 model.close() 释放模型与 SDK 管理器（close 幂等，未启动时也安全）。
    finally:
        model.close()


# 脚本入口：直接运行时 sys.exit(main()) 把返回码交给操作系统；被 import 时不执行，因此单元测试可以安全导入本模块。
if __name__ == "__main__":
    sys.exit(main())

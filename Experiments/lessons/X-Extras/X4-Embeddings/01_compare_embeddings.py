# 本文件：X4 嵌入实验的主脚本（comparison lab）。
# 做什么：用 20 条带标签的支持问题，对比两种文本表示方法——
#   1) 词袋（bag of words）基线：只数每个词出现几次；
#   2) 本地嵌入模型：把整句话变成一个语义向量。
# 比较方式：留一法最近邻（拿每条问题去找最相似的另一条，看标签是否一致）＋句子对余弦相似度。
# 怎么运行：先 python 01_compare_embeddings.py --list 查看可用的 CPU 模型；
#           再加 --alias <模型别名> 跑实验；只有显式带 --consent-download 时才会下载模型。
"""Compare a bag-of-words baseline with a local embedding model on 20 made-up support questions.

Everything runs on your computer through Foundry Local. There is no account, no key and no network call
after the model is downloaded (the download needs your consent).

Run it from this folder:
    python 01_compare_embeddings.py --list
    python 01_compare_embeddings.py --alias <alias> [--consent-download] [--cache-dir <folder>]
"""

# 标准库导入：argparse 解析命令行，json 写出结果，platform 记录系统信息，sys/time 处理退出码与计时，metadata 查 SDK 版本。
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib import metadata

# 导入同目录的辅助模块（纯数学、词袋、评分与文本格式化逻辑都在里面，不依赖 SDK）。
import embedding_tools as tools

# 应用名：SDK 用它给缓存目录命名（本机会生成 .ai-for-beginners-x4 文件夹）；测试会检查它与 README 一致。
APP_NAME = "ai-for-beginners-x4"
# 只允许 Apache-2.0 或 MIT 许可的模型变体，避免实验用到许可不明的权重。
ALLOWED_LICENCES = ("apache-2.0", "mit")
# 只接受任务类型为 embeddings 的模型；聊天模型不能拿来当嵌入模型用。
EMBEDDING_TASK = "embeddings"
# SDK 支持的 Python 版本区间：>=3.11 且 <3.15（即 3.11 到 3.14）。
SUPPORTED_PYTHON = ((3, 11), (3, 15))  # 3.11 up to, but not including, 3.15

# 三种退出码：0 成功；1 运行失败（打印 FAILED）；2 主动跳过（缺 SDK、未同意下载、别名不存在等）。
EXIT_OK, EXIT_FAILED, EXIT_SKIPPED = 0, 1, 2


# 自定义异常：凡是“环境或模型不具备条件”的情况都抛它；main 捕获后打印 SKIPPED 并返回退出码 2。
class ModelUnavailable(Exception):
    """The model or the SDK cannot be used here. The message is safe to show to the learner."""


# --------------------------------------------------------------------------------------
# Part 1: choosing a model variant (metadata only; nothing is downloaded here)
# --------------------------------------------------------------------------------------


# 取模型变体运行的设备类型（CPU/GPU/NPU）并转成大写；字段缺失或为 None 时返回空字符串，避免调用方崩溃。
def device_name(variant):
    """The device a model variant runs on, upper-case ("CPU", "GPU", "NPU"), or "" when unknown."""
# 逐层用 getattr 取属性：SDK 的数据结构里 runtime/device 都可能为 None，任何一层缺失都要能安全降级。
    runtime = getattr(variant.info, "runtime", None)
    device = getattr(runtime, "device_type", None)
# 有的 SDK 版本把设备存成枚举（取值在 .value 里），有的直接是字符串：统一取出后再转大写字符串。
    return str(getattr(device, "value", device) or "").upper()


# 取模型许可名称：统一转小写并去掉首尾空白，便于与 ALLOWED_LICENCES 做精确比较。
def licence_of(variant):
    return str(getattr(variant.info, "license", "") or "").strip().lower()


# 取模型文件大小（MB）；字段不存在时返回 None，后面的排序与展示都要兼容 None。
def size_mb(variant):
    return getattr(variant.info, "file_size_mb", None)


# 取模型任务类型（如 embeddings / chat-completion）；字段缺失时返回 None。
def task_of(variant):
    return getattr(variant.info, "task", None)


# 从目录条目里挑一个 CPU 变体：先过滤掉 GPU/NPU 变体（本实验只跑 CPU，避免显卡驱动依赖），再择优。
def choose_variant(model):
    """Pick the CPU variant of a catalogue entry: one that is already downloaded, then the smallest."""
# 只保留设备名恰为 "CPU" 的变体；一个都没有就返回 None，由调用方决定如何提示。
    cpu_variants = [variant for variant in model.variants if device_name(variant) == "CPU"]
    if not cpu_variants:
        return None
# min 的排序键决定优先级：① 已缓存（is_cached=True 排前面，优先复用本地文件）；
# ② 体积小的优先（大小未知按 0 处理）；③ 最后按 variant.id 字典序，保证并列时结果稳定可复现。
    return min(cpu_variants, key=lambda variant: (not variant.is_cached, size_mb(variant) or 0, variant.id))


# 检查变体是否“允许用于本实验”：返回问题列表，空列表才表示通过。两个门槛：许可在白名单内、任务是 embeddings。
def admission_problems(variant):
    """Reasons this variant is not allowed in the lab. An empty list means it is allowed."""
    problems = []
# 许可检查：不匹配时把实际问题记入列表（而不是立刻抛异常），方便一次报告全部问题。
    if licence_of(variant) not in ALLOWED_LICENCES:
        problems.append(f"its licence is {licence_of(variant) or 'unknown'}, not one of {', '.join(ALLOWED_LICENCES)}")
# 任务检查：只允许 embeddings 任务；聊天模型即使名字像也不能当作嵌入模型使用。
    if task_of(variant) != EMBEDDING_TASK:
        problems.append(f"its task is {task_of(variant) or 'unknown'}, not {EMBEDDING_TASK}")
    return problems


# 检查当前 Python 版本是否被锁定的 SDK 支持：支持返回 None，不支持返回给用户看的原因。
def python_problem(version_info=None):
    """None when this Python version is supported by the pinned SDK, otherwise a message."""
# 允许测试传入 version_info 元组（如 (3, 15, 0)）；正常运行则用解释器当前的 sys.version_info。
    version_info = version_info or sys.version_info
# 区间判断：起点 (3, 11) 包含、终点 (3, 15) 不包含，所以 3.11~3.14 通过，3.15 会被拒绝。
    if not SUPPORTED_PYTHON[0] <= tuple(version_info[:2]) < SUPPORTED_PYTHON[1]:
# 拼出实际版本号与要求的范围，方便用户知道该换哪个 Python。
        return (
            f"Python {version_info[0]}.{version_info[1]} is not supported by the pinned SDK "
            "(it needs Python 3.11 to 3.14)."
        )
# 返回 None 表示“没有问题”，main 会把它当作 True/False 判断里的“无问题”。
    return None


# --------------------------------------------------------------------------------------
# Part 2: the Foundry Local adapter (the only code that needs the SDK)
# --------------------------------------------------------------------------------------


# Foundry Local 适配器：把“启动 SDK → 选模型 → 下载/加载 → 向量化 → 关闭”封装在一个类里。
# 只有这个类真正依赖 foundry_local_sdk；其余模块和离线测试都不需要安装 SDK。
class LocalEmbedder:
    """Start Foundry Local in this process, pick a CPU variant of an alias and turn texts into vectors."""

# 保存配置（模型别名、缓存目录、应用名），并占位保存稍后延迟创建的 SDK、管理器和选中的变体。
    def __init__(self, alias, cache_dir=None, app_name=APP_NAME):
# 模型别名（由 --alias 传入），例如 embed-small。
        self.alias = alias
# 自定义缓存目录；None 表示使用 SDK 自己的默认模型缓存目录。
        self.cache_dir = cache_dir
# 应用名，初始化 SDK 时写入配置。
        self.app_name = app_name
# 以下三个由 _start_sdk / start 延迟填充：SDK 模块、全局管理器、选中的模型变体。
        self._sdk = None
        self._manager = None
        self._variant = None

# 启动 SDK：先检查 Python 版本，再尝试导入 SDK；若管理器尚未初始化，就按配置初始化它。这一步不下载模型。
    def _start_sdk(self):
        """Import the SDK and start (or reuse) its manager. Nothing is downloaded or loaded."""
# 先做 Python 版本检查：不兼容时给出清晰提示，而不是让底层导入抛出难以理解的错误。
        problem = python_problem()
        if problem:
            raise ModelUnavailable(problem)
# 延迟导入 SDK：没装 foundry-local-sdk（ImportError）时转成 ModelUnavailable，并告诉用户安装命令。
        try:
            import foundry_local_sdk as sdk
        except ImportError as error:
            raise ModelUnavailable("foundry-local-sdk is not installed. Run: pip install -r requirements.txt") from error
# 保存模块引用，供后面创建嵌入会话、请求与张量对象使用。
        self._sdk = sdk
# 管理器是单例：已经初始化过（instance 不为 None）就直接复用，避免一个进程里重复启动后台服务。
        if sdk.FoundryLocalManager.instance is None:
# 首次初始化需要配置对象：应用名用于区分缓存位置；cache_dir 为 None 时 SDK 用默认缓存目录。
            configuration = sdk.Configuration(
                app_name=self.app_name,
                model_cache_dir=self.cache_dir,  # None means the SDK's own default cache
# 关闭非必要遥测，减少实验过程中的数据上报。
                disable_nonessential_telemetry=True,
            )
# initialize 会创建全局单例，之后目录查询与模型操作都通过 self._manager 完成。
            sdk.FoundryLocalManager.initialize(configuration)
        self._manager = sdk.FoundryLocalManager.instance

# 选定模型：到在线目录里按别名解析条目，挑 CPU 变体，做许可/任务准入检查，最后返回一张用于展示的“模型卡片”。
    def start(self):
        """Resolve the alias against the live catalogue and return a description of the chosen variant."""
        self._start_sdk()
# get_model 按别名字符串查询目录；返回 None 表示别名写错或目录里没有，提示用户用 --list 查看可用别名。
        model = self._manager.catalog.get_model(self.alias)
        if model is None:
            raise ModelUnavailable(f"alias {self.alias!r} is not in the live catalogue (try --list)")
# 从条目的多个变体里挑出 CPU 变体；None 表示这个模型只有 GPU/NPU 版本，本实验拒绝使用。
        variant = choose_variant(model)
        if variant is None:
            raise ModelUnavailable(f"alias {self.alias!r} has no CPU variant")
# 许可或任务不符合要求时，把所有问题拼进一条消息抛出，由 main 转为 SKIPPED 输出。
        problems = admission_problems(variant)
        if problems:
            raise ModelUnavailable(f"alias {self.alias!r} is not allowed here: {'; '.join(problems)}")
# 记住选中的变体（后面的 is_cached / download / load / embed 都针对它操作），再返回描述字典。
        self._variant = variant
        return self._describe(variant, self.alias)

# 列出目录中所有“有合法 CPU embeddings 变体”的模型并返回描述列表，按体积从小到大排序；只读，不下载、不加载。
    def list_cpu_models(self):
        """Describe every catalogue entry that has an allowed CPU embedding variant, smallest first (read-only)."""
# 确保 SDK 可用、管理器已初始化（不可用时抛 ModelUnavailable）。
        self._start_sdk()
        rows = []
# 逐个目录条目：跳过没有 CPU 变体的模型，跳过许可或任务不合格的，其余收进列表。
        for model in self._manager.catalog.list_models():
            variant = choose_variant(model)
            if variant is not None and not admission_problems(variant):
                rows.append(self._describe(variant, model.alias))
# 排序键：先按大小（未知大小按 0），再按别名；返回新列表，不改动 SDK 的目录对象。
        return sorted(rows, key=lambda row: (row["size_mb"] or 0, row["alias"]))

    # 把变体的关键字段整理成一个扁平字典，供打印和写入结果 JSON。
    # 只包含设备、任务、许可等元数据，不包含模型权重本身。
    @staticmethod
    def _describe(variant, alias):
        # runtime 是可选的子对象；用 getattr 取，缺失时为 None。
        runtime = getattr(variant.info, "runtime", None)
        # 返回模型卡片：别名、具体变体 id、任务、设备、执行提供者、大小、许可、发布者、是否已缓存。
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
        }

    # 只读属性：当前选中的模型变体是否已经缓存在本地。
    @property
    def is_cached(self):
        return self._variant.is_cached

    # 下载选中的变体；只有用户通过 --consent-download 明确同意后才应调用。
    def download(self, progress=None):
        """Download the chosen variant. Only call this after the learner has agreed to the download."""
        # progress 是可选回调（参数为 0~100 的百分比），传给 SDK 的 download 以便显示进度；不显示时传 None。
        self._variant.download(progress)  # progress(percent) is called with a number from 0 to 100

    # 把模型加载进内存。安全门：文件未缓存时抛 ModelUnavailable，保证“不下载也能运行”——绝不偷偷下载。
    def load(self):
        """Load the model into memory. Refuses to run when the model is not downloaded."""
        # is_cached 对应 start 选中的变体；未下载就直接拒绝加载。
        if not self.is_cached:
            raise ModelUnavailable("the model is not downloaded yet, and this lab only downloads with your consent")
        # 调用底层 load，真正把权重载入内存，供后面的 EmbeddingsSession 使用。
        self._variant.load()

    # 清理资源，可重复调用：先清空引用防止重入；随后卸载已加载的变体、关闭管理器。
    def close(self):
        """Unload the model and shut the SDK down. Safe to call more than once."""
        # 先取出并清空字段：即使后面 unload/close 抛异常，再次调用 close 也不会重复卸载或重复关闭。
        variant, manager = self._variant, self._manager
        self._variant = self._manager = None
        # 只有确实处于已加载状态才 unload，避免对未加载的变体调用出错。
        if variant is not None and variant.is_loaded:
            variant.unload()
        # 关闭管理器；清空引用后，下次 _start_sdk 会重新初始化。
        if manager is not None:
            manager.close()

    # 支持 with 语句：进入时返回自身，离开时自动关闭，确保资源一定被释放。
    def __enter__(self):
        return self

    # 退出 with 块：不管有没有异常都调用 close；返回 None 表示不吞掉异常。
    def __exit__(self, *_):
        self.close()

    # 把一批文本变成向量：返回与 texts 等长、顺序一致的列表，每个元素是一个浮点数列表。每次调用都新建一个嵌入会话。
    def embed(self, texts):
        """Return one vector (a list of floats) per text, in the same order. Each call uses a fresh session."""
        # 取出 _start_sdk 中保存的 SDK 模块；必须先成功 start，否则这里为 None。
        sdk = self._sdk
        # 空列表直接报 ValueError：SDK 不接受空请求，也避免返回空结果造成误解。
        if not texts:
            raise ValueError("there is nothing to embed")
        # with 创建嵌入会话，退出时自动释放；会话绑定当前选中的模型变体（必须已经 load）。
        with sdk.EmbeddingsSession(self._variant) as session:
        # 构造请求对象，逐条把文本包成 TextItem 加进去。
            request = sdk.Request()
            for text in texts:
                request.add_item(sdk.TextItem(text))
            # 同时管理 request 与 response 的生命周期：response 里的张量只在 with 块内有效。
            with request, session.process_request(request) as response:
                # 只收集 TensorItem（跳过状态/统计等其他类型），把每个张量的 shape 与原始字节解码成浮点列表。
                # Copy the numbers out inside this block: the response only lives until the block ends.
                vectors = [
                    tools.decode_float32(item.shape, item.data) for item in response if isinstance(item, sdk.TensorItem)
                # 解码必须在 with 块内完成；循环结束后 response 已被释放，不能再访问。
                ]
        # 校验返回数量：防止模型或会话异常时“少返回了向量”却被悄悄当成成功。
        if len(vectors) != len(texts):
        # 数量不符抛 RuntimeError，由 main 捕获并打印 FAILED。
            raise RuntimeError(f"the model returned {len(vectors)} vectors for {len(texts)} texts")
        # 返回向量列表，顺序与输入 texts 一一对应。
        return vectors


# --------------------------------------------------------------------------------------
# Part 3: messages, the run and the command line
# --------------------------------------------------------------------------------------


# 读取已安装的 foundry-local-sdk 版本号，仅用于打印和记录环境；没装时返回 "not installed" 而不抛异常。
def sdk_version():
    try:
        return metadata.version("foundry-local-sdk")
    # PackageNotFoundError 是“未安装”的预期异常，转成可读字符串。
    except metadata.PackageNotFoundError:
        return "not installed"


# 生成“下载前告知”的事实清单（纯文本）：别名、变体、设备、大小、许可、存放位置等；只读，不会触发下载。
def download_facts(card, cache_dir):
    """What a download would involve, in plain text. Reading it downloads nothing."""
    # 大小缺失（None）时显示“未知大小”，而不是 "None MB"。
    size = f"{card['size_mb']} MB" if card["size_mb"] else "an unknown size"
    # 说明文件会存到哪里：用户指定了缓存目录就写该目录，否则写 SDK 默认缓存目录。
    where = "the cache folder you chose" if cache_dir else "the SDK's default model cache folder"
    # 多行字符串逐项列出用户做下载决定所需的信息。
    return (
        f"  alias:    {card['alias']}\n"
        f"  variant:  {card['variant']}\n"
        f"  device:   {card['device']}\n"
        f"  download: {size}\n"
        f"  licence:  {card['licence']}\n"
        f"  stored in: {where}"
    )


# 未同意下载时展示的提示：先列出下载事实，再明确说明“什么都没下载”，并告诉用户如何表示同意。
def consent_message(card, cache_dir):
    return (
        "This model is not downloaded yet.\n"
        f"{download_facts(card, cache_dir)}\n"
        "Nothing has been downloaded. To agree to the download, run again with --consent-download."
    )


# 生成下载进度回调：每跨过一个 10% 台阶打印一行，避免 SDK 高频回调刷屏。
def progress_printer():
    """A progress callback for `LocalEmbedder.download` that prints one line per 10 percent."""
    # 用可变字典保存上一次打印的台阶（闭包内可修改）；-1 保证第一次 0% 一定会打印。
    shown = {"step": -1}

        # 回调函数：接收 0~100 的百分比，算出所属的 10% 台阶（向下取整）。
    def show(percent):
        step = int(percent // 10)
        # 只有台阶变化才打印，同一个 10% 区间内的多次回调会被忽略。
        if step != shown["step"]:
            shown["step"] = step
            # 百分比封顶 100 并显示为整数；flush=True 让进度马上出现在终端。
            print(f"  downloaded {min(percent, 100):.0f}%", flush=True)

    return show


# 构建命令行参数解析器：定义本脚本全部可用选项及其帮助文本。
def build_parser():
    # 主解析器，描述会显示在 --help 中。
    parser = argparse.ArgumentParser(description="Compare bag of words with a local embedding model.")
    # --alias：必填（在 main 里检查），没有默认模型，避免静默替用户选模型；--list 时不需要。
    parser.add_argument("--alias", help="Foundry Local embedding model alias to use (see --list); there is no default")
    # --list：只列出可用模型然后退出，不下载、不加载。
    parser.add_argument("--list", action="store_true", help="list embedding models this lab can use, then stop")
    # --cache-dir：模型权重缓存位置；省略则用 SDK 默认目录。
    parser.add_argument("--cache-dir", help="folder with your downloaded models (omit to use the SDK default)")
    # --consent-download：布尔开关，显式表示用户同意下载；没有它就不会下载。
    parser.add_argument("--consent-download", action="store_true",
                        help="agree to download the model if it is not downloaded yet")
    # --questions / --pairs：可替换的数据文件路径，默认用实验自带的两个 JSON 文件。
    parser.add_argument("--questions", default=str(tools.DEFAULT_QUESTIONS), help="labelled questions JSON file")
    parser.add_argument("--pairs", default=str(tools.DEFAULT_PAIRS), help="sentence pairs JSON file")
    # --limit：只用前 N 条问题，便于快速演示；评分分母会随之变成 N。
    parser.add_argument("--limit", type=int, help="only use the first N questions (the score then uses N as the total)")
    # --results-json：把评分、耗时等写入 JSON 文件（明确不写向量，控制文件大小）。
    parser.add_argument("--results-json", help="write the scores and timings to this JSON file (no vectors)")
    return parser


# 打印模型卡片的所有字段，方便核对当前使用的变体、许可、设备与是否已缓存。
def _print_card(card):
    print("== Model ==")
    # 按固定字段顺序遍历；缺失字段会以 None 的形式出现。
    for key in ("alias", "variant", "task", "device", "execution_provider", "size_mb", "licence", "publisher", "cached"):
        print(f"  {key}: {card[key]}")


# 处理 --list：向适配器要合法 CPU 模型列表，打印一行汇总和每个模型的别名、大小、是否已下载。
def run_list(embedder):
    rows = embedder.list_cpu_models()
    # 汇总行说明筛选标准与排序方式。
    print(f"{len(rows)} embedding models have a CPU variant with licence {' or '.join(ALLOWED_LICENCES)} (smallest first):")
    for row in rows:
    # 每个模型一行：别名左对齐，大小右对齐，并标注 downloaded=yes/no。
        print(f"  {row['alias']:<30} {str(row['size_mb']):>6} MB  downloaded={'yes' if row['cached'] else 'no'}")
    # 列出成功即返回退出码 0。
    return EXIT_OK


# 主实验流程：读数据 → 选模型 →（获同意后才）下载/加载 → 算向量 → 词袋基线 → 评分/打印/可选写 JSON。
def run_lab(embedder, args):
    # 读取并校验问题集；文件格式不对会抛 ValueError，由 main 转为 FAILED。
    dataset = tools.load_dataset(args.questions)
    # --limit 给了就只取前若干条，后续所有评分分母都按这个子集计算。
    if args.limit:
        dataset = dataset[: args.limit]
    # 至少需要 2 条问题，否则留一法找不到“另一条”邻居；提前给出明确错误。
    if len(dataset) < 2:
        raise ValueError("the nearest-neighbour step needs at least 2 questions")
    # 读取并校验句子对（8 对，同义与共享词各半）。
    pairs = tools.load_pairs(args.pairs)
    # 准备环境记录：Python 版本、平台、SDK 版本、别名；后面会补上模型卡片、耗时、维度与结果。
    record = {"python": platform.python_version(), "platform": platform.platform(), "sdk": sdk_version(),
              "alias": args.alias}

    # 解析目录、挑 CPU 变体并做准入检查，返回模型卡片；未通过时抛 ModelUnavailable，由 main 打印 SKIPPED。
    card = embedder.start()
    # 把模型信息写入记录，并打印给用户核对。
    record["model"] = card
    _print_card(card)

    # 若模型还没下载：没有 --consent-download 就只展示告知信息并返回 SKIPPED（退出码 2），绝不偷偷下载。
    if not embedder.is_cached:
        # 未同意时打印：会下载什么、多大、存哪里，以及怎样表示同意。
        if not args.consent_download:
            print(consent_message(card, args.cache_dir))
        # 主动跳过，不视为错误。
            return EXIT_SKIPPED
        # 用户已同意：提示即将下载，并传进度回调打印进度。
        print("You agreed to the download with --consent-download. Downloading ...")
        embedder.download(progress_printer())
    # 计时加载阶段（下载时间另算，不包含在这里）：perf_counter 是单调时钟，适合测耗时。
    started = time.perf_counter()
    # 加载模型；未下载时 load 会拒绝，但上面已经处理了下载路径。
    embedder.load()
    # 记录加载耗时（保留两位小数），便于比较不同模型或机器。
    record["load_seconds"] = round(time.perf_counter() - started, 2)

    # 收集问题文本（20 条）与句子对里的全部文本（8 对 × 2 = 16 条，按 a、b 顺序交替）。
    question_texts = [item["text"] for item in dataset]
    pair_texts = [text for pair in pairs for text in (pair["a"], pair["b"])]

    # 打印即将向量化的文本数量。
    print(f"\n== Embedding {len(question_texts)} questions and {len(pair_texts)} pair sentences ==")
    # 计时嵌入阶段：两次 embed 调用的总耗时。
    started = time.perf_counter()
    # 20 条问题 → 20 个向量；16 条句子 → 16 个向量。
    question_vectors = embedder.embed(question_texts)
    pair_vectors = embedder.embed(pair_texts)
    record["embed_seconds"] = round(time.perf_counter() - started, 2)
    # 所有向量长度相同（嵌入模型的维度）；记录维度并打印“共 36 个向量、每个多少个数字”和总耗时。
    dimensions = len(question_vectors[0])
    print(f"  {len(question_vectors) + len(pair_vectors)} vectors of {dimensions} numbers each, "
          f"{record['embed_seconds']} s in total")
    record["dimensions"] = dimensions

    # 词袋基线：用同一批文本构建词表（问题 + 句子对），保证词袋向量与嵌入向量“看到”的数据一致，比较才公平。
    # The baseline sees the same texts; its vocabulary is built from the questions and the pair sentences together.
    # bag_of_words_vectors 返回与输入等长的列表，每个元素是词表维度上的计数列表。
    bow_vectors = tools.bag_of_words_vectors(question_texts + pair_texts)
    # 按位置切回：问题向量在前 20 个，句子对向量在后 16 个；两边共用同一份词表。
    bow_questions, bow_pairs = bow_vectors[: len(question_texts)], bow_vectors[len(question_texts):]
    print(f"  bag of words: a vocabulary of {len(bow_questions[0])} words, so vectors of {len(bow_questions[0])} counts")

    # 两种方法各自跑留一法最近邻：计算每条问题的最近邻是否同标签，得到正确数、总数与明细。
    scores = {
        "bag_of_words": tools.leave_one_out(bow_questions, dataset),
        "embedding": tools.leave_one_out(question_vectors, dataset),
    }
    # 打印评分说明、两种方法的逐条最近邻结果（含余弦相似度与 ok/ERR 标记）。
    print("\n== Nearest neighbour, leave one out ==")
    print("  (for each question: the most similar OTHER question, and whether its gold label matches)")
    print("Bag of words:")
    print(tools.format_neighbours(scores["bag_of_words"]))
    print("Embedding:")
    print(tools.format_neighbours(scores["embedding"]))
    # 打印总分（形如 "7 of 20"）：分母始终是问题总数，而不是“相似度超过某阈值的数量”。
    print(f"\nScore, bag of words: {tools.format_score(scores['bag_of_words'])}")
    print(f"Score, embedding:    {tools.format_score(scores['embedding'])}")

    # 计算每对句子的余弦相似度：词袋用计数向量，嵌入用语义向量；观察哪种方法更能识别同义句。
    print("\n== Sentence pairs (cosine similarity, higher means more alike) ==")
    # pair_rows 每行含句子对 id、kind，以及两种方法各自的余弦值。
    pair_rows = tools.score_pairs(pairs, pair_vectors, bow_pairs)
    print(tools.format_pairs_table(pair_rows))

    # 把两种方法判错的样本整理出来（含双方原文），便于人工复盘为什么错。
    print("\n== Questions to review by hand ==")
    # 字典推导式：分别生成两种方法的错题明细列表。
    errors = {name: tools.review_errors(score, dataset) for name, score in scores.items()}
    # 打印错题清单；若没有错题，format_errors 会打印一句“无需复盘”的说明。
    print(tools.format_errors(errors["bag_of_words"], "bag of words"))
    print(tools.format_errors(errors["embedding"], "embedding"))
    # 明确提醒学习者：这只是一次小样本运行，不能据此断言哪种方法更好。
    print("\nThis is one run on a tiny set of questions. It does not show which method is better.")

    # 把两种方法的评分、句子对相似度、错题明细全部写入记录字典。
    record.update(scores=scores, pairs=pair_rows, errors=errors)
    # 只有给了 --results-json 才写文件；结果不含向量，避免 JSON 过大或泄露原始数据。
    if args.results_json:
        # 文本模式、UTF-8、newline="\n" 保证跨平台都写 LF，避免测试检查多余 CR 时失败。
        with open(args.results_json, "w", encoding="utf-8", newline="\n") as handle:
            # 缩进 2 空格、ensure_ascii=False 保留可读的 Unicode 字符。
            json.dump(record, handle, indent=2, ensure_ascii=False)
            # 文件末尾补一个换行，符合常见的 POSIX 文本文件习惯。
            handle.write("\n")
    return EXIT_OK


# 程序入口：解析参数并做两项基本校验，然后视情况走 --list 或实验流程；环境异常统一转成退出码，最后一定关闭 embedder。
def main(argv=None):
    # 解析命令行；argparse 遇到格式错误会自动打印帮助并以 SystemExit(2) 退出。
    parser = build_parser()
    args = parser.parse_args(argv)
    # 既没有 --list 也没有 --alias：报用法错误（不能凭空选模型来下载）。
    if not args.list and not args.alias:
        parser.error("--alias is required (run with --list to see the aliases you can use)")
    # --limit 必须是正整数；0 或负数提前报错。
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    # 有些终端/Windows 代码页无法打印模型信息里的特殊字符：把 stdout 错误处理设为 replace，避免打印时崩溃。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    # 第一行环境信息：Python 版本和 SDK 版本。
    print(f"Python {platform.python_version()}, foundry-local-sdk {sdk_version()}")
    # 创建适配器；--list 时可能没有 alias，传空字符串占位。
    embedder = LocalEmbedder(args.alias or "", cache_dir=args.cache_dir)
    # 按是否 --list 分派；ModelUnavailable 是“可预期跳过”，其他异常是“失败”；finally 中始终 close。
    try:
        return run_list(embedder) if args.list else run_lab(embedder, args)
    # SDK 缺失、别名不存在、没有 CPU 变体、版本不支持、许可不合格等：打印 SKIPPED 并返回 2。
    except ModelUnavailable as problem:
        print(f"SKIPPED: {problem}")
        return EXIT_SKIPPED
    # 其他任何异常（数据文件坏、模型返回数量不对等）：只打印类型和消息，不刷长 traceback，返回 1。
    except Exception as error:  # noqa: BLE001 - show any other failure plainly instead of a long traceback
        print(f"FAILED: {type(error).__name__}: {error}")
        return EXIT_FAILED
    # 无论正常结束还是异常，都关闭模型并释放 SDK 资源。
    finally:
        embedder.close()


# 仅当作为脚本直接运行时才执行 main；被 import 时（例如被测试加载）不会自动运行。
if __name__ == "__main__":
    # 把 main 的返回值作为进程退出码：0 成功、1 失败、2 跳过，便于脚本或 CI 判断。
    sys.exit(main())

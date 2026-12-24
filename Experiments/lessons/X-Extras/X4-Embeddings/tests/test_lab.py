# 本文件：主脚本 01_compare_embeddings.py 的离线单元测试。
# 做法：用一组极简的“假 SDK”（FakeManager / FakeSession / FakeRequest 等）顶替 foundry_local_sdk，
#       从而在不装 SDK、不下载模型、不联网的情况下测试模型选择、下载同意、向量化、结果输出与错误处理。
# 运行：在 X4-Embeddings 目录执行 python -m unittest discover -s tests -v
"""Offline tests for the lab script, using a fake Foundry Local SDK. No model, no SDK and no network are needed.

Run them from the lab folder:

    python -m unittest discover -s tests -v
"""

# 标准库：contextlib 重定向输出，importlib 动态加载脚本，io 捕获文本，json/struct 处理数据，
# sys 与 tempfile 处理模块和临时目录，unittest.mock 打补丁。
import contextlib
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# 本实验目录（tests 的上一级）。
LAB = Path(__file__).resolve().parents[1]
# 让脚本可以导入 embedding_tools 等本目录模块，而不依赖当前工作目录。
sys.path.insert(0, str(LAB))

# 因为主脚本名以数字开头（01_...），不能用普通 import 语句，这里用 importlib 按文件路径动态加载为模块 lab。
spec = importlib.util.spec_from_file_location("compare_embeddings", LAB / "01_compare_embeddings.py")
# 创建模块对象并执行脚本内容；此过程只定义函数和类，不会运行 main。
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

# 假嵌入向量的维度（16）；足够区分不同文本且计算很轻，不需要真实模型的 1024 维。
DIMENSIONS = 16


# 假嵌入函数：把文本按空格切词并转小写，用字符码之和模 DIMENSIONS 作为桶下标，统计每个桶落入多少词。
# 共享词较多的文本向量方向会更接近，因此足以模拟“语义相似度”。
def fake_vector(text):
    """A made-up embedding: hashed word counts, so texts that share words point the same way."""
# 初始化 16 维零向量。
    vector = [0.0] * DIMENSIONS
# 小写后按空白切词；与真实模型的子词分词不同，但确定、简单、可预测。
    for word in text.lower().split():
# 用词中各字符的 ord 之和做哈希，落到 0..15 的某个桶并加 1；不同词可能碰撞，这对测试无害。
        vector[sum(map(ord, word)) % DIMENSIONS] += 1.0
# 返回普通 Python 浮点列表，与真实解码出的向量类型一致。
    return vector


# 假的 TextItem：只保存 text 属性，模拟 SDK 用来包装一条输入文本的对象。
class FakeTextItem:
# 构造：记录文本。
    def __init__(self, text):
        self.text = text


# 假的 TensorItem：模拟 SDK 返回的嵌入张量——shape 是 [长度]，data 是小端 float32 字节。
class FakeTensorItem:
# 构造：把向量长度写成 shape 列表，把浮点列表用 struct.pack 打包成小端字节。
    def __init__(self, vector):
        self.shape = [len(vector)]
        self.data = struct.pack(f"<{len(vector)}f", *vector)


# 假的 Request：可添加多个 item，并支持 with 语句（真实 SDK 的请求对象也是上下文管理器）。
class FakeRequest:
# 初始化空的项目列表。
    def __init__(self):
        self.items = []

# 添加一项并返回 self，支持链式调用；真实 SDK 的 add_item 也是这种风格。
    def add_item(self, item):
        self.items.append(item)
        return self

# 进入 with：返回自身（真实 SDK 用它管理资源生命周期，这里只需满足接口）。
    def __enter__(self):
        return self

# 退出 with：返回 False，不吞掉块内异常。
    def __exit__(self, *_):
        return False


# 假的 Response：可迭代出 TensorItem，也支持 with 语句，模拟 session.process_request 的返回值。
class FakeResponse:
# 保存待返回的 item 列表。
    def __init__(self, items):
        self._items = items

# 实现迭代协议，让 lab.embed 里的 for item in response 能逐个拿到张量项。
    def __iter__(self):
        return iter(self._items)

# 支持 with：返回自身。
    def __enter__(self):
        return self

# 支持 with：正常退出，不吞异常。
    def __exit__(self, *_):
        return False


# 假的 EmbeddingsSession：构造时校验模型任务必须是 embeddings；
# process_request 用 fake_vector 为每个输入文本生成一个假张量。
class FakeSession:
# 类属性开关：测试可以把它设为 True，让假模型“少返回一个向量”，以验证主脚本能发现数量不符。
    drop_last = False  # set True to make the fake model return one vector too few

# 构造：模仿真实 SDK，只接受 task 为 embeddings 的模型变体；否则抛 ValueError。
    def __init__(self, variant):
        if variant.info.task != "embeddings":
            raise ValueError("EmbeddingsSession requires a model with task 'embeddings'")

# 进入 with：返回自身。
    def __enter__(self):
        return self

# 退出 with：不吞异常。
    def __exit__(self, *_):
        return False

# 处理请求：为请求里的每个文本生成一个假张量；按 drop_last 开关决定是否丢掉最后一个，以模拟模型异常少返回。
    def process_request(self, request):
# 列表推导：每个 item.text -> fake_vector -> 打包成 FakeTensorItem。
        tensors = [FakeTensorItem(fake_vector(item.text)) for item in request.items]
# 正常情况下返回全部张量；drop_last=True 时只返回前 n-1 个。
        return FakeResponse(tensors[:-1] if FakeSession.drop_last else tensors)


# 构造一个假的模型变体（SimpleNamespace）：带 id、is_cached、is_loaded、info（设备/许可/大小/任务/发布者）
# 以及可记录调用的 download/load/unload 方法。默认是已缓存的 CPU、apache-2.0、embeddings、495 MB 变体。
def make_variant(variant_id="embed-generic-cpu:1", device="CPU", licence="apache-2.0", task="embeddings",
                 cached=True, size=495):
# 用 SimpleNamespace 快速搭出 SDK 变体对象的字段层次（info.runtime.device_type.value 等），与真实 SDK 结构对齐。
    variant = SimpleNamespace(
        id=variant_id,
        is_cached=cached,
        is_loaded=False,
        info=SimpleNamespace(
            runtime=SimpleNamespace(device_type=SimpleNamespace(value=device), execution_provider=f"{device}Provider"),
            license=licence, file_size_mb=size, task=task, publisher="Example Publisher",
        ),
        calls=[],
    )

    # 假下载：记录调用、模拟 0/50/100 三个进度回调，并把 is_cached 置为 True；测试可据此检查是否真的下载了。
    def download(progress=None):
        # 记录调用动作，便于断言调用顺序（例如 ["download", "load", "unload"]）。
        variant.calls.append("download")
        # 模拟 SDK 以 0、50、100 三个百分比回调进度打印器。
        for percent in (0, 50, 100):
        # 只有调用方传了 progress 才回调；真实 SDK 的 progress 可能为 None。
            if progress:
            # 回调进度值。
                progress(percent)
        # 下载完成后标记为已缓存。
        variant.is_cached = True

    # 假加载：记录调用并把 is_loaded 设为 True。
    def load():
        variant.calls.append("load")
        variant.is_loaded = True

    # 假卸载：记录调用并把 is_loaded 设回 False。
    def unload():
        variant.calls.append("unload")
        variant.is_loaded = False

    # 把三个方法挂到变体对象上，使其符合 LocalEmbedder 期望的鸭子类型接口。
    variant.download, variant.load, variant.unload = download, load, unload
    return variant


# 假管理器：模拟 FoundryLocalManager 的单例行为——记录初始化时的配置、维护 instance、
# 提供 catalog.get_model/list_models 与 close。
class FakeManager:
    # 类级状态：instance 是当前单例（供 lab 判断是否已初始化），closed 记录 close 被调用的次数（用于验证清理）。
    instance = None
    closed = 0

    # 构造：按别名查询模型的 get_model 与列出全部模型的 list_models，用 lambda 从传入的 models 列表里查找。
    def __init__(self, models):
        self.catalog = SimpleNamespace(
            get_model=lambda alias: next((m for m in models if m.alias == alias), None),
            list_models=lambda: list(models),
        )

    # 类方法 initialize：保存传入的配置、按类属性 models 创建单例。测试中通过 make_sdk 预设 FakeManager.models。
    @classmethod
    def initialize(cls, configuration):
        cls.configuration = configuration
        cls.instance = cls(cls.models)

    # 关闭：关闭计数加 1 并把 instance 清空，让下一次 start 重新初始化；测试据此确认资源被释放。
    def close(self):
        FakeManager.closed += 1
        FakeManager.instance = None


# 构造一个假的 foundry_local_sdk 模块：重置 FakeManager 状态，并暴露 lab 用到的所有名字
# （Configuration、FoundryLocalManager、EmbeddingsSession、Request、TextItem、TensorItem）。
def make_sdk(models):
    # 重置单例、关闭计数与假会话行为，保证每个测试从干净状态开始。
    FakeManager.instance = None
    FakeManager.closed = 0
    FakeManager.models = models
    FakeSession.drop_last = False
    # 返回与真实 SDK 同名的对象集合，测试通过 mock.patch.dict(sys.modules, {"foundry_local_sdk": sdk}) 注入。
    return SimpleNamespace(
        Configuration=lambda **kwargs: SimpleNamespace(**kwargs),
        FoundryLocalManager=FakeManager,
        EmbeddingsSession=FakeSession,
        Request=FakeRequest,
        TextItem=FakeTextItem,
        TensorItem=FakeTensorItem,
    )


# 运行脚本入口 main(argv) 的测试辅助函数：注入假 SDK、屏蔽 Python 版本检查（避免受当前解释器版本影响）、
# 捕获 stdout，返回 (退出码, 打印文本)。
def run_main(argv, models):
    """Run main() against a fake SDK. Returns (exit code, printed text)."""
    # 为本次调用创建一套全新的假 SDK（传入的 models 列表可在调用后被检查状态）。
    sdk = make_sdk(models)
    # 捕获 main 的 print 输出。
    out = io.StringIO()
    # 同时使用三个补丁：把假 SDK 放进 sys.modules；让 python_problem 返回 None（视为支持）；把 stdout 重定向到内存缓冲。
    with mock.patch.dict(sys.modules, {"foundry_local_sdk": sdk}), \
            mock.patch.object(lab, "python_problem", return_value=None), \
            contextlib.redirect_stdout(out):
    # 调用 main 并取退出码；with 结束后恢复补丁与 stdout。
        code = lab.main(argv)
    # 返回退出码和全部打印文本，供断言。
    return code, out.getvalue()


# 构造一个合格的目录条目：别名为 embed-small，只有一个由 make_variant(**kwargs) 生成的变体；
# kwargs 可改设备、缓存状态、任务、许可等，用于测试各种场景。
def good_model(**kwargs):
    # 返回 SimpleNamespace，与真实目录条目的 alias、variants 字段一致。
    return SimpleNamespace(alias="embed-small", variants=[make_variant(**kwargs)])


# 覆盖模型变体选择与准入判断：CPU 优先、缓存优先、体积小优先、许可与任务白名单、Python 版本区间。
class VariantChoiceTests(unittest.TestCase):
# 验证 choose_variant 的排序优先级：只考虑 CPU；已缓存的优先；都未缓存时体积小的优先；GPU 变体永远不选。
    def test_prefers_a_cached_cpu_variant_then_the_smallest(self):
        # 构造一个含 3 个变体的模型：已缓存 GPU、未缓存的大 CPU、未缓存的小 CPU。
        model = SimpleNamespace(alias="m", variants=[
            # 已缓存的 GPU 变体：因设备不是 CPU，直接淘汰。
            make_variant("gpu:1", device="GPU", cached=True, size=10),
            # 未缓存的 CPU 大模型（900 MB）。
            make_variant("cpu-big:1", cached=False, size=900),
            # 未缓存的 CPU 小模型（400 MB）。
            make_variant("cpu-small:1", cached=False, size=400),
        ])
        # 两个 CPU 都未缓存，应选体积更小的 cpu-small。
        self.assertEqual(lab.choose_variant(model).id, "cpu-small:1")
        # 把大模型标记为已缓存后，缓存优先于体积，应改选 cpu-big。
        model.variants[1].is_cached = True
        # 再次断言选择结果。
        self.assertEqual(lab.choose_variant(model).id, "cpu-big:1")

# 验证：目录条目只有 GPU 变体时，choose_variant 返回 None（而不是硬塞一个 GPU 模型）。
    def test_no_cpu_variant(self):
        model = SimpleNamespace(alias="m", variants=[make_variant(device="GPU")])
        self.assertIsNone(lab.choose_variant(model))

# 验证准入检查：合格变体返回空问题列表；许可不在白名单、任务不是 embeddings 时分别给出对应的问题说明。
    def test_admission_checks_licence_and_task(self):
        # 默认变体是 apache-2.0 + embeddings，应无问题。
        self.assertEqual(lab.admission_problems(make_variant()), [])
        # 改成专有许可：问题列表中应有一条包含 "licence" 的说明。
        self.assertTrue(any("licence" in p for p in lab.admission_problems(make_variant(licence="proprietary"))))
        # 改成 chat-completion 任务：应指出 "task is chat-completion"。
        self.assertTrue(any("task is chat-completion" in p for p in lab.admission_problems(make_variant(task="chat-completion"))))

# 验证 Python 版本区间：3.11~3.14 允许；3.15 与 3.10 被拒并给出具体提示。
    def test_python_problem_message(self):
        # (3, 11, 0) 是下界，应通过（返回 None）。
        self.assertIsNone(lab.python_problem((3, 11, 0)))
        # (3, 14, 9) 是允许的最高次版本号，应通过。
        self.assertIsNone(lab.python_problem((3, 14, 9)))
        # 3.15 是开区间上界，应返回说明 SDK 只支持 3.11~3.14 的完整字符串。
        self.assertEqual(
            lab.python_problem((3, 15, 0)),
            "Python 3.15 is not supported by the pinned SDK (it needs Python 3.11 to 3.14).",
        )
        # 3.10 低于下界：消息中应包含实际版本 "3.10"。
        self.assertIn("3.10", lab.python_problem((3, 10, 4)))


# 覆盖 LocalEmbedder 适配器：向量顺序与数量、空输入、缺向量检测、别名/任务/设备/缓存状态校验、
# 缺 SDK 与 Python 版本处理、模型列表筛选排序。
class AdapterTests(unittest.TestCase):
    # 测试辅助：为给定模型列表创建假 SDK 并注入 patch，屏蔽版本检查，创建 LocalEmbedder("embed-small")，
    # 并注册清理回调与自动 close。
    def start(self, models):
        # 假 SDK 使用传入的 models 列表。
        sdk = make_sdk(models)
        # 用 patch.dict 临时把假 SDK 放进 sys.modules；用 addCleanup 注册停止，确保测试结束即使失败也恢复。
        patcher = mock.patch.dict(sys.modules, {"foundry_local_sdk": sdk})
        patcher.start()
        self.addCleanup(patcher.stop)
        # 同样临时让 python_problem 返回 None，避免测试结果依赖运行测试的 Python 版本。
        patcher = mock.patch.object(lab, "python_problem", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        # 待测对象：别名为 embed-small；模型尚未 start，由各测试自行调用。
        embedder = lab.LocalEmbedder("embed-small")
        # 测试结束后自动 close，防止假管理器的状态泄漏到其他测试。
        self.addCleanup(embedder.close)
        # 返回创建好的 embedder。
        return embedder

# 验证 embed：两条文本返回两个向量，数量、顺序与内容都与 fake_vector 生成的一致。
    def test_embed_returns_one_vector_per_text_in_order(self):
        # 启动适配器、加载已缓存模型，然后编码两条文本。
        embedder = self.start([good_model()])
        # 模型默认已缓存，直接 start 后即可 load（无需下载）。
        embedder.start()
        # 假模型为每个已缓存的嵌入模型生成向量；先 load 再 embed。
        embedder.load()
        vectors = embedder.embed(["alpha beta", "gamma"])
        # 返回数量应为 2。
        self.assertEqual(len(vectors), 2)
        # 逐条比较解码出的浮点列表与 fake_vector(text) 的期望值，验证顺序没有被调换。
        for vector, text in zip(vectors, ["alpha beta", "gamma"]):
            self.assertEqual(vector, fake_vector(text))

# 边界：embed([]) 必须抛 ValueError，不允许发空请求或悄悄返回空列表。
    def test_embed_refuses_an_empty_list(self):
        embedder = self.start([good_model()])
        embedder.start()
        # 启动并加载后，传入空列表应报 ValueError。
        with self.assertRaises(ValueError):
            embedder.embed([])

# 边界：假会话少返回一个向量时，embed 必须发现数量不符并抛 RuntimeError，而不是返回长度错误的列表。
    def test_embed_notices_a_missing_vector(self):
        embedder = self.start([good_model()])
        embedder.start()
        # 打开假会话的“丢最后一个向量”开关。
        FakeSession.drop_last = True
        # 2 个文本只回来 1 个向量，应抛 RuntimeError 且消息包含 "returned 1 vectors for 2 texts"。
        with self.assertRaisesRegex(RuntimeError, "returned 1 vectors for 2 texts"):
            embedder.embed(["a", "b"])

# 验证未知别名：start 抛 ModelUnavailable，提示该别名不在目录中并建议 --list。
    def test_unknown_alias(self):
        embedder = self.start([good_model()])
        embedder.alias = "no-such-model"
        # 正则断言异常类型和消息（含 "(try --list)"，括号需转义）。
        with self.assertRaisesRegex(lab.ModelUnavailable, r"alias 'no-such-model' is not in the live catalogue \(try --list\)"):
            embedder.start()

# 验证任务准入：别名存在但任务是 chat-completion 的模型会被拒绝，并说明任务不匹配。
    def test_chat_model_is_refused(self):
        embedder = self.start([good_model(task="chat-completion")])
        with self.assertRaisesRegex(lab.ModelUnavailable, "task is chat-completion, not embeddings"):
            embedder.start()

# 验证设备准入：只有 GPU 变体的模型被拒绝，提示 "has no CPU variant"。
    def test_gpu_only_model_is_refused(self):
        embedder = self.start([good_model(device="GPU")])
        with self.assertRaisesRegex(lab.ModelUnavailable, "has no CPU variant"):
            embedder.start()

# 验证同意下载的门槛：模型未缓存时 load() 直接拒绝并提示“只有经你同意才下载”，不会偷偷下载。
    def test_load_refuses_when_not_downloaded(self):
        # 构造一个未缓存（cached=False）的模型。
        embedder = self.start([good_model(cached=False)])
        embedder.start()
        # 未下载就 load，应抛 ModelUnavailable 且消息明确提到 consent。
        with self.assertRaisesRegex(lab.ModelUnavailable, "only downloads with your consent"):
            embedder.load()

# 验证缺 SDK 时的提示：把 sys.modules 里的 foundry_local_sdk 置 None（模拟 ImportError），
# start 应抛 ModelUnavailable 并给出 pip install 命令。
    def test_sdk_not_installed_message(self):
        # sys.modules 中值为 None 会让 import 抛 ImportError；同时屏蔽 Python 版本检查。
        with mock.patch.dict(sys.modules, {"foundry_local_sdk": None}), \
                mock.patch.object(lab, "python_problem", return_value=None):
            # 应转为友好的 ModelUnavailable 消息，而不是未处理的 ImportError。
            with self.assertRaisesRegex(lab.ModelUnavailable, "foundry-local-sdk is not installed. Run: pip install -r requirements.txt"):
                lab.LocalEmbedder("x").start()

# 验证不支持的 Python 版本在导入 SDK 之前就被拦下：异常消息应包含版本号（如 3.15）。
    def test_unsupported_python_stops_before_importing_the_sdk(self):
        # 让 python_problem 返回不支持说明，不注入假 SDK，确认版本检查先于 SDK 导入。
        with mock.patch.object(lab, "python_problem", return_value="Python 3.15 is not supported by the pinned SDK"):
            # start 应抛 ModelUnavailable。
            with self.assertRaisesRegex(lab.ModelUnavailable, "3.15"):
                lab.LocalEmbedder("x").start()

# 验证 list_cpu_models：过滤掉不合格的模型（chat 任务），保留有 CPU 变体的合法模型，并按体积从小到大排序；
# 结果只读、不下载。
    def test_list_shows_only_allowed_cpu_embedding_models_smallest_first(self):
        # 三个目录条目：合法但 5000 MB 的 big、chat 任务不合法的 chat、合法且 300 MB 的 small。
        models = [
            SimpleNamespace(alias="big", variants=[make_variant(size=5000)]),
            SimpleNamespace(alias="chat", variants=[make_variant(task="chat-completion")]),
            SimpleNamespace(alias="small", variants=[make_variant(size=300)]),
        ]
        embedder = self.start(models)
        # 期望只列出 small、big（排除 chat），且 small 在前。
        self.assertEqual([row["alias"] for row in embedder.list_cpu_models()], ["small", "big"])


# 端到端覆盖 main()：未同意不下载、同意后下载并清理、完整输出、--limit、错误退出码、
# JSON 结果、未知别名、其他异常、--list、参数校验、Python 版本提示。
class MainTests(unittest.TestCase):
# 验证未同意下载：模型未缓存且没带 --consent-download 时，退出码为 EXIT_SKIPPED(2)，变体上没有任何调用
#（不下载、不加载），并输出大小、"Nothing has been downloaded" 与如何同意的提示。
    def test_missing_model_without_consent_downloads_nothing(self):
        # 构造未缓存模型并运行默认参数（无 --consent-download）。
        model = good_model(cached=False)
        code, text = run_main(["--alias", "embed-small"], [model])
        # 取出唯一变体，检查它记录到的调用。
        variant = model.variants[0]
        # 退出码应为“跳过”。
        self.assertEqual(code, lab.EXIT_SKIPPED)
        # 关键安全断言：未同意时不能发生任何 download/load/unload 调用。
        self.assertEqual(variant.calls, [])
        # 输出应明确说明什么都没下载。
        self.assertIn("Nothing has been downloaded", text)
        # 告知用户模型大小（495 MB）。
        self.assertIn("495 MB", text)
        # 并告诉用户如何同意下载。
        self.assertIn("--consent-download", text)

# 验证同意下载的完整生命周期：调用顺序为 download → load → unload，退出码 EXIT_OK，
# 打印进度到 100%，且 SDK 管理器被关闭一次。
    def test_consent_downloads_then_runs_and_cleans_up(self):
        # 构造未缓存的模型，这次带 --consent-download。
        model = good_model(cached=False)
        # 运行完整实验，允许下载。
        code, text = run_main(["--alias", "embed-small", "--consent-download"], [model])
        # 成功运行应返回退出码 0。
        self.assertEqual(code, lab.EXIT_OK)
        # 变体上记录的调用顺序必须是先下载、再加载、最后卸载。
        self.assertEqual(model.variants[0].calls, ["download", "load", "unload"])
        # 进度回调跨过 100% 时应打印 "downloaded 100%"。
        self.assertIn("downloaded 100%", text)
        # finally 中 embedder.close() 关闭了管理器，且只关闭一次。
        self.assertEqual(FakeManager.closed, 1)

# 验证完整运行的输出：两种评分都显示 "x of 20" 的分母；共 36 个 16 维向量；句子对表格恰有 8 行 p0x；
# 并打印“不能据此判断哪种方法更好”的提醒。
    def test_full_run_prints_scores_with_denominators_and_the_pairs_table(self):
        # 使用默认参数的已缓存合格模型运行完整实验。
        code, text = run_main(["--alias", "embed-small"], [good_model()])
        # 完整流程应成功。
        self.assertEqual(code, lab.EXIT_OK)
        # 两种方法的得分行都必须带分母 of 20。
        self.assertRegex(text, r"Score, bag of words: \d+ of 20")
        # 嵌入那一行的冒号后还有对齐空格，因此正则里保留四个空格。
        self.assertRegex(text, r"Score, embedding:    \d+ of 20")
        # 20 条问题 + 16 条句子 = 36 个向量，每个 16 维。
        self.assertIn(f"36 vectors of {DIMENSIONS} numbers each", text)
        # 表格中以 p0 开头的行应恰好 8 行（8 个句子对）。
        self.assertEqual(sum(line.lstrip().startswith("p0") for line in text.splitlines()), 8)
        # 结尾必须保留提醒：小样本结果不能说明哪种方法更好。
        self.assertIn("It does not show which method is better.", text)

# 验证 --limit 5：只取前 5 条问题，评分分母随之变为 5（不是固定 20）。
    def test_limit_changes_the_denominator(self):
        # 限定只用前 5 条问题。
        code, text = run_main(["--alias", "embed-small", "--limit", "5"], [good_model()])
        self.assertEqual(code, lab.EXIT_OK)
        # 正则要求行尾紧跟 of 5 和换行，确认分母确实按 limit 变化。
        self.assertRegex(text, r"Score, embedding:    \d+ of 5\n")

# 边界：--limit 1 不足以做留一法，应返回 EXIT_FAILED(1) 并在输出中给出清晰 ValueError 消息，
# 而不是抛未捕获异常。
    def test_limit_of_one_is_a_clear_failure_not_a_crash(self):
        # 只取 1 条问题。
        code, text = run_main(["--alias", "embed-small", "--limit", "1"], [good_model()])
        # 退出码应为 1。
        self.assertEqual(code, lab.EXIT_FAILED)
        # 打印 FAILED 与可读原因（需要至少 2 条问题）。
        self.assertIn("FAILED: ValueError: the nearest-neighbour step needs at least 2 questions", text)

# 验证 --results-json：写出合法 JSON，含两种方法评分与维度 16；明确不含任何向量数据，
# 且文件小于 40 KB；临时目录在退出 with 后自动清理。
    def test_results_json_has_scores_and_no_vectors(self):
        # 创建临时目录存放结果文件。
        with tempfile.TemporaryDirectory() as folder:
            # 结果文件路径。
            target = Path(folder) / "results.json"
            # 带 --results-json 运行并确认成功；读取后 with 块结束，临时目录被清理。
            code, _ = run_main(["--alias", "embed-small", "--results-json", str(target)], [good_model()])
            # 写出结果文件不应改变成功退出码。
            self.assertEqual(code, lab.EXIT_OK)
            record = json.loads(target.read_text(encoding="utf-8"))
        # 两种方法的评分记录都在，嵌入方法分母为 20，向量维度为 16。
        self.assertEqual(record["scores"]["embedding"]["total"], 20)
        # 记录的向量维度应与假模型一致（16）。
        self.assertEqual(record["dimensions"], DIMENSIONS)
        # 序列化后的 JSON 中不能出现 "vectors" 字样，避免把高维向量写进结果。
        self.assertNotIn("vectors", json.dumps(record))
        # 再检查文件体积，防止结果意外膨胀。
        self.assertLess(len(json.dumps(record)), 40_000)

# 验证未知别名走“跳过”路径：退出码 2，打印 SKIPPED 与目录中不存在该别名的消息。
    def test_unknown_alias_skips_with_exit_code_2(self):
        # 传入一个目录中不存在的别名。
        code, text = run_main(["--alias", "no-such-model"], [good_model()])
        # 退出码 2 表示跳过而非崩溃。
        self.assertEqual(code, lab.EXIT_SKIPPED)
        # 输出包含 SKIPPED 前缀与具体原因。
        self.assertIn("SKIPPED: alias 'no-such-model' is not in the live catalogue (try --list)", text)

# 验证其他异常：把 embed 替换为抛 RuntimeError("boom")，main 应返回 EXIT_FAILED(1)，
# 打印 "FAILED: RuntimeError: boom"，并且 finally 仍关闭了 SDK。
    def test_other_failures_are_shown_plainly_and_the_sdk_is_closed(self):
        # 确认假会话不会丢向量（这里要测的是 embed 抛异常，而非数量校验）。
        FakeSession.drop_last = False
        # 用 mock.patch.object 只替换 embed 方法，让它抛出可预测的异常。
        with mock.patch.object(lab.LocalEmbedder, "embed", side_effect=RuntimeError("boom")):
            code, text = run_main(["--alias", "embed-small"], [good_model()])
        # 退出码为失败（1）。
        self.assertEqual(code, lab.EXIT_FAILED)
        # 只打印异常类型和消息，不刷 Traceback。
        self.assertIn("FAILED: RuntimeError: boom", text)
        # 即使出错也必须释放 SDK（closed 只加 1）。
        self.assertEqual(FakeManager.closed, 1)

# 验证 --list：不需要 --alias 即可运行，退出码 0；输出汇总“1 个模型”并包含 embed-small。
    def test_list_option(self):
        # 只传 --list。
        code, text = run_main(["--list"], [good_model()])
        # 应成功退出。
        self.assertEqual(code, lab.EXIT_OK)
        # 汇总行说明有 1 个合法模型。
        self.assertIn("1 embedding models have a CPU variant", text)
        # 并列出别名 embed-small。
        self.assertIn("embed-small", text)

# 验证命令行参数校验：没有 --alias 且没有 --list，或 --limit 小于 1 时，argparse 打印错误并以 SystemExit(2) 退出。
    def test_alias_is_required_and_limit_must_be_positive(self):
        # 两组非法参数：空参数；--limit 0。
        for argv in ([], ["--alias", "x", "--limit", "0"]):
            # argparse 会向 stderr 输出错误，这里重定向以免污染测试输出。
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                # 捕获 SystemExit，并断言退出码为 2。
                with self.assertRaises(SystemExit) as raised:
                    lab.main(argv)
                # argparse 的用法错误约定以退出码 2 结束。
                self.assertEqual(raised.exception.code, 2)

# 验证运行环境的 Python 太新或太旧：main 打印 SKIPPED 和版本说明并返回 EXIT_SKIPPED(2)，且完全不触碰 SDK。
    def test_python_too_new_is_reported_without_the_sdk(self):
        # 捕获 stdout，准备检查输出。
        out = io.StringIO()
        # 让 python_problem 返回具体的不支持说明；不注入假 SDK，因为版本检查会先失败。
        with mock.patch.object(lab, "python_problem", return_value="Python 3.15 is not supported by the pinned SDK"), \
                contextlib.redirect_stdout(out):
        # 直接调用 main，无需先列模型。
            code = lab.main(["--alias", "embed-small"])
        # 返回跳过码 2。
        self.assertEqual(code, lab.EXIT_SKIPPED)
        # 输出包含 "SKIPPED: Python 3.15"。
        self.assertIn("SKIPPED: Python 3.15", out.getvalue())


# 覆盖下载进度打印器：只在跨过 10% 台阶时打印，同一区间内的重复回调不重复刷屏。
class ProgressTests(unittest.TestCase):
# 验证 progress_printer：依次回调 0、3、9.9、10、15、100 时，只打印 0%、10%、100% 三行。
    def test_prints_one_line_per_ten_percent(self):
        # 获取进度回调。
        show = lab.progress_printer()
        # 捕获它的打印输出。
        out = io.StringIO()
        # 在重定向环境下依次模拟 SDK 的进度回调。
        with contextlib.redirect_stdout(out):
            # 0%（第一档）、3%/9.9%（仍属 0% 档，跳过）、10%（第二档）、15%（仍属 10% 档，跳过）、100%（最后一档）。
            for percent in (0, 3, 9.9, 10, 15, 100):
            # 调用进度回调。
                show(percent)
        # 输出应精确为三行，分别对应三个台阶。
        self.assertEqual(out.getvalue().splitlines(), ["  downloaded 0%", "  downloaded 10%", "  downloaded 100%"])


# 直接运行本文件时启动 unittest；被 discover 发现时由测试框架加载。
if __name__ == "__main__":
    unittest.main()

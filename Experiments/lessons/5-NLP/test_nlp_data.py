"""Offline tests for 13-TextRep/nlpdata.py (the torchtext replacement).

Expected values were produced by torchtext 0.18.0 (see the optional live
parity test at the bottom, which runs only when torchtext is installed).
"""
# 整格说明：本文件是 13-TextRep/nlpdata.py（自制的 torchtext 替代实现）的离线单元测试，只用标准库 hashlib（校验 SHA-256）、importlib（按路径加载模块）、tempfile（临时目录）和 unittest。
# 期望值由 torchtext 0.18.0 的真实输出得到；文件末尾另有一个可选的在线对齐测试，仅在装有 torchtext 时才运行。
import hashlib
import importlib.util
import os
import pathlib
import tempfile
import unittest

# 定位测试文件所在目录（5-NLP）以及待测模块 13-TextRep/nlpdata.py 的绝对路径，保证从任意工作目录运行时都能找到文件。
HERE = pathlib.Path(__file__).resolve().parent
NLPDATA = HERE / "13-TextRep" / "nlpdata.py"


# load_module(path)：按文件路径动态加载 nlpdata.py 并返回模块对象（该文件不在 Python 包内，直接 import 不方便）；模块加载阶段调用一次，所有测试类共用同一份 nd。
def load_module(path):
    # spec_from_file_location 创建模块规格，'nlpdata_under_test' 只是内部模块名；
    spec = importlib.util.spec_from_file_location("nlpdata_under_test", path)
    # 根据规格生成一个空模块对象；
    mod = importlib.util.module_from_spec(spec)
    # exec_module 执行文件中的 import/def/class，把模块内容填充进去；
    spec.loader.exec_module(mod)
    # 返回加载完成、可访问函数与类的模块对象。
    return mod


# 在导入阶段就加载一次待测模块，后续测试都通过 nd 调用它。
nd = load_module(NLPDATA)

# TOKEN_CASES：分词器的回归用例表 (输入文本, 期望词元列表)，期望值来自 torchtext 0.18.0 的 basic_english：
# 大小写统一为小写；标点、括号、撇号被单独切成语元；HTML 标签与制表符当分隔符；空串返回空列表。
TOKEN_CASES = [
    # 用例 1：大小写归一化，感叹号从单词中分离出来；
    ("He said: \"Hello!\"", ["he", "said", "hello", "!"]),
    # 用例 2：句点、括号、撇号、分号、问号各自成为独立词元，it's 拆成 it、'、s；
    ("Wall St. Bears (Reuters) it's; ok?", ["wall", "st", ".", "bears", "(", "reuters", ")", "it", "'", "s", "ok", "?"]),
    # 用例 3：HTML 标签 <br /> 与制表符被当作分隔符，只保留字母数字词元；
    ("a<br />b\tc", ["a", "b", "c"]),
    # 用例 4：空字符串边界，期望返回空列表 []；
    ("", []),
]


# TokenizerTests：验证 get_tokenizer('basic_english') 的分词行为、非法分词器名被拒绝，以及 ngrams_iterator 的 n-gram 展开顺序。
class TokenizerTests(unittest.TestCase):
    # test_basic_english：对 TOKEN_CASES 中每条文本，断言分词结果与 torchtext 的期望完全一致（覆盖大小写、标点、缩写、HTML 与空串边界）。
    def test_basic_english(self):
        # 取 basic_english 分词器（nlpdata 自行实现的 torchtext 替代版）。
        tok = nd.get_tokenizer("basic_english")
        # 逐条遍历 (输入文本, 期望词元列表)。
        for text, expected in TOKEN_CASES:
            # subTest 让断言失败时报告是哪条文本出错，且某条失败不影响其余用例继续执行。
            with self.subTest(text=text):
                # 断言实际分词输出列表与期望逐项相等。
                self.assertEqual(tok(text), expected)

    # test_unknown_tokenizer_rejected：传入不支持的分词器名（如 'spacy'）应抛异常，而不是静默回退到错误实现或返回空结果。
    def test_unknown_tokenizer_rejected(self):
        # assertRaises(Exception) 只要求抛出任意异常，说明非法名称被明确拒绝。
        with self.assertRaises(Exception):
            nd.get_tokenizer("spacy")

    # test_ngrams：验证 ngrams_iterator 先输出全部 1-gram（原始词元），再依次追加 2-gram、3-gram（用空格把相邻词拼成一个字符串）。
    def test_ngrams(self):
        # 5 个词的句子，其中 'here' 出现两次，用来确认重复词元也原样保留。
        toks = ["here", "we", "are", "again", "here"]
        # ngrams=1 时只返回原始词元列表，顺序与重复均不变。
        self.assertEqual(list(nd.ngrams_iterator(toks, 1)), toks)
        # ngrams=3 时：先 5 个 1-gram，再 4 个相邻两词拼接的 2-gram，
        self.assertEqual(
            list(nd.ngrams_iterator(toks, 3)),
            # 最后是 3 个 3-gram（here we are、we are again、are again here），合计 5+4+3=12 项。
            toks + ["here we", "we are", "are again", "again here",
                    "here we are", "we are again", "are again here"],
        )


# VocabTests：验证 make_vocab 的词表行为——按出现顺序建表、min_freq 过滤、specials 放置位置、未登录词默认下标以及 token 反查。
class VocabTests(unittest.TestCase):
    # test_insertion_order_and_counter_untouched：make_vocab 应按词在 Counter 中首次出现的顺序建表（不是按词频排序），且不修改传入的 Counter；同时验证 __len__ 与下标查询。
    def test_insertion_order_and_counter_untouched(self):
        # 局部导入 Counter（文件顶部未导入，这里保持测试自包含）。
        from collections import Counter
        # 构造词频：'b' 出现 1 次、'a' 2 次、'c' 1 次（首次出现顺序是 b、a、c）。
        c = Counter(["b", "a", "a", "c"])
        # 建词表：min_freq=1 保留全部词，不传 specials。
        v = nd.make_vocab(c, min_freq=1)
        # itos（下标→词）必须严格按首次出现顺序 [b, a, c]，而不是按词频从高到低排。
        self.assertEqual(v.get_itos(), ["b", "a", "c"])
        # 原 Counter 内容保持 {'b': 1, 'a': 2, 'c': 1} 不变，说明 make_vocab 没有就地修改输入。
        self.assertEqual(dict(c), {"b": 1, "a": 2, "c": 1})
        # 词表大小为 3。
        self.assertEqual(len(v), 3)
        # 'a' 的下标是 1（'b' 先出现占了 0）。
        self.assertEqual(v["a"], 1)

    # test_min_freq_and_specials：验证低于 min_freq 的词被过滤，以及 specials 默认放最前、special_first=False 时放最后。
    def test_min_freq_and_specials(self):
        # 局部导入 Counter。
        from collections import Counter
        # 词频：'b' 1 次，'a' 2 次，'c' 2 次。
        c = Counter(["b", "a", "a", "c", "c"])
        # min_freq=2 过滤掉只出现 1 次的 'b'；specials 为 <pad>、<unk>。
        v = nd.make_vocab(c, min_freq=2, specials=["<pad>", "<unk>"])
        # 默认 special_first=True：特殊词元在前且顺序与传入一致，随后是保留的词 a、c。
        self.assertEqual(v.get_itos(), ["<pad>", "<unk>", "a", "c"])
        # special_first=False：特殊词元放到最后，再做一次同样过滤。
        last = nd.make_vocab(c, min_freq=2, specials=["<pad>"], special_first=False)
        # 断言 specials 置于末尾时结果为 [a, c, <pad>]。
        self.assertEqual(last.get_itos(), ["a", "c", "<pad>"])

    # test_oov_needs_default_index：验证未设置默认下标时查未登录词会报错；设置默认下标后 OOV 映射到 <unk> 下标；lookup_indices 批量查询生效；lookup_token 对越界下标报错。
    def test_oov_needs_default_index(self):
        # 局部导入 Counter。
        from collections import Counter
        # 词表只有 ['a', '<unk>']（下标 0、1），不传 specials。
        v = nd.make_vocab(Counter(["a", "<unk>"]), specials=None)
        # 未设置默认下标时查询不存在的 'zebra' 应抛 RuntimeError；用 as cm 捕获异常对象以便检查消息。
        with self.assertRaises(RuntimeError) as cm:
            v["zebra"]
        # 错误信息必须明确指出缺失的是哪个词、且默认下标未设置——防止把未登录词静默映射成某个真实词。
        self.assertEqual(str(cm.exception), "Token zebra not found and default index is not set")
        # 把默认下标设为 '<unk>' 的下标（1）。
        v.set_default_index(v["<unk>"])
        # 此时查未登录词 'zebra' 返回默认下标 1。
        self.assertEqual(v["zebra"], 1)
        # 批量查询：'a' -> 0，'zebra' -> 1，结果 [0, 1]。
        self.assertEqual(v.lookup_indices(["a", "zebra"]), [0, 1])
        # lookup_token(99) 越界（有效下标只有 0、1）应抛 RuntimeError。
        with self.assertRaises(RuntimeError):
            v.lookup_token(99)


# LoaderTests：验证 AG News CSV 读取、下载校验哈希（成功与失败），以及 load_ag_news 从本地文件 URL 加载与缓存复用。
class LoaderTests(unittest.TestCase):
    # 类属性 CSV：两行最小假数据，列为 label、title、description；第二行正文含逗号（带引号的 Body, with comma），用来检验 CSV 引号解析正确、不会在逗号处误切列。
    CSV = '"3","Title one","Body, with comma"\n"1","T2","B2"\n'

    # test_read_csv：验证 read_ag_news_csv 的解析：标签转成 int，标题与摘要用空格拼成一条文本，引号内的逗号保留在正文中。
    def test_read_csv(self):
        # 用 TemporaryDirectory 创建临时目录 d，with 结束时自动清理。
        with tempfile.TemporaryDirectory() as d:
            # 在临时目录中写入一个 x.csv 文件；
            p = os.path.join(d, "x.csv")
            # newline='' 避免 Windows 下换行被二次转换，按原样写出类属性 CSV。
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(self.CSV)
            self.assertEqual(
                # 期望：标签为整数 3 与 1，正文为 'Title one Body, with comma'（标题+空格+摘要）与 'T2 B2'。
                nd.read_ag_news_csv(p),
                [(3, "Title one Body, with comma"), (1, "T2 B2")],
            )

    # test_download_checks_hash：验证 download_file 能正确下载并校验 SHA-256；哈希不匹配时抛异常且不留下坏文件。
    def test_download_checks_hash(self):
        # 临时目录同时充当“远端”和“本地缓存”的根。
        with tempfile.TemporaryDirectory() as d:
            # src.csv 当作远端源文件。
            src = pathlib.Path(d) / "src.csv"
            # 写入测试 CSV 的 UTF-8 字节。
            src.write_bytes(self.CSV.encode("utf-8"))
            # 计算源文件真实的 SHA-256 十六进制摘要，作为正确哈希传给下载函数。
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            # 下载目标放在 out 子目录。
            dest = pathlib.Path(d) / "out" / "x.csv"
            # 先创建目标父目录 out。
            dest.parent.mkdir()
            # 用 file:// URI 把本地文件当“远端”下载，并传入正确哈希。
            nd.download_file(src.as_uri(), str(dest), digest)
            # 下载后目标文件内容应与源文件逐字节相同。
            self.assertEqual(dest.read_bytes(), src.read_bytes())
            # 再测失败路径：目标 bad.csv，故意传全 0 的假哈希（'0' * 64）。
            bad = pathlib.Path(d) / "out" / "bad.csv"
            # 哈希不匹配应抛异常。
            with self.assertRaises(Exception):
                nd.download_file(src.as_uri(), str(bad), "0" * 64)
            # 失败后不能留下坏文件（bad.csv 不存在），避免后续误用未校验的数据。
            self.assertFalse(bad.exists())

    # test_load_ag_news_from_file_url：用临时目录模拟远端与本地缓存，验证 load_ag_news 读取 train/test 两个 CSV、标签保留原始 1..4，以及第二次调用复用缓存、不再访问远端。
    def test_load_ag_news_from_file_url(self):
        # 临时目录 d 中放 src（模拟远端）与 data（本地缓存根）。
        with tempfile.TemporaryDirectory() as d:
            # 创建远端目录 src。
            srcdir = pathlib.Path(d) / "src"
            # files 字典：split -> (文件名, 期望 SHA-256)。
            srcdir.mkdir()
            # 分别构造 train 与 test 两个 CSV 文件。
            files = {}
            # 文件名 train.csv / test.csv。
            for split in ("train", "test"):
                # 写入内容：test 写 2 行，train 写两遍 CSV 共 4 行（保证训练集比测试集长）。
                name = split + ".csv"
                # 记录每个文件名与真实 sha256（以刚写入的字节计算）。
                (srcdir / name).write_bytes((self.CSV + (self.CSV if split == "train" else "")).encode("utf-8"))
                files[split] = (name, hashlib.sha256((srcdir / name).read_bytes()).hexdigest())
            # 本地缓存根目录 data（尚不存在，load_ag_news 会自行创建）。
            root = pathlib.Path(d) / "data"
            # base_url 指向临时 src 目录的 file:// URI，files 指定两个文件的哈希；返回 (train, test) 两个列表。
            train, test = nd.load_ag_news(str(root), base_url=srcdir.as_uri() + "/", files=files)
            # 训练集应有 4 条（两遍 CSV 拼接）。
            self.assertEqual(len(train), 4)
            # 测试集应有 2 条。
            self.assertEqual(len(test), 2)
            # 测试集第一条的标签为 3（保留 CSV 里的原始标签，不在这里减 1）。
            self.assertEqual(test[0][0], 3)
            # 原注释：第二次调用应复用缓存文件。
            # second call reuses the cached files
            # 故意把 base_url 改成不存在的 file:///does/not/exist/；如果代码真的复用缓存，就不会访问远端。
            train2, _ = nd.load_ag_news(str(root), base_url="file:///does/not/exist/", files=files)
            # 第二次得到的训练集与第一次完全相同，证明缓存生效。
            self.assertEqual(train, train2)


# CopyConsistencyTests：一致性检查——各课目录里的 torchnlp.py 副本内容必须完全相同、各目录里的 nlpdata.py 副本必须相同，防止只改了一份副本导致不同课行为不一致。
class CopyConsistencyTests(unittest.TestCase):
    # test_torchnlp_copies_identical：收集所有 */torchnlp.py 副本，把 CRLF 换行统一成 LF 后比较 SHA-256，全部哈希必须只有一个值。
    def test_torchnlp_copies_identical(self):
        # glob('*/torchnlp.py') 找到各课目录下的副本并排序。
        copies = sorted(HERE.glob("*/torchnlp.py"))
        # 至少应有一份副本，否则测试没有意义。
        self.assertGreaterEqual(len(copies), 1)
        # 替换 \r\n 为 \n 后再算哈希，避免 Windows/Linux 换行差异造成误报。
        digests = {hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in copies}
        # 不同哈希值的个数必须为 1；失败时把各副本路径作为消息打印出来，便于定位哪一份不一致。
        self.assertEqual(len(digests), 1, [str(p) for p in copies])

    # test_nlpdata_copies_identical：同理检查所有 */nlpdata.py 副本内容一致（换行规范化后 SHA-256 只有一种）。
    def test_nlpdata_copies_identical(self):
        # 收集所有 nlpdata.py 副本。
        copies = sorted(HERE.glob("*/nlpdata.py"))
        # 换行统一后计算哈希集合。
        digests = {hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in copies}
        # 哈希集合大小为 1 说明副本完全相同。
        self.assertEqual(len(digests), 1, [str(p) for p in copies])


# 可选的真实 torchtext 对齐测试开关：尝试导入 torchtext；装了 → HAVE_TORCHTEXT=True，没装 → False，下面的类会被跳过，保证离线环境也能跑完其余全部测试。
try:
    # import torchtext 只是探测是否安装（noqa 告诉 linter 这是有意的未使用导入）。
    import torchtext  # noqa: F401
    # 取 torchtext 的分词器实现作为对照；
    from torchtext.data.utils import get_tokenizer as tt_get_tokenizer
    # 取 torchtext 的 n-grams 实现作为对照；
    from torchtext.data.utils import ngrams_iterator as tt_ngrams
    # 取 torchtext 的 vocab 构造函数作为对照。
    from torchtext.vocab import vocab as tt_vocab
    # 三项都导入成功才认为 torchtext 可用。
    HAVE_TORCHTEXT = True
# 任何导入异常（未安装、版本不兼容）都视为不可用。
except Exception:
    # 不可用时设为 False。
    HAVE_TORCHTEXT = False


# skipUnless：只有 HAVE_TORCHTEXT 为真才运行该类；否则 unittest 报告 skipped（消息说明这是可选对齐检查）。
@unittest.skipUnless(HAVE_TORCHTEXT, "torchtext not installed (optional parity check)")
# TorchtextParityTests：可选对齐测试——环境里装有 torchtext 0.18.0 时，逐项比较自制实现与 torchtext 的分词结果、ngrams 展开与词表 itos 顺序。
class TorchtextParityTests(unittest.TestCase):
    # test_parity：三类行为对齐验证（分词、n-grams、词表）。
    def test_parity(self):
        # 局部导入 Counter。
        from collections import Counter
        # 分别取 torchtext 与自制版的 basic_english 分词器。
        tt, ours = tt_get_tokenizer("basic_english"), nd.get_tokenizer("basic_english")
        # 遍历同一组 TOKEN_CASES 的输入文本。
        for text, _ in TOKEN_CASES:
            # 分词结果必须与 torchtext 逐项相等。
            self.assertEqual(tt(text), ours(text))
        # 用同一组词元比较 ngrams=3 的输出。
        toks = ["here", "we", "are", "again", "here"]
        # torchtext 的 ngrams_iterator 与自制版输出列表必须完全一致。
        self.assertEqual(list(tt_ngrams(toks, 3)), list(nd.ngrams_iterator(toks, 3)))
        # 词频样本：含重复词与只出现 1 次的词 'd'。
        words = ["b", "a", "a", "c", "c", "d"]
        # torchtext 版词表：min_freq=2、specials 放最前。
        a = tt_vocab(Counter(words), min_freq=2, specials=["<pad>", "<unk>"])
        # 自制版词表用完全相同的参数。
        b = nd.make_vocab(Counter(words), min_freq=2, specials=["<pad>", "<unk>"])
        # 两者的 itos（下标→词）顺序必须一致。
        self.assertEqual(a.get_itos(), b.get_itos())


# 直接 python test_nlp_data.py 运行时启动 unittest 主入口（用 unittest discover 或 pytest 运行时不会执行这里）。
if __name__ == "__main__":
    # 执行当前模块中的全部 TestCase。
    unittest.main()

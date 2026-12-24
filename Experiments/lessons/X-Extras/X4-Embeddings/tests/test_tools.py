# 本文件：X4 实验纯逻辑的离线单元测试（不依赖模型、SDK、网络）。
# 覆盖范围：导入纯净性、余弦相似度、词袋基线、最近邻/留一法、句子对评分与报告格式、张量解码、数据文件约束。
# 运行方式（在 X4-Embeddings 目录）：python -m unittest discover -s tests -v
"""Offline tests for the maths, the baseline, the scorer and the data files of the X4 lab.

They need no model, no SDK and no network. Run them from the lab folder:

    python -m unittest discover -s tests -v
"""

# 标准库：math 用于期望值计算，struct 构造二进制张量数据，sys 改导入路径，unittest 测试框架，Path 定位目录。
import math
import struct
import sys
import unittest
from pathlib import Path

# 本实验目录（tests 的上一级），用来导入 embedding_tools 并读取数据文件。
LAB = Path(__file__).resolve().parents[1]
# 把实验目录插入 sys.path 开头，这样 import embedding_tools 不依赖当前工作目录。
sys.path.insert(0, str(LAB))

# 导入被测模块；它应当只依赖标准库，不导入 SDK（下面的 ImportTests 会验证这一点）。
import embedding_tools as tools  # noqa: E402

# 记录导入 embedding_tools 之后 SDK 是否被顺带导入：False 表示工具模块保持纯离线。
SDK_WAS_IMPORTED_BY_HELPER = "foundry_local_sdk" in sys.modules
# 同级的 X2-FoundryLocal 实验目录，用于核对问题集是否与那里保持字节级一致；该目录可能没有被检出。
SIBLING = LAB.parent / "X2-FoundryLocal"  # a sibling lab that may not be checked out


# 验证导入工具模块不会把 Foundry Local SDK 带进来，保证数学逻辑可离线运行。
class ImportTests(unittest.TestCase):
# 验证：仅导入 embedding_tools 不会触发 foundry_local_sdk 导入（SDK 只应在主脚本真正启动适配器时才延迟导入）。
    def test_helper_does_not_import_the_sdk(self):
# 若 SDK 被导入，此断言失败：说明工具模块引入了不必要的重型或可选依赖。
        self.assertFalse(SDK_WAS_IMPORTED_BY_HELPER)


# 覆盖 cosine 的已知值、零向量约定、长度不一致错误、数值范围夹紧。
class CosineTests(unittest.TestCase):
# 验证典型夹角的余弦值：同向=1、正交=0、反向=-1；向量长度（缩放）不影响结果；并手算核对一般向量。
    def test_known_values(self):
# 同向：两个完全相同的非零向量，余弦为 1。
        self.assertAlmostEqual(tools.cosine([1, 0], [1, 0]), 1.0)
# 正交：(1,0) 与 (0,1) 点积为 0，余弦为 0。
        self.assertAlmostEqual(tools.cosine([1, 0], [0, 1]), 0.0)
# 反向：(-1,0) 与 (1,0) 方向相反，余弦为 -1。
        self.assertAlmostEqual(tools.cosine([1, 0], [-1, 0]), -1.0)
# (1,1) 与 (2,2) 只是长度不同，方向一致，余弦仍为 1。
        self.assertAlmostEqual(tools.cosine([1, 1], [2, 2]), 1.0)  # length does not matter, only direction
# 手算期望值：点积 4+10+18=32，除以 sqrt(14)*sqrt(77)；用 assertAlmostEqual 容忍浮点误差。
        self.assertAlmostEqual(tools.cosine([1, 2, 3], [4, 5, 6]), 32 / (math.sqrt(14) * math.sqrt(77)))

# 边界：任一侧是零向量时约定返回 0.0，而不是除零错误；两侧都是零也返回 0.0。
    def test_zero_vector_is_zero_not_an_error(self):
# 零向量与普通向量、或两个零向量之间，都按“无方向”约定返回 0.0。
        self.assertEqual(tools.cosine([0, 0, 0], [1, 2, 3]), 0.0)
        self.assertEqual(tools.cosine([1, 2, 3], [0, 0, 0]), 0.0)
        self.assertEqual(tools.cosine([0, 0], [0, 0]), 0.0)

# 边界：向量长度不同时必须抛 ValueError，且错误消息说明两边各自的长度（2 和 3）。
    def test_different_lengths_raise(self):
# assertRaisesRegex 同时检查异常类型和消息中的 “same length, got 2 and 3”。
        with self.assertRaisesRegex(ValueError, "same length, got 2 and 3"):
            tools.cosine([1, 2], [1, 2, 3])

# 边界：浮点舍入不能把余弦值推出 [-1, 1]；同向与反向都检查上下界。
    def test_result_stays_inside_minus_one_and_one(self):
# 选一个平方和无法精确表示的小数向量，尽量触发浮点舍入。
        vector = [0.1] * 7
# 与自身比较不得超过 1.0。
        self.assertLessEqual(tools.cosine(vector, vector), 1.0)
# 与反向向量比较不得低于 -1.0。
        self.assertGreaterEqual(tools.cosine(vector, [-x for x in vector]), -1.0)


# 覆盖词袋分词、词表构建、计数、共享词表以及词序无关性。
class BagOfWordsTests(unittest.TestCase):
# 验证分词：转小写、去标点、保留字母和数字；带撇号的 It's 会被切成 it 与 s。
    def test_tokenize_lowercases_and_drops_punctuation(self):
        self.assertEqual(tools.tokenize("Hello, World! It's 2026."), ["hello", "world", "it", "s", "2026"])

# 验证词表：跨文本去重、大写转小写，并按字母序排序。
    def test_vocabulary_is_sorted_and_distinct(self):
        self.assertEqual(tools.build_vocabulary(["b a a", "c B"]), ["a", "b", "c"])

# 验证计数：重复词累加、词表外的词忽略、空文本得到全零向量。
    def test_counts_and_unknown_words(self):
# 词表为 a、b、c；注意 z 不在词表里，会被忽略。
        vocabulary = ["a", "b", "c"]
# "a a b z" -> a 出现 2 次、b 1 次、c 0 次。
        self.assertEqual(tools.bag_of_words("a a b z", vocabulary), [2, 1, 0])
# 空字符串也返回与词表等长的全零向量。
        self.assertEqual(tools.bag_of_words("", vocabulary), [0, 0, 0])

# 验证多条文本共用同一份词表，因此向量维度相同、列顺序一致（dog, fox, red）。
    def test_vectors_share_one_vocabulary(self):
# 两条文本一起构建词表，返回两个计数向量。
        vectors = tools.bag_of_words_vectors(["red fox", "red red dog"])
# 词表为 dog, fox, red："red fox" -> [0,1,1]；"red red dog" -> [1,0,2]。
        self.assertEqual(vectors, [[0, 1, 1], [1, 0, 2]])  # vocabulary: dog, fox, red

# 验证词袋的“词序无关”特性：相同词换顺序得到完全相同的向量，余弦为 1。
    def test_same_words_in_another_order_look_identical(self):
        vectors = tools.bag_of_words_vectors(["dog bites man", "man bites dog"])
        self.assertAlmostEqual(tools.cosine(*vectors), 1.0)

# 验证两段没有共同词的文本，词袋向量正交、余弦为 0。
    def test_no_shared_words_means_zero(self):
        vectors = tools.bag_of_words_vectors(["install python", "ethics matter"])
        self.assertEqual(tools.cosine(*vectors), 0.0)


# 覆盖最近邻：排除自身、并列取先出现者、数量下限、全负相似度时仍取最大者。
class NearestNeighbourTests(unittest.TestCase):
# 验证留一法：即使存在完全相同的向量，最近邻也不会返回查询自身（下标 0 找 1、下标 1 找 0）。
    def test_never_returns_itself(self):
# 前两个向量完全相同，第三个与它们正交。
        vectors = [[1, 0], [1, 0], [0, 1]]
# 查询下标 0：跳过自己，最相似的是下标 1（余弦 1）。
        self.assertEqual(tools.nearest_neighbour(vectors, 0)[0], 1)
# 查询下标 1：同理返回下标 0。
        self.assertEqual(tools.nearest_neighbour(vectors, 1)[0], 0)

# 验证并列规则：三个相同向量时，最近邻取列表中第一个不是自己的候选。
    def test_tie_goes_to_the_first_neighbour(self):
# 三个向量两两余弦都是 1。
        vectors = [[1, 0], [1, 0], [1, 0]]
# 查下标 2：候选 0、1 并列，取靠前的 0。
        self.assertEqual(tools.nearest_neighbour(vectors, 2)[0], 0)
# 查下标 0：候选 1、2 并列，取靠前的 1。
        self.assertEqual(tools.nearest_neighbour(vectors, 0)[0], 1)

# 边界：只有一个向量时没有“另一个”可比较，必须抛 ValueError。
    def test_needs_two_vectors(self):
        with self.assertRaises(ValueError):
            tools.nearest_neighbour([[1, 0]], 0)

# 边界：所有候选的余弦都是负数时，仍要返回“最不差/最大”的那个，而不是被 0 初值误导。
    def test_negative_similarities_still_pick_the_best(self):
# 向量 0 与 1 完全反向（余弦 -1）；与 2 的余弦约 -0.995，比 -1 大。
        vectors = [[1, 0], [-1, 0], [-1, 0.1]]
# 因此最近邻应是下标 2。
        self.assertEqual(tools.nearest_neighbour(vectors, 0)[0], 2)  # about -0.995 is higher than -1.0


# 覆盖留一法评分：邻居选择、正确数/分母、错题复盘与长度校验；使用 4 条手工小问题。
class LeaveOneOutTests(unittest.TestCase):
# 固定的 4 条测试问题：a/b/d 标签 setup，c 标签 ethics；测试只关心标签与 id，text 用于错题复盘。
    DATASET = [
        {"id": "a", "text": "ta", "label": "setup"},
        {"id": "b", "text": "tb", "label": "setup"},
        {"id": "c", "text": "tc", "label": "ethics"},
        {"id": "d", "text": "td", "label": "setup"},
    ]

# 验证留一法的计数、分母与逐条邻居：4 条问题的最近邻依次是 b、a、d、c，正确 2 条，总分显示 "2 of 4"。
    def test_counts_and_denominator(self):
# 手工构造 4 个二维向量，使 a↔b 互为最近邻、c↔d 互为最近邻。
        vectors = [[1, 0], [0.9, 0.1], [0, 1], [0.2, 1]]
        score = tools.leave_one_out(vectors, self.DATASET)
# 校验每条问题的邻居 id 顺序；a、b 同标签故正确，c、d 跨标签故错误。
        self.assertEqual([row["neighbour_id"] for row in score["rows"]], ["b", "a", "d", "c"])
# correct=2、total=4；分母是问题总数。
        self.assertEqual((score["correct"], score["total"]), (2, 4))
# format_score 输出可读的 "2 of 4"。
        self.assertEqual(tools.format_score(score), "2 of 4")

# 边界：全部预测错误时，分母仍是问题总数（4），得分为 "0 of 4"，不能变成 0/0 或丢掉分母。
    def test_denominator_is_the_number_of_questions_even_when_nothing_matches(self):
# 两个相同向量对分别持有相反标签：a/b 都是 setup，c/d 都是 ethics。
        vectors = [[1, 0], [1, 0], [0, 1], [0, 1]]
# 按向量分组构造 4 条数据：同向的两条被标成不同标签，所以最近邻必然错。
        dataset = [{"id": str(n), "text": "t", "label": label} for n, label in enumerate(["setup", "ethics"] * 2)]
        score = tools.leave_one_out(vectors, dataset)
# 最近邻只能匹配到同向的样本组，但那个样本标签不同——全错；格式仍是 "0 of 4"。
        self.assertEqual(tools.format_score(score), "0 of 4")

# 边界：向量数量与问题数量不一致时，下标无法对应，必须抛 ValueError。
    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            tools.leave_one_out([[1, 0]], self.DATASET)

# 验证错题复盘：只列出标签不一致的 c 与 d，并附上本题原文与邻居原文。
    def test_review_errors_lists_only_wrong_rows_with_both_texts(self):
# 复用同一组向量，得到可预期的两条错题 c、d。
        vectors = [[1, 0], [0.9, 0.1], [0, 1], [0.2, 1]]
        score = tools.leave_one_out(vectors, self.DATASET)
# review_errors 返回带 text 与 neighbour_text 的错题列表。
        errors = tools.review_errors(score, self.DATASET)
# 只有 c、d 是错题，顺序与 rows 一致。
        self.assertEqual([error["id"] for error in errors], ["c", "d"])
# 第一条错题：c 的最近邻是 d，双方原文分别为 tc 与 td。
        self.assertEqual((errors[0]["text"], errors[0]["neighbour_text"]), ("tc", "td"))


# 覆盖句子对评分与报告文本格式：输入长度校验、表格列、空错题提示、ok/ERR 标记。
class ReportTextTests(unittest.TestCase):
# 边界：每个句子对需要两个向量；只给 1 个嵌入向量时应抛 ValueError（即使词袋向量数量正确）。
    def test_score_pairs_needs_two_vectors_per_pair(self):
# 1 个句子对 -> 两种方法都应各需 2 个向量；这里嵌入向量只传了 1 个。
        pairs = [{"id": "p01", "kind": "same_meaning", "a": "x", "b": "y"}]
        with self.assertRaises(ValueError):
            tools.score_pairs(pairs, [[1, 0]], [[1, 0], [1, 0]])

# 验证句子对表格：表头列名与数据行格式（id、kind 左对齐，相似度保留三位小数）。
    def test_pairs_table(self):
# 一对 a、b：词袋两向量相同（相似度 1），嵌入两向量正交（相似度 0）。
        pairs = [{"id": "p01", "kind": "same_meaning", "a": "x", "b": "y"}]
        rows = tools.score_pairs(pairs, [[1, 0], [0, 1]], [[1, 1], [1, 1]])
# 拆成行，检查表头与第一行数据。
        table = tools.format_pairs_table(rows).splitlines()
        self.assertEqual(table[0].split(), ["pair", "kind", "bag", "of", "words", "embedding"])
        self.assertEqual(table[1].split(), ["p01", "same_meaning", "1.000", "0.000"])

# 边界：没有错题时 format_errors 返回“没有需要复盘的题”的说明，而不是空串或报错。
    def test_format_errors_when_there_are_none(self):
        self.assertIn("no questions to review", tools.format_errors([], "bag of words"))

# 验证最近邻文本行尾标记：标签一致标 "ok "，不一致标 "ERR"。
    def test_neighbours_mark_errors(self):
# 手工构造两行：第一行 correct=True，第二行 correct=False。
        score = {"rows": [
            {"id": "q01", "label": "setup", "neighbour_id": "q02", "neighbour_label": "setup", "similarity": 0.5, "correct": True},
            {"id": "q02", "label": "setup", "neighbour_id": "q03", "neighbour_label": "ethics", "similarity": 0.25, "correct": False},
        ]}
# 行尾保持对齐空格："ok " 与 "ERR"。
        lines = tools.format_neighbours(score).splitlines()
        self.assertTrue(lines[0].endswith("ok "))
        self.assertTrue(lines[1].endswith("ERR"))


# 覆盖 SDK 张量解码：小端 float32 字节还原为浮点数，以及维度或字节数错误时的拒绝。
class DecodeTests(unittest.TestCase):
# 验证解码：struct.pack 生成 3 个小端 float32（0.5、-1.0、2.0），decode_float32 应还原成等值列表。
    def test_decodes_little_endian_float32(self):
# "<3f" 表示小端、3 个 4 字节浮点数；共 12 字节。
        data = struct.pack("<3f", 0.5, -1.0, 2.0)
        self.assertEqual(tools.decode_float32([3], data), [0.5, -1.0, 2.0])

# 边界：只接受一维且字节数精确匹配的张量；二维 shape、字节不足、空 shape 都应抛 ValueError。
    def test_rejects_wrong_rank_and_wrong_size(self):
# 二维 shape [2,2] 不是单个向量，错误消息应提到 "one-dimensional"。
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            tools.decode_float32([2, 2], bytes(16))
# shape [3] 需要 12 字节，只给 8 字节 → 应提示 "expected 12 bytes"。
        with self.assertRaisesRegex(ValueError, "expected 12 bytes"):
            tools.decode_float32([3], bytes(8))
# 空 shape 也不合法（至少应有一个元素）。
        with self.assertRaises(ValueError):
            tools.decode_float32([], b"")


# 覆盖随课程发布的数据文件：问题数与标签均衡、与 X2 副本一致、句子对结构与内容卫生、格式校验拒绝坏数据。
class DataFileTests(unittest.TestCase):
# 验证问题集：恰好 20 条，且 5 个标签各 4 条（均衡分布，便于按类别比较）。
    def test_questions_are_twenty_with_four_per_label(self):
# 通过 load_dataset 读取默认 JSON（同时经过 check_dataset 校验）。
        dataset = tools.load_dataset()
        self.assertEqual(len(dataset), 20)
# 每个合法标签都恰好出现 4 次。
        for label in tools.LABELS:
            self.assertEqual(sum(item["label"] == label for item in dataset), 4)

# 验证本实验的问题集与 X2-FoundryLocal 的副本逐字节一致（忽略 CRLF/LF 行尾差异），避免两处数据漂移。
    def test_questions_match_the_x2_copy_byte_for_byte(self):
# 原副本路径：同级 X2 实验目录。
        original = SIBLING / "support_questions.json"
# 若 X2 目录未检出，跳过本测试（只拉取 X4 也能跑）。
        if not original.exists():
            self.skipTest("the X2-FoundryLocal folder is not checked out")
# 两边都先把 CRLF 统一成 LF 再比较，以容忍 Windows 检出差异。
        mine = (LAB / "support_questions.json").read_bytes().replace(b"\r\n", b"\n")
# 断言字节完全相同（除行尾外）；README 的评分等说明也依赖这套问题集保持不变。
        self.assertEqual(mine, original.read_bytes().replace(b"\r\n", b"\n"))  # same text, whatever the line endings

# 验证句子对：恰好 8 对，同义与共享词两类各 4 对（均衡，避免只测一类）。
    def test_pairs_cover_both_kinds_equally(self):
        pairs = tools.load_pairs()
        self.assertEqual(len(pairs), 8)
        for kind in tools.PAIR_KINDS:
            self.assertEqual(sum(pair["kind"] == kind for pair in pairs), 4)

# 验证句子对文本不含 @ 或 http 链接，避免教学材料夹带邮箱或网址等不应出现的内容。
    def test_pairs_carry_no_links_or_addresses(self):
        for pair in tools.load_pairs():
            for side in ("a", "b"):
                self.assertNotIn("@", pair[side])
                self.assertNotIn("http", pair[side].lower())

# 验证 check_pairs 对 7 类坏输入的拒绝：非列表、空列表、缺字段、重复 id、未知 kind、空白文本、超长文本。
    def test_check_pairs_rejects_bad_shapes(self):
# 一条合法的句子对作为基准；下面的坏数据由它变形或另造而来。
        good = {"id": "p", "kind": "same_meaning", "a": "x", "b": "y"}
# 坏输入字典：键是子测试名称，值是应被拒绝的输入。
        bad = {
# 非列表（直接给字典）。
            "not a list": {"id": "p"},
# 空列表。
            "empty": [],
# 缺少 b 字段。
            "missing key": [{"id": "p", "kind": "same_meaning", "a": "x"}],
# 两条 id 相同的记录。
            "duplicate id": [good, dict(good)],
# kind 不在允许的两种关系内。
            "unknown kind": [{**good, "kind": "other"}],
# b 只有空格，去掉空白后为空。
            "blank text": [{**good, "b": " "}],
# a 比 MAX_PAIR_TEXT 多一个字符，超长。
            "too long": [{**good, "a": "x" * (tools.MAX_PAIR_TEXT + 1)}],
        }
# 遍历每个坏输入，用 subTest 让失败报告能指出是哪一个用例。
        for name, pairs in bad.items():
            with self.subTest(name=name):
# 都应抛 ValueError。
                with self.assertRaises(ValueError):
                    tools.check_pairs(pairs)


# 直接运行本文件时执行 unittest.main()；被 discover 发现时也会由框架调用。
if __name__ == "__main__":
    unittest.main()

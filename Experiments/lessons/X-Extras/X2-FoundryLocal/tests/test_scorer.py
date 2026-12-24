"""Offline tests for the X2-FoundryLocal helper. They need no model, no SDK and no network.

Run them from the lesson folder:

    python -m unittest discover -s tests -v
"""

# 导入说明：contextlib/io 捕获标准输出；sys 调整模块搜索路径；unittest 测试框架；Path 定位课程文件；
# SimpleNamespace 造假的目录/变体对象；mock 打补丁与假对象。全部离线，不导入 Foundry Local SDK。
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# LESSON 是本测试文件的上上级目录（X2-FoundryLocal）；把它加入 sys.path 后才能 import 被测模块。
LESSON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LESSON))

# 被测模块：导入它不应触发 Foundry Local SDK 导入，也不应联网或下载模型；末尾 PackagingTests 会验证这一点。
import foundry_local_labeller as fl  # noqa: E402

# 在导入 foundry_local_labeller 之后立刻记录 SDK 是否被间接导入（正常应为 False）；必须放在 import 之后采样才准确。
SDK_WAS_IMPORTED_BY_HELPER = "foundry_local_sdk" in sys.modules
# 仓库根目录：lessons/X-Extras/X2-FoundryLocal 往上三级；用于核对课程表与根 README、实际课程文件是否一致。
REPO_ROOT = LESSON.parents[2]  # lessons/X-Extras/X2-FoundryLocal -> repository root


# 测试辅助函数：构造“全对”的预测字典 {题目 id: 标准标签}。输入 dataset；输出 dict。
# 让多个评分测试从满分基线出发，只改动要验证的那一两项，断言更直观。
def perfect_answers(dataset):
    # 字典推导：每题用 id 作键、它自己的正确标签作值。
    return {item["id"]: item["label"] for item in dataset}


# 测试类：验证内置题库（support_questions.json 经 load_dataset 读入）的结构约定，以及 check_dataset 对坏结构的拒绝。
# 为什么重要：题库是评分的基准，题数、标签分布、id 顺序与问题文本的清洁性都不能漂移。
class DatasetTests(unittest.TestCase):
    # setUp 是 unittest 钩子：每个测试前重新从本地 JSON 加载题库，测试之间不共享可变状态。
    def setUp(self):
        self.dataset = fl.load_dataset()

    # 验证题库恰好 20 题，且五个标签各 4 题——分布均衡，避免“全猜一个标签”占便宜或某些标签没有样本。
    # 用 subTest 给每个标签一个独立子用例，失败时能看出是哪个标签数量不对。
    def test_twenty_questions_four_per_label(self):
        self.assertEqual(len(self.dataset), 20)
        # 逐个标签统计（for 循环在 subTest 之外；每次 with 是一个独立子用例）。
        for label in fl.LABELS:
            with self.subTest(label=label):
                # 该标签的题目数必须正好是 4。
                self.assertEqual(sum(item["label"] == label for item in self.dataset), 4)

    # 验证题目 id 按顺序是 q01…q20：评分以 id 为字典键，格式与顺序必须稳定，否则预测字典会对错题。
    def test_ids_are_q01_to_q20(self):
        # 列表推导生成期望的 q01..q20，并与题库实际顺序逐项比较。
        self.assertEqual([item["id"] for item in self.dataset], [f"q{n:02d}" for n in range(1, 21)])

    # 验证题目文本不含 @ 与 http：题库会作为提示词发给模型，不应夹带邮箱或网址（也避免模型顺着链接访问外部）。
    # subTest 标出具体哪一题违规。
    def test_questions_carry_no_links_or_addresses(self):
        # 逐题检查；assertNotIn 对 @ 和忽略大小写后的 http 断言不存在。
        for item in self.dataset:
            with self.subTest(id=item["id"]):
                self.assertNotIn("@", item["text"])
                self.assertNotIn("http", item["text"].lower())

    # 验证 check_dataset 会拒绝各种坏结构并抛 ValueError：非列表、空列表、缺键、重复 id、未知标签、空白 text。
    # bad_datasets 用字典给每种坏情况起名字，subTest 定位；每项都用 assertRaises(ValueError) 确认被拒绝而不是默默接受。
    def test_check_dataset_rejects_bad_shapes(self):
        # good 是一道合法题；下面各种坏输入都在它的基础上构造（**good 复制字段后再覆盖其中一个）。
        good = {"id": "a", "text": "A question?", "label": "setup"}
        # 六种坏情况：不是列表、空列表、缺 label 键、重复 id（两个相同 good）、未知标签 billing、纯空白 text。
        bad_datasets = {
            "not a list": {"id": "a"},
            "empty": [],
            "missing key": [{"id": "a", "text": "x"}],
            "duplicate id": [good, dict(good)],
            "unknown label": [{**good, "label": "billing"}],
            "blank text": [{**good, "text": "  "}],
        }
        # 逐种坏输入：subTest(name=...) 精确报告哪一项没被拒绝；assertRaises(ValueError) 断言抛出的是 ValueError。
        for name, dataset in bad_datasets.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    fl.check_dataset(dataset)


# 测试类：验证 normalise_answer 的“取第一段连续字母”规则——大小写、标点、加粗、多行、前缀、非字符串的边界。
class NormaliseTests(unittest.TestCase):
    # 用查表方式验证 12 组输入到期望输出的归一化结果。重点边界：
    # 首尾空白/句点/加粗星号/前缀 '-' 都被跳过或剥掉，只取第一段字母；'Label: setup' 得 'label' 而不是 setup
    # （聊天式回答不被宽容猜测，会记为 invalid）；'123'、空串、None、数字 5 都得到空串。
    def test_table(self):
        # cases 字典：键是原始回答，值是期望的归一化结果；None 与 5 是非字符串（返回空串），'OTHER' 末尾带换行。
        cases = {
            "setup": "setup",
            "  Setup. ": "setup",
            "**Notebook**": "notebook",
            "- ethics": "ethics",
            "OTHER\n": "other",
            "concept, because it asks how things work": "concept",
            "Label: setup": "label",
            "": "",
            "   ": "",
            "123": "",
            None: "",
            5: "",
        }
        # 逐组用 subTest(raw=...) 定位，断言 fl.normalise_answer(raw) 等于 expected。
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(fl.normalise_answer(raw), expected)


# 测试类：验证评分函数 score_labels、review_errors、format_score、format_confusion 的契约——满分、全猜一个标签、
# 无效回答、缺失 id、列表输入、归一化、混淆矩阵完整性与确定性、坏输入报错。评分是整课核心逻辑，必须确定且分母不变。
class ScoreTests(unittest.TestCase):
    # 每个测试前加载题库；评分测试都用真实的 20 道题与真实标签。
    def setUp(self):
        self.dataset = fl.load_dataset()

    # 验证全对预测：correct=20、total=20、invalid=0；混淆矩阵每个标签对角线上都是 4（该标签 4 题全部答对）。
    # 这是评分器的“单位”基线，后续测试都在此基础上制造错误。
    def test_perfect_score_and_diagonal_confusion(self):
        # perfect_answers 生成 {id: 正确标签} 字典。
        score = fl.score_labels(perfect_answers(self.dataset), self.dataset)
        # 三元组断言：正确数、总数、无效数。
        self.assertEqual((score["correct"], score["total"], score["invalid"]), (20, 20, 0))
        # 五标签逐一检查混淆矩阵的对角线为 4（每标签恰好 4 题）。
        for label in fl.LABELS:
            self.assertEqual(score["confusion"][label][label], 4)

    # 验证返回字典恰好只有四个键 {correct,total,invalid,confusion}，且 format_score 输出不含百分号、包含 '20 of 20'。
    # 约定“总是显示分母、不显示百分比”，防止显示层偷偷换口径。
    def test_result_has_exactly_the_contract_keys_and_no_percentage(self):
        # set(score) 精确比较，保证没有多余或缺失的键。
        score = fl.score_labels(perfect_answers(self.dataset), self.dataset)
        self.assertEqual(set(score), {"correct", "total", "invalid", "confusion"})
        self.assertNotIn("%", fl.format_score(score))
        self.assertIn("20 of 20", fl.format_score(score))

    # 验证“永远猜 setup”：只有期望为 setup 的 4 题答对，其余 16 题错；且期望 ethics 的 4 题全部被预测成 setup，
    # 即混淆矩阵 ethics 行 setup 列为 4——错误来源可追踪，而不是只给一个总分。
    def test_always_answering_one_label(self):
        # 对每题都返回 'setup' 的预测字典（每题一个 id）。
        score = fl.score_labels({item["id"]: "setup" for item in self.dataset}, self.dataset)
        self.assertEqual((score["correct"], score["total"], score["invalid"]), (4, 20, 0))
        self.assertEqual(score["confusion"]["ethics"]["setup"], 4)

    # 验证空串、不可用文本和 None 都算 invalid 但仍计入总数：把 q01/q02/q03 分别改成 ''、'I am not sure'（首字母 i 不是标签）、
    # None，则 correct=17、total=20、invalid=3；并检查 setup/notebook/concept 三行各有一个 invalid（与 q01/q02/q03 的期望标签对应）。
    def test_empty_and_unusable_answers_are_invalid_but_stay_in_the_total(self):
        # 在满分基线上制造三个坏回答；q01 期望 setup、q02 期望 notebook、q03 期望 concept（与下面三行断言对应）。
        answers = perfect_answers(self.dataset)
        answers["q01"] = ""
        answers["q02"] = "I am not sure"  # first word "i" is not a label
        answers["q03"] = None
        score = fl.score_labels(answers, self.dataset)
        # 总数仍为 20（invalid 不缩小分母）；三行各自 invalid 列为 1。
        self.assertEqual((score["correct"], score["total"], score["invalid"]), (17, 20, 3))
        self.assertEqual(score["confusion"]["setup"]["invalid"], 1)
        self.assertEqual(score["confusion"]["notebook"]["invalid"], 1)
        self.assertEqual(score["confusion"]["concept"]["invalid"], 1)

    # 验证预测字典缺少 q20 时：缺 id 当作 invalid 处理（不报错也不跳过），correct=19、total=20、invalid=1。
    # 这是“只拿到部分预测”时仍要诚实保留分母的边界。
    def test_missing_ids_are_invalid(self):
        # 从满分字典删掉 q20 再评分，断言 (19, 20, 1)。
        answers = perfect_answers(self.dataset)
        del answers["q20"]
        score = fl.score_labels(answers, self.dataset)
        self.assertEqual((score["correct"], score["total"], score["invalid"]), (19, 20, 1))

    # 验证列表形式的预测按数据集顺序一一对应（不依赖 id）：传入每题正确标签的列表，应该 20 题全对。
    def test_list_form_in_dataset_order(self):
        # 列表推导按 dataset 顺序取标准标签；断言 correct == 20。
        score = fl.score_labels([item["label"] for item in self.dataset], self.dataset)
        self.assertEqual(score["correct"], 20)

    # 验证归一化发生在评分器内部：' Setup. ' 仍算对 setup；'Label: notebook' 归一化成 label（不是标签）算 invalid。
    # 即调用方无需预先清洗，但聊天式回答不会被算对；correct=19、invalid=1。
    def test_normalising_happens_inside_the_scorer(self):
        # 在满分基线上改 q01 与 q02；q02 的期望是 notebook，但 'Label: notebook' 的第一段字母是 label。
        answers = perfect_answers(self.dataset)
        answers["q01"] = " Setup. "
        answers["q02"] = "Label: notebook"  # a chatty answer does not count
        score = fl.score_labels(answers, self.dataset)
        self.assertEqual((score["correct"], score["invalid"]), (19, 1))

    # 验证混淆矩阵结构完整：全部回答 'other' 时，每一行（每个期望标签）都含 {五标签 + invalid} 六列且行和为 4；
    # 任何格子都能查到、不丢题，行和等于该标签的题目总数。
    def test_every_confusion_row_sums_to_four_and_all_cells_exist(self):
        # 全部预测为 'other'，覆盖各列路径；逐行检查列集合与行和（每个标签正好 4 题）。
        score = fl.score_labels({item["id"]: "other" for item in self.dataset}, self.dataset)
        for label in fl.LABELS:
            row = score["confusion"][label]
            self.assertEqual(set(row), {*fl.LABELS, fl.INVALID})
            self.assertEqual(sum(row.values()), 4)

    # 验证确定性：同一组预测连续评分两次，返回的整个字典（含嵌套混淆矩阵）完全相等；
    # 评分不能受遍历顺序、随机数或外部状态影响。
    def test_deterministic(self):
        # 用全 'concept' 预测调用两次，assertEqual 比较完整结果。
        answers = {item["id"]: "concept" for item in self.dataset}
        self.assertEqual(fl.score_labels(answers, self.dataset), fl.score_labels(answers, self.dataset))

    # 验证评分器对坏输入明确报错：预测含未知 id q99 -> ValueError；列表长度与题数不符 -> ValueError；
    # 直接传字符串 -> TypeError；空题库 -> ValueError（check_dataset 拒绝）。错误类型与语义一一对应，调用方能区分数据问题与类型问题。
    def test_bad_inputs_raise(self):
        # 四个 assertRaises 分别覆盖 ValueError（未知 id、长度不符、空题库）与 TypeError（预测类型错误）。
        with self.assertRaises(ValueError):
            fl.score_labels({"q99": "setup"}, self.dataset)  # id that is not in the dataset
        with self.assertRaises(ValueError):
            fl.score_labels(["setup"], self.dataset)  # wrong number of answers
        with self.assertRaises(TypeError):
            fl.score_labels("setup", self.dataset)
        with self.assertRaises(ValueError):
            fl.score_labels({}, [])

    # 验证 review_errors 只列出答错的题并按数据集顺序：把 q04 改成 concept（期望 ethics）、q05 改成 'no idea'（无效），
    # 结果 id 只有 [q04, q05]；q04 的 predicted 是 concept，q05 的 predicted 是 invalid，且原始回答 'no idea' 被保留供人工复盘。
    def test_review_errors_lists_only_the_wrong_answers(self):
        # 在满分基线上改两道题；errors[0] 对应 q04，errors[1] 对应 q05，并检查原始回答保留。
        answers = perfect_answers(self.dataset)
        answers["q04"] = "concept"
        answers["q05"] = "no idea"
        errors = fl.review_errors(answers, self.dataset)
        self.assertEqual([error["id"] for error in errors], ["q04", "q05"])
        self.assertEqual(errors[0]["expected"], "ethics")
        self.assertEqual(errors[0]["predicted"], "concept")
        self.assertEqual(errors[1]["predicted"], fl.INVALID)
        self.assertEqual(errors[1]["raw"], "no idea")

    # 验证 format_confusion 的排版：表头 1 行 + 每个标签 1 行，共 1+5=6 行；第二行（第一行数据）以 setup 开头，顺序与 LABELS 一致。
    def test_confusion_table_has_a_row_per_label(self):
        # 用满分结果生成表格文本；splitlines 后断言行数与第一数据行的前缀。
        score = fl.score_labels(perfect_answers(self.dataset), self.dataset)
        lines = fl.format_confusion(score).splitlines()
        self.assertEqual(len(lines), 1 + len(fl.LABELS))
        self.assertTrue(lines[1].startswith("setup"))


# 测试类：验证本地只读查课工具 lookup_lesson 的命中、整词/复数匹配、长短语优先、精确标题、无结果与非法输入都返回 error 字典，
# 以及它不访问文件或网络（纯内存查表）。它是模型调用工具时真正在本地执行的逻辑。
class LookupTests(unittest.TestCase):
    # 验证 'perceptron' 精确返回 {'title': 'Perceptron', 'path': 'lessons/3-NeuralNetworks/03-Perceptron/README.md'}，
    # 且字典恰好只有 title 与 path 两个键（不多不少）。
    def test_hit_has_exactly_title_and_path(self):
        # 断言整个字典相等，同时锁定两个键和值。
        result = fl.lookup_lesson("perceptron")
        self.assertEqual(result, {"title": "Perceptron", "path": "lessons/3-NeuralNetworks/03-Perceptron/README.md"})

    # 验证整词匹配与复数：'CNNs' 命中 CNN 课（词尾 s 被允许），'how do GANs work?' 命中 GAN 课（问句中整词匹配成功、大小写不敏感）。
    def test_matches_whole_words_and_plurals(self):
        # 两个例子分别覆盖复数 s? 与问句中的整词匹配。
        self.assertEqual(fl.lookup_lesson("CNNs")["path"], "lessons/4-ComputerVision/07-ConvNets/README.md")
        self.assertEqual(fl.lookup_lesson("how do GANs work?")["path"], "lessons/4-ComputerVision/10-GANs/README.md")

    # 验证更长的短语得分更高：'multi-layered perceptron' 同时命中 'perceptron'（感知机课）与更长关键词
    # 'multi-layered perceptron'（多层感知机课），后者按字符长度得分更高而胜出。
    def test_longer_match_beats_shorter_match(self):
        # 断言路径是多层感知机课（04-OwnFramework）的 README。
        self.assertEqual(fl.lookup_lesson("multi-layered perceptron")["path"],
                         "lessons/3-NeuralNetworks/04-OwnFramework/README.md")

    # 验证课程表自洽：对 LESSONS 里每个 (title, path, keywords)，标题长度不超过 60（可直接当工具主题），
    # 且用标题原文查课返回的正好是它自己的 {title, path}。以后增删课程时这条测试会暴露冲突标题。
    def test_every_title_finds_its_own_lesson(self):
        # 逐条 subTest；先断言标题 <= 60，再断言 lookup_lesson(title) 精确等于该项。
        for title, path, _keywords in fl.LESSONS:
            with self.subTest(title=title):
                self.assertLessEqual(len(title), fl.MAX_TOPIC_LENGTH)
                self.assertEqual(fl.lookup_lesson(title), {"title": title, "path": path})

    # 验证完全无关的主题 'quantum cooking' 返回固定 error 字典，而不是抛异常或乱猜一门课。
    def test_no_match_is_an_error_result(self):
        self.assertEqual(fl.lookup_lesson("quantum cooking"), {"error": "no lesson found for that topic"})

    # 验证非法主题类型/取值（None、数字 5、列表、bytes、空串、纯空白、61 个字符）都不抛异常，只返回恰好含 error 一个键的字典。
    def test_bad_topics_are_error_results_not_exceptions(self):
        # 七种坏输入逐项 subTest；断言返回字典的键列表恰好是 ['error']。
        for topic in (None, 5, ["perceptron"], b"perceptron", "", "   ", "x" * 61):
            with self.subTest(topic=topic):
                self.assertEqual(list(fl.lookup_lesson(topic)), ["error"])

    # 验证长度边界：恰好 60 个字符的主题允许（'perceptron' 右补空格到 60，仍可匹配），61 个字符与空串被拒绝为 error。
    # 60 是包含边界，61 被拒；匹配前空白会被压缩，所以补齐的空格不影响结果。
    def test_length_limits(self):
        # ljust(60) 用空格补齐到 60 位；ljust(61) 超长；空串长度不足。
        self.assertIn("title", fl.lookup_lesson("perceptron".ljust(60)))  # 60 characters is allowed
        self.assertIn("error", fl.lookup_lesson("perceptron".ljust(61)))
        self.assertIn("error", fl.lookup_lesson(""))

    # 验证 lookup_lesson 既不读文件也不开网络 socket：用 mock.patch 让 builtins.open 和 socket.socket 一旦被调用就抛 AssertionError，
    # 然后查 'perceptron' 仍应命中 title。这锁定了“纯内存查表”的安全边界。
    def test_no_file_or_network_access(self):
        # 两个 patch 用 with 同时生效（反斜杠续行连接）；断言返回结果含 title，且期间没有触发 open/socket。
        with mock.patch("builtins.open", side_effect=AssertionError("file access")), \
                mock.patch("socket.socket", side_effect=AssertionError("network access")):
            self.assertIn("title", fl.lookup_lesson("perceptron"))


# 测试类：验证内置 LESSONS 课程表的数据完整性——标题与路径不重复、关键词全小写；
# 以及（在有仓库上下文时）表与根 README 中的课程链接、实际文件路径一致。
class LessonTableTests(unittest.TestCase):
    # 验证表内自洽：标题唯一、路径唯一（避免两个标题指向同一文件导致匹配歧义），每个关键词已经是小写
    # （匹配前查询文本会小写化，关键词若含大写就永远匹配不到）。
    def test_table_is_consistent(self):
        # 用集合长度判断标题/路径是否唯一；逐关键词断言 keyword == keyword.lower()。
        titles = [title for title, _path, _keywords in fl.LESSONS]
        paths = [path for _title, path, _keywords in fl.LESSONS]
        self.assertEqual(len(set(titles)), len(titles))
        self.assertEqual(len(set(paths)), len(paths))
        for _title, _path, keywords in fl.LESSONS:
            for keyword in keywords:
                self.assertEqual(keyword, keyword.lower())

    # 验证课程表与根 README 及实际文件同步：每个标题带 Markdown 链接语法 [标题] 出现在仓库根 README，
    # 且对应路径的文件真实存在。没有仓库上下文时用 skipUnless 跳过（单独拷贝文件夹时仍可跑其它测试）。
    @unittest.skipUnless((REPO_ROOT / "README.md").is_file(), "needs the course repository around this folder")
        # 读取根 README（UTF-8）；逐项 subTest 检查 [title] 与 (REPO_ROOT / path).is_file()。
    def test_table_matches_the_course_readme_and_the_files_exist(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for title, path, _keywords in fl.LESSONS:
            with self.subTest(title=title):
                self.assertIn(f"[{title}]", readme)
                self.assertTrue((REPO_ROOT / path).is_file(), path)


# 测试类：验证工具参数的解析与校验（parse_tool_arguments）、只对合法调用执行 lookup（run_tool_call）、
# 以及判断回答是否引用工具结果的 answer_uses_result。这三者是“模型生成的不可信参数”进入本地查课前的安全闸门。
class ToolArgumentTests(unittest.TestCase):
    # 验证合法参数：JSON 字符串和已解析 dict 两种形态都返回 {'topic': 'perceptron'}；恰好 60 个字符的 topic 也通过（上限包含 60）。
    def test_valid_arguments(self):
        # 三种输入：JSON 文本、dict、60 个 a 的 JSON 文本；断言都返回只含 topic 的字典。
        self.assertEqual(fl.parse_tool_arguments('{"topic": "perceptron"}'), {"topic": "perceptron"})
        self.assertEqual(fl.parse_tool_arguments({"topic": "perceptron"}), {"topic": "perceptron"})
        self.assertEqual(fl.parse_tool_arguments('{"topic": "' + "a" * 60 + '"}'), {"topic": "a" * 60})

    # 验证 14 种畸形参数全部被 parse_tool_arguments 拒绝并抛 ToolArgumentError：None、空串、非 JSON、JSON null/数组/空对象/纯字符串、
    # topic 为数字或 null 或空串或纯空白、多余字段、键名大小写不对（Topic）、61 字符超长。
    def test_malformed_arguments_are_rejected(self):
        # bad 列表覆盖“不是对象/无法解析/键集合不对/topic 类型或长度或空白不合法”各类边界；每种都断言抛 ToolArgumentError。
        bad = [
            None, "", "not json", "null", "[]", "{}", '"perceptron"',
            '{"topic": 5}', '{"topic": null}', '{"topic": ""}', '{"topic": "   "}',
            '{"topic": "x", "extra": 1}', '{"Topic": "x"}', '{"topic": "' + "a" * 61 + '"}',
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(fl.ToolArgumentError):
                    fl.parse_tool_arguments(raw)

    # 验证 run_tool_call 只在工具名与参数都合法时才调用 lookup_lesson：合法调用恰好执行一次并传入解析后的 topic；
    # 对 7 种坏调用（坏 JSON、空对象、数字 topic、多余字段、超长、未知工具名、None 名字），lookup_lesson 的 mock 一次都不能被调用，
    # 且返回字典恰好只含 error 键。
    def test_the_lookup_runs_only_for_valid_calls(self):
        # sentinel 是假的 lookup 返回值；用 mock.patch.object 替换 fl.lookup_lesson 并断言调用参数为 'perceptron'。
        sentinel = {"title": "T", "path": "lessons/p/README.md"}
        with mock.patch.object(fl, "lookup_lesson", return_value=sentinel) as lookup:
            self.assertEqual(fl.run_tool_call("lookup_lesson", '{"topic": "perceptron"}'), sentinel)
            lookup.assert_called_once_with("perceptron")
        # 七种坏调用列表；注意未知工具名 delete_everything 与 None 名字也在内（名字检查先于参数检查）。
        bad_calls = [
            ("lookup_lesson", "not json"),
            ("lookup_lesson", "{}"),
            ("lookup_lesson", '{"topic": 5}'),
            ("lookup_lesson", '{"topic": "x", "extra": true}'),
            ("lookup_lesson", '{"topic": "' + "a" * 61 + '"}'),
            ("delete_everything", '{"topic": "perceptron"}'),
            (None, '{"topic": "perceptron"}'),
        ]
        # 每种坏调用都新建一个 lookup mock，调用 run_tool_call 后断言 lookup 未被调用（assert_not_called）且返回字典只有 error 键。
        for name, raw in bad_calls:
            with self.subTest(name=name, raw=raw):
                with mock.patch.object(fl, "lookup_lesson") as lookup:
                    result = fl.run_tool_call(name, raw)
                    lookup.assert_not_called()
                self.assertEqual(list(result), ["error"])

    # 验证 answer_uses_result 的判定：完整路径或目录名（03-Perceptron）出现在回答里都算用了工具（大小写不敏感）；
    # 拒答文本不算；结果只有 error 时不算；text 为 None 不算。它也接受“文件夹名”这种本地小模型常见的简写。
    def test_answer_uses_result(self):
        # result 是真实的 perceptron 查课结果；五条断言分别覆盖完整路径、大小写不敏感目录名、无关回答、error 结果、None 文本。
        result = fl.lookup_lesson("perceptron")
        self.assertTrue(fl.answer_uses_result("Look in lessons/3-NeuralNetworks/03-Perceptron.", result))
        self.assertTrue(fl.answer_uses_result("Open 03-PERCEPTRON first.", result))
        self.assertFalse(fl.answer_uses_result("I'm sorry, but I can't assist with that request.", result))
        self.assertFalse(fl.answer_uses_result("03-Perceptron", {"error": "no lesson found for that topic"}))
        self.assertFalse(fl.answer_uses_result(None, result))


# 测试辅助工厂：用 SimpleNamespace 造一个假的模型变体，字段形状模仿 SDK 的 variant（id、info.runtime.device_type.value、
# file_size_mb、license、publisher、task、is_cached、is_loaded、supports_tool_calling、load/unload 两个 Mock）。
# 输入各字段的覆盖值；输出可传给 choose_variant/admission_problems/适配器的假对象，不需要 SDK 或真实模型。
def variant(variant_id, device="CPU", size=500, licence="apache-2.0", cached=False, task="chat-completion"):
    # runtime 的 device_type 用带 .value 的 SimpleNamespace 模拟枚举；info 含大小/许可证/发布方/任务；
    # load/unload 是 mock.Mock，便于断言是否被调用。
    runtime = SimpleNamespace(device_type=SimpleNamespace(value=device), execution_provider="TestProvider")
    info = SimpleNamespace(runtime=runtime, file_size_mb=size, license=licence, publisher="Test", task=task)
    return SimpleNamespace(id=variant_id, info=info, is_cached=cached, is_loaded=False, supports_tool_calling=True,
                           load=mock.Mock(), unload=mock.Mock())


# 测试类：验证模型变体选择与准入规则——只选 CPU、已下载优先、最小者优先（并列按 id）、许可证与任务白名单、Python 版本范围。
# 这些规则决定本课会加载哪个本地模型、哪些模型会被明确拒绝。
class VariantChoiceTests(unittest.TestCase):
    # 验证只有 GPU 变体时 choose_variant 返回 None（不会退而求其次去用 GPU 变体）。
    def test_only_cpu_variants_are_chosen(self):
        # 目录条目只含 GPU 变体；断言返回 None。
        entry = SimpleNamespace(variants=[variant("gpu:1", device="GPU", size=100)])
        self.assertIsNone(fl.choose_variant(entry))

    # 验证已下载的变体优先于更小的未下载变体：cached:1（900MB、已缓存）胜过 small:1（100MB、未缓存），避免无谓重新下载。
    def test_a_downloaded_variant_beats_a_smaller_one(self):
        # 构造两个变体；断言选中的 id 是 cached:1。
        entry = SimpleNamespace(variants=[variant("small:1", size=100), variant("cached:1", size=900, cached=True)])
        self.assertEqual(fl.choose_variant(entry).id, "cached:1")

    # 验证都没下载时选体积最小的，体积相同时按 id 字典序：{b:1 300, a:1 300, c:1 200} 选 c:1；{b:1 300, a:1 300} 选 a:1。
    def test_smallest_then_id_when_nothing_is_downloaded(self):
        # 两段断言分别覆盖“大小不同”和“大小相同用 id 打破平局”。
        entry = SimpleNamespace(variants=[variant("b:1", size=300), variant("a:1", size=300), variant("c:1", size=200)])
        self.assertEqual(fl.choose_variant(entry).id, "c:1")
        entry = SimpleNamespace(variants=[variant("b:1", size=300), variant("a:1", size=300)])
        self.assertEqual(fl.choose_variant(entry).id, "a:1")

    # 验证许可证白名单与归一化：apache-2.0、MIT、' Apache-2.0 '（大小写与首尾空白）都允许；
    # proprietary、空串、None 三种不允许，各产生 1 条问题。
    def test_licence_check(self):
        # 允许循环用 subTest；不允许循环断言问题条数恰为 1（只有许可证一项不合格，任务默认 chat-completion 合法）。
        for licence in ("apache-2.0", "MIT", " Apache-2.0 "):
            with self.subTest(licence=licence):
                self.assertEqual(fl.admission_problems(variant("v:1", licence=licence)), [])
        for licence in ("proprietary", "", None):
            with self.subTest(licence=licence):
                self.assertEqual(len(fl.admission_problems(variant("v:1", licence=licence))), 1)

    # 验证任务白名单：chat-completion 与 coding 允许；语音识别、embeddings、vision-language-chat、None 都拒绝
    # （各产生 1 条问题，许可证默认合法）。
    def test_only_text_chat_tasks_are_allowed(self):
        # 允许两种、拒绝四种；None 代表元数据缺失，也拒绝。
        for task in ("chat-completion", "coding"):
            with self.subTest(task=task):
                self.assertEqual(fl.admission_problems(variant("v:1", task=task)), [])
        for task in ("automatic-speech-recognition", "embeddings", "vision-language-chat", None):
            with self.subTest(task=task):
                self.assertEqual(len(fl.admission_problems(variant("v:1", task=task))), 1)

    # 验证 Python 版本守卫的边界：3.11.0、3.13.14、3.14.2 通过（区间左端、内部、接近上界）；
    # 3.10.9、3.15.0、4.0.0 返回含 'not supported' 的提示（左端以下、右端开区间、更高主版本）。
    def test_python_version_guard(self):
        # 通过版本断言 python_problem 返回 None；不支持版本断言错误消息含 not supported。
        for version in ((3, 11, 0), (3, 13, 14), (3, 14, 2)):
            with self.subTest(version=version):
                self.assertIsNone(fl.python_problem(version))
        for version in ((3, 10, 9), (3, 15, 0), (4, 0, 0)):
            with self.subTest(version=version):
                self.assertIn("not supported", fl.python_problem(version))


# 测试类：在不导入 SDK、不加载模型的条件下，用假的目录对象验证 FoundryLocalModel 的决策逻辑——
# 别名缺失/无 CPU 变体/许可证不合规都抛 ModelUnavailable，start 返回说明，--list 过滤排序，
# load 拒绝未下载、允许已下载，close 幂等，工具调用不支持时跳过。覆盖“跳过而不是崩溃”的安全边界。
class AdapterDecisionTests(unittest.TestCase):
    """What FoundryLocalModel decides, tested with fake catalogue objects (no SDK, no model)."""

    # 测试辅助方法：构造 FoundryLocalModel 并绕过真实 SDK——把 _start_sdk 换成 lambda，直接注入含 catalog 的假管理器
    # （list_models / get_model / close Mock）。输入假条目列表 entries 与别名 alias；输出 (adapter, manager)。
    # 这样 start()/list_cpu_models()/close() 都能离线测试，不导入 foundry_local_sdk、不访问目录服务。
    def make_adapter(self, entries, alias="wanted"):
        # adapter 用别名构造；manager.catalog.list_models 返回 entries，get_model 按 alias 查找；
        # monkeypatch 的 _start_sdk 只赋 _manager（start 只用目录，不用 _sdk）。
        adapter = fl.FoundryLocalModel(alias)
        manager = SimpleNamespace(
            catalog=SimpleNamespace(
                list_models=lambda: entries,
                get_model=lambda name: next((entry for entry in entries if entry.alias == name), None),
            ),
            close=mock.Mock(),
        )
        adapter._start_sdk = lambda: setattr(adapter, "_manager", manager)
        return adapter, manager

    # 验证别名不在目录（只有 other）时 start() 抛 ModelUnavailable，消息含 'not in the live catalogue'（清晰的跳过提示，而非 AttributeError）。
    def test_a_missing_alias_is_a_clear_skip(self):
        # 目录条目 alias='other'；assertRaisesRegex 同时检查异常类型与消息关键字。
        adapter, _manager = self.make_adapter([SimpleNamespace(alias="other", variants=[variant("o:1")])])
        with self.assertRaisesRegex(fl.ModelUnavailable, "not in the live catalogue"):
            adapter.start()

    # 验证别名存在但只有 GPU 变体时抛 ModelUnavailable，消息含 'no CPU variant'，不会悄悄用 GPU。
    def test_an_alias_without_a_cpu_variant_is_a_skip(self):
        # wanted 只有 gpu 变体；断言异常类型与消息关键字。
        adapter, _manager = self.make_adapter([SimpleNamespace(alias="wanted", variants=[variant("w:1", device="GPU")])])
        with self.assertRaisesRegex(fl.ModelUnavailable, "no CPU variant"):
            adapter.start()

    # 验证找得到合规 CPU 变体但许可证是 proprietary 时 start() 拒绝并抛 ModelUnavailable，消息含 'not allowed'（由 admission_problems 汇总原因）。
    def test_a_model_with_a_disallowed_licence_is_refused(self):
        # 变体设备 CPU、默认任务合法，只有许可证不合规；断言 not allowed。
        adapter, _manager = self.make_adapter(
            [SimpleNamespace(alias="wanted", variants=[variant("w:1", licence="proprietary")])])
        with self.assertRaisesRegex(fl.ModelUnavailable, "not allowed"):
            adapter.start()

    # 验证 start() 选中最小 CPU 变体（w-small:1 300MB 胜 w-big:1 900MB）并返回完整说明字典：
    # alias=wanted、variant=w-small:1、size_mb=300、cached=False、device=CPU、licence=apache-2.0、task=chat-completion。
    def test_start_describes_the_chosen_variant(self):
        # 两个变体只有大小不同；两行断言分别检查选择结果与元数据字段。
        entry = SimpleNamespace(alias="wanted", variants=[variant("w-big:1", size=900), variant("w-small:1", size=300)])
        adapter, _manager = self.make_adapter([entry])
        card = adapter.start()
        self.assertEqual((card["alias"], card["variant"], card["size_mb"], card["cached"]), ("wanted", "w-small:1", 300, False))
        self.assertEqual((card["device"], card["licence"], card["task"]), ("CPU", "apache-2.0", "chat-completion"))

    # 验证 list_cpu_models 的过滤与排序：只保留许可证/任务合规且有 CPU 变体的模型（big、small），
    # 隐藏语音模型（任务不允许）、纯 GPU 模型（无 CPU 变体）、专有许可证模型；结果按大小升序为 ['small', 'big']（300 < 900）。
    def test_the_list_is_smallest_first_and_hides_models_that_cannot_chat(self):
        # 五个目录条目覆盖入选与三种被隐藏原因；断言别名顺序恰为 ['small', 'big']。
        entries = [
            SimpleNamespace(alias="big", variants=[variant("big:1", size=900)]),
            SimpleNamespace(alias="speech", variants=[variant("speech:1", size=50, task="automatic-speech-recognition")]),
            SimpleNamespace(alias="gpu-only", variants=[variant("gpu:1", device="GPU", size=60)]),
            SimpleNamespace(alias="closed", variants=[variant("closed:1", size=70, licence="proprietary")]),
            SimpleNamespace(alias="small", variants=[variant("small:1", size=300)]),
        ]
        adapter, _manager = self.make_adapter(entries)
        self.assertEqual([row["alias"] for row in adapter.list_cpu_models()], ["small", "big"])

    # 验证 load() 对未下载变体抛 ModelUnavailable（消息含 'not downloaded'），且变体的 load() 一次也没被调用——未经同意绝不下载/加载。
    def test_load_refuses_when_the_model_is_not_downloaded(self):
        # 手动把 _variant 设为未缓存变体；assertRaisesRegex 检查异常；chosen.load.assert_not_called() 确认无副作用。
        chosen = variant("w:1", cached=False)
        adapter, _manager = self.make_adapter([])
        adapter._variant = chosen
        with self.assertRaisesRegex(fl.ModelUnavailable, "not downloaded"):
            adapter.load()
        chosen.load.assert_not_called()

    # 验证已下载（cached=True）变体时 load() 正常调用变体的 load() 恰好一次，没有异常。
    def test_load_runs_for_a_downloaded_model(self):
        # 设置 cached=True 的 _variant；调用 adapter.load()；assert_called_once_with() 确认只调用一次且无参数。
        chosen = variant("w:1", cached=True)
        adapter, _manager = self.make_adapter([])
        adapter._variant = chosen
        adapter.load()
        chosen.load.assert_called_once_with()

    # 验证 close() 的幂等性：已加载变体卸载一次、管理器关闭一次；连续调用两次 close() 不会重复卸载或关闭（句柄已置 None）。
    def test_close_unloads_once_and_is_safe_to_repeat(self):
        # chosen.is_loaded=True 模拟已加载；adapter._variant/_manager 手动注入；两次 close 后 unload 与 manager.close 都只调用一次。
        chosen = variant("w:1", cached=True)
        chosen.is_loaded = True
        adapter, manager = self.make_adapter([])
        adapter._variant, adapter._manager = chosen, manager
        adapter.close()
        adapter.close()
        chosen.unload.assert_called_once_with()
        manager.close.assert_called_once_with()

    # 验证 supports_tool_calling=False 时 ask_with_tool 抛 ModelUnavailable，消息含 'tool calling'；工具演示被跳过而不是带着不支持的模型硬跑失败。
    def test_a_model_that_cannot_call_tools_is_a_skip_for_the_tool_demo(self):
        # 把缓存变体的 supports_tool_calling 设为 False；断言异常类型与消息关键字。
        chosen = variant("w:1", cached=True)
        chosen.supports_tool_calling = False
        adapter, _manager = self.make_adapter([])
        adapter._variant = chosen
        with self.assertRaisesRegex(fl.ModelUnavailable, "tool calling"):
            adapter.ask_with_tool("Which lesson covers the perceptron?")


# 测试替身：完全实现 run_lesson 需要的模型接口（start/is_cached/download/load/complete/ask_with_tool），不依赖 SDK、
# 不加载真实模型、不联网。记录调用（calls）、下载次数（downloads）、加载次数（loads），并可通过构造参数控制回答、
# 是否已缓存、工具往返结果，用来验证同意门槛、评分流程与工具演示分支。
class FakeModel:
    """Stands in for FoundryLocalModel: it needs no SDK and no model."""

    # 输入 answer（默认 'setup'，让每题都答同一个标签）、cached（是否已缓存，默认 True）、tool_outcome（ask_with_tool 的返回值，默认 None）；
    # 初始化调用/下载/加载计数器。
    def __init__(self, answer="setup", cached=True, tool_outcome=None):
        # calls 记录每次 complete 收到的参数；downloads/loads 统计副作用次数；tool_outcome 原样返回给 run_lesson。
        self.answer = answer
        self.cached = cached
        self.calls = []
        self.downloads = 0
        self.loads = 0
        self.tool_outcome = tool_outcome

    # 返回固定模型卡片（含 123 MB、apache-2.0、CPU、cached 状态等），模拟 FoundryLocalModel.start() 的返回结构，
    # 供 run_lesson 打印与记录；不访问网络。
    def start(self):
        # 返回的字典键与真实 _describe 一致；cached 字段直接反映构造参数。
        return {"alias": "fake-model", "variant": "fake-model-cpu:1", "task": "chat-completion", "device": "CPU",
                "execution_provider": "Fake", "size_mb": 123, "licence": "apache-2.0", "publisher": "Test",
                "cached": self.cached, "supports_tool_calling": True}

    # 属性：cached 为真或已调用过 download 时返回 True；这样 run_lesson 在同意下载并调用 download 后再检查缓存状态，会看到“已缓存”。
    @property
    def is_cached(self):
        # 逻辑或：下载过一次就视为已缓存（模拟下载完成）。
        return self.cached or self.downloads > 0

    # 记录一次下载（downloads += 1）；忽略进度回调参数（真实实现会传给 SDK）。测试里只关心“下载发生了几次”。
    def download(self, progress=None):
        self.downloads += 1

    # 记录一次加载（loads += 1）；不真正加载模型，供测试断言“未同意不下载/不加载”。
    def load(self):
        self.loads += 1

    # 记录 (system, user, max_output_tokens) 三元组到 calls；返回固定 Completion：文本为 self.answer、0.5 秒、
    # 10 prompt + 2 completion tokens、finish_reason='stop'。用于验证标注循环每题调用一次、系统提示词与消息模板正确，以及评分结果。
    def complete(self, system, user, max_output_tokens=16):
        self.calls.append((system, user, max_output_tokens))
        return fl.Completion(text=self.answer, seconds=0.5, prompt_tokens=10, completion_tokens=2, finish_reason="stop")

    # 直接返回构造时给的 tool_outcome（可能为 None、不完整或完整往返结果），模拟工具演示的三种返回，供 run_lesson 判定成功/跳过/失败。
    def ask_with_tool(self, question, max_output_tokens=200):
        return self.tool_outcome


# 测试辅助函数：以“程序内调用”的方式运行 run_lesson——用 fl.build_parser().parse_args 构造参数，捕获标准输出，
# 并打补丁 sdk_version 返回 'test'（避免读真实包元数据），返回 (退出码, 标准输出文本)。不启动真实 SDK/模型。
def run_cli(model, *argv):
    # io.StringIO 收集输出；redirect_stdout 重定向；mock.patch.object(fl, 'sdk_version', return_value='test') 固定版本字符串；
    # 返回 run_lesson 的退出码与捕获到的输出。
    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch.object(fl, "sdk_version", return_value="test"):
        code = fl.run_lesson(model, fl.build_parser().parse_args(["--alias", "fake-model", *argv]))
    return code, out.getvalue()


# 测试类：用 FakeModel 验证标注循环与调用汇总：每题一次新调用、系统提示词与消息模板、max_output_tokens=16、全答 setup 得 4 分；
# 汇总里 token 只在每次调用都上报时求和，延迟统计含中位数/最大值，空列表不报错。
class LabellingLoopTests(unittest.TestCase):
    # 验证 label_questions 对 20 题各调用一次（20 次 complete），第一次的 system 是内置 SYSTEM_PROMPT、user 消息包含第一题文本、
    # max_output_tokens=16；FakeModel 全答 'setup' 时评分正确数为 4（每个标签 4 题）。
    def test_one_fresh_call_per_question_with_the_system_prompt(self):
        # calls 元组依次是 (system, user, max_output_tokens)；calls[0][0] 检查系统提示词，calls[0][1] 检查题目已嵌入用户消息，
        # calls[0][2] 检查默认上限 16；最后用 score_labels 验证 4 分。
        dataset = fl.load_dataset()
        model = FakeModel("setup")
        run = fl.label_questions(model, dataset)
        self.assertEqual(len(model.calls), 20)
        self.assertEqual(model.calls[0][0], fl.SYSTEM_PROMPT)
        self.assertIn(dataset[0]["text"], model.calls[0][1])
        self.assertEqual(model.calls[0][2], 16)
        self.assertEqual(fl.score_labels(run["answers"], dataset)["correct"], 4)

    # 验证 summarise_calls：两次调用 1.0s/3.0s => total 4.0、median 2.0、max 3.0；token 10+12=22、2+3=5；
    # 把第二次的 prompt_tokens 改成 None 后总和必须变 None（缺一次就不冒充完整总量）；空列表 calls 为 0。
    def test_summary_reports_tokens_only_when_every_call_has_them(self):
        # 四个断言分别检查延迟统计、完整 token 求和、部分缺失时返回 None、空列表条目数。
        calls = [{"seconds": 1.0, "prompt_tokens": 10, "completion_tokens": 2},
                 {"seconds": 3.0, "prompt_tokens": 12, "completion_tokens": 3}]
        summary = fl.summarise_calls(calls)
        self.assertEqual((summary["total_seconds"], summary["median_seconds"], summary["max_seconds"]), (4.0, 2.0, 3.0))
        self.assertEqual((summary["prompt_tokens"], summary["completion_tokens"]), (22, 5))
        calls[1]["prompt_tokens"] = None
        self.assertIsNone(fl.summarise_calls(calls)["prompt_tokens"])
        self.assertEqual(fl.summarise_calls([])["calls"], 0)


# 测试类：验证 run_lesson 的下载同意边界、--limit 分母、下载前事实（不泄露路径）、进度节流、自定义/空提示词文件，
# 以及工具往返的成功/失败判定。全部通过 FakeModel 与 run_cli 离线完成，不下载、不调用真实模型。
class ConsentTests(unittest.TestCase):
    # 验证未缓存模型且没给 --consent-download：run_lesson 返回 EXIT_SKIPPED(2)，downloads/loads/calls 均为 0（未下载、未加载、未推理），
    # 输出含 'Nothing has been downloaded' 与模型大小 '123 MB'。这是“绝不擅自下载”的核心边界。
    def test_no_download_without_consent(self):
        # FakeModel(cached=False)；检查退出码、三个副作用计数，以及同意提示文案与大小信息。
        model = FakeModel(cached=False)
        code, output = run_cli(model)
        self.assertEqual(code, fl.EXIT_SKIPPED)
        self.assertEqual((model.downloads, model.loads, model.calls), (0, 0, []))
        self.assertIn("Nothing has been downloaded", output)
        self.assertIn("123 MB", output)

    # 验证给出 --consent-download 且未缓存时：下载恰好 1 次、加载恰好 1 次（下载后进入加载阶段）；配合 --skip-tool 避免工具演示干扰。
    # 注意 FakeModel 的 is_cached 在下载后变 True。
    def test_download_happens_once_and_only_with_consent(self):
        # tool_outcome 给一个空结构（--skip-tool 下不会被用到）；断言 (downloads, loads) == (1, 1)。
        model = FakeModel(cached=False, tool_outcome={"tool_call": None, "tool_result": None, "final_text": "", "steps": []})
        run_cli(model, "--consent-download", "--skip-tool")
        self.assertEqual((model.downloads, model.loads), (1, 1))

    # 验证已缓存模型（cached=True）不需要 --consent-download：不下载（0 次），只加载 1 次，流程成功返回 EXIT_OK，
    # 输出含 'Score: 4 of 20 correct'（全答 setup 的得分）。
    def test_a_downloaded_model_needs_no_consent(self):
        # 断言退出码 0、downloads=0 / loads=1，以及评分文案。
        model = FakeModel(cached=True)
        code, output = run_cli(model, "--skip-tool")
        self.assertEqual(code, fl.EXIT_OK)
        self.assertEqual((model.downloads, model.loads), (0, 1))
        self.assertIn("Score: 4 of 20 correct", output)

    # 验证 --limit 5 只取前 5 题，评分分母随之变成 5（输出含 'of 5 correct'），而不是仍按 20 题作分母。
    def test_limit_changes_the_denominator(self):
        # 传入 --skip-tool --limit 5；断言输出中的分母文案；FakeModel 全答 setup 时正确数由前 5 题标签决定（这里只查分母）。
        model = FakeModel("setup")
        _code, output = run_cli(model, "--skip-tool", "--limit", "5")
        self.assertIn("of 5 correct", output)

    # 验证 download_facts 展示大小与许可证，但绝不泄露缓存目录的实际路径：传入 C:\Users\someone\models 时输出含
    # 'the cache folder you chose' 而不含 'someone'；cache_dir=None 时提示 SDK 默认缓存目录。
    def test_download_facts_show_size_and_licence_but_never_the_folder_path(self):
        # 用 FakeModel().start() 得到卡片；两段断言分别验证隐私处理与默认目录文案。
        card = FakeModel().start()
        facts = fl.download_facts(card, r"C:\Users\someone\models")
        self.assertIn("123 MB", facts)
        self.assertIn("apache-2.0", facts)
        self.assertIn("the cache folder you chose", facts)
        self.assertNotIn("someone", facts)
        self.assertIn("default model cache folder", fl.download_facts(card, None))

    # 验证 progress_printer 的节流：依次报告 0、3、9.9、10、12、55、100 时只打印 0%、10%、55%、100% 四行（同一 10% 档内不重复打印）。
    def test_progress_is_printed_once_per_ten_percent(self):
        # 捕获标准输出；循环调用 show(percent)；断言打印行列表恰好是这四行对应档位。
        out = io.StringIO()
        show = fl.progress_printer()
        with contextlib.redirect_stdout(out):
            for percent in (0, 3, 9.9, 10, 12, 55, 100):
                show(percent)
        self.assertEqual(out.getvalue().splitlines(),
                         ["  downloaded 0%", "  downloaded 10%", "  downloaded 55%", "  downloaded 100%"])

    # 验证 --system-prompt-file 生效：把 Path.read_text patch 成返回带首尾空白的 '  My own prompt.（换行）'，
    # 标注调用的 system 消息应全部是去掉空白的 'My own prompt.'；calls[1:] 排除第 0 次普通聊天（它没有 system 消息）。
    def test_a_prompt_file_replaces_the_built_in_prompt(self):
        # patch fl.Path.read_text（避免真实读文件）；--limit 2 减少调用；检查 {call[0] for call in model.calls[1:]} 恰为 {'My own prompt.'}。
        model = FakeModel("setup")
        with mock.patch.object(fl.Path, "read_text", return_value="  My own prompt.\n"):
            run_cli(model, "--skip-tool", "--limit", "2", "--system-prompt-file", "my_prompt.txt")
        self.assertEqual({call[0] for call in model.calls[1:]}, {"My own prompt."})  # call 0 is the chat completion

    # 验证提示词文件为空（只有空白）时 run_lesson 在模型启动前就抛 ValueError（load_system_prompt 校验），FakeModel 的 calls 仍为空——不会发出任何标注请求。
    def test_an_empty_prompt_file_is_rejected_before_the_model_starts(self):
        # patch Path.read_text 返回两个空格加换行；assertRaises(ValueError) 包住 run_cli；最后断言 model.calls == []。
        model = FakeModel("setup")
        with mock.patch.object(fl.Path, "read_text", return_value="  \n"):
            with self.assertRaises(ValueError):
                run_cli(model, "--skip-tool", "--system-prompt-file", "empty.txt")
        self.assertEqual(model.calls, [])

    # 验证工具往返没有产生工具调用（tool_call=None、final_text 为空）时 run_lesson 返回 EXIT_FAILED(1)，输出含 'did not complete'；
    # 说明“演示必须真的完成”而不是只看不报错。
    def test_a_tool_round_trip_without_a_call_is_a_failure(self):
        # outcome 是空的工具往返结构；断言退出码 1 与失败提示。
        outcome = {"tool_call": None, "tool_result": None, "final_text": "", "steps": []}
        code, output = run_cli(FakeModel(tool_outcome=outcome))
        self.assertEqual(code, fl.EXIT_FAILED)
        self.assertIn("did not complete", output)

    # 验证完整工具往返：调用 lookup_lesson 得到真实 perceptron 结果、最终文本 'See 03-Perceptron.' 提到了目录名，
    # 因此 answer_uses_result 为 True，run_lesson 返回 EXIT_OK 并输出 'mentions the lesson folder or path from the tool result: True'。
    def test_a_complete_tool_round_trip(self):
        # 用真实的 fl.lookup_lesson('perceptron') 结果和手写的 outcome 构造 FakeModel；断言退出码 0 与 used 行。
        result = fl.lookup_lesson("perceptron")
        outcome = {"tool_call": {"name": "lookup_lesson", "arguments": '{"topic": "perceptron"}'}, "tool_result": result,
                   "final_text": "See 03-Perceptron.", "steps": [{"step": "tool_call", "seconds": 1.0,
                                                                   "prompt_tokens": 5, "completion_tokens": 3}]}
        code, output = run_cli(FakeModel(tool_outcome=outcome))
        self.assertEqual(code, fl.EXIT_OK)
        self.assertIn("mentions the lesson folder or path from the tool result: True", output)


# 测试类：验证 main() 的命令行参数校验：没给 --alias 且没 --list 时 argparse 报错退出（SystemExit code=2）；
# --limit 0 这类非正数也被拒绝。测试把 stderr 重定向掉，避免噪声。
class CommandLineTests(unittest.TestCase):
    # 验证空参数列表 fl.main([]) 触发 SystemExit 且退出码为 2：既没 --list 也没 --alias 时 parser.error 拒绝启动。
    def test_alias_is_required_unless_listing(self):
        # 重定向 stderr；assertRaises(SystemExit) 捕获退出；assertEqual(stop.exception.code, 2)。
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            fl.main([])
        self.assertEqual(stop.exception.code, 2)

    # 验证 --limit 0 被 parser.error 拒绝（SystemExit，退出码 2）；模型不会被创建或启动。
    def test_limit_must_be_positive(self):
        # 只断言抛出 SystemExit；stderr 同样重定向。
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            fl.main(["--alias", "x", "--limit", "0"])


# 测试类：验证打包与延迟导入边界——requirements.txt 精确固定 SDK 版本及 Python 条件；
# 导入本模块不会连带导入 foundry_local_sdk（保证离线测试与未安装 SDK 的机器都能用）。
class PackagingTests(unittest.TestCase):
    # 验证 requirements.txt 只有一行且精确为 'foundry-local-sdk==2.4.1; python_version < "3.15"'：
    # 固定版本保证行为可复现，环境标记与 SUPPORTED_PYTHON 的上界呼应。
    def test_requirements_pin_exactly_the_sdk(self):
        # 读取 requirements.txt 并按行拆分；assertEqual 与期望的单行列表完全比较。
        lines = (LESSON / "requirements.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, ['foundry-local-sdk==2.4.1; python_version < "3.15"'])

    # 验证导入被测模块后 foundry_local_sdk 不在 sys.modules 中（SDK_WAS_IMPORTED_BY_HELPER 为 False）：
    # SDK 只在真正启动本地模型时才延迟导入，离线评分/工具函数不需要它。
    def test_importing_the_helper_does_not_import_the_sdk(self):
        # 断言模块级常量；该常量在导入 foundry_local_labeller 之后立即采样，反映导入副作用。
        self.assertFalse(SDK_WAS_IMPORTED_BY_HELPER)


# 脚本入口：直接运行本文件时用 unittest.main() 执行全部测试；被 unittest discover 导入时不自动运行。
if __name__ == "__main__":
    unittest.main()

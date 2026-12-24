"""Check the lesson and notebook decoders against seqeval's entity boundaries."""

# 整格说明：导入 ast（解析函数源码）、json（读 notebook）、re（从 README 提取代码块）、unittest；seqeval 提供与官方一致的实体边界标准，用于对照验证两家“解码器”。
import ast
import json
from pathlib import Path
import re
import unittest

# seqeval.metrics.f1_score：按实体级别（不是按 token）计算 F1，用来演示“I-PER 位于开头或 O 之后”时仍被算作同一类实体。
from seqeval.metrics import f1_score
# get_entities(tags)：把 BIO 标签序列解析成 (实体类型, 起始下标, 结束下标) 列表，是本测试的“标准答案”来源。
from seqeval.metrics.sequence_labeling import get_entities


# ROOT 指向 19-NER 目录，用于定位 NER-PyTorch.ipynb 与 README.md。
ROOT = Path(__file__).resolve().parent


# load_decoders()：从两个来源抽出名为 tags_to_entities 的函数并加载为 Python 函数列表，确保 notebook 与 README 里给学员的两种解码器实现都被测到：
# 1) NER-PyTorch.ipynb 中包含 def tags_to_entities( 的代码格；2) README.md 中的 python 代码块。返回值应恰好是 2 个函数。
def load_decoders():
    # 读入 notebook JSON。
    notebook = json.loads((ROOT / "NER-PyTorch.ipynb").read_text(encoding="utf-8"))
    # 收集包含解码器定义的代码格源码：
    sources = [
        # 把每个代码格的 source 行列表拼成完整字符串；
        "".join(cell["source"])
        # 只遍历代码格（跳过 markdown）；
        for cell in notebook["cells"]
        # 只挑含有 def tags_to_entities( 的格；
        if cell["cell_type"] == "code"
        # 在拼接后的源码中查找函数定义标记。
        and "def tags_to_entities(" in "".join(cell["source"])
    ]
    # 再从 README.md 中提取所有 ```python ... ``` 代码块，
    sources.extend(
        # 用正则非贪婪匹配代码块内容（DOTALL 让 . 能匹配换行）；
        source for source in re.findall(
            # 只保留其中含有 tags_to_entities 定义的块。
            r"```python\n(.*?)```",
            (ROOT / "README.md").read_text(encoding="utf-8"),
            re.DOTALL,
        ) if "def tags_to_entities(" in source
    )
    # decoders 保存加载出来的可调用对象。
    decoders = []
    # 逐个源码字符串解析并执行：
    for source in sources:
        # 取 ast.parse 结果中第一个名为 tags_to_entities 的顶层函数定义；
        function = next(
            # 遍历模块体中的节点，只找函数定义；
            node for node in ast.parse(source).body
            # 名字必须是 tags_to_entities 且是 FunctionDef。
            if isinstance(node, ast.FunctionDef) and node.name == "tags_to_entities"
        )
        # 只执行这一个函数定义（不执行 notebook 其它单元格），放进独立命名空间；
        namespace = {}
        # compile 把 AST 模块编译成代码对象，exec 在 namespace 中执行，函数被绑定到 namespace['tags_to_entities']；
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<decoder>", "exec"), namespace)
        # 取出函数对象加入列表。
        decoders.append(namespace["tags_to_entities"])
    # 两个来源必须各找到一个解码器，否则说明 notebook 或 README 的结构变了，测试应失败并提示更新提取逻辑。
    if len(decoders) != 2:
        raise AssertionError("Expected one decoder each in the notebook and README")
    # 返回两个解码器函数。
    return decoders


# DecoderTests：验证 notebook 与 README 中的 tags_to_entities 解码器与 seqeval 的实体边界完全一致，覆盖 BIO 标签的各种边界情况。
class DecoderTests(unittest.TestCase):
    # 辅助方法 assert_decodes(words, tags, expected)：先用 seqeval 的 get_entities 从 BIO 标签算出标准实体列表 [(类型, 文本), ...]（start..end 闭区间切片后拼成字符串），再要求两个解码器的输出都等于 expected。
    def assert_decodes(self, words, tags, expected):
        # scored 收集标准答案：
        scored = [
            # label 是实体类型（PER/ORG 等），start、end 是闭区间下标；
            (label, " ".join(words[start:end + 1]))
            # get_entities 返回 (类型, 起, 止) 的生成器，这里解包遍历；slice 用 end + 1 因为 Python 切片不含末端；
            for label, start, end in get_entities(tags)
        # 把 words[start:end+1] 用空格拼成实体文本。
        ]
        # 先断言标准答案本身等于 expected，确保测试用例的预期没有写错。
        self.assertEqual(scored, expected)
        # 对每个解码器（notebook 版与 README 版）分别验证；
        for decoder in load_decoders():
            # subTest 标注是哪个解码器、哪组标签，失败时定位更清楚；
            with self.subTest(decoder=decoder, tags=tags):
                # 解码器输出必须与 seqeval 标准答案完全相同。
                self.assertEqual(decoder(words, tags), expected)

    # test_orphan_inside_tag_after_outside：序列以 'O' 开始，紧接着出现没有 B- 开头的 'I-PER'（孤立 I 标签，常见于分词或标注错误）。
    # 期望：解码器仍把它当作实体的开始，把 'Angela Merkel' 组成一个 PER 实体，而不是丢弃。
    def test_orphan_inside_tag_after_outside(self):
        # 调用辅助断言：词序列与 BIO 标签 → 期望实体列表。
        self.assert_decodes(
            # 词列表：met / Angela / Merkel / .；
            ["met", "Angela", "Merkel", "."],
            # 标签：O, I-PER, I-PER, O——第二个词是孤立的 I-PER；
            ["O", "I-PER", "I-PER", "O"],
            # 期望只识别出一个 PER 实体 'Angela Merkel'。
            [("PER", "Angela Merkel")],
        )
        # 这条断言同时说明 seqeval 的评分口径：真实标签（B-PER）与预测（孤立 I-PER）都表示同一个 PER 实体，按实体边界计 F1=1.0，即顺序标注体系对孤立的 I 标签是宽容的。
        self.assertEqual(
            # 真实标签与预测标签（外层再包一层表示一个句子）；
            f1_score([["O", "B-PER", "I-PER", "O"]], [["O", "I-PER", "I-PER", "O"]]),
            # F1 应为 1.0：两者都解析出 PER 实体 'Angela Merkel'。
            1.0,
        )

    # test_orphan_at_start_and_type_change：句子一开头就是孤立的 'I-PER'（前面没有 O 或 B-），以及实体类型在同一句内从 PER 切换为 ORG（'I-ORG' 紧跟在 'I-PER' 后面）。
    # 期望：开头的 I-PER 重新开始一个 PER 实体；类型变化说明上一个实体结束、新的 ORG 实体开始，得到两个实体。
    def test_orphan_at_start_and_type_change(self):
        # 词列表：Angela / Merkel / United / Nations；
        self.assert_decodes(
            # 标签：I-PER, I-PER, I-ORG, I-ORG——开头孤立 I，且类型中途变化；
            ["Angela", "Merkel", "United", "Nations"],
            # 期望：[('PER', 'Angela Merkel'), ('ORG', 'United Nations')]。
            ["I-PER", "I-PER", "I-ORG", "I-ORG"],
            [("PER", "Angela Merkel"), ("ORG", "United Nations")],
        )

    # test_adjacent_begin_tags_and_final_entity：两个 B-PER 相邻（'Angela' 与 'Satya'），以及句子末尾的实体没有以 O 收尾。
    # 期望：相邻的 B- 开启新实体，得到两个 PER；末尾的实体 'Satya Nadella' 必须被正确闭合并输出。
    def test_adjacent_begin_tags_and_final_entity(self):
        # 词列表：Angela / Satya / Nadella；
        self.assert_decodes(
            # 标签：B-PER, B-PER, I-PER——第二个词开始新实体，第三个词延续第二个；
            ["Angela", "Satya", "Nadella"],
            # 期望：[('PER', 'Angela'), ('PER', 'Satya Nadella')]。
            ["B-PER", "B-PER", "I-PER"],
            [("PER", "Angela"), ("PER", "Satya Nadella")],
        )

    # test_outside_and_empty_sequences：边界情况——全是 O 的序列应返回空实体列表；空序列（0 个词/标签）也不能崩溃，应返回空列表。
    def test_outside_and_empty_sequences(self):
        # 全 O：没有任何实体，期望 []。
        self.assert_decodes(["no", "names"], ["O", "O"], [])
        # 空输入：期望 []，验证解码器对空列表的边界处理（不越界、不报错）。
        self.assert_decodes([], [], [])


# 直接运行本文件时启动 unittest 主入口，执行上面全部 DecoderTests。
if __name__ == "__main__":
    # 运行当前模块中的所有 TestCase。
    unittest.main()

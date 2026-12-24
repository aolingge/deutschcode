# 本文件：文档一致性测试（离线）。
# 目的：确保 README、requirements.txt、数据文件与代码始终同步——改了代码或数据却忘了更新文档，会在这里失败。
# 运行：在 X4-Embeddings 目录执行 python -W error -m unittest discover -s tests -v
# 特点：不导入 SDK、不加载模型、不访问网络；-W error 让任何警告都变成失败。
"""Offline tests that keep the README, the requirements and the code of this folder in step.

Nothing here needs the SDK, a model or a network. Run them from the lesson folder:

    python -W error -m unittest discover -s tests -v
"""

# 标准库：json 读数据文件，re 正则匹配，unittest 提供测试框架，Path 处理路径。
import json
import re
import unittest
from pathlib import Path

# 本实验文件夹（X4-Embeddings）路径；下面把几个文本文件一次性读入内存，供各测试复用。
LAB = Path(__file__).resolve().parent.parent
# README 全文；多项测试检查它是否描述了最新的参数、计数与文件清单。
README = (LAB / "README.md").read_text(encoding="utf-8")
# 主脚本源码全文：检查 README 提到的提示语、选项、应用名在代码里确实存在。
SCRIPT = (LAB / "01_compare_embeddings.py").read_text(encoding="utf-8")
# 工具模块源码全文：与 SCRIPT 拼在一起查提示语是否存在。
HELPER = (LAB / "embedding_tools.py").read_text(encoding="utf-8")
# 上级课程 5-NLP/14-Embeddings 的 README；可能不存在（只检出了部分课程），对应测试会跳过。
LESSON_14 = LAB.parent.parent / "5-NLP" / "14-Embeddings" / "README.md"
# 敏感信息模式：sk- 开头的密钥、AccountKey、JWT、PEM 私钥头、邮箱地址；卫生测试据此拒绝把它们留在教学材料里。
SECRET_LIKE = re.compile(r"\bsk-[A-Za-z0-9]{20,}|AccountKey=|eyJ[A-Za-z0-9_\-]{20,}|-----BEGIN|@[a-z0-9-]+\.(com|net|org)")
# GUID/UUID 模式（8-4-4-4-12 位十六进制）；防止误把真实资源 ID 带进公开课程。
GUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)


# 属于本实验的固定文件白名单；学习者自己生成的 .venv、results.json 等不算，不要求写进 README。
SHIPPED_NAMES = {"README.md", "requirements.txt", "pairs.json", "support_questions.json"}


# 辅助函数：从 Markdown 文本中提取表格行，返回“单元格文本列表的列表”。
def table_rows(text):
# 只看以 | 开头的行；去掉首尾竖线再按 | 分割，并去掉每个单元格首尾空白。
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]


# 列出本实验实际随课程发布的文件：根目录白名单里的文件 + tests 下的所有 .py；忽略 .venv、结果文件等学习者产物。
def shipped_files():
    """The files that belong to this lab. A learner's own files (a .venv folder, a saved results file) are left out."""
# 根目录所有带扩展名的条目，加上 tests 目录下的 .py 文件。
    found = [*LAB.glob("*.*"), *(LAB / "tests").glob("*.py")]
# 只保留普通文件，且文件名在 SHIPPED_NAMES 中或扩展名是 .py；目录（如 .venv）会被过滤掉。
    return [path for path in found if path.is_file() and (path.name in SHIPPED_NAMES or path.suffix == ".py")]


# 验证依赖锁定：requirements.txt 与 README 必须声明同一个精确版本与 Python 版本标记。
class RequirementsTests(unittest.TestCase):
# 验证 requirements.txt 只有一条非空依赖，且版本精确到 ==2.4.1、带 python_version < "3.15" 环境标记；
# 避免版本漂移导致实验行为变化。
    def test_pin_is_exact_and_has_the_marker(self):
# 读入 requirements.txt，过滤掉只有空白的行。
        lines = [line for line in (LAB / "requirements.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
# 必须与这一条完整的依赖声明逐字一致（不能是范围版本，也不能缺 marker）。
        self.assertEqual(lines, ['foundry-local-sdk==2.4.1; python_version < "3.15"'])

# 验证 README 里写的安装命令与版本和 requirements.txt 完全一致，避免学生照着旧版本安装。
    def test_readme_names_the_same_pin(self):
        self.assertIn('foundry-local-sdk==2.4.1; python_version < "3.15"', README)


# 验证面向用户的提示语、命令行选项、应用名在代码与 README 之间保持一致。
class MessageTests(unittest.TestCase):
# 验证 README 引用的四类关键提示语在代码中真实存在：缺 SDK 的安装提示、别名不存在、未下载告知、结果解释提醒。
    def test_quoted_messages_exist_in_the_code(self):
# 逐条检查：每条提示语都应出现在主脚本或工具模块的源码中。
        for message in (
            "foundry-local-sdk is not installed. Run: pip install -r requirements.txt",
            "alias {self.alias!r} is not in the live catalogue (try --list)",
            "Nothing has been downloaded. To agree to the download, run again with --consent-download.",
            "This is one run on a tiny set of questions. It does not show which method is better.",
        ):
# 断言该提示语存在于代码里，失败时打印 message 便于定位。
            self.assertIn(message, SCRIPT + HELPER, message)

# 反向验证：代码里会打印的 SKIPPED 提示、目录缺失提示、下载同意提示和不支持 Python 的说明，README 也都写到了。
    def test_quoted_messages_are_in_the_readme(self):
# 逐条检查这些“用户会看到的输出”是否都记录在 README 中。
        for message in (
            "SKIPPED: foundry-local-sdk is not installed. Run: pip install -r requirements.txt",
            "is not in the live catalogue (try --list)",
            "Nothing has been downloaded. To agree to the download, run again with --consent-download.",
            "Python 3.15 is not supported by the pinned SDK (it needs Python 3.11 to 3.14).",
        ):
# 断言——文档不能漏掉用户可能遇到的提示。
            self.assertIn(message, README)

# 验证 README 里用反引号提到的每个 --选项 都在脚本的 argparse 参数定义里真实存在。
    def test_readme_options_exist_in_the_script(self):
# 正则抓出 README 中所有形如 `--xxx` 的选项名。
        for option in re.findall(r"`(--[a-z-]+)", README):
# 每个选项应以 "--option" 字符串形式出现在脚本中；assertIn 的第三个参数会在失败时显示选项名。
            self.assertIn(f'"{option}"', SCRIPT, option)

# 验证脚本中的应用名与 README 约定的缓存目录名一致（.ai-for-beginners-x4），避免模型缓存位置对不上。
    def test_app_name_matches_the_cache_folder_in_the_readme(self):
        self.assertIn('"ai-for-beginners-x4"', SCRIPT)
        self.assertIn(".ai-for-beginners-x4", README)

# 验证脚本没有给 --alias 设默认模型（不静默替用户选模型、下载）；只检查 'default="qwen' 这一模式，防止回到硬编码默认值。
    def test_no_default_alias_in_the_code(self):
        self.assertNotIn('default="qwen', SCRIPT)


# 验证 README 中引用的数据计数、示例评分与模型大小和真实数据、实际运行结果一致。
class NumbersTests(unittest.TestCase):
# 验证 README 的句子对表格与 pairs.json 一致：行数相同，且每个 pXX 编号对应的 kind 没写错。
    def test_readme_pairs_table_matches_the_data(self):
# 读取 pairs.json；兼容两种格式：顶层直接是列表，或包在 {"pairs": [...]} 字典里。
        pairs = json.loads((LAB / "pairs.json").read_text(encoding="utf-8"))
# 若是字典则取出 pairs 字段，否则直接用。
        pairs = pairs["pairs"] if isinstance(pairs, dict) else pairs
# 从 README 表格行里挑出第一列是 p00 这类编号的行，建立 id -> kind 映射。
        rows = {row[0]: row[1] for row in table_rows(README) if re.fullmatch(r"p\d\d", row[0])}
# 表格行数应与数据里的句子对数相等（当前 8 对）。
        self.assertEqual(len(rows), len(pairs))
# 逐个核对每对的 kind 与 README 表格中的一致。
        for pair in pairs:
            self.assertEqual(rows[pair["id"]], pair["kind"])

# 验证 README 里写的四个数字仍与数据相符：20 条问题、7/20 与 15/20 的示例得分、1024 维向量、495 MB 模型体积。
    def test_readme_counts_match_the_data(self):
# 读取问题集 JSON，同样兼容列表或 {"questions": [...]} 两种顶层格式。
        data = json.loads((LAB / "support_questions.json").read_text(encoding="utf-8"))
# 统一成问题列表。
        items = data["questions"] if isinstance(data, dict) else data
# 数据里恰好 20 条手工问题——README 中多处按 20 作分母。
        self.assertEqual(len(items), 20)
# README 引用的示例得分必须仍是这两个值（若模型或数据改动导致结果变化，需要同步更新文档）。
        self.assertIn("7 of 20", README)
        self.assertIn("15 of 20", README)
# 嵌入模型输出 1024 个数字的向量——维度是 README 对“嵌入是什么”的说明。
        self.assertIn("1024 numbers", README)
# 所推荐 CPU 变体约 495 MB——下载前告知里的大小依据。
        self.assertIn("495 MB", README)


# 验证 README 的相对链接、文件清单与课程间互链有效。
class LinkTests(unittest.TestCase):
# 验证 README 里出现的每个相对链接（以 ./ 或 ../ 开头）在磁盘上都存在，避免死链。
    def test_relative_links_exist(self):
# 正则抓取 ](./xxx) 或 ](../xxx) 形式的目标，截到 # 锚点或右括号之前。
        for target in re.findall(r"\]\((\.\.?/[^)#]+)", README):
# 以本实验目录为基准解析相对路径，并断言文件或目录存在；失败时报告 target。
            self.assertTrue((LAB / target).exists(), target)

# 验证 README 用反引号列出了本实验发布的每一个文件（根目录白名单文件 + tests/*.py），避免新增文件没写进说明。
    def test_readme_lists_every_file(self):
# 对每个发布文件：tests 下的文件写成 tests/文件名，其余只写文件名。
        for path in shipped_files():
# README 中必须出现 `文件名` 这种反引号形式。
            name = f"tests/{path.name}" if path.parent.name == "tests" else path.name
            self.assertIn(f"`{name}`", README, name)

# 验证主课程第 14 课（Embeddings）的 README 有链接指向本拓展实验；若该课程文件未检出则跳过而不是失败。
    def test_lesson_14_links_to_this_lab(self):
# 课程文件不存在时跳过：只拉取实验文件夹也能跑测试。
        if not LESSON_14.exists():
            self.skipTest("lesson 14 is not checked out")
# 断言第 14 课 README 中包含指向 X-Extras/X4-Embeddings/README.md 的相对路径。
        self.assertIn("X-Extras/X4-Embeddings/README.md", LESSON_14.read_text(encoding="utf-8"))


# 卫生检查：教学材料里不能带密钥、真实资源 ID、未完成标记或异常换行。
class HygieneTests(unittest.TestCase):
# 验证 README、主脚本和工具模块中都没有密钥样式字符串、GUID、TODO/TBD/FIXME 字样，避免把凭据或半成品带入课程。
    def test_no_secrets_ids_or_unfinished_markers(self):
# 检查三个随课程分发的文本文件。
        for path in [LAB / "README.md", LAB / "01_compare_embeddings.py", LAB / "embedding_tools.py"]:
# 读入全文。
            text = path.read_text(encoding="utf-8")
# 不含密钥、邮箱、GUID（资源 ID）等敏感模式；isNone 断言“没有匹配”。
            self.assertIsNone(SECRET_LIKE.search(text), path.name)
# 不含 TODO/TBD/FIXME 这类未完成标记（\b 限定为整词）。
            self.assertIsNone(GUID.search(text), path.name)
            self.assertIsNone(re.search(r"\b(TODO|TBD|FIXME)\b", text), path.name)

# 验证所有发布文件没有“孤立的 CR”字符：允许 Windows 的 CRLF，但裸 CR 会让部分工具或测试出问题。
    def test_files_have_no_stray_carriage_returns(self):
# 说明 CRLF 本身允许存在。
        # Git for Windows may check files out with CR LF line endings, which is fine. A lone CR is not.
# 先删掉成对的 \r\n，再断言剩下的字节里不含任何 \r。
        for path in shipped_files():
            self.assertNotIn(b"\r", path.read_bytes().replace(b"\r\n", b""), path.name)


# 直接运行本文件时启动 unittest；作为模块被发现时由 discover 运行。
if __name__ == "__main__":
    unittest.main()

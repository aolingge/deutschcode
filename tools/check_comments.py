"""检查讲义、练习与微软实验副本的代码注释，并核对可执行代码未被改动。

用法（在项目根目录）：
    .venv/Scripts/python.exe tools/check_comments.py
    .venv/Scripts/python.exe tools/check_comments.py --strict
    .venv/Scripts/python.exe tools/check_comments.py --paths Experiments/lessons/2-Symbolic

检查分三层：
1. 错误：JSON/语法损坏、可执行代码与上游或源讲义不一致、代码格或 Python 文件完全没有中文注释。
2. 细致度警告：注释少于建议密度、函数/类附近没有中文说明。
3. 严格模式（--strict）：把细致度警告也视为失败，用于最终验收。

“可执行代码一致”指去掉注释后，Python 的 token 序列完全相同；字符串、docstring、
数值、缩进和语句顺序都受保护。带 % 或 ! 的 IPython 命令格按非注释行逐行比较。
"""
# 开启延迟注解求值：让类型标注（如 list[str]、Path | None）不在导入时立即求值，
# 这样在较旧的 Python 解释器上也能正常加载并显示报错信息。
from __future__ import annotations

# argparse：解析 --paths、--strict、--quiet 三个命令行选项。
import argparse
# ast：把源码解析成语法树，用来校验语法并寻找函数/类定义的位置。
import ast
# io：把字符串包装成文件对象，供 tokenize 按“行”读取。
import io
# json：读取 Jupyter Notebook 的 .ipynb 文件（本质是 JSON）。
import json
# math：用 math.ceil 向上取整，计算每个代码格至少需要多少条注释。
import math
# re：用正则从 Markdown 讲义中找出 ```python 代码围栏。
import re
# sys：向标准错误输出警告，并读取命令行参数。
import sys
# tokenize：把 Python 代码切成 token，从而忽略注释与空行来比较真正的代码。
import tokenize
# dataclass/field：用简洁的类声明保存每个代码格和每个文件的统计结果。
from dataclasses import dataclass, field
# Path：跨平台拼接和遍历项目中的文件路径。
from pathlib import Path

# 项目根目录 = 本脚本所在 tools 目录的上一级；无论从哪个工作目录启动都能找到课程。
ROOT = Path(__file__).resolve().parents[1]
# 微软官方原版教材的位置；只读，用来核对实验副本的可执行代码、说明和输出是否被改动。
ORIG = ROOT / "01-AI-For-Beginners"
# 保留数据相对路径的微软实验工作副本；本工具检查这里的全部 Notebook 和 Python 文件。
EXP = ROOT / "Experiments" / "lessons"
# 匹配任意一个中日韩统一表意文字（这里用于判断注释是否含中文，不能只写英文注释）。
CJK = re.compile(r"[\u3400-\u9fff]")

# 注释密度与逐格要求的建议值；--strict 时会报错。
# 详细中文注释的最低密度（中文注释条数 / 非空可执行代码行数）。
# 这些只是验收底线：讲义目标约 50% 起步，Python 实验模块尽量做到 30% 左右。
# Notebook 整份文件：中文注释条数至少占代码行数的 40%。
NB_FILE_RATIO = 0.40
# 单个 Python 文件：中文注释条数至少占代码行数的 20%。
PY_FILE_RATIO = 0.20
# 单个较长代码格（至少 3 行代码）：注释条数至少占该格代码行数的 20%。
NB_CELL_RATIO = 0.20


# 记录单个代码格的注释覆盖情况；index 让报错能直接定位到 Notebook 中第几格。
@dataclass
class CellStat:
    # 该代码格在 Notebook cells 列表中的下标（从 0 开始，报错时方便定位）。
    index: int
    # 该格去掉空行、注释行后剩余的可执行代码行数。
    code_lines: int
    # 该格中包含中文的注释条数（一个 # 算一条）。
    cjk_comments: int
    # 该格的中文注释条数；保留独立字段，便于以后区分“注释行数”和“注释条数”。
    comment_lines: int
    # 是否至少有一条中文注释；没有时整体检查会记为错误。
    has_cjk: bool


# 保存一个 Notebook 或 Python 文件的检查结果，是打印报告和判断是否通过的依据。
@dataclass
class FileReport:
    # 被检查文件的绝对路径。
    path: Path
    # 文件类别：course/ms/local/py-local/ms-py 等，决定与原版对照的方式。
    kind: str
    # 全部可执行代码行数；Notebook 为各代码格之和，Python 文件为整份文件。
    code_lines: int = 0
    # 全部中文注释条数；密度 ratio = cjk_comments / code_lines。
    cjk_comments: int = 0
    # 中文注释的物理行数；保留给以后的统计或更细的报告使用。
    comment_lines: int = 0
    # 每个非空代码格的统计，便于以后定位某格注释不足。
    cells: list[CellStat] = field(default_factory=list)
    # 阻断性错误：只要有一条，文件就是 FAIL。
    errors: list[str] = field(default_factory=list)
    # 细致度提醒：默认仅显示 WARN；在 --strict 下也视为失败。
    warnings: list[str] = field(default_factory=list)

    # 计算中文注释条数 / 可执行代码行数；空文件没有代码，按 100% 处理。
    @property
    def ratio(self) -> float:
        # code_lines 为 0 时不做除法，直接返回 1.0，避免 ZeroDivisionError。
        return self.cjk_comments / self.code_lines if self.code_lines else 1.0


# 去掉注释、空行和编码声明，得到只反映 Python 语义的 token 序列（失败时返回 None）。
def _token_signature(source: str):
    """返回去掉注释与空行后的 Python token 序列；语法不完整时返回 None。"""
    # 先试用 ast.parse 判断是不是合法 Python；不合法就返回 None，交给原始行签名兜底。
    try:
        ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    # out 收集除注释、空行、编码声明之外的 (token 类型, 原始文本)，顺序也被保留。
    out = []
    try:
        # generate_tokens 逐 token 扫描；readline 每次提供一行字符串。
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            # 这些 token 只和排版/注释有关，删掉它们后代码语义应当完全一致。
            if tok.type in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                continue
            # 其余 token（名称、数字、字符串、运算符、缩进等）都记下来参与比较。
            out.append((tok.type, tok.string))
    # 极少数语法能通过 ast.parse，但分词失败；这时也返回 None，改用逐行签名。
    except (tokenize.TokenError, IndentationError):
        return None
    # 转成元组，既能比较又能作为字典键；字符串内容与数字写法都在里面，改了就通不过。
    return tuple(out)


# 处理无法整体解析的魔法格：删掉整行注释和空行，保留每一条命令的原始文本。
def _raw_signature(source: str):
    """IPython 魔法/Shell 格：只允许增删整行注释和空行，不改变命令行。"""
    # 含 % 或 ! 的魔法格无法整体 ast.parse，因此逐行保留非注释、非空内容再比较。
    lines = []
    # splitlines() 不保留换行符，最后统一用 rstrip() 去掉行尾空白，避免空格差异误报。
    for line in source.splitlines():
        # 完全空白的行和以 # 开头的整行注释都是允许新增/删除的内容。
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # 其余行原样保留，只去掉末尾空白；行首缩进仍保留，防止改动结构。
        lines.append(line.rstrip())
    # 用元组保存，比较时按顺序逐行核对命令行内容。
    return tuple(lines)


# 为任意代码格生成统一签名：普通 Python 用 token 序列，魔法格退回逐行文本。
def code_signature(source: str):
    """把代码转换成不受注释和空白行影响的签名。"""
    # 优先按 Python 源码处理，能正确处理多行字符串、括号跨行和文档字符串。
    sig = _token_signature(source)
    # 成功解析时返回 (类别, token 序列)，类别用来区分两种签名方式。
    if sig is not None:
        return ("python", sig)
    # 无法解析（例如 %matplotlib、!pip 等魔法格）时退回按物理行比较。
    return ("raw", _raw_signature(source))


# 统计一段源码里的中文注释条数和真正的代码行数；字符串里的 # 不会被误算。
def comment_info(source: str) -> tuple[list[str], int]:
    """返回 (中文注释文本列表, 非注释代码行数)。"""
    # cjk_texts 只收集带中文的注释文本；纯英文注释不算有效中文注释。
    cjk_texts: list[str] = []
    try:
        # 先判断能否按 Python 源码解析；魔法格会进入下面的 else 分支。
        ast.parse(source)
        parsed = True
    except (SyntaxError, ValueError):
        parsed = False
    # 合法 Python：用 tokenize 精确区分“注释”和“字符串里的 #”，不会误判。
    if parsed:
        try:
            # 逐个 token 扫描，只保留 COMMENT 类型且含中文的注释。
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                if tok.type == tokenize.COMMENT and CJK.search(tok.string):
                    cjk_texts.append(tok.string)
        except (tokenize.TokenError, IndentationError):
            pass
        # 统计非空且含代码的行数：纯注释行、空行都不算。
        code_lines = 0
        for line in source.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                # 逐行分词，只关心这一行里有没有代码 token。
                toks = [
                    t
                    for t in tokenize.generate_tokens(io.StringIO(line).readline)
                    if t.type
                    not in (
                        tokenize.COMMENT,
                        tokenize.NL,
                        tokenize.NEWLINE,
                        tokenize.INDENT,
                        tokenize.DEDENT,
                        tokenize.ENDMARKER,
                        tokenize.ENCODING,
                    )
                ]
            except (tokenize.TokenError, IndentationError):
                # 单行单独分词可能因括号不闭合报错，保守地把这一行算作代码行。
                toks = [True]
            # 有代码 token 的行才计数，因此整行注释不会被误算成代码。
            if toks:
                code_lines += 1
        return cjk_texts, code_lines
    # 含 % / ! 的魔法格：按行判断，要求只使用整行注释。
    # 魔法格里不能在行尾加注释，否则命令行会被改写；所以只统计整行 # 注释。
    code_lines = 0
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if CJK.search(stripped):
                cjk_texts.append(stripped)
        else:
            # 非注释行（包括魔法命令本身）都算代码行。
            code_lines += 1
    return cjk_texts, code_lines


# 返回含中文注释的物理行号，供函数/类“定义附近是否有说明”的检查使用。
def cjk_comment_lines(source: str) -> set[int]:
    """返回含中文注释的物理行号（从 1 开始）。"""
    # lines 保存含中文注释的物理行号，供“函数/类附近是否有说明”的检查使用。
    lines: set[int] = set()
    try:
        # 正常 Python 源码用分词器取得注释准确所在的行号。
        ast.parse(source)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and CJK.search(tok.string):
                lines.add(tok.start[0])
        return lines
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError):
        pass
    # 无法解析的魔法格：退回按行扫描，把整行中文注释的行号收进来。
    for i, line in enumerate(source.splitlines(), 1):
        if line.lstrip().startswith("#") and CJK.search(line):
            lines.add(i)
    return lines


# 读取 Notebook 的 JSON 文档；utf-8-sig 也能兼容带 BOM 的文件。
def load_nb(path: Path):
    # 用显式 UTF-8 读取，避免 Windows 默认编码把中文说明读乱。
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    # 只有含 cells 的 JSON 才是 Notebook；其他 JSON 直接报错，防止误检查无关文件。
    if "cells" not in doc:
        raise ValueError("not a notebook")
    return doc


# 把所有单元格的 source 拼成字符串列表；source 可能是字符串或字符串数组。
def cells_source(doc) -> list[str]:
    # join 同时兼容旧版（字符串）和新版（逐行列表）Notebook 格式。
    return ["".join(c.get("source", [])) for c in doc["cells"]]


# 检查一份 Notebook：先核对结构/内容未被改动，再逐代码格检查中文注释。
def check_notebook(path: Path, kind: str, original: Path | None = None) -> FileReport:
    # 创建报告对象，后续所有统计和错误都写进 rep。
    rep = FileReport(path, kind)
    try:
        # 读取待检查的 Notebook；JSON 损坏时直接记为错误并返回，不再继续。
        doc = load_nb(path)
    except Exception as exc:  # noqa: BLE001 - 报告原始错误
        rep.errors.append(f"无法读取笔记本: {exc}")
        return rep
    # 只有微软实验副本会传入 original（上游原版路径），需要逐格对照。
    if original is not None:
        try:
            odoc = load_nb(original)
        except Exception as exc:  # noqa: BLE001
            rep.errors.append(f"无法读取上游原版 {original}: {exc}")
            return rep
        # 第一层保护：单元格数量不能变，否则后续一一对应没有意义。
        if len(doc["cells"]) != len(odoc["cells"]):
            rep.errors.append(
                f"单元格数量变化: {len(doc['cells'])} != 上游 {len(odoc['cells'])}"
            )
        else:
            # 逐格比较：代码格比“去掉注释后的代码 + 元数据 + 输出 + 执行序号”，文字格比原文。
            for i, (c, o) in enumerate(zip(doc["cells"], odoc["cells"])):
                # 单元格类型（code/markdown）不能互换。
                if c.get("cell_type") != o.get("cell_type"):
                    rep.errors.append(f"第 {i} 格类型变化")
                    continue
                if c.get("cell_type") == "code":
                    # 去掉注释与空行后 token 序列必须与上游完全相同（只允许加注释/空行）。
                    got = code_signature("".join(c.get("source", [])))
                    want = code_signature("".join(o.get("source", [])))
                    if got != want:
                        rep.errors.append(f"第 {i} 格可执行代码与上游不一致")
                    # metadata（如标签、内核信息）不允许改；改动可能影响运行环境。
                    if c.get("metadata") != o.get("metadata"):
                        rep.errors.append(f"第 {i} 格元数据与上游不一致")
                    # 保存的输出不允许改，避免注释任务顺手把执行结果写回。
                    if c.get("outputs") != o.get("outputs"):
                        rep.errors.append(f"第 {i} 格输出与上游不一致")
                    # execution_count 也不允许改，用来发现 Notebook 被重新执行过。
                    if c.get("execution_count") != o.get("execution_count"):
                        rep.errors.append(f"第 {i} 格执行序号与上游不一致")
                else:
                    # 说明文字（Markdown）必须与上游逐字符一致，不能趁加注释改正文。
                    if "".join(c.get("source", [])) != "".join(o.get("source", [])):
                        rep.errors.append(f"第 {i} 格说明文字与上游不一致")
    # 第二层：统计每个非空代码格的中文注释。即使原版没有传入，也会执行这里的检查。
    for i, cell in enumerate(doc["cells"]):
        # 只检查代码格；Markdown 说明不在“代码注释”范围内。
        if cell.get("cell_type") != "code":
            continue
        # 合并 source，兼容字符串或逐行数组两种格式。
        src = "".join(cell.get("source", []))
        # 完全空白的格不需要注释，跳过。
        if not src.strip():
            continue
        # 返回该格的中文注释列表和非注释代码行数。
        comments, code_lines = comment_info(src)
        # 保存这一格的统计，index 用原始 cells 下标，报错信息能直接对应 Jupyter 中的位置。
        stat = CellStat(i, code_lines, len(comments), len(comments), bool(comments))
        rep.cells.append(stat)
        # 累加整份笔记的总代码行数与总注释条数。
        rep.code_lines += code_lines
        rep.cjk_comments += len(comments)
        # 一个非空代码格完全没有中文注释：记错误，--strict 与否都无法通过。
        if not comments:
            rep.errors.append(f"第 {i} 格没有中文注释（{code_lines} 行代码）")
        # 代码较多的格（>=3 行）要求注释条数达到最低比例，防止只加一条应付。
        elif code_lines >= 3:
            # 向上取整并至少要求 1 条，例如 3 行 * 0.2 = 0.6 -> 至少 1 条。
            need = max(1, math.ceil(code_lines * NB_CELL_RATIO))
            if len(comments) < need:
                rep.warnings.append(
                    f"第 {i} 格注释偏少: {len(comments)} 条 / {code_lines} 行代码，建议至少 {need} 条"
                )
    # 整份笔记的注释密度不达标时给细致度警告；严格模式会把它当失败。
    if rep.code_lines and rep.ratio < NB_FILE_RATIO:
        rep.warnings.append(
            f"整份笔记注释密度偏低: {rep.cjk_comments} 条 / {rep.code_lines} 行代码 = {rep.ratio:.2f}，建议至少 {NB_FILE_RATIO:.2f}"
        )
    return rep


# 检查一个 Python 文件：核对代码未被改动、统计中文注释、检查函数/类附近说明。
def check_python(path: Path, kind: str, original: Path | None = None) -> FileReport:
    rep = FileReport(path, kind)
    try:
        # utf-8-sig 可读带 BOM 的源文件，避免 BOM 被当成语法 token。
        src = path.read_text(encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"无法读取: {exc}")
        return rep
    sig = code_signature(src)
    # 正常 Python 文件必须能解析；如果连 token 签名都拿不到，直接报错。
    if sig[0] != "python":
        rep.errors.append("Python 文件无法解析")
        return rep
    # 对微软实验内的 Python 文件，要求去掉注释后的 token 与上游原版完全一致。
    if original is not None:
        try:
            osrc = original.read_text(encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            rep.errors.append(f"无法读取上游原版 {original}: {exc}")
            return rep
        if code_signature(osrc) != sig:
            rep.errors.append("可执行代码与上游不一致")
    comments, code_lines = comment_info(src)
    rep.code_lines = code_lines
    rep.cjk_comments = len(comments)
    # 统计含中文注释的物理行数，用于下面判断函数/类附近是否有说明。
    rep.comment_lines = len(cjk_comment_lines(src))
    # 整个文件一条中文注释都没有：直接错误。
    if not comments:
        rep.errors.append("Python 文件没有中文注释")
    # 文件整体中文注释密度不足（默认 20%）：细致度警告。
    if rep.code_lines and rep.ratio < PY_FILE_RATIO:
        rep.warnings.append(
            f"注释密度偏低: {rep.cjk_comments} 条 / {rep.code_lines} 行代码 = {rep.ratio:.2f}，建议至少 {PY_FILE_RATIO:.2f}"
        )
    try:
        # 解析语法树，遍历所有函数、异步函数和类，检查定义附近是否有中文说明。
        tree = ast.parse(src)
    except SyntaxError:
        # 前面 token 检查已经确认能分词；这里若仍出错则直接返回已有报告，不崩溃。
        return rep
    comment_rows = cjk_comment_lines(src)
    for node in ast.walk(tree):
        # 只关心函数/类定义；普通语句不强制要求逐行注释。
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        # start 取定义自身行号；若带装饰器，则把最上面的装饰器行也作为注释可覆盖的位置。
        start = node.lineno
        for dec in getattr(node, "decorator_list", []):
            start = min(start, dec.lineno)
        # 中文注释必须出现在定义行本身或它之前最多 3 行内；函数体 docstring 不算定义旁说明。
        near = [ln for ln in comment_rows if start - 3 <= ln <= node.lineno]
        # 短小的 lambda/嵌套辅助函数不强制单独注释；其余函数、类和方法都要有中文说明。
        # 函数体只有一条 pass 的占位函数/类（如空异常类）不强制要求说明。
        if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            continue
        if not near:
            rep.warnings.append(
                f"第 {node.lineno} 行 {type(node).__name__} `{node.name}` 附近没有中文说明"
            )
    return rep


# 从源讲义 Markdown 中提取所有 ```python 代码围栏的内容。
def _lesson_code_fences(path: Path) -> list[str]:
    # 用 utf-8-sig 读源讲义，兼容 BOM。
    text = path.read_text(encoding="utf-8-sig")
    # 非贪婪匹配：从行首 ```python 到下一个行首 ```；M 让 ^/$ 识别多行，S 让 . 匹配换行。
    return re.findall(r"^```python[ \t]*\n(.*?)^```[ \t]*$", text, flags=re.M | re.S)


# 检查 Course 讲义：既查注释，也核对代码格与 tools/lessons 源讲义的围栏一致。
def check_course_notebook(path: Path) -> FileReport:
    # 先复用通用 Notebook 检查，得到每格注释覆盖情况。
    rep = check_notebook(path, "course")
    # INDEX 是课程地图，不是具体一课，也没有对应的 tools/lessons/INDEX.md。
    if path.stem == "INDEX":
        return rep
    # 每份 Course/xx.ipynb 的源讲义是 tools/lessons/xx.md。
    lesson = ROOT / "tools" / "lessons" / f"{path.stem}.md"
    if not lesson.exists():
        rep.errors.append(f"找不到源讲义 {lesson}")
        return rep
    doc = load_nb(path)
    # 构建时最后会多加一个给自己写代码的空练习格；其余代码格应与源讲义一一对应。
    # actual：每个代码格的去注释签名；只用于和源讲义的围栏比较，不检查输出。
    actual = [
        code_signature("".join(c.get("source", [])))
        for c in doc["cells"]
        if c.get("cell_type") == "code"
    ]
    # 魔法格如果只有注释（如空占位）则不算示例代码；raw 签名里非空行才保留。
    actual = [s for s in actual if s[0] != "raw" or s[1]]
    # 空练习格只有一条中文注释，签名为 ("python", ())；与 md 的代码围栏无关，去掉末尾占位格。
    while actual and actual[-1] == ("python", ()):
        actual.pop()
    # 从 Markdown 抽取 ```python 代码块并转成同一种签名。
    fences = _lesson_code_fences(lesson)
    expected = [code_signature(f) for f in fences]
    # 数量先相等，才能逐一比较；数量不同说明讲义构建漏格/多格。
    if len(actual) != len(expected):
        rep.errors.append(f"代码格数量与源讲义围栏不一致: {len(actual)} != {len(expected)}")
    else:
        # 逐个围栏比较：允许讲义 Notebook 里增加注释和空行，但代码必须和源讲义一致。
        for i, (a, e) in enumerate(zip(actual, expected)):
            if a != e:
                rep.errors.append(f"第 {i + 1} 个代码围栏与讲义代码格不一致")
    return rep


# 生成待检查任务清单；--paths 可缩小范围，默认覆盖全部本地讲义和微软实验文件。
def collect_paths(selected: list[str] | None):
    """返回 (kind, path, original) 列表。"""
    # 每个任务三元组：kind 决定检查方式，original 是上游对照文件（本地文件为 None）。
    jobs: list[tuple[str, Path, Path | None]] = []
    # 指定了 --paths：可以传文件或目录；目录会递归收集 .ipynb 与 .py。
    if selected:
        bases = [ROOT / s for s in selected]
        notebook_paths: list[Path] = []
        python_paths: list[Path] = []
        for b in bases:
            if b.is_file():
                # 按后缀分到 Notebook 或 Python 列表；--paths 专门用于并行时只查自己负责的文件。
                (notebook_paths if b.suffix == ".ipynb" else python_paths).append(b)
            elif b.is_dir():
                # 目录递归收集，排序保证输出顺序稳定、便于比对。
                notebook_paths += sorted(b.rglob("*.ipynb"))
                python_paths += sorted(b.rglob("*.py"))
            else:
                # 不存在的路径只提示，不加入任务；避免路径写错时静默通过为零个文件。
                print(f"跳过不存在路径: {b}", file=sys.stderr)
    else:
        # 默认全量：本地 34 份 Notebook（START、29 课、Teaching、Exercises、Visualizations）。
        notebook_paths = (
            [ROOT / "START.ipynb"]
            + sorted((ROOT / "Course").glob("*.ipynb"))
            + sorted((ROOT / "Teaching").glob("*.ipynb"))
            + sorted((ROOT / "Exercises").glob("*.ipynb"))
            + sorted((ROOT / "Visualizations").glob("*.ipynb"))
            + sorted(EXP.rglob("*.ipynb"))
        )
        # 微软实验副本中全部 .py（辅助模块和测试），连同副本中的 Notebook 一起查。
        python_paths = sorted(EXP.rglob("*.py"))
    # seen 用于去重；resolve() 把相对路径和符号链接统一成绝对路径再比较。
    seen = set()
    for p in notebook_paths + python_paths:
        p = p.resolve()
        # 跳过 Jupyter 自动保存的 .ipynb_checkpoints 备份，以及同一文件的重复传入。
        if ".ipynb_checkpoints" in p.parts or p in seen:
            continue
        seen.add(p)
        if p.suffix == ".ipynb":
            if EXP in p.parents:
                # 微软副本：对照 01-AI-For-Beginners/lessons 下相对路径相同的上游原版。
                rel = p.relative_to(EXP)
                jobs.append(("ms", p, ORIG / "lessons" / rel))
            elif p.parent == ROOT / "Course":
                # 本地课程：还要和 tools/lessons 源讲义比对，所以 kind 单独设为 course。
                jobs.append(("course", p, None))
            else:
                # START、Teaching、Exercises、Visualizations 只查注释，不依赖上游。
                jobs.append(("local", p, None))
        elif p.suffix == ".py":
            if EXP in p.parents:
                # 微软实验内的 Python：同样和上游同名文件逐 token 对照。
                rel = p.relative_to(EXP)
                jobs.append(("ms-py", p, ORIG / "lessons" / rel))
            else:
                # 项目自定义的本地 Python（如 tools 之外）；当前默认范围不会收进来。
                jobs.append(("py-local", p, None))
    return jobs


# 输出相对项目根的 POSIX 风格路径；不在项目内则显示绝对路径。
def display(p: Path) -> str:
    try:
        # 相对路径更短、更便于定位；Windows 反斜杠统一成 / 方便阅读和复制。
        return str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        # 用户可能传入项目外的绝对路径（例如临时脚本），这时原样返回。
        return str(p)


# 解析参数、逐文件运行检查、打印汇总，并按是否通过返回退出码。
def main() -> int:
    # description 直接用模块文档，--help 时能看到完整的检查说明。
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 只检查指定文件/目录；并行编辑不同范围时互不干扰。
    parser.add_argument("--paths", nargs="+", help="只检查指定文件或目录（相对项目根目录）")
    # 严格模式：任何细致度警告都当失败；发布前验收必须带这个参数。
    parser.add_argument("--strict", action="store_true", help="把注释细致度警告也视为失败")
    # 安静模式：只输出有问题的文件，适合全量时快速看失败项。
    parser.add_argument("--quiet", action="store_true", help="只显示失败与警告")
    args = parser.parse_args()
    # 生成待检查任务；每项包含类别、路径和上游对照（若有）。
    jobs = collect_paths(args.paths)
    reports: list[FileReport] = []
    for kind, path, original in jobs:
        # 按类别选择检查函数：课程讲义需要额外的“围栏 ↔ 代码格”核对。
        if kind == "course":
            rep = check_course_notebook(path)
        elif kind in ("ms", "local"):
            rep = check_notebook(path, kind, original)
        else:
            # Python 文件：本地与微软副本共用同一个检查函数，区别只在是否传 original 对照。
            rep = check_python(path, kind, original)
        reports.append(rep)
    # 汇总错误与警告总数；errors 非零或 strict 下有 warnings 都算整体失败。
    errors = 0
    warnings = 0
    for rep in reports:
        if rep.errors:
            errors += len(rep.errors)
        if rep.warnings:
            warnings += len(rep.warnings)
        # --quiet 时通过且无警告的文件不打印；有问题的仍然输出。
        if args.quiet and not rep.errors and not rep.warnings:
            continue
        # 没有代码行时显示 n/a，避免让人误以为 0% 或 100%。
        ratio = f"{rep.ratio:.0%}" if rep.code_lines else "n/a"
        # 单个文件的状态：有错误 FAIL，仅警告 WARN，其余 PASS。
        status = "FAIL" if rep.errors else ("WARN" if rep.warnings else "PASS")
        # 只有 Notebook 有 cells，Python 文件不显示这个字段。
        extra = f" cells={len(rep.cells)}" if rep.cells else ""
        # 每个文件一行摘要：状态、路径、类别、中文注释条数、代码行数、注释占比。
        print(
            f"[{status}] {display(rep.path)} ({rep.kind}) 中文注释 {rep.cjk_comments} 条 / 代码 {rep.code_lines} 行 = {ratio}{extra}"
        )
        # 逐条打印错误和警告，方便直接定位到第几格/第几行。
        for msg in rep.errors:
            print(f"    ERROR: {msg}")
        for msg in rep.warnings:
            print(f"    WARN:  {msg}")
    # 最后汇总：文件数、失败文件数（错误项数）、警告文件数（警告项数）。
    print(
        f"\n汇总: 文件 {len(reports)} 个；失败 {sum(1 for r in reports if r.errors)} 个（{errors} 项错误）；"
        f"细致度提醒 {sum(1 for r in reports if r.warnings)} 个（{warnings} 项）。"
    )
    # 判定整体结果：任何错误都失败；strict 模式下有任何警告也失败。
    failed = bool(errors) or (args.strict and bool(warnings))
    if failed:
        # 提示严格模式为何失败，避免用户看到“0 个失败文件”却得到退出码 1 时困惑。
        print("结果: 未通过。" + ("严格模式把细致度提醒计为失败。" if args.strict and warnings else ""))
        return 1
    # 成功时明确打印“通过”，调用脚本或 CI 可同时检查文本与退出码。
    print("结果: 通过。")
    return 0


# 只有直接运行本脚本时才执行 main；被其他模块导入时不会自动检查或退出进程。
if __name__ == "__main__":
    raise SystemExit(main())

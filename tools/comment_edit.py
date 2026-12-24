"""安全编辑学习用 Notebook 的小工具（只改代码格的 source，不碰输出）。

用法示例（在项目根目录的 Python 里）：

    import sys
    sys.path.insert(0, "tools")
    from comment_edit import load, save, code_sources, set_code

    doc = load("Experiments/lessons/2-Symbolic/Animals.ipynb")
    sources = code_sources(doc)          # 只取 code 格，按 notebook 顺序，每项是完整文本
    new = sources[0]                     # 在内存中改写这段文本（只加注释）
    set_code(doc, 0, new)                # 0 表示第 1 个代码格（不是整个 cells 的下标）
    save("Experiments/lessons/2-Symbolic/Animals.ipynb", doc)

save() 会保留原来的缩进风格、换行符和末尾换行，不重新格式化其它字段。
注意：set_code(doc, i, text) 写入的是整段源码，text 里不要再带 Markdown 的 ``` 围栏。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

# 明确公开这五个函数；下面以下划线开头的 _as_lines 只是内部辅助函数。
__all__ = ["load", "save", "code_cells", "code_sources", "set_code"]


# 读取入口：只解析 JSON，不写文件、不检查 Notebook 版本，供编辑流程先拿到整个文档。
def load(path: str | Path) -> dict:
    """读取 Notebook JSON；不做任何修改。"""
    # 返回的是普通 dict（不是 nbformat 对象），调用方改完后再交给 save 写回。
    # utf-8-sig 可兼容带 BOM 的 JSON 文件，读取时自动去掉 BOM。
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


# 保存入口：在保留原格式的前提下覆盖写回，调用方负责先备份并确认只改应改的字段。
def save(path: str | Path, doc: dict) -> None:
    """写回 Notebook，尽量保持原有格式（缩进、CRLF/LF、BOM、末尾换行）。"""
    # 先读原文件的字节，判断它原来的 BOM、换行符和缩进，避免保存后整份文件产生
    # 无意义的格式差异；真正的源码和输出内容都取自调用方传入的 doc。
    p = Path(path)
    raw = p.read_bytes()
    # UTF-8 BOM 是文件最前面的三个字节；原来有就保留，没有就不添加。
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    # Windows 上原有文件常用 CRLF；只要文本里出现过 \r\n，保存时继续统一用 CRLF。
    newline = "\r\n" if "\r\n" in text else "\n"
    # Jupyter 通常用 2 空格缩进；若检测到紧接换行的两个空格就沿用 2，否则用 1。
    # 注意这里只影响外层 JSON 的格式，不会重新格式化 Notebook 里的源码字符串。
    indent = 2 if re.match(r"\{\r?\n  \"", text) else 1
    # ensure_ascii=False 让中文注释按原字符写入，而不是变成 \uXXXX 转义。
    out = json.dumps(doc, ensure_ascii=False, indent=indent) + newline
    # json.dumps 总是产生 \n；如果原文件是 CRLF，就整体替换成 CRLF。
    if newline != "\n":
        out = out.replace("\n", newline)
    # 编码成 UTF-8 字节，最后按原样决定是否加回 BOM。
    data = out.encode("utf-8")
    if bom:
        data = b"\xef\xbb\xbf" + data
    # 直接覆盖目标文件。调用前应先由上层工具或 git 备份，避免误丢改动。
    p.write_bytes(data)


# 筛选入口：只挑 cell_type 为 code 的格，跳过 Markdown 和原始格。
def code_cells(doc: dict) -> list[dict]:
    """返回代码格列表的引用（修改其中的 source 会直接影响 doc）。"""
    # 这里没有复制 cell，而是返回同一个 dict 的引用，所以改 source 会立即反映到 doc。
    return [cell for cell in doc.get("cells", []) if cell.get("cell_type") == "code"]


# 读取入口：把代码格的 source 统一拼成字符串，列表形态的源码也就变成好处理的文本。
def code_sources(doc: dict) -> list[str]:
    """按顺序返回每个代码格的完整源码文本。"""
    result = []
    for cell in code_cells(doc):
        # Jupyter 的 source 通常是“每行一个字符串”的列表，少数旧文件可能是字符串；
        # 两种形态都统一拼成一整段文本，调用方可以直接按普通 Python 字符串处理。
        src = cell.get("source", [])
        result.append("".join(src) if isinstance(src, list) else str(src))
    return result


# 内部转换：把整段文本变回 Jupyter 的逐行列表形态，只给 set_code 调用。
def _as_lines(text: str) -> list[str]:
    """把完整源码转成 Jupyter 习惯的 source 列表：每行保留 \\n，最后一行可无换行。"""
    # 先把可能混入的 Windows CRLF 或旧 Mac CR 统一成 \n，再按换行切分；
    # keepends=True 会保留每行末尾的 \n，这是 notebook JSON 里常见的存储格式。
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines(keepends=True)
    return lines


# 写入入口：按“第几个代码格”定位并替换整段源码，其余字段一律保持原值。
def set_code(doc: dict, index: int, text: str) -> None:
    """把第 index 个代码格（从 0 开始）的 source 替换成 text；其它字段完全不动。"""
    # 注意 index 数的是“代码格”而不是“所有 cells”：Markdown 格不占编号。
    # 这样定位不受讲义里文字说明格的增删影响，和 code_sources 返回的列表一一对应。
    cells = code_cells(doc)
    # 越界时明确抛 IndexError，并告知总共有多少代码格，避免悄悄改错格。
    if not 0 <= index < len(cells):
        raise IndexError(f"代码格下标越界：{index}，共 {len(cells)} 个代码格")
    # 仅替换 source；outputs、execution_count、metadata 和 id 都保持不动。
    # 如果该格之前保存过学生的运行结果，也不会被这里清除。
    cells[index]["source"] = _as_lines(text)

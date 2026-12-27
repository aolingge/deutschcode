"""公开仓库的轻量静态检查，只依赖 Python 标准库。

检查范围有意保持有限，方便贡献者和 CI 快速运行：

1. 全部 Python 文件的语法（不执行代码、不写 __pycache__）；
2. 全部 JSON 与 Notebook 文件能否解析，以及 Notebook 的基本结构；
3. README.md 中的相对链接和图片路径是否存在（忽略外部链接和页内锚点）。

Notebook 的完整 schema、课程间链接和运行结构由 tools/test_course.py 负责。
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", "01-AI-For-Beginners"}
LINK_RE = re.compile(r"""(?:\]\(|(?:src|href)=["'])([^"'\s)]+)""")
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def iter_files(pattern: str):
    for path in ROOT.rglob(pattern):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.is_file():
            yield path


def exists_exact_case(path: Path) -> bool:
    """GitHub 运行在区分大小写的文件系统上，相对链接必须逐级大小写一致。"""
    rel = path.relative_to(ROOT)
    current = ROOT
    for part in rel.parts:
        if not current.is_dir():
            return False
        if part not in {entry.name for entry in current.iterdir()}:
            return False
        current = current / part
    return current.exists()


def check_python() -> list[str]:
    errors = []
    files = sorted(iter_files("*.py"))
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        try:
            source = path.read_text(encoding="utf-8-sig")
            ast.parse(source, filename=rel)
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: 不是有效的 UTF-8 文本（{exc}）")
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: Python 语法错误：{exc.msg}")
    print(f"Python files parsed: {len(files)}")
    return errors


def check_json() -> list[str]:
    errors = []
    files = sorted(iter_files("*.json"))
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        try:
            json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: JSON 解析失败：{exc}")
    print(f"JSON files parsed: {len(files)}")
    return errors


def check_notebooks() -> list[str]:
    errors = []
    files = sorted(iter_files("*.ipynb"))
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: Notebook 不是有效的 JSON：{exc}")
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
            errors.append(f"{rel}: 缺少 Notebook cells 列表")
            continue
        if not isinstance(doc.get("nbformat"), int):
            errors.append(f"{rel}: 缺少整数 nbformat 版本")
        for index, cell in enumerate(doc["cells"]):
            if not isinstance(cell, dict) or cell.get("cell_type") not in {"code", "markdown", "raw"}:
                errors.append(f"{rel}: 第 {index + 1} 个单元格缺少有效的 cell_type")
                break
            if not isinstance(cell.get("source"), (str, list)):
                errors.append(f"{rel}: 第 {index + 1} 个单元格缺少 source")
                break
    print(f"Notebooks parsed: {len(files)}")
    return errors


def check_readme_links() -> list[str]:
    errors = []
    readme = ROOT / "README.md"
    checked = 0
    text = readme.read_text(encoding="utf-8-sig")
    for match in LINK_RE.finditer(text):
        target = match.group(1).strip()
        if not target or target.startswith("#") or SCHEME_RE.match(target):
            continue
        path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
        if not path_part:
            continue
        checked += 1
        candidate = (readme.parent / path_part).resolve()
        try:
            candidate.relative_to(ROOT)
        except ValueError:
            errors.append(f"README.md: 链接跳出仓库目录：{target}")
            continue
        if not exists_exact_case(candidate):
            errors.append(f"README.md: 相对链接指向的文件不存在：{target}")
    print(f"README relative targets checked: {checked}")
    return errors


def main() -> int:
    errors = [
        *check_python(),
        *check_json(),
        *check_notebooks(),
        *check_readme_links(),
    ]
    if errors:
        print("\n检查未通过：")
        for error in errors:
            print(f"- {error}")
        return 1
    print("OK: Python syntax, JSON/Notebook structure and README links")
    return 0


if __name__ == "__main__":
    sys.exit(main())

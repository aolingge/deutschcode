"""对生成的教材 PDF 做可重复的成品检查。

用法：
    .venv\\Scripts\\python.exe -X utf8 tools\\qa_textbook.py
    .venv\\Scripts\\python.exe -X utf8 tools\\qa_textbook.py --pdf build\\textbook\\draft.pdf

检查内容：页数与元数据、缺失字形与残留标记、行首/行尾禁则标点、文本边界、
书签目录、29 章标题落页、代码块逐行覆盖、图片数量。退出码 0 表示全部通过。
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_textbook as bt  # noqa: E402

FORBIDDEN_START = "，。；：！？、》」』】）］｝”’〉"
OPENERS = "（「『《【〔［“‘〈"


def norm_code(text: str) -> str:
    """代码行比对时忽略排版空白和渲染时等义替换的符号。"""
    return re.sub(r"\s+", "", text.replace("\u00a0", "").replace("\u3000", "").replace("−", "-"))


def expected_code_lines() -> tuple[int, Counter[str]]:
    """从 29 课正文的围栏代码块里取出所有非空代码行。"""
    blocks = 0
    lines: Counter[str] = Counter()
    for part in bt.PARTS:
        for code in part["chapters"]:
            lesson = bt.load_lesson(code)
            for block in re.findall(r"```[^\n]*\n(.*?)```", lesson.body, re.S):
                blocks += 1
                for line in block.splitlines():
                    key = norm_code(line)
                    if key:
                        lines[key] += 1
    return blocks, lines


def pdf_code_lines(doc: pymupdf.Document) -> list[tuple[int, str]]:
    """提取 PDF 中整行都是 SimSun 代码字体的行。"""
    rows: list[tuple[int, str]] = []
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [sp for sp in line["spans"] if sp["text"].strip()]
                if spans and all(sp["font"] == "SimSun-0" for sp in spans):
                    text = norm_code("".join(sp["text"] for sp in spans))
                    if text:
                        rows.append((page_no, text))
    return rows


def check_pdf(pdf: Path) -> tuple[bool, str]:
    doc = pymupdf.open(pdf)
    out: list[str] = []
    problems: list[str] = []

    def report(msg: str) -> None:
        out.append(msg)
        print(msg)

    raw = "".join(page.get_text() for page in doc)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    report(f"PDF: {pdf.name}  pages={doc.page_count}  size={pdf.stat().st_size} bytes  dims={doc[0].rect}")
    report(f"sha256={digest}")

    # 1. 缺失字形与残留源码标记
    nul = raw.count("\x00")
    replacement = raw.count("\ufffd")
    tofu = raw.count("□")
    dollar = raw.count("$")
    comment = raw.count("<!--")
    glyph0: list[tuple[int, str, int]] = []
    for page_no, page in enumerate(doc, start=1):
        for span in page.get_texttrace():
            for ch in span.get("chars", []):
                if ch[1] == 0:
                    glyph0.append((page_no, span["font"], ch[0]))
    report(
        f"missing glyphs: raw NUL={nul}  U+FFFD={replacement}  tofu_box={tofu}  "
        f"glyph_index_0={len(glyph0)}  '$'={dollar}  '<!--'={comment}"
    )
    if nul or replacement or tofu or glyph0:
        problems.append("存在缺失字形（NUL/U+FFFD/□/glyph 0）")
    if dollar or comment:
        problems.append("存在未渲染的 LaTeX/HTML 源码标记")

    star_lines: list[tuple[int, str]] = []
    all_lines: list[tuple[int, str, set[str]]] = []
    for page_no, page in enumerate(doc, start=1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(sp["text"] for sp in line["spans"])
                if not text.strip():
                    continue
                fonts = {sp["font"] for sp in line["spans"] if sp["text"].strip()}
                all_lines.append((page_no, text, fonts))
                if "**" in text:
                    star_lines.append((page_no, text))
    # 行内所有字体均为 SimSun 才算代码行；正文里不应出现原始的 ** 强调标记。
    star_outside_code = [
        (page_no, text) for page_no, text, fonts in all_lines if "**" in text and fonts != {"SimSun-0"}
    ]
    report(f"'**' occurrences: {len(star_lines)} (all inside code lines: {not star_outside_code})")
    if star_outside_code:
        problems.append(f"正文残留 ** 标记：{star_outside_code[:3]}")

    # 2. 行首/行尾禁则标点
    bad_start: list[tuple[int, str]] = []
    bad_end: list[tuple[int, str]] = []
    for page_no, text, _fonts in all_lines:
        s = text.strip()
        if s and s[0] in FORBIDDEN_START:
            bad_start.append((page_no, s[:70]))
        if s and s[-1] in OPENERS:
            bad_end.append((page_no, s[-70:]))
    report(f"line-start forbidden punctuation={len(bad_start)} {bad_start[:6]}")
    report(f"line-end opening punctuation={len(bad_end)} {bad_end[:6]}")
    if bad_start or bad_end:
        problems.append("存在不合规的标点断行")

    # 3. 文本边界
    min_x0 = min_y0 = 1e9
    max_x1 = max_y1 = 0.0
    outside: list[tuple[int, tuple[float, float, float, float], str]] = []
    for page_no, page in enumerate(doc, start=1):
        W, H = page.rect.width, page.rect.height
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if not span["text"].strip():
                        continue
                    x0, y0, x1, y1 = span["bbox"]
                    min_x0, min_y0 = min(min_x0, x0), min(min_y0, y0)
                    max_x1, max_y1 = max(max_x1, x1), max(max_y1, y1)
                    if x0 < 20 or x1 > W - 20 or y0 < 15 or y1 > H - 15:
                        outside.append((page_no, tuple(round(v, 1) for v in span["bbox"]), span["text"][:30]))
    report(
        f"text bounds x=[{min_x0:.1f},{max_x1:.1f}] y=[{min_y0:.1f},{max_y1:.1f}] "
        f"outside_safe_area={len(outside)} {outside[:3]}"
    )
    if outside:
        problems.append("有文字越过安全边界")

    # 4. 书签/目录
    toc = doc.get_toc(simple=True)
    levels = Counter(level for level, _title, _page in toc)
    l1 = [(title, page) for level, title, page in toc if level == 1]
    report(f"outline: total={len(toc)} L1={levels.get(1, 0)} L2={levels.get(2, 0)} L3={levels.get(3, 0)}")
    for title, page in l1:
        report(f"  L1 p{page:>3}  {title}")
    l1_pages = [page for _title, page in l1]
    outline_ok = l1_pages == sorted(l1_pages) and levels.get(1) == 11
    chapter_entries = [(title, page) for level, title, page in toc if level == 2]
    chapter_missing: list[tuple[str, str]] = []
    for part in bt.PARTS:
        for code in part["chapters"]:
            title = bt.TITLES[code]
            matches = [(t, p) for t, p in chapter_entries if code in t and title in t]
            if not matches:
                chapter_missing.append((code, "no outline entry"))
                continue
            page = matches[0][1]
            page_text = re.sub(r"\s+", "", doc[page - 1].get_text())
            if re.sub(r"\s+", "", title) not in page_text:
                chapter_missing.append((code, f"title not on p{page}"))
    chapters_with_toc = sum(
        1 for part in bt.PARTS for code in part["chapters"] if any(code in t and bt.TITLES[code] in t for t, _p in chapter_entries)
    )
    report(
        f"outline pages increasing={outline_ok}; chapter entries={chapters_with_toc}/29; "
        f"chapter title found on page missing={chapter_missing}"
    )
    if not outline_ok or chapters_with_toc != 29 or chapter_missing:
        problems.append("书签或章节落页检查未通过")

    # 5. 代码块逐行覆盖（忽略空白和等义符号后逐行计数；附录 D 另有少量自测代码行）
    n_blocks, expected = expected_code_lines()
    pdf_rows = pdf_code_lines(doc)
    actual = Counter(text for _page, text in pdf_rows)
    missing = expected - actual
    extra = actual - expected
    report(
        f"code coverage: source_blocks={n_blocks} expected_lines={sum(expected.values())} "
        f"pdf_code_lines={len(pdf_rows)} missing={sum(missing.values())} extra={sum(extra.values())}"
    )
    if extra:
        extra_pages = sorted({p for p, text in pdf_rows if text in extra})
        report(f"  extra lines only in appendix/self-test pages: {extra_pages}")
    if missing:
        problems.append(f"PDF 缺少 {sum(missing.values())} 行代码")

    # 6. 图片与收尾
    images = sum(len(page.get_images(full=True)) for page in doc)
    report(f"images embedded={images}")
    if images < 60:
        problems.append("公式/图片嵌入数量少于预期")

    ok = not problems
    if problems:
        report("RESULT: FAIL")
        for p in problems:
            report(f"  - {p}")
    else:
        report("RESULT: PASS（所有检查通过）")
    return ok, "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="教材 PDF 成品检查")
    parser.add_argument("--pdf", default=str(ROOT / "人工智能导论_完整教材.pdf"))
    parser.add_argument("--report", default=str(ROOT / "build" / "textbook" / "qa_report.txt"))
    args = parser.parse_args()
    pdf = Path(args.pdf)
    if not pdf.is_absolute():
        pdf = ROOT / pdf
    if not pdf.exists():
        print(f"找不到 PDF：{pdf}")
        return 2
    ok, text = check_pdf(pdf)
    report = Path(args.report)
    if not report.is_absolute():
        report = ROOT / report
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text + "\n", encoding="utf-8")
    print(f"报告已写入：{report}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

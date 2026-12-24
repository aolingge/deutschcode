#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 Course/ 的 29 份中文交互讲义和 tools/textbook/ 的导读、附录合成为一本 PDF 教材。

用法：
    .venv/Scripts/python.exe -X utf8 tools/build_textbook.py
    .venv/Scripts/python.exe -X utf8 tools/build_textbook.py --out 我的教材.pdf

脚本只读取 Course/、tools/textbook/、README.md 等源文件；不会修改任何讲义、作答或
Microsoft 原始实验副本。公式缓存、目录和临时图片放在 build/textbook/ 下。
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
TEXTBOOK = TOOLS / "textbook"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from reportlab.lib import colors as rl_colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Flowable,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

import textbook_render as tr  # noqa: E402


# ---------------------------------------------------------------------------
# 课程结构
# ---------------------------------------------------------------------------
# 标题取自 Course/<code>.ipynb 首格的一级标题；部分标题过长，保留正式名称。
TITLES: dict[str, str] = {
    "01": "人工智能与历史",
    "02": "知识表示与专家系统",
    "03": "感知机",
    "04": "多层网络与自建框架",
    "05": "深度学习框架",
    "06": "计算机视觉入门",
    "07": "卷积网络",
    "08": "迁移学习",
    "09": "自编码器",
    "10": "生成对抗网络",
    "11": "目标检测",
    "12": "图像分割",
    "12a": "云端图像生成与编辑",
    "13": "文本表示",
    "14": "词嵌入",
    "15": "语言建模",
    "16": "循环神经网络",
    "17": "文本生成",
    "18": "Transformer 与注意力",
    "19": "命名实体识别",
    "20": "大语言模型",
    "21": "遗传算法",
    "22": "深度强化学习",
    "23": "多智能体系统",
    "24": "负责任的人工智能",
    "25": "多模态网络与 CLIP",
    "X2": "本地语言模型",
    "X3": "云端 Foundry",
    "X4": "本地嵌入模型",
}

PARTS: list[dict[str, Any]] = [
    {
        "num": 1,
        "label": "第一部分",
        "title": "基础与推理",
        "subtitle": "从智能的定义到规则与知识表示",
        "accent": "#0F766E",
        "chapters": ["01", "02"],
        "intro": "part1.md",
    },
    {
        "num": 2,
        "label": "第二部分",
        "title": "神经网络",
        "subtitle": "从感知机到深度学习框架",
        "accent": "#2563A6",
        "chapters": ["03", "04", "05"],
        "intro": "part2.md",
    },
    {
        "num": 3,
        "label": "第三部分",
        "title": "计算机视觉",
        "subtitle": "从像素、卷积到生成、检测与分割",
        "accent": "#6D4AA6",
        "chapters": ["06", "07", "08", "09", "10", "11", "12"],
        "intro": "part3.md",
    },
    {
        "num": 4,
        "label": "第四部分",
        "title": "自然语言处理",
        "subtitle": "从词袋、词嵌入到 Transformer 与大语言模型",
        "accent": "#B4532A",
        "chapters": ["13", "14", "15", "16", "17", "18", "19", "20"],
        "intro": "part4.md",
    },
    {
        "num": 5,
        "label": "第五部分",
        "title": "算法、智能体与伦理",
        "subtitle": "搜索、决策与负责任的智能",
        "accent": "#2E7D5B",
        "chapters": ["21", "22", "23", "24"],
        "intro": "part5.md",
    },
    {
        "num": 6,
        "label": "第六部分",
        "title": "选修：多模态与模型服务",
        "subtitle": "把图像、文本与模型服务连起来",
        "accent": "#9A6B1F",
        "chapters": ["25", "12a", "X2", "X3", "X4"],
        "intro": "part6.md",
    },
]

APPENDICES: list[tuple[str, str, str, str, str]] = [
    ("A", "术语表：德 · 英 · 中", "104 个核心术语，按主题分组，覆盖主线与选修", "glossary.md"),
    ("B", "核心公式速查", "从感知机、反向传播到注意力、强化学习与信息检索", "formulas.md"),
    ("C", "实验与延伸学习指南", "本地示例、微软原版 Notebook 与选修实验的运行地图", "labs.md"),
    ("D", "综合自测与复习路线", "按主题自测，附参考答案与复习建议", "review.md"),
]

# 原版译文中出现的 HTML 实体（源文件把 LaTeX 符号写成了实体形式）
ENTITY_MAP: dict[str, str] = {
    "&part;": "∂",
    "&sigma;": "σ",
    "&rightarrow;": "→",
    "&Gamma;": "Γ",
    "&lagran;": "ℒ",
    "&alpha;": "α",
    "&eta;": "η",
    "&sum;": "∑",
    "&theta;": "θ",
    "&times;": "×",
    "&in;": "∈",
    "&nabla;": "∇",
    "&pi;": "π",
    "&subset;": "⊂",
    "&gamma;": "γ",
    "&lt;": "&lt;",
    "&gt;": "&gt;",
    "&amp;": "&amp;",
    "&nbsp;": " ",
}


# ---------------------------------------------------------------------------
# 读取讲义
# ---------------------------------------------------------------------------
@dataclass
class Lesson:
    code: str
    title: str
    header: str
    body: str
    has_original: bool = False


def sanitize_symbols(text: str) -> str:
    """把字体不支持的 emoji 换成中文字体里有的符号，避免 PDF 出现方框/空字形。"""
    s = text.replace("✍️ ", "").replace("✍️", "").replace("✍ ", "").replace("✍", "")
    s = s.replace("✅", "√").replace("🚀", "★").replace("\ufe0f", "")
    # 附录 D 的自测清单用空框表示待勾选项；换成微软雅黑有字形的空心圆。
    s = s.replace("□", "○")
    s = re.sub(r"^(#{1,6})[ \t]{2,}", r"\1 ", s, flags=re.M)
    return s


def cell_text(cell: dict[str, Any]) -> str:
    return "".join(cell.get("source", []))


def code_cell_to_md(cell: dict[str, Any]) -> str:
    src = cell_text(cell).rstrip("\n")
    return f"```python\n{src}\n```"


def load_lesson(code: str) -> Lesson:
    path = ROOT / "Course" / f"{code}.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells: list[dict[str, Any]] = nb["cells"]
    header = cell_text(cells[0])

    review_idx = len(cells)
    ext_idx = len(cells)
    orig_idx = len(cells)
    for i, c in enumerate(cells[1:], 1):
        if c.get("cell_type") != "markdown":
            continue
        s = cell_text(c)
        if review_idx == len(cells) and "## 我的作答与复习" in s:
            review_idx = i
        if ext_idx == len(cells) and s.strip().startswith("## 延伸阅读"):
            ext_idx = i
        if orig_idx == len(cells) and "<" not in s[:80] and "## 讲义" in s and "英文原文" in s:
            orig_idx = i

    body_parts: list[str] = []
    for c in cells[1:review_idx]:
        if c.get("cell_type") == "markdown":
            s = cell_text(c).strip()
            if s:
                body_parts.append(s)
        elif c.get("cell_type") == "code":
            body_parts.append(code_cell_to_md(c))

    ext_parts: list[str] = []
    if ext_idx < review_idx:
        for c in cells[ext_idx:review_idx]:
            if c.get("cell_type") == "markdown":
                s = cell_text(c).strip()
                if s:
                    ext_parts.append(s)
            elif c.get("cell_type") == "code":
                ext_parts.append(code_cell_to_md(c))

    body = "\n\n".join(body_parts)
    if ext_parts:
        body += "\n\n" + "\n\n".join(ext_parts)

    has_original = False
    if orig_idx < len(cells):
        raw = cell_text(cells[orig_idx]).strip()
        converted = prepare_original(raw)
        if len(converted) >= 300:
            has_original = True
            body += (
                "\n\n## 原版讲义　微软 AI for Beginners 中文译文\n\n"
                "以下为微软原课程对应章节的简体中文译文，按原讲解顺序排入，作为本课的扩展阅读。"
                "为保持 PDF 版面紧凑，原版配图、部分外链与交互练习未逐项嵌入；"
                "完整图文与原版仓库内容请以 `Course/` 中的交互讲义和 `01-AI-For-Beginners/` 为准。\n\n"
                + converted
            )

    return Lesson(code=code, title=TITLES[code], header=header, body=sanitize_symbols(body), has_original=has_original)


def prepare_original(raw: str) -> str:
    """把原版中文译文整理成渲染器支持的 Markdown，并删去会破坏版面的图片/HTML。"""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    # 去掉开头标题和说明行
    s = re.sub(r"^## 讲义[^\n]*\n+", "", s, count=1)
    s = re.sub(r"^(?:以下为|上方为)[^\n]*\n+", "", s, count=1)

    # 先删掉 HTML 注释（其中可能藏着 <img> 标签、图片 URL 甚至 LaTeX 公式）
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)

    # 去掉所有图片（Markdown 与 HTML），但保留同一行的说明文字
    s = re.sub(r"!\[[^\]]*\]\([^)\n]*\)", "", s)
    s = re.sub(r"<img\b[^>]*>", "", s, flags=re.I)

    # 原版译文里夹在正文中的行内公式写作 $$...$$；统一改成行内 $...$。
    # 独立成行的多行公式块保持原样，交给块解析器居中渲染。
    s = re.sub(r"\$\$(?!\s*\n)([^\n$]+?)\$\$", r"$\1$", s)

    # 原译文个别加粗标记残缺；修正为语义完整的句子，避免页面上留下 ** 裸标记。
    s = s.replace(
        "医生可能有规则说**如果**病人有高烧**或**血液检测中C-反应蛋白含量高**，那么病人有炎症。",
        "医生可能有规则说：**如果病人有高烧，或血液检测中C-反应蛋白含量高**，那么病人有炎症。",
    )

    # 把 <a> 标签还原成普通文字，保留可读标签
    s = re.sub(r"<a\b[^>]*>", "", s, flags=re.I)
    s = re.sub(r"</a>", "", s, flags=re.I)

    # 原版译文个别上下标标签写反了（如第 21 课的 Γ<sup>2</sub>），先修正配对
    # 注意：内容里不能再出现同类标签，否则会把“上标 + 正确下标”误配成一对。
    s = re.sub(r"<sup>((?:(?!</?sup>).)*?)</sub>", r"<sup>\1</sup>", s)
    s = re.sub(r"<sub>((?:(?!</?sub>).)*?)</sup>", r"<sub>\1</sub>", s)
    # 上下标：ReportLab 使用 <super>，而不是 HTML 的 <sup>
    s = s.replace("<sup>", "<super>").replace("</sup>", "</super>")
    # 原译文里的 log\_sigma 只在 <sub> 内出现；反斜线对正文没有意义
    s = s.replace("\\_", "_")

    # HTML 实体转为 Unicode；&lt; / &gt; / &amp; 留给 inline_md 处理
    for k, v in ENTITY_MAP.items():
        s = s.replace(k, v)

    # 原版的一级、二级、三级标题改为 PDF 的 H3/H4，不把 200 多个小节塞进总目录
    s = re.sub(r"^###\s+", "#### ", s, flags=re.M)
    s = re.sub(r"^##\s+", "#### ", s, flags=re.M)
    s = re.sub(r"^#\s+", "### ", s, flags=re.M)

    # 清理被删空的表格行（只剩竖线和空白）以及连续空行
    cleaned: list[str] = []
    for line in s.split("\n"):
        if re.fullmatch(r"\s*\|(?:\s*\|)+\s*", line):
            # 表头/分隔线全为空时保留分隔线；普通空行删去
            continue
        if re.fullmatch(r"\s*[-:|\s]+\s*", line) and "|" in line and "-" in line:
            # 规范化分隔线，保证至少两个连字符
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            line = "| " + " | ".join("---" for _ in cells) + " |"
        cleaned.append(line.rstrip())
    s = "\n".join(cleaned)

    # 图片被移除后，删掉只剩引用/标点的提示句
    s = re.sub(r"^[ \t]*(?:>|\*)?[ \t]*[（(]?图[^。\n]{0,30}[）)]?[ \t]*$", "", s, flags=re.M)

    # 压缩 3 个以上连续空行
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ---------------------------------------------------------------------------
# 运行页眉设置器
# ---------------------------------------------------------------------------
class RunningHead(Flowable):
    """零高度流式元素，在图元绘制前告诉文档当前页眉是什么。"""

    def __init__(self, header: str, part: str = ""):
        super().__init__()
        self.running_header = header
        self.running_part = part

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        return (aw, 0)

    def draw(self) -> None:
        pass


class SectionSpacer(Flowable):
    """给版式留白并在需要时携带页眉信息；用作分节前的安全分隔。"""

    def __init__(self, height: float = 0.0):
        super().__init__()
        self.height = height

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        return (aw, self.height)

    def draw(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 故事组装
# ---------------------------------------------------------------------------
def build_story(skip_missing: bool = False) -> tuple[list[Any], dict[str, Any]]:
    formulas = tr.FormulaRenderer(ROOT / "build" / "textbook" / "formulas")
    story: list[Any] = []

    # 封面由 TextbookDoc 的 cover 模板在 Page 1 绘制；此处分页切换到正文模板
    story.append(NextPageTemplate("normal"))
    story.append(PageBreak())

    # 扉页
    story.extend(
        tr.title_page(
            "人工智能导论",
            "从符号推理到大语言模型",
            "一本把概念、数学与代码放在同一页上的 AI 教材：从“机器能否用规则判断”出发，"
            "走到神经网络、视觉、语言模型与智能体，再回到每个人都要面对的责任问题。"
            "全书配套 29 份可运行的本地交互讲义，读到这里，也请打开它们动手试一试。",
            [("29", "堂交互式课程"), ("06", "个学习板块"), ("74", "段可运行示例"), ("04", "份完整附录")],
            [
                ("开始学习.cmd", "在项目根目录双击，启动本地 JupyterLab 学习环境"),
                ("Course/INDEX.ipynb", "29 课总地图：查看学习路线、难度与每课入口"),
                ("Course/01.ipynb", "第一课完整交互讲义，按 Shift + Enter 逐格运行"),
                ("Progress/学习进度.md", "记录自己的学习进度与待复习内容"),
            ],
        )
    )
    story.append(PageBreak())

    # 目录（在 multiBuild 中自动填充页码）
    story.append(RunningHead("目录"))
    story.extend(tr.toc_page("目录", "CONTENTS"))
    story.append(tr.make_toc())
    story.append(PageBreak())

    # 前言与使用指南（front matter）
    guide = sanitize_symbols((TEXTBOOK / "00-guide.md").read_text(encoding="utf-8"))
    story.append(RunningHead("前言与使用指南"))
    story.append(tr.TOCMarker(0, "前言与使用指南", "front-guide"))
    story.append(
        tr.FrontBanner(
            "FRONT MATTER　／　前言",
            "前言与使用指南",
            "学习路线、PDF 用法、本地环境与常见问题",
        )
    )
    story.append(Spacer(1, 12))
    story.extend(
        tr.render_markdown(
            guide,
            tr.RenderContext(mode="guide", accent=tr.GOLD, key_prefix="front", toc_level_h2=1),
            formulas,
        )
    )
    story.append(PageBreak())

    # 六个部分与 29 课
    chapter_count = 0
    for part in PARTS:
        intro_path = TEXTBOOK / "parts" / part["intro"]
        intro = sanitize_symbols(intro_path.read_text(encoding="utf-8")) if intro_path.exists() else ""
        labels = [(code, TITLES[code]) for code in part["chapters"]]
        story.append(RunningHead(f'{part["label"]}　{part["title"]}', part["title"]))
        story.extend(tr.part_page(part, intro, labels, formulas))
        story.append(PageBreak())
        for code in part["chapters"]:
            lesson = load_lesson(code)
            story.append(RunningHead(f'第 {code} 课　{lesson.title}', part["title"]))
            story.extend(
                tr.chapter_page(
                    code=code,
                    title=lesson.title,
                    part=part,
                    header_src=lesson.header,
                    md=lesson.body,
                    formulas=formulas,
                )
            )
            story.append(PageBreak())
            chapter_count += 1

    # 四份附录
    for letter, title, subtitle, filename in APPENDICES:
        path = TEXTBOOK / filename
        if not path.exists():
            if skip_missing:
                print(f"警告：跳过缺失的附录 {letter}（{filename}）")
                continue
            raise FileNotFoundError(f"缺少附录源文件：{path}")
        md = sanitize_symbols(path.read_text(encoding="utf-8"))
        story.append(RunningHead(f"附录 {letter}　{title}"))
        story.extend(tr.appendix_page(letter, title, subtitle, md, formulas))
        story.append(PageBreak())

    # 结语
    story.append(RunningHead("写在最后"))
    story.extend(tr.closing_page("人工智能导论"))

    meta = {"formulas": formulas, "chapters": chapter_count}
    return story, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="构建《人工智能导论》完整 PDF 教材")
    parser.add_argument("--out", default=str(ROOT / "人工智能导论_完整教材.pdf"), help="输出 PDF 路径")
    parser.add_argument("--skip-missing", action="store_true", help="草稿模式：暂缺的附录先跳过（最终交付不要使用）")
    args = parser.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tr.register_fonts()
    story, meta = build_story(skip_missing=args.skip_missing)
    doc = tr.TextbookDoc(str(out), book_subject="29 堂交互式人工智能课程完整教材")
    doc.multiBuild(story)
    elapsed = time.time() - t0
    formulas = meta["formulas"]
    print(f"PDF 已生成：{out}")
    print(f"文件大小：{out.stat().st_size / 1_000_000:.2f} MB")
    print(f"总页数：{doc.page}")
    print(f"章节数：{meta['chapters']}；公式渲染失败：{len(formulas.failures)}")
    if formulas.failures:
        print("公式失败列表：")
        for f in formulas.failures:
            print("  ", f)
    print(f"用时：{elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

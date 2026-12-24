"""Render the local AI textbook PDF.

This module is the typesetting engine for ``build_textbook.py``.  It turns the
small Markdown subset used by the project (plus inline/display LaTeX) into
ReportLab flowables, with a designed cover, running heads, outline bookmarks
and a multi-page table of contents.

Only the standard project virtual environment is required (reportlab,
matplotlib, Pygments, Pillow).  No network access is used at build time.
"""

from __future__ import annotations

import html
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from pygments import lex  # noqa: E402
from pygments.lexers import PythonLexer, TextLexer, get_lexer_by_name  # noqa: E402
from pygments.token import Token  # noqa: E402
from reportlab.lib.colors import Color, HexColor  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas as rl_canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph as _RLParagraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402
from reportlab.platypus import paragraph as _rl_paragraph  # noqa: E402

# ReportLab 默认的“不可行首”标点只覆盖日文标点；补上中文里常见的收尾标点，
# 让 CJK 断行把标点吸附在上一行行尾（悬挂标点），避免出现以“，”“；”开头的行。
_rl_paragraph.ALL_CANNOT_START += "，；：！？》」』】）］｝”’〉"


class Paragraph(_RLParagraph):
    """Paragraph that also applies CJK kinsoku to plain single-fragment text.

    ReportLab routes single-fragment paragraphs (most plain body lines and
    bullets) through its Latin ``wordSplit`` helper, bypassing the CJK
    ``ALL_CANNOT_START`` handling in ``cjkFragSplit``.  We send CJK single-frag
    paragraphs through ``cjkFragSplit`` as well, so no line starts with a
    closing punctuation mark.
    """

    def breakLinesCJK(self, maxWidths):
        if not isinstance(maxWidths, (list, tuple)):
            maxWidths = [maxWidths]
        frags = self.frags
        text = getattr(frags[0], "text", "") if len(frags) == 1 else ""
        if (
            len(frags) == 1
            and not hasattr(frags[0], "cbDefn")
            and not self.style.endDots
            and text
            and any(ord(ch) >= 0x3000 for ch in text)
        ):
            _rl_paragraph._handleBulletWidth(self.bulletText, self.style, maxWidths)
            self.height = 0
            auto_leading = getattr(self, "autoLeading", getattr(self.style, "autoLeading", ""))
            calc_bounds = auto_leading not in ("", "off")
            return _kinsoku_cjk_split(frags, maxWidths, calc_bounds)
        return super().breakLinesCJK(maxWidths)


# 中文行首禁则的“成串”情况与行尾开括号：
#   * “）；” 这类连续收尾标点应一起悬挂，而不是把第二个标点挤到下一行行首；
#   * “（”““” 等开括号不能留在行尾，应连同后面的公式/文字一起换到下一行。
# ReportLab 自带的 cjkFragSplit 只处理单个悬挂标点，这里在它的算法上补两步。
_CJK_OPENERS = "（「『《【〔［“‘〈"


def _kinsoku_cjk_split(frags, maxWidths, calcBounds, encoding="utf8"):
    """ReportLab ``cjkFragSplit`` plus consecutive hanging and opener carry-over."""
    U = []
    for f in frags:
        text = f.text
        if isinstance(text, bytes):
            text = text.decode(encoding)
        if text:
            U.extend([_rl_paragraph.cjkU(t, f, encoding) for t in text])
        else:
            U.append(_rl_paragraph.cjkU(text, f, encoding))
    lines = []
    i = widthUsed = lineStartPos = 0
    maxWidth = maxWidths[0]
    nU = len(U)
    while i < nU:
        u = U[i]
        i += 1
        w = u.width
        if hasattr(w, "normalizedValue"):
            w._normalizer = maxWidth
            w = w.normalizedValue(maxWidth)
        widthUsed += w
        lineBreak = hasattr(u.frag, "lineBreak")
        endLine = (widthUsed > maxWidth + _rl_paragraph._FUZZ and widthUsed > 0) or lineBreak
        if endLine:
            extraSpace = maxWidth - widthUsed
            if not lineBreak:
                if ord(u) < 0x3000:
                    # 非中文片段（英文单词/公式）从边界处回退，避免从词中间断开。
                    limitCheck = (lineStartPos + i) >> 1
                    for j in range(i - 1, limitCheck, -1):
                        uj = U[j]
                        if uj and unicodedata.category(uj) == "Zs" or ord(uj) >= 0x3000:
                            k = j + 1
                            if k < i:
                                j = k + 1
                                extraSpace += sum(U[ii].width for ii in range(j, i))
                                w = U[k].width
                                u = U[k]
                                i = j
                                break
                # 若断行字符属于“不可行首”，先把它悬挂在本行行尾。
                if u not in _rl_paragraph.ALL_CANNOT_START and i > lineStartPos + 1:
                    i -= 1
                    extraSpace += w
                # 连续收尾标点：把后续同样不可行首的字符一并留在本行。
                if i > lineStartPos and i < nU and str(U[i - 1]) in _rl_paragraph.ALL_CANNOT_START:
                    j = i
                    while (
                        j < nU
                        and str(U[j]) in _rl_paragraph.ALL_CANNOT_START
                        and not hasattr(U[j].frag, "lineBreak")
                    ):
                        j += 1
                    i = j
                # 开括号不能留在行尾：把末尾连续的开括号推给下一行。
                while i > lineStartPos + 1 and str(U[i - 1]) in _CJK_OPENERS:
                    i -= 1
                widthUsed = sum(U[k].width for k in range(lineStartPos, i))
                extraSpace = maxWidth - widthUsed
            lines.append(
                _rl_paragraph.makeCJKParaLine(
                    U[lineStartPos:i], maxWidth, widthUsed, extraSpace, lineBreak, calcBounds
                )
            )
            try:
                maxWidth = maxWidths[len(lines)]
            except IndexError:
                maxWidth = maxWidths[-1]
            lineStartPos = i
            widthUsed = 0
    if widthUsed > 0:
        lines.append(
            _rl_paragraph.makeCJKParaLine(
                U[lineStartPos:], maxWidth, widthUsed, maxWidth - widthUsed, False, calcBounds
            )
        )
    return _rl_paragraph.ParaLines(kind=1, lines=lines)


# 所有段落（含多片段）统一走增强版 CJK 断行。
_rl_paragraph.cjkFragSplit = _kinsoku_cjk_split


# ---------------------------------------------------------------------------
# Page geometry, palette and fonts
# ---------------------------------------------------------------------------

PAGE_W, PAGE_H = A4
MARGIN_L = 58.0
MARGIN_R = 54.0
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R
FRAME_TOP = PAGE_H - 64.0
FRAME_BOTTOM = 56.0
FRAME_H = FRAME_TOP - FRAME_BOTTOM

NAVY = "#102B3F"
NAVY_SOFT = "#173A50"
INK = "#1D2B38"
BODY = "#263748"
MUTED = "#617283"
TEAL = "#0F766E"
TEAL_SOFT = "#E6F2F1"
GOLD = "#B9853C"
GOLD_LIGHT = "#E5C98F"
RED = "#A23B2A"
PAPER = "#FFFFFF"
CODE_BG = "#F6F8FA"
CODE_BORDER = "#DDE5EC"
TABLE_HEAD = "#1F4E79"
TABLE_ALT = "#F4F7FA"
TABLE_LINE = "#D9E2EB"
RULE = "#DCE4EC"

FONT_DIR = Path(r"C:\Windows\Fonts")
MPL_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def register_fonts() -> None:
    """Register the CJK, monospace and math fonts used by the PDF."""
    pdfmetrics.registerFont(TTFont("YaHei", str(FONT_DIR / "msyh.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("YaHeiBold", str(FONT_DIR / "msyhbd.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("SimSun", str(FONT_DIR / "simsun.ttc"), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("SimHei", str(FONT_DIR / "simhei.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(MPL_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(MPL_FONT_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(MPL_FONT_DIR / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFontFamily("YaHei", normal="YaHei", bold="YaHeiBold", italic="YaHei", boldItalic="YaHeiBold")
    pdfmetrics.registerFontFamily(
        "YaHeiBold", normal="YaHeiBold", bold="YaHeiBold", italic="YaHeiBold", boldItalic="YaHeiBold"
    )
    pdfmetrics.registerFontFamily("SimSun", normal="SimSun", bold="SimSun", italic="SimSun", boldItalic="SimSun")
    pdfmetrics.registerFontFamily(
        "DejaVuSans", normal="DejaVuSans", bold="DejaVuSans-Bold", italic="DejaVuSans-Oblique", boldItalic="DejaVuSans-Bold"
    )


def hx(value: str) -> HexColor:
    return HexColor(value)


def visible_len(markup: str) -> int:
    """Approximate the number of visible characters in a ReportLab markup string."""
    text = re.sub(r"<[^>]+>", "", markup)
    return len(html.unescape(text))


# ---------------------------------------------------------------------------
# LaTeX -> ReportLab inline markup (for inline formulas and fallbacks)
# ---------------------------------------------------------------------------

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "omicron": "ο", "pi": "π", "varpi": "ϖ",
    "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ", "upsilon": "υ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

_SYMBOLS = {
    "times": "×", "cdot": "·", "pm": "±", "mp": "∓", "div": "÷", "geq": "≥", "ge": "≥",
    "leq": "≤", "le": "≤", "neq": "≠", "ne": "≠", "approx": "≈", "equiv": "≡", "sim": "∼",
    "propto": "∝", "in": "∈", "notin": "∉", "ni": "∋", "subseteq": "⊆", "subset": "⊂",
    "supseteq": "⊇", "supset": "⊃", "cup": "∪", "cap": "∩", "setminus": "∖",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "rightarrow": "→", "to": "→",
    "leftarrow": "←", "gets": "←", "leftrightarrow": "↔", "mapsto": "↦", "uparrow": "↑",
    "downarrow": "↓", "infty": "∞", "partial": "∂", "nabla": "∇", "ldots": "…", "dots": "…",
    "cdots": "⋯", "vdots": "⋮", "ddots": "⋱", "mid": "|", "top": "⊤", "bot": "⊥",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "langle": "⟨", "rangle": "⟩",
    "forall": "∀", "exists": "∃", "neg": "¬", "land": "∧", "lor": "∨", "oplus": "⊕",
    "otimes": "⊗", "perp": "⊥", "parallel": "∥", "star": "⋆", "ast": "∗", "prime": "′",
    "sum": "Σ", "prod": "Π", "int": "∫", "oint": "∮", "bigcup": "⋃", "bigcap": "⋂",
}

_BLACKBOARD = {"R": "ℝ", "E": "𝔼", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "P": "ℙ", "1": "𝟙"}

_ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304",
            "tilde": "\u0303", "widetilde": "\u0303", "dot": "\u0307", "vec": "\u20d7"}

_FUNCTIONS = {
    "exp", "ln", "log", "lg", "sin", "cos", "tan", "tanh", "sinh", "cosh", "max", "min",
    "arg", "lim", "sup", "inf", "det", "dim", "deg", "Pr", "gcd", "mod",
}

_SPACES = {"quad": "\u2003", "qquad": "\u2003\u2003", "enspace": "\u2002", "thinspace": "\u2009"}


def _read_group(s: str, i: int) -> tuple[str, int]:
    """Read a balanced ``{...}`` group starting at s[i] == '{'."""
    depth = 0
    j = i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    return s[i + 1 :], len(s)


def _read_arg(s: str, i: int) -> tuple[str, int]:
    """Read one LaTeX argument: a group, a command or one character."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        return _read_group(s, i)
    if s[i] == "\\":
        j = i + 1
        if j < len(s) and s[j].isalpha():
            while j < len(s) and s[j].isalpha():
                j += 1
        else:
            j += 1
        return s[i:j], j
    return s[i], i + 1


def _combine_accent(inner: str, mark: str) -> str:
    m = re.match(r"((?:<[^>]+>)*)(.)", inner)
    if m:
        return m.group(1) + m.group(2) + mark + inner[m.end() :]
    return inner + mark


class _Latex:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def parse(self, s: str) -> str:
        out: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            c = s[i]
            if c == "\\":
                if i + 1 < n and not s[i + 1].isalpha():
                    sym = s[i + 1]
                    i += 2
                    if sym in {"\\", "|"}:
                        out.append("‖")
                    elif sym in {",", ";", ":", " ", "!"}:
                        out.append(" ")
                    elif sym == "{":
                        out.append("{")
                    elif sym == "}":
                        out.append("}")
                    elif sym in {"%", "$", "#", "&", "_"}:
                        out.append("&amp;" if sym == "&" else sym)
                    else:
                        out.append(html.escape(sym, quote=False))
                    continue
                j = i + 1
                while j < n and s[j].isalpha():
                    j += 1
                name = s[i + 1 : j]
                i = j
                if name in _GREEK:
                    out.append(_GREEK[name])
                elif name in _SYMBOLS:
                    out.append(_SYMBOLS[name])
                elif name in _FUNCTIONS:
                    out.append(name)
                elif name == "frac" or name == "dfrac" or name == "tfrac":
                    a, i = _read_arg(s, i)
                    b, i = _read_arg(s, i)
                    am = self.parse(a)
                    bm = self.parse(b)
                    ap = html.unescape(re.sub(r"<[^>]+>", "", am))
                    bp = html.unescape(re.sub(r"<[^>]+>", "", bm))
                    a_wrap = len(ap) > 1 and (bool(re.search(r"[+\-−=,×·/]", ap)) or len(ap) > 4)
                    b_wrap = len(bp) > 1 and (bool(re.search(r"[+\-−=,×·/]", bp)) or len(bp) > 3)
                    out.append(("(" if a_wrap else "") + am + (")" if a_wrap else ""))
                    out.append("/")
                    out.append(("(" if b_wrap else "") + bm + (")" if b_wrap else ""))
                elif name == "sqrt":
                    root = ""
                    if i < n and s[i] == "[":
                        k = s.find("]", i)
                        if k != -1:
                            root = self.parse(s[i + 1 : k])
                            i = k + 1
                    a, i = _read_arg(s, i)
                    am = self.parse(a)
                    idx = f"<super>{root}</super>" if root else ""
                    out.append(f"{idx}√({am})")
                elif name in _ACCENTS:
                    a, i = _read_arg(s, i)
                    out.append(_combine_accent(self.parse(a), _ACCENTS[name]))
                elif name in {"mathbb", "mathcal", "mathscr"}:
                    a, i = _read_arg(s, i)
                    if name == "mathbb":
                        out.append("".join(_BLACKBOARD.get(ch, ch) for ch in a))
                    else:
                        out.append(self.parse(a))
                elif name in {"mathrm", "mathsf", "mathtt", "mathit", "mathbf", "boldsymbol", "bm"}:
                    a, i = _read_arg(s, i)
                    inner = self.parse(a)
                    if name in {"mathbf", "boldsymbol", "bm"}:
                        out.append(f"<b>{inner}</b>")
                    else:
                        out.append(inner)
                elif name == "operatorname":
                    a, i = _read_arg(s, i)
                    out.append(self.parse(a).replace(" ", ""))
                elif name in {"text", "textrm", "textit", "textbf", "mbox"}:
                    a, i = _read_arg(s, i)
                    inner = html.escape(a, quote=False).replace(" ", "\u00a0")
                    if name == "textbf":
                        inner = f"<b>{inner}</b>"
                    out.append(f'<font name="YaHei">{inner}</font>')
                elif name in {"left", "right", "big", "Big", "bigg", "Bigg", "middle"}:
                    if i < n and s[i] == ".":
                        i += 1
                elif name in {"limits", "nolimits", "displaystyle", "textstyle", "scriptstyle",
                              "scriptscriptstyle", "rm", "it", "bf", "sf", "tt", "cal"}:
                    pass
                elif name in _SPACES:
                    out.append(_SPACES[name])
                elif name in {"begin", "end"}:
                    a, i = _read_arg(s, i)
                    if name == "begin":
                        env = a.strip().rstrip("*")
                        if env == "pmatrix":
                            out.append("(")
                        elif env == "bmatrix":
                            out.append("[")
                        elif env == "cases":
                            out.append("{")
                elif name in {"hline", "phantom", "label", "tag", "nonumber", "notag"}:
                    if name in {"phantom", "label", "tag"}:
                        _, i = _read_arg(s, i)
                elif name == "not":
                    pass
                else:
                    self.warnings.append(name)
                    # Graceful fallback: print the command name without the backslash.
                    # If it was used like a macro with a braced argument, keep the text.
                    out.append(name)
            elif c == "{":
                group, i = _read_group(s, i)
                out.append(self.parse(group))
            elif c == "}":
                i += 1
            elif c in "_^":
                arg, i = _read_arg(s, i + 1)
                body = self.parse(arg)
                tag = "sub" if c == "_" else "super"
                out.append(f"<{tag}>{body}</{tag}>")
            elif c == "&":
                out.append(" ")
                i += 1
            elif c == "~":
                out.append("\u00a0")
                i += 1
            elif c == "'":
                out.append("′")
                i += 1
            elif c == "<":
                out.append("&lt;")
                i += 1
            elif c == ">":
                out.append("&gt;")
                i += 1
            elif c == " ":
                i += 1
            else:
                out.append(html.escape(c, quote=False))
                i += 1
        return "".join(out)


def latex_to_markup(formula: str, size: Optional[float] = None, color: Optional[str] = None) -> str:
    """Convert a LaTeX math fragment into ReportLab Paragraph markup."""
    body = _Latex().parse(formula.strip())
    # 公式里的中文（如 \text{召回率}、\frac{命中数}{全部问题数}）DejaVu Sans 没有字形，
    # 按标签切开，只把中文片段交给微软雅黑，其余数学符号仍用 DejaVu Sans。
    pieces = re.split(r"(<[^>]+>)", body)
    for idx, piece in enumerate(pieces):
        if piece and not piece.startswith("<"):
            pieces[idx] = re.sub(r"[\u3000-\u9fff\uff00-\uffef]+", r'<font name="YaHei">\g<0></font>', piece)
    body = "".join(pieces)
    attrs = ' name="DejaVuSans"'
    if size is not None:
        attrs += f' size="{size}"'
    if color is not None:
        attrs += f' color="{color}"'
    return f"<font{attrs}>{body}</font>"


def latex_to_plain(formula: str) -> str:
    markup = latex_to_markup(formula)
    text = re.sub(r"<[^>]+>", "", markup)
    return html.unescape(text)


# ---------------------------------------------------------------------------
# Inline Markdown
# ---------------------------------------------------------------------------

_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")

# 这些数学符号在中文字体（微软雅黑）里没有字形，但在 DejaVu Sans 里有；
# 正文里遇到时单独切到 DejaVu Sans，避免变成空字形。
_PROSE_FALLBACK_CHARS = "ℒ∇⊂⟨⟩−"


def _escape_prose(segment: str, math_size: float, color: str) -> str:
    """Escape prose text and route unsupported math symbols to DejaVu Sans."""
    escaped = html.escape(segment, quote=False)
    for ch in _PROSE_FALLBACK_CHARS:
        if ch in escaped:
            escaped = escaped.replace(
                ch,
                f'<font name="DejaVuSans" size="{math_size}" color="{color}">{ch}</font>',
            )
    return escaped


def inline_md(
    text: str,
    math_size: float = 10.2,
    code_size: float = 9.4,
    white: bool = False,
) -> str:
    """Convert inline Markdown (bold, italic, code, links, $math$) to markup."""
    code_color = "#FFFFFF" if white else "#9A3F1F"
    link_color = "#FFFFFF" if white else "#1F5FA8"
    formula_color = "#FFFFFF" if white else "#162E42"
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "*" and i + 1 < n and text[i + 1] == "*":
            end = text.find("**", i + 2)
            if end != -1:
                out.append("<b>" + inline_md(text[i + 2 : end], math_size, code_size, white) + "</b>")
                i = end + 2
                continue
            out.append("**")
            i += 2
            continue
        if c == "*":
            end = text.find("*", i + 1)
            if end != -1 and end > i + 1 and not text[i + 1].isspace():
                out.append("<i>" + inline_md(text[i + 1 : end], math_size, code_size, white) + "</i>")
                i = end + 1
                continue
        if c == "`":
            end = text.find("`", i + 1)
            if end != -1:
                code = text[i + 1 : end].replace("\n", " ")
                out.append(
                    f'<font name="SimSun" size="{code_size}" color="{code_color}">'
                    + html.escape(code, quote=False)
                    + "</font>"
                )
                i = end + 1
                continue
        if c == "$":
            # Inline math: find the next unescaped dollar on the same line.
            j = i + 1
            while j < n:
                if text[j] == "$" and text[j - 1] != "\\":
                    break
                j += 1
            if j < n and j > i + 1:
                formula = text[i + 1 : j].strip()
                if formula and "\n" not in formula:
                    out.append(latex_to_markup(formula, size=math_size, color=formula_color))
                    i = j + 1
                    continue
        if c == "[":
            m = _LINK_RE.match(text, i)
            if m:
                label, url = m.group(1), m.group(2)
                url = url.replace("&", "&amp;")
                out.append(
                    f'<link href="{url}"><font color="{link_color}"><u>'
                    + inline_md(label, math_size, code_size, white)
                    + "</u></font></link>"
                )
                i = m.end()
                continue
        if c == "<":
            allowed = ("<sub>", "</sub>", "<super>", "</super>")
            tag = next((t for t in allowed if text.startswith(t, i)), None)
            if tag is not None:
                out.append(tag)
                i += len(tag)
                continue
        if c == "\n":
            out.append(" ")
            i += 1
            continue
        if c in "&<>":
            out.append({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c])
            i += 1
            continue
        # Accumulate plain characters.
        j = i + 1
        while j < n and text[j] not in "*`$[&<>\n":
            j += 1
        out.append(_escape_prose(text[i:j], math_size, formula_color))
        i = j
    return "".join(out)


def smart_join(lines: Sequence[str]) -> str:
    """Join soft-wrapped Markdown paragraph lines without inserting spaces in CJK."""
    text = ""
    for raw in lines:
        part = raw.strip()
        if not part:
            continue
        if not text:
            text = part
        elif re.search(r"[\u3000-\u9fff\uff00-\uffef]$", text) or re.match(
            r"[\u3000-\u9fff\uff00-\uffef，。；：、！？）》」』”’]", part
        ):
            text += part
        else:
            text += " " + part
    return text


# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------


def make_styles() -> dict[str, ParagraphStyle]:
    styles: dict[str, ParagraphStyle] = {}
    styles["Body"] = ParagraphStyle(
        "Body", fontName="YaHei", fontSize=10.4, leading=17.6, textColor=BODY,
        alignment=TA_LEFT, wordWrap="CJK", spaceBefore=0, spaceAfter=6.4,
    )
    styles["Lead"] = ParagraphStyle(
        "Lead", parent=styles["Body"], fontSize=10.8, leading=18.4, textColor=INK, spaceAfter=7.5,
    )
    styles["H2"] = ParagraphStyle(
        "H2", fontName="YaHeiBold", fontSize=14.0, leading=20.5, textColor="#132F46",
        wordWrap="CJK", spaceBefore=15.0, spaceAfter=6.5, keepWithNext=1,
    )
    styles["H3"] = ParagraphStyle(
        "H3", fontName="YaHeiBold", fontSize=11.0, leading=16.5, textColor="#0E5A63",
        wordWrap="CJK", spaceBefore=10.0, spaceAfter=3.8, keepWithNext=1,
    )
    styles["H4"] = ParagraphStyle(
        "H4", fontName="YaHeiBold", fontSize=10.2, leading=15.5, textColor="#1C4055",
        wordWrap="CJK", spaceBefore=6.0, spaceAfter=2.6, keepWithNext=1,
    )
    styles["PartSub"] = ParagraphStyle(
        "PartSub", fontName="YaHeiBold", fontSize=12.4, leading=18.0, textColor="#133A50",
        wordWrap="CJK", spaceBefore=10.5, spaceAfter=4.0, keepWithNext=1,
    )
    styles["PartBody"] = ParagraphStyle(
        "PartBody", fontName="YaHei", fontSize=10.4, leading=17.5, textColor=BODY,
        wordWrap="CJK", spaceAfter=5.0,
    )
    styles["PartLabel"] = ParagraphStyle(
        "PartLabel", fontName="YaHeiBold", fontSize=8.8, leading=12.0, textColor=GOLD,
        wordWrap="CJK", spaceBefore=8.0, spaceAfter=2.0, keepWithNext=1,
    )
    styles["PartCard"] = ParagraphStyle(
        "PartCard", fontName="YaHei", fontSize=9.7, leading=15.0, textColor=INK, wordWrap="CJK",
    )
    styles["CodeCaption"] = ParagraphStyle(
        "CodeCaption", fontName="YaHeiBold", fontSize=8.4, leading=11.5, textColor="#526579",
        wordWrap="CJK", spaceBefore=4.0, spaceAfter=2.5, keepWithNext=1,
    )
    styles["TableCell"] = ParagraphStyle(
        "TableCell", fontName="YaHei", fontSize=8.9, leading=14.0, textColor=INK, wordWrap="CJK",
    )
    styles["TableHead"] = ParagraphStyle(
        "TableHead", fontName="YaHeiBold", fontSize=8.9, leading=13.2, textColor="#FFFFFF", wordWrap="CJK",
    )
    styles["Quote"] = ParagraphStyle(
        "Quote", fontName="YaHei", fontSize=9.7, leading=16.0, textColor="#40566A",
        wordWrap="CJK", leftIndent=2, rightIndent=2, spaceAfter=0,
    )
    styles["TOC0"] = ParagraphStyle(
        "TOC0", fontName="YaHeiBold", fontSize=11.2, leading=21.5, textColor=NAVY,
        wordWrap="CJK", spaceBefore=9.0, spaceAfter=0.0, leftIndent=0,
    )
    styles["TOC1"] = ParagraphStyle(
        "TOC1", fontName="YaHei", fontSize=10.0, leading=18.2, textColor="#1D3448",
        wordWrap="CJK", spaceBefore=2.4, spaceAfter=0.0, leftIndent=15,
    )
    styles["TOC2"] = ParagraphStyle(
        "TOC2", fontName="YaHei", fontSize=8.9, leading=14.8, textColor="#5B6E81",
        wordWrap="CJK", spaceBefore=0.0, spaceAfter=0.0, leftIndent=32,
    )
    styles["TitleKicker"] = ParagraphStyle(
        "TitleKicker", fontName="YaHeiBold", fontSize=8.8, leading=12.0, textColor=GOLD,
        wordWrap="CJK", spaceAfter=0,
    )
    styles["Title"] = ParagraphStyle(
        "Title", fontName="YaHeiBold", fontSize=35.0, leading=46.0, textColor=NAVY,
        wordWrap="CJK", spaceAfter=0,
    )
    styles["Subtitle"] = ParagraphStyle(
        "Subtitle", fontName="YaHei", fontSize=17.0, leading=26.0, textColor="#3D586C",
        wordWrap="CJK", spaceAfter=0,
    )
    styles["TitleBody"] = ParagraphStyle(
        "TitleBody", fontName="YaHei", fontSize=10.6, leading=19.0, textColor="#344B5E",
        wordWrap="CJK", spaceAfter=0,
    )
    styles["StatNum"] = ParagraphStyle(
        "StatNum", fontName="YaHeiBold", fontSize=22.0, leading=27.0, textColor=NAVY,
        alignment=TA_CENTER, spaceAfter=0,
    )
    styles["StatLabel"] = ParagraphStyle(
        "StatLabel", fontName="YaHei", fontSize=8.4, leading=12.5, textColor=MUTED,
        alignment=TA_CENTER, wordWrap="CJK", spaceAfter=0,
    )
    styles["CardTitle"] = ParagraphStyle(
        "CardTitle", fontName="YaHeiBold", fontSize=10.2, leading=15.0, textColor=NAVY,
        wordWrap="CJK", spaceAfter=2,
    )
    styles["CardBody"] = ParagraphStyle(
        "CardBody", fontName="YaHei", fontSize=9.2, leading=15.2, textColor="#3A4E60",
        wordWrap="CJK", spaceAfter=1,
    )
    styles["CardHint"] = ParagraphStyle(
        "CardHint", fontName="YaHei", fontSize=8.2, leading=12.8, textColor=MUTED, wordWrap="CJK",
    )
    styles["GoalText"] = ParagraphStyle(
        "GoalText", fontName="YaHei", fontSize=9.7, leading=16.0, textColor="#294657",
        wordWrap="CJK", spaceAfter=2.0,
    )
    styles["GoalHint"] = ParagraphStyle(
        "GoalHint", fontName="YaHei", fontSize=8.7, leading=14.2, textColor="#5E7284",
        wordWrap="CJK", spaceAfter=0,
    )
    styles["FallbackFormula"] = ParagraphStyle(
        "FallbackFormula", fontName="YaHei", fontSize=10.5, leading=17.0, textColor=INK,
        alignment=TA_CENTER, wordWrap="CJK",
    )
    styles["DisplayHeading"] = ParagraphStyle(
        "DisplayHeading", fontName="YaHeiBold", fontSize=25.0, leading=34.0, textColor=NAVY,
        wordWrap="CJK", spaceAfter=0,
    )
    return styles


STYLES = make_styles()


# ---------------------------------------------------------------------------
# Custom flowables
# ---------------------------------------------------------------------------


class TOCEntry:
    def __init__(self, level: int, text: str, key: str):
        self.toc_level = level
        self.toc_text = text
        self.toc_key = key


class TOCMarker(TOCEntry, Flowable):
    """Invisible zero-height anchor that emits a TOC entry and outline bookmark."""

    def __init__(self, level: int, text: str, key: str):
        TOCEntry.__init__(self, level, text, key)
        Flowable.__init__(self)
        self.width = 0
        self.height = 0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        return (0.0, 0.0)

    def draw(self) -> None:
        pass

    def split(self, aw: float, ah: float) -> list:
        return []


class HeadingParagraph(TOCEntry, Paragraph):
    """A section heading that can register itself in the TOC."""

    def __init__(self, markup: str, style: ParagraphStyle, level: int, text: str, key: str):
        TOCEntry.__init__(self, level, text, key)
        Paragraph.__init__(self, markup, style)


class PartBanner(TOCEntry, Flowable):
    """Full-width part opener banner."""

    def __init__(self, number: int, label: str, title: str, subtitle: str, accent: str, key: str, toc_text: str):
        TOCEntry.__init__(self, 0, toc_text, key)
        Flowable.__init__(self)
        self.number = number
        self.label = label
        self.title = title
        self.subtitle = subtitle
        self.accent = accent
        self.height = 132.0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        return (aw, self.height)

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        p = cv.beginPath()
        p.roundRect(0, 0, w, h, 7)
        cv.clipPath(p, stroke=0, fill=0)
        cv.setFillColor(hx(NAVY))
        cv.rect(0, 0, w, h, stroke=0, fill=1)
        # subtle right-side arcs
        cv.setStrokeColor(hx("#1C455C"))
        cv.setLineWidth(1.2)
        for r in (64, 98, 132):
            cv.circle(w - 34, -2, r, stroke=1, fill=0)
        cv.setFillColor(hx(self.accent))
        cv.rect(0, 0, 5.0, h, stroke=0, fill=1)
        cv.setFillColor(hx(GOLD_LIGHT))
        cv.setFont("YaHeiBold", 9.0)
        cv.drawString(25, h - 29, f"PART {self.number:02d}　/　{self.label}")
        cv.setFillColor(hx("#FFFFFF"))
        title_size = 27.0
        while pdfmetrics.stringWidth(self.title, "YaHeiBold", title_size) > w - 150 and title_size > 19:
            title_size -= 1
        cv.setFont("YaHeiBold", title_size)
        cv.drawString(24, h - 70, self.title)
        cv.setFillColor(hx("#B9D0DD"))
        cv.setFont("YaHei", 9.8)
        cv.drawString(25, h - 94, self.subtitle)
        cv.setFillColor(hx(self.accent))
        cv.rect(25, h - 105, 42, 2.0, stroke=0, fill=1)
        cv.setFillColor(hx("#214B60"))
        cv.setFont("YaHeiBold", 64)
        num = f"{self.number:02d}"
        cv.drawRightString(w - 26, 13, num)
        cv.restoreState()


class ChapterBanner(Flowable):
    """Chapter opener: kicker, title, large ghost number and a fine rule."""

    def __init__(self, code: str, title: str, part_label: str, accent: str, nb_path: str):
        Flowable.__init__(self)
        self.code = code
        self.title = title
        self.part_label = part_label
        self.accent = accent
        self.nb_path = nb_path
        self.height = 106.0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        return (aw, self.height)

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        # large ghost number at right
        cv.setFillColor(hx("#EAF0F5"))
        cv.setFont("YaHeiBold", 70)
        cv.drawRightString(w + 2, 8, self.code)
        cv.setFillColor(hx(self.accent))
        cv.setFont("YaHeiBold", 8.8)
        kicker = f"{self.part_label}　/　第 {self.code} 课"
        cv.drawString(0, h - 13, kicker)
        size = 23.5
        while pdfmetrics.stringWidth(self.title, "YaHeiBold", size) > w - 105 and size > 17:
            size -= 1
        cv.setFillColor(hx(NAVY))
        cv.setFont("YaHeiBold", size)
        cv.drawString(0, h - 46, self.title)
        cv.setStrokeColor(hx(RULE))
        cv.setLineWidth(0.7)
        cv.line(0, h - 64, w, h - 64)
        cv.setFillColor(hx(self.accent))
        cv.rect(0, h - 65.2, 54, 2.4, stroke=0, fill=1)
        cv.setFillColor(hx(MUTED))
        cv.setFont("YaHei", 8.0)
        cv.drawString(0, h - 82, f"对应本地讲义　Course/{self.code}.ipynb　·　先读讲解，再运行代码，最后独立练习")
        cv.restoreState()


class AppendixBanner(TOCEntry, Flowable):
    """Appendix title banner."""

    def __init__(self, letter: str, title: str, subtitle: str, key: str, toc_text: str):
        TOCEntry.__init__(self, 0, toc_text, key)
        Flowable.__init__(self)
        self.letter = letter
        self.title = title
        self.subtitle = subtitle
        self.height = 120.0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        return (aw, self.height)

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        cv.setFillColor(hx("#F3F8F8"))
        cv.roundRect(0, 0, w, h, 6, stroke=0, fill=1)
        cv.setFillColor(hx(TEAL))
        cv.rect(0, 0, 5, h, stroke=0, fill=1)
        cv.setFillColor(hx("#E0EFED"))
        cv.setFont("YaHeiBold", 72)
        cv.drawRightString(w - 20, 4, self.letter)
        cv.setFillColor(hx(TEAL))
        cv.setFont("YaHeiBold", 8.8)
        cv.drawString(24, h - 27, f"APPENDIX {self.letter}　/　附录 {self.letter}")
        cv.setFillColor(hx(NAVY))
        cv.setFont("YaHeiBold", 25)
        cv.drawString(23, h - 64, self.title)
        cv.setFillColor(hx("#51697B"))
        cv.setFont("YaHei", 9.6)
        cv.drawString(24, h - 89, self.subtitle)
        cv.restoreState()


class FrontBanner(Flowable):
    def __init__(self, kicker: str, title: str, subtitle: str):
        Flowable.__init__(self)
        self.kicker = kicker
        self.title = title
        self.subtitle = subtitle
        self.height = 112.0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        return (aw, self.height)

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        cv.setFillColor(hx("#FBF8F2"))
        cv.roundRect(0, 0, w, h, 6, stroke=0, fill=1)
        cv.setFillColor(hx(GOLD))
        cv.rect(0, 0, 5, h, stroke=0, fill=1)
        cv.setFillColor(hx(GOLD))
        cv.setFont("YaHeiBold", 8.8)
        cv.drawString(24, h - 27, self.kicker)
        cv.setFillColor(hx(NAVY))
        cv.setFont("YaHeiBold", 25)
        cv.drawString(23, h - 64, self.title)
        cv.setFillColor(hx("#5C6D7C"))
        cv.setFont("YaHei", 9.6)
        cv.drawString(24, h - 89, self.subtitle)
        cv.restoreState()


def _pygments_lines(code: str, language: str) -> list[list[tuple[str, str]]]:
    """Tokenise source into visual lines of (text, colour) runs."""
    colors = {
        "comment": "#6B7C8E",
        "string": "#8A5A16",
        "keyword": "#6B3FA0",
        "number": "#A14322",
        "function": "#0B6170",
        "builtin": "#0B6170",
        "operator": "#34495B",
        "default": "#1F2D3A",
    }

    def color_for(ttype) -> str:
        if ttype in Token.Comment:
            return colors["comment"]
        if ttype in Token.String:
            return colors["string"]
        if ttype in Token.Keyword:
            return colors["keyword"]
        if ttype in Token.Number:
            return colors["number"]
        if ttype in Token.Name.Function or ttype in Token.Name.Class:
            return colors["function"]
        if ttype in Token.Name.Builtin:
            return colors["builtin"]
        if ttype in Token.Name.Decorator:
            return colors["function"]
        if ttype in Token.Operator or ttype in Token.Punctuation:
            return colors["operator"]
        return colors["default"]

    lang = (language or "text").strip().lower()
    try:
        if lang in {"python", "py", "python3"}:
            lexer = PythonLexer(stripnl=False, ensurenl=False)
        elif lang in {"", "text", "txt", "plain"}:
            lexer = TextLexer(stripnl=False, ensurenl=False)
        else:
            lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
    except Exception:
        lexer = TextLexer(stripnl=False, ensurenl=False)
    # 宋体没有 U+2212“−”字形；代码注释里的数学减号统一换成等价的 ASCII 连字符。
    code = code.replace("\t", "    ").replace("\r\n", "\n").replace("\r", "\n").replace("−", "-")
    lines: list[list[tuple[str, str]]] = [[]]
    for ttype, value in lex(code, lexer):
        col = color_for(ttype)
        parts = value.split("\n")
        for idx, part in enumerate(parts):
            if idx > 0:
                lines.append([])
            if part:
                lines[-1].append((part, col))
    # drop a trailing empty line produced by a final newline
    if len(lines) > 1 and not lines[-1]:
        lines.pop()
    return lines


class CodeBlock(Flowable):
    """A borderless, syntax-coloured fixed-font code card with safe splitting."""

    FONT = "SimSun"
    BASE_SIZE = 8.0
    LEADING = 11.9
    PAD_TOP = 9.5
    PAD_BOTTOM = 8.5
    PAD_LEFT = 13.0
    PAD_RIGHT = 8.0

    def __init__(self, code: str, language: str = "python"):
        Flowable.__init__(self)
        self.code = code.expandtabs(4)
        self.language = language
        self.lines = _pygments_lines(code, language)
        if not self.lines:
            self.lines = [[("", "#1F2D3A")]]
        max_w = 0.0
        for line in self.lines:
            w = sum(pdfmetrics.stringWidth(txt, self.FONT, self.BASE_SIZE) for txt, _ in line)
            max_w = max(max_w, w)
        self.font_size = self.BASE_SIZE
        self.leading = self.LEADING
        self.available_text_w = CONTENT_W - self.PAD_LEFT - self.PAD_RIGHT
        if max_w > self.available_text_w:
            scale = self.available_text_w / max_w
            self.font_size = max(6.4, self.BASE_SIZE * scale)
            self.leading = 11.45 if self.font_size < 7.6 else self.LEADING

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        self.height = len(self.lines) * self.leading + self.PAD_TOP + self.PAD_BOTTOM
        return (aw, self.height)

    def split(self, aw: float, ah: float) -> list:
        if self.height <= ah:
            return []
        fit = int((ah - self.PAD_TOP - self.PAD_BOTTOM) // self.leading)
        if fit < 4 or fit >= len(self.lines):
            return []
        first = CodeBlock(self.code, self.language)
        first.lines = self.lines[:fit]
        second = CodeBlock(self.code, self.language)
        second.lines = self.lines[fit:]
        # preserve the computed font size across both halves
        for part in (first, second):
            part.font_size = self.font_size
            part.leading = self.leading
        second.PAD_TOP = 4.0
        return [first, second]

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        cv.setFillColor(hx(CODE_BG))
        cv.setStrokeColor(hx(CODE_BORDER))
        cv.setLineWidth(0.5)
        cv.roundRect(0, 0, w, h, 4.5, stroke=1, fill=1)
        cv.setFillColor(hx("#2B8A80"))
        cv.roundRect(0, 2.0, 2.8, h - 4.0, 1.2, stroke=0, fill=1)
        cv.setFont(self.FONT, self.font_size)
        y = h - self.PAD_TOP - self.leading + 2.6
        for line in self.lines:
            x = self.PAD_LEFT
            for txt, col in line:
                cv.setFillColor(hx(col))
                cv.drawString(x, y, txt)
                x += pdfmetrics.stringWidth(txt, self.FONT, self.font_size)
            y -= self.leading
        cv.restoreState()


class FormulaImage(Flowable):
    def __init__(self, path: str, width: float, height: float):
        Flowable.__init__(self)
        self.path = path
        self.img_w = width
        self.img_h = height
        self.space_before = 4.0
        self.space_after = 6.0

    def wrap(self, aw: float, ah: float) -> tuple[float, float]:
        self.width = aw
        self.height = self.img_h + 15.0
        return (aw, self.height)

    def draw(self) -> None:
        cv = self.canv
        w, h = self.width, self.height
        cv.saveState()
        cv.setFillColor(hx("#F7FAFC"))
        cv.roundRect(0, 0, w, h, 4, stroke=0, fill=1)
        x = (w - self.img_w) / 2.0
        y = (h - self.img_h) / 2.0
        cv.drawImage(self.path, x, y, width=self.img_w, height=self.img_h, mask="auto")
        cv.restoreState()


class FormulaRenderer:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, tuple[Optional[str], float, float]] = {}
        self.failures: list[str] = []
        plt.rcParams["mathtext.fontset"] = "dejavusans"

    @staticmethod
    def _mathtext_source(latex: str) -> Optional[str]:
        expr = latex.strip()
        if re.search(r"[\u3000-\u9fff]", expr):
            return None
        expr = re.sub(r"\\operatorname\*?\{([^{}]*)\}", r"\\mathrm{\1}", expr)
        expr = re.sub(r"\\rm\s+([A-Za-z]+)", r"\\mathrm{\1}", expr)
        expr = expr.replace("\\mathsf{", "\\mathrm{").replace("\\text{", "\\mathrm{").replace("\\mbox{", "\\mathrm{")
        # matplotlib 的 mathtext 不支持 TeX 的 \over；改写成等价的 \frac{a}{b}。
        # 根号里带 \over 的写法分母可能还有嵌套花括号，单独处理。
        expr = re.sub(
            r"\\sqrt\[([^\]]+)\]\{1\\over\s+P\(([^)]*)\)\}",
            r"\\sqrt[\1]{\\frac{1}{P(\2)}}",
            expr,
        )
        expr = re.sub(r"\{([^{}]*?)\\over\s*([^{}]*?)\}", r"\\frac{\1}{\2}", expr)
        expr = expr.replace("\\mid", "\\vert").replace("\\top", "\\top")
        return expr

    def render(self, latex: str) -> tuple[Optional[str], float, float]:
        key = latex.strip()
        if key in self.cache:
            return self.cache[key]
        expr = self._mathtext_source(key)
        if expr is None:
            self.cache[key] = (None, 0.0, 0.0)
            return self.cache[key]
        digest = re.sub(r"[^A-Za-z0-9]", "", key)[:24] or "formula"
        safe = f"formula_{digest}_{abs(hash(key)) % 100000:05d}.png"
        path = self.out_dir / safe
        try:
            fig = plt.figure(figsize=(0.01, 0.01))
            fig.text(0, 0, f"${expr}$", fontsize=13.2, color="#172B3A")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.045, transparent=True)
            plt.close(fig)
            with PILImage.open(path) as im:
                px_w, px_h = im.size
            w_pt = px_w * 72.0 / 300.0
            h_pt = px_h * 72.0 / 300.0
            max_w = CONTENT_W - 30.0
            if w_pt > max_w:
                factor = max_w / w_pt
                w_pt *= factor
                h_pt *= factor
            self.cache[key] = (str(path), w_pt, h_pt)
        except Exception:
            self.failures.append(key)
            self.cache[key] = (None, 0.0, 0.0)
        return self.cache[key]

    def flowables(self, latex: str) -> list:
        path, w, h = self.render(latex)
        if path:
            return [Spacer(1, 2.0), FormulaImage(path, w, h), Spacer(1, 4.0)]
        markup = latex_to_markup(latex, size=11.0)
        p = Paragraph(markup, STYLES["FallbackFormula"])
        box = Table([[p]], colWidths=[CONTENT_W])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), hx("#F7FAFC")),
                    ("BOX", (0, 0), (-1, -1), 0.4, hx(CODE_BORDER)),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        return [Spacer(1, 3.0), box, Spacer(1, 7.0)]


# ---------------------------------------------------------------------------
# Markdown block parser
# ---------------------------------------------------------------------------


@dataclass
class RenderContext:
    mode: str  # chapter | part | guide | appendix
    accent: str = TEAL
    key_prefix: str = ""
    toc_level_h2: int = 2
    example_counter: int = 0


_ORDERED_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_FENCE_RE = re.compile(r"^```\s*([A-Za-z0-9_+-]*)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


def _is_block_start(lines: Sequence[str], i: int) -> bool:
    s = lines[i].strip()
    if not s:
        return True
    if s.startswith("```") or s.startswith("## ") or s.startswith("### ") or s.startswith("# "):
        return True
    if s.startswith("$$") or s.startswith("> ") or s == ">":
        return True
    if s.startswith("|") and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1]):
        return True
    if _ORDERED_RE.match(lines[i]) or _BULLET_RE.match(lines[i]):
        return True
    if s in {"---", "***", "___"}:
        return True
    return False


def _split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # Allow escaped pipes, though the house style avoids them.
    cells = re.split(r"(?<!\\)\|", s)
    return [c.strip().replace("\\|", "|") for c in cells]


def _auto_col_ratios(rows: Sequence[Sequence[str]], ncols: int, header: Sequence[str]) -> list[float]:
    def dw(s: str) -> int:
        plain = html.unescape(re.sub(r"<[^>]+>", "", s))
        return sum(2 if ord(ch) > 0x2E7F else 1 for ch in plain)

    htxt = " ".join(header)
    if ncols == 4 and ("德语" in htxt or "德文" in htxt):
        return [0.19, 0.22, 0.13, 0.46]
    if ncols == 3 and "时间" in htxt:
        return [0.15, 0.37, 0.48]
    if ncols == 3 and "德语" in htxt:
        return [0.31, 0.27, 0.42]
    if ncols == 2 and ("原则" in htxt or "按键" in htxt or "现象" in htxt):
        return [0.27, 0.73]
    if ncols == 3 and ("部分" in htxt or "阶段" in htxt):
        return [0.28, 0.22, 0.50]
    if ncols == 4 and ("实验" in htxt or "Notebook" in htxt or "主题" in htxt):
        return [0.12, 0.30, 0.25, 0.33]
    if ncols == 5:
        return [0.10, 0.27, 0.22, 0.18, 0.23]
    weights = []
    for c in range(ncols):
        m = 6
        for r in rows:
            if c < len(r):
                m = max(m, min(dw(r[c]), 34))
        weights.append(max(6, min(m, 28)))
    total = sum(weights)
    return [w / total for w in weights]


def make_table(rows: list[list[str]], header: list[str], accent: str = TEAL) -> Table:
    ncols = max(len(header), max((len(r) for r in rows), default=0))
    header = [str(x).strip() for x in header] + [""] * (ncols - len(header))
    norm_rows = []
    for r in rows:
        r = [str(x).strip() for x in r]
        r = r[:ncols] + [""] * (ncols - len(r))
        norm_rows.append(r)
    ratios = _auto_col_ratios(norm_rows, ncols, header)
    widths = [CONTENT_W * r for r in ratios]
    data = [
        [Paragraph(inline_md(c, math_size=8.8, code_size=8.4, white=True), STYLES["TableHead"]) for c in header]
    ]
    for r in norm_rows:
        data.append([Paragraph(inline_md(c, math_size=8.8, code_size=8.4), STYLES["TableCell"]) for c in r])
    table = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), hx(TABLE_HEAD)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6.0),
        ("TOPPADDING", (0, 0), (-1, 0), 6.2),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6.2),
        ("TOPPADDING", (0, 1), (-1, -1), 4.6),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4.8),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, hx(accent)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.35, hx(TABLE_LINE)),
        ("BOX", (0, 0), (-1, -1), 0.45, hx("#CBD8E4")),
    ]
    for row_idx in range(1, len(data)):
        if row_idx % 2 == 0:
            style.append(("BACKGROUND", (0, row_idx), (-1, row_idx), hx(TABLE_ALT)))
    table.setStyle(TableStyle(style))
    table.spaceBefore = 4.0
    table.spaceAfter = 9.0
    table.hAlign = "LEFT"
    return table


def _goal_box(goals: list[tuple[str, str]], code: str, accent: str) -> Table:
    paras = []
    for label, value in goals:
        paras.append(
            Paragraph(
                f'<font color="{accent}"><b>{label}</b></font>　{inline_md(value, math_size=9.5, code_size=8.8)}',
                STYLES["GoalText"],
            )
        )
    paras.append(
        Paragraph(
            f'<font color="#718394"><b>阅读提示</b></font>　本页代码可在本地 '
            f'<font name="SimSun" size="8.9" color="#2F5D70">Course/{code}.ipynb</font> 中运行；'
            "先预测，再运行，最后对照注释与结果。",
            STYLES["GoalHint"],
        )
    )
    box = Table([[paras]], colWidths=[CONTENT_W])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), hx("#F2F8F8")),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, hx(accent)),
                ("BOX", (0, 0), (-1, -1), 0.35, hx("#D9E9E8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 11.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10.0),
                ("TOPPADDING", (0, 0), (-1, -1), 8.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
            ]
        )
    )
    box.spaceBefore = 8.0
    box.spaceAfter = 8.0
    return box


def _review_card(code: str, accent: str) -> Table:
    paras = [
        Paragraph("复习与作答", STYLES["CardTitle"]),
        Paragraph(
            "合上讲义，试着用自己的话回答：① 我的预测和理由是什么？　② 实际结果和预想有什么不同？　"
            "③ 还有哪里需要再想想？",
            STYLES["CardBody"],
        ),
        Paragraph(
            "建议把答案写进本地讲义的「我的作答与复习」区，方便复习时对照，也方便之后让 AI 助教检查。",
            STYLES["CardHint"],
        ),
    ]
    box = Table([[paras]], colWidths=[CONTENT_W])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), hx("#FCF9F2")),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, hx(GOLD)),
                ("BOX", (0, 0), (-1, -1), 0.35, hx("#EEE4D0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 11.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10.0),
                ("TOPPADDING", (0, 0), (-1, -1), 8.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7.5),
            ]
        )
    )
    box.spaceBefore = 13.0
    box.spaceAfter = 2.0
    return box


def render_markdown(
    text: str,
    ctx: RenderContext,
    formulas: FormulaRenderer,
    goal_box: Optional[Table] = None,
    review_box: Optional[Table] = None,
) -> list:
    """Parse the supported Markdown subset and return a list of flowables."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    out: list = []
    if goal_box is not None:
        out.append(goal_box)
    i = 0
    n = len(lines)
    section_index = 0
    accent = ctx.accent
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        # fenced code
        m = _FENCE_RE.match(s)
        if m:
            lang = m.group(1) or "text"
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            if i < n:
                i += 1
            code = "\n".join(buf).rstrip("\n")
            if ctx.mode == "chapter":
                is_exercise = bool(re.search(r"^\s*y_new\s*=", code, re.M))
                if is_exercise:
                    label = "动手练习　在本地讲义中补全并运行"
                else:
                    ctx.example_counter += 1
                    label = f"Python 示例 {ctx.example_counter:02d}　先预测，再运行"
            else:
                label = "代码示例"
            out.append(
                Paragraph(
                    f'<font color="{accent}">■</font>　<font color="#526579">{label}</font>',
                    STYLES["CodeCaption"],
                )
            )
            out.append(CodeBlock(code, lang))
            out.append(Spacer(1, 10.0))
            continue
        # display math
        if s.startswith("$$"):
            if len(s) > 4 and s.endswith("$$"):
                formula = s[2:-2].strip()
                i += 1
            else:
                formula = s[2:].strip()
                i += 1
                buf = [formula] if formula else []
                while i < n and not lines[i].strip().endswith("$$"):
                    buf.append(lines[i].strip())
                    i += 1
                if i < n:
                    trailing = lines[i].strip()[:-2].strip()
                    if trailing:
                        buf.append(trailing)
                    i += 1
                formula = " ".join(buf).strip()
            if formula:
                out.extend(formulas.flowables(formula))
            continue
        # table
        if s.startswith("|") and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            header = _split_table_row(lines[i])
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_table_row(lines[i]))
                i += 1
            out.append(Spacer(1, 2.0))
            out.append(make_table(rows, header, accent))
            continue
        # headings
        if s.startswith("## "):
            heading = s[3:].strip()
            if ctx.mode == "part":
                out.append(Paragraph(inline_md(heading, math_size=11.8, code_size=11.0), STYLES["PartSub"]))
            else:
                section_index += 1
                key = f"{ctx.key_prefix}-s{section_index}"
                plain = latex_to_plain_text(heading)
                accent_char = "▍" if ctx.mode in {"chapter", "appendix"} else "■"
                markup = f'<font color="{accent}">{accent_char}</font>　' + inline_md(
                    heading, math_size=12.8, code_size=11.8
                )
                out.append(HeadingParagraph(markup, STYLES["H2"], ctx.toc_level_h2, plain, key))
            i += 1
            continue
        if s.startswith("### "):
            heading = s[4:].strip()
            if ctx.mode == "part":
                out.append(Paragraph(inline_md(heading, math_size=11.8, code_size=11.0), STYLES["PartSub"]))
            else:
                out.append(Paragraph(inline_md(heading, math_size=10.8, code_size=10.2), STYLES["H3"]))
            i += 1
            continue
        if s.startswith("#### "):
            heading = s[5:].strip()
            out.append(Paragraph(inline_md(heading, math_size=10.0, code_size=9.6), STYLES["H4"]))
            i += 1
            continue
        if s.startswith("# "):
            heading = s[2:].strip()
            out.append(Paragraph(inline_md(heading, math_size=14.0, code_size=12.5), STYLES["H2"]))
            i += 1
            continue
        # horizontal rule
        if s in {"---", "***", "___"}:
            out.append(Spacer(1, 4.0))
            out.append(HRFlowable(width="100%", thickness=0.5, color=hx(RULE), spaceBefore=0, spaceAfter=6))
            i += 1
            continue
        # blockquote
        if s.startswith("> "):
            buf = []
            while i < n and lines[i].strip().startswith("> "):
                buf.append(lines[i].strip()[2:].strip())
                i += 1
            para = Paragraph(inline_md(smart_join(buf), math_size=9.6, code_size=8.9), STYLES["Quote"])
            box = Table([[para]], colWidths=[CONTENT_W])
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), hx("#F8FAFC")),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.0, hx(accent)),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            box.spaceBefore = 3.0
            box.spaceAfter = 8.0
            out.append(box)
            continue
        # lists
        if _ORDERED_RE.match(line) or _BULLET_RE.match(line):
            items: list[tuple[int, int, str, str]] = []  # (indent_level, kind 0=bullet/1=number, marker, text)
            while i < n:
                raw = lines[i]
                if not raw.strip():
                    break
                om = _ORDERED_RE.match(raw)
                bm = _BULLET_RE.match(raw) if not om else None
                if not (om or bm):
                    # A continuation line belongs to the previous item if indented.
                    if items and raw.startswith("  ") and not _is_block_start(lines, i):
                        items[-1] = (items[-1][0], items[-1][1], items[-1][2], items[-1][3] + " " + raw.strip())
                        i += 1
                        continue
                    break
                if om:
                    indent = len(om.group(1).replace("\t", "    "))
                    level = 1 if indent >= 2 else 0
                    items.append((level, 1, om.group(2), om.group(3).strip()))
                else:
                    indent = len(bm.group(1).replace("\t", "    "))
                    level = 1 if indent >= 2 else 0
                    items.append((level, 0, "•" if level == 0 else "–", bm.group(2).strip()))
                i += 1
            for level, kind, marker, item_text in items:
                if kind == 1:
                    left = 21 + level * 18
                    style = ParagraphStyle(
                        f"ListNum{level}", fontName="YaHei", fontSize=10.3, leading=17.2, textColor=BODY,
                        wordWrap="CJK", leftIndent=left, bulletIndent=2 + level * 18,
                        bulletFontName="YaHeiBold", bulletFontSize=9.5, bulletColor=hx(accent), spaceAfter=2.4,
                    )
                    out.append(
                        Paragraph(
                            inline_md(item_text, math_size=10.0, code_size=9.2),
                            style,
                            bulletText=f"{marker}.",
                        )
                    )
                else:
                    left = 17 + level * 18
                    style = ParagraphStyle(
                        f"ListBul{level}", fontName="YaHei", fontSize=10.3, leading=17.2, textColor=BODY,
                        wordWrap="CJK", leftIndent=left, bulletIndent=2 + level * 18,
                        bulletFontName="YaHeiBold", bulletFontSize=9.0, bulletColor=hx(accent), spaceAfter=2.4,
                    )
                    out.append(
                        Paragraph(
                            inline_md(item_text, math_size=10.0, code_size=9.2),
                            style,
                            bulletText=marker,
                        )
                    )
            out.append(Spacer(1, 3.0))
            continue
        # paragraph
        buf = [line]
        i += 1
        while i < n and not _is_block_start(lines, i):
            buf.append(lines[i])
            i += 1
        para_text = smart_join(buf)
        if not para_text:
            continue
        # A paragraph beginning with a bold lead-in gets a touch more air.
        style = STYLES["Body"]
        out.append(Paragraph(inline_md(para_text, math_size=10.1, code_size=9.3), style))
    if review_box is not None:
        out.append(review_box)
    return out


def latex_to_plain_text(text: str) -> str:
    """Plain text for TOC/bookmarks: strip Markdown and inline LaTeX."""
    def repl(m: re.Match) -> str:
        return latex_to_plain(m.group(1))

    s = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", repl, text)
    s = s.replace("**", "").replace("`", "").replace("*", "")
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Document template with running heads, outline and TOC
# ---------------------------------------------------------------------------


class TextbookDoc(BaseDocTemplate):
    def __init__(self, filename: str, **kw):
        BaseDocTemplate.__init__(
            self,
            filename,
            pagesize=A4,
            leftMargin=MARGIN_L,
            rightMargin=MARGIN_R,
            topMargin=64,
            bottomMargin=FRAME_BOTTOM,
            title=kw.pop("book_title", "人工智能导论：从符号推理到大语言模型"),
            author="RoutinAI",
            subject=kw.pop("book_subject", "29 堂交互式人工智能课程完整教材"),
            creator="RoutinAI",
            **kw,
        )
        self.current_header = ""
        self.current_part = ""
        self.suppress_running = True
        frame = Frame(MARGIN_L, FRAME_BOTTOM, CONTENT_W, FRAME_H, id="normal",
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        cover_frame = Frame(0, 0, PAGE_W, PAGE_H, id="cover",
                            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(
            [
                PageTemplate(id="cover", frames=[cover_frame], pagesize=A4, onPage=draw_cover),
                PageTemplate(id="normal", frames=[frame], pagesize=A4, onPageEnd=draw_running),
            ]
        )

    def afterFlowable(self, flowable) -> None:
        if hasattr(flowable, "running_header"):
            self.current_header = getattr(flowable, "running_header", "") or ""
            self.current_part = getattr(flowable, "running_part", self.current_part) or ""
        entry = getattr(flowable, "toc_entry", None)
        if entry is None and isinstance(flowable, TOCEntry):
            entry = (flowable.toc_level, flowable.toc_text, flowable.toc_key)
        if entry is None:
            return
        level, title, key = entry
        self.notify("TOCEntry", (level, title, self.page, key))
        self.canv.bookmarkPage(key)
        try:
            self.canv.addOutlineEntry(title, key, level=level, closed=(level == 0))
        except Exception:
            pass


def draw_running(cv: rl_canvas.Canvas, doc: TextbookDoc) -> None:
    if doc.page <= 2:
        return
    cv.saveState()
    cv.setFont("YaHei", 7.8)
    cv.setFillColor(hx("#718394"))
    cv.drawString(MARGIN_L, PAGE_H - 35, "人工智能导论　·　从符号推理到大语言模型")
    header = doc.current_header or ""
    if header:
        cv.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 35, header)
    cv.setStrokeColor(hx(RULE))
    cv.setLineWidth(0.55)
    cv.line(MARGIN_L, PAGE_H - 45, PAGE_W - MARGIN_R, PAGE_H - 45)
    # footer
    cv.setFont("YaHei", 7.4)
    cv.setFillColor(hx("#8292A1"))
    cv.drawString(MARGIN_L, 29, "DeutschCode　·　AI 学习教材　·　2026")
    cv.setFont("YaHeiBold", 8.4)
    cv.setFillColor(hx(TEAL))
    cv.drawRightString(PAGE_W - MARGIN_R, 29, f"{doc.page:02d}")
    cv.setStrokeColor(hx("#E5C98F"))
    cv.setLineWidth(1.2)
    cv.line(PAGE_W - MARGIN_R - 17, 31.7, PAGE_W - MARGIN_R - 7, 31.7)
    cv.restoreState()


def _lerp_color(a: str, b: str, t: float) -> Color:
    """线性混合两个十六进制颜色；返回 ReportLab Color（不是 HexColor）。"""
    ca, cb = hx(a), hx(b)
    return Color(
        ca.red + (cb.red - ca.red) * t,
        ca.green + (cb.green - ca.green) * t,
        ca.blue + (cb.blue - ca.blue) * t,
    )


def draw_cover(cv: rl_canvas.Canvas, doc: TextbookDoc) -> None:
    W, H = PAGE_W, PAGE_H
    cv.saveState()
    # vertical gradient background
    steps = 140
    for k in range(steps):
        t = k / (steps - 1)
        y = H * k / steps
        cv.setFillColor(_lerp_color("#0B2436", "#145064", t))
        cv.rect(0, y, W, H / steps + 0.7, stroke=0, fill=1)
    # abstract orbit rings on the right
    cv.setStrokeColor(hx("#2B6274"))
    cv.setLineWidth(0.9)
    cv.setStrokeAlpha(0.55)
    for r in (110, 158, 206, 254):
        cv.circle(W - 22, 592, r, stroke=1, fill=0)
    cv.setStrokeAlpha(1)
    # soft glow blobs
    cv.setFillColor(hx("#1B5A6B"))
    cv.setFillAlpha(0.25)
    cv.circle(W - 75, 610, 62, stroke=0, fill=1)
    cv.setFillAlpha(1)
    # constellation network (right half)
    nodes = [
        (397, 330, 4.0, "#79C7C0"), (462, 388, 6.5, GOLD_LIGHT), (536, 337, 4.0, "#B9D8E0"),
        (565, 425, 5.0, "#79C7C0"), (492, 478, 4.0, GOLD_LIGHT), (416, 480, 5.0, "#D6E7EC"),
        (468, 553, 5.0, "#79C7C0"), (555, 570, 4.0, GOLD_LIGHT), (500, 644, 5.0, "#B9D8E0"),
        (418, 686, 3.5, "#79C7C0"), (574, 706, 4.0, GOLD_LIGHT), (552, 238, 4.0, "#79C7C0"),
        (428, 212, 3.5, GOLD_LIGHT),
    ]
    edges = [(0, 1), (1, 2), (1, 3), (2, 3), (3, 4), (1, 4), (0, 5), (4, 5), (4, 6), (6, 7),
             (3, 7), (6, 8), (7, 8), (8, 9), (8, 10), (7, 10), (0, 5), (2, 11), (0, 12),
             (12, 11), (12, 1), (9, 10), (4, 7)]
    cv.setLineWidth(0.7)
    for a, b in edges:
        cv.setStrokeColor(hx("#4B8A9A"))
        cv.setStrokeAlpha(0.42)
        cv.line(nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1])
    cv.setStrokeAlpha(1)
    for x, y, r, col in nodes:
        if col in (GOLD_LIGHT, "#D6E7EC"):
            cv.setFillColor(hx(col))
            cv.setFillAlpha(0.13)
            cv.circle(x, y, r * 2.6, stroke=0, fill=1)
        cv.setFillAlpha(0.95)
        cv.setFillColor(hx(col))
        cv.circle(x, y, r, stroke=0, fill=1)
    cv.setFillAlpha(1)
    # tiny stars
    for sx, sy, sr in [(374, 748, 1.1), (544, 764, 1.3), (580, 500, 1.0), (386, 132, 1.2), (575, 112, 1.0),
                       (430, 752, 0.9), (367, 585, 1.0), (566, 300, 1.2)]:
        cv.setFillColor(hx("#C9DFE6"))
        cv.setFillAlpha(0.5)
        cv.circle(sx, sy, sr, stroke=0, fill=1)
    cv.setFillAlpha(1)
    # top brand line
    cv.setFillColor(hx(GOLD_LIGHT))
    cv.setFont("YaHeiBold", 9.0)
    cv.drawString(MARGIN_L, H - 68, "DEUTSCHCODE　／　本地 AI 学习教材")
    cv.setFillColor(hx("#9DBCCB"))
    cv.setFont("YaHei", 8.2)
    cv.drawRightString(W - 54, H - 68, "AI LEARNING SERIES　·　01")
    cv.setStrokeColor(hx("#3A6878"))
    cv.setLineWidth(0.55)
    cv.line(MARGIN_L, H - 82, W - 54, H - 82)
    # kicker + title
    cv.setFillColor(hx(GOLD_LIGHT))
    cv.setFont("YaHeiBold", 10.6)
    cv.drawString(MARGIN_L, 654, "从零开始　·　系统理解　·　动手验证")
    cv.setFillColor(hx("#FFFFFF"))
    cv.setFont("YaHeiBold", 45.0)
    cv.drawString(MARGIN_L - 1, 585, "人工智能导论")
    cv.setFillColor(hx("#E8D6B4"))
    cv.setFont("YaHei", 21.0)
    cv.drawString(MARGIN_L, 541, "从符号推理到大语言模型")
    cv.setFillColor(hx(GOLD))
    cv.rect(MARGIN_L, 514, 78, 2.6, stroke=0, fill=1)
    cv.setFillColor(hx("#C9D9E3"))
    cv.setFont("YaHei", 11.0)
    for k, line in enumerate(
        [
            "把 29 堂交互式课程，装进一本可以慢慢读的教材。",
            "从规则与感知机，到 Transformer 与大语言模型；",
            "先理解，再动手，最后用自己的话讲清楚。",
        ]
    ):
        cv.drawString(MARGIN_L, 474 - k * 23, line)
    # chips
    chips = ["29 堂课程", "6 大部分", "74 段示例", "4 份附录"]
    x = MARGIN_L
    for text in chips:
        tw = pdfmetrics.stringWidth(text, "YaHeiBold", 9.0)
        cw = tw + 26
        cv.setFillColor(hx("#173E51"))
        cv.setStrokeColor(hx("#3A6B7B"))
        cv.setLineWidth(0.7)
        cv.roundRect(x, 394, cw, 26, 13, stroke=1, fill=1)
        cv.setFillColor(hx("#E4D2AF"))
        cv.setFont("YaHeiBold", 9.0)
        cv.drawString(x + 13, 402, text)
        x += cw + 8
    # six-part index (lower left)
    cv.setFillColor(hx(GOLD_LIGHT))
    cv.setFont("YaHeiBold", 8.2)
    cv.drawString(MARGIN_L, 343, "全书六部分　／　SIX PARTS")
    parts = [
        ("01", "基础与推理"), ("02", "神经网络"), ("03", "计算机视觉"),
        ("04", "自然语言处理"), ("05", "算法、智能体与伦理"), ("06", "选修：多模态与模型服务"),
    ]
    for k, (num, name) in enumerate(parts):
        yy = 317 - k * 22
        cv.setFillColor(hx(GOLD))
        cv.setFont("YaHeiBold", 8.3)
        cv.drawString(MARGIN_L, yy, num)
        cv.setFillColor(hx("#B6CFDA"))
        cv.setFont("YaHei", 9.5)
        cv.drawString(MARGIN_L + 27, yy, name)
        cv.setStrokeColor(hx("#2A5666"))
        cv.setLineWidth(0.4)
        cv.line(MARGIN_L, yy - 7, 326, yy - 7)
    # bottom meta
    cv.setStrokeColor(hx("#3A6878"))
    cv.setLineWidth(0.55)
    cv.line(MARGIN_L, 86, W - 54, 86)
    cv.setFillColor(hx("#B6CFDA"))
    cv.setFont("YaHei", 9.0)
    cv.drawString(MARGIN_L, 60, "2026 年 12 月　·　本地教材版 1.0")
    cv.setFillColor(hx("#8EB1C0"))
    cv.setFont("YaHei", 8.4)
    cv.drawRightString(W - 54, 60, "配套 29 份本地交互讲义")
    cv.restoreState()


# ---------------------------------------------------------------------------
# High-level building blocks used by build_textbook.py
# ---------------------------------------------------------------------------


def title_page(book_title: str, subtitle: str, lead: str, stats: list[tuple[str, str]], resources: list[tuple[str, str]]) -> list:
    out: list = []
    out.append(Spacer(1, 26))
    out.append(Paragraph("DEUTSCHCODE　／　AI LEARNING SERIES", STYLES["TitleKicker"]))
    out.append(Spacer(1, 38))
    out.append(Paragraph(book_title, STYLES["Title"]))
    out.append(Spacer(1, 8))
    out.append(Paragraph(subtitle, STYLES["Subtitle"]))
    out.append(Spacer(1, 15))
    out.append(HRFlowable(width=84, thickness=2.4, color=hx(GOLD), hAlign="LEFT", spaceBefore=0, spaceAfter=0))
    out.append(Spacer(1, 22))
    out.append(Paragraph(lead, STYLES["TitleBody"]))
    out.append(Spacer(1, 24))
    # stat cards
    cells = []
    for num, label in stats:
        cells.append(
            Table(
                [[Paragraph(num, STYLES["StatNum"])], [Paragraph(label, STYLES["StatLabel"])]],
                colWidths=[(CONTENT_W - 30) / 4],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), hx("#F4F8FB")),
                        ("BOX", (0, 0), (-1, -1), 0.4, hx("#DDE8F0")),
                        ("TOPPADDING", (0, 0), (-1, 0), 11),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
                        ("TOPPADDING", (0, 1), (-1, 1), 1),
                        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ]
                ),
            )
        )
    grid = Table([cells], colWidths=[(CONTENT_W - 30) / 4 + 10] * 4)
    grid.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    out.append(grid)
    out.append(Spacer(1, 28))
    out.append(Paragraph("配套学习资源", ParagraphStyle("ResHead", parent=STYLES["H3"], spaceBefore=0, spaceAfter=5)))
    for label, desc in resources:
        out.append(
            Paragraph(
                f'<font color="{TEAL}"><b>{label}</b></font>　{desc}',
                ParagraphStyle("ResRow", parent=STYLES["TitleBody"], fontSize=9.6, leading=17.2, leftIndent=0, spaceAfter=2.4),
            )
        )
    out.append(Spacer(1, 24))
    out.append(
        Paragraph(
            "版本说明　本教材依据本地项目中的 29 份中文交互讲义、学习路线、实验材料与使用手册整理，"
            "供个人学习使用；微软原版课程及第三方素材的权利归各自作者，云端服务与外部资源以各自条款为准。"
            "PDF 负责系统阅读，本地 Jupyter 讲义负责动手运行与保存作答。",
            ParagraphStyle("Imprint", parent=STYLES["TitleBody"], fontSize=8.3, leading=14.0, textColor="#6A7B8B"),
        )
    )
    return out


def toc_page(prefix_title: str = "目录", english: str = "CONTENTS") -> list:
    out = [
        Spacer(1, 2),
        Paragraph(
            f'<font name="YaHeiBold" size="8.6" color="{GOLD}">{english}</font>',
            ParagraphStyle("TocKick", fontName="YaHeiBold", fontSize=8.6, leading=11.0, textColor=GOLD, spaceAfter=4),
        ),
        Paragraph(prefix_title, STYLES["DisplayHeading"]),
        Spacer(1, 6),
        HRFlowable(width=72, thickness=2.2, color=hx(GOLD), hAlign="LEFT", spaceBefore=0, spaceAfter=8),
    ]
    return out


def make_toc() -> TableOfContents:
    toc = TableOfContents()
    toc.levelStyles = [STYLES["TOC0"], STYLES["TOC1"], STYLES["TOC2"]]
    toc.dotsMinLevel = 0
    toc.rightColumnWidth = 54
    toc.tableStyle = TableStyle(
        [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]
    )
    return toc


def part_page(part: dict, intro_md: str, chapter_labels: list[tuple[str, str]], formulas: FormulaRenderer) -> list:
    accent = part["accent"]
    out: list = [
        PartBanner(part["num"], part["label"], part["title"], part["subtitle"], accent,
                   f'part-{part["num"]}', f'{part["label"]}　{part["title"]}'),
        Spacer(1, 12),
    ]
    ctx = RenderContext(mode="part", accent=accent, key_prefix=f'part-{part["num"]}')
    out.extend(render_markdown(intro_md, ctx, formulas))
    # chapter cards, two per row
    out.append(Spacer(1, 4))
    out.append(Paragraph("本部分课程", STYLES["PartLabel"]))
    rows = []
    for idx in range(0, len(chapter_labels), 2):
        pair = chapter_labels[idx : idx + 2]
        cells = []
        for code, title in pair:
            cells.append(
                Paragraph(
                    f'<font name="YaHeiBold" size="9.4" color="{accent}">{code}</font>'
                    f'　<font name="YaHei" size="9.6" color="{INK}">{html.escape(title)}</font>',
                    STYLES["PartCard"],
                )
            )
        while len(cells) < 2:
            cells.append(Paragraph("", STYLES["PartCard"]))
        rows.append(cells)
    card = Table(rows, colWidths=[CONTENT_W / 2, CONTENT_W / 2])
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, hx("#E1E8EE")),
    ]
    card.setStyle(TableStyle(style))
    out.append(card)
    return out


def appendix_page(letter: str, title: str, subtitle: str, md: str, formulas: FormulaRenderer) -> list:
    key = f"app-{letter}"
    toc_text = f"附录 {letter}　{title}"
    out: list = [
        TOCMarker(0, toc_text, key),
    ]
    # Banner carries the TOC entry itself to avoid double registration.
    out[0] = Spacer(1, 0)
    out.append(AppendixBanner(letter, title, subtitle, key, toc_text))
    out.append(Spacer(1, 12))
    ctx = RenderContext(mode="appendix", accent=TEAL, key_prefix=key, toc_level_h2=1)
    out.extend(render_markdown(md, ctx, formulas))
    return out


def goal_box_from_header(header_src: str, code: str, accent: str) -> Table:
    goals: list[tuple[str, str]] = []
    for label in ("先看什么", "学完试一试"):
        m = re.search(rf"\*\*{label}\*\*[　\s]+([^\n]+)", header_src)
        if m:
            goals.append((label, m.group(1).strip()))
    if not goals:
        goals = [("阅读目标", "先理解本节要解决的问题，再运行示例并完成练习。")]
    return _goal_box(goals, code, accent)


def chapter_page(
    code: str,
    title: str,
    part: dict,
    header_src: str,
    md: str,
    formulas: FormulaRenderer,
) -> list:
    accent = part["accent"]
    key = f"ch-{code}"
    toc_text = f"第 {code} 课　{title}"
    out: list = [
        TOCMarker(1, toc_text, key),
        ChapterBanner(code, title, part["label"], accent, f"Course/{code}.ipynb"),
        Spacer(1, 4),
        goal_box_from_header(header_src, code, accent),
    ]
    ctx = RenderContext(mode="chapter", accent=accent, key_prefix=key, toc_level_h2=2)
    out.extend(render_markdown(md, ctx, formulas, review_box=_review_card(code, accent)))
    return out


def closing_page(book_title: str) -> list:
    out = [
        Spacer(1, 74),
        Paragraph(
            f'<font name="YaHeiBold" size="8.8" color="{GOLD}">EPILOGUE　／　写在最后</font>',
            ParagraphStyle("EndKick", fontName="YaHeiBold", fontSize=8.8, leading=12, textColor=GOLD, spaceAfter=14),
        ),
        Paragraph("把知识变成自己的", ParagraphStyle(
            "EndTitle", fontName="YaHeiBold", fontSize=27, leading=36, textColor=NAVY, spaceAfter=14, wordWrap="CJK")),
        HRFlowable(width=72, thickness=2.2, color=hx(GOLD), hAlign="LEFT", spaceBefore=0, spaceAfter=18),
        Paragraph(
            "读到这里，你已经走过了从规则、感知机到 Transformer、强化学习与多智能体系统的整条路线。"
            "这本教材能做的是把概念讲清、把线索连起来；真正留下来的，是你在本地讲义里跑过的代码、"
            "改过的参数、写错的预测和重新想明白的那一刻。",
            ParagraphStyle("EndBody", parent=STYLES["Body"], fontSize=10.8, leading=19.5, spaceAfter=12),
        ),
        Paragraph(
            "下一次打开这本书，不必从第一页重读。挑一个你还不踏实的章节，先合上讲义回答“复习与作答”里的三个问题，"
            "再打开对应的 Jupyter 讲义，改一个参数，看看结果是否和你的预测一致。",
            ParagraphStyle("EndBody2", parent=STYLES["Body"], fontSize=10.8, leading=19.5, spaceAfter=22),
        ),
    ]
    steps = [
        ("01", "打开学习环境", "在项目根目录双击「开始学习.cmd」，保持弹出的窗口。"),
        ("02", "运行一个示例", "选择 Python 3 (ipykernel)，先预测，再按 Shift + Enter。"),
        ("03", "留下自己的记录", "在「我的作答与复习」写下答案；遇到卡点，带着具体问题再来讨论。"),
    ]
    for num, head, desc in steps:
        out.append(
            Table(
                [[
                    Paragraph(f'<font name="YaHeiBold" size="17" color="{GOLD}">{num}</font>',
                              ParagraphStyle("EndNum", fontName="YaHeiBold", fontSize=17, leading=23, textColor=GOLD)),
                    [Paragraph(head, ParagraphStyle("EndStepH", fontName="YaHeiBold", fontSize=10.4, leading=15.5, textColor=NAVY, spaceAfter=2)),
                     Paragraph(desc, ParagraphStyle("EndStepD", fontName="YaHei", fontSize=9.2, leading=15.2, textColor="#455B6D", wordWrap="CJK"))]
                ]],
                colWidths=[38, CONTENT_W - 38],
                style=TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.35, hx(RULE)),
                ]),
            )
        )
    out.append(Spacer(1, 30))
    out.append(HRFlowable(width="100%", thickness=0.55, color=hx(RULE), spaceBefore=0, spaceAfter=10))
    out.append(Paragraph(
        f'{book_title}　·　29 堂交互式课程　·　2026 年 12 月 · 本地教材版',
        ParagraphStyle("EndMeta", fontName="YaHei", fontSize=8.0, leading=12, textColor="#7E8E9D"),
    ))
    return out

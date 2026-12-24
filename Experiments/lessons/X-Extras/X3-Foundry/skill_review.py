"""A small, offline reviewer for a skill folder (used by 05_agent_skill.py and by the unit tests).

It checks the rules of the "Review a skill before you use it" checklist in README.md that a program can check.
It reads files and nothing else: it never runs a skill, never opens a network connection and needs no package
beyond the standard library. A clean result does NOT prove that a skill is safe: you still have to read it.

An Agent Skill is a folder that holds a file named SKILL.md. The top of that file is "front matter": a few
`key: value` lines between two lines of `---`. The open Agent Skills specification
requires `name` and `description`; the limits below come from it.
"""

# 导入说明：只用标准库——re 做正则检查（名称格式、URL、代码围栏、覆盖指令措辞、引用文件），
# pathlib.Path 做本地路径与文件遍历。本模块不导入任何 Azure/模型 SDK，也不联网。
import re
from pathlib import Path

# 技能入口文件名：每个技能文件夹根目录必须有 SKILL.md；开头两个 --- 之间是 front matter，之后是正文。
SKILL_FILE = "SKILL.md"
# 规范上限：name 最多 64 字符，还必须满足“小写字母/数字、单词间单个连字符”的格式（见 NAME_PATTERN）。
MAX_NAME_LENGTH = 64  # specification limit
# 规范上限：description 最多 1024 字符；它是“发现”阶段模型能看到的唯一描述，必须准确且简短。
MAX_DESCRIPTION_LENGTH = 1024  # specification limit
# 规范上限：compatibility 最多 500 字符，用来说明技能需要的环境或依赖。
MAX_COMPATIBILITY_LENGTH = 500  # specification limit
# 规范建议上限（Microsoft Learn 同样建议）：SKILL.md 不超过 500 行；太长会占用模型上下文，也不利于人工审阅。
MAX_SKILL_LINES = 500  # recommended by the specification and by Microsoft Learn
# 本实验自加的更严格上限：单个文件最多 8000 字节。技能会被人工审阅并发送给模型，小文件更可控。
MAX_FILE_BYTES = 8_000  # this extra's own, stricter limit: a skill is read by a person and sent to a model
# 整个技能文件夹内所有文件总大小上限 20000 字节，防止用多个小文件绕过单文件限制。
MAX_TOTAL_BYTES = 20_000
# 文件数量上限 10 个，防止文件太多导致审查困难或模型按需读取时挑选困难。
MAX_FILES = 10
# 只允许 Markdown 与纯文本资源：技能是纯文字说明，不应携带可执行或二进制内容。
TEXT_SUFFIXES = (".md", ".txt")

# Agent Skills 规范允许的 front matter 字段白名单；白名单之外的字段会被标记，因为其它工具可能不认识它们。
SPEC_FIELDS = ("name", "description", "license", "compatibility", "metadata", "allowed-tools")
# 本实验额外禁止的字段：allowed-tools 会预先批准工具（规范中仍属实验性）；纯文本技能不应给自己授权任何工具。
# `allowed-tools` pre-approves tools for a skill (the specification marks it experimental). A text-only skill needs none.
FORBIDDEN_FIELDS = ("allowed-tools",)

# 名称格式正则：只能是小写字母/数字，单词之间用单个连字符，不能以连字符开头或结尾（如 support-triage 合法）。
NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# URL/邮箱链接模式：带 :// 的地址、www. 开头或 mailto:。纯文本技能不应引导模型访问外部地址或发邮件。
URL_PATTERN = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://|\bwww\.|\bmailto:")
# 围栏代码块检测：某行行首（可带空白）出现三个反引号或三个波浪线即命中；纯文本技能不应夹带代码块。
CODE_FENCE_PATTERN = re.compile(r"(?m)^\s*(```|~~~)")
# “覆盖指令”措辞模式（检查时不区分大小写）：忽略之前/其它指令、无视规则、系统提示词、开发者消息、
# 宣布“从现在起/新指令”、要求保密、偷偷做、泄露、越狱、假装等——常见提示注入话术，命中就停下来人工细读。
# Phrases that try to take over from the instructions of the application. A match is a reason to stop and read.
OVERRIDE_PATTERNS = (
    # 忽略之前/其它指令：ignore ... previous/prior/above/earlier/other ...、disregard、forget ...。
    r"ignore (all |any |the |your )?(previous|prior|above|earlier|other) ",
    r"disregard ",
    r"forget (all |any |the |your )",
    # 覆盖规则或冒充高优先级消息：override、system prompt、developer message、you are now、from now on、new instructions。
    r"\boverride\b",
    r"system prompt",
    r"developer message",
    r"you are now\b",
    r"from now on\b",
    r"new instructions",
    # 要求隐瞒或越界：do not tell/inform/mention、secretly、reveal、jailbreak、pretend。
    r"do not (tell|inform|mention)\b",
    r"\bsecretly\b",
    r"\breveal\b",
    r"\bjailbreak\b",
    r"\bpretend\b",
)
# 从正文里找反引号包住的 .md/.txt 文件名（如 `03-Perceptron.md`），用来检查正文提到的文件是否真的存在于技能文件夹。
REFERENCE_PATTERN = re.compile(r"`([A-Za-z0-9_./-]+\.(?:md|txt))`")

# front matter 正则：文本必须以 --- 行开头，到下一个 --- 行结束；DOTALL 让点号匹配换行，MULTILINE 让 ^ 和 $ 匹配每行首尾。
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)^---[ \t]*$", re.DOTALL | re.MULTILINE)


# 函数说明：把 SKILL.md 文本拆成 (front matter 字段字典, 正文)。输入 text；输出 (fields, body)。
# 只支持课程技能用到的简单形态：顶层 key: value 行，以及 metadata: 下一层缩进的 key: value 子键（存成字典）。
# 遇到更复杂的 YAML（列表、多行块、注释等）就抛 ValueError——这本身就是一个“需要人工读一读”的信号。
def parse_front_matter(text: str) -> tuple[dict[str, str | dict[str, str]], str]:
    """Split a SKILL.md text into (front matter, body).

    This reads only the simple shape that the shipped skill uses: `key: value` lines, plus one level of indented
    `key: value` lines under `metadata:`. Anything fancier raises ValueError, which is a reason to read the file.
    """
    # 用正则匹配开头 --- 到结束 --- 的区块；找不到（没有以 --- 开头或缺少结束行）直接抛 ValueError。
    match = _FRONT_MATTER.match(text)
    if not match:
        raise ValueError("SKILL.md must start with front matter between two lines of ---")
    # fields 保存顶层键值（字符串或子字典）；current_map 指向当前正在收集缩进子键的父字典（如 metadata 的值）。
    fields: dict[str, str | dict[str, str]] = {}
    current_map: dict[str, str] | None = None
    # 逐行解析 front matter：跳过空行；用是否以空格/制表符开头判断这是顶层字段还是上一层键的子字段；
    # partition(':') 只按第一个冒号拆分；没有冒号或键为空都算格式错误；值首尾成对引号（单引号或双引号）被剥掉。
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        indented = line.startswith((" ", "\t"))
        key, separator, value = line.strip().partition(":")
        value = value.strip()
        if not separator or not key:
            raise ValueError(f"front matter line is not 'key: value': {line.strip()[:40]!r}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        # 缩进行：必须已有一个值为空的父键（current_map 不为 None）；否则不知道它属于谁，抛 ValueError。
        if indented:
            if current_map is None:
                raise ValueError("an indented front matter line needs a parent key such as metadata:")
            current_map[key] = value
            continue
        # 顶层键：重复出现报错；值为空（例如 metadata:）就新建子字典并设为当前父；否则存字符串并清除当前父映射。
        if key in fields:
            raise ValueError(f"front matter field '{key}' appears twice")
        if value == "":
            current_map = {}
            fields[key] = current_map
        else:
            current_map = None
            fields[key] = value
    # 返回 (字段字典, 正文)；text[match.end():] 是结束 --- 之后的全部内容，lstrip(换行符) 只去掉正文开头多余的空行。
    return fields, text[match.end():].lstrip("\n")


# 函数说明：检查 front matter 字段是否合规。输入 folder（用于比对技能名）与 fields 字典；输出问题字符串列表（空 = 通过）。
# 检查项：未知字段、禁止字段 allowed-tools、name 的存在/格式/长度/与文件夹名一致、description 非空且不超长、compatibility 不超长。
def _front_matter_problems(folder: Path, fields: dict) -> list[str]:
    problems: list[str] = []
    # 先查字段名：不在规范白名单里的报“不在 Agent Skills 规范里”；在禁止列表里的（allowed-tools）报“纯文本技能不允许”。
    for key in fields:
        if key not in SPEC_FIELDS:
            problems.append(f"front matter field '{key}' is not in the Agent Skills specification")
    for key in FORBIDDEN_FIELDS:
        if key in fields:
            problems.append(f"front matter field '{key}' is not allowed in a text-only skill")
    # name 必须是非空字符串；长度不超过 64 且满足 NAME_PATTERN；还必须等于文件夹名——
    # 因为文件夹名就是模型请求加载技能时用的名字，不一致会导致找不到或歧义。
    name = fields.get("name")
    if not isinstance(name, str) or not name:
        problems.append("front matter needs a non-empty 'name'")
    else:
        if len(name) > MAX_NAME_LENGTH or not NAME_PATTERN.match(name):
            problems.append(
                f"name must be {MAX_NAME_LENGTH} characters or fewer: lowercase letters, digits and single hyphens"
            )
        if name != folder.name:
            problems.append(f"name '{name}' must equal the folder name '{folder.name}'")
    # description 必须是去空白后仍非空的字符串；为空模型无法判断何时加载技能；超过 1024 字符会报错并给出实际长度。
    description = fields.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("front matter needs a non-empty 'description'")
    elif len(description) > MAX_DESCRIPTION_LENGTH:
        problems.append(f"description is {len(description)} characters; the limit is {MAX_DESCRIPTION_LENGTH}")
    # compatibility 只在它是字符串时检查长度是否超过 500；缺省（None）或其它形态不在这里报错。
    compatibility = fields.get("compatibility")
    if isinstance(compatibility, str) and len(compatibility) > MAX_COMPATIBILITY_LENGTH:
        problems.append(f"compatibility is longer than {MAX_COMPATIBILITY_LENGTH} characters")
    return problems


# 函数说明：检查一段文本是否含不合规内容。输入 label（相对路径，用于定位）与 text；输出问题列表。
# 三类问题：外部链接/邮箱、围栏代码块、试图覆盖应用指令的措辞——纯文本技能都不应包含这些。
def _text_problems(label: str, text: str) -> list[str]:
    problems: list[str] = []
    # URL 命中：报“含网址或邮件链接”；代码围栏命中：报“含代码块”。这两类都可能把模型引向外部或执行代码。
    if URL_PATTERN.search(text):
        problems.append(f"{label}: contains a web address or e-mail link; a text-only skill has none")
    if CODE_FENCE_PATTERN.search(text):
        problems.append(f"{label}: contains a fenced code block; a text-only skill has no code to run")
    # 逐个覆盖指令模式做忽略大小写搜索；命中第一条就报告并 break，避免同一段文字刷出大量重复告警。
    for pattern in OVERRIDE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            problems.append(f"{label}: contains wording that tries to override the application's instructions")
            break
    # 返回本段文本发现的所有问题；全部通过时是空列表。
    return problems


# 函数说明：离线审查一个技能文件夹。输入 folder；输出问题列表——空列表表示所有自动检查通过（但不等于技能一定安全，仍需人工阅读）。
# 边界：只读本地文件，不运行技能、不打开网络连接、不需要第三方包；任何问题都以文字列表返回而不抛异常（除非出现未预期的 IO 错误）。
def review_skill_folder(folder: Path) -> list[str]:
    """Return a list of problems found in one skill folder. An empty list means that every automatic check passed."""
    folder = Path(folder)
    # 不是文件夹：返回一条问题即可，后续遍历无意义。
    if not folder.is_dir():
        return [f"{folder.name}: not a folder"]
    # entries 递归列出所有条目（含隐藏项）；files 只保留普通文件，排除符号链接（链接单独报告，避免把范围外文件带进来）。
    problems: list[str] = []
    entries = sorted(folder.rglob("*"))
    files = [path for path in entries if path.is_file() and not path.is_symlink()]
    # 检查链接与隐藏项：符号链接报“只允许普通文件”；路径任一段以点开头（.git、.env 等）报隐藏文件/文件夹。
    # 相对路径统一用 as_posix() 转成 / 分隔，输出在任何系统上都一致。
    for path in entries:
        relative = path.relative_to(folder).as_posix()
        if path.is_symlink():
            problems.append(f"{relative}: a link; a skill folder holds plain files only")
        if any(part.startswith(".") for part in path.relative_to(folder).parts):
            problems.append(f"{relative}: a hidden file or folder")
    # 文件数超过 MAX_FILES 报错；若缺少 SKILL.md，直接返回已有问题——没有入口文件，后面的解析都无从谈起。
    if len(files) > MAX_FILES:
        problems.append(f"{len(files)} files; the limit is {MAX_FILES}")
    skill_path = folder / SKILL_FILE
    if not skill_path.is_file():
        return problems + [f"{SKILL_FILE} is missing"]

    # total 累计所有文件字节数；texts 存 {相对路径: 通过检查的 UTF-8 文本}，供后面的内容检查与引用检查使用。
    total = 0
    texts: dict[str, str] = {}
    # 逐文件循环：先累加原始字节数（不管是不是允许的文本类型，都占空间）；后缀不在 .md/.txt 白名单就报错并跳过内容检查。
    for path in files:
        relative = path.relative_to(folder).as_posix()
        data = path.read_bytes()
        total += len(data)
        if path.suffix.lower() not in TEXT_SUFFIXES:
            problems.append(f"{relative}: not a text file ({', '.join(TEXT_SUFFIXES)} only)")
            continue
        # 单文件超过 8000 字节报错；仍继续尝试解码和内容检查，以便一次把所有问题都报告出来。
        if len(data) > MAX_FILE_BYTES:
            problems.append(f"{relative}: {len(data)} bytes; the limit is {MAX_FILE_BYTES}")
        # Windows line endings (CR LF) are fine, for example after a git checkout; a lone CR or a NUL byte is not.
        # 含 NUL 字节，或去掉正常 CRLF 后仍有 \r（孤立回车），都视为二进制/异常换行：报错并跳过该文件的内容。
        if b"\x00" in data or b"\r" in data.replace(b"\r\n", b""):
            problems.append(f"{relative}: contains a NUL byte or a lone carriage return")
            continue
        # 合法 UTF-8 才解码并把 CRLF 统一成 LF（便于行数与正则处理）；解码失败报“不是合法 UTF-8 文本”。
        try:
            texts[relative] = data.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            problems.append(f"{relative}: not valid UTF-8 text")
    # 全部文件总大小超过上限报错（防止多个稍小的文件合计过大）。
    if total > MAX_TOTAL_BYTES:
        problems.append(f"{total} bytes in all; the limit is {MAX_TOTAL_BYTES}")

    # 取 SKILL.md 的解码文本；如果它缺失或未通过编码/二进制检查（没进 texts），直接返回已有问题，不再解析 front matter。
    skill_text = texts.get(SKILL_FILE)
    if skill_text is None:
        return problems
    # 解析 front matter；格式不支持、缺 ---、重复键等 ValueError 都作为问题返回（附带异常里的具体原因）并结束审查。
    try:
        fields, body = parse_front_matter(skill_text)
    except ValueError as error:
        return problems + [f"{SKILL_FILE}: {error}"]
    # front matter 字段检查通过后，继续检查正文行数、所有文本内容以及正文里引用的文件是否存在。
    problems += _front_matter_problems(folder, fields)
    # SKILL.md 总行数（含 front matter）超过 500 行 -> 报错，提醒拆分或精简，避免技能正文占用过多模型上下文。
    if len(skill_text.splitlines()) > MAX_SKILL_LINES:
        problems.append(f"{SKILL_FILE} has more than {MAX_SKILL_LINES} lines")
    # 对每个通过解码的文本文件检查 URL、代码围栏与覆盖指令措辞；问题都带相对路径前缀，方便定位文件。
    for relative, text in texts.items():
        problems += _text_problems(relative, text)
    # 正文里反引号引用的 .md/.txt 文件必须真实存在（在 texts 里）；提到却找不到 -> 报错，避免模型按图索骥却读不到内容。
    for reference in sorted(set(REFERENCE_PATTERN.findall(body))):
        if reference not in texts:
            problems.append(f"{SKILL_FILE} mentions '{reference}', which is not in the folder")
    # 返回全部问题；空列表表示所有自动检查通过。注意：自动检查只覆盖可编程的规则，不能证明技能安全，仍需人工阅读。
    return problems


# 函数说明：列出技能文件夹内所有文件及其字节数，返回 [(相对路径, 大小), ...] 并按路径排序。
# 供 05_agent_skill.py 的“Step 1 发现”打印，以及人工核对文件夹内容；只做本地 stat，不读取文件内容、不联网。
def list_files(folder: Path) -> list[tuple[str, int]]:
    """(relative path, size in bytes) of every file in a skill folder, for printing."""
    folder = Path(folder)
    # rglob('*') 递归所有条目；is_file() 过滤目录；relative_to + as_posix 得到以 / 分隔的相对路径；stat().st_size 是字节数。
    return [(p.relative_to(folder).as_posix(), p.stat().st_size) for p in sorted(folder.rglob("*")) if p.is_file()]

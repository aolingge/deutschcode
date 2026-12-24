"""Offline tests for the documents, the requirements and the source files of this folder.

OFFLINE TESTS: nothing here contacts a Microsoft Foundry project. Most tests only read files. Two groups run
code in this process against the fake service: the listing script in 02_model_connections.md, and the scripts that
the cost table in the README describes.

The tests keep the words and the code from drifting apart. The messages that the README quotes must exist in the
code, the numbers in the cost table must match what the scripts send, the listing script must print what the guide
shows, and no file may hold a model name, a key, an endpoint or an identifier.

Run them from the lesson folder:

    python -m unittest discover -s tests -v
"""

# 本文件是“文档与源码一致性”的离线测试：不连接真实 Foundry 项目，绝大部分检查只是读文件，
# 另有两组在本进程内对假服务运行脚本（指南里的列表脚本，以及 README 成本表描述的脚本）。
# 导入说明：
#   ast —— 解析 Python 源码的抽象语法树，检查导入、关键字参数、docstring、字符串字面量；
#   contextlib/io —— 把脚本的打印输出接到内存缓冲区，方便断言；
#   importlib.metadata —— 查询当前环境实际安装的包版本，与 requirements.txt 对照；
#   re —— 用正则识别模型名、密钥形态、链接、围栏代码块、表格等；
#   sys —— 改模块搜索路径、访问标准库模块名集合；unittest 测试框架；Path 路径操作；
#   mock —— 把假的项目客户端与假凭证替换掉真实 SDK 类。
import ast
import contextlib
import importlib.metadata
import io
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

# 把 tests 目录放到搜索路径最前，使同目录的 `_support` 与上层的 `foundry_common` 可以直接导入。
# `_support` 被导入时也会把实验目录（X3-Foundry）加入 sys.path，便于加载脚本模块。
sys.path.insert(0, str(Path(__file__).resolve().parent))

# support 提供假服务 FakeFoundry、离线环境补丁 offline/environment、从 markdown 加载并运行脚本的
# load_script/run_main、阻止真实网络的 NetworkGuard，以及各种夹具常量（子账号、密钥占位等）。
import _support as support  # noqa: E402
# foundry_common 是被测帮助模块；它的 LIVE_SCOPE、BANNER、CONNECTION_NOTE、环境变量名、
# first prompt、标签、agent 名前缀等常量都作为“文档必须与代码一致”的对照基准。
import foundry_common as fc  # noqa: E402

# EXTRA 是本课程实验目录（X3-Foundry）的绝对路径，后面所有文档、脚本、数据文件都相对于它定位。
EXTRA = support.EXTRA_DIR
# README.md：本课的入口文档，讲解步骤、成本表、已实测与未实测清单、排错表。
README = EXTRA / "README.md"
# 02_model_connections.md：模型连接指南，含 A 部分（教师讲解）与 B 部分（只读练习及列表脚本）。
GUIDE = EXTRA / "02_model_connections.md"
# requirements.txt：精确锁定的依赖版本清单，开头注释写明实测范围与 Python 版本。
REQUIREMENTS = EXTRA / "requirements.txt"
# support_questions.json：20 道带标签的离线题库，也会被扫描确认不含模型名和敏感标识。
DATASET = EXTRA / "support_questions.json"
# 三个可在离线环境用假服务运行的脚本：01 首个回答、03 提示词 agent、04 agent 框架。
# （05 属于其他扩展的脚本，不在本目录的 SCRIPTS 列表里。）
SCRIPTS = [EXTRA / name for name in ("01_first_response.py", "03_prompt_agent.py", "04_agent_framework.py")]
# CODE 把所有“可执行 Python 源码”收在一处：公共帮助模块加三个脚本，供导入白名单、
# 可打印字符串、未完成标记、环境变量访问位置等静态检查统一遍历。
CODE = [EXTRA / "foundry_common.py", *SCRIPTS]
# DOCS 是两份需要校验的 markdown 文档：README 与模型连接指南。
DOCS = [README, GUIDE]
# THIS_FILE 是当前测试文件自身的绝对路径；后面扫描 tests 目录时要把它排除，
# 并在检查“每个 Python 文件都说明是否实测”时单独把它也算进去。
THIS_FILE = Path(__file__).resolve()
# TESTS 是 tests 目录下除本文件外的全部 .py 文件（排序后稳定），包含 _support.py、
# test_common.py 以及同目录其他测试文件；它们同样要接受“不出现模型名、真实密钥、外部主机”等扫描。
# 注意这是运行时动态列目录，所以后来新增的测试文件也会自动纳入检查。
TESTS = sorted(path for path in THIS_FILE.parent.glob("*.py") if path != THIS_FILE)
# 同级实验 X2-FoundryLocal 的目录：课程仓库里通常存在，但单独分发本扩展时可能没有；
# 相对链接测试会据此决定是检查还是跳过，避免缺少同级目录时误报。
SIBLING = EXTRA.parent / "X2-FoundryLocal"  # the Foundry Local extra: a sibling lesson that may not be checked out

# 允许出现在文档、代码和测试中的两个微软官方主机名；其他外部链接一律视为违规。
# 为什么重要：教学材料应只引用官方文档与门户，避免夹带无关或不可信链接。
ALLOWED_HOSTS = {"learn.microsoft.com", "ai.azure.com"}
# 允许代码导入的第三方顶层包集合：azure（云 SDK）、agent_framework（agent 框架）、
# pydantic（数据模型，由框架间接安装）以及 foundry_common（本目录自己的模块）。
# 注释说明它与 requirements.txt 安装的内容对应；标准库模块用 sys.stdlib_module_names 放行。
THIRD_PARTY = {"azure", "agent_framework", "pydantic", "foundry_common"}  # what requirements.txt installs

# 正则：用于抓出任何像真实模型家族或厂商名称的字符串（忽略大小写），
# 例如形如“字母数字模型型号”或各家模型品牌的写法。
# 这里不把具体厂商名列在注释里，避免注释本身触发扫描；规则本体见下方两行源码。
# 为什么重要：部署里跑哪个模型由学习者自选，教学文件不应写死或暗示某个模型。
MODEL_NAMES = re.compile(
    r"\b(gpt[-\s]?\d|o[1-9]-(?:mini|pro|preview)|phi[-\s]?\d|mistral|mixtral|llama|claude|gemini|gemma|grok|deepseek"
    r"|qwen|cohere|command-r|granite|whisper|dall-?e|sora|mai-|text-embedding|ada-002|davinci)",
    re.IGNORECASE,
)
# 正则：识别标准 8-4-4-4-12 十六进制 GUID/UUID，例如租户、订阅、角色分配的内部 ID。
# 教学文件不应包含用户的真实目录对象标识，因此源码和文档都禁止出现这种形态。
GUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
# 正则：识别常见密钥/令牌形态——特定前缀的长随机串、认证头里的长令牌、
# 存储账户密钥字段、共享访问签名、JWT 风格的长串、私钥起始行，以及 32 位十六进制串。
# 为什么重要：防止示例或日志里无意留下真实或看起来真实的凭据；命中即视为违规。
SECRET_LIKE = re.compile(
    r"\bsk-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{30,}|AccountKey=|SharedAccessSignature|eyJ[A-Za-z0-9_\-]{20,}"
    r"|-----BEGIN|\b[0-9a-f]{32}\b"
)
# 正则：识别未完成标记（待办、待定、待修复、占位符等英文标记）。
# 交付物里不应留着“以后再补”的标记；本注释只用中文说明，不在注释里写出这些标记原文。
UNFINISHED = re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b|XXX|OFFLINE_TEST_RESULT")
# 正则：匹配货币符号后跟数字（如美元/欧元/英镑符号加价格）。
# 文档正文（去掉代码块后）不允许出现具体价格：云资源价格会变，写死会过期误导。
PRICE = re.compile(r"[$€£]\s?\d")
# 正则：匹配“数字 + 百分号”。本课刻意用“答对几题 / 共几题”而不是百分比来报告分数，
# 避免 20 题小样本的百分比带来虚假精确感，因此文档正文禁用百分比。
PERCENT = re.compile(r"\d\s?%")
# 正则：抓出文档里给 FOUNDRY_MODEL_DEPLOYMENT 赋值的字面值（允许等号后有引号），
# 用来校验所有示例都只写占位符，而不是某个真实部署名。
DEPLOYMENT_ASSIGNMENT = re.compile(r"FOUNDRY_MODEL_DEPLOYMENT\s*=\s*[\"']?([^\s\"']+)")
# 正则：抓出文档里给 FOUNDRY_PROJECT_ENDPOINT 赋值的字面值，
# 用来校验示例只写端点占位符，不泄露真实项目地址。
ENDPOINT_ASSIGNMENT = re.compile(r"FOUNDRY_PROJECT_ENDPOINT\s*=\s*[\"']?([^\s\"']+)")

# 正则：匹配 markdown 的围栏代码块——以三个反引号开头（可带语言名）到下一行三个反引号结束；
# DOTALL 让中间内容可跨行，MULTILINE 让首尾锚点按行生效。
# 分组 1 是语言名（可能为空），分组 2 是块内代码/文本。
FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE)
# 正则：匹配 markdown 行内链接 [文字](目标)，只捕获括号里的目标地址；
# 目标里不能有空白。用于收集文档里的外链、页内锚点和相对路径。
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

# README_QUOTES：README 的排错表格里逐字引用的 16 条提示消息（例如缺环境变量、缺包、版本不符、
# 登录/权限、404、400、429、非 HTTP 应答、模型身份未核实、中断、清理失败、未调用工具、
# 答案未正常结束、未尝试其他模型等）。
# 每条都必须同时出现在 README 与代码的字符串字面量里，防止文档写的报错与程序实际输出不一致。
# Messages that the README's troubleshooting table quotes. Each one must also be in a string literal of the code.
README_QUOTES = (
    "is not set. Set it first (README.md, step 3); this extra has no default for it.",
    "is not installed. Run: pip install -r requirements.txt",
    "This extra is written for Python 3.11 to 3.14; you are running",
    "Sign-in or permission problem. Run az login, then check that your account has the Foundry User role",
    "Not found (HTTP 404). Check the project endpoint and that the",
    "exists in this project.",
    "The service rejected the request (HTTP 400).",
    "Rate or quota limit (HTTP 429).",
    "is not an HTTP answer from the service (",
    "so the model identity is UNVERIFIED",
    "Stopped during",
    "could not delete the disposable agent",
    "The model did NOT call lookup_lesson, so its answer did not use the tool.",
    "The agent did NOT call lookup_lesson, so this answer did not use the tool.",
    "answers did not end normally",
    "No other model, connection or endpoint was tried.",
)
# GUIDE_QUOTES：连接指南里逐字引用的 7 条代码输出片段（如未尝试其他模型、HTTP 应答、
# 登录或权限问题、agent 的回答、计分类别、答案是否包含课程路径、工具调用记录）。
# 同样要求“指南里有、代码能打印出来”，由下面的双向检查逐条验证。
# Messages that 02_model_connections.md quotes.
GUIDE_QUOTES = (
    "No other model, connection or endpoint was tried.",
    "The service answered with HTTP",
    "Sign-in or permission problem",
    "The agent answered",
    "which counts as:",
    "The answer contains the lesson path the tool returned:",
    "Tool call:",
)

# COST_KEYS：把成本表里七行的可读名称（去掉反引号后的第一列文本）映射为简短键，
# 覆盖 01 脚本、指南里的列表脚本、03 脚本、04 脚本限定 5 题与全量 20 题、
# 以及 05 脚本限定 5 题与全量 20 题。测试会核对 README 成本表恰好有这七行。
COST_KEYS = {
    "01": "01_first_response.py",
    "listing": "the listing in part 2",
    "03": "03_prompt_agent.py",
    "04 limited": "04_agent_framework.py --limit 5",
    "04 full": "04_agent_framework.py (all 20 questions)",
    "05 limited": "05_agent_skill.py --limit 5",
    "05 full": "05_agent_skill.py (all 20 questions)",
}


# --------------------------------------------------------------------------------------
# Reading the documents
# --------------------------------------------------------------------------------------


# 小助手 read：按 UTF-8 读取文本文件并返回整个字符串。
# 测试里所有文档、代码、数据文件都用它读；统一编码避免 Windows 默认编码带来的乱码。
def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# 辅助函数 without_ticks：删掉文本里所有反引号（markdown 的行内代码标记）。
# 为什么需要：文档里常把命令或提示写成 `...`，去掉反引号后再与代码中的实际字符串比较，
# 可避免仅仅因为排版标记而误判“文档与代码不一致”。
def without_ticks(text: str) -> str:
    return text.replace("`", "")


# 辅助函数 code_blocks：返回文档里所有围栏代码块的 (语言, 代码文本) 列表。
# 输入是整篇 markdown；用模块级 FENCE 正则逐个查找，group(1) 是语言名、group(2) 是块内容。
# 后面的“每个代码块都要标语言”、提取列表脚本、提取示例输出都依赖它。
def code_blocks(text: str) -> list[tuple[str, str]]:
    """(language, code) for every fenced block."""
    return [(match.group(1), match.group(2)) for match in FENCE.finditer(text)]


# 辅助函数 prose：把围栏代码块整体删掉，只留下正文。
# 为什么需要：价格、百分比、外链、页内链接等规则只约束讲解文字；
# 代码示例里可能合法地出现类似符号或地址，不能误伤。
def prose(text: str) -> str:
    return FENCE.sub("", text)


# 辅助函数 sections：把 markdown 拆成 (标题级别, 标题文字, 正文) 三元组列表。
# 输入是整篇文档；输出按出现顺序排列，每段正文从该标题之后一直延伸到下一个标题之前
# （末尾换行会被去掉）。
# 关键点：必须跟踪代码围栏状态，围栏里的井号行（例如注释）不能被当成标题，
# 否则文档结构检查、锚点计算和“按标题取正文”都会出错。
def sections(text: str) -> list[tuple[int, str, str]]:
    """(level, title, body) for every heading that is not inside a fenced block. A body ends at the next heading."""
    found: list[tuple[int, str, list[str]]] = []
    # 状态变量 in_fence 记录“当前是否在围栏代码块内部”；初始在正文中，为 False。
    in_fence = False
    # 逐行扫描文档：每遇到以三个反引号开头的行就翻转 in_fence 状态；
    # 在围栏外才用正则匹配标题行（1–6 个井号加一个空格加标题文字），
    # 围栏内的井号行一律当作普通内容。
    for line in text.split("\n"):
        if line.startswith("```"):
            in_fence = not in_fence
        # 只有不在围栏内时才尝试匹配标题：行首 1 到 6 个 '#'、一个空格、标题文字，
        # 末尾空白（\s*$）不计入标题。匹配失败得到 None。
        heading = None if in_fence else re.match(r"(#{1,6}) (.+?)\s*$", line)
        if heading:
            # 命中标题时：井号个数决定级别（1 级是一级标题，最多 6 级），group(2) 是标题文字，
            # 第三个元素先放一个空列表，用来累积这一节的正文行。
            found.append((len(heading.group(1)), heading.group(2), []))
        # 非标题行：如果已经见过至少一个标题，就把它追加到最近一个标题的正文列表；
        # 文档开头、第一个标题之前的行不属于任何一节，直接忽略。
        elif found:
            found[-1][2].append(line)
    # 把累积的正文行用换行拼回字符串，与级别、标题一起组成最终的 (level, title, body) 列表返回。
    return [(level, title, "\n".join(body)) for level, title, body in found]


# 辅助函数 body_of：按标题文字精确取回某一节的正文。
# 用元组解包 `(body,) = ...` 断言恰好找到一节：若标题拼错或重复出现会直接报错，
# 这样文档标题被改动时测试会第一时间失败，而不是拿到空字符串继续误判。
def body_of(text: str, title: str) -> str:
    (body,) = [body for _, found, body in sections(text) if found == title]
    return body


# 辅助函数 slug：按 GitHub 生成标题锚点的规则，把标题文字转成链接锚点。
# 步骤：去掉反引号 → 转小写 → 只保留字母数字下划线、连字符和空格 → 去首尾空白 →
# 每个空格换成连字符。例如 'Evaluation exercise' → 'evaluation-exercise'。
# 用于检查页内链接是否指向真实标题、以及每个标题锚点是否唯一。
def slug(title: str) -> str:
    """The anchor that GitHub makes for a heading."""
    return re.sub(r"[^\w\- ]", "", title.lower().replace("`", "")).strip().replace(" ", "-")


# 辅助函数 anchors：返回整篇文档所有标题生成的锚点集合（对每个标题调用 slug）。
# 页内链接 #xxx 与相对链接里的 #片段 都必须命中这个集合。
def anchors(text: str) -> set[str]:
    return {slug(title) for _, title, _ in sections(text)}


# 辅助函数 links：提取文档正文（已去掉围栏代码块）里所有行内链接的目标地址。
# 返回按出现顺序排列的字符串列表，形如页内锚点 #xxx、https 外链或相对文件路径。
# 只看正文，避免把示例代码里的方括号误当链接。
def links(text: str) -> list[str]:
    return LINK.findall(prose(text))


# 辅助函数 hosts_in：从文本中抓出所有 http/https 地址里的主机名（小写、去重成集合）。
# 主机名取到第一个斜杠、空白、冒号、问号、井号、右括号等分隔符为止。
# 用于限制文档、代码和测试只能出现允许的官方主机、保留测试域名或本机回环地址。
def hosts_in(text: str) -> set[str]:
    return {host.lower() for host in re.findall(r"https?://([^/\s:?#)\]>\"'`]+)", text)}


# 辅助函数 table_rows：解析文本里所有 markdown 表格行，返回每行的单元格列表。
# 只处理以 '|' 开头的行：去掉首尾竖线和空白后按 '|' 切分，并 trim 每个单元格。
# 表头下的分隔行（每个单元格只由 '-'、':'、空格组成）会被跳过。
# 后面解析 README 的成本表、已测/未测状态表、文件清单表都靠它。
def table_rows(text: str) -> list[list[str]]:
    """The cells of every row of every table in `text`, without the header separators."""
    rows = []
    for line in text.split("\n"):
        if line.startswith("|"):
            # 先把行首尾的竖线及空白去掉，再按竖线切分成单元格，并对每个单元格去首尾空白；
            # 这样表格里为了对齐而加的空格不会影响取值。
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            # 判断是不是分隔行：如果每个单元格的字符都属于连字符、冒号、空格，
            # 说明这是 |---|---:| 这类表头分隔行，跳过；其余行才作为数据行加入结果。
            if not all(set(cell) <= set("-: ") for cell in cells):
                rows.append(cells)
    return rows


# --------------------------------------------------------------------------------------
# Reading the code
# --------------------------------------------------------------------------------------


# 辅助函数 literal_text：提取一个 Python 文件“可能打印出来”的全部字符串字面量文本。
# 为什么这样做：文档引用的报错消息应来自代码里的字符串，而不是注释或 docstring；
# 用 ast 静态解析源码，收集所有字符串常量（包括 f-string 里的固定文字片段），
# 排除 docstring 后按顺序拼成一个大字符串，再去掉反引号，供子串包含检查使用。
# 这样不必 import 或运行脚本，也能验证“文档里引用的提示确实写在代码里”。
def literal_text(path: Path) -> str:
    """The text that a Python file can print: its string literals (the fixed parts of f-strings too), no docstrings."""
    # 把源码解析成抽象语法树；只做静态分析，不执行文件里的任何代码。
    tree = ast.parse(read(path))
    # 收集 docstring 节点的身份集合（用 id() 记对象身份）：
    # 对模块、类、函数、异步函数，如果函数体第一条语句是字符串常量表达式，那它就是 docstring，
    # 不算“能打印出来的消息”，稍后从候选里剔除，避免文档引用了只存在于说明中的文字。
    docstrings = set()
    for node in ast.walk(tree):
        # 遍历所有语法树节点，只关注可能有 docstring 的四类节点：模块、类、普通函数、异步函数；
        # node.body 为空时跳过，避免索引越界。
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    # 列表推导：再次遍历全部节点，挑出“字符串常量的值且不是 docstring”的节点，
    # f-string 的固定文字部分在 AST 里也是字符串常量，因此也会被收进来；
    # 最后用换行把各片段连接，并调用 without_ticks 去掉反引号。
    pieces = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]
    return without_ticks("\n".join(pieces))


# 辅助函数 listing_script：从 02_model_connections.md 里找出“让学习者保存为 list_models.py”的
# 那段只读列表脚本。
# 做法：读取指南全部代码块，只保留语言标记为 python 且正文包含 'deployments.list' 的块；
# 用单元素解包断言恰好找到一块（找不到或找到多块都会报错），然后返回它的代码文本。
# 后面会把它当作待测脚本：检查它的导入、调用的 API、运行时的网络请求与输出。
def listing_script() -> str:
    """The script that part B of the guide tells a learner to save as list_models.py."""
    (code,) = [
        code for language, code in code_blocks(read(GUIDE)) if language == "python" and "deployments.list" in code
    ]
    return code


# 辅助函数 example_output：从指南里取出示例输出文本块——语言标记为 text 且以 'Deployments (' 开头的块。
# 同样用单元素解包确保恰好一块。它是运行列表脚本后输出应当逐行匹配的“标准答案”。
def example_output() -> str:
    (text,) = [code for language, code in code_blocks(read(GUIDE)) if language == "text" and code.startswith("Deployments (")]
    return text


# 测试辅助 run_listing：在当前进程里执行指南的列表脚本，但把所有外部依赖替换成测试替身。
# 输入 fake 是 support.FakeFoundry 假服务；关键字参数 env 是要临时设置的环境变量
# （值为 None 表示该变量不存在，用来模拟缺失配置）。
# 返回 (退出码, 标准输出, 标准错误, 网络守卫 guard)。
def run_listing(fake: support.FakeFoundry, **env: str | None):
    """Run the guide's listing script in this process against `fake`. Returns (exit code, stdout, stderr, guard)."""
    # 先调用 support.sync_project_class(fake) 生成一个“假的项目客户端类”（它内部会先导入真实类作为基类，
    # 所以必须在下面的 mock.patch 之前完成，否则会拿到被替换后的假类）。
    # 这个类在构造时绑定到 fake，把每个 SDK 调用翻译成对假服务的请求记录。
    project_cls = support.sync_project_class(fake)  # made before the patch below: it imports the real class
    # 准备两个内存文本缓冲区，分别接管脚本的标准输出与标准错误；code 默认 0，作为正常结束的退出码。
    out, err = io.StringIO(), io.StringIO()
    code = 0
    # 一次性进入六个上下文管理器，退出时全部自动还原，保证测试之间互不污染：
    # 1) support.environment(**env)：临时设置/删除指定环境变量；
    # 2) support.NetworkGuard().active() as guard：一旦有真实网络访问就记录并阻止，guard.attempts 为空才算通过；
    # 3) mock.patch('azure.ai.projects.AIProjectClient', project_cls)：把项目客户端换成假类；
    # 4) mock.patch('azure.identity.DefaultAzureCredential', support.FakeCredential)：把登录凭证换成假凭证；
    # 5) contextlib.redirect_stdout(out) 与 6) redirect_stderr(err)：把打印输出接到内存缓冲区。
    with (
        support.environment(**env),
        support.NetworkGuard().active() as guard,
        mock.patch("azure.ai.projects.AIProjectClient", project_cls),
        mock.patch("azure.identity.DefaultAzureCredential", support.FakeCredential),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        # 编译并执行列表脚本：compile(..., 'list_models.py', 'exec') 给代码一个虚拟文件名，
        # exec 在全新的 globals（__name__ 设为 '__main__'）里运行，使它像独立脚本一样启动；
        # 若脚本用 sys.exit(n) 结束，捕获 SystemExit 并记下退出码，其余异常照常抛出暴露问题。
        try:
            exec(compile(listing_script(), "list_models.py", "exec"), {"__name__": "__main__"})
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue(), guard


# 辅助函数 lines_of：把文本先去掉整体首尾空白，再按行拆分并去掉每行行尾空白。
# 用途：比较“脚本实际输出”与“指南示例输出”时忽略首尾空行和行尾多余空格，
# 只比较有意义的文本内容与行顺序。
def lines_of(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().split("\n")]


# --------------------------------------------------------------------------------------
# requirements.txt
# --------------------------------------------------------------------------------------


# 测试类 RequirementsTests：验证 requirements.txt 这份依赖清单的质量与诚实性。
# 覆盖：每条依赖都是“包名==精确版本”（不用范围号）；开头注释写明实测范围、支持的 Python 版本、
# 离线测试与真实运行所用版本；脚本用到的五个包都在清单里；
# 以及清单锁定的版本与当前环境实际安装版本一致（不一致时给出提示性跳过，而非判失败）。
# 为什么重要：锁定精确版本才能复现初学者的环境；注释里的“实测声明”必须与事实相符。
class RequirementsTests(unittest.TestCase):
    # pins() 不依赖实例状态，因此用 @staticmethod 声明；调用时写成 self.pins() 或
    # RequirementsTests.pins() 都可以，方便同文件其他测试复用同一份解析逻辑。
    @staticmethod
    # 辅助方法 pins：读取 requirements.txt，返回去掉空行和以 '#' 开头的注释行之后的依赖行列表。
    # 每行都是一个“包名==版本”的精确锁定项；注释与空行不参与版本比较。
    def pins() -> list[str]:
        # 把文件按行拆开并逐行 strip 空白，再用生成器表达式过滤空行和注释行；
        # 返回的是普通列表，供下面多个测试反复调用（每次重新读文件，不受其他测试影响）。
        lines = (line.strip() for line in read(REQUIREMENTS).split("\n"))
        return [line for line in lines if line and not line.startswith("#")]

    # 验证依赖清单的每一行都是精确锁定格式：先确认清单非空（防止空文件让后续循环“空通过”），
    # 再用正则断言每行形如“字母数字开头的包名 == 至少两段的数字版本”，例如 name==1.2 或 name==1.2.3。
    # 不允许 >=、~=、* 或范围写法：精确锁定才能保证不同机器装到同一版本。
    def test_every_line_is_an_exact_pin(self):
        self.assertTrue(self.pins())
        for line in self.pins():
            with self.subTest(line=line):
                self.assertRegex(line, r"^[A-Za-z0-9][A-Za-z0-9_.\-]*==\d+(\.\d+)+$")

    # 验证 requirements.txt 开头注释里的“实测声明”：只取以 '#' 开头的注释行拼接成 header，
    # 要求包含 'Live-validated ' 加 fc.LIVE_SCOPE 的完整范围说明、不包含相反声明 'NOT LIVE-VALIDATED'，
    # 并写明支持 Python 3.11 到 3.14、离线测试在四个版本上都通过、真实运行使用的是 3.13。
    # 为什么重要：依赖清单是学习者最先打开的安装入口，实测边界必须写得清楚且不自相矛盾。
    def test_the_header_names_the_live_run_and_the_python_range(self):
        header = "\n".join(line for line in read(REQUIREMENTS).split("\n") if line.startswith("#"))
        self.assertIn("Live-validated " + fc.LIVE_SCOPE, header)
        self.assertNotIn("NOT LIVE-VALIDATED", header)
        self.assertIn("3.11 to 3.14", header)
        self.assertIn("The offline tests passed on all four", header)
        self.assertIn("The live run used 3.13", header)

    # 验证脚本实际用到的第三方包都出现在锁定清单里：先取每行 '==' 前的包名并转小写组成集合，
    # 再断言集合至少包含 azure-ai-projects、azure-identity、openai、agent-framework-foundry、pydantic 五个包
    # （assertLessEqual 用在集合上表示“左边是右边的子集”）。
    # 为什么重要：漏写任何一个，学习者按清单安装后运行脚本就会缺包。
    def test_the_packages_that_the_scripts_use_are_pinned(self):
        pinned = {line.split("==")[0].lower() for line in self.pins()}
        self.assertLessEqual(
            {"azure-ai-projects", "azure-identity", "openai", "agent-framework-foundry", "pydantic"}, pinned
        )

    # 验证清单锁定的版本与当前运行测试的环境实际安装版本一致：
    # 对每条依赖用 importlib.metadata.version 查已安装版本；查不到则记为 'not installed'，
    # 与期望版本不同就记入 differences 列表。
    # 但差异只触发 skipTest（跳过并给出通知）而不是失败——因为升级依赖是允许的，
    # README 也建议先跑测试再升级；这里只是提醒“你环境里的版本与清单不同”。
    def test_the_pins_are_the_versions_that_these_tests_ran_against(self):
        differences = []
        for line in self.pins():
            name, wanted = line.split("==")
            try:
                found = importlib.metadata.version(name)
            # 包完全没有安装时，importlib.metadata.version 会抛 PackageNotFoundError；
            # 这里捕获它并把 found 记为 'not installed'，让后续差异消息更直白，而不是让测试因异常中断。
            except importlib.metadata.PackageNotFoundError:
                found = "not installed"
            if found != wanted:
                differences.append(f"{name}: requirements.txt says {wanted}, installed is {found}")
        # 如果存在任何版本差异，调用 self.skipTest 并附上每条差异（包名、清单版本、已安装版本）作为说明；
        # skipTest 会抛出 SkipTest 异常由 unittest 记为“跳过”，测试结果里能看到原因，但不会标红失败。
        if differences:
            # Upgrading is allowed (the README says to run the tests first), so this is a notice, not a failure.
            self.skipTest("the installed packages are not the pinned ones: " + "; ".join(differences))


# --------------------------------------------------------------------------------------
# What no file may contain, and what the code may call
# --------------------------------------------------------------------------------------


# 测试类 SourceTests：对“哪些文字可以出现在文件里、代码可以调用什么”做静态扫描。
# 它检查：没有文件写出真实模型/厂商名；没有 GUID 或像密钥的长串；文档、代码、依赖清单只提两个官方主机；
# 测试文件只额外允许保留测试域名与本机回环；没有未完成标记或模板占位符；
# 只有 require_env 能读环境变量；代码只用稳定 API、不索要凭据；只导入 requirements 安装的包
# 或标准库；04 脚本导入了课程教的三个名字；每个 Python 文件的 docstring 都诚实说明是否实测。
# 为什么重要：这些规则把“可分享、安全、可复现、不误导”的课程交付标准变成自动门禁。
# 注意：TESTS 是运行时从目录列出的全部测试文件，所以本文件自己的注释与文本也在扫描范围内。
class SourceTests(unittest.TestCase):
    # 验证所有交付文件都不写死真实模型名：扫描 DOCS、REQUIREMENTS、DATASET、CODE 以及 tests 目录所有测试文件；
    # 搜索前先把 fc.LIVE_SCOPE 这段“实测范围说明”从文本中删掉（唯一可能合法提到模型的位置就是那里，
    # 说明真实运行时用了什么；把它剔除后，其余任何地方出现模型家族/厂商名都算违规）。
    # 断言匹配为 None，失败消息直接指出命中的词。为什么重要：部署用哪个模型由学习者选择。
    def test_no_file_names_a_model(self):
        # The one place that may name the model is the sentence that says what the live run used.
        for path in [*DOCS, REQUIREMENTS, DATASET, *CODE, *TESTS]:
            with self.subTest(file=path.name):
                match = MODEL_NAMES.search(read(path).replace(fc.LIVE_SCOPE, ""))
                self.assertIsNone(match, match and f"{match.group(0)!r} is a model name: the learner chooses one")

    # 验证没有 GUID，也没有任何像密钥/令牌的字符串：扫描 DOCS、REQUIREMENTS、CODE 与全部测试文件（DATASET 不在其中），
    # 对每个文件分别断言 GUID 正则和 SECRET_LIKE 正则都找不到匹配。
    # 为什么重要：防止把租户/订阅/角色 ID 或真实凭据形态的示例误写进教学材料；
    # 第二条断言的消息说明它检查的是什么。
    def test_no_file_holds_an_identifier_or_anything_that_looks_like_a_key(self):
        for path in [*DOCS, REQUIREMENTS, *CODE, *TESTS]:
            text = read(path)
            with self.subTest(file=path.name):
                self.assertIsNone(GUID.search(text), "a GUID: a tenant, subscription or role ID")
                self.assertIsNone(SECRET_LIKE.search(text), "something that looks like a key or a token")

    # 验证文档、代码和依赖清单里出现的主机名只可能是 learn.microsoft.com 或 ai.azure.com：
    # 用 hosts_in 抓出全部地址的主机，去掉以 '<' 开头的占位符片段后，断言该集合是 ALLOWED_HOSTS 的子集。
    # 为什么重要：教学材料只应指向官方文档与门户，避免夹带无关或不可信的外部链接。
    def test_documents_code_and_requirements_name_only_the_two_microsoft_hosts(self):
        for path in [*DOCS, REQUIREMENTS, *CODE]:
            found = {host for host in hosts_in(read(path)) if not host.startswith("<")}
            with self.subTest(file=path.name):
                self.assertLessEqual(found, ALLOWED_HOSTS)

    # 验证测试文件额外允许两类地址：以 .invalid 结尾的保留测试域名（不会真正解析，符合 RFC 保留规则），
    # 以及本机回环地址 127.0.0.1。先把 .invalid 主机从结果里排除，再断言剩下的都属于
    # ALLOWED_HOSTS ∪ {'127.0.0.1'}。测试替身里用这些地址验证“不泄露端点/不联网”，因此需要白名单放行。
    def test_tests_use_only_reserved_test_hosts_and_loopback_besides_those_two(self):
        for path in TESTS:
            found = {host for host in hosts_in(read(path)) if not host.endswith(".invalid")}
            with self.subTest(file=path.name):
                self.assertLessEqual(found, ALLOWED_HOSTS | {"127.0.0.1"})

    # 验证没有未完成标记：对 DOCS、REQUIREMENTS、CODE 检查 UNFINISHED 正则（待办、待定、待修、占位标记等）；
    # 另外对两份文档检查不含双花括号形式的模板占位符（确保没有漏填的模板变量）。
    # 为什么重要：交付的课程不应留着“以后再补”的标记或未替换的模板。
    def test_nothing_is_unfinished(self):
        for path in [*DOCS, REQUIREMENTS, *CODE]:
            with self.subTest(file=path.name):
                self.assertIsNone(UNFINISHED.search(read(path)))
        for path in DOCS:
            with self.subTest(file=path.name):
                self.assertNotIn("{{", read(path))
                self.assertNotIn("}}", read(path))

    # 验证读取环境变量的代码只出现在 require_env 函数内部：
    # 对每个 CODE 文件解析 AST，先收集名为 require_env 的函数节点及其全部子节点 id 放入 inside 集合；
    # 再遍历全树，凡是属性访问 .environ/.getenv/.putenv 或同名变量，都断言该节点在 inside 中。
    # 为什么重要：配置读取集中在一个函数里，才能统一做“去空白、缺失即报错、不给默认值”的规则，
    # 也便于审计脚本到底依赖哪些环境变量。
    def test_the_environment_is_read_in_one_place_only(self):
        for path in CODE:
            tree = ast.parse(read(path))
            # inside 存放 require_env 函数体内所有语法树节点的对象 id；
            # 后面用 id(node) 做身份判断，区分“在函数内”与“在文件其他位置”的同名访问。
            inside = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "require_env":
                    inside.update(id(child) for child in ast.walk(node))
            # 遍历每个节点：若它是属性访问（ast.Attribute）就取属性名 node.attr，
            # 否则取可能存在的标识符名 node.id（普通变量名）；名字命中 environ/getenv/putenv 时
            # 断言它的 id 在 inside 里，否则报错“只有 require_env 可以读环境变量”。
            # subTest 带上文件名与行号，便于定位违规位置。
            for node in ast.walk(tree):
                name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
                if name in {"environ", "getenv", "putenv"}:
                    with self.subTest(file=path.name, line=node.lineno):
                        self.assertIn(id(node), inside, "only require_env may read the environment")

    # 验证脚本与指南里的列表脚本只用稳定、不索要凭据的 API 表面：
    # 把 CODE 各文件和从指南提取的 list_models.py 都解析成 AST；遍历所有节点：
    #   关键字参数不得叫 allow_preview、draft、include_credentials；
    #   属性访问不得叫 beta、to_prompt_agent；
    #   调用 get_openai_client 时不得传入 agent_name。
    # 为什么重要：这些预览/草稿/内测入口或凭据相关开关容易变动或导致密钥外泄；
    # 课程固定在稳定公开的 API 上，学习者的代码才不容易过时或踩安全坑。
    def test_the_code_stays_on_the_stable_surface_and_never_asks_for_credentials(self):
        trees = {path.name: ast.parse(read(path)) for path in CODE}
        trees["list_models.py (from the guide)"] = ast.parse(listing_script())
        for name, tree in trees.items():
            for node in ast.walk(tree):
                where = f"{name}, line {getattr(node, 'lineno', '?')}"
                if isinstance(node, ast.keyword):
                    self.assertNotIn(node.arg, {"allow_preview", "draft", "include_credentials"}, where)
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, {"beta", "to_prompt_agent"}, where)
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get_openai_client":
                    self.assertNotIn("agent_name", {keyword.arg for keyword in node.keywords}, where)

    # 验证代码只导入标准库、requirements 清单安装的包或本目录模块：
    # 对 CODE 各文件与指南列表脚本，收集所有 Import（可能有多个别名）与 ImportFrom（仅 level==0 的绝对导入），
    # 取顶层包名组成 roots；用 sys.stdlib_module_names 排除标准库后，断言剩下的集合是 THIRD_PARTY 的子集。
    # 为什么重要：如果代码导入了清单没列出的第三方包，学习者按 requirements 安装后就会报缺包。
    def test_the_code_imports_only_what_requirements_txt_installs(self):
        trees = {path.name: ast.parse(read(path)) for path in CODE}
        trees["list_models.py (from the guide)"] = ast.parse(listing_script())
        for name, tree in trees.items():
            roots = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    roots.add((node.module or "").split(".")[0])
            with self.subTest(file=name):
                self.assertLessEqual({root for root in roots if root not in sys.stdlib_module_names}, THIRD_PARTY)

    # 验证 04_agent_framework.py 确实从某处导入了课程讲解的三个名字：Agent、FoundryChatClient、FoundryAgent。
    # 只收集 ast.ImportFrom 里的别名并断言三者为已导入集合的子集。
    # 为什么重要：保证脚本用到的就是课文教的那套 API，而不是悄悄用了别的写法让学习者对不上号。
    def test_script_04_imports_the_three_names_that_the_lesson_teaches(self):
        imported = {
            alias.name
            for node in ast.walk(ast.parse(read(EXTRA / "04_agent_framework.py")))
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertLessEqual({"Agent", "FoundryChatClient", "FoundryAgent"}, imported)

    # 验证每个 Python 文件都在 docstring 里诚实说明实测状态：
    # 对 CODE 里的文件，取模块 docstring（换行压成空格后）必须包含 'Live-validated ' 加 LIVE_SCOPE，
    # 且不能出现 'not live-validated' 这种否定声明；
    # 对 tests 目录所有测试文件及本文件，docstring 小写后必须包含 'offline tests'，说明这些是离线测试。
    # 为什么重要：标签写清楚“哪些真跑了、哪些没跑”，学习者才知道结论的边界；
    # 这里只检查 docstring 文本，不执行被测代码。
    def test_every_python_file_says_what_was_and_was_not_run_live(self):
        for path in CODE:
            with self.subTest(file=path.name):
                docstring = ast.get_docstring(ast.parse(read(path))) or ""
                self.assertIn("Live-validated " + fc.LIVE_SCOPE, docstring.replace("\n", " "))
                self.assertNotIn("not live-validated", docstring.lower())
        for path in [*TESTS, THIS_FILE]:
            with self.subTest(file=path.name):
                docstring = ast.get_docstring(ast.parse(read(path))) or ""
                self.assertIn("offline tests", docstring.lower())


# --------------------------------------------------------------------------------------
# The shape of the two documents
# --------------------------------------------------------------------------------------


# 测试类 DocumentTests：验证两份 markdown 文档的结构与链接是否健康。
# 覆盖：开头就写明实测范围；每篇只有一个一级标题、锚点唯一、标题层级不跳级；
# 每个代码块都标语言；指南有教师版/学员版/参考答案三部分；README 的评估练习标题锚点固定；
# 外链只用 https 且落在两个官方主机；页内锚点与相对文件链接都能落到真实标题/文件；
# 文件清单表恰好列出目录里的全部文件与文件夹（排除约定项）。
# 为什么重要：文档结构错乱或链接失效会直接影响初学者照着做的体验。
class DocumentTests(unittest.TestCase):
    # 验证两份文档都在开头 900 个字符内出现 fc.LIVE_SCOPE（实测范围说明），
    # 并且全文不出现 'NOT LIVE-VALIDATED' 的相反声明。为什么重要：读者打开文档第一时间就该知道哪些已实测。
    def test_each_document_says_up_front_what_was_run_live(self):
        for path in DOCS:
            with self.subTest(file=path.name):
                self.assertIn(fc.LIVE_SCOPE, read(path)[:900])
                self.assertNotIn("NOT LIVE-VALIDATED", read(path))

    # 验证两篇文档的标题结构：提取所有 (level, title, body) 后，
    # 一级标题恰好 1 个；所有标题生成的 slug 互不重复（否则页内锚点会指向错误小节）；
    # 相邻标题层级只能保持或下降一级（after <= before + 1），不允许从二级直接跳到四级。
    def test_each_document_has_one_title_unique_anchors_and_no_skipped_heading_level(self):
        for path in DOCS:
            found = sections(read(path))
            levels = [level for level, _, _ in found]
            slugs = [slug(title) for _, title, _ in found]
            with self.subTest(file=path.name):
                self.assertEqual(levels.count(1), 1)
                self.assertEqual(len(slugs), len(set(slugs)), "two headings make the same anchor")
                # 用 zip(levels, levels[1:]) 取每一对相邻标题的级别：后一个级别最多比前一个深一层；
                # 如果跳级，说明中间漏了小标题，导航层级会断掉。
                for before, after in zip(levels, levels[1:]):
                    self.assertLessEqual(after, before + 1, "a heading level is skipped")

    # 验证两份文档里每个围栏代码块都标了语言（python、text、bash 等）。
    # 为什么重要：明确语言才能正确高亮，也区分“要运行的代码”和“示例输出”。
    # subTest 用代码前 40 个字符做标识，方便定位是哪个块没标。
    def test_every_code_block_names_its_language(self):
        for path in DOCS:
            for language, code in code_blocks(read(path)):
                with self.subTest(file=path.name, code=code[:40]):
                    self.assertTrue(language)

    # 验证连接指南的三个关键标题都存在：'Part A: Instructor Guide'（教师讲解）、
    # 'Part B: Learner Exercise (Read-Only)'（学员只读练习）、'Answer Key for Instructors'（参考答案）。
    # 为什么重要：课程采用“先讲解后练习、答案分开”的结构，标题缺失会让学习者找不到正文或误看答案。
    def test_the_guide_has_its_two_parts_and_the_answer_key(self):
        titles = [title for _, title, _ in sections(read(GUIDE))]
        for wanted in ("Part A: Instructor Guide", "Part B: Learner Exercise (Read-Only)", "Answer Key for Instructors"):
            self.assertIn(wanted, titles)

    # 验证 README 中 slug 为 'evaluation-exercise' 的标题恰好是一个二级标题 'Evaluation exercise'。
    # 为什么重要：其他课程通过锚点 #evaluation-exercise 链接到这一节，标题级别和文字不能随意变。
    def test_the_readme_has_the_evaluation_exercise_heading_that_other_lessons_link_to(self):
        found = [(level, title) for level, title, _ in sections(read(README)) if slug(title) == "evaluation-exercise"]
        self.assertEqual(found, [(2, "Evaluation exercise")])

    # 验证文档里的外部链接（目标里含 '://' 的）都是 https，且主机为 learn.microsoft.com 或 ai.azure.com
    # （或以它们开头的路径）。为什么重要：复习资料只应引导到官方 HTTPS 页面，杜绝不安全的 http 或第三方链接。
    def test_links_go_to_https_pages_on_the_two_microsoft_hosts(self):
        for path in DOCS:
            for target in links(read(path)):
                if "://" in target:
                    with self.subTest(file=path.name, link=target):
                        self.assertRegex(target, r"^https://(learn\.microsoft\.com|ai\.azure\.com)(/|$)")

    # 验证页内链接（以 '#' 开头）都指向同文档中真实存在的标题锚点：
    # 先用 anchors 算出本文档全部锚点，再对每个页内链接断言 target[1:] 在集合里。
    def test_in_page_links_land_on_a_heading(self):
        for path in DOCS:
            known = anchors(read(path))
            for target in links(read(path)):
                if target.startswith("#"):
                    with self.subTest(file=path.name, link=target):
                        self.assertIn(target[1:], known)

    # 验证相对路径链接都能到达真实文件；若链接带 #片段 且目标是 markdown，片段还要命中目标文件的标题锚点。
    # 做法：跳过页内链接和外链；把目标按 '#' 切成文件名与片段，相对当前文档目录解析成绝对路径；
    # 如果文件不存在、是缺少同级 X2-FoundryLocal 的实验外链且 SIBLING 目录也不存在，就跳过该链接；
    # 否则断言文件存在，并在有片段且为 .md 时断言片段在其锚点集合中。
    def test_relative_links_reach_a_file_and_a_heading_in_it(self):
        for path in DOCS:
            for target in links(read(path)):
                if target.startswith("#") or "://" in target:
                    continue
                name, _, fragment = target.partition("#")
                resolved = (path.parent / name).resolve()
                with self.subTest(file=path.name, link=target):
                    if not resolved.exists() and name.startswith("../X2-FoundryLocal/") and not SIBLING.exists():
                        continue  # the Foundry Local extra is checked out in the course repository, not always here
                    self.assertTrue(resolved.exists(), "the link points at nothing")
                    if fragment and resolved.suffix == ".md":
                        self.assertIn(fragment, anchors(read(resolved)))

    # 验证 README 的 'Files in This Folder' 表格与实验目录的实际内容完全一致（不多不少）。
    # 做法：取该节正文的表格行，挑出恰好 2 列且首列不是 'File' 的行，用反引号正则抽出首列里的文件名；
    # 再列出 EXTRA 目录下一层内容，跳过隐藏项（以 '.' 开头）、__pycache__ 以及需要学习者自行保存的 list_models.py，
    # 文件夹名后加 '/' 以区分目录。最后断言两个集合相等：新增文件忘了写进表格、或表格写了不存在的文件都会被发现。
    def test_the_files_table_lists_every_file_in_the_folder_and_nothing_else(self):
        listed = set()
        for cells in table_rows(body_of(read(README), "Files in This Folder")):
            if len(cells) == 2 and cells[0] != "File":
                listed.add(re.search(r"`([^`]+)`", cells[0]).group(1))
        present = {
            path.name + ("/" if path.is_dir() else "")
            for path in EXTRA.iterdir()
            # list_models.py is what a learner saves from part 2. A virtual environment and the caches are not ours.
            if not path.name.startswith(".") and path.name not in {"__pycache__", "list_models.py"}
        }
        self.assertEqual(listed, present)


# --------------------------------------------------------------------------------------
# What the documents say about the code
# --------------------------------------------------------------------------------------


# 测试类 ClaimTests：核对 README 与指南里的“文字承诺”是否和代码、课程真实情况一致。
# 覆盖：最小权限的角色、先决条件与费用提醒是否写全且没有夸大权限；不写会过期的价格、百分比，
# 不写已有独立实验的主题；所有配置赋值都用占位符而不是真实值；文档里的变量名、提示语、标签、
# 工具参数、智能体命名规则与代码一致；评估练习的示例评分、手算分母与人工复核要求写清楚；
# 文档引用程序输出时逐字一致，指南里的连接说明与存储定义示例也照代码真实输出描述。
# 为什么重要：初学者会把文档当作事实来源，任何夸大权限、承诺价格或与代码脱节的示例都会误导他们。
class ClaimTests(unittest.TestCase):
    # 验证 README 写全了“入门必读”的要点：用角色名 Foundry User（最小权限）、Microsoft Entra 登录、
    # az login、需要 Azure subscription、注意 quota（配额）与 region（区域）、提醒 can cost money（可能产生费用）、
    # 占位符 <your-deployment-name>、跳转 02_model_connections.md 的指引，
    # 以及运行测试的推荐命令 'python -m unittest discover -s tests'。
    # 同时断言不出现过度授权的角色名（Azure AI Developer、Cognitive Services、Foundry Owner、Azure AI Owner），
    # 防止文档把“够用的最小权限”误写成更宽的角色。
    def test_the_readme_names_the_least_privilege_role_the_prerequisites_and_the_cost_warning(self):
        text = read(README)
        # wanted 元组列出 README 必须出现的原文片段；每个片段单独用 subTest 断言，
        # 这样即使缺了多处，失败报告也会一次列全所有缺失项。
        for wanted in (
            "Foundry User",
            "Microsoft Entra",
            "az login",
            "Azure subscription",
            "quota",
            "region",
            "can cost money",
            "<your-deployment-name>",
            "02_model_connections.md",
            "python -m unittest discover -s tests",
        ):
            with self.subTest(wanted=wanted):
                self.assertIn(wanted, text)
        # other 元组列出不应出现的宽权限角色/旧称（如 Azure AI Developer、Cognitive Services 及两个 Owner 角色）；
        # assertNotIn 保证文档没有暗示学习者去申请超出必要的权限。
        for other in ("Azure AI Developer", "Cognitive Services", "Foundry Owner", "Azure AI Owner"):
            with self.subTest(other=other):
                self.assertNotIn(other, text)

    # 验证两份文档的正文（用 prose 去掉围栏代码块，只看讲解文字）不写价格、不写百分比、不写某个已有独立实验的主题：
    # 价格与折扣会变化，写死就会过期；百分比没有分母容易夸大成绩；该主题在别的实验里讲，这里不重复。
    # 对每篇文档用 subTest 分别断言 PRICE、PERCENT 与 MAI 三个正则都找不到匹配。
    def test_the_documents_name_no_price_no_percentage_and_no_topic_that_has_its_own_lab(self):
        for path in DOCS:
            # prose 先剥掉围栏代码块，避免把示例输出或命令行里的数字误当成“文档承诺的价格/百分比”；
            # 只看作者写的正文，检查才公平。
            text = prose(read(path))
            with self.subTest(file=path.name):
                self.assertIsNone(PRICE.search(text), "a price: they change, so the docs quote none")
                self.assertIsNone(PERCENT.search(text), "a percentage: report a score with its denominator")
                self.assertIsNone(re.search(r"\bMAI\b", text), "that topic has its own folder")

    # 验证文档里所有“给部署名/项目终结点赋值”的位置都使用占位符，而不是真实资源名：
    # 先去掉行内代码的反引号，让 `VAR=值` 这类写法也能被正则识别；
    # 部署/模型名赋值只允许 <your-deployment-name> 或 <connection-name>/<model-name> 两种占位；
    # 终结点赋值只允许 <your-project-endpoint>；再精确检查 README 的 'Step 3: Set two environment variables' 一节，
    # 确保那里恰好只出现这两种对应占位符（没有混入别的值）。
    def test_every_assignment_of_a_setting_uses_a_placeholder(self):
        for path in DOCS:
            text = without_ticks(read(path))
            with self.subTest(file=path.name):
                for value in DEPLOYMENT_ASSIGNMENT.findall(text):
                    self.assertIn(value, {"<your-deployment-name>", "<connection-name>/<model-name>"})
                for value in ENDPOINT_ASSIGNMENT.findall(text):
                    self.assertEqual(value, "<your-project-endpoint>")
        # body_of 取出指定标题下的完整正文；这里单独抽查 Step 3，因为这是学习者真正复制粘贴环境变量的地方，
        # 必须严格只包含占位符（部署名一种、终结点一种），多一个或少一个值都可能让人误填。
        step = body_of(read(README), "Step 3: Set two environment variables")
        self.assertEqual(set(DEPLOYMENT_ASSIGNMENT.findall(step)), {"<your-deployment-name>"})
        self.assertEqual(set(ENDPOINT_ASSIGNMENT.findall(step)), {"<your-project-endpoint>"})

    # 验证文档写出的环境变量名与代码实际读取的变量名完全一致：
    # README 的 Step 3 必须同时出现 fc.ENDPOINT_VARIABLE 与 fc.DEPLOYMENT_VARIABLE，指南里也提到部署名变量。
    # 为什么重要：文档里的变量名拼错一个字母，学习者设了环境变量脚本也读不到，排查会非常困惑。
    def test_the_documents_use_the_names_that_the_code_reads(self):
        step = body_of(read(README), "Step 3: Set two environment variables")
        self.assertIn(fc.ENDPOINT_VARIABLE, step)
        self.assertIn(fc.DEPLOYMENT_VARIABLE, step)
        self.assertIn(fc.DEPLOYMENT_VARIABLE, read(GUIDE))

    # 验证 README 对“提示语、标签、工具参数、智能体命名规则、数据集规模”的描述与代码常量一一对应：
    # 包含 fc.FIRST_PROMPT 原文与 fc.AGENT_NAME_PREFIX 前缀；前缀之后恰好 12 个随机字符（文档说 '12 random characters'）；
    # 话题长度范围 '1 to 60 characters' 对应 fc.MAX_TOPIC_LENGTH；数据集有 20 道题（文档说 '20 made-up'）；
    # 五个标签逐一以反引号形式出现；且 '--limit' 参数同时出现在 README 与 04 脚本里。
    def test_the_readme_describes_the_prompt_the_labels_the_tool_and_the_agent_name_as_the_code_has_them(self):
        text = read(README)
        self.assertIn(fc.FIRST_PROMPT, text)
        self.assertIn(fc.AGENT_NAME_PREFIX, text)
        # 实际生成一个智能体名，把总长度减去前缀长度应为 12，用来核对文档所说的“12 个随机字符”；
        # 这样文档数字一旦与实现不符，测试会立刻发现（new_agent_name 是纯本地字符串拼接，不访问网络）。
        self.assertEqual(len(fc.new_agent_name()) - len(fc.AGENT_NAME_PREFIX), 12)
        self.assertIn("12 random characters", text)
        self.assertIn(f"1 to {fc.MAX_TOPIC_LENGTH} characters", text)
        self.assertEqual(len(fc.load_dataset()), 20)
        self.assertIn("20 made-up", text)
        for label in fc.LABELS:
            self.assertIn(f"`{label}`", text)
        self.assertIn("--limit", text)
        self.assertIn("--limit", read(EXTRA / "04_agent_framework.py"))

    # 验证 README 评估练习里给的示例答案，按代码里 fc.score_labels 的评分规则确实得到文档描述的结果：
    # 示例 'I think this is a setup question' 首词是 i，不是五个标签之一，因此判为无效（invalid）而不是答错（wrong）；
    # 取数据集第一题、把该句作为它的预测来打分，断言 correct 为 0、invalid 为 1。
    # 为什么重要：练习示例是学习者对“什么样的回答算无效”的第一印象，必须与真实评分器一致。
    def test_the_evaluation_exercise_example_is_scored_as_the_readme_says(self):
        sentence = "I think this is a setup question"
        self.assertIn(sentence, read(README))
        first = fc.load_dataset(limit=1)
        score = fc.score_labels({first[0]["id"]: sentence}, first)
        self.assertEqual((score["correct"], score["invalid"]), (0, 1))

    # 验证 README 的 'Evaluation exercise' 一节把评估方法讲完整了：要求写出分母（denominator）、
    # 画混淆表（confusion table）、人工对照标准标签（gold label）复核、贴出模型推理过程（tracing），
    # 并明确禁止用模型充当评分器（'Do not use a model as the grader'）。
    # 为什么重要：这些要求保证练习是在训练“人工核对评估”的能力，而不是把判断外包给模型。
    def test_the_evaluation_exercise_asks_for_the_denominator_the_hand_review_and_no_model_grader(self):
        body = body_of(read(README), "Evaluation exercise")
        for wanted in ("denominator", "confusion table", "by hand", "gold label", "tracing", "Do not use a model as the grader"):
            with self.subTest(wanted=wanted):
                self.assertIn(wanted, body)

    # 验证 README 引用的提示消息都真实存在：把 README 去掉反引号后作为文档侧文本，
    # 把所有 CODE 文件里非 docstring 的字符串常量用 literal_text 拼起来作为代码侧文本；
    # 对 README_QUOTES 中每一条，同时断言它出现在文档里、也出现在代码字符串里。
    # 为什么重要：文档里抄的报错/提示若与程序实际输出不同，学习者会怀疑自己看到的输出是不是有问题。
    def test_the_readme_quotes_messages_that_the_code_prints(self):
        # 并行准备两份文本：文档侧去掉反引号（避免行内代码的标记把句子切断）；
        # 代码侧把每个源文件的字符串常量用换行连接（f-string 的固定部分也计入，动态变量处自然断开）。
        readme, literals = without_ticks(read(README)), "\n".join(literal_text(path) for path in CODE)
        for quote in README_QUOTES:
            with self.subTest(quote=quote):
                self.assertIn(quote, readme)
                self.assertIn(quote, literals)

    # 与上一个测试同样的双向检查，但对象换成 02_model_connections.md 指南与 GUIDE_QUOTES：
    # 指南里引用的每条消息都必须既出现在指南正文，又出现在代码字符串常量中。
    def test_the_guide_quotes_messages_that_the_code_prints(self):
        guide, literals = without_ticks(read(GUIDE)), "\n".join(literal_text(path) for path in CODE)
        for quote in GUIDE_QUOTES:
            with self.subTest(quote=quote):
                self.assertIn(quote, guide)
                self.assertIn(quote, literals)

    # 验证指南里“连接说明”和“已保存定义”的原样引用与程序输出一致：
    # note 是 fc.CONNECTION_NOTE 的开头（说明把项目连接误当部署名时脚本不会去查询它），断言它出现在指南里；
    # 并断言指南包含 f'The stored definition {fc.describe_model("<connection-name>/<model-name>")} .' 这种由
    # 真实函数现场生成的描述，以及 fc.describe_model 对 '...'、'.../...' 等占位输入的输出版本。
    # 为什么重要：连接名、模型名的描述格式由代码决定，指南必须用同一套措辞，学习者才能把屏幕上的输出对上号。
    def test_the_guide_quotes_the_connection_note_and_the_stored_definition_as_the_code_prints_them(self):
        guide = without_ticks(read(GUIDE))
        note = "FOUNDRY_MODEL_DEPLOYMENT looks like a project connection ('<connection-name>/<model-name>'), not a deployment name, so this script does not look it up"
        self.assertTrue(fc.CONNECTION_NOTE.startswith(note))
        self.assertIn(note, guide)
        self.assertIn(f"The stored definition {fc.describe_model('<connection-name>/<model-name>')}.", guide)
        self.assertIn(fc.describe_model("..."), guide)
        self.assertIn(fc.describe_model(".../..."), guide)


# --------------------------------------------------------------------------------------
# The listing script in part B of the guide
# --------------------------------------------------------------------------------------


# 测试类 ListingScriptTests：验证 02_model_connections.md 指南 B 部分那段“只读列表脚本”的行为。
# 这段脚本让学习者在不创建任何资源的前提下，列出项目里的部署与连接各自“看得到什么”。
# 测试用 support.FakeFoundry 这个离线假项目替身来运行指南里的脚本（run_listing 会把它注入为 SDK 客户端），
# 依次验证：输出与指南展示的示例一致且只发两次 GET 读取；不需要部署名环境变量；
# 只读、不询问且不打印连接里保存的敏感内容；某一侧被拒绝时仍给出解释并打印另一侧；
# 没有终结点时在发请求前就退出；长列表截断并说明；缺字段显示“未报告”；终端转义字符被转义。
# 为什么重要：这段脚本是学习者第一次接触“读操作权限边界”的示范，必须真的只读、不泄密、出错也可理解。
class ListingScriptTests(unittest.TestCase):
    # 验证指南里的列表脚本在理想情况下：输出与指南中展示的示例输出逐行一致（lines_of 规整行尾后比较），
    # 退出码 0、标准错误为空；没有触发任何“禁止的联网尝试”（guard.attempts 为空），假项目也没有收到意料之外的请求；
    # 并且恰好发出两次 GET：先读部署列表、再读连接列表。
    # 为什么重要：文档展示的示例必须是脚本真实会打印的内容，请求顺序也决定了学习者看到的先后。
    def test_it_prints_what_the_guide_shows_after_two_read_requests(self):
        # FakeFoundry 是一个内存里的假项目：它记录收到的每个请求（方法、路径、查询串、请求头），
        # 并按预设返回部署/连接列表，甚至在列表中故意放入敏感字段来检验脚本会不会打印它们；
        # 全程不联网，因此可以在离线测试里放心运行指南脚本。
        fake = support.FakeFoundry()
        code, out, err, guard = run_listing(fake)
        self.assertEqual((code, err), (0, ""))
        # guard.attempts 是网络守卫记录下的“试图访问真实网络”的调用列表；为空说明脚本只和假项目交互。
        # fake.unexpected 则收集假项目收到但测试没预料到的请求；为空说明脚本没有多余的 API 调用。
        self.assertEqual(guard.attempts, [])
        self.assertEqual(fake.unexpected, [])
        self.assertEqual(lines_of(out), lines_of(example_output()))
        # 把假项目实际收到的请求投影成 (方法, 路径) 二元组列表，与期望的两次读取严格比较：
        # 第一次 GET 部署列表，第二次 GET 连接列表（路径都拼接在 support.PROJECT_PATH 之下）。
        # 用列表比较而不是集合比较，同时锁定了“顺序”和“没有多余请求”。
        self.assertEqual(
            [(request.method, request.path) for request in fake.requests],
            [("GET", f"{support.PROJECT_PATH}/deployments"), ("GET", f"{support.PROJECT_PATH}/connections")],
        )

    # 验证列表脚本不依赖部署名：即使把 FOUNDRY_MODEL_DEPLOYMENT 显式设为 None，它也能正常退出（码 0、无错误），
    # 并打印 'Deployments (' 开头的列表。为什么重要：只看资源清单的人可能还没有部署任何模型，
    # 脚本不应因为缺少与“列表”无关的环境变量而罢工。
    def test_it_needs_no_deployment_name(self):
        code, out, err, _ = run_listing(support.FakeFoundry(), FOUNDRY_MODEL_DEPLOYMENT=None)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Deployments (", out)

    # 验证“只读且不泄密”的承诺：遍历假项目收到的每个请求，断言方法永远是 GET；
    # 请求路径加查询串里绝不出现 credentials 字样（不会去请求连接凭据）；请求头里没有 api-key；
    # 再断言脚本的输出与错误里不出现假项目预设的几个敏感值（目标地址、密钥、元数据）以及终结点主机名。
    # 为什么重要：连接对象里可能带有密钥类信息，演示脚本只应展示“名字/类型/目标”等公开元数据，
    # 绝不能顺手读取或打印凭据，也不应把项目终结点暴露到输出里。
    def test_it_only_reads_and_never_asks_for_or_prints_what_a_connection_holds(self):
        fake = support.FakeFoundry()
        _, out, err, _ = run_listing(fake)
        for request in fake.requests:
            self.assertEqual(request.method, "GET")
            self.assertNotIn("credentials", (request.path + str(request.query)).lower())
            self.assertNotIn("api-key", {name.lower() for name in request.headers})
        for secret in (support.SECRET_TARGET, "secret-target.invalid", support.SECRET_KEY, support.SECRET_METADATA):
            self.assertNotIn(secret, out + err)
        self.assertNotIn("test-resource", out + err, "the endpoint must not be printed")

    # 验证“一边被拒绝、另一边照常显示”的容错：依次模拟连接列表被拒（403）与部署列表被拒（403）两种情形。
    # 假项目在被拒绝的请求上抛出的错误消息里故意带了秘密文本 'SECRET-ERROR-TEXT'，
    # 用来证明脚本只给出友好的原因说明（could not list: Sign-in or permission problem），而不会把原始错误文本打印出来；
    # 同时断言另一侧列表的标题仍然出现、退出码仍为 0、输出不含终结点主机名。
    # 最后还检查指南里写明了同样的提示语。为什么重要：只有一项权限时学习者仍应看到能看的那部分，
    # 并明白缺的是什么权限，而不是整个脚本崩掉或泄露原始报错。
    def test_a_refused_list_is_explained_and_the_other_list_still_prints(self):
        for refused, shown in (("connections", "Deployments ("), ("deployments", "Connections (")):
            with self.subTest(refused=refused):
                # 每个子场景都用全新的假项目，互不污染；fake.fail 按“方法 + 路径正则 + 状态码 + 错误消息”
                # 让匹配的那次请求返回失败（这里只匹配以 /connections 或 /deployments 结尾的 GET）。
                fake = support.FakeFoundry()
                fake.fail("GET", rf"/{refused}$", 403, message="SECRET-ERROR-TEXT")
                code, out, err, _ = run_listing(fake)
                self.assertEqual((code, err), (0, ""))
                self.assertIn("  could not list: Sign-in or permission problem", out)
                self.assertIn(shown, out)
                self.assertNotIn("SECRET-ERROR-TEXT", out)
                self.assertNotIn("test-resource", out)
        self.assertIn("could not list: Sign-in or permission problem", without_ticks(read(GUIDE)))

    # 验证缺少项目终结点时脚本“提前失败、不发任何请求”：FOUNDRY_PROJECT_ENDPOINT 设为 None 后运行，
    # 应返回退出码 2（require_env 的统一报错码），标准错误包含 'FOUNDRY_PROJECT_ENDPOINT is not set'，
    # 标准输出为空且假项目没有收到任何请求。为什么重要：配置不完整时应给出明确、可操作的提示，
    # 而不是带着空地址去尝试连接然后抛出一串难懂的异常。
    def test_without_an_endpoint_it_stops_before_any_request(self):
        fake = support.FakeFoundry()
        code, out, err, _ = run_listing(fake, FOUNDRY_PROJECT_ENDPOINT=None)
        self.assertEqual(code, 2)
        self.assertIn("FOUNDRY_PROJECT_ENDPOINT is not set", err)
        self.assertEqual((out, fake.requests), ("", []))

    # 验证长列表的截断规则：把假项目的部署列表换成 30 个名字有规律的部署（test-deployment-00 到 29），
    # 运行后只应打印其中 25 行（以两个空格加 test-deployment- 开头的行恰好 25 行），
    # 并出现说明行 '  ... only the first 25 are shown'。
    # 为什么重要：防止资源很多时把屏幕（和初学者）淹没，同时明确告知“还有更多没显示”，不制造“已全部列出”的错觉。
    def test_a_long_list_is_cut_after_25_rows_and_says_so(self):
        fake = support.FakeFoundry()
        fake.listed_deployments = [dict(fake.deployment, name=f"test-deployment-{number:02d}") for number in range(30)]
        code, out, err, _ = run_listing(fake)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(len([line for line in out.split("\n") if line.startswith("  test-deployment-")]), 25)
        self.assertIn("  ... only the first 25 are shown", out)

    # 验证需要的数据缺失时脚本仍能完整输出一行：把部署换成一个只有 type 与 name 的极简对象（bare-deployment），
    # 它没有模型名、版本、SKU 等信息；断言输出里该行对三个缺失字段都显示 'not reported'，
    # 而发布方式显示 'none (native)'，字段之间用 ' | ' 分隔。
    # 为什么重要：真实接口返回的对象常常缺可选字段；用“未报告”占位而不是崩溃或留空，才能让读者区分
    # “没有这项信息”与“脚本没去取”。
    def test_a_deployment_that_reports_less_prints_not_reported_for_the_gaps(self):
        fake = support.FakeFoundry()
        fake.listed_deployments = [{"type": "ModelDeployment", "name": "bare-deployment"}]
        code, out, err, _ = run_listing(fake)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("  bare-deployment | not reported | not reported | not reported | none (native)", out)

    # 验证终端转义注入防护：给部署名塞入 ANSI 转义序列（evil 后跟 ESC[31m 再跟 name），正常打印会把后续文字变红，
    # 恶意名称甚至能伪装输出、清除屏幕或伪造提示。脚本应把控制字符替换成 '?'，因此输出中不含 ESC 字符，
    # 并出现 '  evil?[31mname | '。为什么重要：资源名可以由他人创建，打印前净化控制字符是终端输出的基本安全习惯。
    def test_a_terminal_escape_in_a_name_is_not_printed(self):
        fake = support.FakeFoundry()
        fake.listed_deployments = [dict(fake.deployment, name="evil\x1b[31mname")]
        code, out, err, _ = run_listing(fake)
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("\x1b", out)
        self.assertIn("  evil?[31mname | ", out)


# --------------------------------------------------------------------------------------
# The cost table in the README
# --------------------------------------------------------------------------------------


# 测试类 CostTableTests：验证 README 的“Cost（成本）”表格与实际离线运行测量出的请求数、模型调用数一致。
# 做法：一个测试直接解析 README 的 Cost 表；另外几个测试用离线假项目真实跑一遍各脚本，
# 数出“发出的 HTTP 请求数”和“收到的模型响应数”，与表中该行的数字比对。
# 这样文档里告诉初学者的“这一步大约发几次请求、调用几次模型”不会变成拍脑袋的数字。
# 所有运行都走离线的假项目，不消耗真实额度。
class CostTableTests(unittest.TestCase):
    # table() 只读取 README 文本并做解析，不依赖实例属性，因此声明为静态方法，便于各测试用 self.table() 复用。
    @staticmethod
    # 解析 README 的 Cost 小节表格，返回 {行标签: (请求数, 模型调用数)} 的字典。
    # 筛选规则：只取恰好 3 列、且第 2、3 列都是纯数字的行；第 1 列用 without_ticks 去掉反引号作为键。
    # 表头行和说明行因列数或非数字被自然跳过。
    def table() -> dict[str, tuple[int, int]]:
        rows = {}
        for cells in table_rows(body_of(read(README), "Cost")):
            # 用列数与 isdigit 作为“这是数据行”的判据，避免把表头或带文字的注释行当成计数；
            # 返回值用 int 转换，后续可直接做数值相等比较。
            if len(cells) == 3 and cells[1].isdigit() and cells[2].isdigit():
                rows[without_ticks(cells[0])] = (int(cells[1]), int(cells[2]))
        return rows

    # measured() 同样是纯函数式的测量辅助：每次调用自己新建假项目、加载脚本、跑完再返回统计，
    # 不依赖测试实例，也不在测试之间共享状态，因此用 @staticmethod。
    @staticmethod
    # 辅助方法 measured：用离线替身完整运行一个脚本，返回 (请求数, 模型调用数) ——
    # 即 fake.requests 的条数与 fake.responses 的条数。
    # 参数：script 是脚本文件名；argv 传给脚本的额外命令行参数（如 --limit 5）；
    # aio 表示该脚本是否走异步客户端（04 智能体框架脚本为 True）。
    # 断言退出码为 0、网络守卫没有拦截到真实联网尝试、假项目没有收到意外请求，
    # 保证测到的是脚本“正常路径”的真实调用量。
    def measured(script: str, argv: list[str] | None = None, aio: bool = False) -> tuple[int, int]:
        """(requests, model calls) that one offline run of the script sends."""
        fake = support.FakeFoundry()
        module = support.load_script(script)
        # support.environment() 提供干净的环境变量；support.offline 把模块里的 SDK 客户端替换成假项目，
        # 并开启网络守卫（任何真实联网尝试都会被记录/拦截）；run_main 在上下文中执行脚本主函数，
        # 返回 (退出码, 标准输出, 标准错误)。三个上下文管理器保证测试结束即恢复原状，不污染其他测试。
        with support.environment(), support.offline(module, fake, aio=aio) as guard:
            code, out, err = support.run_main(module, argv)
        # 如果脚本异常退出，直接带着标准错误信息断言失败，便于一眼看到原因；
        # 随后再确认守卫与假项目都没有发现“越界”的调用，测量结果才可信。
        assert code == 0, err
        assert guard.attempts == [] and fake.unexpected == []
        return len(fake.requests), len(fake.responses)

    # 验证 README 的 Cost 表恰好包含本测试文件要检查的七行（由 COST_KEYS 定义：01、列表脚本、03、04 限 5 题、04 全量等）。
    # 用集合相等而不是“子集”比较：表格少行或多出没被测试覆盖的行都会被发现，
    # 从而保证下面每个断言用到的键都存在、且没有“无人验证”的表格行。
    def test_the_table_has_the_seven_rows_that_these_tests_check(self):
        self.assertEqual(set(self.table()), set(COST_KEYS.values()))

    # 验证 01_first_response.py 的离线实测调用量等于 README 表格里对应那一行的数字。
    def test_script_01_sends_what_the_table_says(self):
        self.assertEqual(self.measured("01_first_response.py"), self.table()[COST_KEYS["01"]])

    # 验证 03_prompt_agent.py（带工具调用的提示智能体）的离线实测调用量与表格中该行一致；
    # 工具循环会带来比简单问答更多的请求，这里用真实运行数字来核实文档。
    def test_script_03_sends_what_the_table_says(self):
        self.assertEqual(self.measured("03_prompt_agent.py"), self.table()[COST_KEYS["03"]])

    # 验证 04_agent_framework.py 加上 --limit 5 参数时，实测调用量与表格中“该脚本只跑 5 题”那一行一致：
    # 传入 ['--limit', '5'] 并把 aio 设为 True（该脚本用异步客户端）。
    def test_script_04_with_a_limit_of_5_sends_what_the_table_says(self):
        measured = self.measured("04_agent_framework.py", ["--limit", "5"], aio=True)
        self.assertEqual(measured, self.table()[COST_KEYS["04 limited"]])

    # 验证指南里的只读列表脚本的实测调用量（两次 GET 读取）等于表格中对应行的数字；
    # 这里直接复用 run_listing，统计假项目收到的请求数与响应数。
    def test_the_listing_sends_what_the_table_says(self):
        fake = support.FakeFoundry()
        run_listing(fake)
        self.assertEqual((len(fake.requests), len(fake.responses)), self.table()[COST_KEYS["listing"]])

    # 验证 04 脚本全量运行那一行的数字与 test_agent_framework.py 实际测得的完整运行计数一致：
    # support.FULL_RUN_REQUESTS 与 support.FULL_RUN_MODEL_CALLS 由那个测试模块共享，
    # 表格值必须等于这对常量。为什么重要：全量运行比较耗时，本文件不重复跑，而是以共享常量为“单一事实来源”，
    # 避免两处数字各说各话。
    def test_the_full_run_row_is_the_count_that_test_agent_framework_measures(self):
        self.assertEqual(
            self.table()[COST_KEYS["04 full"]], (support.FULL_RUN_REQUESTS, support.FULL_RUN_MODEL_CALLS)
        )

    # 验证 README 在步骤说明里引用的“本步成本”与 Cost 表一致：
    # 对 01 与 03 两步，正文应出现 'Cost: N requests, M model call' 且数字取自表格对应行；
    # 对列表脚本，模型调用数必须为 0，正文应出现 'Cost: N requests, no model calls'。
    # 为什么重要：学习者往往只看 Step 里的这句提示，它必须与总表数字同步，否则会以为两处互相矛盾。
    def test_the_steps_quote_the_same_counts(self):
        readme, table = read(README), self.table()
        for key in ("01", "03"):
            requests, calls = table[COST_KEYS[key]]
            with self.subTest(script=COST_KEYS[key]):
                self.assertIn(f"Cost: {requests} requests, {calls} model call", readme)
        requests, calls = table[COST_KEYS["listing"]]
        self.assertEqual(calls, 0)
        self.assertIn(f"Cost: {requests} requests, no model calls", readme)


# 测试类 LiveRunClaimTests：专门防止“实测声明”被夸大。
# 课程文件会带上“已真实运行验证”的标签和横幅，但真实跑过的范围是有限的（只跑过某个项目里的某个部署、
# 只跑过全量 20 题与 5 题冒烟，没有验证真实项目连接、没有验证其他模型/部署类型、没有验证仅凭某角色是否够用等）。
# 本类检查 README 的状态表、横幅、指南与费用说明，确保：只对真正跑过的项声称“完整执行”，
# 没跑过的项保持 'Not run' 或 'Unverified' 可见；标签与横幅写明实测范围与未覆盖项；
# 费用表用“至少”的措辞，并如实写出实测那次运行实际发送的请求数。
# 为什么重要：对初学者而言，“已实测”是最强背书，任何夸大都会让他们在没被验证的场景里踩坑后措手不及。
class LiveRunClaimTests(unittest.TestCase):
    """The live label must say what ran, and no more: the label, the banner and the status table stay together."""

    # status() 只是读取并解析 README 里的一张表，不依赖实例状态，因此声明为静态方法。
    @staticmethod
    # 解析 README 的 'What We Tested, and What We Did Not' 小节表格，返回 {项目: 状态文字}。
    # 只取恰好 3 列的行；键是去掉反引号后的第一列（被测试的功能/场景），值是第二列去掉星号标记后的文字
    # （如 'Executed in full'、'Executed (smoke)'、'Not run'、'Unverified'）。
    # 第三列（说明/证据）不参与本测试的字典，只用于读者查阅。
    def status() -> dict[str, str]:
        rows = {}
        for cells in table_rows(body_of(read(README), "What We Tested, and What We Did Not")):
            if len(cells) == 3:
                rows[without_ticks(cells[0])] = cells[1].replace("*", "")
        return rows

    # 验证状态表只对真实完整跑过的四项声称 'Executed in full'：脚本 01 首答、指南 B 部分的列表脚本、
    # 脚本 03 提示智能体、脚本 04 全部 20 题；而对只跑过 5 题的脚本 04 限定版，状态必须是 'Executed (smoke)'
    # （冒烟测试，只验证能跑通一小部分），不能写成完整执行。
    # 快速冒烟与完整验证被严格区分，学习者才知道“跑过”到底覆盖了多少。
    def test_the_status_table_claims_a_live_run_only_for_what_ran(self):
        status = self.status()
        for name in (
            "Script 01, the first response",
            "The listing in part 2 of 02_model_connections.md",
            "Script 03, the prompt agent",
            "Script 04, all 20 questions",
        ):
            with self.subTest(row=name):
                self.assertEqual(status[name], "Executed in full")
        self.assertEqual(status["Script 04 with --limit 5"], "Executed (smoke)")

    # 验证没跑过的内容没有被藏起来或含糊带过：七项应明确标为 'Not run' ——
    # 真实项目连接及指南 A 部分、真实环境下的畸形工具参数、HTTP 429 配额错误、其他模型或部署类型、
    # 在 3.11/3.12/3.14 上对真实项目的运行、macOS 与 Linux、门户操作步骤与角色名称；
    # 而“仅凭 Foundry User 角色是否够用”这一项必须标为 'Unverified'（未核实），既不是 Not run 也不是已证实。
    # 为什么重要：把“没测”如实留在表里，是课程诚实性的底线。
    def test_the_status_table_keeps_what_was_not_run_visible(self):
        status = self.status()
        for name in (
            "A real project connection, and part A of 02_model_connections.md",
            "Malformed tool arguments, live",
            "HTTP 429 (quota)",
            "Any other model or deployment type",
            "The scripts against a real project on Python 3.11, 3.12 and 3.14",
            "macOS and Linux",
            "The portal steps and role names",
        ):
            with self.subTest(row=name):
                self.assertEqual(status[name], "Not run")
        self.assertEqual(status["Foundry User as the only role"], "Unverified")

    # 验证 README 的实测状态小节正文里写明了 fc.LIVE_SCOPE（真实运行的完整范围说明），
    # 这样状态表和顶部标签指向同一次运行，不会出现“标签说一套、表格说另一套”的情况。
    def test_the_status_table_names_the_run_that_the_label_describes(self):
        self.assertIn(fc.LIVE_SCOPE, body_of(read(README), "What We Tested, and What We Did Not"))

    # 验证程序输出的顶部标签横幅 fc.BANNER 以 'Live-validated ' 加 fc.LIVE_SCOPE 开头，
    # 并且横幅与 README 开头 900 个字符都明确点出三个未覆盖的关键点：
    # project connections（真实项目连接）、other models（其他模型）、Foundry User as the only role（仅用该角色的情形）。
    # 为什么重要：横幅是学习者运行脚本时最先看到的声明，必须和 README 一样把“没验证什么”讲清楚。
    def test_the_banner_and_the_readme_name_what_the_live_run_did_not_cover(self):
        self.assertTrue(fc.BANNER.startswith("Live-validated " + fc.LIVE_SCOPE))
        for what in ("project connections", "other models", "Foundry User as the only role"):
            with self.subTest(item=what):
                self.assertIn(what, fc.BANNER)
                self.assertIn(what, read(README)[:900])

    # 验证文档对“只用 Foundry User 角色是否足够”的说法始终带有未核实标记：
    # README 中对应表述必须照原样出现 'Foundry User is enough (UNVERIFIED)'，指南里也要出现 'UNVERIFIED'。
    # 为什么重要：这条结论可能影响学习者申请权限，必须明确标注尚未在真实环境中核实，不能写成定论。
    def test_the_foundry_user_claim_is_called_unverified(self):
        self.assertRegex(read(README), r"Foundry User is enough \(UNVERIFIED\)")
        self.assertIn("UNVERIFIED", read(GUIDE))

    # 验证费用说明的措辞与事实：Cost 小节必须出现 '(at least)' 与 'minimums'，
    # 表示表中数字是最低估计而非上限（实际调用可能因模型重试、网络等因素更多）；
    # 同时正文如实写出实测那次运行实际发送了 '49 requests, 45 of them model calls'（49 次请求、其中 45 次模型调用）。
    # 为什么重要：既不能让初学者误把下限当上限，也不能让“实测发送量”被含糊成与表格对不上的数字。
    def test_the_cost_table_gives_minimums_and_the_text_says_what_the_live_run_sent(self):
        cost = body_of(read(README), "Cost")
        self.assertIn("(at least)", cost)
        self.assertIn("minimums", cost)
        self.assertIn("49 requests, 45 of them model calls", cost)

    # 验证 README 说明了输出里“模型”那一行实际显示的是部署名：正文必须包含原句
    # 'in our live run it was the deployment name'。为什么重要：很多初学者会把部署名当成模型家族名，
    # 以为换部署就是换模型；文档提前澄清这一行是“你在自己项目里起的部署名字”。
    def test_the_model_line_is_explained_as_the_deployment_name(self):
        self.assertIn("in our live run it was the deployment name", read(README))


# 支持直接运行本文件（python test_docs.py）来执行文档测试；通过 unittest 命令发现时走的是同一组测试方法。
if __name__ == "__main__":
    # unittest.main() 会自动发现本模块中所有 TestCase 子类的 test_* 方法并运行，最后打印结果摘要；
    # 以非零退出码反映失败数。它不访问网络，只读取本地文件并运行离线替身脚本。
    unittest.main()

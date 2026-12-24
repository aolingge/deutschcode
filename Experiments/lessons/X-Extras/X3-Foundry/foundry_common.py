"""Shared helpers for the hosted Foundry extra (X3).

Live-validated against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11
(a native deployment only; see README.md, "What We Tested, and What We Did Not"). The tests in
tests/ run the code against a fake, in-process transport only.

This module makes no network calls and imports the Foundry packages only inside the two
functions that need them, so the scorer, the lookup tool and their tests run without any
Azure account.

Exit codes used by the scripts: 0 finished, 1 failed, 2 not set up (for example a missing
environment variable). No script falls back to another model, connection or endpoint.
"""

from __future__ import annotations

# 导入说明：json 读取本地题库；os 读取环境变量；re 做正则匹配（答案归一化、整词匹配、错误码过滤）；
# sys 写标准错误；uuid 生成一次性代理名；Path 定位题库文件；Any 仅用于类型注解。全部是标准库，不联网。
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

# Pydantic 用来定义工具参数模型 LookupLessonArguments：既做严格校验（禁止额外字段、不做类型强转），
# 又能一键导出 JSON Schema 交给模型和服务端。
from pydantic import BaseModel, ConfigDict, Field, field_validator

# HERE 是本文件所在目录（X3-Foundry）；题库 support_questions.json 就放在它旁边，所以脚本从哪个目录启动都能找到它。
HERE = Path(__file__).resolve().parent
# 默认题库路径：20 道带标准答案的合成支持问题，只读的本地 JSON 文件。
DEFAULT_QUESTIONS = HERE / "support_questions.json"

# 环境变量名常量：FOUNDRY_PROJECT_ENDPOINT 指向你的 Foundry 项目地址；脚本只从环境变量读取，不写死在代码里。
ENDPOINT_VARIABLE = "FOUNDRY_PROJECT_ENDPOINT"
# 环境变量名常量：FOUNDRY_MODEL_DEPLOYMENT 是你在项目里给模型部署起的名字；故意没有默认值，避免误用别人的或错误的部署。
DEPLOYMENT_VARIABLE = "FOUNDRY_MODEL_DEPLOYMENT"  # no default value, on purpose

# 退出码约定：0 成功，1 失败（请求/响应/清理出错），2 未配置好（缺环境变量、Python 版本不符、缺依赖或技能审查未通过）。
EXIT_OK, EXIT_FAILED, EXIT_NOT_SET_UP = 0, 1, 2

# The five labels every question must get, and the extra column for answers that are not a label.
# 五个合法标签（顺序固定，评分与表格都按它来）：setup 安装配置、notebook 具体笔记本问题、concept 概念原理、
# ethics 公平/隐私/责任、other 其它课程问题。模型最终必须输出其中一个。
LABELS = ("setup", "notebook", "concept", "ethics", "other")
# 额外的“无效”列：回答为空或不是五个标签之一时归到这里；它不是合法标签，只参与统计和混淆矩阵。
INVALID = "invalid"

# 工具参数 topic 的最大长度（60 字符）：既限制模型把整段话塞进参数，也让查课匹配保持在短主题范围内。
MAX_TOPIC_LENGTH = 60
# 一次性代理名前缀：加上 12 位随机十六进制后缀组成唯一名字；脚本被中断时可在 Foundry 门户按此前缀找到残留代理并手动删除。
AGENT_NAME_PREFIX = "ai4beg-disposable-"  # lets you find and delete a leftover agent by hand

# 01 脚本发送的唯一提示词：短小、合成、费用低，仅用于验证“能不能收到一次云端回答”。
FIRST_PROMPT = "Explain what a perceptron is in one sentence."
# 03/04/05 的工具测试题：明确要求模型用 lookup_lesson 查“哪一课讲感知机”；它是固定的合成问题，不来自真实用户。
LOOKUP_QUESTION = "Which lesson in the course covers the perceptron? Use the tool to find it."

# 实测范围声明（2026-12-11，使用当时原生部署的模型，具体名称只写在 LIVE_SCOPE 常量里）；所有脚本开头都会打印，明确哪些情况没有验证过。
LIVE_SCOPE = "against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11"
BANNER = (
    f"Live-validated {LIVE_SCOPE}, with a native deployment only. "
    "Not validated live: project connections, other models, Foundry User as the only role. "
    "See README.md, 'What We Tested, and What We Did Not'."
)

# 评分规则（rubric）原文：五个标签的定义 + 只输出一个小写标签词。它是提示代理保存的 instructions 的一部分，
# 也是 04 Route 1 和 05 的 Agent 的系统指令基础。文字经过实测，不要随意改动。
# The rubric: the same wording is used for every route in this extra.
RUBRIC = """You sort questions from learners of an AI course into exactly one label.
Labels:
setup - installing or configuring software, environments, kernels, hardware or cloud workspaces
notebook - a problem or question about running a specific lesson notebook
concept - a question about how an AI idea works
ethics - fairness, privacy, responsibility, or safe and honest use of AI
other - anything else about the course itself
Reply with the label only: one lowercase word and nothing else."""

# 唯一的工具例外规则：当消息问“哪一课覆盖某主题”时，调用 lookup_lesson 并回复它返回的标题和路径；
# 其它情况仍只回标签。它和 RUBRIC 拼成 INSTRUCTIONS 存进服务端提示代理。
TOOL_RULE = (
    "One exception: when a message asks which lesson of the course covers a topic, call the "
    "lookup_lesson tool with a short topic and reply with the title and path that it returns."
)

# 组合指令 = 评分规则 + 工具规则；服务端提示代理（03、04 Route 2）保存的就是这个字符串，
# 而 04 Route 1 与 05 只把 RUBRIC 当 instructions（工具由框架单独声明）。
INSTRUCTIONS = f"{RUBRIC}\n{TOOL_RULE}"


# --------------------------------------------------------------------------------------
# Settings and error messages
# --------------------------------------------------------------------------------------


# 函数说明：读取必填环境变量并去掉首尾空白。输入 name 是变量名；输出非空字符串值。
# 为空（未设置或全是空白）时打印“怎么设置”的提示（README 第 3 步）并以退出码 2 终止整个进程。
# 为什么没有默认值：默认 endpoint/部署名可能把请求发到错误项目或产生意外费用，宁可让初学者先配置清楚。
def require_env(name: str) -> str:
    """Return a required environment variable. There is deliberately no default value."""
    # os.environ.get(name, '').strip()：未设置按空串处理；只有空白字符也算没设置。
    value = os.environ.get(name, "").strip()
    # 写标准错误并抛出 SystemExit(2)：Python 会把退出码交给操作系统；它是“未配置好”，不是程序崩溃。
    if not value:
        print(
            f"{name} is not set. Set it first (README.md, step 3); this extra has no default for it.",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_NOT_SET_UP)
    return value


# 函数说明：判断模型引用是否形如“<connection-name>/<model-name>”，即通过项目连接（connection）访问模型，
# 而不是原生部署名。输入 str 或 None；输出 bool。只是一个启发式检查（看有没有斜杠），并不向服务验证。
def is_connection_reference(model: str | None) -> bool:
    """A model stored as "<connection-name>/<model-name>" comes through a project connection."""
    # bool(model) 先排除 None 和空串；带斜杠的名字在后续流程中走“连接说明”分支，不当作部署去查询。
    return bool(model) and "/" in model


# 函数说明：生成唯一的一次性代理名，格式为 ai4beg-disposable-<12 位十六进制>。
# 输出可直接作为 agent_name；总长 30 字符，只用小写字母、数字和连字符，满足代理命名规则；
# 随机后缀避免与并发/历史运行重名，前缀便于识别和清理。
def new_agent_name() -> str:
    """A unique, disposable agent name (letters, digits and hyphens; well under 63 characters)."""
    # uuid.uuid4().hex 是 32 位随机十六进制串，取前 12 位（约 48 位随机性）；碰撞概率极低，无需查询服务端是否重名。
    return f"{AGENT_NAME_PREFIX}{uuid.uuid4().hex[:12]}"


# 函数说明：检查 Python 版本是否在 3.11–3.14（含两端）。不在范围内时把当前版本写到标准错误并以退出码 2 结束。
# 为什么限制：本实验的异步 SDK 与类型语法只在这些版本上验证过，旧/新版本可能导入失败或行为不同。
def require_supported_python() -> None:
    """The hosted extras are written for Python 3.11 to 3.14."""
    # sys.version_info[:2] 取 (主版本, 次版本) 元组；元组比较即先比主版本再比次版本。
    if not (3, 11) <= sys.version_info[:2] <= (3, 14):
        # 打印实际版本，方便对照 requirements.txt 创建正确的虚拟环境。
        print(
            f"This extra is written for Python 3.11 to 3.14; you are running "
            f"{sys.version_info.major}.{sys.version_info.minor}.",
            file=sys.stderr,
        )
        raise SystemExit(EXIT_NOT_SET_UP)


# 函数说明：云端 SDK 导入失败时的统一处理入口。输入 error 是 ImportError；无返回值（总是以 SystemExit 结束或继续抛出）。
# 先检查 Python 版本（版本不支持时那才是根因），再指出缺的包名和安装命令，避免初学者面对长 traceback。
def exit_for_missing_package(error: ImportError) -> None:
    """Replace a long traceback with one instruction a beginner can follow."""
    # 先调用版本检查：若在不受支持的 Python 上，“版本不对”比“缺包”更准确，提示也更可操作。
    require_supported_python()  # on an unsupported Python the version is the real problem
    # error.name 是缺失的模块名；提示执行 pip install -r requirements.txt，然后以退出码 2 结束。
    print(f"The package '{error.name}' is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(EXIT_NOT_SET_UP)


# 函数说明：生成器，按广度优先顺序产出 error 本身及它包装的内层异常（Agent Framework 会把 SDK 错误包好几层）。
# 每个异常检查 inner_exception、__cause__（显式 raise ... from）和 __context__（隐式异常链）；
# 用 seen 记录对象 id 去重、最多看 8 个，防止循环引用导致无限循环。
def _error_chain(error: BaseException):
    """The error and the errors wrapped inside it (Agent Framework wraps SDK errors), without repeats."""
    seen: set[int] = set()
    queue = [error]
    # 队列非空且未超过 8 个就继续；上限防止病态异常链拖慢或卡住错误处理。
    while queue and len(seen) < 8:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        # 把三种内层异常引用排到队尾；getattr 让没有 inner_exception 的异常安全地贡献 None（下一轮被跳过）。
        queue += [getattr(current, "inner_exception", None), current.__cause__, current.__context__]


# 函数说明：把底层 SDK/网络异常翻译成初学者能照着排查的一两句说明。输入 error 与可选 model（用于判断说法）；输出字符串。
# 安全约束：不回显 endpoint、原始错误文本或响应体（可能含内部信息）；
# 并且永远声明“没有尝试其它模型、连接或端点”——本实验不会静默回退到别的部署。
def explain_failure(error: BaseException, model: str | None = None) -> str:
    """Turn an SDK error into a short, honest message.

    It never prints the endpoint, the error text or a response body, and it always says that
    nothing else was tried: this extra never falls back to another model, connection or endpoint.
    """
    # 延迟导入 azure 的认证异常类：只有真正处理云端错误时才需要 azure-core，离线评分与工具测试不依赖 Azure SDK。
    from azure.core.exceptions import ClientAuthenticationError

    # 展开整个异常链：取出第一个整数 HTTP 状态码；判断链中是否有 ClientAuthenticationError；
    # 从各层提取错误 code，并只接受 1–60 位、仅含字母数字/点/下划线/连字符的安全字符串，防止任意文本进入输出；
    # model 带斜杠时称为 connection，否则称为 deployment，提示文字与用户实际配置对应。
    chain = list(_error_chain(error))
    status = next((e.status_code for e in chain if isinstance(getattr(e, "status_code", None), int)), None)
    signed_out = any(isinstance(e, ClientAuthenticationError) for e in chain)
    codes = [getattr(e, "code", None) or getattr(getattr(e, "error", None), "code", None) for e in chain]
    code = next((c for c in codes if isinstance(c, str) and re.fullmatch(r"[\w.\-]{1,60}", c)), None)
    code_text = f" (error code: {code})" if code else ""
    subject = "connection" if is_connection_reference(model) else "deployment"

    # 401/403 或认证异常：提示重新 az login，并确认账号在项目或 Foundry 资源上有 Foundry User 角色。
    if signed_out or status in (401, 403):
        reason = (
            "Sign-in or permission problem. Run `az login`, then check that your account has the "
            "Foundry User role on your Foundry project or its Foundry resource (README.md, prerequisites)."
        )
    # 404：endpoint 或部署/连接名不对；提示检查项目地址与 FOUNDRY_MODEL_DEPLOYMENT 里的名字。
    elif status == 404:
        reason = (
            f"Not found (HTTP 404). Check the project endpoint and that the {subject} named in "
            f"{DEPLOYMENT_VARIABLE} exists in this project."
        )
    # 400：服务拒绝了请求；常见原因是部署名不存在、不可用或不适用于这次调用（例如不是聊天模型）。
    elif status == 400:
        reason = (
            f"The service rejected the request (HTTP 400). The {subject} named in {DEPLOYMENT_VARIABLE} may be "
            "missing, unavailable or not usable for this call."
        )
    # 429：触发速率或配额限制；建议等一分钟再跑，或申请更多配额。
    elif status == 429:
        reason = "Rate or quota limit (HTTP 429). Wait a minute and run the script again, or ask for more quota."
    # 其它 HTTP 状态：只显示状态码，不展开响应正文。
    elif status is not None:
        reason = f"The service answered with HTTP {status}."
    # 没有 HTTP 状态码：可能是超时、DNS/网络错误、本地 SDK 错误等；先查网络和项目地址。
    else:
        reason = (
            f"The run stopped with an error that is not an HTTP answer from the service ({type(error).__name__}). "
            "Check your network connection and the project endpoint first."
        )
    # 统一后缀：说明没有尝试别的模型/连接/端点，让读者明确失败就是失败，不存在悄悄回退。
    return f"{reason}{code_text} No other model, connection or endpoint was tried."


# 函数说明：判断创建代理失败后，服务端是否仍可能留下了代理。输入 failure 是创建阶段捕获的异常（可为 None）；输出 bool。
# 仅当异常明确带 400/401/403/404/422 状态码时返回 False（服务端明确拒绝创建）；超时/断连/None 等一律返回 True。
# 用途：finally 中宁可多尝试一次删除，也不要漏删一个可能在计费/占位的残留代理。
def agent_may_exist(failure: BaseException | None) -> bool:
    """False only when the service clearly refused the create call (HTTP 400, 401, 403, 404 or 422)."""
    return getattr(failure, "status_code", None) not in (400, 401, 403, 404, 422)


# 辅助函数：异常状态码是 404 时返回 True。清理时“删除一个本来就不存在的代理”视为干净（删除操作是幂等的）。
def is_not_found(error: BaseException) -> bool:
    return getattr(error, "status_code", None) == 404


# 函数说明：生成清理失败的警告文本。输入 agent_name 与可选 error；输出多行提示字符串。
# detail 优先取 HTTP 状态码，其次取异常类名（不回显原始错误文本），提醒用户到 Foundry 门户手动删除并给出可识别的前缀。
def cleanup_warning(agent_name: str, error: BaseException | None = None) -> str:
    detail = "the service did not confirm the deletion"
    # 默认细节是“服务未确认删除”；若带了异常，则显示 HTTP 状态码或异常类名。
    if error is not None:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
    # 拼出 WARNING 全文：代理可能仍存在，并告诉用户在门户按 ai4beg-disposable- 前缀查找。
    return (
        f"WARNING: could not delete the disposable agent '{agent_name}' ({detail}). It may still exist. "
        f"Delete it in the Foundry portal; agents made by this extra start with '{AGENT_NAME_PREFIX}'."
    )


# 函数说明：统一报告一次性代理的删除结果并返回退出码。输入 agent_name、result（删除接口返回值）与 error（若抛出异常）。
# 返回 0 表示确认没有残留（删除成功，或本来就不存在 404）；返回 1 表示可能残留。这个结果会被 max() 合并进脚本退出码。
def report_cleanup(agent_name: str, result: Any = None, error: BaseException | None = None) -> int:
    """Print what happened when the disposable agent was deleted. Returns an exit code (0 = nothing left behind).

    `result` is what the delete call returned; `error` is the exception it raised instead.
    """
    # 404 说明代理本来就不存在（可能创建被拒或已删），按“没有残留”处理，返回 0。
    if error is not None and is_not_found(error):
        print(f"Cleanup: agent '{agent_name}' was not found, so nothing was left behind.")
        return EXIT_OK
    # 抛了其它异常，或服务返回的对象没有明确 deleted is True：不能确认已删，警告到 stderr 并返回 1。
    if error is not None or getattr(result, "deleted", None) is not True:
        print(cleanup_warning(agent_name, error), file=sys.stderr)
        return EXIT_FAILED
    # 明确 deleted=True：打印清理成功（含所有版本），返回 0。
    print(f"Cleanup: deleted agent '{agent_name}' and all of its versions.")
    return EXIT_OK


# 函数说明：把存储的模型引用翻译成大白话。输入 model 是 str 或 None；输出一句说明。
# None/空 -> 说明“没有模型引用（不符合预期）”；含斜杠 -> 用 partition 拆成项目连接名与模型名；否则 -> 普通部署名。
# printable 会把每一段清洗并截断到 60 字符，防止异常长文本刷屏。
def describe_model(model: str | None) -> str:
    """Say in plain words how a stored model reference is resolved."""
    # 三种情况分别处理：缺失、连接引用（第一个斜杠之前是连接名、之后是模型名）、原生部署名。
    if not model:
        return "has no model reference (unexpected)"
    # 含斜杠：partition 只按第一个斜杠拆分，所以模型名里再有斜杠也不会拆错。
    if is_connection_reference(model):
        connection, _, model_name = model.partition("/")
        return f"uses the project connection '{printable(connection, 60)}' (model '{printable(model_name, 60)}')"
    return f"uses the model deployment '{printable(model, 60)}'"


# 当 FOUNDRY_MODEL_DEPLOYMENT 看起来像连接引用时打印的说明：脚本不会查询连接，也不验证它是否真实存在；
# 实测中编造的名字被服务端以 HTTP 400 拒绝；被拒绝时脚本停止且不重试。连接的原理见 02_model_connections.md。
CONNECTION_NOTE = (
    f"{DEPLOYMENT_VARIABLE} looks like a project connection ('<connection-name>/<model-name>'), not a deployment "
    "name, so this script does not look it up. A real connection reference is not verified here: in our live run "
    "an invented one was read as a connection name and refused (HTTP 400). If the service refuses yours, the "
    "script stops with that answer and tries nothing else (02_model_connections.md explains connections)."
)

# 固定提醒：云端、区域和升级策略不在本报告里，需要到 Foundry 门户核对；并给出微软模型退役时间表的链接。
PORTAL_CHECK = (
    "Not in this report: the cloud, the region and the upgrade policy. Check them in the Foundry portal, and "
    "check the model's retirement date at "
    "https://learn.microsoft.com/azure/foundry/openai/concepts/model-retirement-schedule"
)


# 内部小工具：None 或空串显示 not reported，否则交给 printable 清洗并按 limit 截断；用于部署详情字段的展示。
def _field(value: Any, limit: int = 80) -> str:
    return "not reported" if value in (None, "") else printable(value, limit)


# 函数说明：把项目对部署的只读查询结果格式化成多行说明；查询失败时解释原因，而不是抛异常。
# 输入：name 部署名、details 成功结果对象、error 失败异常（二选一）；输出多行字符串。
# 为什么失败不致命：部署名不是模型身份，查询只是补充说明；后续真正发提示词才是检验。失败时明确标出“身份未核实”，不尝试其它部署。
def describe_deployment(name: str, details: Any = None, error: BaseException | None = None) -> str:
    """Say what your project reports about a deployment (the result of a read-only lookup) or why it could not.

    A deployment name (or an environment variable that holds one) is not a model identity, so the scripts print
    this before they send a prompt. A failed lookup never stops a run: the prompt that follows is the real test.
    It only means the model identity is UNVERIFIED, and the output says so.
    """
    # 失败分支：先算出要显示的细节——HTTP 状态码（整数）或异常类名，不回显服务端原始文本。
    if error is not None:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
        # 按状态码给出不同提示：404 多半是部署名写错（填了模型名而不是部署名）；401/403 是没权限读部署；
        # 其它情况（超时/网络/400）则说明查询没拿到答案，下面的提示词请求才是真正的检验。
        if status == 404:
            hint = (
                f"Your project has no deployment with that name. Check {DEPLOYMENT_VARIABLE}: it is the name you "
                "gave the deployment, not the name of the model."
            )
        elif status in (401, 403):
            hint = "Your account may not be allowed to read deployments."
        else:
            hint = "The lookup did not get an answer; the prompt that follows is the real test."
        return (
            f"Deployment lookup failed ({detail}), so the model identity is UNVERIFIED: only the name you set is known. "
            f"The run goes on with that same deployment; no other deployment is tried. {hint} {PORTAL_CHECK}"
        )
    # 成功分支：从 details.sku 取部署类型名与容量。capacity 只认真正整数且排除 bool（bool 是 int 子类）；
    # capabilities 是字典时按 key 排序拼成 key=value 字符串，便于稳定展示；空字典当未上报。
    sku = getattr(details, "sku", None)
    deployment_type = _field(getattr(sku, "name", None), 40)
    capacity = getattr(sku, "capacity", None)
    if isinstance(capacity, int) and not isinstance(capacity, bool):
        deployment_type += f" (capacity {capacity})"
    capabilities = getattr(details, "capabilities", None)
    abilities = (
        ", ".join(f"{key}={value}" for key, value in sorted(capabilities.items()))
        if isinstance(capabilities, dict) and capabilities
        else None
    )
    # 有 connection_name 说明该部署经项目连接访问；否则说明是原生部署（不经过连接）。
    connection = getattr(details, "connection_name", None)
    source = (
        f"the project connection '{printable(connection, 60)}'"
        if connection
        else "none (a native deployment, not reached through a connection)"
    )
    # 按固定顺序拼出多行报告：发布方、模型名、版本、部署类型、能力、连接来源，最后附门户核对提醒。
    return "\n".join(
        (
            f"Deployment '{printable(name, 60)}' as your project reports it (read-only lookup):",
            f"  publisher:       {_field(getattr(details, 'model_publisher', None))}",
            f"  model:           {_field(getattr(details, 'model_name', None))}",
            f"  version:         {_field(getattr(details, 'model_version', None))}",
            f"  deployment type: {deployment_type}",
            f"  capabilities:    {_field(abilities, 160)}",
            f"  connection:      {source}",
            PORTAL_CHECK,
        )
    )


# 函数说明：检查 Responses API 的最终响应能否当作可用回答。输入 response；输出 None（可用）或一句原因（不可用）。
# 只应在“最终响应”上调用：模型请求工具时的中间响应还没有文本，不应判为失败。
# 规则：status 为 None 或 completed；且 output_text 是非空字符串（去空白后还有内容）。
def response_problem(response: Any) -> str | None:
    """Describe why a Responses API result is not a usable answer, or return None when it is one.

    Call this only on the final response of a turn: a response that asks for a tool has no text yet.
    """
    # 状态不是 completed（例如 failed、incomplete、cancelled）：从 error.code 或 incomplete_details.reason 取细节；
    # 只显示 1–60 位安全字符；返回含状态与细节的原因。
    status = getattr(response, "status", None)
    if status not in (None, "completed"):
        error = getattr(response, "error", None)
        incomplete = getattr(response, "incomplete_details", None)
        detail = getattr(error, "code", None) or getattr(incomplete, "reason", None)
        shown = f" ({detail})" if isinstance(detail, str) and re.fullmatch(r"[\w.\-]{1,60}", detail) else ""
        return f"the response status is '{status}'{shown}, not 'completed'"
    # 状态已完成但 output_text 不是字符串或全是空白：说明响应里没有文本答案，同样算不可用。
    text = getattr(response, "output_text", None)
    if not isinstance(text, str) or not text.strip():
        return "the response is completed but contains no text"
    # 两个条件都满足：没有发现问题，返回 None。
    return None


# 函数说明：构造“服务端保存的提示代理定义”。输入 deployment 部署名；输出 PromptAgentDefinition 对象（存进项目后成为代理版本）。
# 定义包含：模型部署名、INSTRUCTIONS（评分规则+工具规则）和一个 lookup_lesson 函数工具声明（名字、描述、参数 JSON Schema、strict=False）。
# 边界说明：这里只“声明”工具，函数体不在服务端——真正执行 lookup_lesson 的是调用方本地的 Python 代码。
def build_agent_definition(deployment: str):
    """The service-side agent definition: stored model, rubric and one declared read-only function."""
    # 延迟导入 SDK 的模型类：离线评分和工具测试不需要安装 Azure SDK，只有真正创建服务端代理时才导入。
    # Imported here so the helpers above work without the Foundry SDK installed.
    from azure.ai.projects.models import FunctionTool, PromptAgentDefinition

    # FunctionTool 的 parameters 用 Pydantic 导出的 LOOKUP_LESSON_SCHEMA，保证服务端声明与本地校验一致；
    # strict=False 表示服务端不强制严格 JSON Schema 模式，参数仍会在本地调用前被 LookupLessonArguments 严格校验。
    return PromptAgentDefinition(
        model=deployment,
        instructions=INSTRUCTIONS,
        tools=[
            FunctionTool(
                name=TOOL_NAME,
                description=TOOL_DESCRIPTION,
                parameters=LOOKUP_LESSON_SCHEMA,
                strict=False,
            )
        ],
    )


# --------------------------------------------------------------------------------------
# The labelled questions and the scorer (no model needed)
# --------------------------------------------------------------------------------------


# 函数说明：校验题库结构，不合格就抛 ValueError 并指出问题。输入 dataset（任意值）；无返回值（通过即静默）。
# 要求：非空 list；每项是含 id、text、label 三个键的 dict；id 是唯一非空字符串；text 去空白后非空；label 属于 LABELS。
# 为什么严格：评分要求题目与预测一一对应，结构错误若不拦截，可能悄悄算错分数或漏题。
def check_dataset(dataset: Any) -> None:
    """Raise ValueError unless `dataset` is a list of {"id", "text", "label"} items with unique ids."""
    # 最外层：必须是列表（不能是字典/字符串/None），且至少有一道题。
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("dataset must be a non-empty list")
    # seen 记录已经出现的 id；for 循环逐条检查字段类型、唯一性与取值合法性。
    seen = set()
    for item in dataset:
        if not isinstance(item, dict) or not {"id", "text", "label"} <= set(item):
            raise ValueError('every dataset item needs "id", "text" and "label"')
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in seen:
            raise ValueError(f"ids must be unique, non-empty strings (problem with {item['id']!r})")
        # text 必须是非空白字符串；label 必须是五个合法标签之一；都通过后把 id 记入 seen（id 用 repr 展示便于发现空白字符）。
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"question {item['id']} has no text")
        if item["label"] not in LABELS:
            raise ValueError(f"question {item['id']} has a label that is not one of {LABELS}")
        seen.add(item["id"])


# 函数说明：读取本地题库 JSON（默认同目录 support_questions.json），校验后返回按 limit 截取的题目列表。
# 输入 limit（None 表示全部，否则必须 >= 1）与 path；输出 [{id, text, label}, ...]。只读本地文件，不联网。
def load_dataset(limit: int | None = None, path: Path = DEFAULT_QUESTIONS) -> list[dict[str, str]]:
    """Read the labelled questions, check their shape and keep the first `limit` of them."""
    # 用 UTF-8 打开并解析 JSON；文件不存在或 JSON 损坏会抛 OSError / JSONDecodeError，由调用方或命令行处理。
    with open(path, encoding="utf-8") as handle:
        dataset = json.load(handle)
    # 先完整校验整份题库，再截取前 limit 条：结构错误不会被 limit 掩盖；limit < 1 视为调用方错误。
    check_dataset(dataset)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        dataset = dataset[:limit]
    return dataset


# 函数说明：把模型原始回答归一化成可比较的标签候选。输入任意类型；输出小写字母串（可能为空）。
# 做法：非字符串 -> 空串；否则去首尾空白、转小写，取第一段连续小写字母 [a-z]+。
# 例：' Setup. ' -> setup；'**Notebook**' -> notebook；'Label: setup' -> label（不是合法标签，会被记为 invalid，
# 这正体现提示词要求“只回一个标签词”：多说话/加前缀不算答对）。
def normalise_answer(raw: Any) -> str:
    """Strip, lower-case, then take the first run of letters, so "Setup." and "**Setup**" become "setup".

    Anything that is not a string, or has no letters, becomes "".
    """
    # 非字符串（None、数字等）无法当作标签，统一返回空串。
    if not isinstance(raw, str):
        return ""
    # 搜索第一段连续小写字母；找不到（空串、纯数字、纯符号）时 match 为 None，返回空串。
    match = re.search(r"[a-z]+", raw.strip().lower())
    return match.group(0) if match else ""


# 评分内部生成器：把两种输入形态统一成按数据集顺序的 (item, 原始回答, 归一化标签或 invalid) 三元组。
# predictions 可以是 {题目 id: 原始回答} 字典（缺 id 视为 invalid，多出未知 id 报错），也可以是与 dataset 等长的 list/tuple（长度不符报错）；
# 其它类型抛 TypeError。先校验题库，保证分母与标签列都可靠。
def _judge(predictions: Any, dataset: list[dict[str, str]]):
    """Yield (item, raw answer, normalised answer or "invalid") for every question, in dataset order."""
    # 先校验 dataset：后面直接信任 item['id']/['label']/['text'] 的存在与合法性。
    check_dataset(dataset)
    # 字典形态：按 dataset 的顺序用 get 取回答，缺失的 id 得到 None（归一化后记为 invalid），不是悄悄跳过；未知 id 则报错。
    if isinstance(predictions, dict):
        unknown = set(predictions) - {item["id"] for item in dataset}
        if unknown:
            raise ValueError(f"predictions for ids that are not in the dataset: {sorted(unknown)}")
        raw_answers = [predictions.get(item["id"]) for item in dataset]  # a missing id counts as invalid
    # 列表/元组形态：位置即对应关系，所以数量必须与题目数严格相等；其它类型（如直接传字符串）报 TypeError。
    elif isinstance(predictions, (list, tuple)):
        if len(predictions) != len(dataset):
            raise ValueError(f"got {len(predictions)} predictions for {len(dataset)} questions")
        raw_answers = list(predictions)
    else:
        raise TypeError("predictions must be a dict {id: answer} or a list in dataset order")
    # 逐题归一化：只有落在五个合法标签里才算预测标签，否则（含空串、'label'、'i' 等）一律记为 INVALID。
    for item, raw in zip(dataset, raw_answers):
        predicted = normalise_answer(raw)
        yield item, raw, predicted if predicted in LABELS else INVALID


# 函数说明：评分主函数——确定性、无随机、无 I/O。输入 predictions（dict 或 list）与 dataset；
# 输出 {correct, total, invalid, confusion}：correct 为归一化后与期望标签相等的数量；total 恒为 len(dataset)；
# invalid 为空回答或非标签回答的数量（同时仍计入 total）；confusion[期望][预测] 为计数，行列为五标签 + invalid，每格都存在。
def score_labels(predictions: Any, dataset: list[dict[str, str]]) -> dict[str, Any]:
    """Score predicted labels against the labelled dataset. Deterministic: no randomness, no I/O.

    `predictions` is a dict {question id: raw answer} or a list of raw answers in dataset order.
    Returns {"correct", "total", "invalid", "confusion"}:
      correct   answers that equal the expected label after normalising,
      total     the number of questions (the denominator, always len(dataset)),
      invalid   answers that were empty or not one of the five labels (also counted in the total),
      confusion confusion[expected][predicted] = how many questions, with every cell present.
    """
    # 预填完整混淆矩阵：每个期望标签一行，每行六列（五个标签 + invalid）初始为 0，保证任何格子都能查到。
    confusion = {expected: {predicted: 0 for predicted in (*LABELS, INVALID)} for expected in LABELS}
    correct = invalid = 0
    # 逐题计数：先给 confusion[期望][预测] 加一；correct 用布尔值相加（True=1）；invalid 单独累计。
    for item, _raw, predicted in _judge(predictions, dataset):
        confusion[item["label"]][predicted] += 1
        correct += predicted == item["label"]
        invalid += predicted == INVALID
    # total 永远是题目总数（分母不因缺失/无效回答而缩小）；返回四个约定键，不附带百分比。
    return {"correct": correct, "total": len(dataset), "invalid": invalid, "confusion": confusion}


# 函数说明：列出所有未答对题目的明细，供人工复盘。输入同 score_labels；输出按数据集顺序的列表，
# 每项 {id, text, expected, raw, predicted}；若模型把 setup 答成 notebook，这里能看到原文与判定，便于分析错误模式。
def review_errors(predictions: Any, dataset: list[dict[str, str]]) -> list[dict[str, str]]:
    """List the questions that were not answered correctly, with the raw answer, for manual review."""
    return [
        {"id": item["id"], "text": item["text"], "expected": item["label"], "raw": raw, "predicted": predicted}
        for item, raw, predicted in _judge(predictions, dataset)
        if predicted != item["label"]
    ]


# 函数说明：把分数格式化成一行，总是带分母，故意不显示百分比——题目只有 20 道时百分比会夸大一两题的差异。
def format_score(score: dict[str, Any]) -> str:
    """One line that always shows the denominator. It deliberately prints no percentage."""
    return (
        f"{score['correct']} of {score['total']} correct; "
        f"{score['invalid']} of {score['total']} answers were empty or not one of the five labels"
    )


# 函数说明：把混淆矩阵格式化成纯文本表。第一行是列标题（五个标签 + invalid），每个期望标签一行；
# 行 = 期望标签，列 = 模型预测；对角线是答对数，非对角线能看出“总把 A 看成 B”的系统性偏差。
def format_confusion(score: dict[str, Any]) -> str:
    """A plain-text table: one row per expected label, one column per predicted label."""
    # 列固定为五标签 + invalid；表头占 21 列左对齐，数据列各占 9 列右对齐，保证数字对齐。
    columns = (*LABELS, INVALID)
    lines = ["expected \\ predicted".ljust(21) + "".join(column.rjust(9) for column in columns)]
    for expected in LABELS:
        row = score["confusion"][expected]
        lines.append(expected.ljust(21) + "".join(str(row[column]).rjust(9) for column in columns))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Latency and token usage: recorded only when the service returns them
# --------------------------------------------------------------------------------------


# 内部工具：从字典或对象里按候选字段名依次找第一个真正的整数（排除 bool），找不到返回 None。
# 用于兼容 OpenAI 风格（input_tokens）与 Agent Framework 风格（input_token_count）两种命名。
def _count(source: Any, *names: str) -> int | None:
    for name in names:
    # 字典用 .get，对象用 getattr；isinstance(value, int) 且不是 bool 才算有效（bool 是 int 子类，True 不应被当成 1）。
        value = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


# 函数说明：从 usage 对象/字典读取 (输入 token 数, 输出 token 数)。输入可能为 None；输出两个 int 或 None。
# 兼容两套字段名：input_tokens/output_tokens 与 input_token_count/output_token_count；服务没上报的字段返回 None，绝不估算。
def tokens_from_usage(usage: Any) -> tuple[int | None, int | None]:
    """(input tokens, output tokens) from an OpenAI-style usage object or an Agent Framework usage dict.

    Returns None for a number the service did not report. Nothing is estimated.
    """
    # 服务完全没有返回 usage：两个数都未知，返回 (None, None)。
    if usage is None:
        return None, None
    return _count(usage, "input_tokens", "input_token_count"), _count(usage, "output_tokens", "output_token_count")


# 函数说明：汇总多次调用的 [{seconds, input_tokens, output_tokens}, ...] 为调用次数、平均延迟与 token 总量。
# 关键规则：只有每一次调用都上报了该 token 字段才求和；有一次是 None 就返回 None，避免把不完整的数据冒充总量。
def summarise_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise [{"seconds", "input_tokens", "output_tokens"}, ...]; a token total needs every call to report it."""

    # 内嵌函数 total：过滤出所有值；列表非空且每个值都非 None 才 sum，否则 None；空调用列表的 total 也是 None。
    def total(key: str) -> int | None:
        values = [call.get(key) for call in calls]
        return sum(values) if values and all(value is not None for value in values) else None

    # 延迟取每次调用的秒数求平均；空列表时 mean_seconds 为 None；calls 是调用次数。
    seconds = [call["seconds"] for call in calls]
    return {
        "calls": len(calls),
        "mean_seconds": sum(seconds) / len(seconds) if seconds else None,
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
    }


# 函数说明：把 summarise_calls 的结果格式化成一行。输入 summary 与 unit（'calls' 或 'questions'）；输出字符串。
def format_summary(summary: dict[str, Any], unit: str = "calls") -> str:
    # 延迟缺失显示 n/a；token 必须输入与输出总量都不是 None 才显示“in/out”，否则统一提示服务未对每次调用上报。
    latency = "n/a" if summary["mean_seconds"] is None else f"{summary['mean_seconds']:.2f} s"
    if summary["input_tokens"] is None or summary["output_tokens"] is None:
        tokens = "not reported by the service for every call"
    else:
        tokens = f"{summary['input_tokens']} in, {summary['output_tokens']} out"
    return f"{summary['calls']} {unit}; mean latency {latency}; tokens: {tokens}"


# --------------------------------------------------------------------------------------
# The read-only lookup tool (no file or network access)
# --------------------------------------------------------------------------------------

# 工具名常量：提示词、服务端工具声明、本地执行校验三处都用同一个 lookup_lesson，避免名字不一致导致调用被拒。
TOOL_NAME = "lookup_lesson"
# 工具描述：告诉模型这个工具查课程目录且是只读的；这是模型判断何时该调用工具的重要依据。
TOOL_DESCRIPTION = "Find the lesson of the AI for Beginners course that covers a topic. Read-only."


# 自定义异常：模型生成的 lookup_lesson 参数不符合 schema 时抛出；继承 ValueError，run_tool_call 会捕获它并转成错误字典。
class ToolArgumentError(ValueError):
    """The model produced tool arguments that do not match the tool's schema."""


# 工具参数的 Pydantic 模型：只接受一个字符串字段 topic（1–60 个字符，且必须含非空白字符）；
# 既用于本地校验（parse_lookup_arguments），也用于生成给模型/服务端的 JSON Schema（LOOKUP_LESSON_SCHEMA）。
class LookupLessonArguments(BaseModel):
    """The only arguments lookup_lesson accepts: one string of 1 to 60 characters."""

    # extra='forbid' 禁止额外字段（例如 topic 之外夹带参数）；strict=True 不做类型强转（数字 5 不能冒充字符串）；
    # 两者共同保证“模型传什么就严格按 schema 校验”，坏参数在运行查课之前被拒绝。
    model_config = ConfigDict(extra="forbid", strict=True)

    # topic 字段：长度 1–60；description 会进入 JSON Schema，告诉模型该填“短主题”（例如 perceptron）。
    topic: str = Field(
        min_length=1,
        max_length=MAX_TOPIC_LENGTH,
        description="A short topic, for example: perceptron",
    )

    # 自定义校验器：在类型/长度检查之后运行，拒绝纯空白字符串（如三个空格）；
    # 返回值保持原样（不 strip），这样长度和内容不会被悄悄改动。
    @field_validator("topic")
    @classmethod
    def topic_has_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("topic must contain a character that is not whitespace")
        return value


# 由 Pydantic 模型导出的完整 JSON Schema：既作为服务端 FunctionTool 的 parameters，也给 Agent Framework 校验模型参数；
# 一份定义两处使用，声明与校验永远一致。
# One definition for both jobs: the class above checks the arguments here, and its JSON schema tells the
# service (and the model) what the tool accepts. Both routes in this extra declare exactly this schema.
LOOKUP_LESSON_SCHEMA = LookupLessonArguments.model_json_schema()

# 内置课程表（唯一数据源）：每项是 (课程标题, 相对仓库根的路径, 额外关键词元组)。
# 查课时把主题小写化，用“整词匹配（允许词尾一个 s 表示复数）”检查标题或关键词是否出现；
# 每个命中短语按字符长度加分（长短语更具体），分高者胜，同分保留靠前的课程。路径用于回答“哪一课讲过某主题”。
# (title as written in the root README, path from the repository root, extra keywords).
# A topic matches a lesson when it contains the title or a keyword as whole words (an optional plural "s" is ignored).
LESSONS = (
    # --- 0-课程准备：安装与运行环境 ---
    ("Course Setup", "lessons/0-course-setup/setup.md",
     ("setup", "install", "installation", "conda", "miniconda")),
    ("Setup Your Development Environment", "lessons/0-course-setup/how-to-run.md",
     ("development environment", "environment", "how to run", "codespaces", "binder")),
    # --- 1-入门：人工智能简介与历史 ---
    ("Introduction and History of AI", "lessons/1-Intro/README.md",
     ("introduction", "history", "history of ai")),
    # --- 2-符号主义：知识表示与专家系统 ---
    ("Knowledge Representation and Expert Systems", "lessons/2-Symbolic/README.md",
     ("knowledge representation", "expert system", "symbolic", "ontology", "concept graph")),
    # --- 3-神经网络：感知机 → 多层感知机 → 框架与过拟合 ---
    ("Perceptron", "lessons/3-NeuralNetworks/03-Perceptron/README.md",
     ("perceptron",)),
    ("Multi-Layered Perceptron and Creating our own Framework", "lessons/3-NeuralNetworks/04-OwnFramework/README.md",
     ("multi-layered perceptron", "multilayer perceptron", "multi-layer perceptron", "own framework", "mlp")),
    ("Intro to Frameworks (PyTorch/TensorFlow) and Overfitting", "lessons/3-NeuralNetworks/05-Frameworks/README.md",
     ("framework", "pytorch", "tensorflow", "keras", "overfitting")),
    # --- 4-计算机视觉：OpenCV → CNN → 迁移学习 → 自编码器 → GAN → 目标检测 → 语义分割 ---
    ("Intro to Computer Vision. OpenCV", "lessons/4-ComputerVision/06-IntroCV/README.md",
     ("computer vision", "opencv")),
    ("Convolutional Neural Networks", "lessons/4-ComputerVision/07-ConvNets/README.md",
     ("convolutional", "convolution", "cnn", "convnet")),
    ("Pre-trained Networks and Transfer Learning", "lessons/4-ComputerVision/08-TransferLearning/README.md",
     ("transfer learning", "pre-trained", "pretrained", "training tricks")),
    ("Autoencoders and VAEs", "lessons/4-ComputerVision/09-Autoencoders/README.md",
     ("autoencoder", "vae")),
    ("Generative Adversarial Networks & Artistic Style Transfer", "lessons/4-ComputerVision/10-GANs/README.md",
     ("generative adversarial", "adversarial", "gan", "style transfer")),
    ("Object Detection", "lessons/4-ComputerVision/11-ObjectDetection/README.md",
     ("object detection", "detection")),
    ("Semantic Segmentation. U-Net", "lessons/4-ComputerVision/12-Segmentation/README.md",
     ("semantic segmentation", "segmentation", "u-net", "unet")),
    # --- 5-自然语言处理：文本表示 → 词嵌入 → 语言模型 → RNN → 生成网络 → Transformer → NER → 大语言模型 ---
    ("Text Representation. Bow/TF-IDF", "lessons/5-NLP/13-TextRep/README.md",
     ("text representation", "bag of words", "bow", "tf-idf", "tfidf")),
    ("Semantic word embeddings. Word2Vec and GloVe", "lessons/5-NLP/14-Embeddings/README.md",
     ("embedding", "word2vec", "glove")),
    ("Language Modeling. Training your own embeddings", "lessons/5-NLP/15-LanguageModeling/README.md",
     ("language modeling", "language modelling", "language model", "own embedding")),
    ("Recurrent Neural Networks", "lessons/5-NLP/16-RNN/README.md",
     ("recurrent", "rnn")),
    ("Generative Recurrent Networks", "lessons/5-NLP/17-GenerativeNetworks/README.md",
     ("generative recurrent", "generative network")),
    ("Transformers. BERT.", "lessons/5-NLP/18-Transformers/README.md",
     ("transformer", "bert")),
    ("Named Entity Recognition", "lessons/5-NLP/19-NER/README.md",
     ("named entity", "entity recognition", "ner")),
    ("Large Language Models, Prompt Programming and Few-Shot Tasks", "lessons/5-NLP/20-LangModels/README.md",
     ("large language model", "llm", "prompt", "few-shot", "few shot")),
    # --- 6-其它主题：遗传算法、深度强化学习、多智能体系统 ---
    ("Genetic Algorithms", "lessons/6-Other/21-GeneticAlgorithms/README.md",
     ("genetic algorithm", "genetic")),
    ("Deep Reinforcement Learning", "lessons/6-Other/22-DeepRL/README.md",
     ("reinforcement learning", "reinforcement", "deep rl")),
    ("Multi-Agent Systems", "lessons/6-Other/23-MultiagentSystems/README.md",
     ("multi-agent", "multiagent", "multi agent")),
    # --- 7-人工智能伦理与负责任的人工智能 ---
    ("AI Ethics and Responsible AI", "lessons/7-Ethics/README.md",
     ("ethic", "responsible ai", "responsible")),
    # --- X-扩展：多模态网络（CLIP、VQGAN） ---
    ("Multi-Modal Networks, CLIP and VQGAN", "lessons/X-Extras/X1-MultiModal/README.md",
     ("multi-modal", "multimodal", "clip", "vqgan")),
)


# 整词匹配短语：前后用负向断言禁止紧邻字母/数字，re.escape 让连字符和点按字面匹配，末尾 s? 允许一个复数 s。
# 输入 text 应已小写归一化；输出 bool。例如 'gan' 不会命中 'organ'，但会命中 'gans'。
def _contains_phrase(text: str, phrase: str) -> bool:
    # (?<![a-z0-9]) 与 (?![a-z0-9]) 保证短语独立成词；re.escape 防止短语里的 '-'、'.' 被当成正则元字符。
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}s?(?![a-z0-9])", text) is not None


# 函数说明：本地只读查课。输入 topic（任意类型）；输出 {'title', 'path'}（最匹配的课）或 {'error': 原因}。
# 保证：从不抛异常、不读写文件、不联网、不在结果里重复模型给的 topic 文本（防止不可信文本回流到下一次请求）。
def lookup_lesson(topic: str) -> dict[str, str]:
    """Return {"title", "path"} for the lesson that best matches `topic`, or {"error": ...}.

    It reads only the table above, never raises, and never repeats the topic in its answer.
    """
    # 参数边界：必须是非空白字符串且长度不超过 60；任何不合法输入都返回 error 字典而不是抛异常。
    if not isinstance(topic, str) or not topic.strip() or len(topic) > MAX_TOPIC_LENGTH:
        return {"error": f"The topic must be a string of 1 to {MAX_TOPIC_LENGTH} characters."}
    # 归一化：转小写，并用 split/join 把连续空白压成一个空格，方便整词短语匹配（如多词短语不被换行/多空格打断）。
    wanted = " ".join(topic.lower().split())
    # 给每门课打分：标题或任一关键词作为整词出现在 wanted 中，就加上该短语的字符长度；长短语更具体，得分更高。
    # 只有严格大于当前最高分才替换，因此同分时保留课程表里靠前的课程（确定性，不依赖字典/集合顺序）。
    best, best_score = None, 0
    for title, path, keywords in LESSONS:
        score = sum(len(phrase) for phrase in (title.lower(), *keywords) if _contains_phrase(wanted, phrase))
        if score > best_score:  # a tie keeps the earlier lesson
            best, best_score = (title, path), score
    # 没有任何命中：返回 error 字典；命中：只返回 title 和 path 两个键。
    if best is None:
        return {"error": "No lesson found for that topic."}
    return {"title": best[0], "path": best[1]}


# 函数说明：校验模型为 lookup_lesson 生成的参数，返回 topic 字符串；不合法时抛 ToolArgumentError（不执行查课）。
# 输入 raw 可以是 JSON 文本（str/bytes，用 model_validate_json 解析并校验）或已解析对象（用 model_validate 校验，要求 dict 形态）。
# 任何类型/取值错误都统一转成 ToolArgumentError，并用 from None 隐藏底层解析细节。
def parse_lookup_arguments(raw: Any) -> str:
    """Check the arguments a model produced for lookup_lesson. Return the topic or raise ToolArgumentError.

    `raw` is the JSON text the model sent (or an already parsed dict). Nothing here runs the lookup.
    """
    # 按 raw 类型选择校验入口；ValidationError 是 ValueError 子类，连同 TypeError 一起捕获，统一抛 ToolArgumentError。
    try:
        if isinstance(raw, (str, bytes, bytearray)):
            return LookupLessonArguments.model_validate_json(raw).topic
        return LookupLessonArguments.model_validate(raw).topic
    except (TypeError, ValueError):
        raise ToolArgumentError("the arguments do not match the tool's schema") from None


# 函数说明：执行模型请求的一次工具调用。输入 name（工具名）、raw_arguments（模型给的参数）、lookup（默认 lookup_lesson，便于测试注入）。
# 输出：lookup 的结果字典或 {'error': 固定文案}。安全设计：只有名字与参数都合法才执行查询；错误文案不重复模型给的文本，
# 防止不可信内容被原样带回下一次请求（提示注入回流）。
def run_tool_call(name: Any, raw_arguments: Any, lookup=lookup_lesson) -> dict[str, str]:
    """Run one tool call the model asked for. The lookup runs only when the name and arguments are valid.

    The answer never repeats the model's text, so a bad call cannot smuggle text back into the next request.
    """
    # 工具名不是 lookup_lesson：直接返回固定错误，什么都不执行。
    if name != TOOL_NAME:
        return {"error": "Unknown tool. Nothing was run."}
    # 参数校验失败：返回固定错误，不调用 lookup；具体哪里不合法不向模型回显，避免把输入文本带回去。
    try:
        topic = parse_lookup_arguments(raw_arguments)
    except ToolArgumentError:
        return {"error": "The tool arguments were not valid. Nothing was run."}
    # 名称与参数都合法：真正执行本地查课，返回 {'title', 'path'} 或 {'error'}。
    return lookup(topic)


# 函数说明：判断模型回答是否引用了工具返回的课程路径（大小写不敏感）。输入 text 与 result 任意类型；输出 bool。
# 为什么查路径而不是标题：像 'Perceptron' 这样的单词标题可能本来就出现在回答里，不能证明用过工具；
# 而 lessons/.../README.md 这样的完整路径几乎只可能来自工具结果，用它判断“回答确实用了工具”更可靠。
def answer_uses_result(text: Any, result: Any) -> bool:
    """True when an answer contains the lesson path that the tool returned (case-insensitive).

    The path is checked, not the title, because a one-word title such as "Perceptron" can appear in an answer
    that never used the tool.
    """
    # 类型守卫：text 必须是字符串、result 必须是含字符串 path 的字典；否则直接 False，避免异常。
    if not isinstance(text, str) or not isinstance(result, dict) or not isinstance(result.get("path"), str):
        return False
    return result["path"].lower() in text.lower()


# 函数说明：把任意值转成可安全打印的文本。换行和制表符保留；其它不可打印字符（例如终端转义序列 ESC）替换成 ?；
# 超过 limit（默认 400）字符时截断并加 ...。用来展示模型输出、工具参数等不可信文本，保护终端与读者。
def printable(text: Any, limit: int = 400) -> str:
    """Model text made safe to print: control characters (such as terminal escapes) become '?' and long text is cut."""
    # 逐字符过滤：isprintable() 为 False 的控制字符替换为问号；换行/制表符放行；长度在清洗后的字符串上判断。
    shown = "".join(ch if ch in "\n\t" or ch.isprintable() else "?" for ch in str(text))
    return shown if len(shown) <= limit else shown[:limit] + "..."

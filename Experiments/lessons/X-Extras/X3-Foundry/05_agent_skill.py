"""05 - An optional agent skill: the same questions with and without a text-only skill.

Live-validated against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11 for scripts 01 to 04.
This script (05) was run live once, with `--limit 5`, on Python 3.13, 2026-12-12; see README.md, "What We Tested, and What We Did Not". The offline
tests in tests/ check the requests it builds against a fake, in-process transport.

An *agent skill* is a folder with a file named SKILL.md: a short description at the top, and instructions below it.
The Agent Skills format is an open specification (see the Agent Framework skills page on Microsoft Learn). Microsoft Agent Framework (the
`agent-framework-core` package that you already installed) can read skill folders from your own disk. It does this
in the Python process of your application: nothing is uploaded to your Foundry project, so there is nothing to
delete afterwards. (Foundry also has a service-side skills feature, but it is in preview, so this extra does not use it.)

How a skill reaches the model (this script prints each step):
  1. Discover  - your code reads the folder. Only the name and the description are advertised to the model.
  2. Load      - when a question fits, the model asks for the skill by name (the `load_skill` tool) and your code
                 returns the text of SKILL.md. Your code runs the tool; the service never touches your disk.
  3. Read more - the model may ask for one extra file of the folder (the `read_skill_resource` tool).

Run A uses the course rubric alone. Run B uses the same rubric, the same questions and the same scorer, plus the skill.
No run falls back to another model, connection or endpoint: the first failure stops the script.

Requests: run A sends one model call per question. Run B sends one per question plus one more for every skill the model
loads or file it reads (up to 3 per question). `--limit 5` uses the first 5 questions: about 10 to 20 model calls in all.
Run it:  python 05_agent_skill.py --limit 5     or     python 05_agent_skill.py
"""

# 导入说明：argparse 解析 --limit；asyncio 运行异步代理；json 解析技能工具参数；sys 写错误输出；time 计时。
import argparse
import asyncio
import json
import sys
import time

# skill_review 是只依赖标准库的离线技能审查器：在把技能交给模型之前检查技能文件夹的格式与安全规则。
import skill_review
# 从 foundry_common 复用：环境变量名、退出码、HERE（本文件所在目录）、RUBRIC 评分规则、题库加载、评分与用量汇总。
# 本实验的“技能”只存在于本地磁盘，不会上传到 Foundry 项目，因此没有服务端对象需要清理。
from foundry_common import (
    BANNER,
    CONNECTION_NOTE,
    DEPLOYMENT_VARIABLE,
    ENDPOINT_VARIABLE,
    EXIT_FAILED,
    EXIT_NOT_SET_UP,
    EXIT_OK,
    HERE,
    RUBRIC,
    describe_deployment,
    exit_for_missing_package,
    explain_failure,
    format_confusion,
    format_score,
    format_summary,
    is_connection_reference,
    load_dataset,
    printable,
    require_env,
    require_supported_python,
    review_errors,
    score_labels,
    summarise_calls,
    tokens_from_usage,
)

# 导入 Agent Framework 的技能 API（FileSkillsSource/SkillsProvider 等在本地 Python 进程里读文件夹），
# 以及 Foundry 聊天客户端和异步 Azure SDK。只导入不发请求；缺少包时给出安装提示并以退出码 2 结束。
try:
    from agent_framework import Agent, FileSkillsSource, SkillsProvider, SkillsSourceContext
    from agent_framework.foundry import FoundryChatClient
    from azure.ai.projects.aio import AIProjectClient
    from azure.identity.aio import DefaultAzureCredential
except ImportError as error:
    exit_for_missing_package(error)

# 技能目录：X3-Foundry/skills。一个 Agent Skill 就是一个含 SKILL.md 的文件夹，可带 .md/.txt 参考文档。
SKILLS_FOLDER = HERE / "skills"
# 本实验只会加载这一个技能；它的 front matter name 必须等于 support-triage，且与文件夹名一致（离线审查会检查）。
SKILL_NAME = "support-triage"
# 两个只读技能工具的名字：load_skill 读取 SKILL.md 正文，read_skill_resource 读取附加文档。用来统计模型是否真的用了技能。
SKILL_TOOLS = ("load_skill", "read_skill_resource")
# 单次请求超时 60 秒：模型卡住时报错，而不是无限等待。
REQUEST_TIMEOUT_SECONDS = 60.0
# 每个问题的函数调用预算：max_iterations=4 最多 4 次模型往返，max_function_calls=3 最多 3 次工具执行；
# 技能加载会额外增加模型调用，所以这里既限制轮数也限制调用次数，防止模型反复读取文件造成费用失控。
FUNCTION_LIMITS = {"max_iterations": 4, "max_function_calls": 3}  # per question: at most 4 model calls, 3 tool runs


# 技能提示模板（标准库默认模板的精简版）：只保留技能发现、加载和读取资源的说明，去掉了脚本运行相关的提示行，
# 因为这个纯文本技能没有脚本。{skills} 由库填入“技能名 + 描述”，{resource_instructions} 填入资源工具说明；
# 关键点：模型一开始只能看到名称和描述，必须主动调用 load_skill 才会拿到正文。
SKILLS_PROMPT = """\
You have access to skills containing domain-specific knowledge and capabilities.
Each skill provides specialized instructions and reference documents for specific tasks.

<available_skills>
{skills}
</available_skills>

When a task aligns with a skill's domain, follow these steps in exact order:
- Use `load_skill` to retrieve the skill's instructions.
- Follow the provided guidance.
{resource_instructions}
Only load what is needed, when it is needed."""  # the library default minus the script-runner lines: this skill has no scripts


# 函数说明：发现 folder 里的技能并把它们注册为代理的上下文提供者（SkillsProvider）。
# 输入：folder 默认 SKILLS_FOLDER；输出：一个 SkillsProvider，交给 Run B 的 Agent 使用。
# 安全边界：只把 Markdown 和纯文本当作可读资源（resource_extensions=skill_review.TEXT_SUFFIXES）；
# script_extensions=() 关闭脚本发现，且上面的模板不提脚本工具；库里仍会注册 run_skill_script，但它保留确认提示且无脚本可运行。
# 为什么能关闭加载/读取审批：此文件夹随课程发布、已人工审查；只读工具不执行外部动作，所以免确认不会放大风险。
def build_skills_provider(folder=SKILLS_FOLDER):
    """Discover the skills in `folder` and expose them to an agent.

    Only Markdown and plain-text resources are offered, and no script is: `script_extensions=()` turns script discovery
    off, and the prompt above does not mention the script tool. The two read-only skill tools run without a
    confirmation prompt, which is acceptable only because this folder ships with the course and was reviewed
    (README.md, "Review a Skill Before You Use It"). The library still registers a `run_skill_script` tool, which keeps
    its confirmation prompt, and there is no script for it to run.
    """
    # from_paths 只读本地文件夹，不联网、不上传；disable_load_skill_approval / disable_read_skill_resource_approval 只对这两个只读工具生效。
    return SkillsProvider.from_paths(
        folder,
        resource_extensions=skill_review.TEXT_SUFFIXES,
        script_extensions=(),
        instruction_template=SKILLS_PROMPT,
        disable_load_skill_approval=True,
        disable_read_skill_resource_approval=True,
    )


# 函数说明：构造一个 Agent 对象。Run A 不传 provider（只用评分规则），Run B 传入技能 provider；其余参数完全相同。
# 输入：project 项目客户端、deployment 部署名、name 代理标签、provider 可选技能提供者；输出：Agent 实例（异步上下文管理器）。
# 为什么要完全相同的其余配置：这样两轮的唯一差别就是“有没有技能”，对比才公平。
def build_agent(project, deployment: str, name: str, provider=None):
    """One Agent object. Run A passes no provider; Run B passes the skills provider. Everything else is identical."""
    # 聊天客户端绑定项目与部署名；沿用与 04 相同的调用循环上限和 60 秒超时，保证两轮条件一致。
    client = FoundryChatClient(
        project_client=project,
        model=deployment,
        function_invocation_configuration=dict(FUNCTION_LIMITS),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    # provider 为 None 时传给 Agent 的 context_providers 也是 None：Run A 的模型只能看到系统指令 RUBRIC，看不到任何技能。
    providers = [provider] if provider is not None else None
    # 注意 instructions 始终只有 RUBRIC；技能正文没有塞进系统提示——Run B 的模型只知道技能的名称和描述，
    # 想用就必须自己发起 load_skill 工具调用，这就是本实验要展示的“按需加载”过程。
    return Agent(client=client, name=name, instructions=RUBRIC, context_providers=providers)


# 函数说明：第 1 步“发现（discover）”——完全在本地读取技能文件夹，不发任何网络请求。
# 输入：folder；输出：技能对象列表（每个有 frontmatter 名称、描述等）。过滤规则与 build_skills_provider 保持一致：只认 .md/.txt、不发现脚本。
# 这步只证明库能发现什么，不调用模型；后面的 Run B 才把 provider 交给模型。
async def discover(folder=SKILLS_FOLDER) -> list:
    """Step 1, with no request: what the library finds in the folder."""
    # FileSkillsSource 只扫描本地磁盘；resource_extensions 限定可读资源类型，script_extensions=() 表示不做脚本发现。
    source = FileSkillsSource(folder, resource_extensions=skill_review.TEXT_SUFFIXES, script_extensions=())
    # get_skills 是异步接口；SkillsSourceContext(agent=None) 表示不按某个具体 agent 做额外过滤，返回全部已发现技能。
    return await source.get_skills(SkillsSourceContext(agent=None))


# 函数说明：把 discover() 的结果格式化成可打印文本（Step 1 的说明）。输入：skills 列表与 folder；输出：多行字符串，无网络请求。
# 会打印每个技能的名称与描述（描述截断到 120 字符），以及文件夹中所有文件及字节数——它们是模型唯一可能被读到的本地内容。
def describe_discovery(skills: list, folder=SKILLS_FOLDER) -> str:
    lines = ["Step 1 - discover (local, no request is sent):"]
    # skill.frontmatter 是 SKILL.md 顶部 --- 之间的元数据；对外广告的只有 name 和 description，正文尚未发送给模型。
    for skill in skills:
        front = skill.frontmatter
        lines.append(f"  skill '{front.name}': {printable(front.description, 120)}")
    # 列出文件夹内的文件与大小（只列名字和字节数，不展示内容）；skill_review.list_files 是纯本地文件系统读取。
    lines.append("  Files in the folder (the only files a model can ever be given):")
    for relative, size in skill_review.list_files(folder):
        lines.append(f"    {relative} ({size} bytes)")
    return "\n".join(lines)


# 函数说明：提取一次响应里模型调用过的技能工具，按顺序返回形如 load_skill(support-triage) / read_skill_resource(文件名) 的字符串。
# 输入：response；输出：字符串列表（可能为空）。只统计名字属于 SKILL_TOOLS 的 function_call，其它工具调用不计入。
# 为什么从响应里读而不是自己记录：模型是否调用技能由它自己决定，响应消息里的 function_call 才是真实证据。
def skill_activity(response) -> list[str]:
    """The skill tools that the model called inside one response, in order, as 'tool(argument)' texts."""
    found: list[str] = []
    # 遍历响应里每条消息的每个内容项；Agent Framework 会把工具调用表示成 type=function_call 的 content。
    for message in response.messages:
        for content in message.contents:
            if content.type == "function_call" and content.name in SKILL_TOOLS:
                # arguments 可能是 JSON 字符串或已解析的字典；字符串先尝试 json.loads，解析失败就当作空字典（只影响显示，不影响统计）。
                arguments = content.arguments
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        arguments = {}
                # 显示参数：资源读取用 resource_name，技能加载用 skill_name；printable 清洗控制字符并截断到 40 字符。
                shown = arguments.get("resource_name") or arguments.get("skill_name") if isinstance(arguments, dict) else None
                found.append(f"{content.name}({printable(shown, 40)})")
    return found


# 函数说明：数一数这次响应里有多少条 assistant 消息，即模型实际被调用了多少次。
# 每次模型调用都会生成一条 assistant 消息；技能加载/资源读取会引发额外往返，所以“模型调用数”直接从响应统计，而不是按题数估算。
def model_calls_in(response) -> int:
    """Each model call produces one assistant message, so the count is read from the response, not estimated."""
    # role 转成字符串后与 assistant 比较，兼容 role 是枚举或字符串的不同版本；没有消息时自然返回 0。
    return sum(1 for message in response.messages if str(getattr(message, "role", "")) == "assistant")


# 函数说明：无状态地问一个问题并计时。输入：agent 与问题文本；输出：{response, seconds, input_tokens, output_tokens, skill_calls, model_calls}。
# 不传 session，所以每道题都是全新对话，技能加载记录和上一题答案不会串到下一题。
# seconds 是含技能工具往返在内的总墙钟时间；skill_calls/model_calls 也从响应里读出来，用于观察技能是否被使用。
async def timed_run(agent, text: str) -> dict:
    """One stateless question: no session is passed, so each question is a fresh conversation."""
    # 开始计时；下面 await agent.run 期间内部的每次模型调用、load_skill/read_skill_resource 工具执行都算在这段时间里。
    started = time.perf_counter()
    response = await agent.run(text)
    # usage_details 可能是对象或字典；tokens_from_usage 只读取真实上报的数字，未上报就是 None，不做估算。
    seconds = time.perf_counter() - started
    input_tokens, output_tokens = tokens_from_usage(response.usage_details)
    return {
        "response": response,
        "seconds": seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # skill_calls 记录本次问题触发的技能工具调用；model_calls 记录本次问题实际发生了几次模型调用（含技能加载后的追加请求）。
        "skill_calls": skill_activity(response),
        "model_calls": model_calls_in(response),
    }


# 函数说明：用一个 agent 跑完整个题库，汇总评分、错误、用量、异常结束原因、模型调用数、技能工具调用和“加载过技能”的题数。
# 输入：agent 与 dataset；输出：字典（score/errors/summary/endings/model_calls/skill_calls/questions_with_load）。
# 失败策略：服务端异常不在这里捕获，会直接中止整轮运行——不换模型、不换端点、不把不完整的结果当成功。
async def run_questions(agent, dataset: list[dict]) -> dict:
    """Run every question through one agent. A service error is not caught here: it stops the whole run."""
    # predictions: {题目 id: 原始回答文本}；turns: 每次 timed_run 的完整结果；endings: 非 stop 的结束原因列表。
    predictions: dict[str, str] = {}
    turns: list[dict] = []
    endings: list[str] = []
        # 逐题独立运行一次；每题都会新建对话，上一题的技能加载不会让下一题“免费”知道技能内容。
    for item in dataset:
        turn = await timed_run(agent, item["text"])
        turns.append(turn)
        # 先保存原始回答；空回答或不是五个标签之一的回答会在 score_labels 里记为 invalid，仍计入总题数。
        predictions[item["id"]] = turn["response"].text  # an empty answer is scored as "invalid"
        if turn["response"].finish_reason != "stop":
            endings.append(str(turn["response"].finish_reason))
    # loaded：至少调用过一次 load_skill 的题；只有真正加载了技能正文，技能才可能影响这道题的回答。
    loaded = [turn for turn in turns if any(call.startswith("load_skill") for call in turn["skill_calls"])]
    return {
        # 汇总返回：score 统计正确/无效/混淆矩阵；errors 列出错题（含原文）供人工复盘；summary 汇总调用耗时与 token；
        # model_calls 是全部题目的模型调用总数；skill_calls 按题目顺序展开所有技能工具调用；questions_with_load 是加载过技能的题数。
        "score": score_labels(predictions, dataset),
        "errors": review_errors(predictions, dataset),
        "summary": summarise_calls(turns),
        "endings": endings,
        "model_calls": sum(turn["model_calls"] for turn in turns),
        "skill_calls": [call for turn in turns for call in turn["skill_calls"]],
        "questions_with_load": len(loaded),
    }


# 函数说明：打印一轮运行的结果。输入：title 标题、outcome 为 run_questions 的返回值、with_skill 表示这是否是带技能的 Run B。
# 先打印评分与混淆矩阵，再列一个错例、用量、从响应里数出的模型调用数与异常结束原因；只有 Run B 才追加技能使用情况。
def print_run(title: str, outcome: dict, with_skill: bool) -> None:
    score = outcome["score"]
    # 标题与评分行；format_confusion 输出“期望标签 × 预测标签”的计数表。
    print(f"\n== {title} ==")
    print(f"Score: {format_score(score)}")
    print(format_confusion(score))
    # 只展示第一个错题（题目、期望标签、模型原始回答）作为人工复盘入口；完整错题列表在 outcome['errors'] 里。
    if outcome["errors"]:
        first = outcome["errors"][0]
        print(
            f"Review one error by hand - question {first['id']} ({first['text']!r}): expected "
            f"{first['expected']}, the model said {printable(first['raw'], 80)!r}"
        )
    # 用量汇总（题数、平均延迟、token）之后打印“从响应里数出的模型调用数”，它能反映技能加载带来的额外请求；
    # 若存在非 stop 的 finish_reason（如 length 截断），也列出来提醒答案可能不完整。
    print(f"Usage: {format_summary(outcome['summary'], unit='questions')}")
    print(f"Model calls counted from the responses: {outcome['model_calls']}")
    if outcome["endings"]:
        print(f"{len(outcome['endings'])} answers did not end normally: {printable(sorted(set(outcome['endings'])), 120)}")
    # 仅 Run B 打印技能使用情况：多少题真正 load_skill 了、调用了哪些技能工具；一次都没调用则如实说明技能对这次运行没有产生影响。
    if with_skill:
        total = score["total"]
        print(f"The model loaded the skill for {outcome['questions_with_load']} of {total} questions.")
        if outcome["skill_calls"]:
            shown = printable(sorted(set(outcome["skill_calls"])), 160)
            # 相同调用（例如同一文件被读多次）去重后展示，最多 160 字符；总调用次数仍按原始次数统计。
            print(f"Skill tool calls: {len(outcome['skill_calls'])} in all ({shown})")
        else:
            print("The model never called a skill tool, so the skill had no effect on this run.")


# 函数说明：把 Run A（无技能）与 Run B（有技能）并排对比：答对题数、无效答案数、模型调用数、平均延迟、token 总量；
# 表后明确提醒这不是基准测试：样本只有 20 道合成题、每轮只跑一次，模型输出会波动，差一两题不能说明技能是否有效，
# 而且技能本身会增加 token 和请求次数。
def print_comparison(without: dict, with_skill: dict) -> None:
    # 内嵌小函数：把一轮 outcome 转成 5 个表格单元格字符串；平均延迟缺失显示 n/a，任一 token 总量缺失显示 not reported。
    def cells(outcome: dict) -> list[str]:
        score, summary = outcome["score"], outcome["summary"]
        latency = "n/a" if summary["mean_seconds"] is None else f"{summary['mean_seconds']:.2f} s"
        if summary["input_tokens"] is None or summary["output_tokens"] is None:
            tokens = "not reported"
        else:
            tokens = f"{summary['input_tokens']} in, {summary['output_tokens']} out"
        return [
        # 5 列：正确数、无效数（都带分母）、模型调用数（来自响应统计）、平均延迟、所有请求的 token 总量。
            f"{score['correct']} of {score['total']}",
            f"{score['invalid']} of {score['total']}",
            str(outcome["model_calls"]),
            latency,
            tokens,
        ]

    # 行标题，顺序与 cells() 返回的 5 个值一一对应；total 是评分分母（本次实际题目数）。
    labels = ("correct", "empty or not a label", "model calls", "mean latency", "tokens (all requests)")
    total = without["score"]["total"]
    # 打印表头与每行；:>22 右对齐让两列数字整齐对齐。
    print(f"\n{'Side by side':26}{'A: no skill':>22}{'B: with skill':>22}")
    for label, one, two in zip(labels, cells(without), cells(with_skill)):
        print(f"{label:26}{one:>22}{two:>22}")
    # 表后的方法学提醒：每轮每题只问一次，模型回答有随机性；技能会额外增加请求与 token；首次调用含登录开销。
    print(
        f"This run asked {total} synthetic question{'' if total == 1 else 's'} per run, once. That is not a benchmark: "
        "model answers can change from one run to the next, so a difference of one or two answers says nothing about "
        "whether the skill helps. The skill also adds tokens and requests. The first call includes sign-in."
    )


# 异步版只读部署查询：问项目 deployment 名字背后的模型；失败不致命，返回“身份未核实”说明，后续请求继续用同一个部署。
async def look_up_deployment(project, deployment: str) -> str:
    """Ask the project what the deployment name stands for. A failed lookup is reported, not fatal."""
    # 连接引用（带斜杠）不做网络查询，直接返回说明；真实连接是否可用由后面的模型请求验证。
    if is_connection_reference(deployment):
        return CONNECTION_NOTE
    # 唯一的网络读取是 await project.deployments.get(...)；任何异常都转成说明文字，不会中断实验。
    try:
        return describe_deployment(deployment, await project.deployments.get(name=deployment))
    except Exception as error:
        return describe_deployment(deployment, error=error)


# 函数说明：在把技能交给模型之前先跑离线审查（skill_review.review_skill_folder）。
# 输入：folder（默认 SKILLS_FOLDER）；输出：EXIT_OK（通过）或 EXIT_NOT_SET_UP=2（有问题，未发任何模型请求）。
# 为什么先审查：SKILL.md 的正文最终会进入模型上下文；格式不合规、带链接/代码或“覆盖系统指令”措辞的技能应在发出请求前被拦下。
def check_skill_before_use(folder=SKILLS_FOLDER) -> int:
    """Run the offline review first. A skill that fails it is never given to a model."""
    # review_skill_folder 只读本地文件，检查 front matter、大小、隐藏文件、符号链接、URL、代码块、可疑指令等；返回问题列表。
    problems = skill_review.review_skill_folder(folder / SKILL_NAME)
    # 只要有一项问题就打印数量与逐条原因（截断 160 字符），并以退出码 2 返回——调用方据此直接结束，不会触网。
    if problems:
        print(f"The skill folder failed the offline review, so no request was sent ({len(problems)} problems):", file=sys.stderr)
        for problem in problems:
            print(f"  - {printable(problem, 160)}", file=sys.stderr)
        return EXIT_NOT_SET_UP
    return EXIT_OK


# 函数说明：整次实验的异步主流程。输入 limit（None 用全部 20 题，正整数取前 N 题）；输出：退出码 0 成功 / 1 失败 / 2 未就绪或审查未通过。
# 流程：读环境变量与题库 → 离线审查技能 → 本地发现技能并确认只有一个 → 建 provider → 登录并查部署 → Run A 无技能 → Run B 带技能 → 对比。
# 云端边界：只有 agent.run 会产生模型费用；技能发现、审查都在本地完成，项目里不保存任何对象，因此结束时无需清理。
async def run(limit: int | None) -> int:
    # 两项环境变量必填且无默认值（缺失时 require_env 会直接以退出码 2 结束进程）；load_dataset 按 limit 截取题目。
    endpoint = require_env(ENDPOINT_VARIABLE)
    deployment = require_env(DEPLOYMENT_VARIABLE)
    dataset = load_dataset(limit=limit)
    # 离线审查在读取环境变量之后、任何网络请求之前：不通过的技能永远不会被交给模型；返回 2 表示“未就绪”，不是程序出错。
    refused = check_skill_before_use(SKILLS_FOLDER)
    if refused:
        return refused

    # stage 记录当前步骤，出错时告诉用户停在哪里；try 包住发现与两轮运行，异常统一转为退出码 1。
    stage = "starting"
    try:
        # 第 1 步：本地发现技能（不触网），并打印技能名称/描述和文件夹内文件清单；此时没有发送任何模型请求。
        skills = await discover(SKILLS_FOLDER)
        print(describe_discovery(skills, SKILLS_FOLDER))
        # 必须恰好发现一个名为 support-triage 的技能；发现为空、多个或名字不符都直接以退出码 2 停止，避免跑出无法解释的对比结果。
        if [skill.frontmatter.name for skill in skills] != [SKILL_NAME]:
            print(f"Expected exactly one skill named '{SKILL_NAME}' in {SKILLS_FOLDER.name}/.", file=sys.stderr)
            return EXIT_NOT_SET_UP
        # 构建技能提供者（仍是本地对象）：只注册 .md/.txt 资源，不开脚本；Run B 会把它交给 Agent，Run A 不传。
        provider = build_skills_provider(SKILLS_FOLDER)
        # 异步登录凭证与项目客户端；进入 async with 才建立连接，退出时自动关闭。项目只用于调用模型和只读查部署。
        async with (
            DefaultAzureCredential() as credential,
            AIProjectClient(endpoint=endpoint, credential=credential) as project,
        ):
        # 只读查询部署身份；失败只影响这行说明，不中止实验，也不会换别的部署。
            stage = "the deployment lookup"
            print("\n" + await look_up_deployment(project, deployment))

        # ===== Run A：无技能 ===== 只用 RUBRIC 评分规则。明确告诉读者：两轮都不在项目里存东西，所以没有清理步骤。
            stage = "Run A (no skill)"
            print("\nNothing is stored in your project by either run, so there is nothing to clean up.")
        # Agent 用异步 with 管理；run_questions 里若服务报错会向上抛，由外层 except 统一报告。
            async with build_agent(project, deployment, "run-a-no-skill") as agent:
                without = await run_questions(agent, dataset)
            print_run("Run A: the rubric alone", without, with_skill=False)

        # ===== Run B：带技能 ===== 除了同一个 RUBRIC 之外多了技能提供者；模型一开始只看到技能名称和描述，必须自己请求正文。
        # 打印的 Steps 2/3 说明：load_skill 取 SKILL.md 正文，read_skill_resource 取附加文档，两者都在本地执行。
            stage = "Run B (with the skill)"
            print(
                "\nSteps 2 and 3 - load and read more: in run B the model sees only the skill's name and description. "
                "It must ask for the rest."
            )
        # 同一个 build_agent，唯一区别是传入了 provider；这样两轮的系统指令、模型、超时、循环上限完全相同。
            async with build_agent(project, deployment, "run-b-with-skill", provider) as agent:
                with_skill = await run_questions(agent, dataset)
            print_run("Run B: the same rubric plus the skill", with_skill, with_skill=True)
        # 两轮都结束后并排打印对比表与方法学提醒。
            print_comparison(without, with_skill)
    # 捕获任何异常（认证、HTTP、超时、技能工具错误等）：打印停在哪一步及简短原因（不回显端点或凭证），返回失败退出码；不换模型重试。
    except Exception as error:
        print(f"Stopped during {stage}. {explain_failure(error, deployment)}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_OK


# argparse 的 --limit 类型校验器：转成 int 并拒绝 0/负数；不合法时抛 ArgumentTypeError，argparse 显示友好错误并以退出码 2 结束。
def positive_int(text: str) -> int:
    # int('abc') 的 ValueError 由 argparse 处理；这里额外检查范围，保证至少问 1 题。
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


# 命令行入口：解析 --limit → 打印实验边界声明 → 检查 Python 版本 → 用 asyncio.run 跑异步主流程并返回其退出码。
# argv 可选，方便单元测试直接传参数；默认 None 时 argparse 读取真实命令行。
def main(argv: list[str] | None = None) -> int:
    # 只定义 --limit 一个可选参数：不传时跑完整 20 题；传正整数时只取前 N 题（题目少、请求少、费用低）。
    parser = argparse.ArgumentParser(description="Run the same labelled questions with and without a text-only skill.")
    parser.add_argument("--limit", type=positive_int, help="use only the first N of the 20 questions (fewer requests)")
    arguments = parser.parse_args(argv)
    # 在触网前先打印声明与检查版本；asyncio.run 创建事件循环运行 run()，结束后自动清理异步资源。
    print(BANNER)
    require_supported_python()
    return asyncio.run(run(arguments.limit))


# 脚本入口：直接运行时执行 main 并把返回码交给 SystemExit；被 import 时不会自动运行。
if __name__ == "__main__":
    raise SystemExit(main())

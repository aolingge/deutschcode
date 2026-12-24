"""04 - The same task through Microsoft Agent Framework, with two different owners for the agent.

Live-validated against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11
(a native deployment only; see README.md, "What We Tested, and What We Did Not"). The offline tests in
tests/ check the requests it builds against a fake, in-process transport.

Microsoft Agent Framework (the `agent-framework-foundry` package) is a Python library for building agents.
It can use Foundry in two ways, and this script runs the same questions through both:

  Route 1 - application-owned:  Agent + FoundryChatClient
      Your code owns the instructions, the tool and the model name and sends them with every request.
      Nothing is stored in your Foundry project.
  Route 2 - service-managed:    FoundryAgent, pinned to one version of a prompt agent
      The Foundry project owns the model (or connection), the instructions and the tool declaration.
      This script creates a disposable prompt agent for it and deletes that agent at the end.

Both routes get the same rubric, the same 20 synthetic questions and the same read-only tool, lookup_lesson.
In both routes the tool runs here, in your code, and its arguments are checked first: a malformed call never
runs it. No route falls back to another model, connection or endpoint: the first failure stops the run.

Requests: at least 48 small ones (at least 44 of them model calls; our live run made 49 and 45), roughly
10,000 to 15,000 tokens in all (about 12,400 in our live run), billed to your Azure subscription. The model may call
the tool on a labelling question, which adds a request. `--limit 5` uses only the first 5 questions.
Run it:  python 04_agent_framework.py     or     python 04_agent_framework.py --limit 5
If the script is killed before it can clean up, delete agents named "ai4beg-disposable-*" in the portal.
"""

# 导入说明：argparse 解析命令行 --limit；asyncio 运行异步 SDK；contextlib 写日志过滤器上下文管理器；
# json 解析工具结果；logging 过滤重复日志；sys 写错误输出；time 为每个问题计时。
import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time

# 从 foundry_common 复用配置、提示词、退出码、评分和对账函数；这里还用到：
# - LookupLessonArguments：Pydantic 模型，既给框架校验模型传来的工具参数，也生成工具的 JSON Schema；
# - lookup_lesson：本地只读的查课表函数（纯 Python，不联网）；
# - build_agent_definition：构造服务端保存的提示代理定义（模型 + 指令 + 工具声明）。
from foundry_common import (
    BANNER,
    CONNECTION_NOTE,
    DEPLOYMENT_VARIABLE,
    ENDPOINT_VARIABLE,
    EXIT_FAILED,
    EXIT_OK,
    INSTRUCTIONS,
    LOOKUP_QUESTION,
    TOOL_DESCRIPTION,
    TOOL_NAME,
    LookupLessonArguments,
    agent_may_exist,
    answer_uses_result,
    build_agent_definition,
    describe_deployment,
    describe_model,
    exit_for_missing_package,
    explain_failure,
    format_confusion,
    format_score,
    format_summary,
    is_connection_reference,
    load_dataset,
    lookup_lesson,
    new_agent_name,
    printable,
    report_cleanup,
    require_env,
    require_supported_python,
    review_errors,
    score_labels,
    summarise_calls,
    tokens_from_usage,
)

# 导入 Agent Framework 和异步版 Azure SDK。只导入类不会发起网络请求；
# 这里用异步客户端（azure.ai.projects.aio / azure.identity.aio），因为 Agent Framework 的 run() 是异步的。
# 缺少任一包时给出安装提示并以退出码 2 结束，避免初学者面对一长串 traceback。
try:
    from agent_framework import Agent, tool
    from agent_framework.foundry import FoundryAgent, FoundryChatClient
    from azure.ai.projects.aio import AIProjectClient
    from azure.identity.aio import DefaultAzureCredential
except ImportError as error:
    exit_for_missing_package(error)

# 单次请求超时（秒）：模型或网络卡住时在 60 秒后报错，而不是一直等到库的默认超时。
REQUEST_TIMEOUT_SECONDS = 60.0  # a stuck request ends with an error instead of waiting for the library default
# 每个问题的函数调用预算：max_iterations=4 表示最多 4 次模型往返（模型请求→本地工具→再请求…），
# max_function_calls=3 表示最多执行 3 次本地工具。上限防止模型反复要工具导致无限循环和额外费用。
FUNCTION_LIMITS = {"max_iterations": 4, "max_function_calls": 3}  # per question: at most 4 model calls, 3 tool runs


# 上下文管理器：Route 2 每次请求时 Agent Framework 都会记录同一条提示日志；这个过滤器让同一句话只显示一次。
# 用法：with show_each_notice_once(): ...，进入时给 logger 挂过滤器，退出（包括异常）时一定移除，避免影响后续运行。
@contextlib.contextmanager
def show_each_notice_once():
    """Agent Framework logs the same notice with every Route 2 request; this shows it one time."""
    seen: set[str] = set()

    # logging.Filter 接受一个 record 并返回 True（保留）/ False（丢弃）；这里用已见过的完整日志文本去重。
    # seen 是闭包里的集合，只保存本次 with 块内见过的消息；过滤器移除后不再占用。
    def first_time(record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if message in seen:
            return False
        seen.add(message)
        return True

    # 只针对 agent_framework.foundry 这个 logger 挂过滤器；其他库的日志不受影响。
    logger = logging.getLogger("agent_framework.foundry")
    logger.addFilter(first_time)
    # yield 把控制权交回 with 块；finally 保证无论块内正常结束还是抛异常，过滤器都会被移除。
    try:
        yield
    finally:
        logger.removeFilter(first_time)


# --------------------------------------------------------------------------------------
# The tool and the two routes
# --------------------------------------------------------------------------------------


# 函数说明：创建本地只读工具 lookup_lesson 的 Agent Framework 包装，并返回一个记录“真正执行过的主题”的列表。
# 输入：lookup 默认是 foundry_common.lookup_lesson（测试可替换成假的实现）。
# 输出：(tool_object, seen)。tool_object 交给 Agent；seen 初始为空，每成功调用一次工具就追加一个通过校验的 topic。
# 安全边界：框架会先用 LookupLessonArguments 校验模型传来的参数，不合法就根本不会调用这里的 Python 函数；
#           所以 seen 里只会有通过 Pydantic 校验的参数，可用来证明“坏参数没有真正执行查询”。
def build_lookup_tool(lookup=lookup_lesson):
    """The local, read-only tool, and a list that records every topic the function actually ran with.

    Agent Framework checks the model's arguments against LookupLessonArguments before it calls the function, so a
    malformed call never gets here and `seen` holds only validated arguments.
    """
    # 记录通过校验后实际执行过的主题；调用方在跑工具检查题前会 clear()，让这里只反映这一题。
    seen: list[str] = []

    # 本地真正执行的函数：参数 topic 已由框架按 LookupLessonArguments 校验（1–60 字符、非纯空白、禁止多余字段）。
    # 它把 topic 记入 seen，再调用注入的 lookup（真实运行时查内置课表，不读写文件也不联网）。
    def lookup_lesson_tool(topic: str):
        seen.append(topic)
        return lookup(topic)

    # 用 agent_framework.tool 包装成工具对象：name/description 与提示词里告诉模型的一致；
    # schema=LookupLessonArguments 让框架在调用前校验参数（严格模式、只允许 topic 字段）；返回值是 (工具对象, seen 列表)。
    tool_object = tool(lookup_lesson_tool, name=TOOL_NAME, description=TOOL_DESCRIPTION, schema=LookupLessonArguments)
    return tool_object, seen


# 函数说明：构造 Route 1（应用自有）的代理——模型名、指令和工具都由你的代码在每次请求时提供，项目里不保存任何东西。
# 输入：project 项目客户端；deployment 部署名；lookup_tool 上一步构造的本地工具对象。输出：Agent 实例（支持 async with）。
# 这是“无状态”的一边：不同请求之间，服务端不记得你发过的指令和工具；换一个进程也不会留下痕迹，因此无需清理。
def build_application_route(project, deployment: str, lookup_tool):
    """Route 1: your code supplies the model, the instructions and the tool on every request."""
    # FoundryChatClient：绑定项目与部署名的聊天客户端。function_invocation_configuration 限制工具循环；
    # timeout 是 60 秒。模型名就是部署名，不做任何回退或映射。
    client = FoundryChatClient(
        project_client=project,
        model=deployment,
        function_invocation_configuration=dict(FUNCTION_LIMITS),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    # Agent 把客户端、系统指令和工具绑在一起；name 只是给日志/调试看的标签，不是服务端对象。
    return Agent(client=client, name="route-1-application-owned", instructions=INSTRUCTIONS, tools=[lookup_tool])


# 函数说明：构造 Route 2（服务端托管）的代理——模型、指令和工具声明保存在项目的提示代理版本里，
# 这里只固定 agent_name + agent_version，并传入本地可执行工具。
# 输入：project、agent_name、version、lookup_tool。输出：FoundryAgent 实例（支持 async with）。
# 为什么本地的 tools 还要传：服务端版本只“声明”了 lookup_lesson；真正被调用时，代码必须在你的进程里执行。
def build_service_route(project, agent_name: str, version: str, lookup_tool):
    """Route 2: the project stores the model, instructions and tool declaration. The call names one version.

    The local tool only supplies the code that runs: its declaration already lives in the stored version.
    """
    # 故意不传 model 和 instructions：它们来自服务端保存的版本；这里只提供工具的本地实现，并沿用同样的循环上限与超时。
    return FoundryAgent(
        project_client=project,
        agent_name=agent_name,
        agent_version=version,
        tools=[lookup_tool],
        function_invocation_configuration=dict(FUNCTION_LIMITS),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


# 异步版部署查询：只读地询问项目“这个部署名背后是什么模型”。失败不致命，仍返回“未核实”说明，
# 让后续真正的模型请求当试验证；不会尝试其它部署。project 是异步 AIProjectClient，所以读取时要 await。
async def look_up_deployment(project, deployment: str) -> str:
    """Ask the project what the deployment name stands for. A failed lookup is reported, not fatal."""
    # “<连接名>/<模型名>”形式不查询，直接返回统一说明：连接是否真实可用由后续请求验证。
    if is_connection_reference(deployment):
        return CONNECTION_NOTE
    # 唯一一次网络读取是 await project.deployments.get(...)；404/401/网络异常都被转成说明文字，不中断实验。
    try:
        return describe_deployment(deployment, await project.deployments.get(name=deployment))
    except Exception as error:
        return describe_deployment(deployment, error=error)


# 异步删除一次性提示代理（连同所有版本）。返回退出码：0 表示已删除或本来不存在，1 表示可能残留、需要手动清理。
# 异常全部转交 report_cleanup 处理，不向上抛出，以免清理时的错误盖住原始失败原因。
async def delete_agent(project, agent_name: str) -> int:
    """Delete the disposable agent and all of its versions. Returns an exit code."""
    try:
    # 用 await 调用服务端删除接口；成功但服务未确认 deleted=True、或抛异常且非 404 时都会给出警告。
        result = await project.agents.delete(agent_name=agent_name)
    except Exception as error:
        return report_cleanup(agent_name, error=error)
    return report_cleanup(agent_name, result)


# --------------------------------------------------------------------------------------
# Running the questions and reading what came back
# --------------------------------------------------------------------------------------


# 函数说明：从 Agent Framework 的响应里按顺序提取工具调用和它们的返回结果。
# 输入：response.messages → 每条 message.contents 里可能有 type 为 function_call 或 function_result 的内容项。
# 输出：[{name, arguments, result}, ...]，顺序是调用首次出现的顺序；找不到对应 function_result 时 result 为 None。
# 为什么按 call_id 配对：工具结果和调用可能分布在不同的消息里，call_id 是服务端给出的唯一关联键。
def tool_activity(response) -> list[dict]:
    """The tool calls inside a response, in order: [{"name", "arguments", "result"}] (result is None if missing)."""
    # 用 dict 以 call_id 为键保存调用记录（Python 3.7+ 的 dict 保持插入顺序），结果到了再回填。
    calls: dict[str, dict] = {}
    for message in response.messages:
        for content in message.contents:
            if content.type == "function_call":
                calls[content.call_id] = {"name": content.name, "arguments": content.arguments, "result": None}
            # 结果项只回填给已经见过的调用；对不上号的 call_id（理论上不该出现）被忽略，避免生成无主记录。
            elif content.type == "function_result" and content.call_id in calls:
                calls[content.call_id]["result"] = content.result
    return list(calls.values())


# 把工具返回的 result 文本解析成 dict；不是字符串、不是合法 JSON、或 JSON 不是对象时一律返回 None。
# 用途：把模型看到的工具结果还原成结构，再交给 answer_uses_result 检查最终回答是否引用了课程路径。
def parsed_result(text):
    """The tool's result as a dict, or None when it is anything else (for example an error message)."""
    try:
    # 只接受 str：Agent Framework 可能把结果包成字符串；其它类型（None、错误对象等）不是 JSON dict，返回 None。
        value = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# 函数说明：无状态地问一个问题并计时。输入：agent 与问题文本；输出：{response, seconds, input_tokens, output_tokens}。
# 为什么说“无状态”：不传 session/thread，每次 agent.run 都是全新对话，上一题不会泄漏到下一题。
# 一次 run 内部若发生工具调用，可能包含多次模型请求；seconds 是整个往返的总耗时，token 取这次运行上报的总量。
async def timed_run(agent, text: str) -> dict:
    """One stateless question: no session is passed, so each question is a fresh conversation."""
    # 用高精度计时器包住整个 await（含可能的工具调用往返）；网络延迟和排队都会计入。
    started = time.perf_counter()
    # 异步调用：等待服务端返回响应对象；认证/HTTP/超时错误从这里向上抛，本函数不捕获。
    response = await agent.run(text)
    seconds = time.perf_counter() - started
    # usage_details 可能是字典或对象；tokens_from_usage 同时兼容两种形态，服务没上报的字段返回 None（不估算）。
    input_tokens, output_tokens = tokens_from_usage(response.usage_details)
    return {"response": response, "seconds": seconds, "input_tokens": input_tokens, "output_tokens": output_tokens}


# 函数说明：用同一个 agent 跑完全部标注题，再做一次工具检查题，返回该路线的一整套结果。
# 输入：agent；seen 是 build_lookup_tool 返回的记录列表；dataset 是 [{id, text, label}, ...]。
# 输出：{score, errors, summary, endings, tool:{activity, validated_topics, answer, uses_path}}。
# 失败策略：服务端异常不在这里捕获——它会向上冒泡中止整轮运行，不会换模型/换路线重试，也不会有部分结果被当成完整结果。
# 为什么把工具检查题也放进这里：它同样消耗模型调用，必须计入 token/延迟统计，并且要验证工具真的被执行、回答真的用了结果。
async def run_route(agent, seen: list[str], dataset: list[dict]) -> dict:
    """Run every question, then the tool check, through one agent.

    An error from the service is not caught here: it stops the whole run, and nothing else is tried.
    """
    # predictions: {题目 id: 模型原始回答文本}；calls: 每次 run 的计时与 token 记录；endings: 非正常结束原因。
    predictions: dict[str, str] = {}
    calls: list[dict] = []
    endings: list[str] = []  # how the model stopped, when that was not a normal "stop"
        # 逐题独立运行：每题一次 timed_run，不共享对话状态，题目顺序与数据集一致。
    for item in dataset:
        # 计时运行一题；模型可以只回一个标签，也可能（不合期望地）多说话，原文都先存下来交给评分器归一化。
        turn = await timed_run(agent, item["text"])
        calls.append(turn)
        # finish_reason 是 stop 才算正常结束（如 length、content_filter 都算异常），记录下来供报告提醒“答案可能被截断/过滤”。
        predictions[item["id"]] = turn["response"].text  # an empty answer is scored as "invalid"
        if turn["response"].finish_reason != "stop":
            endings.append(str(turn["response"].finish_reason))

    # 清空 seen：只统计下面这道工具检查题真正执行过的主题，不让标注题期间（如果误调用了工具）的历史混进来。
    seen.clear()
    # 工具检查题：提示模型必须用 lookup_lesson 查“哪一课讲感知机”；这是一次额外的（可能多次的）模型调用。
    turn = await timed_run(agent, LOOKUP_QUESTION)
    calls.append(turn)
    if turn["response"].finish_reason != "stop":
        endings.append(str(turn["response"].finish_reason))
    # 从最终响应里配对出工具调用与结果；再取最终文本；对每个工具结果解析成 dict 检查回答是否包含返回的课程路径。
    activity = tool_activity(turn["response"])
    answer = turn["response"].text
    uses_path = any(answer_uses_result(answer, parsed_result(call["result"])) for call in activity)
    # 返回结果字典：score/errors 由评分器给出；summary 汇总全部调用（含工具检查题）；tool 部分留给 print_tool_check 展示。
    return {
        "score": score_labels(predictions, dataset),
        "errors": review_errors(predictions, dataset),
        "summary": summarise_calls(calls),
        "endings": endings,
        "tool": {"activity": activity, "validated_topics": list(seen), "answer": answer, "uses_path": uses_path},
    }


# 函数说明：打印工具检查题的完整证据链——模型有没有调用工具、调用参数是什么、本地返回了什么、哪些主题通过了校验、
# 最终回答是什么、回答里是否出现了工具返回的课程路径。输入：run_route 的 outcome['tool'] 字典；无返回值。
def print_tool_check(tool_outcome: dict) -> None:
    print(f"Tool check - question: {LOOKUP_QUESTION}")
    # 若 activity 为空：模型没调用 lookup_lesson（或响应里没有 function_call），如实说明这次回答没有用工具。
    activity = tool_outcome["activity"]
    if not activity:
        print("  The model did NOT call lookup_lesson, so its answer did not use the tool.")
    # 逐条展示调用：arguments 可能是 dict 或 JSON 字符串，统一转成字符串再交给 printable 清洗（去控制字符、限长）。
    for number, call in enumerate(activity, start=1):
        arguments = call["arguments"]
        sent = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
        print(f"  Call {number}: {printable(call['name'], 40)}, arguments sent by the model: {printable(sent, 80)}")
        print(f"          result: {printable(call['result'], 200)}")
    # validated_topics 只包含通过 Pydantic 校验并真正执行了本地函数的话题；为空表示参数在调用前就被拒绝。
    if activity:
        validated = tool_outcome["validated_topics"]
        print(f"  Arguments that passed validation and ran the function: {printable(validated, 120)}")
        if not validated:
            print("  The function did not run: the arguments were rejected first.")
    # 打印最终回答（去掉首尾空白）和 uses_path 结论：yes 表示回答里出现了工具返回的课程路径（大小写不敏感）。
    print(f"  Final answer: {printable(str(tool_outcome['answer']).strip())}")
    print(f"  The answer contains the lesson path the tool returned: {'yes' if tool_outcome['uses_path'] else 'no'}")


# 函数说明：打印一条路线的完整报告——评分、混淆矩阵、一个错例供人工复盘、用量汇总、异常结束原因、工具检查。
# 输入：outcome 是 run_route 的返回值；无返回值。每条路线各调用一次，便于对比。
def print_route(outcome: dict) -> None:
    score = outcome["score"]
    print(f"Score: {format_score(score)}")
    print(format_confusion(score))
    # errors 是未答对的题；只打印第一个错例（题目、期望标签、模型原始回答），提示读者需要人工看看错在哪里。
    if outcome["errors"]:
        first = outcome["errors"][0]
        print(
            f"Review one error by hand - question {first['id']} ({first['text']!r}): expected "
            f"{first['expected']}, the model said {printable(first['raw'], 80)!r}"
        )
    # 用量汇总：调用次数、平均延迟、token 总量；unit='questions' 让次数按“题”来理解。
    print(f"Usage: {format_summary(outcome['summary'], unit='questions')}")
    # 把非 stop 的 finish_reason 去重排序后打印数量，例如 length 表示被最大 token 截断、content_filter 表示被过滤。
    if outcome["endings"]:
        print(f"{len(outcome['endings'])} answers did not end normally: {printable(sorted(set(outcome['endings'])), 120)}")
    print_tool_check(outcome["tool"])


# 函数说明：把两条路线的结果并排打印成一张小表（答对、空/非标签、平均延迟、token 总量、工具路径是否出现在回答里）。
# 表后附上重要提醒：样本很小、只跑一次，差一两题不能说明哪条路线更好；这是演示，不是基准测试。
def print_comparison(first: dict, second: dict) -> None:
    # 内嵌小函数：把一条路线的 outcome 转成 5 个用于表格的字符串；平均延迟缺省显示 n/a，token 缺失显示 not reported。
    def cells(outcome: dict) -> list[str]:
        score, summary = outcome["score"], outcome["summary"]
        latency = "n/a" if summary["mean_seconds"] is None else f"{summary['mean_seconds']:.2f} s"
        if summary["input_tokens"] is None or summary["output_tokens"] is None:
            tokens = "not reported"
        else:
            tokens = f"{summary['input_tokens']} in, {summary['output_tokens']} out"
        return [
            f"{score['correct']} of {score['total']}",
            f"{score['invalid']} of {score['total']}",
            latency,
            tokens,
            "yes" if outcome["tool"]["uses_path"] else "no",
        ]

    # 行标题，顺序必须与 cells 返回的列表一一对应。
    labels = ("correct", "empty or not a label", "mean latency", "tokens (all requests)", "tool path in answer")
    total = first["score"]["total"]
    # 打印表头与分隔；:>22 表示右对齐占 22 列，让两列数字对齐易读。
    print(f"\n{'Side by side':26}{'Route 1':>22}{'Route 2':>22}")
    for label, one, two in zip(labels, cells(first), cells(second)):
        print(f"{label:26}{one:>22}{two:>22}")
    # 表后解释：本题集只有 20 道合成题且每路线只跑一次，模型输出本身有随机性；token 总量包含每次工具调用后的额外请求，
    # 首次调用还包含登录开销——这些数字适合观察流程，不适合当作模型或路线的性能结论。
    print(
        f"This run asked {total} synthetic question{'' if total == 1 else 's'} per route. That is not a benchmark: "
        "a difference of one or two answers says nothing about which route is better. "
        "Tokens include the extra request after each tool call. The first call includes sign-in."
    )


# --------------------------------------------------------------------------------------
# The whole run
# --------------------------------------------------------------------------------------


# 函数说明：整次实验的异步主流程。输入 limit（None 表示用全部 20 题，正整数表示只用前 N 题）；输出：退出码 0 成功 / 1 失败。
# 流程：读环境变量和题库 → 只读查部署 → Route 1 全部题目 → 创建并读回一次性提示代理 → Route 2 全部题目 → 并排对比 → finally 清理代理。
async def run(limit: int | None) -> int:
    # 两项环境变量都必填且无默认值；缺失时 require_env 会打印提示并以退出码 2 结束整个进程（不是返回码）。
    # load_dataset(limit=limit) 会校验题库结构，再按需截取前 limit 题；评分分母始终是实际题目数。
    endpoint = require_env(ENDPOINT_VARIABLE)
    deployment = require_env(DEPLOYMENT_VARIABLE)
    dataset = load_dataset(limit=limit)
    agent_name = new_agent_name()
    # stage 记录“现在进行到哪一步”，出错时报告停在哪里；create_attempted/created 两个标志决定 finally 是否要尝试删除。
    # failure 保存捕获到的异常对象，供 agent_may_exist 判断创建调用是否可能已在服务端留下代理。
    stage, exit_code = "starting", EXIT_OK
    create_attempted = created = False
    failure: BaseException | None = None

    # 用异步 with 同时管理登录凭证与项目客户端；退出时自动关闭连接。整个路由运行期间这两个对象都保持打开。
    async with (
        DefaultAzureCredential() as credential,
        AIProjectClient(endpoint=endpoint, credential=credential) as project,
    ):
        # 所有云端操作放进 try：任何异常都记录 stage 和简短原因，设退出码 1，并让 finally 尝试清理。
        try:
            # 第一步：免费的只读部署查询。失败只会打印“身份未核实”的说明，不会中止下面的运行。
            stage = "the deployment lookup"
            print(await look_up_deployment(project, deployment))

            # ===== Route 1：应用自有（Agent + FoundryChatClient）=====
            # 模型、指令和工具都在每次请求里由本地代码提供，项目里不保存任何对象，因此这一段没有需要清理的东西。
            stage = "Route 1"
            print("\n== Route 1 (application-owned): Agent + FoundryChatClient. Nothing is stored in your project. ==")
            # 每次运行单独建一套工具与 seen 列表；seen 只记录本路线通过校验并真正执行过的工具主题。
            lookup_tool, seen = build_lookup_tool()
            # Agent 是异步上下文管理器：进入 with 时准备好，退出时释放客户端资源；run_route 内的服务错误会向上抛。
            async with build_application_route(project, deployment, lookup_tool) as agent:
                first = await run_route(agent, seen, dataset)
            print_route(first)

            # ===== Route 2 准备：在项目里创建一个一次性提示代理（服务端对象）=====
            # 先置 create_attempted=True 再调用：若请求超时/中断，服务端可能已经创建成功，finally 仍需尝试删除；created=True 表示确认已创建。
            stage = "Route 2 setup: creating the prompt agent"
            create_attempted = True
            version = await project.agents.create_version(
                agent_name=agent_name,
                definition=build_agent_definition(deployment),
                description="Disposable agent from the AI for Beginners hosted Foundry extra. Safe to delete.",
            )
            created = True
            # 只读读回服务端保存的版本，确认它记录的模型是部署还是连接引用，并打印出来供核对。
            stage = "Route 2 setup: reading the stored version"
            stored = await project.agents.get_version(agent_name=agent_name, agent_version=version.version)
            print(f"\n== Route 2 (service-managed): FoundryAgent pinned to '{agent_name}' version {version.version} ==")
            print(f"The stored version {describe_model(getattr(stored.definition, 'model', None))}.")

            # ===== Route 2：服务端托管（FoundryAgent 固定到刚创建的版本）=====
            # 先解释接下来可能看到的日志：库会提示“工具声明未随代理请求发送”，这是预期的——声明已在保存的版本里，本地只负责执行。
            stage = "Route 2"
            print(
                "Agent Framework may log a notice that tool declarations are not sent with an agent request. "
                "That is expected: the stored version already declares lookup_lesson, and your code only runs the call."
            )
            # 重新建一套本地工具与 seen 列表，保证两条路线的“真正执行过的话题”互不混淆；用 show_each_notice_once 让重复日志只显示一次。
            lookup_tool, seen = build_lookup_tool()
            with show_each_notice_once():
                async with build_service_route(project, agent_name, version.version, lookup_tool) as agent:
                    second = await run_route(agent, seen, dataset)
            print_route(second)

            # 两条路线都完成后，打印并排对比表与“不是基准测试”的提醒。
            print_comparison(first, second)
            # 说明清理安排：Route 1 没在项目里留下对象；Route 2 的一次性代理会在下面的 finally 中删除。
            print(
                "Cleanup: Route 1 stored nothing in your project, so there is nothing to delete for it. "
                f"Route 2 needed the stored agent '{agent_name}'; it is deleted next."
            )
        # 任何未捕获异常（认证、HTTP、超时、工具循环超限等）都到这里：记录异常，打印停在哪一步以及不泄露端点/凭证的简短原因。
        # 这里直接失败退出，不尝试另一条路线、不换模型或端点——这是本实验明确的无回退原则。
        except Exception as error:
            failure = error
            print(f"Stopped during {stage}. {explain_failure(error, deployment)}", file=sys.stderr)
            exit_code = EXIT_FAILED
        # 清理条件：已确认创建，或“创建请求已发出且异常无法证明服务端明确拒绝”（agent_may_exist 对 400/401/403/404/422 返回 False）。
        # 删除成功不会把之前的失败改成成功（max），删除失败会把退出码提升为失败并提示手动到门户清理。
        finally:
            if created or (create_attempted and agent_may_exist(failure)):
                exit_code = max(exit_code, await delete_agent(project, agent_name))
    return exit_code


# argparse 的参数类型校验器：把 --limit 的文本转成 int，并要求 >= 1；不合法时 argparse 打印友好报错并以退出码 2 结束。
def positive_int(text: str) -> int:
    # int('abc') 抛 ValueError，argparse 会捕获并显示“invalid positive_int value”；下面只额外拦截 0 和负数。
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


# 命令行入口：解析 --limit → 打印实验边界 → 检查 Python 版本 → 用 asyncio.run 运行异步主流程，返回其退出码。
# argv 参数便于测试直接传入参数列表而不改 sys.argv；不传时 argparse 读取真实命令行。
def main(argv: list[str] | None = None) -> int:
    # 只定义一个可选参数 --limit：不传时跑完整 20 题；传正整数时只取前 N 题，减少请求数和费用。
    parser = argparse.ArgumentParser(description="Run the same labelled questions through two Agent Framework routes.")
    parser.add_argument("--limit", type=positive_int, help="use only the first N of the 20 questions (fewer requests)")
    arguments = parser.parse_args(argv)
    # 在发任何网络请求之前打印声明并检查版本；asyncio.run 负责创建事件循环、运行协程并在结束时收尾。
    print(BANNER)
    require_supported_python()
    return asyncio.run(run(arguments.limit))


# 脚本入口：直接运行时把 main() 的返回码交给 SystemExit；被 import（例如测试）时不会自动运行。
if __name__ == "__main__":
    raise SystemExit(main())

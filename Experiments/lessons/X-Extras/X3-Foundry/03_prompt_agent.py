"""03 - A versioned prompt agent: create it, look at what it stores, use it, delete it.

Live-validated against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11
(a native deployment only; see README.md, "What We Tested, and What We Did Not"). The offline tests in
tests/ check the requests it builds against a fake, in-process transport.

A prompt agent is stored in your Foundry project as numbered versions. Each version keeps a model
(or a connection), instructions and tool declarations on the service. This script:
  1. creates an agent with a unique, disposable name (it starts with "ai4beg-disposable-"),
  2. reads the stored definition back and says whether it uses a deployment or a connection,
  3. asks it one labelled question and one question that makes it call the lookup_lesson tool
     (the tool runs here, in your code; the agent only asks for it),
  4. deletes the agent in a `finally` block, even when an earlier step failed.

Requests: about 6 (create, get, three responses when the agent calls the tool once, delete), a few
hundred tokens in total, billed to your Azure subscription. Run it:  python 03_prompt_agent.py
If the script is killed before it can clean up, delete agents named "ai4beg-disposable-*" in the portal.
"""

# 导入说明：json 用来把工具的返回结果序列化成字符串再发回给模型；sys 用来写标准错误；time 用来给每次模型调用计时。
import json
import sys
import time

# 从 foundry_common 复用：环境变量名、退出码、标签集合、提示词、工具函数、评分与清理报告等。
# 所有可离线测试的纯逻辑（工具参数校验、答案归一化、用量汇总）都在那里，本文件只负责“和云端代理打交道”的流程。
from foundry_common import (
    BANNER,
    DEPLOYMENT_VARIABLE,
    ENDPOINT_VARIABLE,
    EXIT_FAILED,
    EXIT_OK,
    LABELS,
    LOOKUP_QUESTION,
    agent_may_exist,
    answer_uses_result,
    build_agent_definition,
    describe_model,
    exit_for_missing_package,
    explain_failure,
    format_summary,
    load_dataset,
    new_agent_name,
    normalise_answer,
    printable,
    report_cleanup,
    require_env,
    require_supported_python,
    response_problem,
    run_tool_call,
    summarise_calls,
    tokens_from_usage,
)

# 云端 SDK 是可选依赖：只导入类，不发请求。缺少包时 exit_for_missing_package 给出安装提示并以退出码 2 结束。
try:
    from azure.ai.projects import AIProjectClient
    from azure.identity import DefaultAzureCredential
except ImportError as error:
    exit_for_missing_package(error)

# 工具调用轮数上限：模型要查资料时，一轮是“模型请求工具 → 本地执行 → 把结果发回”，最多允许 3 轮。
# 超过上限还在要工具就说明它在原地打转，继续问下去只会白花订阅额度，所以直接报错停止。
MAX_TOOL_ROUNDS = 3  # an agent that keeps asking for tools is stopped, not trusted


# 自定义异常：当工具循环超过 MAX_TOOL_ROUNDS 仍未得到最终回答时抛出。
# 继承 RuntimeError 便于按类型单独捕获，main 中把它与普通服务错误分开处理（不需要再解释 HTTP 状态）。
class ToolLoopError(RuntimeError):
    """The agent kept asking for tools after MAX_TOOL_ROUNDS rounds."""


# 构造 Responses API 的 agent_reference 请求字段：告诉服务“按这个名称和版本号的提示代理来回答”。
# 输入：agent_name 为项目内唯一名字，version 为创建时返回的版本号字符串；输出：可直接放进 extra_body 的 dict。
# 注意这里故意不传 model：模型、指令和工具声明都保存在服务端的代理版本里，由服务端解析。
def agent_reference(agent_name: str, version: str) -> dict:
    """Tells the Responses API to answer as this agent version. No `model` is sent: the agent stores it."""
    return {"name": agent_name, "version": version, "type": "agent_reference"}


# 从一次响应里挑出所有“函数调用”条目（type == function_call），每条带有 name、arguments、call_id。
# 用 getattr 读取 type 是为了兼容不同 SDK 对象形态：普通文本条目没有这个属性时返回 None，不会被当成工具调用。
def function_calls(response) -> list:
    return [item for item in response.output if getattr(item, "type", None) == "function_call"]


# 函数说明：向提示代理提一个问题，并在本地替它执行它请求的工具，直到它给出最终文本回答。
# 输入：client 是已指向项目路由的 OpenAI 客户端；reference 是 agent_reference；question 是用户问题文本。
# 输出：字典 {response: 最终响应对象, tool_results: [(工具名, 原始参数, 结果字典)], calls: [每次模型调用的耗时与 token 用量]}。
# 云端/本地边界：每次 send() 才是一次计费的服务端模型调用；run_tool_call 在本地查内置课表，从不联网。
def ask(client, reference: dict, question: str) -> dict:
    """Ask the agent one question and answer its function calls ourselves, at most MAX_TOOL_ROUNDS times.

    Returns {"response": the final response, "tool_results": [(name, arguments, result)], "calls": [...]}.
    """
    # calls 记录每一次模型请求的统计（耗时/输入输出 token），用于最后汇总；tool_results 记录本地工具实际执行过的调用。
    calls: list[dict] = []
    tool_results: list[tuple] = []

    # 内嵌函数 send：封装一次 Responses API 请求，自动带上 agent_reference，并记录本次调用统计。
    # 参数 **kwargs 会原样传给 responses.create（例如 input、previous_response_id），返回值是原始响应对象。
    def send(**kwargs):
        started = time.perf_counter()
        response = client.responses.create(extra_body={"agent_reference": reference}, **kwargs)
        input_tokens, output_tokens = tokens_from_usage(getattr(response, "usage", None))
        # 把本次请求的耗时与 token（服务未上报时是 None）追加到 calls；后续 summarise_calls 据此计算总量。
        calls.append(
            {"seconds": time.perf_counter() - started, "input_tokens": input_tokens, "output_tokens": output_tokens}
        )
        return response

    # 第 1 次模型调用：只发问题文本。之前的对话为空，所以不需要 previous_response_id。
    response = send(input=question)
    # 工具循环：每轮检查模型是否要求调用工具；最多 MAX_TOOL_ROUNDS 轮。
    # 每轮的结构是：读 function_call → 本地校验并执行 → 把 function_call_output 作为新输入发回 → 得到新响应。
    for _ in range(MAX_TOOL_ROUNDS):
        # 检查当前响应里有没有 function_call；若模型直接回答了文本，就无需再请求，跳出循环。
        requested = function_calls(response)
        if not requested:
            break
        # 收集本轮所有工具结果，准备作为下一条消息发回给模型（一次可能请求多个工具）。
        outputs = []
        # 逐个处理模型要求的调用：先把参数交给 run_tool_call 校验，确保不合法/未知工具的名字不会真正执行查询。
        for call in requested:
            # run_tool_call checks the tool name and the arguments before the lookup runs.
            # 只在名称是 lookup_lesson 且参数符合 schema 时才会运行本地 lookup；否则返回 error 字典（同样记录）。
            result = run_tool_call(call.name, call.arguments)
            # 记录 (工具名, 模型给的原始参数字符串, 本地结果字典)，最后会打印出来并用于判断回答是否引用了工具结果。
            tool_results.append((call.name, call.arguments, result))
            # 按 Responses API 的约定构造 function_call_output：call_id 必须与模型发来的调用一一对应，output 是 JSON 字符串。
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
            # 把工具结果发回模型，并带上 previous_response_id=response.id，让服务端知道这是对上一轮工具调用的回复；
            # 这又是一次计费的模型调用，其耗时与 token 也会进入 calls。
        response = send(input=outputs, previous_response_id=response.id)
    # 循环结束后（或轮数用完时）若响应里仍有 function_call，说明模型在反复要工具，抛异常停止而不是无限请求。
    if function_calls(response):
        raise ToolLoopError(f"The agent was still asking for tools after {MAX_TOOL_ROUNDS} rounds, so it was stopped.")
    # 返回最终响应、执行过的工具结果列表，以及所有模型调用的统计，供调用方检查答案并汇总用量。
    return {"response": response, "tool_results": tool_results, "calls": calls}


# 函数说明：删除本次创建的一次性提示代理（连同它的所有版本）。
# 输入：project 是项目客户端，agent_name 是创建时用的唯一名字；输出：退出码（0 表示清理成功或本来就不存在，1 表示可能残留）。
# 云端边界：project.agents.delete 是服务端写操作；这个函数吞掉异常改为返回退出码，保证清理失败不会掩盖原始错误。
def delete_agent(project, agent_name: str) -> int:
    """Delete the disposable agent and all of its versions. Returns an exit code."""
    # 删除成功或 404（已经不存在）都算干净；其它异常或服务未确认 deleted=True 时报告警告并返回 1。
    try:
        result = project.agents.delete(agent_name=agent_name)
        # 捕获删除时抛出的任何异常，把错误对象交给 report_cleanup 统一格式化，不向上抛出。
    except Exception as error:
        # 报告里会提示到 Foundry 门户手动删除以 ai4beg-disposable- 开头的残留代理。
        return report_cleanup(agent_name, error=error)
    return report_cleanup(agent_name, result)


# 函数说明：依次完成两类提问——(1) 带标准答案的标签题，验证代理是否按评分规则输出单个标签；
# (2) 需要工具的查课问题，验证模型会请求 lookup_lesson 且最终回答引用了工具返回的课程路径。
# 输入：client 与 agent_reference；输出：退出码（0 两次都得到可用回答，1 任一次响应不可用）。
def run_questions(client, reference: dict) -> int:
    """Ask the labelled question and the tool question. Returns an exit code."""
    # 汇总两次提问过程中所有模型请求的统计（工具循环会让一次提问产生多次模型调用）。
    all_calls: list[dict] = []

        # 读取内置题库的第一道合成题（只取 1 条，省额度）；题目形如 {id, text, label}，label 是期望标签。
    question = load_dataset(limit=1)[0]
        # 第一问不涉及工具，正常情况下模型直接回一个标签；turn 里包含最终响应、工具结果与调用统计。
    turn = ask(client, reference, question["text"])
    all_calls += turn["calls"]
        # 检查最终响应是否 status=completed 且有非空文本；若模型拒答/被截断，报出原因并以失败退出码返回。
    problem = response_problem(turn["response"])
    if problem:
        print(f"No usable answer to the labelled question: {problem}.", file=sys.stderr)
        return EXIT_FAILED
        # output_text 是模型回答原文；normalise_answer 会去空白、转小写并取第一段字母，所以 Setup. 与 **Setup** 都算 setup。
    raw = turn["response"].output_text
    label = normalise_answer(raw)
        # 打印题目、期望标签、模型原始回答（repr 让空白/换行可见）以及归一化后的判定结果；不在五个标签内则显示 invalid。
    print(f"\nQuestion {question['id']} (expected label: {question['label']}): {question['text']}")
    print(f"  The agent answered {printable(raw.strip())!r}, which counts as: {label if label in LABELS else 'invalid'}")

        # 第二问明确要求使用 lookup_lesson；ask 会在本地执行工具并把结果发回，因此可能消耗多次模型调用。
    turn = ask(client, reference, LOOKUP_QUESTION)
    all_calls += turn["calls"]
        # 同样先检查最终响应是否可用；工具调用过程中的中间响应没有文本，但这里取的是循环结束后的最终响应。
    problem = response_problem(turn["response"])
    if problem:
        print(f"No usable answer to the tool question: {problem}.", file=sys.stderr)
        return EXIT_FAILED
        # 先打印问题，便于把下面的工具调用记录和最终回答对上号。
    print(f"\nQuestion: {LOOKUP_QUESTION}")
        # tool_results 为空说明模型没调用工具，直接如实提示“这次回答没有用工具”，不替它补调用。
    if not turn["tool_results"]:
        print("  The agent did NOT call lookup_lesson, so this answer did not use the tool.")
        # 逐条打印本地实际执行过的工具调用：工具名（截断 40 字符）、参数字符串（repr，截断 80 字符）和结果字典。
    for name, arguments, result in turn["tool_results"]:
        print(f"  Tool call: {printable(name, 40)}({printable(arguments, 80)!r}) -> {result}")
        # answer_uses_result 检查最终回答是否包含工具返回的课程路径（大小写不敏感）；只看路径不看标题，避免标题单词碰巧出现造成误判。
    answer = turn["response"].output_text
    uses_path = any(answer_uses_result(answer, result) for _, _, result in turn["tool_results"])
    print(f"  The agent answered: {printable(answer.strip())}")
    print(f"  The answer contains the lesson path the tool returned: {'yes' if uses_path else 'no'}")

        # 汇总两次提问的全部模型调用：次数、平均延迟与 token 总量；服务未上报 token 时如实显示未报。
    print(f"\nUsage: {format_summary(summarise_calls(all_calls))}")
    return EXIT_OK


# 主流程：创建一次性提示代理 → 读回存储的定义 → 用它问两道题 → 无论成败都在 finally 中删除代理。
# 返回值：0 成功；1 任一步失败或清理失败（2 仅由环境/依赖检查在更早处触发）。
# 为什么用唯一名字：同名代理会有多个版本且可能与别的运行冲突；唯一名字并加 ai4beg-disposable- 前缀，便于识别和手动清理。
def main() -> int:
    # 打印实验边界；检查 Python 版本；两项环境变量都没有默认值，缺失时直接以退出码 2 结束。
    print(BANNER)
    require_supported_python()
    endpoint = require_env(ENDPOINT_VARIABLE)
    deployment = require_env(DEPLOYMENT_VARIABLE)
    # 生成本次专用代理名；created 标记“服务端可能已存在此代理”，供 finally 判断是否需要尝试删除。
    agent_name = new_agent_name()
    exit_code, created, failure = EXIT_OK, False, None

    # 建立登录凭证与项目客户端；两者都支持 with，结束时自动释放网络连接。整个代理生命周期都在这个块内。
    with (
        DefaultAzureCredential() as credential,
        AIProjectClient(endpoint=endpoint, credential=credential) as project,
    ):
        # 用 try/finally 包住全部云端操作：即使创建后的某一步抛异常，也会走到 finally 尝试清理。
        try:
            # 在服务端创建提示代理的一个新版本：把部署名、评分指令和一个只读函数工具声明一起存进项目。
            # 这是服务端写操作，会产生一个持久对象；成功后立刻把 created 置为 True，因为此时删除是必要的。
            version = project.agents.create_version(
                agent_name=agent_name,
                definition=build_agent_definition(deployment),
                description="Disposable agent from the AI for Beginners hosted Foundry extra. Safe to delete.",
            )
            # 从创建结果中取出服务端分配的版本号，后面引用与查询都要用它。
            created = True
            print(f"Created agent '{agent_name}', version {version.version}.")

            # 只读读回刚刚保存的版本，检查服务端实际记录的定义；describe_model 会把模型字段解释成“部署”或“连接引用”。
            stored = project.agents.get_version(agent_name=agent_name, agent_version=version.version)
            print(f"The stored definition {describe_model(getattr(stored.definition, 'model', None))}.")

            # 取一个指向项目 /openai/v1 路由的客户端，并用 agent_reference 把名字和版本固定住，避免误用其它版本。
            with project.get_openai_client() as client:
                exit_code = run_questions(client, agent_reference(agent_name, version.version))
        # 工具循环超限：单独捕获，打印简短原因即可（不是 HTTP 错误，不需要 explain_failure 的排查提示）。
        except ToolLoopError as error:
            failure = error
            print(error, file=sys.stderr)
            exit_code = EXIT_FAILED
        # 其它任何异常（认证、HTTP 错误、网络等）统一由 explain_failure 转成不泄露凭证/端点的简短说明。
        except Exception as error:
            failure = error
            print(explain_failure(error, deployment), file=sys.stderr)
            exit_code = EXIT_FAILED
        # 清理阶段：要么已经创建成功，要么创建请求可能已部分生效（agent_may_exist 根据异常判断）；两种情况下都尝试删除。
        # max(exit_code, delete_code) 保证前面的失败不会被一次成功的清理覆盖成 0；清理失败则把退出码提升为 1。
        finally:
            if created or agent_may_exist(failure):
                exit_code = max(exit_code, delete_agent(project, agent_name))
    return exit_code


# 脚本入口：直接运行时执行 main，并把返回的退出码交给 SystemExit（0/1/2 会变成进程退出状态）。
if __name__ == "__main__":
    raise SystemExit(main())

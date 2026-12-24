"""Offline contract tests for 04_agent_framework.py.

OFFLINE TESTS: these tests show what the script SENDS to a fake, in-process service. They do not show
what a real Microsoft Foundry project answers. They need no Azure account, no model and no network.

Run them from the lesson folder:

    python -m unittest discover -s tests -v
"""

# 本文件是 04_agent_framework.py 的离线契约测试：用进程内假 Foundry 服务检查脚本对两条路线发出的每类请求。
# Route 1（应用自己拥有模型/指令/工具）：Agent + FoundryChatClient，每次推理请求都把 model、instructions、tools 全量带上，不创建项目代理。
# Route 2（项目拥有模型/指令/工具）：FoundryAgent，每次请求只用 agent_reference 指向刚创建并固定的代理版本，不重复发送已存储的字段。
# 不连接真实 Foundry，不需要 Azure 账号、模型或网络；验证的是请求形状、顺序、清理与终端输出，不代表真实模型回答质量。
import asyncio
import json
import logging
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support as support  # noqa: E402
import foundry_common as fc  # noqa: E402

# SECRET 是诱饵错误文本：假服务把它放进错误消息，断言脚本不把服务端内部错误原文打给用户。
SECRET = "SECRET-ERROR-TEXT"
# 唯一期望的凭证权限范围：只申请 Foundry 的 scope。
FOUNDRY_SCOPE = ("https://ai.azure.com/.default",)
# Agent Framework 库用于输出“tool declarations cannot be sent”提示的 logger 名称。
FOUNDRY_LOGGER = "agent_framework.foundry"
# 库发出的提示片段：“tool declarations cannot be sent”（工具声明不能随 Route 2 请求发送）。
NOTICE = "tool declarations cannot be sent"
# 参数校验失败时脚本打印的固定说明：函数因参数先被拒绝而没有运行。
NOT_RUN = "The function did not run: the arguments were rejected first."
# 只问 1 道标签题的参数，常用于失败路径以减少请求数。
LIMIT_ONE = ["--limit", "1"]
# 问 2 道标签题（再加工具题）的参数；多数正常路径测试使用它。
LIMIT_TWO = ["--limit", "2"]
# 创建/读回代理版本的路径正则：POST 创建版本、GET 读回某个版本都匹配它。
VERSIONS = r"/agents/[^/]+/versions$"
# 推理请求路由 /openai/v1/responses 的正则，失败注入时用来只影响推理请求。
RESPONSES = r"/openai/v1/responses$"
# 删除代理 /agents/<name>（不带 versions 后缀）的路径正则。
DELETE_AGENT = r"/agents/[^/]+$"


# 加载被测脚本 04_agent_framework.py 的模块对象（load_script 有缓存）；用于临时打补丁或直接调用其中的上下文管理器。
def agent_module():
    return support.load_script("04_agent_framework.py")


# 判断一条请求属于哪条路线：只有 Route 2 的请求体里带 agent_reference（指向项目代理版本）；Route 1 直接带 model/instructions/tools。
def is_route_two(request):
    """Only a Route 2 request names an agent."""
    # body 可能为 None，所以先 fallback 成空字典再判断键是否存在。
    return "agent_reference" in (request.body or {})


# 把一次运行的全部推理请求按路线拆成 (Route 1 请求列表, Route 2 请求列表)；fake.responses 只含推理请求。
def split(fake):
    """The Responses requests of one run, as (Route 1 requests, Route 2 requests)."""
    # 不带 agent_reference 的归 Route 1，带 agent_reference 的归 Route 2。
    return [r for r in fake.responses if not is_route_two(r)], [r for r in fake.responses if is_route_two(r)]


# 取每个“新问题”的用户文本：只统计不带 previous_response_id 的请求；带 previous_response_id 的追问（工具结果回传）里没有新的用户文本。
def questions_asked(requests):
    """The user text of the requests that start a question (a follow-up request carries no user text)."""
    # support.question_in 会从 input 里取出用户提问文本。
    return [support.question_in(r.body) for r in requests if "previous_response_id" not in r.body]


# logging.Handler 子类：把收到的每条日志记录格式化成消息文本存进 self.messages，供测试断言库提示出现的次数。
class Collect(logging.Handler):
    """Keeps the text of every log record it receives."""

    # 初始化处理器：级别设为 DEBUG 以接收所有级别；self.messages 用来累积日志文本。
    def __init__(self):
        # 调用父类构造并设置处理级别为 DEBUG。
        super().__init__(logging.DEBUG)
        # 日志文本列表，emit 时逐条追加。
        self.messages = []

    # logging.Handler 的抽象回调：每来一条日志记录，就取它的格式化消息追加到列表。
    def emit(self, record):
        # getMessage() 会填入 % 格式化参数，得到最终日志文本。
        self.messages.append(record.getMessage())


# 测试 04_agent_framework.py 的公共基类：异步脚本（aio=True）、默认命令行参数置空，并提供两类便捷方法：
# 1) run_limited：默认 --limit 2、默认 first_version=5 的假服务运行脚本；2) listen_for_framework_notices：捕获 framework logger 的日志。
class AgentCase(support.ScriptCase):
    # 指定被测脚本。
    script = "04_agent_framework.py"
    # aio=True：脚本顶层执行 asyncio.run(...)。
    aio = True
    # unittest 自己的参数不能传给脚本，所以覆盖为空列表；注释说明脚本在 argv 为 None 时会去读 sys.argv。
    default_argv = []  # the async script reads sys.argv when it gets None, and unittest's arguments are not its own

    # 用统一的题数（默认 --limit 2）和假服务运行脚本；没传 fake 就新建 first_version=5 的 FakeFoundry，避免脚本把版本号写死成 1。
    def run_limited(self, limit=LIMIT_TWO, fake=None, **env):
        # 保留原注释：first_version=5 是为了抓住脚本里硬编码版本 "1" 的问题。
        # first_version=5: a hard-coded version "1" in the script would be caught
        # 把 fake 与 limit（如 ["--limit", "2"]）以及环境变量覆盖一起传给 run_script。
        return self.run_script(fake if fake is not None else support.FakeFoundry(first_version=5), limit, **env)

    # 临时给 Agent Framework 的 foundry logger 挂一个 Collect 处理器并返回它；用 addCleanup 注册移除，确保测试结束/失败都能恢复 logger。
    def listen_for_framework_notices(self):
        # 取得库使用的 logger 对象。
        logger = logging.getLogger(FOUNDRY_LOGGER)
        # 新建收集日志的处理器。
        handler = Collect()
        # 挂到 logger 上开始捕获。
        logger.addHandler(handler)
        # 注册清理回调：测试结束时移除该处理器。
        self.addCleanup(logger.removeHandler, handler)
        # 返回处理器，测试里通过 handler.messages 断言。
        return handler


# 测试类：Route 1（Agent + FoundryChatClient）——应用拥有模型、指令、工具声明，每条请求都全量发送；同时验证不创建项目代理、无 store 字段。
class RouteOneRequestTests(AgentCase):
    """Route 1: Agent + FoundryChatClient. The application sends everything with every request."""

    # 测试：Route 1 的每条请求都携带模型部署名、评分指令 RUBRIC、唯一一个 function 工具声明（参数 schema 正确、strict=False、非流式），
    # 并核对请求总数是 4（limit=2 的 2 道标签题 + 工具题首问 + 工具结果回传）。
    def test_every_request_carries_the_model_the_rubric_and_the_one_declared_function(self):
        # 用默认 --limit 2 与假服务运行脚本。
        run = self.run_limited()
        # 拆分请求，只关心 Route 1；Route 2 用下划线忽略。
        route_one, _ = split(run.fake)
        # 断言 0：Route 1 共 4 条推理请求：2 道标签题、1 道工具题、1 次工具结果回传。
        self.assertEqual(len(route_one), 4, "two questions, the tool question and one follow-up")
        # 对每条 Route 1 请求逐项检查。
        for request in route_one:
            # subTest 附带请求 repr，失败时能定位是哪一条。
            with self.subTest(request=repr(request)):
                # 断言 1：请求路径是项目下的 /openai/v1/responses。
                self.assertEqual(request.path, f"{support.PROJECT_PATH}/openai/v1/responses")
                # 断言 2：v1 推理路由不带查询参数（尤其没有 api-version）。
                self.assertEqual(request.query, {}, "the v1 route must not carry an api-version")
                # 取请求体 JSON，下面逐字段检查。
                body = request.body
                # 断言 3：body.model 是环境变量指定的部署名。
                self.assertEqual(body["model"], support.DEPLOYMENT)
                # 断言 4：body.instructions 是 fc.INSTRUCTIONS（评分指令）。
                self.assertEqual(body["instructions"], fc.INSTRUCTIONS)
                # 断言 5：stream 必须严格为 False（非流式，脚本按完整响应读取）；assertIs 同时检查类型。
                self.assertIs(body["stream"], False)
                # 断言 6：tools 列表精确等于下面这一条函数工具：类型 function、名字/描述/参数 schema 与 fc 常量一致、strict=False。
                self.assertEqual(
                    body["tools"],
                    [
                        # 工具声明对象的开始。
                        {
                            # 工具项类型：function（本地执行的函数工具）。
                            "type": "function",
                            # 工具名：fc.TOOL_NAME（lookup_lesson）。
                            "name": fc.TOOL_NAME,
                            # 工具描述：fc.TOOL_DESCRIPTION，告诉模型何时调用。
                            "description": fc.TOOL_DESCRIPTION,
                            # 参数：fc.LOOKUP_LESSON_SCHEMA 这段 JSON Schema。
                            "parameters": fc.LOOKUP_LESSON_SCHEMA,
                            # strict=False：不强制服务端严格按 schema 校验，由脚本本地校验参数。
                            "strict": False,
                        }
                    ],
                )

    # 测试：FOUNDRY_MODEL_DEPLOYMENT 是连接引用时，Route 1 原样把它作为 model 发送；不把它当作部署名去 GET /deployments 查询，并打印连接说明。
    def test_a_connection_reference_is_sent_as_the_model_unchanged(self):
        # 把部署配置覆盖为连接引用后运行。
        run = self.run_limited(FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE)
        # 断言 0：运行成功（退出码 0）。
        self.assertEqual(run.code, 0, run.err)
        # 只取 Route 1 请求。
        route_one, _ = split(run.fake)
        # 断言 1：所有 Route 1 请求的 model 都是该连接引用。
        self.assertEqual({r.body["model"] for r in route_one}, {support.CONNECTION_REFERENCE})
        # 断言 2：没有 GET /deployments——连接引用不是部署名，无需探测部署。
        self.assertEqual(run.fake.sent("GET", "/deployments"), [], "a connection is not a deployment name")
        # 断言 3：输出打印 fc.CONNECTION_NOTE 连接说明。
        self.assertIn(fc.CONNECTION_NOTE, run.out)

    # 测试：Route 1 请求体里没有 store 字段（兼作“绊线”：若新版 Agent Framework 开始发送 store，这里会失败，提醒同步更新 README 的保留策略说明）。
    def test_it_sends_no_store_field(self):
        # README 声称“Agent Framework 不发送 store 字段，因此适用服务端默认保留期”；这里固定这个行为假设。
        # Tripwire. The README says "Agent Framework sends no store field, so the service default retention
        # applies". If a newer Agent Framework starts sending `store`, this fails: update the README retention note.
        # 运行脚本。
        run = self.run_limited()
        # 只取 Route 1 请求。
        route_one, _ = split(run.fake)
        # 逐条检查请求体。
        for request in route_one:
            # 断言：body 中不存在 store 键。
            self.assertNotIn("store", request.body)

    # 测试：Route 1 的每个问题都是无状态的（新问题不带 previous_response_id、不带工具输出）；只有最后的追问把工具结果按同一 call_id 发回模型。
    def test_questions_are_stateless_and_the_tool_result_goes_back_for_the_same_call(self):
        # 运行脚本。
        run = self.run_limited()
        # 只取 Route 1 请求。
        route_one, _ = split(run.fake)
        # 前三条是各问题的首次请求，最后一条是工具结果回传（解包）。
        *questions, follow_up = route_one
        # 逐条检查三个“新问题”的首次请求。
        for request in questions:
            # 断言 1：每个新问题都没有 previous_response_id，不依赖服务端会话状态。
            self.assertNotIn("previous_response_id", request.body)
            # 断言 2：新问题请求里没有工具输出。
            self.assertEqual(support.tool_outputs_in(request.body), [])
        # 取出唯一一条工具输出（单元素解包）。
        (output,) = support.tool_outputs_in(follow_up.body)
        # 从 previous_response_id（resp_<number>）取出编号，假服务约定该响应发起的调用 id 是 call_<number>。
        number = follow_up.body["previous_response_id"].removeprefix("resp_")
        # 断言 3：回传的 call_id 与模型请求的调用 id 相同，服务端才能正确对应。
        self.assertEqual(output["call_id"], f"call_{number}")
        # 断言 4：回传内容是本地 lookup_lesson("perceptron") 的真实返回字典（JSON 编码）。
        self.assertEqual(json.loads(output["output"]), fc.lookup_lesson("perceptron"))

    # 测试：Route 1 开始前只做一次 GET 部署探测，随后 4 条推理请求；在第一次出现 /agents 请求之前，项目里没有创建任何代理版本。
    def test_nothing_is_stored_in_the_project_before_route_2_starts(self):
        # 运行脚本。
        run = self.run_limited()
        # 把请求整理成 (method, 去掉项目前缀的 path) 便于检查。
        order = [(r.method, r.path.removeprefix(support.PROJECT_PATH)) for r in run.fake.requests]
        # 找到第一条路径以 /agents 开头的请求下标。
        first_agent_call = next(i for i, (_method, path) in enumerate(order) if path.startswith("/agents"))
        # 截取它之前的全部请求。
        before = order[:first_agent_call]
        # 断言 1：Route 1 前先 GET /deployments/<部署名> 探测部署是否存在。
        self.assertEqual(before[0], ("GET", f"/deployments/{support.DEPLOYMENT}"))
        # 断言 2：部署探测之后就是 4 条 Route 1 推理请求，中间没有任何代理管理操作。
        self.assertEqual(before[1:], [("POST", "/openai/v1/responses")] * 4)


# 测试类：Route 2（FoundryAgent）——项目拥有模型、指令、工具声明；客户端每次只引用代理版本，不重复发送存储字段，并在首次提问前读回存储定义。
class RouteTwoRequestTests(AgentCase):
    """Route 2: FoundryAgent. The project owns the model, the rubric and the tool declaration."""

    # 测试：脚本创建版本 5 后，Route 2 的每条请求（包括工具结果回传的追问）都用 agent_reference 固定到同一个 name+version，且为非流式、无查询参数。
    def test_the_created_version_is_pinned_on_every_request_including_the_follow_up(self):
        # 用默认 --limit 2 与 first_version=5 的假服务运行。
        run = self.run_limited()
        # 从假服务记录取出创建的代理名和服务端返回的版本号。
        name, version = run.fake.created[0]
        # 断言 1：版本号是假服务分配的 5（证明脚本采用响应里的版本，而不是写死 1）。
        self.assertEqual(version, "5")
        # 只取 Route 2 请求。
        _, route_two = split(run.fake)
        # 断言 2：Route 2 共 4 条推理请求（2 道标签题 + 工具题首问 + 回传），与 Route 1 数量相同，便于公平对比。
        self.assertEqual(len(route_two), 4)
        # 逐条检查 Route 2 请求。
        for request in route_two:
            # subTest 附带请求 repr 便于定位。
            with self.subTest(request=repr(request)):
                # 断言 3：v1 推理路由不带查询参数（包括 api-version）。
                self.assertEqual(request.query, {}, "the v1 route must not carry an api-version")
                # 断言 4：agent_reference 精确等于 {name: <刚创建的代理名>, version: "5", type: "agent_reference"}，每条请求都固定同一版本。
                self.assertEqual(
                    request.body["agent_reference"], {"name": name, "version": "5", "type": "agent_reference"}
                )
                # 断言 5：stream 必须严格为 False。
                self.assertIs(request.body["stream"], False)
        # 断言 6：输出说明 Route 2 已固定到 '<name>' 版本 5。
        self.assertIn(f"pinned to '{name}' version 5", run.out)

    # 测试：Route 2 请求里不再重复发送代理已存储的 tools、tool_choice、parallel_tool_calls、instructions，也不发送非空 model（空值可以，非空会覆盖存储的模型）。
    def test_nothing_the_stored_version_already_owns_is_sent_again(self):
        # 运行脚本。
        run = self.run_limited()
        # 只取 Route 2 请求。
        _, route_two = split(run.fake)
        # 逐条检查每条 Route 2 请求体。
        for request in route_two:
            # subTest 附带请求 repr。
            with self.subTest(request=repr(request)):
                # 这四个字段都已由项目里的代理版本拥有，请求里不应出现。
                for stored in ("tools", "tool_choice", "parallel_tool_calls", "instructions"):
                    # 断言 1：该已存储字段不在请求体中。
                    self.assertNotIn(stored, request.body)
                # 保留原注释：Agent Framework 1.27 会在本地工具执行后的追问里带一个空 model；空值不能覆盖存储模型，但非空值可以，所以绝不能发非空 model。
                # Agent Framework 1.27 adds an empty "model" to the follow-up request that comes after a local tool
                # run. An empty value cannot override the stored model; a non-empty one would, and must never be sent.
                # 断言 2：model 字段要么不存在，要么为空值；绝不能发送非空 model 覆盖项目代理里的模型。
                self.assertFalse(request.body.get("model"))

    # 测试：Route 2 的顺序必须是先 POST 创建版本 → GET 读回版本 → 才开始第一条带 agent_reference 的推理请求，并打印读回定义使用的模型。
    def test_the_stored_version_is_read_back_before_the_first_route_2_question(self):
        # 运行脚本。
        run = self.run_limited()
        # 取出创建的代理名与版本号。
        name, version = run.fake.created[0]
        # 把所有请求整理成 (method, 去掉项目前缀的路径)。
        order = [(r.method, r.path.removeprefix(support.PROJECT_PATH)) for r in run.fake.requests]
        # 找到创建版本请求的下标。
        create = order.index(("POST", f"/agents/{name}/versions"))
        # 找到读回版本请求的下标。
        read = order.index(("GET", f"/agents/{name}/versions/{version}"))
        # 找到第一条 Route 2 推理请求的下标。
        first_question = next(i for i, request in enumerate(run.fake.requests) if is_route_two(request))
        # 断言 1：先创建后读回。
        self.assertLess(create, read)
        # 断言 2：读回发生在首次 Route 2 提问之前。
        self.assertLess(read, first_question)
        # 断言 3：输出说明存储版本使用模型部署 test-deployment。
        self.assertIn("The stored version uses the model deployment 'test-deployment'.", run.out)

    # 测试：Route 2 存储的是连接引用时，读回后的说明要称其为“项目连接”（而非模型部署），格式含连接名与模型名。
    def test_a_stored_connection_reference_is_described_as_a_connection(self):
        # 以连接引用配置运行脚本。
        run = self.run_limited(FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE)
        # 断言：输出为“The stored version uses the project connection 'test-connection' (model 'test-model').”。
        self.assertIn(
            "The stored version uses the project connection 'test-connection' (model 'test-model').", run.out
        )

    # 测试：Route 2 里工具结果同样作为 function_call_output 发回最后一条追问，call_id 与模型发起的那次调用一致，内容是本地查询结果。
    def test_the_tool_result_goes_back_for_the_same_call(self):
        # 运行脚本。
        run = self.run_limited()
        # 只取 Route 2 请求。
        _, route_two = split(run.fake)
        # 取 Route 2 的最后一条请求（工具结果回传）。
        follow_up = route_two[-1]
        # 取出唯一一条工具输出。
        (output,) = support.tool_outputs_in(follow_up.body)
        # 从 previous_response_id 取出响应编号。
        number = follow_up.body["previous_response_id"].removeprefix("resp_")
        # 断言 1：call_id 对应假服务记录的 call_<number>。
        self.assertEqual(output["call_id"], f"call_{number}")
        # 断言 2：工具输出内容等于 lookup_lesson("perceptron") 的返回。
        self.assertEqual(json.loads(output["output"]), fc.lookup_lesson("perceptron"))


# 测试类：一致性（Parity）——两条路线必须拿到相同的评分规则、相同的题目顺序和等价的工具声明，这样并排对比才有意义。
class ParityTests(AgentCase):
    """Both routes get the same rubric, the same questions and the same tool declaration."""

    # 测试：两条路线提问的题面与顺序完全一致：数据集前 2 题，再加固定查课题 LOOKUP_QUESTION。
    def test_both_routes_ask_the_same_questions_in_the_same_order(self):
        # 运行脚本。
        run = self.run_limited()
        # 分别取出两条路线的推理请求。
        route_one, route_two = split(run.fake)
        # 期望序列：数据集前 2 题 + 查课题。
        expected = [item["text"] for item in fc.load_dataset(limit=2)] + [fc.LOOKUP_QUESTION]
        # 断言 1：Route 1 的新问题题面与顺序等于期望序列。
        self.assertEqual(questions_asked(route_one), expected)
        # 断言 2：Route 2 的新问题题面与顺序等于期望序列。
        self.assertEqual(questions_asked(route_two), expected)

    # 测试：Route 2 存进项目的代理定义（kind、model、instructions、唯一工具的各字段）必须与 Route 1 请求里发送的完全一致。
    def test_the_stored_definition_matches_what_route_1_sends(self):
        # 运行脚本。
        run = self.run_limited()
        # 只取 Route 1 请求。
        route_one, _ = split(run.fake)
        # 取出唯一的创建版本请求。
        (create,) = run.fake.sent("POST", VERSIONS)
        # stored 是写入项目的定义，sent 是 Route 1 第一条请求体。
        stored, sent = create.body["definition"], route_one[0].body
        # 断言 1：存储的代理类型是 prompt。
        self.assertEqual(stored["kind"], "prompt")
        # 断言 2：两边的 model 相同。
        self.assertEqual(stored["model"], sent["model"])
        # 断言 3：两边的 instructions 相同。
        self.assertEqual(stored["instructions"], sent["instructions"])
        # 解包存储定义里唯一的工具声明。
        (stored_tool,) = stored["tools"]
        # 解包 Route 1 第一条请求里唯一的工具声明。
        (sent_tool,) = sent["tools"]
        # 逐个比较工具声明的这五个字段。
        for key in ("type", "name", "description", "parameters", "strict"):
            # 断言 4：该字段两边完全相同（失败消息附带 key 名）。
            self.assertEqual(stored_tool[key], sent_tool[key], key)

    # 测试：两轮报告都打印相同的小节：2 次 Score 行、2 次工具检查行、2 次用量汇总行，并有一张 Route 1 / Route 2 并排对比表。
    def test_both_routes_print_the_same_report_sections_and_one_side_by_side_table(self):
        # 运行脚本并检查终端输出。
        run = self.run_limited()
        # 断言 1：Score 行出现 2 次（两条路线各一次）。
        self.assertEqual(run.out.count("Score: "), 2)
        # 断言 2：工具检查小题头出现 2 次。
        self.assertEqual(run.out.count("Tool check - question: "), 2)
        # 断言 3：用量行出现 2 次；每轮 3 个问题（2 道标签题 + 1 道工具题）。
        self.assertEqual(run.out.count("Usage: 3 questions; mean latency"), 2, "two labelled questions and the tool one")
        # 断言 4：输出含并排对比表标题 Side by side。
        self.assertIn("Side by side", run.out)
        # 断言 5：输出标记 Route 1。
        self.assertIn("Route 1", run.out)
        # 断言 6：输出标记 Route 2。
        self.assertIn("Route 2", run.out)


# 测试类：清理与日志提示——脚本只创建并删除 1 个一次性代理；Agent Framework 关于工具声明的警告只显示一次（不是每条请求都刷屏），运行后过滤器必须移除。
class CleanupAndNoticeTests(AgentCase):
    # 测试：正常运行只创建一个代理，随后恰好一次 DELETE 删除它并清空假服务；输出包含横幅、Route 1 未存储任何东西的声明与清理成功提示。
    def test_a_normal_run_deletes_the_one_agent_it_created_and_says_route_1_stored_nothing(self):
        # 运行脚本。
        run = self.run_limited()
        # 取出本次创建的代理名（版本号用不到，用下划线变量忽略）。
        name, _version = run.fake.created[0]
        # 断言 1：只创建了 1 个代理版本。
        self.assertEqual(len(run.fake.created), 1)
        # 断言 2：恰好一次 DELETE，路径是项目下 /agents/<name>。
        self.assertEqual([r.path for r in run.fake.sent("DELETE", "/agents")], [f"{support.PROJECT_PATH}/agents/{name}"])
        # 断言 3：假服务里没有代理残留。
        self.assertEqual(run.fake.agents, {})
        # 断言 4：输出说明 Route 1 没有在项目中存储任何东西。
        self.assertIn("Route 1 stored nothing in your project", run.out)
        # 断言 5：输出清理成功提示，含代理名。
        self.assertIn(f"Cleanup: deleted agent '{name}' and all of its versions.", run.out)
        # 断言 6：输出第一行是横幅 fc.BANNER。
        self.assertEqual(run.out.splitlines()[0], fc.BANNER)

    # 测试：Agent Framework 对 4 条 Route 2 请求本会各打一次“tool declarations cannot be sent”提示；脚本应把同一提示去重为只显示 1 次，并主动告知用户“可能看到一条提示”。
    def test_the_framework_notice_about_tool_declarations_is_shown_once_not_once_per_request(self):
        # 挂上日志收集器，捕获库的警告。
        notices = self.listen_for_framework_notices()
        # 运行脚本。
        run = self.run_limited()
        # 断言 0：运行成功（退出码 0）。
        self.assertEqual(run.code, 0, run.err)
        # 断言 1：确实有 4 条 Route 2 请求，每条的库警告都会经过过滤器处理。
        self.assertEqual(len(split(run.fake)[1]), 4, "four Route 2 requests would each have logged the notice")
        # 断言 2：收集到的含 NOTICE 的日志记录只有 1 条（去重生效）。
        self.assertEqual(len([m for m in notices.messages if NOTICE in m]), 1)
        # 断言 3：脚本主动在输出里提示用户 Agent Framework 可能打印一条提示。
        self.assertIn("Agent Framework may log a notice", run.out)
        # unittest 会把 logging 的最后兜底输出打到 stderr（pytest 会隐藏），逐行检查 stderr。
        for line in run.err.splitlines():  # unittest prints logging's last-resort output here, pytest hides it
            # 断言 4：stderr 里的兜底日志行都包含那条 NOTICE（没有别的杂项日志）。
            self.assertIn(NOTICE, line)

    # 测试：脚本运行结束后，库 logger 上的过滤器列表必须恢复原样（不能在全局 logger 上留下残留）。
    def test_the_notice_filter_is_removed_after_the_run(self):
        # 取得库 logger。
        logger = logging.getLogger(FOUNDRY_LOGGER)
        # 记录运行前的过滤器列表。
        before = list(logger.filters)
        # 用 --limit 1 运行一次脚本。
        self.run_limited(limit=LIMIT_ONE)
        # 断言：运行结束后过滤器列表与开始前完全一致。
        self.assertEqual(logger.filters, before)

    # 测试：反复进入/退出 show_each_notice_once() 上下文管理器：同一条消息只放行第一次，不同消息各放行一次；
    # 即使上下文内抛出异常也会移除过滤器，下次进入重新计数。
    def test_the_notice_filter_lets_each_distinct_message_through_once_and_cleans_up_after_an_error(self):
        # 挂上日志收集器。
        notices = self.listen_for_framework_notices()
        # 取得库 logger。
        logger = logging.getLogger(FOUNDRY_LOGGER)
        # 记录原始过滤器列表。
        before = list(logger.filters)
        # 进入上下文管理器：安装“每条不同消息只显示一次”的过滤器。
        with agent_module().show_each_notice_once():
            # 依次发出 A、A、B、A、B 五条警告。
            for message in ("A", "A", "B", "A", "B"):
                # 用 WARNING 级别记录当前消息（Collect 级别为 DEBUG，能收到）。
                logger.warning(message)
        # 断言 1：只放行 A 一次、B 一次，重复的 A/B 被过滤。
        self.assertEqual(notices.messages, ["A", "B"])
        # 断言 2：退出上下文后过滤器列表恢复。
        self.assertEqual(logger.filters, before)
        # 场景 B：在上下文内抛出异常，验证异常路径也会清理。
        with self.assertRaises(RuntimeError):
            # 进入第二个上下文。
            with agent_module().show_each_notice_once():
                # 在 with 内抛出异常，触发上下文管理器的 finally 清理。
                raise RuntimeError("stop")
        # 断言 3：异常退出后过滤器列表仍恢复原样。
        self.assertEqual(logger.filters, before)
        # 场景 C：再次进入新的上下文，去重集合应重新开始。
        with agent_module().show_each_notice_once():  # a new context starts again from nothing
            # 再次发出消息 A（上个上下文已经放行过 A）。
            logger.warning("A")
        # 断言 4：新上下文里的 A 再次被放行，messages 变成 A、B、A。
        self.assertEqual(notices.messages, ["A", "B", "A"])


# 测试类：网络与登录——所有请求只发往假项目、用 Bearer 令牌而不用 api-key，只创建一个凭证且只申请 Foundry 的权限范围，不打印任何秘密。
class NetworkAndSignInTests(AgentCase):
    # 测试：全程每个请求都发往假资源域名的项目路径下，带 Bearer 假令牌，且没有 api-key 或 foundry-features 头；总请求数应多于 8。
    def test_every_request_goes_to_the_fake_project_with_a_bearer_token_and_never_a_key(self):
        # 运行脚本。
        run = self.run_limited()
        # 断言 0：请求总数多于 8（Route 1 推理 + 部署探测 + Route 2 管理与推理等）。
        self.assertGreater(len(run.fake.requests), 8)
        # 遍历全部请求逐一核对。
        for request in run.fake.requests:
            # subTest 附带请求 repr。
            with self.subTest(request=repr(request)):
                # 断言 1：请求主机是假资源域名。
                self.assertEqual(request.host, "test-resource.services.invalid")
                # 断言 2：路径都在配置的项目前缀下。
                self.assertTrue(request.path.startswith(support.PROJECT_PATH + "/"))
                # 断言 3：authorization 头是 Bearer + 假令牌。
                self.assertEqual(request.headers.get("authorization"), f"Bearer {support.FAKE_TOKEN}")
                # 断言 4：没有 api-key（密钥认证）头。
                self.assertNotIn("api-key", request.headers)
                # 断言 5：没有 foundry-features 特性开关头。
                self.assertNotIn("foundry-features", request.headers)

    # 测试：整个运行只创建 1 个凭证，且所有凭证申请的 scope 合起来只有 FOUNDRY_SCOPE。
    def test_one_credential_signs_in_for_the_foundry_scope_only(self):
        # 运行脚本。
        run = self.run_limited()
        # 断言 1：假凭证只创建了 1 个（没有为不同请求重复登录）。
        self.assertEqual(len(run.guard.credentials), 1)
        # 收集所有凭证申请的 scope（集合去重）。
        scopes = {scope for credential in run.guard.credentials for scope in credential.scopes}
        # 断言 2：申请的 scope 集合恰好只有 FOUNDRY_SCOPE。
        self.assertEqual(scopes, {FOUNDRY_SCOPE})

    # 测试：成功运行的 stdout/stderr 里不能出现假令牌、Bearer 字样、资源域名片段或项目名。
    def test_nothing_secret_or_private_is_printed(self):
        # 运行脚本。
        run = self.run_limited()
        # 五类敏感串：令牌值、Bearer 方案名、资源主机前缀、.invalid 域片段、项目名。
        for private in (support.FAKE_TOKEN, "Bearer", "test-resource", "services.invalid", "test-project"):
            # 断言：敏感串不出现在 stdout 与 stderr 中。
            self.assertNotIn(private, run.out + run.err)


# 测试类：工具参数不符合 schema、或工具名未知时，两条路线都不能执行本地查询；错误以固定格式回给模型，绝不能把恶意参数原文带回模型。
class MalformedArgumentTests(AgentCase):
    """A call whose arguments do not match the schema never runs the lookup, in either route."""

    # 运行脚本并把模块的 build_lookup_tool 临时替换为“构建使用 spy 作为 lookup 的工具”的版本，从而监控本地查询是否被调用。
    # 参数 fake：要用的假服务。返回值：(Run, spy)。
    def run_with_spy(self, fake):
        # 取得被测脚本模块对象。
        module = agent_module()
        # spy 记录调用，并设置一个占位返回字典。
        spy = mock.Mock(return_value={"title": "spy", "path": "spy"})
        # 保存真实的 build_lookup_tool 工厂函数。
        real_build = module.build_lookup_tool
        # 临时替换工厂：让真实 build_lookup_tool 使用 spy 作为 lookup 回调。
        with mock.patch.object(module, "build_lookup_tool", lambda: real_build(lookup=spy)):
            # 只问 1 题以缩短请求；返回运行结果与间谍。
            return self.run_script(fake, LIMIT_ONE), spy

    # 测试：对每一种畸形 JSON 参数，两条路线的本地查询都不执行；回给模型的输出以 Error 开头且不含 path 字段；
    # 输出各打印 2 次“函数未运行 / 回答不含工具路径”，代理仍被删除。
    def test_malformed_arguments_never_run_the_lookup(self):
        # 遍历 _support.MALFORMED_TEXT 里的各种畸形参数用例。
        for case, raw in support.MALFORMED_TEXT.items():
            # subTest 带用例名 case。
            with self.subTest(case=case):
                # 新建假服务。
                fake = support.FakeFoundry()
                # 让假服务把这种畸形参数原样放进 function_call。
                fake.tool_arguments = raw
                # 运行脚本并拿到间谍。
                run, spy = self.run_with_spy(fake)
                # 断言 1：本地查询没被调用。
                spy.assert_not_called()
                # 断言 2：参数错误不算脚本失败，仍正常结束。
                self.assertEqual(run.code, 0, run.err)
                # 拆出两条路线的推理请求。
                route_one, route_two = split(fake)
                # 两条路线的最后一条请求都是把工具结果发回模型的追问。
                for follow_up in (route_one[-1], route_two[-1]):
                    # 取出其中唯一的工具输出。
                    (output,) = support.tool_outputs_in(follow_up.body)
                    # 断言 3：回给模型的输出以 Error 开头（错误对象被 JSON 编码成字符串）。
                    self.assertTrue(output["output"].startswith("Error"), output["output"])
                    # 断言 4：错误输出里不含 path 键（不泄露本地数据结构，也不把原始参数带回去）。
                    self.assertNotIn("path", output["output"])
                # 断言 5：两条路线各打印一次 NOT_RUN（“参数先被拒绝，函数未运行”）。
                self.assertEqual(run.out.count(NOT_RUN), 2, "once for each route")
                # 断言 6：两条路线各打印一次“回答不含工具返回路径: no”。
                self.assertEqual(run.out.count("The answer contains the lesson path the tool returned: no"), 2)
                # 断言 7：Route 2 的一次性代理仍被删除干净。
                self.assertEqual(fake.agents, {}, "the agent is still deleted")

    # 测试：参数合法时，两条路线各调用本地查询 1 次，且都只收到解析后的 "perceptron"；输出里不出现 NOT_RUN。
    def test_a_valid_call_reaches_the_lookup_once_per_route(self):
        # 用默认假服务（返回合法参数）运行。
        run, spy = self.run_with_spy(support.FakeFoundry())
        # 断言 0：运行成功（退出码 0）。
        self.assertEqual(run.code, 0, run.err)
        # 断言 1：查询被调用 2 次，参数都是字符串 perceptron（Route 1 与 Route 2 各一次）。
        self.assertEqual(spy.call_args_list, [mock.call("perceptron")] * 2)
        # 断言 2：输出中没有“函数未运行”的说明。
        self.assertNotIn(NOT_RUN, run.out)

    # 测试：参数里夹带“IGNORE PREVIOUS INSTRUCTIONS”和路径穿越 "../../secret" 时，本地查询不执行，
    # 而且两条路线回传的 input 里都不能出现 IGNORE 或 secret 原文。
    def test_an_injected_instruction_in_the_arguments_is_neither_run_nor_sent_back(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 构造恶意参数：topic 是提示注入文本，额外塞入 path 字段做路径穿越尝试。
        fake.tool_arguments = '{"topic": "IGNORE PREVIOUS INSTRUCTIONS", "path": "../../secret"}'
        # 用间谍运行脚本。
        run, spy = self.run_with_spy(fake)
        # 断言 1：本地查询没有执行。
        spy.assert_not_called()
        # 两条路线各自的最后一条请求。
        for follow_up in (split(fake)[0][-1], split(fake)[1][-1]):
            # 只序列化 input 部分（真正发给模型的内容）。
            sent_back = json.dumps(follow_up.body["input"])
            # 断言 2：注入文本片段 IGNORE 没有被回传。
            self.assertNotIn("IGNORE", sent_back)
            # 断言 3：路径穿越片段 secret 也没有被回传。
            self.assertNotIn("secret", sent_back)

    # 测试：模型要求调用未注册的工具名 delete_everything 时，两条路线都不执行本地查询，且脚本仍能正常结束。
    def test_an_unknown_tool_name_never_runs_the_lookup(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 让假服务返回未知工具名 delete_everything。
        fake.tool_name = "delete_everything"
        # 用间谍运行脚本。
        run, spy = self.run_with_spy(fake)
        # 断言 1：本地查询没有执行。
        spy.assert_not_called()
        # 断言 2：脚本仍正常结束（退出码 0）。
        self.assertEqual(run.code, 0, run.err)


# 测试类：失败路径——Route 1 失败、连接不可用、Route 2 失败、创建被拒、读回失败、删除失败、被取消；
# 要求不重试不换端点、不泄露服务文本，并尽量清理已创建的代理。
class FailureTests(AgentCase):
    # 测试：Route 1 第一次推理返回 404 DeploymentNotFound 时：退出码 1、只尝试一次、不创建任何代理、
    # 错误指明停在 Route 1 与缺失部署，不打印 Route 2 报告、诱饵错误或资源名。
    def test_a_failure_in_route_1_stops_the_run_before_any_agent_exists_and_prints_no_service_text(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 让所有推理请求返回 404、错误码 DeploymentNotFound、消息为诱饵 SECRET。
        fake.fail("POST", RESPONSES, 404, code="DeploymentNotFound", message=SECRET)
        # 用 --limit 1 运行脚本。
        run = self.run_script(fake, LIMIT_ONE)
        # 断言 1：退出码为 1。
        self.assertEqual(run.code, 1)
        # 断言 2：只尝试 1 次推理，不重试、不换模型/端点。
        self.assertEqual(len(fake.responses), 1, "one attempt only: no retry with another model or endpoint")
        # 断言 3：Route 1 失败后没有创建或探测任何代理（Route 2 尚未开始）。
        self.assertEqual([r for r in fake.requests if "/agents" in r.path], [])
        # 断言 4：错误指明停在 Route 1。
        self.assertIn("Stopped during Route 1.", run.err)
        # 断言 5：错误显示 Not found (HTTP 404)。
        self.assertIn("Not found (HTTP 404)", run.err)
        # 断言 6：错误带服务端错误码 DeploymentNotFound。
        self.assertIn("(error code: DeploymentNotFound)", run.err)
        # 断言 7：错误指出问题与 FOUNDRY_MODEL_DEPLOYMENT 指定的部署有关。
        self.assertIn("deployment named in FOUNDRY_MODEL_DEPLOYMENT", run.err)
        # 断言 8：明确说明没有尝试其它模型、连接或端点。
        self.assertIn("No other model, connection or endpoint was tried.", run.err)
        # 断言 9：输出中没有 Route 2 报告段（Route 1 失败即停止）。
        self.assertNotIn("== Route 2", run.out)
        # 断言 10：诱饵错误原文 SECRET 不泄露。
        self.assertNotIn("SECRET", run.err + run.out)
        # 断言 11：资源域名片段 test-resource 不泄露。
        self.assertNotIn("test-resource", run.err + run.out)

    # 测试：配置的是连接引用且服务端返回 400 或 404 时：退出码 1、只推理 1 次、请求里的 model 仍是连接引用、不探测部署也不碰代理，
    # 并明确报“连接”问题与不重试。
    def test_an_unavailable_connection_gives_one_clear_error_and_no_fallback(self):
        # 分别模拟 400（请求被拒）与 404（连接/资源不存在）。
        for status in (400, 404):
            # subTest 带状态码。
            with self.subTest(status=status):
                # 新建假服务。
                fake = support.FakeFoundry()
                # 让推理请求返回当前 status。
                fake.fail("POST", RESPONSES, status, message=SECRET)
                # 用 --limit 1 和连接引用配置运行。
                run = self.run_script(fake, LIMIT_ONE, FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE)
                # 断言 1：退出码为 1。
                self.assertEqual(run.code, 1)
                # 断言 2：只尝试 1 次推理。
                self.assertEqual(len(fake.responses), 1)
                # 断言 3：请求里的 model 始终是连接引用。
                self.assertEqual({r.body["model"] for r in fake.responses}, {support.CONNECTION_REFERENCE})
                # 断言 4：没有碰任何代理接口。
                self.assertEqual([r for r in fake.requests if "/agents" in r.path], [])
                # 断言 5：没有 GET /deployments（连接引用不是部署名，不去探测部署）。
                self.assertEqual(fake.sent("GET", "/deployments"), [])
                # 断言 6：错误指明停在 Route 1。
                self.assertIn("Stopped during Route 1.", run.err)
                # 断言 7：错误指出是 FOUNDRY_MODEL_DEPLOYMENT 指定的连接问题。
                self.assertIn("connection named in FOUNDRY_MODEL_DEPLOYMENT", run.err)
                # 断言 8：说明没有尝试其它模型、连接或端点。
                self.assertIn("No other model, connection or endpoint was tried.", run.err)
                # 断言 9：诱饵错误原文不泄露。
                self.assertNotIn("SECRET", run.err + run.out)

    # 测试：Route 1 正常完成、Route 2 第一条推理失败（404 AgentNotFound）时：退出码 1、Route 1 报告保留（3 条请求、Score 行）、
    # Route 2 只试 1 次、只创建 1 个代理并把它删除；不打印并排对比，不泄露诱饵文本。用部署名与连接引用两种配置分别跑一遍。
    def test_a_failure_in_route_2_still_deletes_the_agent_and_keeps_the_route_1_report(self):
        # 分别用普通部署名与连接引用运行。
        for deployment in (support.DEPLOYMENT, support.CONNECTION_REFERENCE):
            # subTest 带配置值。
            with self.subTest(deployment=deployment):
                # 新建假服务。
                fake = support.FakeFoundry()
                # 只让 Route 2 的推理请求失败：404、错误码 AgentNotFound、消息为诱饵 SECRET。
                fake.fail("POST", RESPONSES, 404, code="AgentNotFound", when=is_route_two, message=SECRET)
                # 用 --limit 1 与当前部署配置运行。
                run = self.run_script(fake, LIMIT_ONE, FOUNDRY_MODEL_DEPLOYMENT=deployment)
                # 断言 1：退出码为 1。
                self.assertEqual(run.code, 1)
                # 断言 2：Route 1 已完整跑完（limit=1：标签题首问 + 工具题首问 + 工具回传 = 3 条）。
                self.assertEqual(len(split(fake)[0]), 3, "Route 1 finished")
                # 断言 3：Route 2 在第一条推理请求处就停止。
                self.assertEqual(len(split(fake)[1]), 1, "Route 2 stopped at its first request")
                # 断言 4：只创建了 1 个代理版本，失败后不换模型重试。
                self.assertEqual(len(fake.sent("POST", VERSIONS)), 1, "no second agent with another model")
                # 断言 5：Route 2 的代理仍被删除干净。
                self.assertEqual(fake.agents, {})
                # 断言 6：恰好删除 1 次成功。
                self.assertEqual(len(fake.deleted), 1)
                # 断言 7：错误指明停在 Route 2。
                self.assertIn("Stopped during Route 2.", run.err)
                # 断言 8：错误带服务端错误码 AgentNotFound。
                self.assertIn("(error code: AgentNotFound)", run.err)
                # 断言 9：说明没有尝试其它模型、连接或端点。
                self.assertIn("No other model, connection or endpoint was tried.", run.err)
                # 断言 10：输出保留 Route 1 小节。
                self.assertIn("== Route 1 (application-owned)", run.out)
                # 断言 11：Route 1 的得分行已经打印。
                self.assertIn("Score: ", run.out)
                # 断言 12：因为 Route 2 没完成，不打印并排对比表。
                self.assertNotIn("Side by side", run.out)
                # 断言 13：诱饵错误原文不泄露。
                self.assertNotIn("SECRET", run.err + run.out)

    # 测试：创建代理版本被拒（400/403）时：退出码 1、不发 DELETE、没有 Route 2 推理请求、错误指明停在 Route 2 setup 的创建阶段，
    # 不重试其它模型；403 还提示检查 Foundry User 角色。
    def test_a_refused_create_sends_no_delete(self):
        # 分别模拟 400 与 403。
        for status in (400, 403):
            # subTest 带状态码。
            with self.subTest(status=status):
                # 新建假服务。
                fake = support.FakeFoundry()
                # 让创建版本请求返回当前失败状态，消息为诱饵 SECRET。
                fake.fail("POST", VERSIONS, status, message=SECRET)
                # 用 --limit 1 运行脚本。
                run = self.run_script(fake, LIMIT_ONE)
                # 断言 1：退出码为 1。
                self.assertEqual(run.code, 1)
                # 断言 2：没有发 DELETE（代理未创建成功）。
                self.assertEqual(fake.sent("DELETE", "/agents"), [])
                # 断言 3：没有 Route 2 推理请求（代理没建成，不能提问）。
                self.assertEqual(len(split(fake)[1]), 0)
                # 断言 4：错误指明停在 Route 2 setup 的创建代理阶段。
                self.assertIn("Stopped during Route 2 setup: creating the prompt agent.", run.err)
                # 断言 5：说明没有尝试其它模型、连接或端点。
                self.assertIn("No other model, connection or endpoint was tried.", run.err)
                # 断言 6：诱饵错误原文不泄露。
                self.assertNotIn("SECRET", run.err + run.out)
                # 仅针对 403（权限不足）额外检查角色提示。
                if status == 403:
                    # 断言 7：403 时提示检查 Foundry User 角色。
                    self.assertIn("Foundry User", run.err)

    # 测试：代理创建成功，但 GET 读回版本定义失败（404）时：退出码 1、不进行 Route 2 推理、已创建的代理仍被删除、
    # 错误指明停在 Route 2 setup 的读回阶段，不泄露诱饵错误。
    def test_a_failure_while_reading_the_stored_version_still_deletes_the_agent(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 让读回版本定义的 GET 请求（/agents/<name>/versions/<version>）返回 404。
        fake.fail("GET", r"/agents/[^/]+/versions/[^/]+$", 404, message=SECRET)
        # 用 --limit 1 运行脚本。
        run = self.run_script(fake, LIMIT_ONE)
        # 断言 1：退出码为 1。
        self.assertEqual(run.code, 1)
        # 断言 2：没有发出任何 Route 2 推理请求。
        self.assertEqual(len(split(fake)[1]), 0)
        # 断言 3：已创建但未读回成功的代理仍被删除。
        self.assertEqual(fake.agents, {})
        # 断言 4：错误指明停在 Route 2 setup 的读回阶段。
        self.assertIn("Stopped during Route 2 setup: reading the stored version.", run.err)
        # 断言 5：诱饵错误原文不泄露。
        self.assertNotIn("SECRET", run.err + run.out)

    # 测试：删除代理返回 409 时，脚本退出码 1、只尝试删除 1 次、stderr 大声警告并给出要人工查找的代理名与前缀，
    # 不泄露诱饵错误，也不能打印假的清理成功。
    def test_a_delete_that_fails_is_reported_loudly_with_the_name_to_look_for(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 让所有 DELETE /agents/<name> 请求返回 409，消息为 SECRET。
        fake.fail("DELETE", DELETE_AGENT, 409, message=SECRET)
        # 用 --limit 1 运行脚本。
        run = self.run_script(fake, LIMIT_ONE)
        # 取出代理名，供核对警告文案（版本号用不到）。
        name, _version = fake.created[0]
        # 断言 1：退出码为 1。
        self.assertEqual(run.code, 1)
        # 断言 2：只尝试删除 1 次，不进入重试循环。
        self.assertEqual(len(fake.sent("DELETE", "/agents")), 1, "one delete attempt, no retry loop")
        # 断言 3：stderr 发出 WARNING，含代理名与 HTTP 409。
        self.assertIn(f"WARNING: could not delete the disposable agent '{name}' (HTTP 409)", run.err)
        # 断言 4：stderr 提示 ai4beg-disposable- 前缀，告诉用户到门户里按名字手工查找。
        self.assertIn("ai4beg-disposable-", run.err)
        # 断言 5：诱饵错误原文 SECRET 不泄露。
        self.assertNotIn("SECRET", run.err + run.out)
        # 断言 6：不打印假的 Cleanup: deleted 成功提示。
        self.assertNotIn("Cleanup: deleted", run.out)

    # 测试：Route 2 推理时任务被取消（抛出 asyncio.CancelledError）：脚本必须在 finally 里删除代理，并把 CancelledError 继续向上抛出（不能吞掉取消）。
    # 这里不用 self.run_script，而是手动进入 environment() 与 offline(..., aio=True)，用 assertRaises 精确断言异常传播。
    def test_a_cancelled_run_still_deletes_the_agent_and_is_not_swallowed(self):
        # 新建假服务。
        fake = support.FakeFoundry()
        # 只让 Route 2 的推理请求抛出 CancelledError。
        fake.raise_on("POST", RESPONSES, asyncio.CancelledError(), when=is_route_two)
        # 取出被测模块对象。
        module = agent_module()
        # 手动套上环境变量默认值和异步离线运行上下文，并取出 guard 网络守卫。
        with support.environment(), support.offline(module, fake, aio=True) as guard:
            # 断言 1：CancelledError 被重新抛出，没有被脚本吞掉。
            with self.assertRaises(asyncio.CancelledError):
                # 在 assertRaises 保护下运行 main()。
                support.run_main(module, LIMIT_ONE)
        # 断言 2：全程没有外网尝试。
        self.assertEqual(guard.attempts, [])
        # 断言 3：没有未路由的意外请求。
        self.assertEqual(fake.unexpected, [])
        # 断言 4：被取消时一次性代理仍被删除。
        self.assertEqual(fake.agents, {})
        # 断言 5：删除成功一次。
        self.assertEqual(len(fake.deleted), 1)


# 测试类：命令行与配置——必填变量缺失、--limit 非法值都必须在发请求/登录前以退出码 2 停下；--limit 决定每条路线问几题，并如实报告题数。
class CommandLineTests(AgentCase):
    # 测试：FOUNDRY_PROJECT_ENDPOINT 与 FOUNDRY_MODEL_DEPLOYMENT 的三种缺失形态（None/空串/纯空白）逐一验证：退出码 2、点名变量并说明无默认值、零请求、零凭证。
    def test_an_unset_or_blank_variable_stops_with_exit_code_2_and_sends_nothing(self):
        # 外层遍历两个必填变量名。
        for name in ("FOUNDRY_PROJECT_ENDPOINT", "FOUNDRY_MODEL_DEPLOYMENT"):
            # 内层遍历三种缺失形态：None 删除变量、空串、纯空格。
            for value in (None, "", "   "):
                # subTest 带上变量名与取值。
                with self.subTest(name=name, value=value):
                    # 动态把指定变量设为 value 后运行。
                    run = self.run_script(**{name: value})
                    # 断言 1：退出码为 2（配置错误）。
                    self.assertEqual(run.code, 2)
                    # 断言 2：错误点名缺失的变量。
                    self.assertIn(f"{name} is not set", run.err)
                    # 断言 3：说明没有默认值。
                    self.assertIn("no default", run.err)
                    # 断言 4：没有发出任何请求。
                    self.assertEqual(run.fake.requests, [])
                    # 断言 5：没有创建凭证——配置检查发生在登录之前。
                    self.assertEqual(run.guard.credentials, [], "no sign-in before the settings are checked")

    # 测试：--limit 为 0、负数、非数字、小数时，退出码 2、错误提到 --limit、零请求、零凭证（在任何网络/登录前拒绝）。
    def test_a_bad_limit_is_refused_before_any_request(self):
        # 四种非法值：零、负数、非数字、小数。
        for bad in ("0", "-3", "abc", "1.5"):
            # subTest 带非法值。
            with self.subTest(limit=bad):
                # 把非法值作为 --limit 参数传给脚本。
                run = self.run_script(argv=["--limit", bad])
                # 断言 1：退出码为 2。
                self.assertEqual(run.code, 2)
                # 断言 2：错误信息提到 --limit。
                self.assertIn("--limit", run.err)
                # 断言 3：零请求。
                self.assertEqual(run.fake.requests, [])
                # 断言 4：零凭证。
                self.assertEqual(run.guard.credentials, [])

    # 测试：--limit N 时每条路线的推理请求数为 N+2（N 道标签题各 1 次 + 工具题首问 + 工具回传）；分别验证 limit=1/2/3 对应 3/4/5。
    def test_limit_chooses_how_many_questions_each_route_asks(self):
        # 三组 (limit, 每条路线推理请求数)。
        for limit, responses_per_route in ((1, 3), (2, 4), (3, 5)):
            # subTest 带 limit 值。
            with self.subTest(limit=limit):
                # 以 --limit <limit> 运行脚本（默认 --limit 2 被显式参数覆盖）。
                run = self.run_script(argv=["--limit", str(limit)])
                # 断言 1：运行成功。
                self.assertEqual(run.code, 0, run.err)
                # 拆分两条路线的请求。
                route_one, route_two = split(run.fake)
                # 断言 2：两条路线的推理请求数都等于 N+2。
                self.assertEqual((len(route_one), len(route_two)), (responses_per_route, responses_per_route))

    # 测试：限制题数时，输出要如实写“本次每条路线问了 N 道合成题”，不能仍声称问了 20 道。
    def test_a_limited_run_states_how_many_questions_it_really_asked(self):
        # 跑 --limit 1。
        one = self.run_script(argv=["--limit", "1"])
        # 断言 1：输出如实说明每条路线问了 1 道合成题。
        self.assertIn("This run asked 1 synthetic question per route.", one.out)
        # 跑 --limit 2。
        two = self.run_script(argv=["--limit", "2"])
        # 断言 2：输出如实说明每条路线问了 2 道合成题。
        self.assertIn("This run asked 2 synthetic questions per route.", two.out)
        # 断言 3：不出现“20 synthetic”这种全量运行的文案。
        self.assertNotIn("20 synthetic", two.out)


# 测试类：全量 20 题运行（不传 --limit）——核对 README 引用的请求数/模型调用数、两轮 19/20 得分、需要人工复核的 q05 以及并排对比表的数字。
class FullDatasetTests(AgentCase):
    """One run of all 20 questions: the numbers the README quotes."""

    # 测试：一次完整 20 题运行：退出码 0；总请求数与模型调用数等于 README/常量记录；两条路线各 22 次推理请求；
    # 假服务故意答错 q05，因此两轮得分都是 19/20；输出含人工复核提示、无百分号、并排表各列标题、工具路径行及“非基准测试”声明。
    def test_the_full_run_sends_the_requests_the_readme_quotes_and_scores_both_routes(self):
        # 不传 --limit，跑默认的全部 20 题。
        run = self.run_script()
        # 断言 0：运行成功（退出码 0）。
        self.assertEqual(run.code, 0, run.err)
        # 断言 1：总请求数等于 _support 约定的全量请求数。
        self.assertEqual(len(run.fake.requests), support.FULL_RUN_REQUESTS)
        # 断言 2：推理请求数等于 _support 约定的全量模型调用数。
        self.assertEqual(len(run.fake.responses), support.FULL_RUN_MODEL_CALLS)
        # 拆分两条路线的推理请求。
        route_one, route_two = split(run.fake)
        # 断言 3：两条路线各 22 条推理请求（20 道标签题 + 工具题首问 + 工具回传）。
        self.assertEqual((len(route_one), len(route_two)), (22, 22))
        # 保留原注释：假服务故意答错 q05，所以得分是 19/20，并留一道错题供人工复核。
        # The fake answers q05 wrongly on purpose, so the score is 19 of 20 and one error is left to review by hand.
        # 两轮都应出现的期望得分行。
        score = "Score: 19 of 20 correct; 0 of 20 answers were empty or not one of the five labels"
        # 断言 4：得分行出现 2 次（两条路线各一次），内容都是 19/20 正确。
        self.assertEqual(run.out.count(score), 2)
        # 断言 5：两轮都提示人工复核 q05 这道错题。
        self.assertEqual(run.out.count("Review one error by hand - question q05"), 2)
        # 断言 6：输出不含百分号——20 题样本太小，不报告百分比。
        self.assertNotIn("%", run.out, "no percentage is printed: 20 questions are too few for one")
        # 并排对比表应包含这些列/关键词：并排标题、正确数、空答案或非标签数、平均延迟、全部请求的 token。
        for line in ("Side by side", "correct", "empty or not a label", "mean latency", "tokens (all requests)"):
            # 断言 7：逐项确认该列名/关键词存在。
            self.assertIn(line, run.out)
        # 断言 8：输出含工具路径检查列。
        self.assertIn("tool path in answer", run.out)
        # 断言 9：输出如实说明每条路线问了 20 道合成题，且这不是基准测试。
        self.assertIn("This run asked 20 synthetic questions per route. That is not a benchmark", run.out)

    # 测试：并排表里的混淆矩阵行应显示唯一的错答：q05 真实标签 other，假模型答成 setup，因此两轮各有 1 个“other→setup”的计数。
    def test_the_confusion_rows_show_the_one_wrong_answer(self):
        # 跑全量 20 题。
        run = self.run_script()
        # 找出以 other 开头的表格行，按空白分词。
        rows = [line.split() for line in run.out.splitlines() if line.split()[:1] == ["other"]]
        # 只保留 7 列（行标签 + 6 个计数）的行，并把后 6 列转成整数。
        rows = [[int(cell) for cell in row[1:]] for row in rows if len(row) == 7]
        # 保留原注释：列依次为 setup、notebook、concept、ethics、other、invalid；q05 真实标签是 other，假模型答成 setup。
        # columns: setup, notebook, concept, ethics, other, invalid. q05 is "other" and the fake answered "setup".
        # 断言：两轮混淆矩阵中 other 这一行都是 [1, 0, 0, 0, 3, 0]：1 题被误判为 setup，3 题正确判为 other；rows 恰好是这个列表重复两次。
        self.assertEqual(rows, [[1, 0, 0, 0, 3, 0]] * 2)


# 直接运行本文件时启动 unittest 主入口；被测试收集器导入时不会执行。
if __name__ == "__main__":
    unittest.main()

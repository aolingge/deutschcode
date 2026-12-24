"""Offline contract tests for 01_first_response.py.

OFFLINE TESTS: these tests show what the script SENDS to a fake, in-process service. They do not show
what a real Microsoft Foundry project answers. They need no Azure account, no model and no network.

Run them from the lesson folder:

    python -m unittest discover -s tests -v
"""

# 本文件是 01_first_response.py 的“离线契约测试”：用一个运行在进程内的假 Foundry 服务，检查脚本到底发出了什么请求、又打印了什么输出。
# 这些测试不连接真实 Microsoft Foundry，不需要 Azure 账号、模型或网络；它们验证脚本的行为约定，不评价真实模型的回答质量。
# 每个测试类都继承 support.ScriptCase；调用 self.run_script(...) 会自动加载脚本、套上假凭证/假传输/网络守卫运行 main()，
# 并自动断言“全程没有外网尝试、没有假服务不认识的路由”，最后返回 Run(退出码, 标准输出, 标准错误, fake, guard)。
# 运行方式：在实验目录执行 python -m unittest discover -s tests -v。
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support as support  # noqa: E402
import foundry_common as fc  # noqa: E402

# SECRET 是“诱饵”错误文本：测试故意让假服务把它放进错误响应，再断言它绝不出现在屏幕输出里，防止服务端内部细节泄露给用户。
SECRET = "SECRET-ERROR-TEXT"
# 脚本只应向 Foundry 申请这一个权限范围（scope）：https://ai.azure.com/.default；测试用它核对凭证申请的权限没有多要。
FOUNDRY_SCOPE = ("https://ai.azure.com/.default",)


# 测试类：检查“请求长什么样”——方法、路径、请求体、认证头、申请的权限，以及是否创建 Agent。
# 也就是脚本对外的“最小请求契约”：一次推理 POST + 至多一次只读部署查询，其它什么都不发。
class RequestShapeTests(support.ScriptCase):
    # 告诉 ScriptCase 基类：本类的每个测试都离线运行 01_first_response.py。
    script = "01_first_response.py"

    # 测试：一次成功运行只发一个推理 POST，路径是项目下的 /openai/v1/responses，并且不带 api-version 查询参数。
    # api-version 是旧版 Azure OpenAI 路径的习惯；v1 新路由不需要它，带上反而说明用错了接口。
    def test_one_inference_request_goes_to_the_project_v1_responses_route(self):
        # run_script() 离线执行脚本并返回本次运行的完整结果 Run；ScriptCase 已在内部检查过离线与路由合法性。
        run = self.run_script()
        # 断言 1：退出码为 0（成功）；第三个参数 run.err 会在失败时显示脚本的错误输出，便于排查。
        self.assertEqual(run.code, 0, run.err)
        # 断言 2：标准错误必须为空，成功路径不应打印任何警告或异常。
        self.assertEqual(run.err, "")
        # run.fake.responses 只包含发往推理路由的请求；用单元素解包 (request,) 同时断言“恰好只有一条”。
        (request,) = run.fake.responses
        # 断言 3：请求主机是测试用的假资源域名（.invalid 保留域），不是别的主机。
        self.assertEqual(request.host, "test-resource.services.invalid")
        # 断言 4：请求路径 = 项目路径 + /openai/v1/responses，路由完全正确。
        self.assertEqual(request.path, f"{support.PROJECT_PATH}/openai/v1/responses")
        # 断言 5：查询参数为空字典——v1 路由不能携带 api-version（失败消息也这样说明）。
        self.assertEqual(request.query, {}, "the v1 route must not carry an api-version")

    # 测试：推理请求体必须恰好只含两个字段——model（模型部署名）和 input（一条简短提示词），不多也不少。
    # 最小请求体便于初学者看懂“调用模型本质上就是：用哪个部署、输入什么文本”。
    def test_the_body_holds_the_deployment_and_one_short_prompt_and_nothing_else(self):
        # 再跑一次成功的离线运行。
        run = self.run_script()
        # 取出唯一的推理请求；单元素解包同样在断言“只有一条”。
        (request,) = run.fake.responses
        # 断言：请求体与 {model: DEPLOYMENT, input: FIRST_PROMPT} 完全相等，没有 temperature、max_tokens 等多余参数。
        self.assertEqual(request.body, {"model": support.DEPLOYMENT, "input": fc.FIRST_PROMPT})
        # 断言：提示词长度不超过 80 个字符，保持“第一次调用尽量简单、成本低”的教学设计。
        self.assertLessEqual(len(fc.FIRST_PROMPT), 80)

    # 测试：除了推理请求，整个运行过程中唯一会发出的其它请求就是一次“只读查询部署信息”的 GET，而且它必须排在推理请求之前。
    # 查询部署信息是为了在输出里打印服务端真实的 publisher/model/version 等字段，让用户确认自己配置的部署。
    def test_the_only_other_request_is_one_read_only_deployment_lookup_sent_first(self):
        # 跑一次成功运行。
        run = self.run_script()
        # 把每条请求整理成 (HTTP 方法, 去掉项目前缀后的路径) 元组，方便精确比较请求顺序。
        sent = [(r.method, r.path.removeprefix(support.PROJECT_PATH)) for r in run.fake.requests]
        # 断言：请求序列恰好是 [先 GET 查询部署，再 POST 调推理]；没有第三条请求。
        self.assertEqual(sent, [("GET", f"/deployments/{support.DEPLOYMENT}"), ("POST", "/openai/v1/responses")])
        # 断言：管理类查询（GET 部署）要携带 SDK 生成的 api-version 查询参数；而推理的 v1 路由则不需要。
        self.assertTrue(run.fake.requests[0].query.get("api-version"), "management calls carry the SDK's api-version")

    # 测试：所有请求（包括部署查询和推理）都只能用 Authorization: Bearer <令牌> 认证，绝不能出现 api-key 或 foundry-features 头。
    # 这验证脚本遵循“只用 Microsoft Entra 身份登录、不在请求里塞密钥或特性开关”的安全约定。
    def test_every_request_signs_in_with_a_bearer_token_and_never_a_key(self):
        # 跑一次成功运行，拿到全部请求记录。
        run = self.run_script()
        # 遍历本次运行的全部请求（部署查询 + 推理）。
        for request in run.fake.requests:
            # subTest 带上请求的 repr：哪条请求失败，就能看到是哪一条。
            with self.subTest(request=repr(request)):
                # 断言 1：authorization 头恰好是 Bearer + 假令牌，说明用的是访问令牌而不是别的凭据。
                self.assertEqual(request.headers.get("authorization"), f"Bearer {support.FAKE_TOKEN}")
                # 断言 2：请求头里不能有 api-key（密钥认证方式）。
                self.assertNotIn("api-key", request.headers)
                # 断言 3：也不能有 foundry-features 这类额外特性开关头。
                self.assertNotIn("foundry-features", request.headers)

    # 测试：脚本只会用 DefaultAzureCredential 申请一次访问令牌，并且申请的权限范围只有 Foundry 的 scope，不会多要。
    def test_the_token_is_asked_for_the_foundry_scope_only(self):
        # 跑一次成功运行，取回 guard 上登记的假凭证。
        run = self.run_script()
        # 断言 1：运行期间只创建了 1 个假凭证实例（说明没有重复登录、也没有换别的认证方式）。
        self.assertEqual(len(run.guard.credentials), 1)
        # 用集合推导式把每个凭证申请过的所有 scope 收集起来（去重）。
        scopes = {scope for credential in run.guard.credentials for scope in credential.scopes}
        # 断言 2：申请的 scope 集合恰好是 {FOUNDRY_SCOPE}，不多要其它服务的权限。
        self.assertEqual(scopes, {FOUNDRY_SCOPE})

    # 测试：首响应脚本是最小示例，只调用一次模型，不创建任何持久化的 Agent（那是后面实验的内容）。
    # 假服务会记录所有新建对象，这里断言没有 POST /agents、没有 DELETE /agents、created 列表为空。
    def test_no_agent_is_created(self):
        # 跑一次成功运行。
        run = self.run_script()
        # 断言 1：没有向 /agents 发过 POST（没有创建 Agent）。
        self.assertEqual(run.fake.sent("POST", "/agents"), [])
        # 断言 2：没有向 /agents 发过 DELETE（自然也没有可删除的 Agent）。
        self.assertEqual(run.fake.sent("DELETE", "/agents"), [])
        # 断言 3：假服务记录的新建对象列表为空。
        self.assertEqual(run.fake.created, [])


# 测试类：检查脚本打印到终端的输出——横幅、提示词、回答、模型名、耗时、token 用量，以及敏感信息是否被隐藏、异常响应是否被如实说明。
# 输出是初学者最先看到的内容，所以这里既验证“该出现的都在”，也验证“不该出现的不出现”。
class OutputTests(support.ScriptCase):
    # 指定被测脚本。
    script = "01_first_response.py"

    # 测试：成功运行应打印横幅、Prompt、Answer、Model、Latency、Tokens 六类信息；Token 用量取自假服务的 usage（20 输入、2 输出）。
    def test_prints_the_banner_the_prompt_the_answer_the_model_the_latency_and_the_tokens(self):
        # 跑一次成功运行。
        run = self.run_script()
        # 把标准输出按行拆开，逐行断言，避免依赖整段字符串的精确排版。
        lines = run.out.splitlines()
        # 断言 1：第一行是横幅 BANNER，提示这是“真实联网验证”的入口。
        self.assertEqual(lines[0], fc.BANNER)
        # 断言 2：包含 “Prompt:  ” 这一行（冒号后有两个空格，保持输出格式），内容为 FIRST_PROMPT。
        self.assertIn(f"Prompt:  {fc.FIRST_PROMPT}", lines)
        # 断言 3：至少有一行以 “Answer:  ” 开头（回答正文由模型生成，内容不固定，只检查前缀）。
        self.assertTrue(any(line.startswith("Answer:  ") for line in lines))
        # 断言 4：包含 “Model:   ” 行，值为测试用的部署名 DEPLOYMENT。
        self.assertIn(f"Model:   {support.DEPLOYMENT}", lines)
        # 断言 5：至少有一行以 “Latency: ” 开头（耗时数字每次不同，只检查前缀）。
        self.assertTrue(any(line.startswith("Latency: ") for line in lines))
        # 断言 6：Token 行精确显示 “20 in, 2 out”，即假服务 usage 里的输入 20、输出 2。
        self.assertIn("Tokens:  20 in, 2 out", lines)

    # 测试：打印 Prompt 之前，脚本应先打印从服务端“部署查询”得到的部署信息（发布者、模型、版本、部署类型、连接方式），
    # 以此证明查询确实生效。同时输出里不应出现 UNVERIFIED 字样——因为部署查询成功，这些信息是已验证的。
    def test_reports_what_the_project_says_the_deployment_is_before_the_prompt(self):
        # 跑一次成功运行。
        run = self.run_script()
        # 逐行检查部署查询返回的五个字段说明；这些值来自 FakeFoundry 的默认部署信息。
        for line in (
            "publisher:       test-publisher",
            "model:           test-model",
            "version:         test-version",
            "deployment type: Standard (capacity 10)",
            "connection:      none (a native deployment, not reached through a connection)",
        ):
            # 断言：五条信息都必须出现在标准输出里。
            self.assertIn(line, run.out)
        # 断言：publisher 信息出现的位置在 Prompt 之前，即“先报告部署信息，再展示对话”。
        self.assertLess(run.out.index("publisher:"), run.out.index("Prompt:"))
        # 断言：查询成功时不应出现 UNVERIFIED（未验证）警告。
        self.assertNotIn("UNVERIFIED", run.out)

    # 测试：输出里的 Model 行应以“服务端实际报告的模型”为准，而不是简单回显环境变量里的部署名。
    # 这里通过 response_hook 把假响应里的 model 改成 reported-by-the-service，再断言输出跟着变。
    def test_the_model_line_is_what_the_service_reports_not_the_variable(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # response_hook 在假服务构造响应后调用，可原地修改响应字典；这里把 model 字段改成服务端回报值。
        fake.response_hook = lambda response: response.update(model="reported-by-the-service")
        # 把定制过的假服务传给 run_script（第一个参数就是 fake）。
        run = self.run_script(fake)
        # 断言：Model 行显示服务端回报的 reported-by-the-service，而不是环境变量里的部署名。
        self.assertIn("Model:   reported-by-the-service", run.out)

    # 测试：屏幕输出（stdout + stderr 合并）不能泄露任何敏感或内部信息：访问令牌、Bearer 字样、资源主机名、项目名。
    def test_nothing_secret_or_private_is_printed(self):
        # 跑一次成功运行。
        run = self.run_script()
        # 把标准输出和标准错误合并成一段文本，统一检查敏感串。
        shown = run.out + run.err
        # 五个禁止出现的字符串：假令牌值、Bearer 认证方案名、资源主机前缀、.invalid 域名片段、项目名。
        for private in (support.FAKE_TOKEN, "Bearer", "test-resource", "services.invalid", "test-project"):
            # 断言：以上私密串一个都不能出现在用户看到的输出里。
            self.assertNotIn(private, shown)

    # 测试：如果模型回答里夹带终端控制字符（例如 ESC 变色、BEL 响铃），打印前必须被替换/净化，不能让终端被控制序列干扰。
    # 假服务被注入的回答含 ESC 与 BEL；期望输出里它们变成问号，其余可见字符保留。
    def test_control_characters_in_the_answer_are_neutralised(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # response_hook：把响应文本改成含 ESC（\x1b，终端转义序列开头）与 BEL（\x07，响铃）的危险字符串。
        fake.response_hook = lambda response: response["output"][0]["content"][0].update(text="hello\x1b[31m red\x07")
        # 用注入危险文本的假服务运行脚本。
        run = self.run_script(fake)
        # 断言 1：运行仍然成功（退出码 0）；净化是正常处理，不是报错。
        self.assertEqual(run.code, 0, run.err)
        # 断言 2：输出中的回答变成 hello?[31m red?，两个控制字符都被替换成问号（安全占位），可见字符保留。
        self.assertIn("Answer:  hello?[31m red?", run.out)
        # 断言 3：原始 ESC 字符绝不能出现在输出中。
        self.assertNotIn("\x1b", run.out)
        # 断言 4：原始 BEL 字符也绝不能出现在输出中。
        self.assertNotIn("\x07", run.out)

    # 测试：如果服务端响应里没有 usage 字段，脚本应如实打印 “not reported by the service”，不能自己编造 token 数字。
    # 这体现“不确定就明说”的诚实输出原则。
    def test_a_response_without_usage_says_so_instead_of_inventing_numbers(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # response_hook：用 pop("usage") 把假响应中的 token 用量字段移除，模拟服务未报告用量。
        fake.response_hook = lambda response: response.pop("usage")
        # 运行脚本。
        run = self.run_script(fake)
        # 断言 1：缺少 usage 不影响主流程，脚本仍正常完成（退出码 0）。
        self.assertEqual(run.code, 0, run.err)
        # 断言 2：Tokens 行显示 not reported by the service，而不是编造或猜一个数字。
        self.assertIn("Tokens:  not reported by the service", run.out)


# 测试类：当 FOUNDRY_MODEL_DEPLOYMENT 填的不是部署名，而是“连接引用”（形如 connection/...）时走的分支：
# 跳过部署查询、把连接引用直接作为请求里的 model，并在输出里打印 CONNECTION_NOTE 说明哪些信息未经验证。
# 连接不可用（400/404）时只报一次清晰的错误，不重试、不偷偷换成别的模型或端点。
class ConnectionReferenceTests(support.ScriptCase):
    # 指定被测脚本。
    script = "01_first_response.py"

    # 测试：使用连接引用时，不应发部署查询 GET /deployments；推理请求的 model 字段就是连接引用本身；输出包含连接说明 CONNECTION_NOTE。
    def test_a_connection_reference_skips_the_lookup_and_says_what_is_not_verified(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 用关键字参数 FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE 覆盖默认部署名，模拟用户填了连接引用。
        run = self.run_script(fake, FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE)
        # 断言 1：运行成功，退出码为 0。
        self.assertEqual(run.code, 0, run.err)
        # 断言 2：没有发过 GET /deployments... 查询（连接引用不是原生部署，无法按部署名查询）。
        self.assertEqual(fake.sent("GET", "/deployments"), [])
        # 取出唯一的推理请求（假服务只会收到这一条 responses 请求）。
        (request,) = fake.responses
        # 断言 3：请求体中的 model 字段就等于连接引用字符串。
        self.assertEqual(request.body["model"], support.CONNECTION_REFERENCE)
        # 断言 4：输出包含 CONNECTION_NOTE，明确告诉用户连接方式下哪些部署信息未经验证。
        self.assertIn(fc.CONNECTION_NOTE, run.out)

    # 测试：连接引用不可用时（HTTP 400 或 404），脚本必须以退出码 1 结束、只发 1 次请求（不重试、不换模型），并给出清晰指引。
    # 同时服务端原始错误文本 SECRET 不能被打印出来。
    def test_an_unavailable_connection_stops_with_one_clear_error_and_no_fallback(self):
        # 对 400（请求被拒）和 404（连接不存在）两种状态分别测试。
        for status in (400, 404):
            # subTest 带上 status，便于分辨是哪一种状态码出的问题。
            with self.subTest(status=status):
                # 新建假服务实例。
                fake = support.FakeFoundry()
                # 让假服务在推理路由上返回指定的 status，并带上诱饵错误文本 SECRET。
                fake.fail("POST", r"/openai/v1/responses$", status, message=SECRET)
                # 以连接引用方式运行脚本。
                run = self.run_script(fake, FOUNDRY_MODEL_DEPLOYMENT=support.CONNECTION_REFERENCE)
                # 断言 1：退出码为 1（运行失败），而不是 0。
                self.assertEqual(run.code, 1)
                # 断言 2：只发出 1 条推理请求——绝不能失败后自动换别的模型重试。
                self.assertEqual(len(fake.responses), 1, "the script must not retry with another model")
                # 断言 3：stderr 包含 HTTP 状态码，如 HTTP 404。
                self.assertIn(f"HTTP {status}", run.err)
                # 断言 4：stderr 指出问题出在 FOUNDRY_MODEL_DEPLOYMENT 里指定的连接。
                self.assertIn("connection named in FOUNDRY_MODEL_DEPLOYMENT", run.err)
                # 断言 5：stderr 明确说明“没有尝试其它模型、连接或端点”。
                self.assertIn("No other model, connection or endpoint was tried.", run.err)
                # 断言 6：诱饵 SECRET 不能出现在标准输出或错误中，服务端原始详情已脱敏。
                self.assertNotIn("SECRET", run.err + run.out)


# 测试类：配置缺失时必须“零副作用”地停下——不登录、不发请求、退出码 2，并明确点名缺失的环境变量。
class StopsBeforeAnyRequestTests(support.ScriptCase):
    # 指定被测脚本。
    script = "01_first_response.py"

    # 测试：两个必填环境变量（端点 FOUNDRY_PROJECT_ENDPOINT、部署名 FOUNDRY_MODEL_DEPLOYMENT）任意一个未设置、为空串或只有空格时，
    # 脚本必须以退出码 2 退出，stderr 点名该变量并说明“没有默认值”，且不能发出任何请求、不能创建凭证。
    def test_an_unset_or_blank_variable_stops_with_exit_code_2_and_sends_nothing(self):
        # 外层遍历两个必填变量名。
        for name in ("FOUNDRY_PROJECT_ENDPOINT", "FOUNDRY_MODEL_DEPLOYMENT"):
            # 内层遍历三种“缺失”形态：压根不存在（None 表示从环境里删除）、空字符串、纯空白字符串。
            for value in (None, "", "   "):
                # subTest 同时带上变量名和取值，失败时能一眼看出是哪种组合。
                with self.subTest(name=name, value=value):
                    # 用 **{name: value} 动态把某个变量设为指定值；值为 None 时测试工具会把该变量从环境中删除。
                    run = self.run_script(**{name: value})
                    # 断言 1：退出码为 2，约定表示“配置错误”，区别于运行失败的 1。
                    self.assertEqual(run.code, 2)
                    # 断言 2：错误信息点名缺失的变量，例如 FOUNDRY_PROJECT_ENDPOINT is not set。
                    self.assertIn(f"{name} is not set", run.err)
                    # 断言 3：错误信息包含 no default，提醒用户脚本不会替它猜一个默认值。
                    self.assertIn("no default", run.err)
                    # 断言 4：假服务没有收到任何请求（连部署查询都没发）。
                    self.assertEqual(run.fake.requests, [])
                    # 断言 5：没有创建任何凭证——配置校验发生在登录之前，避免无谓的认证调用。
                    self.assertEqual(run.guard.credentials, [], "no sign-in before the settings are checked")


# 测试类：模型请求或部署查询失败时的错误处理——提示要分类型（404 找不到部署、401/403 权限、400 请求被拒）、要可操作
# （例如提示检查 Foundry User 角色、运行 az login），并且不泄露敏感信息、不自动重试。
class FailureTests(support.ScriptCase):
    # 指定被测脚本。
    script = "01_first_response.py"

    # 辅助方法（不是测试）：让假服务在推理路由上返回指定状态码，跑一次脚本，并检查所有失败场景都应满足的公共契约。
    # 参数 status：要模拟的 HTTP 状态码；code：响应体 error.code 的值（默认 test_code）；返回值 Run 供具体测试继续检查提示文字。
    def run_failing(self, status, code="test_code"):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 注册失败剧本：POST /openai/v1/responses 返回 status、错误码 code，错误消息用诱饵 SECRET。
        fake.fail("POST", r"/openai/v1/responses$", status, code=code, message=SECRET)
        # 以这个假服务运行脚本。
        run = self.run_script(fake)
        # 断言 1：失败时退出码必须是 1（不同于配置错误的 2）。
        self.assertEqual(run.code, 1)
        # 断言 2：只尝试了 1 次推理，不重试、不换模型或端点。
        self.assertEqual(len(fake.responses), 1, "one attempt only: no retry with another model or endpoint")
        # 断言 3：没有创建任何 Agent（首响应脚本本来就不应碰 Agent）。
        self.assertEqual(run.fake.sent("POST", "/agents"), [])
        # 断言 4：错误信息要明确告诉用户“没有尝试其它模型、连接或端点”。
        self.assertIn("No other model, connection or endpoint was tried.", run.err)
        # 断言 5：服务端返回的原始错误文本 SECRET 绝不能打印，避免泄露内部详情。
        self.assertNotIn("SECRET", run.err + run.out, "the service's error text must never be printed")
        # 断言 6：资源域名前缀 test-resource 也不能出现在输出中。
        self.assertNotIn("test-resource", run.err + run.out)
        # 返回 Run，调用方继续断言具体错误分类的提示文案。
        return run

    # 测试：部署名不存在（404 + DeploymentNotFound）时，错误信息应显示 “Not found (HTTP 404)”、指出是 FOUNDRY_MODEL_DEPLOYMENT 指定的部署，
    # 并带上错误码。此时 stdout 里绝不能出现 Answer 行（失败不能伪装成回答）。
    def test_a_missing_deployment_is_explained_and_its_error_code_is_shown(self):
        # 调用辅助方法模拟 404，错误码为 DeploymentNotFound。
        run = self.run_failing(404, code="DeploymentNotFound")
        # 断言 1：错误标题为 Not found (HTTP 404)。
        self.assertIn("Not found (HTTP 404)", run.err)
        # 断言 2：指出问题出在 FOUNDRY_MODEL_DEPLOYMENT 里指定的部署名。
        self.assertIn("deployment named in FOUNDRY_MODEL_DEPLOYMENT", run.err)
        # 断言 3：显示服务端错误码 DeploymentNotFound，方便搜索或核对。
        self.assertIn("(error code: DeploymentNotFound)", run.err)
        # 断言 4：标准输出没有 Answer 行，避免把错误响应当成模型回答展示。
        self.assertNotIn("Answer:", run.out)

    # 测试：认证/权限失败（401 未登录或令牌无效、403 无权限）时，错误提示应点名需要检查的角色 Foundry User，并提示用 az login 重新登录。
    def test_a_permission_problem_names_the_role_to_check(self):
        # 分别模拟 401 与 403 两种权限相关状态。
        for status in (401, 403):
            # subTest 带状态码，区分两种失败。
            with self.subTest(status=status):
                # 调用辅助方法：假服务在推理时返回该状态码。
                run = self.run_failing(status)
                # 断言 1：提示检查 Foundry User 角色（Azure 上的 Foundry 用户角色）。
                self.assertIn("Foundry User", run.err)
                # 断言 2：提示运行 az login 重新登录（本地 Azure CLI 登录）。
                self.assertIn("az login", run.err)

    # 测试：请求被服务端拒绝（HTTP 400）时，错误信息应说明 “rejected the request (HTTP 400)”，并指出检查 FOUNDRY_MODEL_DEPLOYMENT 指定的部署。
    def test_a_rejected_request_is_explained(self):
        # 调用辅助方法模拟 HTTP 400。
        run = self.run_failing(400)
        # 断言 1：错误说明服务端拒绝了请求，并显示 HTTP 400。
        self.assertIn("rejected the request (HTTP 400)", run.err)
        # 断言 2：引导用户检查 FOUNDRY_MODEL_DEPLOYMENT 指定的部署（例如模型名或参数不匹配）。
        self.assertIn("deployment named in FOUNDRY_MODEL_DEPLOYMENT", run.err)

    # 测试：如果“部署信息查询”失败（403），脚本不应直接崩，而是继续把提示词发给同一个部署，并在输出里标记部署信息为 UNVERIFIED。
    # 同时提示没有尝试其它部署——体现“诊断信息查不到时核心推理照常进行，但如实告知哪些信息未核实”。
    def test_a_failed_deployment_lookup_is_unverified_and_the_prompt_still_goes_to_the_same_deployment(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 让查询部署的 GET /deployments/... 返回 403，并带诱饵错误文本 SECRET。
        fake.fail("GET", r"/deployments/", 403, message=SECRET)
        # 运行脚本；推理请求本身仍由假服务正常回应。
        run = self.run_script(fake)
        # 断言 1：整个运行仍然成功（退出码 0），没有因为查询失败而中止。
        self.assertEqual(run.code, 0, run.err)
        # 断言 2：输出包含 UNVERIFIED，明确标记部署信息未经服务端核实。
        self.assertIn("UNVERIFIED", run.out)
        # 断言 3：输出包含 HTTP 403，说明未验证的原因是查询被拒绝。
        self.assertIn("HTTP 403", run.out)
        # 断言 4：输出说明没有尝试其它部署，不会因为查不到信息而偷换部署。
        self.assertIn("no other deployment is tried", run.out)
        # 取出唯一的推理请求。
        (request,) = fake.responses
        # 断言 5：推理请求的 model 仍然是环境变量指定的那个 DEPLOYMENT。
        self.assertEqual(request.body["model"], support.DEPLOYMENT)
        # 断言 6：诱饵 SECRET 不能出现在输出或错误里。
        self.assertNotIn("SECRET", run.err + run.out)


# 测试类：HTTP 请求成功（200）不代表拿到了可用回答。响应状态为 incomplete、failed，或输出里没有文本时，都不能当成 Answer 输出。
# 这些场景都应退出码 1，在 stderr 说明 “No usable answer” 及具体原因，并继续脱敏服务端错误文本。
class UnusableResponseTests(support.ScriptCase):
    # 指定被测脚本。
    script = "01_first_response.py"

    # 测试：响应状态为 incomplete（例如触发 max_output_tokens 上限被截断）时，脚本应报 “No usable answer”、显示状态与截断原因，
    # 并且不在 stdout 打印 Answer。
    def test_an_incomplete_response_is_not_reported_as_an_answer(self):
        # 定义 response_hook 小函数：假服务生成默认响应后，把它标记为 incomplete，并写入截断原因 max_output_tokens。
        # 参数 response 是要被原地修改的响应字典（普通 Python dict）。
        def make_incomplete(response):
            # 把状态改成 incomplete（不完整）。
            response["status"] = "incomplete"
            # 写入不完整详情：原因是输出 token 达到上限。
            response["incomplete_details"] = {"reason": "max_output_tokens"}

        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 把上面的小函数挂到假服务的 response_hook 上，让每次推理响应都变成不完整状态。
        fake.response_hook = make_incomplete
        # 运行脚本。
        run = self.run_script(fake)
        # 断言 1：退出码为 1，不完整回答按失败处理。
        self.assertEqual(run.code, 1)
        # 断言 2：stderr 包含 No usable answer，明确告诉用户没有可用回答。
        self.assertIn("No usable answer", run.err)
        # 断言 3：stderr 显示响应状态 'incomplete'。
        self.assertIn("'incomplete'", run.err)
        # 断言 4：stderr 显示具体原因 max_output_tokens（输出 token 达上限被截断）。
        self.assertIn("max_output_tokens", run.err)
        # 断言 5：stdout 没有 Answer 行，不能把半截内容当成完整答案。
        self.assertNotIn("Answer:", run.out)

    # 测试：响应状态为 failed 且带 error 信息时，脚本应报告失败状态与错误码 server_error，但绝不能打印服务端的错误消息 SECRET。
    def test_a_failed_response_is_not_reported_as_an_answer(self):
        # 定义 response_hook 小函数：把响应改成 failed，并附带 error.code=server_error 与诱饵错误消息 SECRET，同时清空 output。
        def make_failed(response):
            # 把响应状态改成 failed。
            response["status"] = "failed"
            # 写入错误对象：错误码 server_error，错误消息是诱饵 SECRET（用来检查是否泄漏）。
            response["error"] = {"code": "server_error", "message": SECRET}
            # 清空 output，模拟失败响应没有内容。
            response["output"] = []

        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 挂上 response_hook。
        fake.response_hook = make_failed
        # 运行脚本。
        run = self.run_script(fake)
        # 断言 1：退出码为 1，失败响应按失败处理。
        self.assertEqual(run.code, 1)
        # 断言 2：stderr 显示状态 'failed'。
        self.assertIn("'failed'", run.err)
        # 断言 3：stderr 显示服务端错误码 server_error。
        self.assertIn("server_error", run.err)
        # 断言 4：诱饵错误消息 SECRET 绝不能出现在输出或错误里。
        self.assertNotIn("SECRET", run.err + run.out)

    # 测试：响应状态是 completed、也没有 error，但 output 为空（没有任何文本）时，仍不能当作有效回答；应报 “contains no text” 且退出码 1。
    def test_a_completed_response_without_text_is_not_reported_as_an_answer(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # response_hook：用 update(output=[]) 清空输出列表，模拟“状态成功但没有任何文本”的响应。
        fake.response_hook = lambda response: response.update(output=[])
        # 运行脚本。
        run = self.run_script(fake)
        # 断言 1：退出码为 1，空回答不算成功。
        self.assertEqual(run.code, 1)
        # 断言 2：stderr 说明响应里不含文本。
        self.assertIn("contains no text", run.err)
        # 断言 3：stdout 没有 Answer 行。
        self.assertNotIn("Answer:", run.out)


# 直接运行本文件时执行 unittest 主入口；作为测试模块被收集时不会走这里。
if __name__ == "__main__":
    unittest.main()

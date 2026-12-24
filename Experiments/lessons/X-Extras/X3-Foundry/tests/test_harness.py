"""Tests of the test harness itself: they prove that "offline" is real and not just an assumption.

OFFLINE TESTS: nothing here contacts a Microsoft Foundry project.
"""

# 本文件是“测试脚手架自己的测试”（元测试）：验证离线测试基础设施真的靠谱，而不只是口头假设。
# 它检查三块内容：NetworkGuard 网络守卫是否真的拦截并记录所有外联尝试；FakeFoundry 假服务是否按剧本返回或报错；
# offline()、load_script()、environment() 这些测试辅助工具替换后是否会在退出时恢复原状，避免测试之间互相污染。
# 这些测试同样完全离线，不会接触 Microsoft Foundry。
import json
import os
import socket
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support as support  # noqa: E402
import foundry_common as fc  # noqa: E402

# 拼出一个假的 Foundry 项目 URL：.invalid 是保留顶级域名，永远不会解析到真实主机；后面接上项目路径，模拟真实服务地址。
ROOT_URL = "https://test-resource.services.invalid" + support.PROJECT_PATH


# 测试类：验证 support.NetworkGuard（网络守卫）的三项承诺——拦截非回环访问、放行本机回环、退出后恢复原函数。
# 之所以先测守卫本身：后面所有测试都依赖“离线”这个前提，只有守卫可信，离线结论才可信。
class NetworkGuardTests(unittest.TestCase):
    # 测试：打开 guard 后，任何非回环（不是本机 127.0.0.1/localhost）的域名解析或 TCP 连接都必须抛出 OSError。
    # 覆盖四条可能的外联路径：getaddrinfo 解析域名、create_connection 建连、socket.connect、socket.connect_ex。
    # 最后检查 guard.attempts 是否按发生顺序记录了每次被拦截的目标主机——既拦截，又留下可审计的证据。
    def test_a_connection_to_any_non_loopback_host_is_refused_and_recorded(self):
        # 创建网络守卫对象；此时它还没生效，要进入下一行的 with guard.active() 才开始替换 socket 函数。
        guard = support.NetworkGuard()
        # 进入守卫上下文：内部把四个 socket 入口换成先检查再转发的包装函数，离开 with 时自动还原。
        with guard.active():
            # 路径 1：域名解析必须被拦住。assertRaises(OSError) 表示“这一行应该抛出 OSError”。
            with self.assertRaises(OSError):
                # 尝试解析一个非回环域名；守卫在真正查询 DNS 之前就会抛错，不会发生任何网络访问。
                socket.getaddrinfo("example.invalid", 443)
            # 路径 2：用便捷函数 create_connection 建立 TCP 连接，也必须被拦住。
            with self.assertRaises(OSError):
                # 即使只等 1 秒，也会被守卫立刻拒绝，不会真的去连接 example.invalid。
                socket.create_connection(("example.invalid", 443), timeout=1)
            # 路径 3 和 4：直接在原始 socket 对象上调用 connect 和 connect_ex，同样要经过守卫检查。
            with socket.socket() as sock:
                # connect 正常会抛异常，所以用 assertRaises(OSError) 检查它被守卫拒绝了。
                with self.assertRaises(OSError):
                    # 203.0.113.1 是文档专用的示例地址（TEST-NET-3），不会指向任何真实服务器；用 IP 直连绕过 DNS 也仍会被拦。
                    sock.connect(("203.0.113.1", 443))  # a documentation-only address
                # connect_ex 原本“出错返回错误码、不抛异常”，但守卫会在检查阶段直接抛 OSError，所以要单独验证。
                with self.assertRaises(OSError):
                    # 对同一个文档专用 IP 调用 connect_ex，同样应被拒绝。
                    sock.connect_ex(("203.0.113.1", 443))
        # 断言：四次外联尝试按发生顺序记录了目标主机名——两个 example.invalid 和两个 203.0.113.1，一个都不能漏。
        self.assertEqual(guard.attempts, ["example.invalid", "example.invalid", "203.0.113.1", "203.0.113.1"])

    # 测试：访问本机回环地址 127.0.0.1 必须放行。
    # 原因是 asyncio 的事件循环在 Windows 上会用本机回环 socket 与自身通信；如果连回环也拦，测试框架自己就跑不起来。
    def test_loopback_is_allowed_because_the_asyncio_event_loop_uses_it(self):
        # 创建守卫对象。
        guard = support.NetworkGuard()
        # 进入守卫上下文，在块内访问回环地址。
        with guard.active():
            # 解析 127.0.0.1 属于白名单（LOOPBACK），守卫放行，不抛异常。
            socket.getaddrinfo("127.0.0.1", 80)
        # 断言：attempts 为空列表，说明本机回环访问没有被误记为“外联尝试”。
        self.assertEqual(guard.attempts, [])

    # 测试：with 块结束后，被替换的 socket 函数必须还原，不能永久污染整个测试进程。
    def test_the_guard_is_removed_afterwards(self):
        # 先保存进入守卫前真实的 socket.getaddrinfo 函数对象，作为“原样”的参照。
        real = socket.getaddrinfo
        # 打开守卫但不需要取变量；只关心退出前后函数引用是否变化。
        with support.NetworkGuard().active():
            # 块内：getaddrinfo 已被替换成守卫的包装函数，所以不应再是原来那个对象（assertIsNot 比较对象身份）。
            self.assertIsNot(socket.getaddrinfo, real)
        # 块外：引用必须和原来完全一致（assertIs 比较身份），证明上下文管理器自动清理干净。
        self.assertIs(socket.getaddrinfo, real)


# 测试类：验证假 Foundry 服务 FakeFoundry 的行为。它用纯内存逻辑模拟 Azure 响应，是整套测试能离线运行的核心。
class FakeServiceTests(unittest.TestCase):
    # 测试：假服务收到没有注册路由的请求时，返回 599 状态码，并把该请求记入 unexpected 列表。
    # 599 是非标准状态码，一眼就能看出是测试桩返回的；unexpected 非空则说明脚本请求了未预期的地址，必须让测试失败。
    def test_a_request_with_no_route_is_answered_599_and_recorded_as_unexpected(self):
        # 创建一个全新的假服务实例，内部请求记录都是空的。
        fake = support.FakeFoundry()
        # 直接调用 handle() 模拟一次 GET 请求；_body 前导下划线表示测试不关心响应体，只取状态码。
        status, _body = fake.handle("GET", ROOT_URL + "/no-such-route", {}, b"")
        # 断言 1：未注册路由返回 599，提醒调用方“这个 URL 不在假服务预期范围内”。
        self.assertEqual(status, 599)
        # 断言 2：unexpected 列表恰好记录 1 条，说明未知请求会被记账，方便定位脚本发错的 URL。
        self.assertEqual(len(fake.unexpected), 1)

    # 测试：用 fail() 预先给某个路由安排失败响应，并且这个失败可以只对满足条件的请求生效。
    # 第一次请求没有 flag 字段，条件不满足，假服务正常返回 200；第二次请求带 flag=True，命中剧本，返回 404 与自定义错误码。
    # 这证明测试能精确控制“哪一次请求失败、失败长什么样”，用来验证脚本的重试、报错和清理路径。
    def test_scripted_failures_win_and_can_be_limited_to_some_requests(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # 注册一条失败规则：只匹配 POST 且路径以 /openai/v1/responses 结尾的请求；when 条件为 r.body 里有真值 flag。
        # 命中时返回 404、错误码 “x”、错误消息 “m”；不满足 when 的请求仍然走正常响应。
        fake.fail("POST", r"/openai/v1/responses$", 404, code="x", when=lambda r: r.body.get("flag"), message="m")
        # 准备第一次请求体：只有 input，没有 flag，所以不会命中上面的失败条件。
        body = json.dumps({"input": "hello"}).encode()
        # 发出第一次请求（不命中失败规则），只关心状态码。
        status, _ = fake.handle("POST", ROOT_URL + "/openai/v1/responses", {}, body)
        # 断言：没有 flag 的请求正常成功，说明失败规则不会“误伤”其它请求。
        self.assertEqual(status, 200)
        # 准备第二次请求体：多了一个 flag=True；注意要编码成 bytes 再传给 handle。
        flagged = json.dumps({"input": "hello", "flag": True}).encode()
        # 再次请求同一路由；这次满足 when 条件，应拿到剧本里写好的失败响应。
        status, payload = fake.handle("POST", ROOT_URL + "/openai/v1/responses", {}, flagged)
        # 断言：状态码 404 且响应体 error.code 为 “x”，两者都符合 fail() 里登记的剧本。
        self.assertEqual((status, json.loads(payload)["error"]["code"]), (404, "x"))

    # 测试：假服务对数据集里每道题都回答“标准标签”，只有一道题 q05 故意答错。
    # 这样脚本算分时应该得到“除 q05 外全对”的可预测结果；如果脚本把分数算错，这个测试能第一时间发现。
    def test_the_fake_answers_with_the_expected_label_except_for_the_deliberate_mistake(self):
        # 新建假服务实例。
        fake = support.FakeFoundry()
        # answers 字典：题目 id -> 假服务返回的答案文本。
        answers = {}
        # 遍历 foundry_common 提供的题目数据集，每道题有 id、text、label 等字段。
        for item in fc.load_dataset():
            # 按脚本调用模型时的格式，把题面包装成 {input: 题面} 并编码成 JSON 字节串。
            body = json.dumps({"input": item["text"]}).encode()
            # 把请求直接交给假服务；下划线开头的 _status 表示这里不检查状态码。
            _status, payload = fake.handle("POST", ROOT_URL + "/openai/v1/responses", {}, body)
            # 按 Responses API 的响应结构，从 output[0].content[0].text 里取出模型回答文本，按题目 id 存起来。
            answers[item["id"]] = json.loads(payload)["output"][0]["content"][0]["text"]
        # 集合推导式：找出假服务的回答与数据集标准标签 label 不一致的题目 id。
        wrong = {item["id"] for item in fc.load_dataset() if answers[item["id"]] != item["label"]}
        # 断言：答错的题目恰好只有 q05（假服务构造时默认的 wrong_ids 就是 (“q05”,)）。
        self.assertEqual(wrong, {"q05"})

    # 测试：假服务的假令牌、假端点必须一眼看出“不是真的”，避免被误当成生产配置，也避免测试让人误以为连了真服务。
    def test_the_fake_token_cannot_be_mistaken_for_a_secret(self):
        # 断言：FAKE_TOKEN 文本里包含 not-a-secret 字样，人工一眼就能识别这是测试用假令牌。
        self.assertIn("not-a-secret", support.FAKE_TOKEN)
        # 断言：把假端点 URL 按 “/” 切开取主机部分（[2]），它必须以 .invalid 结尾；这是保留域名，永远无法解析到真实服务器。
        self.assertTrue(support.ENDPOINT.split("/")[2].endswith(".invalid"), "a reserved host that never resolves")


# 测试类：验证测试辅助工具本身的行为——offline() 替换是否只发生在 with 块内、退出后类名与模块属性是否恢复、
# environment() 临时环境变量是否设置正确并在退出时还原。
# 这些是保证各测试彼此隔离、不会互相影响的关键机制。
class OfflineTests(unittest.TestCase):
    # 测试：offline() 只替换“网络传输层”，不会把客户端整个换成假类；退出 with 后模块里的两个引用必须恢复原样。
    def test_the_real_client_classes_are_used_and_the_module_names_are_restored(self):
        # 按文件名加载 01_first_response.py（文件名以数字开头，不能写普通 import），拿到已经执行过顶层代码的模块对象。
        module = support.load_script("01_first_response.py")
        # 保存替换前的两个原始类对象：DefaultAzureCredential（Azure 凭证）和 AIProjectClient（项目客户端）。
        original = (module.DefaultAzureCredential, module.AIProjectClient)
        # 进入离线运行上下文：临时用假凭证替换 DefaultAzureCredential，用“真实客户端 + 假传输”的子类替换 AIProjectClient，并启用网络守卫。
        with support.offline(module, support.FakeFoundry()):
            # 断言 1：替换后的 AIProjectClient 仍是原来真实客户端的子类——说明只换了底层传输，业务逻辑仍是真实 SDK 的。
            self.assertTrue(issubclass(module.AIProjectClient, original[1]), "only the transport is replaced")
            # 断言 2：DefaultAzureCredential 已被替换成假凭证类，不再是原来那个类。
            self.assertIsNot(module.DefaultAzureCredential, original[0])
        # 断言 3：退出 with 后，两个模块属性都恢复成原始类对象（元组比较逐个用 == 检查身份）。
        self.assertEqual((module.DefaultAzureCredential, module.AIProjectClient), original)

    # 测试：异步脚本（04_agent_framework.py）用 aio=True 时，offline() 会换成异步版的假凭证和异步客户端子类，退出后同样恢复。
    def test_the_async_variant_replaces_the_async_names(self):
        # 加载异步版入口脚本，得到模块对象。
        module = support.load_script("04_agent_framework.py")
        # 记录替换前的两个原始类，用于退出后对比恢复情况。
        original = (module.DefaultAzureCredential, module.AIProjectClient)
        # 进入异步离线上下文：aio=True 让 offline() 选择异步凭证与异步项目客户端；as guard 取出网络守卫对象。
        with support.offline(module, support.FakeFoundry(), aio=True) as guard:
            # 断言 1：异步客户端替换类仍然是真实异步客户端的子类，只替换传输层。
            self.assertTrue(issubclass(module.AIProjectClient, original[1]))
            # 断言 2：整个异步上下文期间没有任何外联尝试（attempts 为空），包括 asyncio 本机回环通信也能正常工作。
            self.assertEqual(guard.attempts, [])
        # 断言 3：退出 with 后模块里的同步/异步客户端名字都恢复为原始类对象。
        self.assertEqual((module.DefaultAzureCredential, module.AIProjectClient), original)

    # 测试：support.environment() 默认同时设置端点与部署名两个环境变量；传 None 表示临时删除某个变量；
    # 嵌套退出后要恢复外层设置，最外层退出后要恢复测试开始前的进程环境。
    def test_environment_sets_both_settings_and_none_removes_one(self):
        # 进入环境上下文：临时设置 FOUNDRY_PROJECT_ENDPOINT 和 FOUNDRY_MODEL_DEPLOYMENT 为测试默认值。
        with support.environment():
            # 断言 1：FOUNDRY_PROJECT_ENDPOINT 的值等于测试用的假端点 ENDPOINT。
            self.assertEqual(os.environ["FOUNDRY_PROJECT_ENDPOINT"], support.ENDPOINT)
            # 断言 2：FOUNDRY_MODEL_DEPLOYMENT 的值等于测试用的假部署名 DEPLOYMENT。
            self.assertEqual(os.environ["FOUNDRY_MODEL_DEPLOYMENT"], support.DEPLOYMENT)
            # 嵌套进入第二个环境上下文，并显式传 None：模拟“模型部署名未设置”的场景，此时该变量应被删除。
            with support.environment(FOUNDRY_MODEL_DEPLOYMENT=None):
                # 断言 3：嵌套块内 FOUNDRY_MODEL_DEPLOYMENT 不存在（即使原进程本来有也会被删掉）。
                self.assertNotIn("FOUNDRY_MODEL_DEPLOYMENT", os.environ)
            # 断言 4：退出嵌套块后，外层设置自动恢复，部署名又变回 DEPLOYMENT。
            self.assertEqual(os.environ["FOUNDRY_MODEL_DEPLOYMENT"], support.DEPLOYMENT)


# 直接运行本文件（python test_harness.py）时执行 unittest 主入口；被 pytest/unittest 发现时不会走这里。
if __name__ == "__main__":
    unittest.main()

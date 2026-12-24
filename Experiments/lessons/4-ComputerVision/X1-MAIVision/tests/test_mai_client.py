"""Offline contract tests. They talk to a local fake server, never to Foundry."""

# 离线契约测试：只和本地假服务器（FakeMAIServer）通信，绝不访问真正的 Foundry 云端服务；验证客户端按要求构造请求、处理错误、控制预算。运行方式：在 X1-MAIVision 目录执行 python -m unittest discover -s tests（或 python tests/test_mai_client.py）。
import io
# 标准库 io：BytesIO 把返回的 PNG 字节包装成文件对象，交给 PIL 检查图片格式。
import json
# 标准库 json：读取 Notebook 文件，取出其中的 cells。
import os
# 标准库 os：拼接路径、读写临时文件、备份/恢复当前目录与环境变量。
import sys
# 标准库 sys：修改模块搜索路径，让测试能导入上层的客户端和同目录的假服务器。
import unittest
# 标准库 unittest：Python 自带的单元测试框架，TestCase 里的 test_* 方法会被自动发现并运行。
from http.client import HTTPConnection
# http.client.HTTPConnection：直接发原始 HTTP 请求，用来检查假服务器返回的重定向响应头是否被安全编码（不经过 requests）。

# HERE：当前测试文件所在目录（tests 目录的绝对路径）。
HERE = os.path.dirname(os.path.abspath(__file__))
# 把 X1-MAIVision 目录（tests 的上一级）加入模块搜索路径，这样才能 import mai_image_client。
sys.path.insert(0, os.path.dirname(HERE))
# 把 tests 目录加入搜索路径，才能 import fake_mai_server。
sys.path.insert(0, HERE)

# 从 Pillow 导入 Image（放在路径设置之后导入，因此标注 noqa: E402 告诉 linter 这是有意为之）。
from PIL import Image  # noqa: E402

# 导入被测试的客户端模块，简称 mai；调用时用 mai.MAIConfigError 等。
import mai_image_client as mai  # noqa: E402
# 导入本地假服务器与它生成 PNG 的辅助函数。
from fake_mai_server import FakeMAIServer, make_png  # noqa: E402


# make_client(server, **kwargs)：用测试环境变量字典（不读真实环境变量）创建并返回一个指向假服务器的客户端。MAI_API_KEY 故意用假值 'not-a-real-key'，不会被发到真实网络；**kwargs 可继续传给 client_from_environment（如 limits=...）。
def make_client(server, **kwargs):
    # 构造环境变量字典：endpoint 指向假服务器的本地地址，部署名固定 'my-deployment'，API key 是一个明显的假值（第二行）。
    env = {"MAI_ENDPOINT": server.url, "MAI_IMAGE_DEPLOYMENT": "my-deployment",
           "MAI_API_KEY": "not-a-real-key"}
    # 用这个环境变量字典创建客户端并返回；**kwargs 透传（例如 limits、budget）。
    return mai.client_from_environment(env, **kwargs)


# GenerateTests：验证文本生成接口（generate → /mai/v1/images/generations）的请求格式、尺寸校验与边界。
class GenerateTests(unittest.TestCase):
    # 验证 generate 发出的 JSON 请求内容正确，并且返回值确实是一张 PNG：断言请求路径是 /mai/v1/images/generations、Content-Type 含 application/json、JSON 请求体恰好包含 model/prompt/width/height 四个字段且值正确、请求头带 api-key，以及返回字节能被 PIL 识别为 PNG。
    def test_json_request_and_png_result(self):
        # 启动假服务器（with 块结束时自动关闭）。
        with FakeMAIServer() as server:
            # 用假服务器创建客户端并生成一张 1024×768 的图（返回 PNG 字节）。
            png = make_client(server).generate("a red mug", 1024, 768)
            # 取出假服务器记录到的第一个请求。
            request = server.requests[0]
        # 断言请求路径是生成接口。
        self.assertEqual(request["path"], "/mai/v1/images/generations")
        # 断言 Content-Type 含 application/json。
        self.assertIn("application/json", request["headers"]["Content-Type"])
        # 断言 JSON 请求体字段与值完全符合约定（model 是部署名，prompt 是提示词，width/height 是尺寸）。
        self.assertEqual(request["json"], {"model": "my-deployment", "prompt": "a red mug",
                                           "width": 1024, "height": 768})
        # 断言请求头里带上了 api-key，值为测试环境变量里的假 key。
        self.assertEqual(request["headers"]["api-key"], "not-a-real-key")
        # 断言返回字节是一张合法的 PNG 图片（PIL 解析出的格式为 PNG）。
        self.assertEqual(Image.open(io.BytesIO(png)).format, "PNG")

    # 验证尺寸规则在发出任何网络请求之前就被检查：每边不能小于 768、总像素不能超过 1,048,576。断言四种非法尺寸都抛 MAIConfigError，并且假服务器没有收到任何请求、预算 used 仍为 0（说明校验发生在 spend/请求之前）。
    def test_size_rules_are_checked_before_any_request(self):
        with FakeMAIServer() as server:
            client = make_client(server)
            # 四组非法尺寸：宽 767（短边不足）、高 700（短边不足）、1100×1000=110 万像素（超总像素上限）、2048×2048（严重超限）。
            for width, height in [(767, 1024), (1024, 700), (1100, 1000), (2048, 2048)]:
                # 断言每次都以 MAIConfigError 拒绝。
                with self.assertRaises(mai.MAIConfigError):
                    client.generate("x", width, height)
            # 断言假服务器没有收到任何请求。
            self.assertEqual(server.requests, [])
            # 断言预算一次也没有被扣（used 仍为 0）。
            self.assertEqual(client.budget.used, 0)

    # 验证文档给出的边界尺寸必须被接受：768×768（最小合法）和 1024×1024（正好 1,048,576 像素，等于上限）；断言恰好发出 2 个请求。
    def test_documented_boundaries_are_accepted(self):
        with FakeMAIServer() as server:
            client = make_client(server)
            # 768×768：每边正好 768，应接受。
            client.generate("x", 768, 768)
            # 1024×1024：正好 1,048,576 像素，等于上限，应接受。
            client.generate("x", 1024, 1024)  # exactly 1,048,576 pixels
            # 断言两个请求都成功发出。
            self.assertEqual(len(server.requests), 2)

    # 验证 Limits 可以有意调大：如果确实需要更大图，可以在 Limits 与假服务器两处一起放开 max_pixels；断言 1536×1536（2,359,296 像素）成功，而 1600×1600 超过新上限仍被 MAIConfigError 拒绝。
    def test_larger_limit_can_be_chosen_on_purpose(self):
        # 自定义尺寸规则：总像素上限放宽到 2,359,296（=1536×1536）。
        big = mai.Limits(max_pixels=2_359_296)
        # 假服务器也按同样的上限校验（max_pixels=2,359,296）。
        with FakeMAIServer(max_pixels=2_359_296) as server:
            # 1536×1536 正好等于新上限，应成功。
            make_client(server, limits=big).generate("x", 1536, 1536)
            # 1600×1600=2,560,000 超过新上限，应被拒。
            with self.assertRaises(mai.MAIConfigError):
                make_client(server, limits=big).generate("x", 1600, 1600)

    # 验证空提示词（或只有空格）会被拒绝：generate('   ') 抛 MAIConfigError，且假服务器没有收到请求（提示词检查发生在发请求与扣预算之前）。
    def test_empty_prompt_is_rejected(self):
        with FakeMAIServer() as server:
            # 断言只有空格的提示词被拒绝。
            with self.assertRaises(mai.MAIConfigError):
                make_client(server).generate("   ")
            # 断言没有发出任何请求。
            self.assertEqual(server.requests, [])


# EditTests：验证参考图编辑接口（edit → /mai/v1/images/edits）的 multipart 表单格式、路径输入支持与参考图规则。
class EditTests(unittest.TestCase):
    # 验证 edit 用 multipart/form-data 发送多张参考图，字段名重复为 'image'：断言路径为 /mai/v1/images/edits、Content-Type 含 multipart/form-data、普通字段 model/prompt 正确、收到 2 张图且第一张的 MIME 类型为 image/png，返回的字节是合法 PNG。
    def test_multipart_request_with_repeated_image_field(self):
        # 启动假服务器。
        with FakeMAIServer() as server:
            # 传入两张内存 PNG 字节和一个编辑提示词，执行编辑。
            png = make_client(server).edit([make_png(), make_png()], "make it blue")
            request = server.requests[0]
        # 断言请求路径是编辑接口。
        self.assertEqual(request["path"], "/mai/v1/images/edits")
        # 断言请求以 multipart/form-data 发送（boundary 由 requests 自动生成）。
        self.assertIn("multipart/form-data", request["headers"]["Content-Type"])
        # 断言普通表单字段 model 的值是部署名。
        self.assertEqual(request["fields"]["model"], "my-deployment")
        # 断言普通表单字段 prompt 的值是编辑提示词。
        self.assertEqual(request["fields"]["prompt"], "make it blue")
        # 断言服务端收到 2 张图片（同名 'image' 字段出现两次）。
        self.assertEqual(len(request["images"]), 2)
        # 断言第一张图片的 MIME 类型是 image/png。
        self.assertEqual(request["images"][0][0], "image/png")
        # 断言返回的字节是合法 PNG。
        self.assertEqual(Image.open(io.BytesIO(png)).format, "PNG")

    # 验证 edit 也接受本地文件路径作为参考图：先把一张 PNG 写到 tests 目录下的临时文件，再用路径调用 edit；断言假服务器收到 1 张图；最后在 finally 里删除临时文件，保证测试不留下垃圾文件。
    def test_edit_accepts_a_path(self):
        # 临时 PNG 文件放在当前测试目录下（HERE）。
        path = os.path.join(HERE, "_tmp_edit_input.png")
        # 用二进制写模式打开临时文件。
        with open(path, "wb") as handle:
            # 写入 make_png() 生成的 PNG 字节。
            handle.write(make_png())
        # try/finally：无论断言是否失败都清理临时文件。
        try:
            # 在 with 块内启动假服务器。
            with FakeMAIServer() as server:
                # 用文件路径作为 images 参数调用 edit。
                make_client(server).edit(path, "make it blue")
                # 断言假服务器收到 1 张图片（路径被读成字节后上传）。
                self.assertEqual(len(server.requests[0]["images"]), 1)
        # finally：无论成功失败都删除临时文件。
        finally:
            # 删除临时文件。
            os.remove(path)

    # 验证参考图数量和格式规则：0 张、6 张（超过默认上限 5 张）、以及 GIF 字节（非 PNG/JPEG）都必须抛 MAIConfigError，并且假服务器没有收到任何请求（校验发生在发请求之前）。
    def test_image_count_and_type_rules(self):
        with FakeMAIServer() as server:
            client = make_client(server)
            # 传入空列表 → 应报错（至少要 1 张图）。
            with self.assertRaises(mai.MAIConfigError):
                client.edit([], "x")
            # 传入 6 张图 → 应报错（超过上限 5 张）。
            with self.assertRaises(mai.MAIConfigError):
                client.edit([make_png()] * 6, "x")
            # 传入 GIF 文件头字节 → 应报错（只接受 PNG/JPEG）。
            with self.assertRaises(mai.MAIConfigError):
                client.edit([b"GIF89a-not-allowed"], "x")
            # 断言这些非法调用没有发出任何请求。
            self.assertEqual(server.requests, [])


# ErrorTests：验证配置校验（环境变量、endpoint 格式、认证方式）以及服务端各类错误（内容过滤、限流、重定向、401、异常响应、连接失败）会被清楚地区分并报告。
class ErrorTests(unittest.TestCase):
    # 验证缺少必填环境变量时会点名缺失的变量：空环境字典应抛 MAIConfigError，异常消息里同时包含 MAI_ENDPOINT 和 MAI_IMAGE_DEPLOYMENT。
    def test_missing_environment_variables_are_named(self):
        # 用 assertRaises 捕获异常，并用 as caught 保存异常对象。
        with self.assertRaises(mai.MAIConfigError) as caught:
            # 传入空字典创建客户端。
            mai.client_from_environment({})
        # 断言错误消息里出现 MAI_ENDPOINT。
        self.assertIn("MAI_ENDPOINT", str(caught.exception))
        # 断言错误消息里出现 MAI_IMAGE_DEPLOYMENT。
        self.assertIn("MAI_IMAGE_DEPLOYMENT", str(caught.exception))

    # 验证部署名没有默认值：只给 MAI_ENDPOINT 和 MAI_API_KEY、不给 MAI_IMAGE_DEPLOYMENT 时必须抛 MAIConfigError，并在消息里点到 MAI_IMAGE_DEPLOYMENT。
    def test_deployment_name_has_no_default(self):
        # 捕获 MAIConfigError。
        with self.assertRaises(mai.MAIConfigError) as caught:
            # 只提供 endpoint 与 API key（缺少部署名）。
            mai.client_from_environment({"MAI_ENDPOINT": "https://x.services.ai.azure.com",
                                         "MAI_API_KEY": "k"})
        # 断言错误消息指出缺少 MAI_IMAGE_DEPLOYMENT。
        self.assertIn("MAI_IMAGE_DEPLOYMENT", str(caught.exception))

    # 验证 endpoint 必须是 https 且不能带路径：http:// 开头的地址以及带 /api/projects/p 路径的 https 地址都必须抛 MAIConfigError。
    def test_endpoint_must_be_https_and_have_no_path(self):
        # 公共的环境变量：部署名与 API key。
        base = {"MAI_IMAGE_DEPLOYMENT": "d", "MAI_API_KEY": "k"}
        # 两个非法 endpoint：非 https 的 http 地址；带路径的 https 地址。
        for bad in ("http://x.services.ai.azure.com",
                    "https://x.services.ai.azure.com/api/projects/p"):
            # 断言每一种都抛 MAIConfigError。
            with self.assertRaises(mai.MAIConfigError):
                # 把非法 endpoint 合并进环境字典后创建客户端。
                mai.client_from_environment({**base, "MAI_ENDPOINT": bad})

    # 验证没有设置 MAI_API_KEY 时改用 Microsoft Entra ID 认证：创建客户端时不会请求令牌，因此没有登录或网络调用；断言 client.auth_method 等于 'Microsoft Entra ID'。
    def test_entra_id_is_used_when_no_key_is_set(self):
        # No token is requested here, so no sign-in or network call happens.
        # 只提供 MAI_ENDPOINT 和 MAI_IMAGE_DEPLOYMENT，不提供 MAI_API_KEY。
        client = mai.client_from_environment({"MAI_ENDPOINT": "https://x.services.ai.azure.com",
                                              "MAI_IMAGE_DEPLOYMENT": "d"})
        # 断言认证方式标记为 Microsoft Entra ID。
        self.assertEqual(client.auth_method, "Microsoft Entra ID")

    # 验证内容过滤拦截会报成 MAIContentFilterError：假服务器返回 400 + content_filter，断言抛 MAIContentFilterError 且异常的 status 为 400。
    def test_content_filter_rejection(self):
        # 假服务器设为 'filter' 模式。
        with FakeMAIServer("filter") as server:
            # 断言抛出 MAIContentFilterError。
            with self.assertRaises(mai.MAIContentFilterError) as caught:
                # 发起生成请求，触发假服务器的 400 响应。
                make_client(server).generate("anything")
        # 断言异常对象保存的 status 是 400。
        self.assertEqual(caught.exception.status, 400)

    # 验证 429 限流会被报告且不会自动重试：假服务器返回 429 与 retry-after-ms: 6600，断言抛 MAIRateLimitError、假服务器只收到 1 个请求（说明客户端没有重试）、异常 status 为 429、消息里包含四舍五入后的等待提示 '7 seconds'。
    def test_rate_limit_is_reported_and_not_retried(self):
        # 假服务器设为 'ratelimit' 模式。
        with FakeMAIServer("ratelimit") as server:
            # 捕获 MAIRateLimitError。
            with self.assertRaises(mai.MAIRateLimitError) as caught:
                # 发起生成请求。
                make_client(server).generate("anything")
            # 断言只收到了 1 个请求：客户端没有自动重试。
            self.assertEqual(len(server.requests), 1)
        # 断言异常 status 是 429。
        self.assertEqual(caught.exception.status, 429)
        # 断言消息包含 '7 seconds'（6600 毫秒四舍五入为 7 秒）。
        self.assertIn("7 seconds", str(caught.exception))

    # 验证被限流（429）的请求不会消耗预算：请求失败后 client.budget.used 仍为 0（spend 扣掉的额度已被 refund 退回）。
    def test_rate_limited_request_does_not_use_up_the_budget(self):
        # 假服务器设为 'ratelimit' 模式。
        with FakeMAIServer("ratelimit") as server:
            # 创建一个客户端。
            client = make_client(server)
            # 发起请求，预期抛限流异常。
            with self.assertRaises(mai.MAIRateLimitError):
                client.generate("anything")
        # 断言预算 used 仍是 0。
        self.assertEqual(client.budget.used, 0)

    # 验证等待时间解析函数 _retry_seconds 同时支持两种响应头：retry-after-ms（毫秒，线上服务实际发送）与 Retry-After（秒，标准）；没有任何头时返回 None。断言 50956 毫秒四舍五入为 51 秒、12 秒原样返回、空字典返回 None。
    def test_retry_after_header_is_understood_in_both_forms(self):
        # retry-after-ms: 50956 → 50.956 秒 → 四舍五入为 51。
        self.assertEqual(mai._retry_seconds({"retry-after-ms": "50956"}), 51)
        # Retry-After: 12（秒）→ 12。
        self.assertEqual(mai._retry_seconds({"Retry-After": "12"}), 12)
        # 两个头都没有 → 返回 None。
        self.assertIsNone(mai._retry_seconds({}))

    # 验证重定向会被报告且绝不跟随：假服务器把请求 307 重定向到另一个假服务器；断言客户端抛 MAIRequestError、只收到 1 个请求、目标服务器没有收到任何请求（密钥不会被转发过去）、异常 status 为 307、消息里包含 'redirect'。
    def test_redirects_are_reported_and_never_followed(self):
        # 另一个假服务器充当重定向目标（elsewhere）。
        with FakeMAIServer() as elsewhere:
            # 源假服务器设为 'redirect' 模式，指向 elsewhere。
            with FakeMAIServer("redirect", redirect_to=elsewhere.url) as server:
                # 断言抛 MAIRequestError。
                with self.assertRaises(mai.MAIRequestError) as caught:
                    # 发起生成请求。
                    make_client(server).generate("anything")
                # 断言源服务器只收到 1 个请求（没有重试或二次跳转）。
                self.assertEqual(len(server.requests), 1)
            # 断言目标服务器没有收到任何请求：客户端没有跟随重定向。
            self.assertEqual(elsewhere.requests, [])
        # 断言异常 status 是 307。
        self.assertEqual(caught.exception.status, 307)
        # 断言异常消息提到 redirect。
        self.assertIn("redirect", str(caught.exception))

    # 验证重定向的 Location 头会安全编码换行：把带 CRLF 和 'X-Injected: yes' 的目标地址交给假服务器，直接发原始 HTTP 请求检查响应：状态 307、没有 X-Injected 响应头（头注入被阻止）、Location 里的换行被编码成 %0D%0A、空格被编码成 %20（冒号保留）。
    def test_redirect_header_encodes_line_breaks(self):
        # 构造恶意重定向目标：包含回车换行和试图注入的响应头 X-Injected。
        destination = "http://127.0.0.1:9/\r\nX-Injected: yes"
        # 假服务器设为 'redirect' 模式，目标为上面的恶意地址。
        with FakeMAIServer("redirect", redirect_to=destination) as server:
            # 直接用 HTTPConnection 连接假服务器（去掉 http:// 前缀）。
            connection = HTTPConnection(server.url.removeprefix("http://"), timeout=2)
            # try/finally 保证连接最终关闭。
            try:
                # 手动发一个最小 POST 请求（带 api-key 头）。
                connection.request("POST", "/mai/v1/images/generations", body=b"{}",
                                   headers={"api-key": "not-a-real-key"})
                # 读取响应。
                response = connection.getresponse()
                # 断言状态码 307。
                self.assertEqual(response.status, 307)
                # 断言响应里没有被注入的 X-Injected 头。
                self.assertIsNone(response.getheader("X-Injected"))
                # 断言 Location 中换行被编码为 %0D%0A、'X-Injected: yes' 变成 'X-Injected:%20yes'，没有破坏头结构。
                self.assertEqual(
                    response.getheader("Location"),
                    "http://127.0.0.1:9/%0D%0AX-Injected:%20yes/mai/v1/images/generations",
                )
                # 把响应体读完（释放连接）。
                response.read()
            # 无论断言是否通过都关闭连接。
            finally:
                # 关闭 HTTP 连接。
                connection.close()

    # 验证缺少凭证会得到清晰的 401 错误：直接构造一个不带任何凭证头的 MAIImageClient（headers 工厂返回空字典），发请求时假服务器返回 401，断言抛 MAIRequestError 且 status 为 401。
    def test_unauthorised_is_a_clear_error(self):
        # 启动假服务器。
        with FakeMAIServer() as server:
            # 直接实例化客户端，headers 工厂 lambda 返回空字典（不带 api-key/Bearer）。
            client = mai.MAIImageClient(server.url, "d", lambda: {})
            # 捕获 MAIRequestError。
            with self.assertRaises(mai.MAIRequestError) as caught:
                # 发起请求，触发 401。
                client.generate("x")
        # 断言异常 status 是 401。
        self.assertEqual(caught.exception.status, 401)

    # 验证异常响应会被当作错误而不是空白图片：假服务器返回 200 但 JSON 没有 data 字段，断言抛 MAIRequestError（而不是返回 None/空字节）。
    def test_unexpected_response_is_an_error_not_a_blank_image(self):
        # 假服务器设为 'badjson' 模式。
        with FakeMAIServer("badjson") as server:
            # 断言抛 MAIRequestError。
            with self.assertRaises(mai.MAIRequestError):
                # 发起请求，触发格式错误的 200 响应。
                make_client(server).generate("x")

    # 验证连接失败不会被悄悄吞掉：客户端指向一个没有服务监听的本地端口 127.0.0.1:9（discard 端口），timeout=2 秒；断言抛出的是普通 Exception（如 requests 的连接错误），而不是 MAIConfigError——说明网络错误会传递到调用方，而不是被误报成配置错误。
    def test_connection_failure_is_not_hidden(self):
        # 指向 127.0.0.1:9 的客户端（该端口通常没有服务），请求头带假 api-key，超时 2 秒。
        client = mai.MAIImageClient("http://127.0.0.1:9", "d", lambda: {"api-key": "k"},
                                    timeout=2)
        # 捕获异常。
        with self.assertRaises(Exception) as caught:
            # 发起请求，预期因连接失败而抛异常。
            client.generate("x")
        # 断言这个异常不是 MAIConfigError（连接失败属于网络错误，不应被归类为配置错误）。
        self.assertNotIsInstance(caught.exception, mai.MAIConfigError)


# BudgetTests：验证本地预算计数器的行为。
class BudgetTests(unittest.TestCase):
    # 验证预算在“第 11 张图”时阻止请求：默认预算为 10，前 10 次 generate 都成功；第 11 次抛 MAIBudgetError，并且假服务器总共只收到 10 个请求（第 11 次在本地就被拦下，没有发出）。
    def test_budget_stops_the_eleventh_image(self):
        # 启动假服务器。
        with FakeMAIServer() as server:
            # 用默认预算（max_images=10）创建客户端。
            client = make_client(server)
            # 连续生成 10 张图，全部应成功。
            for _ in range(10):
                client.generate("x")
            # 第 11 次生成：预算已用完，应抛 MAIBudgetError。
            with self.assertRaises(mai.MAIBudgetError):
                client.generate("x")
            # 断言假服务器只收到 10 个请求（第 11 次没有发出）。
            self.assertEqual(len(server.requests), 10)


# NotebookSmokeTest：端到端冒烟测试——在本地假服务器上把 MAIImageFoundry.ipynb 的每个代码格按顺序执行一遍，确认整份实验 Notebook 不开云端也能跑通。
class NotebookSmokeTest(unittest.TestCase):
    """EXECUTED-SMOKE (fake server): runs every code cell of the notebook."""

    # 验证 Notebook 的每个代码格都能在假服务器上跑通：加载 Notebook 的 cells；备份当前目录和环境变量；启动假服务器并设置 MAI_ENDPOINT/MAI_API_KEY/MAI_IMAGE_DEPLOYMENT 指向它；切换到 X1-MAIVision 目录；用同一个命名空间按顺序 exec 每个 code 格；finally 里恢复工作目录和环境变量；最后断言请求路径里既有 generations 也有 edits，且总请求数不超过预算 10。
    def test_every_code_cell_runs_against_the_fake_server(self):
        # Notebook 文件路径：X1-MAIVision/MAIImageFoundry.ipynb（HERE 的上一级目录）。
        notebook = os.path.join(os.path.dirname(HERE), "MAIImageFoundry.ipynb")
        # 打开 Notebook 文件（UTF-8）。
        with open(notebook, encoding="utf-8") as handle:
            # 把 Notebook 解析成 JSON 并取出 cells 列表。
            cells = json.load(handle)["cells"]
        # 备份当前工作目录与环境变量，以便测试结束后恢复现场。
        old_cwd, old_env = os.getcwd(), dict(os.environ)
        # 启动假服务器，其地址会写进环境变量。
        with FakeMAIServer() as server:
            # 把 MAI_ENDPOINT / MAI_API_KEY（假值）/ MAI_IMAGE_DEPLOYMENT 写进当前进程的真实环境变量，Notebook 里的 client_from_environment() 会读取它们。
            os.environ.update({"MAI_ENDPOINT": server.url, "MAI_API_KEY": "not-a-real-key",
                               "MAI_IMAGE_DEPLOYMENT": "my-deployment"})
            # 切换到 X1-MAIVision 目录，Notebook 里的相对路径（如 output/）就落在这里。
            os.chdir(os.path.dirname(HERE))
            # 创建执行命名空间；__name__ 设为 '__main__'，与真正运行 Notebook 时的环境一致。
            namespace = {"__name__": "__main__"}
            # try/finally：即使某个格子执行出错，也要恢复工作目录和环境变量。
            try:
                # 按顺序遍历所有 cell（带下标）。
                for number, cell in enumerate(cells):
                    # 只执行代码格，跳过 Markdown 格。
                    if cell["cell_type"] == "code":
                        # 把该代码格的 source（可能是字符串列表）拼成一段源码并编译；用同一个命名空间 exec，使后面格子能用到前面格子定义的变量（budget、client、save_and_show 等）。
                        exec(compile("".join(cell["source"]), f"cell-{number}", "exec"),
                             namespace)
            # finally：恢复现场。
            finally:
                # 恢复原来的工作目录。
                os.chdir(old_cwd)
                # 清空当前环境变量。
                os.environ.clear()
                # 把备份的原始环境变量写回去。
                os.environ.update(old_env)
            # 提取假服务器收到的所有请求的路径。
            paths = [request["path"] for request in server.requests]
        # 断言 Notebook 至少调用过一次生成接口。
        self.assertIn("/mai/v1/images/generations", paths)
        # 断言 Notebook 至少调用过一次编辑接口。
        self.assertIn("/mai/v1/images/edits", paths)
        # 断言总请求数不超过预算 10 次。
        self.assertLessEqual(len(paths), 10)


# 直接运行本文件（python test_mai_client.py）时，用 unittest.main() 自动发现并运行所有测试用例（pytest 也能运行这些 unittest 风格的测试）。
if __name__ == "__main__":
    unittest.main()

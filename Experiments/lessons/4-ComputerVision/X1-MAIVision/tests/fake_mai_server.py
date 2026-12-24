"""A tiny in-process fake of the MAI image endpoints, for offline tests.

It follows the request shapes in the Learn article. It is NOT the real service:
passing tests prove our client builds the documented requests, nothing more.
"""

# 标准库 base64：把假服务器生成的 PNG 字节编码成 b64_json 字符串，模拟真实服务端的响应格式。
import base64
# 标准库 io：用 BytesIO 在内存里保存图片，不写临时文件。
import io
# 标准库 json：解析客户端发来的 JSON 请求体，并把模拟响应序列化成 JSON 字节。
import json
# 标准库 threading：在后台线程里运行 HTTP 服务器，避免阻塞测试主线程。
import threading
# email.parser.BytesParser：解析 multipart/form-data 请求体（和真实服务端解析表单的方式一致）。
from email.parser import BytesParser
# email.policy.default：使用现代邮件头解析规则，让 BytesParser 能正确解析 Content-Disposition 等头。
from email.policy import default
# http.server 的 BaseHTTPRequestHandler（处理单个 HTTP 请求）与 HTTPServer（监听端口、接受连接）。
from http.server import BaseHTTPRequestHandler, HTTPServer
# urllib.parse.quote：对响应头的值做百分号编码，防止换行等字符注入到 HTTP 头里。
from urllib.parse import quote

# Pillow 的 Image：在内存里画一张纯色小图，作为假服务器返回的“生成结果”。
from PIL import Image


# make_png(width=8, height=8, color=(200, 80, 40))：在内存里生成一张纯色 RGB 小 PNG，返回它的原始字节（真实服务端返回的也是 PNG 字节）。
def make_png(width=8, height=8, color=(200, 80, 40)):
    # 创建内存字节缓冲区，Image.save 会把 PNG 写进它。
    buffer = io.BytesIO()
    # 新建一张 width×height 的 RGB 纯色图并保存为 PNG 格式。
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    # 取出缓冲区里的全部字节返回（不保存到磁盘）。
    return buffer.getvalue()


# FakeMAIServer：本地假 MAI 图像服务——只监听 127.0.0.1 的随机端口，用来离线验证客户端发出的请求长什么样。它不是真正的 MAI 服务，测试通过只能证明客户端按照文档构造了请求；通常配合 with 语句（上下文管理器）启动和关闭。
class FakeMAIServer:
    """Use as a context manager. `mode` is "ok", "filter", "ratelimit", "badjson" or "redirect"."""

    # __init__(mode='ok', max_pixels=1_048_576, redirect_to=None)：保存行为模式、服务端允许的最大像素数、重定向目标；requests=[] 用来记录收到的每个请求；outer=self 让后面嵌套类里的方法能访问外层的 self。
    def __init__(self, mode="ok", max_pixels=1_048_576, redirect_to=None):
        # mode：'ok' 正常返回图片；'filter' 模拟内容过滤；'ratelimit' 模拟 429 限流；'badjson' 返回格式不对的 200 响应；'redirect' 返回 3xx 重定向。
        self.mode = mode
        # max_pixels：假服务器自己的像素上限（默认 1,048,576），测试“调大上限”时可传更大值。
        self.max_pixels = max_pixels
        # redirect_to：mode='redirect' 时要跳转到的目标地址。
        self.redirect_to = redirect_to
        # requests：收到的请求记录列表（含 path、headers、raw，解析后还有 json 或 fields/images），供测试断言。
        self.requests = []
        # 把外层对象保存到局部变量 outer：嵌套的 Handler 类（定义在 __init__ 内部）通过它读写模式与请求记录。
        outer = self

        # Handler：真正的 HTTP 请求处理器（继承 BaseHTTPRequestHandler）。每来一个 HTTP 请求，http.server 会创建它的实例并调用 do_POST 等方法；它在后台线程里运行。
        class Handler(BaseHTTPRequestHandler):
            # 屏蔽默认的访问日志：测试时不需要每条请求都打印到终端。
            def log_message(self, *args):
                pass

            # _send(status, payload, headers=None)：发送一个 JSON 响应——写出状态码、Content-Type、Content-Length 和额外响应头，再把 payload 序列化成 JSON 字节写入连接。
            def _send(self, status, payload, headers=None):
                # 把 payload 字典序列化成 JSON 并编码成 UTF-8 字节。
                body = json.dumps(payload).encode()
                # 发送 HTTP 状态行（如 200 OK / 429 Too Many Requests）。
                self.send_response(status)
                # 声明响应体是 JSON。
                self.send_header("Content-Type", "application/json")
                # 声明响应体长度（字节数），客户端据此知道读到哪里结束。
                self.send_header("Content-Length", str(len(body)))
                # 逐个写出额外响应头（如 Location、retry-after-ms）。
                for name, value in (headers or {}).items():
                    # 把响应头值里的换行替换成百分号编码，防止头注入（CRLF injection）。
                    value = value.replace("\r", "%0D").replace("\n", "%0A")
                    # 再用 quote 对值做 URL 编码（保留 URL 中的常见符号），确保写出的头是安全的。
                    self.send_header(name, quote(value, safe=":/?#[]@!$&'()*+,;=%"))
                # 响应头结束，准备写响应体。
                self.end_headers()
                # 把 JSON 字节写入响应体。
                self.wfile.write(body)

            # do_POST：处理客户端发来的 POST 请求——记录请求，然后根据 mode 和路径返回相应的模拟响应。
            def do_POST(self):
                # 读取 Content-Length，确定请求体有多少字节。
                length = int(self.headers.get("Content-Length", 0))
                # 从连接里读出完整的原始请求体字节。
                raw = self.rfile.read(length)
                # 把请求路径、请求头（转成普通字典）和原始请求体记成一条记录。
                record = {"path": self.path, "headers": dict(self.headers), "raw": raw}
                # 把记录追加到外层服务器的 requests 列表，测试可以检查它。
                outer.requests.append(record)
                # 鉴权检查：请求头里必须有 api-key，或者 Authorization 以 'Bearer ' 开头；两者都没有就返回 401。
                if not (self.headers.get("api-key") or
                        str(self.headers.get("Authorization", "")).startswith("Bearer ")):
                    # 没有凭证 → 返回 401 错误（模拟未授权）。
                    return self._send(401, {"error": {"code": "401", "message": "no credentials"}})
                # mode='redirect'：返回 307 临时重定向，Location 指向目标服务器 + 原路径，用来测试客户端不会跟随重定向。
                if outer.mode == "redirect":
                    # 返回 307 重定向响应，Location = redirect_to + 请求路径。
                    return self._send(307, {}, {"Location": outer.redirect_to + self.path})
                # mode='ratelimit'：返回 429 限流，并带 retry-after-ms: 6600（6.6 秒）头，模拟线上服务用毫秒表示等待时间。
                if outer.mode == "ratelimit":
                    # 返回 429 状态和错误体，并附带 retry-after-ms 响应头。
                    return self._send(429, {"error": {"code": "429", "message": "rate limit"}},
                                      {"retry-after-ms": "6600"})  # the live service sends milliseconds
                # mode='filter'：返回 400 内容过滤错误，错误消息模拟服务端安全策略拦截。
                if outer.mode == "filter":
                    # 返回 400 与 content_filter 错误码，供客户端识别成 MAIContentFilterError。
                    return self._send(400, {"error": {"code": "content_filter",
                                                      "message": "The request was blocked."}})
                # mode='badjson'：返回状态码 200 但 JSON 结构不符合预期（没有 data 字段），测试客户端会把它当错误而不是空白图片。
                if outer.mode == "badjson":
                    # 返回 200 和 {'unexpected': True}。
                    return self._send(200, {"unexpected": True})
                # 读取请求的 Content-Type，后面根据路径校验它。
                content_type = self.headers.get("Content-Type", "")
                # 路径 /mai/v1/images/generations：文本生成图片接口（要求 JSON 请求体）。
                if self.path == "/mai/v1/images/generations":
                    # Content-Type 必须包含 application/json。
                    if "application/json" not in content_type:
                        # 不是 JSON → 返回 400。
                        return self._send(400, {"error": {"message": "JSON body required"}})
                    # 把请求体解析成 Python 字典。
                    body = json.loads(raw)
                    # 把解析后的 JSON 存进请求记录，供测试断言请求体字段。
                    record["json"] = body
                    # 取出 width/height，未提供时用接口默认值 1024。
                    width, height = body.get("width", 1024), body.get("height", 1024)
                    # 校验必填字段：model 与 prompt 不能为空，宽高各 ≥768，且宽×高不超过 max_pixels。
                    if (not body.get("model") or not body.get("prompt") or
                            width < 768 or height < 768 or width * height > outer.max_pixels):
                        # 返回 400 参数错误。
                        return self._send(400, {"error": {"message": "invalid parameters"}})
                    # 成功：返回 200，data[0].b64_json 是 8×8 纯色 PNG 的 base64 编码（与真实接口响应结构一致）。
                    return self._send(200, {"data": [{"b64_json": base64.b64encode(
                        make_png(8, 8)).decode()}]})
                # 路径 /mai/v1/images/edits：基于参考图编辑接口（要求 multipart/form-data 请求体）。
                if self.path == "/mai/v1/images/edits":
                    # Content-Type 必须包含 multipart/form-data。
                    if "multipart/form-data" not in content_type:
                        # 不是 multipart → 返回 400。
                        return self._send(400, {"error": {"message": "multipart body required"}})
                    # 用 BytesParser 把原始请求体解析成 MIME 多部分消息：先在前面拼上 Content-Type 头（含 boundary 边界），再空一行接请求体。
                    message = BytesParser(policy=default).parsebytes(
                        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw)
                    # fields 收集普通表单字段（model、prompt），images 收集上传的图片（类型、字节）。
                    fields, images = {}, []
                    # 逐个遍历 multipart 的各个部分（part）。
                    for part in message.iter_parts():
                        # 从 Content-Disposition 头里取出该部分的字段名 name。
                        name = part.get_param("name", header="content-disposition")
                        # 字段名为 'image' 的部分就是一张参考图（多张图会重复出现同名字段）。
                        if name == "image":
                            # 记录这张图的 MIME 类型（如 image/png）和原始字节。
                            images.append((part.get_content_type(), part.get_payload(decode=True)))
                        # 其他字段名就是普通文本字段。
                        else:
                            # 把普通字段名和文本值存入 fields 字典。
                            fields[name] = part.get_content()
                    # 把解析出的字段和图片也存进请求记录，测试可以断言 multipart 的内容。
                    record["fields"], record["images"] = fields, images
                    # 校验：model、prompt 必须非空，且至少上传了一张图片。
                    if not fields.get("model") or not fields.get("prompt") or not images:
                        # 缺字段 → 返回 400 'missing field'。
                        return self._send(400, {"error": {"message": "missing field"}})
                    # 成功：返回 200 和一个 8×8 蓝色 PNG 的 base64 编码（颜色与生成接口的图不同，便于区分）。
                    return self._send(200, {"data": [{"b64_json": base64.b64encode(
                        make_png(8, 8, (10, 120, 200))).decode()}]})
                # 其他任何路径 → 返回 404 'not found'。
                self._send(404, {"error": {"message": "not found"}})

        # 创建 HTTPServer：监听 127.0.0.1（仅本机可访问）的随机空闲端口（端口 0 表示由系统分配，避免端口冲突），请求交给 Handler 处理。
        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        # 记录服务器的访问地址和实际端口，测试会把它当作 MAI_ENDPOINT。
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        # 创建后台线程来运行 serve_forever() 事件循环；daemon=True 表示主程序退出时该线程会自动结束。
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    # __enter__：进入 with 块时启动后台服务线程，并返回服务器对象本身。
    def __enter__(self):
        # 启动线程，开始接收请求。
        self._thread.start()
        # 返回 self，供 with ... as server 使用。
        return self

    # __exit__：离开 with 块时（无论是否发生异常）关闭服务器——停止事件循环并释放端口。
    def __exit__(self, *exc):
        # 通知 serve_forever 循环停止。
        self._server.shutdown()
        # 关闭监听套接字，释放端口。
        self._server.server_close()

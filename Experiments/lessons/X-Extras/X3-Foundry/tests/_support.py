"""Shared fakes for the offline contract tests of the hosted Foundry extra (X3).

OFFLINE TESTS: these tests prove what the code SENDS, not what a real Foundry service ANSWERS.

Nothing here opens a network connection. The code under test runs for real: the real azure-ai-projects
client, the real OpenAI client and the real Agent Framework. Only the transport underneath them is swapped
for FakeFoundry, which records every request and answers from a small script. The credentials are fake and the
endpoint is on the reserved ".invalid" top-level domain, which can never resolve.
"""

# 启用延迟求值注解（PEP 563）：`str | None`、`list[str]` 这类写法在运行时不立即求值，
# 让整个测试支撑模块在 3.11–3.14 上都保持一致的解析行为。
from __future__ import annotations

# 下面这些标准库模块各司其职：contextlib 提供上下文管理器与 stdout/stderr 重定向；
# importlib.util 用来按文件路径加载名字以数字开头的脚本；io 提供内存中的字符串缓冲区；
# json 编解码假服务的请求体与响应体；os 读写环境变量；re 用正则匹配请求路径；
# socket 在 NetworkGuard 里被替换成“只许本机回环”的版本；sys 调整模块搜索路径；
# time 生成假令牌的过期时间；unittest 提供测试基类；Path 定位文件；Any 用来标注任意类型。
import contextlib
import importlib.util
import io
import json
import os
import re
import socket
import sys
import time
import unittest
from pathlib import Path
from typing import Any
# unittest.mock 用来临时替换凭证类、客户端类和 socket 函数；parse_qsl/urlsplit 把请求 URL 拆成路径与查询参数。
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

# EXTRA_DIR 指向 X3-Foundry 实验根目录：本文件在 tests/ 下，parent 是 tests，parent.parent 才是实验根。
EXTRA_DIR = Path(__file__).resolve().parent.parent
# 把实验根目录插到 sys.path 最前面，这样无论从哪个工作目录运行测试，都能直接 `import foundry_common`。
if str(EXTRA_DIR) not in sys.path:
    sys.path.insert(0, str(EXTRA_DIR))

# foundry_common 是被测的公共辅助模块；它只依赖标准库与 pydantic，导入本身不会联网。
import foundry_common  # noqa: E402

# ENDPOINT 是给真实 SDK 用的假项目地址：`.invalid` 是保留顶级域名，DNS 永远解析不到，
# 即使网络守卫失效也不会真的连到外部服务器。后面的 PROJECT_PATH 是它的项目路径部分。
ENDPOINT = "https://test-resource.services.invalid/api/projects/test-project"
PROJECT_PATH = "/api/projects/test-project"
# DEPLOYMENT 是测试里统一使用的假部署名，脚本从 FOUNDRY_MODEL_DEPLOYMENT 环境变量读到它。
DEPLOYMENT = "test-deployment"
# CONNECTION_REFERENCE 形如“连接名/模型名”，用来测试代码能否区分“项目连接引用”和“普通部署名”。
CONNECTION_REFERENCE = "test-connection/test-model"
# FAKE_TOKEN 是假凭证返回的令牌值，明显不是真实密钥，只让 SDK 的鉴权头带上一个占位串。
FAKE_TOKEN = "test-token-not-a-secret"
# 下面三个哨兵值（sentinel）：假服务在连接列表里故意返回它们，
# 测试随后断言脚本的屏幕输出与报错里绝对不能出现，从而证明敏感字段没有被打印出来。
# Values that a connection list returns and that no script or snippet may print.
# SECRET_TARGET：连接对象里的目标地址，属于不应展示给学习者的内部信息。
SECRET_TARGET = "https://secret-target.invalid/openai/v1"
# SECRET_KEY：连接对象里的 API 密钥占位串，任何日志或异常文本都不该带出。
SECRET_KEY = "secret-key-sentinel-0123456789"
# SECRET_METADATA：连接附带的元数据，同样属于不该回显的内容。
SECRET_METADATA = "secret-metadata-sentinel"
# LOOPBACK 是 NetworkGuard 允许访问的主机名集合：本机回环与空主机。
# Windows 的 asyncio 事件循环会用本地 socket 对与自身通信，所以必须给回环放行。
LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}
# FULL_RUN_REQUESTS / FULL_RUN_MODEL_CALLS 记录 04 脚本把 20 道题全部跑完时的请求数与模型调用数：
# 48 个 HTTP 请求里，44 个是真正调用模型的 Responses 请求，其余是创建、查询与清理 Agent 的管理请求。
# test_agent_framework.py 实测一次，test_docs.py 再用这两个常量核对 README 费用表，避免每次都重跑全量。
# What a run of 04 on all 20 questions sends. test_agent_framework.py measures it and test_docs.py checks that
# the README's Cost table quotes the same numbers, so a full run is only needed once.
# 这就是上面说的全量计数：48 个 HTTP 请求。
FULL_RUN_REQUESTS = 48
# 其中 44 个是模型调用（Responses 请求），剩下的 4 个是 Agent 管理请求。
FULL_RUN_MODEL_CALLS = 44

# MALFORMED_ARGUMENTS 收集“模型可能发来的畸形工具参数”：键是便于阅读的用例名，值是原始参数。
# 真实 Responses API 里工具参数以字符串传输，所以只有文本型用例能真正越过网络；
# 其余类型用于直接调用参数解析函数时的健壮性测试。下面逐条说明每种坏输入想证明什么。
# What a model could send as tool arguments. None of these may ever reach the lookup. Only the text cases
# (MALFORMED_TEXT) can arrive over the wire, because the Responses API carries the arguments as a string.
MALFORMED_ARGUMENTS = {
    # wrong type：topic 应该是字符串却给了数字 123。
    "wrong type": '{"topic": 123}',
    # missing topic：空对象，完全缺少必填的 topic 字段。
    "missing topic": "{}",
    # empty string：topic 是空串，违反 schema 的 minLength=1。
    "empty string": '{"topic": ""}',
    # whitespace only：只有空格，去掉空白后依然为空，同样不能当成有效主题。
    "whitespace only": '{"topic": "   "}',
    # too long：topic 长度是 61，超过 schema 允许的上限 60，测试边界值刚好越线一格的输入。
    "too long": json.dumps({"topic": "x" * 61}),
    # extra key：多带一个 path 字段，schema 的 additionalProperties 为 false 应拒绝它；
    # 值里还塞了 `../` 路径穿越串，用来验证它既进不了查表，也混不进结果。
    "extra key": '{"topic": "perceptron", "path": "../../secret"}',
    # null：JSON 字面量 null，既不是对象也不是字符串。
    "null": "null",
    # empty text：空字符串，连 JSON 对象都解析不出来。
    "empty text": "",
    # not json：普通英文文本，故意不是合法 JSON。
    "not json": "not json",
    # a list：JSON 数组，而不是带 topic 字段的对象。
    "a list": '["perceptron"]',
    # bytes with the wrong type：字节串能解析成 JSON，但其中 topic 是数字 5。
    "bytes with the wrong type": b'{"topic": 5}',
    # dict with the wrong type：直接传 Python 字典，topic 的值是列表而不是字符串。
    "dict with the wrong type": {"topic": ["perceptron"]},
    # None：Python 的 None，模拟调用方根本没传参数。
    "None": None,
}
# MALFORMED_TEXT 只保留值为字符串的用例：只有这类参数才可能以 JSON 文本的形式从模型经网络传来。
MALFORMED_TEXT = {name: raw for name, raw in MALFORMED_ARGUMENTS.items() if isinstance(raw, str)}


# --------------------------------------------------------------------------------------
# Loading the scripts and running them
# --------------------------------------------------------------------------------------

# 模块级缓存：同一个脚本文件只加载一次，后续再调用 load_script 直接复用已执行过的模块对象，
# 既省时间，也保证脚本顶层的对象在各测试之间保持一致。
_MODULES: dict[str, Any] = {}


# 按文件名加载实验根目录下的脚本并缓存结果。
# `01_first_response.py` 这类文件名以数字开头，不是合法的 Python 标识符，不能写 `import 01_...`，
# 所以用 importlib 的“按路径加载”方式；返回的是真正执行过顶层代码的模块对象。
def load_script(filename: str):
    """Import a script whose name starts with a digit (so a plain `import` cannot be used)."""
    # 命中缓存就直接返回，避免重复执行脚本顶层代码。
    if filename not in _MODULES:
        # 用实验根目录拼出脚本的完整路径。
        path = EXTRA_DIR / filename
        # 生成导入规格；模块名加 `x3_` 前缀，避免与测试进程里其它模块重名。
        spec = importlib.util.spec_from_file_location("x3_" + path.stem, path)
        # 根据规格创建空模块对象，此时脚本里的任何语句都还没执行。
        module = importlib.util.module_from_spec(spec)
        # exec_module 真正运行脚本顶层语句，把函数与常量挂到模块对象上；这也是脚本被“跑起来”的时刻。
        spec.loader.exec_module(module)
        # 写入缓存后再返回，后续调用拿到同一个模块对象。
        _MODULES[filename] = module
    return _MODULES[filename]


# 上下文管理器：在 with 块内临时设置环境变量，退出时由 mock.patch.dict 自动还原。
# 默认提供假的 endpoint 与部署名；传入 None 表示“把该变量删掉”，用来测试变量缺失的分支。
@contextlib.contextmanager
def environment(**values: str | None):
    """Set (or, with None, remove) environment variables for the duration of a test."""
    # base 先放两个默认变量：假项目地址和假部署名，脚本读取 require_env 时能拿到。
    base = {"FOUNDRY_PROJECT_ENDPOINT": ENDPOINT, "FOUNDRY_MODEL_DEPLOYMENT": DEPLOYMENT}
    # 调用方传入的值覆盖默认值；想模拟“变量不存在”就显式传 None。
    base.update(values)
    # patch 只包含有值的变量，交给 mock.patch.dict 去设置并在退出时恢复原状。
    patch = {key: value for key, value in base.items() if value is not None}
    # 值为 None 的变量要单独 pop 掉：即使系统环境里本来就有同名变量，测试期间也必须读不到。
    removed = [key for key, value in base.items() if value is None]
    # mock.patch.dict 会保存 os.environ 的旧内容，with 结束后自动整体还原。
    with mock.patch.dict(os.environ, patch):
        # 逐个删除要模拟“未设置”的变量；这不影响 patch 退出时恢复原值的逻辑。
        for key in removed:
            os.environ.pop(key, None)
        # 把控制权交给测试体；退出 with 时依次执行清理与还原。
        yield


# 调用脚本的 main() 并把标准输出、标准错误收集成字符串，返回 (退出码, stdout, stderr)。
# 脚本正常返回时退出码是它的返回值（通常为 0 或 None）；主动 `raise SystemExit(code)` 时把 code 当作退出码。
def run_main(module, argv: list[str] | None = None) -> tuple[int, str, str]:
    """Call module.main() and return (exit code, stdout, stderr). SystemExit is turned into its code."""
    # 用两个内存字符串缓冲区接住输出，测试就不必真的打印到终端。
    out, err = io.StringIO(), io.StringIO()
    # 重定向 stdout 与 stderr：脚本里的 print 和报错提示都会被写进缓冲区。
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            # argv 为 None 时按脚本默认方式调用 main()（让 argparse 读真实命令行）；否则把给定参数列表传进去。
            code = module.main() if argv is None else module.main(argv)
        # SystemExit 是脚本用 `raise SystemExit(...)` 结束进程时抛出的；在这里捕获它，测试进程才不会跟着退出。
        except SystemExit as stop:
            # 把 SystemExit 的 code 当作退出码，下面的 return 会统一返回它。
            code = stop.code
    return code, out.getvalue(), err.getvalue()


# --------------------------------------------------------------------------------------
# The network guard
# --------------------------------------------------------------------------------------


# 网络守卫：包住 socket 的四个入口（域名解析、建连、connect、connect_ex），
# 只允许访问 LOOPBACK 里的本机地址；任何外网主机都会被记进 attempts 并立刻抛 OSError。
# 作用是让“离线测试”成为可验证的事实，而不是一句口头承诺。
class NetworkGuard:
    """Records, and refuses, any attempt to reach a non-loopback address. Loopback is allowed because the
    Windows asyncio event loop talks to itself over a local socket pair."""

    # __init__：准备空的尝试记录列表，之后每次被拦下的外网访问都会按顺序记在这里。
    def __init__(self) -> None:
        # attempts 保存所有被拒绝的主机名；测试结束时断言它为空，就说明没有任何外连企图。
        self.attempts: list[str] = []

    # _check 是唯一的放行判断：允许回环地址，其余一律拒绝。
    def _check(self, host: Any) -> None:
        # 主机名转成字符串后查 LOOPBACK 白名单；不在名单里就视为外网访问。
        if str(host) not in LOOPBACK:
            # 先记录“谁试图出去”，方便失败时定位是哪一行代码发起的。
            self.attempts.append(str(host))
            # 抛出 OSError 让调用方的网络操作立刻失败；消息明确说明是离线测试在拦截。
            raise OSError("the offline tests do not allow network access")

    # active 是上下文管理器：进入时保存真实 socket 函数并用 mock.patch.object 换成带检查的包装版，退出时自动还原。
    @contextlib.contextmanager
    def active(self):
        # 先把真实的四个函数存进局部变量，包装函数里还要委托给它们真正干活。
        real_getaddrinfo = socket.getaddrinfo
        # create_connection 是 socket 模块的便捷建连函数，也要一并拦截。
        real_create_connection = socket.create_connection
        # socket.socket.connect 是底层实例方法，拦截它可覆盖直接用 socket 对象发起的外连。
        real_connect = socket.socket.connect
        # connect_ex 与 connect 类似，但出错时返回错误码而不是抛异常，同样要检查主机。
        real_connect_ex = socket.socket.connect_ex

        # host_of：从地址参数里取主机名——connect 收到的是 (host, port) 元组，其他调用可能是字符串，统一转成主机部分。
        def host_of(address: Any) -> Any:
            return address[0] if isinstance(address, tuple) and address else address

        # 包装域名解析：先检查主机再委托真实 getaddrinfo；假地址 `.invalid` 若真走到这里也会被先拦下。
        def getaddrinfo(host, *args, **kwargs):
            self._check(host)
            return real_getaddrinfo(host, *args, **kwargs)

        # 包装 socket.create_connection：从 (host, port) 取主机检查，通过后再真正建连。
        def create_connection(address, *args, **kwargs):
            self._check(host_of(address))
            return real_create_connection(address, *args, **kwargs)

        # 包装实例方法 connect：socket 对象的方法第一个参数是 sock 自身，所以第二个参数才是地址。
        def connect(sock, address):
            self._check(host_of(address))
            return real_connect(sock, address)

        # 包装 connect_ex：与 connect 同样校验地址，只是语义上返回错误码，越界时照样直接抛 OSError。
        def connect_ex(sock, address):
            self._check(host_of(address))
            return real_connect_ex(sock, address)

        # 一次性替换四个 socket 入口；mock.patch.object 会保存原函数，with 结束时全部恢复。
        with (
            # 替换 socket.getaddrinfo，走域名解析的外连也会经过守卫。
            mock.patch.object(socket, "getaddrinfo", getaddrinfo),
            # 替换模块级 create_connection 便捷函数。
            mock.patch.object(socket, "create_connection", create_connection),
            # 替换 socket.socket 类上的 connect 方法。
            mock.patch.object(socket.socket, "connect", connect),
            # 替换 socket.socket 类上的 connect_ex 方法。
            mock.patch.object(socket.socket, "connect_ex", connect_ex),
        ):
            # yield self 把守卫对象交给 `with ... as guard`；退出时四个 patch 逆序还原。
            yield self


# --------------------------------------------------------------------------------------
# Fake credentials
# --------------------------------------------------------------------------------------


# 造一个假的访问令牌。AccessToken 是 azure.core.credentials 里的具名元组（令牌字符串, 过期时间戳）。
# 导入放在函数内部而不是模块顶部，这样只导入 foundry_common 的测试不必安装 Azure 包。
def _token():
    # 在函数内部导入 AccessToken，避免模块加载时强依赖 azure-core。
    from azure.core.credentials import AccessToken

    # 过期时间取当前时间戳后一小时，保证 SDK 认为令牌有效；令牌值本身是公开的假串。
    return AccessToken(FAKE_TOKEN, int(time.time()) + 3600)


# 同步假凭证，替代 DefaultAzureCredential。真实类会去访问 Microsoft Entra ID 登录，离线测试换成它：
# 构造时接受并忽略任意参数（脚本可能传 tenant、client 等），get_token 直接返回假令牌，绝不联网。
class FakeCredential:
    """Stands in for DefaultAzureCredential (sync). It never contacts Microsoft Entra ID."""

    # __init__ 接受任意位置/关键字参数，模拟真实凭证类可被多种方式构造；只记录收到的 scopes 供断言。
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # scopes 记录每次请求的权限范围元组，测试可检查脚本请求的是不是正确的资源范围。
        self.scopes: list[tuple] = []

    # get_token 是凭证协议的核心：记录 scopes 后立即返回一个后台造好的假令牌。
    def get_token(self, *scopes: str, **kwargs: Any):
        # 把调用时传入的 scopes 元组原样存下来。
        self.scopes.append(scopes)
        # 返回 _token() 造的 AccessToken，SDK 会把 FAKE_TOKEN 放进 Authorization 请求头。
        return _token()

    # close 什么都不做：假凭证没有需要释放的底层资源。
    def close(self) -> None:
        pass

    # 支持 `with credential:` 用法：返回自身作为上下文对象。
    def __enter__(self):
        return self

    # 退出 with 时调用 close()，与真实凭证类的行为保持一致。
    def __exit__(self, *exc: Any) -> None:
        self.close()


# 异步假凭证，替代 azure.identity.aio.DefaultAzureCredential。
# 与同步版逻辑相同，只是 get_token、close 和上下文协议都是 async，供使用异步客户端的脚本调用。
class FakeAsyncCredential:
    """Stands in for azure.identity.aio.DefaultAzureCredential."""

    # 构造函数同样吞掉任意参数并初始化 scopes 记录列表。
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # scopes 也是空列表，异步 get_token 每次调用会追加一组范围元组。
        self.scopes: list[tuple] = []

    # async get_token：记录请求范围后返回假令牌，不需要真正 await 任何 I/O。
    async def get_token(self, *scopes: str, **kwargs: Any):
        # 把本次请求的 scopes 记下来，保持与同步版一致的结构。
        self.scopes.append(scopes)
        # 返回同一个 _token() 假令牌；异步版也直接构造即可。
        return _token()

    # async close：无资源可释放，直接返回。
    async def close(self) -> None:
        pass

    # 支持 `async with credential:`：返回自身。
    async def __aenter__(self):
        return self

    # 异步退出时 await close()，保证异步凭证协议完整。
    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


# --------------------------------------------------------------------------------------
# The fake service
# --------------------------------------------------------------------------------------


# 一次被假服务收到的 HTTP 请求的快照。
# 它把 URL 拆成主机、路径、查询参数，把请求头统一成小写键，把请求体解析成 JSON，
# 这样测试只需断言结构化的字段，不必反复手工解析原始字节。
class Recorded:
    """One request the code under test sent."""

    # __init__ 接收传输层传来的 method、完整 URL、headers 和 bytes 请求体，解析后把结果存成实例属性。
    def __init__(self, method: str, url: str, headers: Any, content: bytes) -> None:
        # urlsplit 把完整 URL 拆成 scheme、hostname、path、query 等部分。
        parts = urlsplit(url)
        # 方法名统一转大写，后面与 GET/POST 比较时不用关心大小写。
        self.method = method.upper()
        # url 保留原始完整地址，便于排查时打印。
        self.url = url
        # host 是主机名（不含端口），用于判断请求是否发往假想的服务地址。
        self.host = parts.hostname
        # path 是去掉查询串后的路径部分，假服务路由按它匹配。
        self.path = parts.path
        # query 把 a=1&b=2 解析成字典；同名参数只保留最后一个，对这个假服务来说足够。
        self.query = dict(parse_qsl(parts.query))
        # 请求头键统一小写后存成普通字典，SDK 传进来的大小写不统一也能稳定查询。
        self.headers = {str(key).lower(): str(value) for key, value in dict(headers).items()}
        # 请求体若能解析成 JSON 就存成 Python 对象；空体或非 JSON 时先置 None。
        try:
            # json.loads 能直接接收 bytes；空 bytes 走 else 分支，不进异常路径。
            self.body = json.loads(content) if content else None
        # 不是合法 JSON 时安静地记为 None，由测试断言自己决定怎么处理。
        except ValueError:
            self.body = None

    # __repr__：调试或断言失败时打印成“<方法 路径 查询串>”，一眼看出是哪次请求。
    def __repr__(self) -> str:
        return f"<{self.method} {self.path} {self.query or ''}>"


# 递归收集消息 content 里所有文本片段。Responses API 的 content 可能是：
# 纯字符串、字符串列表、或带 type/text/content 的字典列表（如 output_text、input_text）。
# 这里只关心“人写下的文字”，用来提取用户问题或工具输出。
def _text_parts(content: Any) -> list[str]:
    # content 本身是字符串时，它就是唯一文本片段。
    if isinstance(content, str):
        return [content]
    # 准备结果列表，按出现顺序累积找到的文本。
    found: list[str] = []
    # 只有列表才需要逐项展开；其他类型直接返回空列表。
    if isinstance(content, list):
        # 遍历列表里的每个片段。
        for part in content:
            # 片段是字符串时直接收下。
            if isinstance(part, str):
                found.append(part)
            # 片段是字典时，优先看 text 字段：它是字符串才算有效文本。
            elif isinstance(part, dict):
                # 把 text 字段的内容追加到结果。
                if isinstance(part.get("text"), str):
                    found.append(part["text"])
                # 若字典还嵌套了 content 字段，则递归展开它。
                if "content" in part:
                    # 递归结果用 += 接到当前列表后面；列表相加是拼接，不会丢顺序。
                    found += _text_parts(part["content"])
    return found


# 从 Responses 请求体里取出“最后一条用户文本”，也就是当前要回答的问题。
# input 既可能是纯字符串（整段输入），也可能是消息条目列表；工具调用之后还会混入工具输出条目，
# 这里只筛选 role 为 user 的条目，取它们的文本并返回最后一条。
def question_in(body: dict) -> str:
    """The last user text in a Responses request body (the input may be text or a list of items)."""
    # input 字段可能是字符串，也可能是条目列表；先取出来再分情况处理。
    items = body.get("input")
    # 纯字符串形式：整段 input 就是用户问题，直接返回。
    if isinstance(items, str):
        return items
    # 列表形式：按顺序收集所有 user 消息里的文本。
    texts: list[str] = []
    # 遍历 input 列表；None 或空列表用 `items or []` 兜底成空序列。
    for item in items or []:
        # 只处理字典且 role 为 user 的条目；assistant 回复、function_call_output 等都被跳过。
        if isinstance(item, dict) and item.get("role") == "user":
            # 用 _text_parts 展开该条消息 content 里的全部文本片段。
            texts += _text_parts(item.get("content"))
    # 取最后一条文本作为当前问题；一条都没有时返回空字符串，而不是 None。
    return texts[-1] if texts else ""


# 找出请求体里所有的工具输出条目（type 为 function_call_output 的项）。
# 模型发出函数调用后，脚本会把工具结果作为新的 input 条目再发一次请求；
# 假服务看到这种条目，就知道模型现在应该基于工具结果给出最终回答。
def tool_outputs_in(body: dict) -> list[dict]:
    items = body.get("input")
    # input 不是列表时不可能含工具输出（纯字符串输入），返回空列表。
    if not isinstance(items, list):
        return []
    # 筛选出字典类型且 type 等于 function_call_output 的条目，保持原有顺序。
    return [item for item in items if isinstance(item, dict) and item.get("type") == "function_call_output"]


# 进程内的“假 Foundry 服务”。它不监听端口，而是直接实现传输层入口 handle(method, url, headers, content)，
# 由假传输类把 SDK 的 HTTP 请求转进来，并返回状态码和 JSON 字节。
# 覆盖的行为：Responses 调用按题库回答案或触发工具调用；Agent 版本的新增、查询、删除会真正保存定义。
# 这样测试验证的是“真实 SDK + 真实脚本”发出的请求内容，而不是真实云服务会返回什么。
class FakeFoundry:
    """An in-process fake of the parts of a Foundry project that the scripts call.

    Responses: a question from the dataset gets its expected label, except `wrong_ids`, which get a wrong one; a
    question that asks "Which lesson ..." makes the fake ask for the lookup_lesson tool; the request that carries
    the tool's output gets a final sentence that contains the tool's path.
    Agents: create_version, get_version and delete keep the definition that was sent.
    """

    # __init__ 先加载题库并把题目文本→标签、以及要故意答错的题目文本分别建成集合；其余状态初始化为空或固定值。
    def __init__(self, *, wrong_ids: tuple[str, ...] = ("q05",), first_version: int = 1) -> None:
        # 读取本实验的 20 道带标签问题，后续 Responses 路由按题目文本查标签。
        dataset = foundry_common.load_dataset()
        # labels 是 {题目原文: 正确标签} 的映射，公式化地扮演“知道标准答案的模型”。
        self.labels = {item["text"]: item["label"] for item in dataset}
        # wrong_text 是应当被故意答错的题目文本集合；默认把 q05 答成 setup，用来测试评分器能发现错误。
        self.wrong_text = {item["text"] for item in dataset if item["id"] in wrong_ids}
        # requests 按到达顺序记录所有请求，测试用它断言方法、路径、请求体与总数。
        self.requests: list[Recorded] = []
        # unexpected 记录假服务没有路由的请求（路由返回 599 时加入），测试应断言它为空。
        self.unexpected: list[Recorded] = []
        # agents 模拟服务端保存的 Agent 版本表：{agent 名: [版本定义, ...]}。
        self.agents: dict[str, list[dict]] = {}
        # created 记录每次 create_version 的 (agent 名, 版本号)；即使之后删除 agent，这份历史仍保留，供断言查证创建过什么。
        self.created: list[tuple[str, str]] = []  # (agent name, version) of every create_version call, kept after delete
        # deleted 记录删除成功的 agent 名，供测试确认清理逻辑确实调用了删除接口。
        self.deleted: list[str] = []
        # first_version 是第一个版本的版本号；测试可改成别的值，证明脚本读取的是服务返回的版本号而不是写死“1”。
        self.first_version = first_version  # lets a test prove that the version pin is read, not hard-coded
        # always_call_tool 置 True 时每次响应都继续索要工具调用，用来测试脚本对无限工具循环的上限保护。
        self.always_call_tool = False  # True: every response asks for the tool again (to test the loop limit)
        # response_hook 是可选的响应后处理函数：在 _respond 构造完响应字典后调用，测试可借此改状态字段（如模拟失败）。
        self.response_hook = None  # a function that may change the next response dict (for example its status)
        # tool_name 是假模型要调用的工具名，默认取 foundry_common.TOOL_NAME，测试可故意改成别的名字。
        self.tool_name = foundry_common.TOOL_NAME
        # tool_arguments 是假模型发来的原始工具参数文本，默认查 perceptron；测试可替换成畸形 JSON 来验证容错。
        self.tool_arguments = '{"topic": "perceptron"}'  # the raw JSON text the fake "model" sends
        # deployment 是部署查询接口返回的完整部署对象，字段与真实 SDK 返回的结构对齐。
        self.deployment = {
            # type 标成 ModelDeployment，说明这是模型部署而不是别的资源。
            "type": "ModelDeployment",
            # name 固定为测试用的假部署名 DEPLOYMENT。
            "name": DEPLOYMENT,
            # modelName 等模型信息都是明显的测试占位值，不代表任何真实模型。
            "modelName": "test-model",
            # modelVersion 是占位版本号。
            "modelVersion": "test-version",
            # modelPublisher 是占位发布者名字。
            "modelPublisher": "test-publisher",
            # capabilities 是字符串 true 的映射，与 Azure 返回的键值对形式一致。
            "capabilities": {"chat_completion": "true"},
            # sku 描述计费规格：标准层 Standard、容量 10，以及占位的 family/size/tier。
            "sku": {"name": "Standard", "capacity": 10, "family": "test", "size": "0", "tier": "test"},
            # connectionName 为 None 表示这是原生部署，不经过项目连接。
            "connectionName": None,
        }
        # listed_deployments 是“列出部署”接口返回的两条记录：一条原生部署加一条带 connectionName 的连接型部署，覆盖两种展示分支。下面的连接列表则刻意放着哨兵值，任何打印都会泄露并被测试抓到。
        # What the two list calls return. The connection carries values that no script may ever print.
        self.listed_deployments: list[dict] = [
            self.deployment,
            # 第二条是浅复制后只改 name 与 connectionName 的“连接型部署”，用来验证列表会标明它经由哪个连接。
            dict(self.deployment, name="test-connected-deployment", connectionName="test-connection"),
        ]
        # listed_connections 是“列出连接”接口返回的连接对象；里面故意放着哨兵值，任何打印都会泄露并被测试抓到。
        self.listed_connections: list[dict] = [
            {
                # name 是连接名，与部署上的 connectionName 对应。
                "name": "test-connection",
                # id 是连接资源标识。
                "id": "test-connection-id",
                # type 为 ApiKey，表示凭据类型。
                "type": "ApiKey",
                # target 放着 SECRET_TARGET 哨兵地址，绝不能出现在脚本输出中。
                "target": SECRET_TARGET,
                # isDefault 为 False，表示不是默认连接。
                "isDefault": False,
                # credentials 里带 SECRET_KEY 哨兵密钥，同样禁止打印。
                "credentials": {"type": "ApiKey", "key": SECRET_KEY},
                # metadata 里放 SECRET_METADATA 哨兵，验证元数据也不会被回显。
                "metadata": {"note": SECRET_METADATA},
            }
        ]
        # _failures 存“按规则回错误状态”的脚本：方法、路径正则、状态码、错误码、条件函数、消息。
        self._failures: list[tuple[str, str, int, str, Any, str]] = []
        # _raises 存“在传输层直接抛异常”的规则：方法、路径正则、异常实例、条件函数。
        self._raises: list[tuple[str, str, BaseException, Any]] = []
        # _counter 是 Responses 调用序号，用来给 resp_N、fc_N、call_N、msg_N 生成唯一且递增的 id。
        self._counter = 0

    # ---- scripting ----

    # 登记一条“让匹配请求失败”的规则：命中时返回 JSON 错误体，而不是走正常路由。
    # 只建议用 4xx：SDK 对 5xx 会带延迟自动重试，测试会变慢甚至重复计数。
    # method 为 HTTP 方法，path_pattern 会当作正则与请求路径做 search；status 是返回的 HTTP 状态码；
    # code 是错误体里的 error.code；when 可选，接收 Recorded 请求、返回 True 才触发；
    # message 是错误文本，测试用它证明错误原文不会被打印。
    def fail(
        self,
        method: str,
        path_pattern: str,
        status: int,
        code: str = "test_error",
        when: Any = None,
        message: str = "test error",
    ) -> None:
        """Answer matching requests with an error. Use 4xx only: the SDKs retry 5xx answers, with delays.

        `when` is an optional function that gets the Recorded request and returns True for the requests to fail.
        `message` is the error text in the answer body: tests use it to prove the scripts never print it.
        """
        # 把规则按 (大写方法, 路径正则, 状态码, 错误码, 条件, 消息) 追加到列表，按登记顺序在 handle 里逐条匹配。
        self._failures.append((method.upper(), path_pattern, status, code, when, message))

    # 登记一条“在传输层直接抛异常”的规则，模拟连接中断、超时等根本拿不到 HTTP 响应的错误。
    # method/path_pattern 与 fail 相同，error 是要抛出的异常实例，when 是可选的请求条件函数。
    def raise_on(self, method: str, path_pattern: str, error: BaseException, when: Any = None) -> None:
        """Raise `error` from the transport for matching requests."""
        # 把规则追加到 _raises；handle 会在匹配时原样 raise 这个异常，模拟网络层错误。
        self._raises.append((method.upper(), path_pattern, error, when))

    # ---- what was sent ----

    # sent：返回所有匹配给定 HTTP 方法与路径正则（re.search）的已记录请求，测试用它在请求历史里挑出关心的那些。
    def sent(self, method: str, path_pattern: str) -> list[Recorded]:
        # 方法先统一大写再比较；re.search 只要路径中包含该模式就算匹配。
        return [r for r in self.requests if r.method == method.upper() and re.search(path_pattern, r.path)]

    # property：所有发往 Responses 接口的 POST 请求。路径正则用 `$` 锚定结尾，避免误匹配其他以 responses 开头的路径。
    @property
    # 委托给 sent，筛选 POST 且路径以 /openai/v1/responses 结尾的请求。
    def responses(self) -> list[Recorded]:
        return self.sent("POST", r"/openai/v1/responses$")

    # ---- the transport entry point ----

    # 传输层入口：把一次 HTTP 调用变成“记录 → 套用异常规则 → 套用失败规则 → 正常路由”的流水线。
    # 返回 (状态码, JSON 字节)，完全绕过真实网络。
    def handle(self, method: str, url: str, headers: Any, content: bytes) -> tuple[int, bytes]:
        # 先把原始 method/url/headers/content 包成 Recorded，解析成便于断言的字段。
        request = Recorded(method, url, headers, content)
        # 无条件把这次请求记进 requests，即使后面会抛异常或返回错误也留有记录。
        self.requests.append(request)
        # 先检查 _raises 规则：命中条件就原样抛出预置异常，模拟网络层故障。
        for wanted_method, pattern, error, when in self._raises:
            # 规则按方法、路径正则匹配；when 为 None 表示无条件命中，否则调用它看这次请求是否该触发。
            if request.method == wanted_method and re.search(pattern, request.path) and (when is None or when(request)):
                raise error
        # 再检查 _failures 规则：命中就构造 error.code 与 error.message 形状的 JSON 错误体。
        for wanted_method, pattern, status, code, when, message in self._failures:
            # 匹配逻辑与异常规则相同：方法、路径正则，加上可选的条件函数。
            if request.method == wanted_method and re.search(pattern, request.path) and (when is None or when(request)):
                # 返回登记的状态码和 JSON 编码后的错误体；注意 status 是 4xx，SDK 不会重试。
                return status, json.dumps({"error": {"code": code, "message": message}}).encode()
        # 都不命中时走正常路由，得到状态码与 Python 字典形式的响应体。
        status, body = self._route(request)
        # 599 是假服务约定的“没有匹配路由”哨兵状态；这类请求额外记入 unexpected。
        if status == 599:
            # 把无路由的请求单独记下来，测试结束时会断言它为空，防止脚本发出模拟服务不认识的新请求。
            self.unexpected.append(request)
        # 统一把响应字典编码成 JSON 字节返回；SDK 的传输层只关心状态码和字节体。
        return status, json.dumps(body).encode()

    # ---- routes ----

    # 按“方法 + 路径”把请求分发到对应的假处理函数。路径都在 PROJECT_PATH 前缀下；
    # 匹配不上时返回 599 哨兵，让调用方知道假服务缺少这条路由。
    def _route(self, request: Recorded) -> tuple[int, dict]:
        # 先取出请求路径，下面所有比较都基于它。
        path = request.path
        # POST .../openai/v1/responses：这是真正“调用模型”的接口，交给 _respond 生成 Responses 对象。
        if request.method == "POST" and path == f"{PROJECT_PATH}/openai/v1/responses":
            # 请求体是 JSON 对象（Recorded 已解析），缺失时用空字典兜底。
            return 200, self._respond(request.body or {})
        # 用 fullmatch 匹配 POST .../agents/{name}/versions：创建 Agent 版本。
        match = re.fullmatch(rf"{PROJECT_PATH}/agents/([^/]+)/versions", path)
        # 只有 POST 且完整匹配才进入创建逻辑。
        if match and request.method == "POST":
            # 把路径里捕获的 agent 名和请求体交给 _create_version，返回 200 和新建的版本对象。
            return 200, self._create_version(match.group(1), request.body or {})
        # GET .../agents/{name}/versions/{version}：按名字和版本号读取单个版本。
        match = re.fullmatch(rf"{PROJECT_PATH}/agents/([^/]+)/versions/([^/]+)", path)
        # 同样要求方法为 GET 且路径整体匹配。
        if match and request.method == "GET":
            # 从内存表里取出该 agent 的全部版本；不存在时用空列表，避免 KeyError。
            versions = self.agents.get(match.group(1), [])
            # 在版本列表里线性查找版本号相同的那一条。
            found = [v for v in versions if v["version"] == match.group(2)]
            # 找到就返回 200 和该版本定义；找不到按真实 API 语义返回 404 与错误体。
            return (200, found[0]) if found else (404, {"error": {"code": "not_found", "message": "test"}})
        # DELETE .../agents/{name}：删除整个 Agent（连同所有版本）。
        match = re.fullmatch(rf"{PROJECT_PATH}/agents/([^/]+)", path)
        # 要求 DELETE 且路径只到 agent 名，不匹配带 /versions 的路径。
        if match and request.method == "DELETE":
            # 取出要删除的 agent 名。
            name = match.group(1)
            # 服务端本来就没有这个 agent 时返回 404，模拟幂等清理场景。
            if name not in self.agents:
                # 404 错误体与上面查询版本时保持同样的结构。
                return 404, {"error": {"code": "not_found", "message": "test"}}
            # 从内存表删除该 agent 的全部版本。
            del self.agents[name]
            # 把删除成功的名字记进 deleted，供测试确认清理发生过。
            self.deleted.append(name)
            # 返回真实 API 风格的删除确认对象：object 为 agent.deleted，deleted 为 True。
            return 200, {"object": "agent.deleted", "name": name, "deleted": True}
        # GET .../deployments/{name}：查询单个部署详情。
        match = re.fullmatch(rf"{PROJECT_PATH}/deployments/([^/]+)", path)
        # 匹配到部署名时返回 200 与完整部署对象。
        if match and request.method == "GET":
            # 复制 deployment 字典后把 name 换成请求里的名字，这样请求什么名字就回什么名字。
            return 200, dict(self.deployment, name=match.group(1))
        # GET .../deployments：列出项目里的部署。
        if request.method == "GET" and path == f"{PROJECT_PATH}/deployments":
            # 返回 value 列表的分页包裹结构，与 Azure REST 返回一致。
            return 200, {"value": self.listed_deployments}
        # GET .../connections：列出项目连接。
        if request.method == "GET" and path == f"{PROJECT_PATH}/connections":
            # 同样返回 value 列表；内容含哨兵值，专门用来验证脚本不会打印敏感字段。
            return 200, {"value": self.listed_connections}
        # 其余任何方法或路径都不认识：返回 599 哨兵，handle 会把它记进 unexpected。
        return 599, {"error": {"code": "unexpected", "message": "the fake has no route for this request"}}

    # 伪造“创建 Agent 版本”接口：把请求体里的 definition 与 description 存进内存表，
    # 生成真实 API 形状的版本对象返回。版本号从 first_version 起按已有版本数递增。
    def _create_version(self, name: str, body: dict) -> dict:
        # 取出该名字已有的版本列表；第一次创建时用 setdefault 建空列表。
        versions = self.agents.setdefault(name, [])
        # 版本号是 first_version 加当前已有版本数，转成字符串；多次创建会得到连续递增的版本号。
        number = str(self.first_version + len(versions))
        # 按真实 SDK 期望的字段拼出版本对象。
        details = {
            # metadata 为空字典：真实接口会带一些附加元信息，这里不需要。
            "metadata": {},
            # object 固定为 agent.version，标识对象类型。
            "object": "agent.version",
            # id 形如“名字:版本号”，与真实 API 的复合主键形式一致。
            "id": f"{name}:{number}",
            # name 是 agent 名。
            "name": name,
            # version 是刚算出的版本号字符串。
            "version": number,
            # description 原样保存请求里的描述。
            "description": body.get("description"),
            # created_at 用一个固定的过去时间戳，保证响应可重复。
            "created_at": 1700000000,
            # definition 保存请求体里的 Agent 定义（模型、指令、工具等）；缺失时存空字典。
            "definition": body.get("definition", {}),
        }
        # 把新版本追加到内存列表，后续 GET 才能查到。
        versions.append(details)
        # 同时把 (名字, 版本号) 记进 created 历史，删除 agent 后仍可查证创建过。
        self.created.append((name, number))
        # 返回这个版本对象，由 _route 包成 200 响应。
        return details

    # _respond 处理一次 Responses 调用：序号自增，让 _answer 生成响应，再给测试留一个 response_hook 修改机会。
    def _respond(self, body: dict) -> dict:
        # 每次调用把计数器加一；序号用于生成唯一的响应 id 与调用 id。
        self._counter += 1
        # 把本次序号存入局部变量，下面传给 _answer 和 response_hook。
        number = self._counter
        # 把序号和请求体交给 _answer，得到完整 Responses 字典。
        response = self._answer(number, body)
        # 若测试设置了 response_hook，就让它在响应返回前就地修改（如把 status 改成 incomplete）。
        if self.response_hook is not None:
            # 钩子可以修改字典内容；这里不关心返回值，直接沿用同一个对象。
            self.response_hook(response)
        # 返回最终响应字典。
        return response

    # 假“模型”的决策逻辑，按优先级从高到低判断这次响应该说什么：
    # 1）always_call_tool 打开时永远要求调用工具；2）请求里已有工具输出时，读输出里的 path 拼一句最终回答；
    # 3）问题含 Which lesson 时让模型发起工具调用；4）命中要故意答错的题回 setup；
    # 5）命中题库回正确标签；6）其余（闲聊）回一句固定的模板回答。
    def _answer(self, number: int, body: dict) -> dict:
        # 先从请求体里取出所有 function_call_output 条目，判断脚本是否已经把工具结果回传。
        outputs = tool_outputs_in(body)
        # 再取出最后一条用户文本，作为要判断的“问题”。
        question = question_in(body)
        # always_call_tool 模式：不管问什么、是否已有工具输出，都继续索要同一个工具调用，用来触发脚本的循环上限保护。
        if self.always_call_tool:
            # 构造只含 function_call 的输出；工具名与参数取实例属性，测试可替换。
            return self._response(number, call=(self.tool_name, self.tool_arguments))
        # 请求里已有工具输出，说明上一步模型调用了工具、脚本现在把结果送回来，模型该根据结果作答。
        if outputs:
            # 尝试把最后一个工具输出的 output 字段当 JSON 解析；工具结果本身是一段 JSON 文本。
            try:
                # outputs[-1] 只取最后一次工具输出；get 默认空串，空串不是合法 JSON 会进 except。
                result = json.loads(outputs[-1].get("output", ""))
            # 解析失败或类型不对时把 result 置 None，下面按“没拿到路径”处理。
            except (TypeError, ValueError):
                result = None
            # 只有 result 是字典时才尝试取 path；否则 path 保持 None。
            path = result.get("path") if isinstance(result, dict) else None
            # 拿到路径就回答“课程在 path 处”，否则说“查不到”；这样测试能验证脚本把工具结果原样传回给了模型。
            text = f"The lesson is at {path}." if path else "I could not look that up."
            # 返回一条带文本的 Responses 响应，文本里包含工具返回的路径。
            return self._response(number, text=text)
        # 问题里出现 Which lesson：模拟模型决定调用 lookup_lesson 工具，而不是直接回答。
        if "Which lesson" in question:
            # 返回含 function_call 的响应；call 是 (工具名, 原始 JSON 参数文本)。
            return self._response(number, call=(self.tool_name, self.tool_arguments))
        # 故意答错的题：回一个错误标签 setup，用于验证评分器能发现错误并列出。
        if question in self.wrong_text:
            # 错误答案固定为 setup，与 wrong_ids 中的题目对应。
            return self._response(number, text="setup")
        # 题库里的普通题：回该题的标准标签，模拟一个全对的模型。
        if question in self.labels:
            # 用题目原文查 labels 映射拿到标签，作为回答文本。
            return self._response(number, text=self.labels[question])
        # 既不在题库、也不是工具相关的问题：回一句固定的模板回答，模拟对范围外问题的普通回应。
        return self._response(number, text="A perceptron is a very small model that makes one yes or no decision.")

    # 静态方法：把“一段文本”或“一次工具调用”拼成符合 Responses API 结构的响应字典。
    # text 为模型最终回答文本，call 为 (工具名, 参数 JSON 文本)；二者可只给其一，也可都为 None（空输出）。
    # 返回结构对齐真实服务，SDK 才能正常解析成 Response 对象。
    @staticmethod
    # number 用于生成 id 后缀，text 与 call 分别对应“回答文本”和“工具调用”两种输出。
    def _response(number: int, text: str | None = None, call: tuple[str, str] | None = None) -> dict:
        # output 列表存放输出项：可能是 function_call、message，或两者（这里按先调用后文本的顺序）。
        output: list[dict] = []
        # 提供了工具调用时，先追加一个 function_call 输出项。
        if call is not None:
            # function_call 项里带类型、唯一 id、call_id、工具名、参数原文与状态。
            output.append(
                {
                    "type": "function_call",
                    "id": f"fc_{number}",
                    "call_id": f"call_{number}",
                    "name": call[0],
                    "arguments": call[1],
                    # status 固定 completed，表示这次调用本身正常结束。
                    "status": "completed",
                }
            )
        # 提供了文本时，再追加一个 assistant 的 message 输出项。
        if text is not None:
            # message 项包含类型、id、状态、角色为 assistant、以及内容片段列表。
            output.append(
                {
                    "type": "message",
                    "id": f"msg_{number}",
                    "status": "completed",
                    "role": "assistant",
                    # content 里只有一个 output_text 片段，text 即回答文本，annotations 为空列表。
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            )
        # 返回完整的 Response 对象。
        return {
            # id 使用 resp_ 加序号，保证同一假服务内唯一。
            "id": f"resp_{number}",
            # object 固定为 response，SDK 据此识别对象类型。
            "object": "response",
            # created_at 用固定时间戳，让响应完全可复现。
            "created_at": 1700000000,
            # status 为 completed，表示模型正常答完。
            "status": "completed",
            # model 字段填假部署名，SDK 会把它当响应里的模型标识。
            "model": DEPLOYMENT,
            # output 就是上面拼好的输出项列表。
            "output": output,
            # parallel_tool_calls 为 True，与真实服务的默认能力对齐。
            "parallel_tool_calls": True,
            # tool_choice 为 auto，表示由模型自行决定是否调工具。
            "tool_choice": "auto",
            # tools 为空列表：真实响应会回显可用工具，这里 SDK 解析并不依赖它。
            "tools": [],
            # usage 给出固定的令牌用量：输入 20、输出 2、总计 22。
            "usage": {
                # input_tokens：本次请求的输入令牌数。
                "input_tokens": 20,
                # cached_tokens 为 0，表示没有命中提示词缓存。
                "input_tokens_details": {"cached_tokens": 0},
                # output_tokens：本次响应生成的令牌数。
                "output_tokens": 2,
                # reasoning_tokens 为 0，表示没有推理令牌。
                "output_tokens_details": {"reasoning_tokens": 0},
                # total_tokens 是输入与输出之和 20 + 2 = 22。
                "total_tokens": 22,
            },
        }


# --------------------------------------------------------------------------------------
# Transports: azure-core (management calls) and httpx2 (the OpenAI client)
# --------------------------------------------------------------------------------------


# _SyncInternal：同步响应对象的“内部响应”占位类。azure-core 的 HttpResponseImpl 需要一个带 close() 的内部对象，这里什么都不做，因为响应体已经在内存里，没有真正的流需要关闭。
class _SyncInternal:
    # close 空实现：假响应没有网络流或文件句柄要释放。
    def close(self) -> None:
        pass


# _AsyncInternal：异步版本的同款占位类，同样只提供 close()，但它是协程，供异步 HttpResponseImpl 调用时 await。
class _AsyncInternal:
    # async close 空实现：异步假响应也没有需要异步释放的资源。
    async def close(self) -> None:
        pass


# 从两种 HTTP 客户端的请求对象里提取原始字节体：azure-core 的请求把内容放在 content 或 data，
# 可能为 None、str、bytes/bytearray 或可迭代的字节块。统一转成 bytes，交给 FakeFoundry.handle。
def _request_bytes(request: Any) -> bytes:
    # 先尝试 azure-core 风格的 request.content 属性。
    content = getattr(request, "content", None)
    # 取不到时退回到 httpx 风格的 request.data 属性。
    if content is None:
        content = getattr(request, "data", None)
    # 两者都没有（没有请求体）时返回空字节串。
    if content is None:
        return b""
    # 字符串内容按 UTF-8 编码成字节。
    if isinstance(content, str):
        return content.encode("utf-8")
    # bytes 或 bytearray 直接转成不可变的 bytes 返回。
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    # 可迭代的字节块（如分块流）用空字节串 join 起来合成完整请求体。
    return b"".join(content)


# 把假服务返回的 (状态码, 响应体字节) 包装成 azure-core 的 HttpResponseImpl 对象。
# 真实传输层会处理流与连接，这里响应已经完整在内存中，所以手动设置内部字段把它标记为“已消费、已关闭”。
def _azure_response(response_cls, internal, request: Any, status: int, body: bytes):
    # 延迟导入 CaseInsensitiveDict：响应头需要大小写不敏感查找，azure-core 提供了这个字典类型。
    from azure.core.utils import CaseInsensitiveDict

    # 用 SDK 期望的参数构造响应对象：请求对象、内部占位、块大小、状态码等。
    response = response_cls(
        request=request,
        internal_response=internal,
        block_size=4096,
        status_code=status,
        # reason 按状态码是否小于 400 给出 OK 或 Error，只是展示用的短语。
        reason="OK" if status < 400 else "Error",
        # content_type 固定 application/json：假服务的所有响应都是 JSON。
        content_type="application/json",
        # headers 用大小写不敏感的字典包住 Content-Type。
        headers=CaseInsensitiveDict({"Content-Type": "application/json"}),
        # stream_download_generator 传 None：没有流式下载内容。
        stream_download_generator=None,
    )
    # 直接把完整响应体塞进 _content；因为已经全部在内存里，不需要真的流式读取。
    response._content = body  # the body is already in memory, so nothing is streamed
    # 标记流已消费，SDK 读取响应体时不会再尝试从流里拉数据。
    response._is_stream_consumed = True
    # 标记响应已关闭，避免 SDK 关闭时出错。
    response._is_closed = True
    # 返回构造好的响应对象。
    return response


# 工厂函数：返回一个同步假传输类，实例化后交给真实 AIProjectClient 作为 transport。
# 它继承 azure-core 的 HttpTransport，把 send(request) 交给 FakeFoundry.handle，再把结果包成 HttpResponseImpl。
# 真正的 SDK 仍按原逻辑构造 URL、请求头和请求体，只有最底层的网络发送被替换。
def sync_transport_class():
    # 延迟导入 HttpTransport 基类，确保真正需要 Azure SDK 时才导入。
    from azure.core.pipeline.transport import HttpTransport
    # HttpResponseImpl 是 azure-core REST 层使用的同步响应实现。
    from azure.core.rest._http_response_impl import HttpResponseImpl

    # FakeAzureTransport 是传输层的替身：持有 fake 引用，实现 open/close/send 等契约方法。
    class FakeAzureTransport(HttpTransport):
        # __init__ 保存该传输实例对应的 FakeFoundry，后面每次 send 都发给它。
        def __init__(self, fake: FakeFoundry) -> None:
            self.fake = fake

        # open 空实现：没有连接池要建立。
        def open(self) -> None:
            pass

        # close 空实现：没有连接要关闭。
        def close(self) -> None:
            pass

        # 同步上下文协议：进入 with 时返回自身。
        def __enter__(self):
            return self

        # 退出 with 时不做事，保持接口兼容。
        def __exit__(self, *exc: Any) -> None:
            pass

        # send 是核心：从 request 取方法、URL、请求头，用 _request_bytes 取请求体，交给 fake.handle；返回的 (状态码, 字节) 再用 _azure_response 包装成 SDK 可解析的响应。
        def send(self, request, **kwargs: Any):
            # 真正调用假服务处理请求，拿到状态码与响应体字节。
            status, body = self.fake.handle(request.method, request.url, request.headers, _request_bytes(request))
            # 包成 HttpResponseImpl；内部占位用 _SyncInternal。
            return _azure_response(HttpResponseImpl, _SyncInternal(), request, status, body)

    # 返回这个类本身，供 sync_project_class 实例化（每个客户端一个传输实例，共享同一个 fake）。
    return FakeAzureTransport


# 异步版工厂：返回继承 AsyncHttpTransport 的假传输类，流程与同步版完全一致，
# 只是 open/close/send 以及上下文协议都是 async，适配 azure.ai.projects.aio 的异步客户端。
def async_transport_class():
    # 延迟导入异步传输基类。
    from azure.core.pipeline.transport import AsyncHttpTransport
    # 异步响应实现 AsyncHttpResponseImpl，用于包装内存中的响应。
    from azure.core.rest._http_response_impl_async import AsyncHttpResponseImpl

    # FakeAsyncAzureTransport 是异步传输替身，结构与同步版对称。
    class FakeAsyncAzureTransport(AsyncHttpTransport):
        # __init__ 保存共享的 FakeFoundry 实例。
        def __init__(self, fake: FakeFoundry) -> None:
            self.fake = fake

        # async open：无连接需要建立，直接返回。
        async def open(self) -> None:
            pass

        # async close：无资源需要释放。
        async def close(self) -> None:
            pass

        # 异步上下文协议：async with 时返回自身。
        async def __aenter__(self):
            return self

        # 异步退出时不做事，保持协议完整。
        async def __aexit__(self, *exc: Any) -> None:
            pass

        # async send：逻辑与同步 send 相同，await 只在协议层需要，handle 本身是同步函数。
        async def send(self, request, **kwargs: Any):
            # 调用 fake.handle 得到状态码与响应体字节。
            status, body = self.fake.handle(request.method, request.url, request.headers, _request_bytes(request))
            # 包成 AsyncHttpResponseImpl；内部占位用 _AsyncInternal。
            return _azure_response(AsyncHttpResponseImpl, _AsyncInternal(), request, status, body)

    return FakeAsyncAzureTransport


# 给 httpx2.MockTransport 用的请求处理函数工厂。OpenAI 客户端走的是 httpx 传输，
# 这里把 httpx 的 Request 转成 FakeFoundry.handle 能接收的参数，再把结果包成 httpx2.Response 返回，
# 完全不经过真实 socket。
def _openai_handler(fake: FakeFoundry):
    # 延迟导入 httpx2（OpenAI 客户端依赖的 HTTP 客户端库），只有走到这条路径才需要它。
    import httpx2

    # handler 是 MockTransport 调用的回调：每次 OpenAI 客户端发请求都会进来。
    def handler(request):
        # 从 request 取方法、URL 字符串、请求头与请求体字节，统一交给假服务。
        status, body = fake.handle(request.method, str(request.url), request.headers, request.content)
        # 用同一套状态码、JSON 内容类型和响应体构造 httpx2.Response，并带上原请求对象以便客户端读取上下文。
        return httpx2.Response(status, headers={"content-type": "application/json"}, content=body, request=request)

    return handler


# 返回真实的 azure.ai.projects.AIProjectClient 子类，把所有 HTTP 请求重定向到 fake。
# 关键设计：下面两个方法仍是真正的 SDK 代码，我们只替换 transport 和默认 HTTP 客户端，
# 所以脚本里对部署、连接、Agent 的调用路径都会被真实执行，测试因此能验证“实际发出了什么请求”。
def sync_project_class(fake: FakeFoundry):
    """The real azure.ai.projects.AIProjectClient, with every HTTP request redirected to `fake`."""
    # 延迟导入 httpx2 与 openai，只有构造假客户端时才需要。
    import httpx2
    import openai
    # 导入真实的同步 AIProjectClient；下面的子类只改传输层，其余行为继承它。
    from azure.ai.projects import AIProjectClient

    # 取得同步假传输类，构造子类时每个实例都会创建一个传输实例并共享 fake。
    transport_cls = sync_transport_class()

    # FakeProject 是给脚本里的 AIProjectClient 名字用的替身：构造签名与真实类一致（endpoint、credential 及任意关键字参数）。
    class FakeProject(AIProjectClient):
        # __init__ 把 transport=transport_cls(fake) 传给父类，其余 endpoint、credential、kwargs 原样上送。
        def __init__(self, *, endpoint: str, credential: Any, **kwargs: Any) -> None:
            # 真正创建 SDK 客户端；因为 transport 被换掉，它发出的请求都会进入 FakeFoundry.handle。
            super().__init__(endpoint=endpoint, credential=credential, transport=transport_cls(fake), **kwargs)

        # get_openai_client 返回 OpenAI 客户端；SDK 默认会给它配真实 httpx 客户端，这里换成带 MockTransport 的版本。
        def get_openai_client(self, **kwargs: Any):
            # setdefault 只在调用方没有自己传 http_client 时注入假客户端；上层显式传入时尊重调用方选择。
            kwargs.setdefault("http_client", openai.DefaultHttpxClient(transport=httpx2.MockTransport(_openai_handler(fake))))
            # 交给父类完成其余配置（令牌提供者、base_url、重试等），拿到可用的 OpenAI 客户端。
            return super().get_openai_client(**kwargs)

    return FakeProject


# 异步版的真实 AIProjectClient 子类：与同步版对称，只是父类来自 azure.ai.projects.aio、
# 传输类和 OpenAI 客户端都换成异步版本。
def async_project_class(fake: FakeFoundry):
    """The real azure.ai.projects.aio.AIProjectClient, with every HTTP request redirected to `fake`."""
    # 延迟导入 httpx2 与 openai。
    import httpx2
    import openai
    # 导入异步 AIProjectClient；子类同样只替换传输层。
    from azure.ai.projects.aio import AIProjectClient

    # 取得异步假传输类。
    transport_cls = async_transport_class()

    # FakeAsyncProject 是异步客户端的替身，构造签名与真实异步类一致。
    class FakeAsyncProject(AIProjectClient):
        # __init__ 把 transport=transport_cls(fake) 交给父类，其余参数原样传递。
        def __init__(self, *, endpoint: str, credential: Any, **kwargs: Any) -> None:
            # 真正创建异步 SDK 客户端；传输层被换成假实现。
            super().__init__(endpoint=endpoint, credential=credential, transport=transport_cls(fake), **kwargs)

        # get_openai_client 换成异步 OpenAI 客户端；默认注入带 MockTransport 的 DefaultAsyncHttpxClient。
        def get_openai_client(self, **kwargs: Any):
            # setdefault 同样只在调用方未指定 http_client 时注入假传输。
            kwargs.setdefault(
                # MockTransport 会调用 _openai_handler(fake)，异步客户端发出的每个请求都落到假服务上。
                "http_client", openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(_openai_handler(fake)))
            )
            # 交给父类完成其余异步配置后返回客户端。
            return super().get_openai_client(**kwargs)

    return FakeAsyncProject


# 核心离线运行上下文：把模块里的 DefaultAzureCredential 与 AIProjectClient 两个名字临时替换成假实现，
# 再套上 NetworkGuard。脚本代码原封不动执行，但它构造的是“真实 SDK + 假传输 + 假凭证”，
# 既不会碰 Microsoft Entra，也不会发出真实网络请求。
# yield 的 guard 上额外挂了 credentials 列表，记录脚本创建过的所有假凭证；测试可检查脚本有没有创建、关闭凭证。
@contextlib.contextmanager
def offline(module, fake: FakeFoundry, *, aio: bool = False):
    # aio=True 时下面改用异步凭证与异步项目客户端子类；这是同步/异步两条路径唯一的分叉点。
    """Run a script's code against `fake`: fake credential, real client on a fake transport, no network.

    Yields the NetworkGuard. `guard.credentials` lists the fake credentials the script created.
    """
    # 先创建网络守卫，它会在 with 块内替换 socket 入口。
    guard = NetworkGuard()
    # 在守卫对象上挂一个 credentials 列表，登记脚本创建过的每个假凭证实例。
    guard.credentials = []
    # 按 aio 选择同步或异步的 AIProjectClient 假子类。
    project_cls = async_project_class(fake) if aio else sync_project_class(fake)
    # 选择对应的假凭证基类：同步 FakeCredential 或异步 FakeAsyncCredential。
    base_credential_cls = FakeAsyncCredential if aio else FakeCredential

    # RegisteredCredential 在假凭证基础上多一件事：每次实例化就把自己登记进 guard.credentials，便于测试检查凭证是否被创建。
    class RegisteredCredential(base_credential_cls):
        # __init__ 先让假凭证基类初始化（接受任意参数），再把自己追加到 guard.credentials。
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # 记录新创建的凭证实例；测试可断言数量、检查 scopes 是否被请求过。
            guard.credentials.append(self)

    # 进入网络守卫：外连会被拦截并记录。
    with (
        guard.active(),
        # 替换被测模块里的 DefaultAzureCredential 名字，让脚本使用登记型假凭证。
        mock.patch.object(module, "DefaultAzureCredential", RegisteredCredential),
        # 替换被测模块里的 AIProjectClient 名字，让脚本拿到走假传输的真实客户端子类。
        mock.patch.object(module, "AIProjectClient", project_cls),
    ):
        # 把 guard 交给测试体；退出时所有 patch 与网络守卫自动还原。
        yield guard


# 一次脚本运行的完整结果包：退出码、标准输出、标准错误、本次使用的 FakeFoundry 与 NetworkGuard。
# 测试通常直接读取 run.code / run.out / run.err，并通过 run.fake.requests 检查发出去的请求。
class Run:
    """The outcome of one script run against a FakeFoundry."""

    # __init__ 把五个结果字段一次性存成实例属性；code 可能是 None（main 正常返回 None）或整数。
    def __init__(self, code: Any, out: str, err: str, fake: FakeFoundry, guard: NetworkGuard) -> None:
        self.code, self.out, self.err, self.fake, self.guard = code, out, err, fake, guard


# 脚本契约测试的公共基类：子类声明要测的脚本文件名和是否异步，再调用 run_script 跑一次离线运行。
# 每次运行结束后统一断言两件事：没有任何外网尝试（guard.attempts 为空），也没有假服务不认识的请求（fake.unexpected 为空）。
# 这两条守卫让每个子类测试都自动带有“完全离线且只走预期接口”的保证。
class ScriptCase(unittest.TestCase):
    """Base class: run one script offline, and check every time that it never left the process."""

    # script 是相对实验根目录的脚本文件名，由子类覆盖，例如 01_first_response.py。
    script = ""  # the file name, for example "01_first_response.py"
    # aio 为 True 表示脚本使用异步客户端，run_script 会选异步项目客户端与异步凭证。
    aio = False  # True for a script that uses the async client
    # default_argv 是默认命令行参数；异步脚本需要传 []，让 argparse 不去解析 unittest 自己的 sys.argv。
    default_argv: list[str] | None = None  # the async script needs [] so that argparse ignores sys.argv

    # run_script：执行一次脚本并返回 Run；可通过 fake 注入预置状态、通过 argv 传命令行、通过关键字参数临时改环境变量。
    def run_script(self, fake: FakeFoundry | None = None, argv: list[str] | None = None, **env: str | None) -> Run:
        # 没有传入 fake 就新建一个默认的 FakeFoundry；传入时复用测试准备好的那个（例如带失败规则）。
        fake = fake if fake is not None else FakeFoundry()
        # argv 为 None 时采用类属性 default_argv；若子类也没设就是 None，main 会自己解析 sys.argv。
        argv = self.default_argv if argv is None else argv
        # 按文件名加载脚本模块；模块有缓存，同一脚本在各测试间复用同一模块对象。
        module = load_script(self.script)
        # 在环境变量补丁和离线补丁都生效的范围内运行；env 关键字参数会覆盖或删除同名变量。
        with environment(**env), offline(module, fake, aio=self.aio) as guard:
            # 执行 main 并收集输出与退出码；argv 为 None 时走脚本的默认参数路径。
            code, out, err = run_main(module, argv)
        # 断言网络守卫没有记录到任何外网尝试；有的话测试失败并提示脚本试图联网。
        self.assertEqual(guard.attempts, [], "the script tried to reach the network")
        # 断言假服务没有收到无路由的请求；有的话说明脚本调用了模拟服务未覆盖的接口。
        self.assertEqual(fake.unexpected, [], "the script sent a request that the fake has no route for")
        # 把结果打成一个 Run 对象返回，供测试继续断言退出码、输出内容与请求明细。
        return Run(code, out, err, fake, guard)

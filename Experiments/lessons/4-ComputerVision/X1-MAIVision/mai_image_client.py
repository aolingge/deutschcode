"""A small, readable client for the MAI image generations and edits APIs.

Written for the course from the public API description in
https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-mai-image
It only uses `requests`, so every step is visible to a beginner.

Live status: on 2026-12-11 `generate` and `edit` were run with Microsoft Entra
ID against one MAI image deployment. API-key sign-in, content-filter errors and
redirects were only tested against a local fake server.
"""

# 标准库 base64：用于解码服务端返回的图片——响应 JSON 里的 b64_json 是 base64 编码的 PNG 字节。
import base64
# 标准库 io：用 io.BytesIO 把字节流包装成“类文件对象”，交给 Pillow 校验 PNG 是否完好。
import io
# 标准库 os：读取环境变量、判断某对象是否为路径类型（os.PathLike）。
import os
# dataclass 装饰器：自动生成 __init__、__repr__ 等，用来简洁地定义 Limits 和 ImageBudget 这类“数据类”。
from dataclasses import dataclass
# urlparse：把 MAI_ENDPOINT 拆成协议（scheme）、主机（netloc/hostname）、路径（path），用来校验地址格式。
from urllib.parse import urlparse

# requests：本模块唯一的第三方 HTTP 库，用它向 MAI 服务发 POST 请求（JSON 或多部分表单）。
import requests
# Pillow 的 Image：只用来 verify() 检查服务端返回的 PNG 是否损坏，不负责下载或生成。
from PIL import Image

# Microsoft Entra ID 的访问令牌作用域：请求 Azure 认知服务（cognitiveservices.azure.com）的 .default scope，用它换取 Bearer token。
TOKEN_SCOPE = "https://cognitiveservices.azure.com/.default"
# PNG 魔数（文件头 8 个字节）：合法 PNG 都以它开头，用来识别格式，并防止把非图片数据当图片返回。
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# JPEG 魔数（文件头前 3 个字节 0xFF 0xD8 0xFF）：用来识别参考图是不是 JPEG。
JPEG_SIGNATURE = b"\xff\xd8\xff"


# MAIError：本模块“故意抛出”的所有错误的基类（继承 Exception）。调用方可以统一 except MAIError 捕获自定义异常，与网络/编程底层异常区分开。
class MAIError(Exception):
    """Base class for every error this module raises on purpose."""


# MAIConfigError：配置或参数错误（缺环境变量、尺寸非法、提示词为空、参考图数量/格式不对等）。抛出它时还没有发出任何 HTTP 请求，不会消耗预算。
class MAIConfigError(MAIError):
    """A setting is missing or invalid. Nothing was sent."""


# MAIRequestError：服务端返回错误状态码，或返回内容不符合预期时抛出；额外带 status 和 message 两个属性，便于调用方按状态码处理。
class MAIRequestError(MAIError):
    """The service answered with an error status."""

    # 构造函数：保存 HTTP 状态码 status 与错误说明 message，并把 'HTTP 状态码: 消息' 作为异常文本传给父类，打印异常时就能一眼看到原因。
    def __init__(self, status, message):
        # super().__init__(...) 把可读的错误文本交给 Exception 基类（str(error) 会得到 'HTTP 400: ...' 这样的字符串）。
        super().__init__(f"HTTP {status}: {message}")
        # 保存状态码，测试与调用方可以按 error.status 判断（如 429）。
        self.status = status
        # 保存服务端返回的原始错误消息，便于排查问题。
        self.message = message


# MAIContentFilterError：内容过滤错误——服务端因安全策略拒绝了提示词或图片。继承 MAIRequestError，所以也能被当作普通请求错误捕获。
class MAIContentFilterError(MAIRequestError):
    """The service refused the prompt or image for safety reasons."""


# MAIRateLimitError：限流错误（HTTP 429）——单位时间请求太多。继承 MAIRequestError；客户端不会自动重试，而是提示需要等待的秒数。
class MAIRateLimitError(MAIRequestError):
    """HTTP 429: too many requests per minute. Wait before trying again."""


# MAIBudgetError：本地预算用完错误——请求根本还没发出，所以不会产生任何云端调用。
class MAIBudgetError(MAIError):
    """The lab image budget is used up. Nothing was sent."""


# Limits 数据类：尺寸约束。默认值取文档中最严格的规则，因此对任何 MAI 图像部署都安全；frozen=True 表示创建后不可修改（防止误改规则）。
@dataclass(frozen=True)
class Limits:
    """Size rules. The defaults are the strictest rules in the documentation,
    so they are safe for every MAI image deployment."""

    # min_side=768：图片的宽和高都至少要有 768 像素。
    min_side: int = 768
    # max_pixels=1,048,576：宽×高的总像素上限，1,048,576 正好等于 1024×1024。
    max_pixels: int = 1_048_576  # 1024 x 1024
    # max_edit_images=5：一次编辑请求最多能附带 5 张参考图。
    max_edit_images: int = 5


# ImageBudget 数据类：本地计数器，记录已请求的图片数，防止实验超出计划；max_images 默认 10 张，used 默认 0。
@dataclass
class ImageBudget:
    """Counts requests so a lab cannot spend more than you planned."""

    # max_images=10：允许的最大出图次数。
    max_images: int = 10
    # used=0：已经消耗的次数，每次真正发起生成/编辑请求前加 1。
    used: int = 0

    # spend()：在真正发请求前调用——如果已用次数达到上限就抛 MAIBudgetError（不扣次数）；否则 used 加 1，占用一个名额。
    def spend(self):
        # 已经用完额度（used 达到或超过 max_images）→ 拒绝本次请求。
        if self.used >= self.max_images:
            # 抛出 MAIBudgetError，消息里带上上限值，并提醒：确实需要更多图时要显式调高 max_images。
            raise MAIBudgetError(
                f"Budget of {self.max_images} images is used up. "
                "Raise it on purpose if you really want more."
            )
        # 额度没用完：占用一个名额，used 加 1。
        self.used += 1

    # refund()：把刚占用的一次额度退回去。用于请求最终没有产出图片的情况（如 429 限流），保证预算不被白白扣掉。
    def refund(self):
        """Give one image back after a request that produced no image."""
        # used 减 1；用 max(0, ...) 保证不会变成负数（即使被多退一次也安全）。
        self.used = max(0, self.used - 1)


# validate_size(width, height, limits=Limits())：在发任何请求之前校验宽高是否满足 Limits——每边 ≥ min_side 且总像素 ≤ max_pixels；不满足就抛 MAIConfigError，避免浪费一次云端调用。
def validate_size(width, height, limits=Limits()):
    """Raise MAIConfigError before any request if the size breaks a rule."""
    # 检查最短边：宽或高只要有一个小于 min_side（默认 768）就报错。
    if width < limits.min_side or height < limits.min_side:
        # 抛出配置错误，消息里写清规则（每边至少多少像素）以及实际传入的尺寸。
        raise MAIConfigError(
            f"width and height must each be at least {limits.min_side} pixels "
            f"(got {width}x{height})."
        )
    # 再检查总像素：宽×高超过上限（默认 1,048,576）也要拒绝，例如 1024×1536 就超出。
    if width * height > limits.max_pixels:
        # 抛出配置错误，写明总像素上限与实际的宽×高。
        raise MAIConfigError(
            f"width x height must be at most {limits.max_pixels} pixels "
            f"(got {width * height})."
        )


# MAIImageClient：MAI 图像客户端，封装两类调用——/mai/v1/images/generations（文本生成图片，JSON 请求体）和 /mai/v1/images/edits（基于参考图编辑，multipart/form-data 表单）。
class MAIImageClient:
    """Calls /mai/v1/images/generations (JSON) and /mai/v1/images/edits (multipart)."""

    # 构造函数：保存服务地址 endpoint、部署名 deployment、请求头生成函数 headers_factory、尺寸规则 limits、预算 budget 和超时秒数 timeout。headers_factory 延迟到每次请求时才调用，便于动态获取/刷新 Bearer token。
    def __init__(self, endpoint, deployment, headers_factory, limits=Limits(),
                 budget=None, timeout=120):
        # 去掉 endpoint 末尾的斜杠，避免后面拼接时出现双斜杠 URL。
        self.endpoint = endpoint.rstrip("/")
        # 保存部署名 deployment——它对应请求体里的 model 字段，即你在 Azure 上给模型部署起的名字。
        self.deployment = deployment
        # 保存“生成鉴权请求头”的函数，例如返回 {'api-key': ...} 或 {'Authorization': 'Bearer ...'}；每次请求时现调现用。
        self._headers_factory = headers_factory
        # 保存尺寸规则对象（默认 Limits()），generate/edit 时都会用它校验尺寸/参考图数量。
        self.limits = limits
        # 保存预算对象；调用方不传就新建一个默认的 ImageBudget()（10 张），保证始终有预算上限。
        self.budget = budget if budget is not None else ImageBudget()
        # 保存 HTTP 超时时间（秒，默认 120），防止网络卡住时无限等待。
        self.timeout = timeout
        # 默认认证方式标记为 'custom'；用 client_from_environment 创建时会被改成 'API key' 或 'Microsoft Entra ID'，方便在 Notebook 里打印确认。
        self.auth_method = "custom"

    # generate(prompt, width=1024, height=1024)：根据文本提示词生成一张图片，返回 PNG 字节。默认 1024×1024——这是总像素上限下最大的正方形尺寸。
    def generate(self, prompt, width=1024, height=1024):
        """Return PNG bytes for a text prompt."""
        # 先检查提示词：空字符串或只有空格时直接报错——这种请求发出去只会浪费预算。
        if not prompt.strip():
            # 抛出配置错误，此时还没有消耗预算。
            raise MAIConfigError("The prompt is empty.")
        # 发请求前校验宽高（每边 ≥768、总像素 ≤上限），不合法就抛 MAIConfigError。
        validate_size(width, height, self.limits)
        # 占用 1 个预算名额；如果预算已用完，这里会抛 MAIBudgetError，请求不会发出。
        self.budget.spend()
        # 向 {endpoint}/mai/v1/images/generations 发起 HTTP POST 请求（JSON 请求体）。
        response = requests.post(
            # 生成接口的完整地址：endpoint + /mai/v1/images/generations。
            f"{self.endpoint}/mai/v1/images/generations",
            # 请求头：声明请求体是 JSON（Content-Type: application/json），并合并鉴权头（API key 或 Bearer token）。
            headers={"Content-Type": "application/json", **self._headers_factory()},
            # 请求体：model=部署名，prompt=提示词，width/height=目标尺寸（这是接口要求的最小字段集）。
            json={"model": self.deployment, "prompt": prompt,
                  "width": width, "height": height},
            # 使用配置的超时秒数，避免网络异常时程序一直挂起。
            timeout=self.timeout,
            # 禁止自动跟随重定向（allow_redirects=False）：否则 requests 可能把带 API key 的请求头转发到另一个地址，泄露凭据；遇到 3xx 会由 _raise_for_status 报错。
            allow_redirects=False,  # a redirect could carry your API key to another address
        )
        # 把响应交给 _png_or_refund：成功则返回 PNG 字节；若是 429 限流则先退还预算再把异常抛出。
        return self._png_or_refund(response)

    # _png_or_refund(response)：统一处理响应——调用 _read_png 解析 PNG；若是 429 限流（这次没出图），先把预算退回再重新抛出异常。
    def _png_or_refund(self, response):
        # 尝试解析成功响应。
        try:
            # 成功则返回 PNG 字节（_read_png 内部已校验状态码、JSON 结构、PNG 魔数和图片完整性）。
            return _read_png(response)
        # 捕获限流异常 MAIRateLimitError（HTTP 429）：这次请求没有产出图片。
        except MAIRateLimitError:
            # 把刚才 spend() 扣掉的额度退回来——被限流不该消耗预算。
            self.budget.refund()  # a 429 made no image, so it should not use up the budget
            # 原样重新抛出限流异常，让调用方知道需要等待多久再重试。
            raise

    # edit(images, prompt)：基于参考图编辑图片，返回 PNG 字节。images 可以是单个路径/字节或它们的列表；支持 PNG/JPEG，数量 1~5 张。
    def edit(self, images, prompt):
        """Return PNG bytes. `images` is a path or bytes, or a list of them (PNG or JPEG)."""
        # 检查提示词：空或纯空格直接报错。
        if not prompt.strip():
            # 抛出配置错误（还没有发出请求）。
            raise MAIConfigError("The prompt is empty.")
        # 如果只传了单张图（路径字符串、Path 对象或内存字节），就包成单元素列表，后面统一按列表处理。
        if isinstance(images, (str, bytes, os.PathLike)):
            # 统一成列表形式，后续代码只处理列表。
            images = [images]
        # 检查参考图数量：至少 1 张、最多 max_edit_images 张（默认 5 张）。
        if not 1 <= len(images) <= self.limits.max_edit_images:
            # 抛出配置错误，说明合法的数量范围。
            raise MAIConfigError(
                f"Give between 1 and {self.limits.max_edit_images} images to edit."
            )
        # files 列表：存放要上传的 multipart 表单文件项。
        files = []
        # 逐个处理参考图，number 从 1 开始，用来给上传的文件命名（image1.png、image2.jpg…）。
        for number, item in enumerate(images, start=1):
            # 如果是 bytes 就直接用（例如内存中的 PNG 字节）；否则当作路径，用 _read_file 读成二进制数据。
            data = item if isinstance(item, bytes) else _read_file(item)
            # 根据文件头魔数判断格式，返回 'png' 或 'jpeg'；其他格式直接抛 MAIConfigError。
            kind = _image_kind(data)
            # 按 requests 的 multipart 格式追加一项：字段名固定为 'image'（多张图就重复同名字段），值是 (文件名, 二进制数据, MIME 类型) 三元组。
            files.append(("image", (f"image{number}.{kind}", data, f"image/{kind}")))
        # 占用 1 个预算名额；预算不足会在发请求前抛错。
        self.budget.spend()
        # 向 {endpoint}/mai/v1/images/edits 发起 multipart/form-data 的 POST 请求。
        response = requests.post(
            # 编辑接口的完整地址。
            f"{self.endpoint}/mai/v1/images/edits",
            # 只带鉴权头；Content-Type（含 multipart 边界字符串）由 requests 根据 files 自动生成，不能手写。
            headers=self._headers_factory(),
            # 普通表单字段：model=部署名，prompt=编辑提示词，与文件项一起以 multipart 发送。
            data={"model": self.deployment, "prompt": prompt},
            # 要上传的参考图文件项。
            files=files,
            # 超时时间。
            timeout=self.timeout,
            # 同样禁止跟随重定向，保护 API key 不被转发到其他地址。
            allow_redirects=False,
        )
        # 解析响应：成功返回 PNG 字节；429 时退还预算并抛出限流异常。
        return self._png_or_refund(response)


# _read_file(path)：读取本地参考图的全部二进制内容（只读模式 'rb'）。
def _read_file(path):
    # 用 with 以只读二进制方式打开文件，用完自动关闭。
    with open(path, "rb") as handle:
        # 返回文件的完整字节内容。
        return handle.read()


# _image_kind(data)：根据文件头魔数识别参考图格式——PNG 返回 'png'，JPEG 返回 'jpeg'，否则抛 MAIConfigError。
def _image_kind(data):
    # 以 PNG 魔数开头 → 是 PNG。
    if data.startswith(PNG_SIGNATURE):
        # 返回格式名 'png'。
        return "png"
    # 以 JPEG 魔数开头 → 是 JPEG。
    if data.startswith(JPEG_SIGNATURE):
        # 返回格式名 'jpeg'。
        return "jpeg"
    # 既不是 PNG 也不是 JPEG（例如 GIF、WebP 或随便一段文本）→ 抛配置错误，避免发出无效请求。
    raise MAIConfigError("Reference images must be PNG or JPEG files.")


# _read_png(response)：把 HTTP 响应转成合法的 PNG 字节——检查状态码，从 JSON 的 data[0].b64_json 解码图片，校验 PNG 魔数并用 Pillow 验证完整性；任何异常都转成清晰的 MAIRequestError。
def _read_png(response):
    """Turn an HTTP response into PNG bytes or raise a clear error."""
    # 状态码不是 200 → 根据状态码分类抛出对应异常。
    if response.status_code != 200:
        # 调用 _raise_for_status：按状态码抛出 MAIRequestError / MAIRateLimitError / MAIContentFilterError（函数内部会 raise，不会返回）。
        _raise_for_status(response)
    # 尝试解析响应体。
    try:
        # 按接口约定取 base64 编码的图片：JSON 的 data 列表第 0 项的 b64_json 字段。
        encoded = response.json()["data"][0]["b64_json"]
        # 把 base64 文本解码回二进制 PNG；validate=True 严格检查字符是否合法，发现损坏立刻报错。
        png = base64.b64decode(encoded, validate=True)
    # 任何一步不符合预期（响应不是 JSON、缺字段、data 为空、字段类型不对、base64 非法）都统一在这里处理。
    except (ValueError, KeyError, IndexError, TypeError) as error:
        # 包装成 MAIRequestError 抛出，消息包含原始错误信息；from error 保留异常链，方便调试。
        raise MAIRequestError(
            response.status_code, f"Unexpected response format: {error!r}"
        ) from error
    # 校验解码后的数据确实以 PNG 魔数开头：防止把其他数据或错误信息当成“图片”返回。
    if not png.startswith(PNG_SIGNATURE):
        # 不是 PNG → 抛请求错误，明确说明图片数据不是 PNG。
        raise MAIRequestError(response.status_code, "The image data is not a PNG.")
    # 用 Pillow 打开并调用 verify()：检查 PNG 结构是否损坏（如字节被截断）；损坏会抛异常，不会把坏图当成功结果返回。
    Image.open(io.BytesIO(png)).verify()  # raises if the PNG is damaged
    # 全部校验通过，返回 PNG 字节。
    return png


# _raise_for_status(response)：把非 200 的 HTTP 响应转换成具体异常——3xx 重定向 → 普通请求错误；429 → 限流错误（带等待秒数提示）；带内容过滤字样的 400 → 内容过滤错误；其他 → 普通请求错误。
def _raise_for_status(response):
    # 取出 HTTP 状态码。
    status = response.status_code
    # 从响应体解析出人类可读的错误文本（不保证是 JSON，见 _error_message）。
    message = _error_message(response)
    # 3xx：服务端要求客户端去别的地址；本实验故意不跟随重定向。
    if 300 <= status < 400:
        # 抛出请求错误：说明收到了重定向、本实验不跟随重定向所以密钥不会被发到其他地址，并提示检查 MAI_ENDPOINT。
        raise MAIRequestError(
            status,
            "The service answered with a redirect. This lab does not follow redirects, "
            "so your key is never sent to another address. Check MAI_ENDPOINT.",
        )
    # 429：请求太频繁被限流。
    if status == 429:
        # 从响应头解析建议等待的秒数（可能为 None）。
        wait = _retry_seconds(response.headers)
        # 构造提示语：知道等待秒数就写 'Retry after N seconds.'，否则写 'Wait a minute and try again.'。
        hint = f" Retry after {wait} seconds." if wait else " Wait a minute and try again."
        # 抛出限流异常：消息包含等待提示和原始错误文本；上层 _png_or_refund 会退还预算。
        raise MAIRateLimitError(status, f"Too many requests.{hint} {message}".strip())
    # 以下对内容过滤错误的识别是“尽力猜测”：文档没有公开内容过滤错误的响应格式，这里用“400 + 错误文本里出现 content_filter / content filter / safety / responsible ai 等字样”来判断。
    # The article does not describe the content-filter payload, so this is a
    # best guess: a 400 whose text mentions a content or safety filter.
    # 把错误文本转成小写，便于后面做不区分大小写的子串匹配。
    lowered = message.lower()
    # 若是 400 且文本包含 content_filter、content filter、safety 或 responsible ai，就认为是内容过滤拦截。
    if status == 400 and ("content_filter" in lowered or "content filter" in lowered
                          or "safety" in lowered or "responsible ai" in lowered):
        # 抛出 MAIContentFilterError，说明提示词/图片被安全过滤拦截，并附带原始消息。
        raise MAIContentFilterError(status, f"Blocked by content filtering. {message}")
    # 其余状态码一律按普通请求错误抛出，带上状态码与服务端消息。
    raise MAIRequestError(status, message)


# _retry_seconds(headers)：从响应头计算建议等待秒数——优先读 retry-after-ms（毫秒，线上服务实际发送的头），其次 Retry-After（秒，标准头）；没有或值非法时返回 None。
def _retry_seconds(headers):
    """Seconds to wait. The live service sends `retry-after-ms`; also accept `Retry-After`."""
    # 头的值可能不是数字（float() 会抛 ValueError），所以用 try 包住统一兜底。
    try:
        # 若有 retry-after-ms 头：转成 float 毫秒数，除以 1000 变秒，四舍五入取整，且至少 1 秒。
        if headers.get("retry-after-ms"):
            # 返回毫秒头换算后的等待秒数（最小 1 秒）。
            return max(1, round(float(headers["retry-after-ms"]) / 1000))
        # 否则若存在标准 Retry-After 头（单位秒）：转成 float，四舍五入取整，至少 1 秒。
        if headers.get("Retry-After"):
            # 返回 Retry-After 对应的秒数（最小 1 秒）。
            return max(1, round(float(headers["Retry-After"])))
    # 头的值不是数字（如 'abc' 或空串）时不报错，视作没有该头。
    except ValueError:
        # 忽略无效值，继续走到最后返回 None。
        pass
    # 两个头都没有有效值 → 返回 None，调用方改用默认等待提示。
    return None


# _error_message(response)：从响应里提取错误信息——能解析成 JSON 就取 error 字段里的 code/message；不能解析（如 HTML 错误页）就返回响应文本的前 300 个字符；两种情况都限制长度，避免打印超大内容。
def _error_message(response):
    # 尝试把响应体解析成 JSON。
    try:
        # 解析响应体。
        body = response.json()
    # 不是合法 JSON。
    except ValueError:
        # 退回到纯文本，截取前 300 个字符。
        return response.text[:300]
    # 若响应是字典，取其中的 'error' 字段（没有就用整个字典）；否则直接用 body。
    error = body.get("error", body) if isinstance(body, dict) else body
    # error 是字典时，拼出 'code message' 形式的文本并去掉两端空格。
    if isinstance(error, dict):
        # 返回拼接后的错误文本。
        return f"{error.get('code', '')} {error.get('message', '')}".strip()
    # error 是其他类型（如字符串）时转成字符串并截取前 300 个字符。
    return str(error)[:300]


# client_from_environment(env=None, limits=Limits(), budget=None)：从环境变量创建配置好的客户端，或抛出 MAIConfigError 说明缺什么。读取 MAI_ENDPOINT（资源地址）、MAI_IMAGE_DEPLOYMENT（部署名，故意没有默认值）、MAI_API_KEY（可选；不设则用 Microsoft Entra ID）。env 参数便于测试时直接传字典而不改真实环境变量。
def client_from_environment(env=None, limits=Limits(), budget=None):
    """Build a client from environment variables, or raise MAIConfigError.

    MAI_ENDPOINT          resource address, https://<resource-name>.services.ai.azure.com
    MAI_IMAGE_DEPLOYMENT  the deployment name you chose (no default on purpose)
    MAI_API_KEY           optional. If it is not set, Microsoft Entra ID is used.
    """
    # env 为 None 时读取真实环境变量；测试时可以传入普通字典。
    env = os.environ if env is None else env
    # 找出必填但缺失（或只有空白字符）的环境变量名列表。
    missing = [name for name in ("MAI_ENDPOINT", "MAI_IMAGE_DEPLOYMENT")
               if not env.get(name, "").strip()]
    # 有缺失的必填变量 → 报错并点名。
    if missing:
        # 抛出配置错误：列出缺少的变量名，并提示看 README 的 'Set up' 一节。
        raise MAIConfigError(
            "Set these environment variables first: " + ", ".join(missing) + ". "
            "See the 'Set up' section of the lesson README."
        )
    # 取出 MAI_ENDPOINT 并去掉首尾空白。
    endpoint = env["MAI_ENDPOINT"].strip()
    # 用 urlparse 拆分地址，逐项校验协议、主机与路径。
    parsed = urlparse(endpoint)
    # 判断是否指向本机回环地址：只有本地测试用的假服务器允许 http，其余必须 https。
    local = parsed.hostname in ("127.0.0.1", "localhost")
    # 协议必须是 https；唯一例外是 http + 本机地址（供本地测试用）。
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        # 协议不合法 → 抛配置错误，提示地址必须以 https:// 开头。
        raise MAIConfigError("MAI_ENDPOINT must start with https://")
    # 地址必须既有主机、又不能带任何路径：只填资源地址本身，不能带 /api/projects/... 之类路径。
    if not parsed.netloc or parsed.path.strip("/"):
        # 抛出配置错误，说明 MAI_ENDPOINT 只能是资源地址（如 https://<resource-name>.services.ai.azure.com），不带路径。
        raise MAIConfigError(
            "MAI_ENDPOINT must be the resource address only, for example "
            "https://<resource-name>.services.ai.azure.com (no path)."
        )

    # 读取可选的 MAI_API_KEY；没有设置就是空字符串。
    api_key = env.get("MAI_API_KEY", "").strip()
    # 设置了 API key → 走 API key 认证。
    if api_key:
        # 内嵌的请求头生成函数：返回包含 api-key 头的字典（闭包捕获上面的 api_key 变量）。
        def headers():
            # API key 认证：请求头里带 'api-key'。
            return {"api-key": api_key}
        # 记录当前认证方式，供 Notebook 打印确认。
        auth = "API key"
    # 否则走 Microsoft Entra ID（Azure 身份）认证。
    else:
        # 创建 Bearer token 的请求头生成函数（只有真正发请求时才去获取令牌）。
        headers = _entra_headers_factory()
        # 记录认证方式为 'Microsoft Entra ID'。
        auth = "Microsoft Entra ID"
    # 创建 MAIImageClient：传入清理后的 endpoint、部署名、认证头生成函数，以及尺寸规则 limits 和预算 budget。
    client = MAIImageClient(endpoint, env["MAI_IMAGE_DEPLOYMENT"].strip(), headers,
                            limits=limits, budget=budget)
    # 把实际认证方式写回客户端，Notebook 里可以打印 client.auth_method 核对。
    client.auth_method = auth
    # 返回配置好的客户端。
    return client


# _entra_headers_factory()：创建一个用 Microsoft Entra ID（Azure 身份）获取 Bearer token 的请求头生成函数；只有真正发请求时才会去要令牌。
def _entra_headers_factory():
    # 尝试导入可选依赖 azure-identity。
    try:
        # DefaultAzureCredential 会自动尝试本机已登录的 Azure 身份；get_bearer_token_provider 把凭据包装成“调用时返回访问令牌”的函数。
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    # 没有安装 azure-identity。
    except ImportError as error:
        # 抛出配置错误：提示安装 azure-identity（pip install -r requirements.txt）以使用 Entra ID 登录，或改设 MAI_API_KEY；from error 保留原始导入错误链。
        raise MAIConfigError(
            "Install azure-identity (pip install -r requirements.txt) to sign in "
            "with Microsoft Entra ID, or set MAI_API_KEY."
        ) from error
    # 创建 token 提供函数：每次调用都会拿到（需要时自动刷新）指定 scope 的访问令牌。
    provider = get_bearer_token_provider(DefaultAzureCredential(), TOKEN_SCOPE)

    # 内嵌的请求头生成函数：每次请求时现取 Bearer token 并放进 Authorization 头；token 过期时 provider 会自动刷新。
    def headers():
        # 返回标准 Bearer 认证头：'Bearer ' + 访问令牌。
        return {"Authorization": f"Bearer {provider()}"}
    # 返回这个请求头生成函数给 client_from_environment 使用。
    return headers

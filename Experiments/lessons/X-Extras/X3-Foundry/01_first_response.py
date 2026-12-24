"""01 - Your first hosted response.

Live-validated against a Foundry project with a GlobalStandard gpt-5.4-mini deployment, 2026-12-11
(a native deployment only; see README.md, "What We Tested, and What We Did Not"). The offline tests in
tests/ check the request it builds against a fake, in-process transport.

What it does:
  1. reads FOUNDRY_PROJECT_ENDPOINT and FOUNDRY_MODEL_DEPLOYMENT (there is no default for either),
  2. signs in with DefaultAzureCredential (your `az login` session; no API key),
  3. asks your project what the deployment name stands for (a read-only lookup) and prints it,
  4. sends ONE short, synthetic prompt to the Responses API of your Foundry project,
  5. prints the answer, the latency and the token counts, when the service reports them.

Cost: one small request (a few dozen tokens), billed to your Azure subscription, plus one free,
read-only lookup. Run it:  python 01_first_response.py
"""

# 导入说明：sys 用于把失败信息写到标准错误（stderr）；time 用高精度计时器测量请求耗时。
import sys
import time

# 从同目录的 foundry_common 复用配置名、退出码、提示词和错误解释逻辑。
# 这个公共模块本身不联网，也只在真正需要时才导入 Azure SDK，所以下面的导入不会触发任何请求。
from foundry_common import (
    BANNER,
    CONNECTION_NOTE,
    DEPLOYMENT_VARIABLE,
    ENDPOINT_VARIABLE,
    EXIT_FAILED,
    EXIT_OK,
    FIRST_PROMPT,
    describe_deployment,
    exit_for_missing_package,
    explain_failure,
    is_connection_reference,
    printable,
    require_env,
    require_supported_python,
    response_problem,
    tokens_from_usage,
)

# 云端 SDK 是可选依赖：azure.ai.projects 提供 Foundry 项目客户端，azure.identity 用你的 az login 登录态换取令牌。
# 这里只“导入”客户端类，不会发网络请求；缺少包时换成一句初学者能照着做的安装提示，而不是长串 traceback。
try:
    from azure.ai.projects import AIProjectClient
    from azure.identity import DefaultAzureCredential
except ImportError as error:
    exit_for_missing_package(error)


# 函数说明：用只读查询问 Foundry 项目“这个部署名背后到底是什么模型”。
# 输入：project 是 AIProjectClient；deployment 是环境变量里的部署名（也可能是“<连接名>/<模型名>”形式）。
# 输出：一段可直接打印的说明文字。查不到或没权限都不是致命错误——仍然返回“身份未核实”的说明，
#       后面真正发提示词才是对部署是否可用的检验；整个函数不会尝试其它部署。
def look_up_deployment(project, deployment: str) -> str:
    """Ask the project what the deployment name stands for. A failed lookup is reported, not fatal."""
    # 带斜杠的名字表示“经过项目连接（connection）引用模型”，不是原生部署名；此时不向服务端查询，直接返回说明。
    if is_connection_reference(deployment):
        return CONNECTION_NOTE
    # 真正的网络读取只有这一处：deployments.get 是只读查询，不计入模型调用费用。
    try:
        return describe_deployment(deployment, project.deployments.get(name=deployment))
    # 任何异常（404/401/网络错误等）都在这里转成“未核实”文字，避免查部署失败就把整次实验中断。
    except Exception as error:
        return describe_deployment(deployment, error=error)


# 主流程：检查运行环境 → 读取两项环境变量 → 只读查询部署 → 发一次云端 Responses 请求 → 打印结果。
# 返回值是退出码：0 成功，1 失败（调用/响应异常），2 未配置好（Python 版本或环境变量问题）。
# 云端交互边界：只有 client.responses.create 这一行会真正调用付费模型；查询部署是免费的只读请求。
def main() -> int:
    # 先打印实验边界声明：哪些环境实测过、哪些没有，避免把结果当成对所有模型/连接的承诺。
    print(BANNER)
    # 限制 Python 3.11–3.14；版本不对时以退出码 2 结束，因为后面依赖的 SDK 只在这些版本上验证过。
    require_supported_python()
    # 两项配置都没有默认值：endpoint 是 Foundry 项目地址，deployment 是你在项目里给部署起的名字（不是模型名本身）。
    # require_env 发现为空会打印提示并以退出码 2 结束，防止误连到别人的或错误的项目。
    endpoint = require_env(ENDPOINT_VARIABLE)
    deployment = require_env(DEPLOYMENT_VARIABLE)

    # 下面三个上下文管理器按顺序准备资源，退出 with 块时会自动关闭（即使中途异常）：
    # 1) DefaultAzureCredential 复用你本机 az login 的登录态，不使用 API Key；
    # 2) AIProjectClient 绑定项目和凭证；
    # 3) get_openai_client() 返回一个已指向该项目 /openai/v1 路由、并会自动带认证头的 OpenAI 客户端。
    try:
        with (
            DefaultAzureCredential() as credential,
            AIProjectClient(endpoint=endpoint, credential=credential) as project,
            # An OpenAI client that already points at your project's /openai/v1 route and signs in for you.
            project.get_openai_client() as client,
        ):
            # 先做免费的只读部署查询并打印；失败也只影响这行说明，不影响下面的正式请求。
            print(look_up_deployment(project, deployment))
            # 计时只包住模型请求本身；首次调用可能还要获取登录令牌，所以延迟里可能包含首次登录开销。
            started = time.perf_counter()
            # 唯一一次付费模型调用：把 FIRST_PROMPT 作为输入发给部署名为 deployment 的模型。
            # 只指定这一个部署，不写回退模型/连接；服务报错时下面直接失败，不会悄悄换别的模型重试。
            response = client.responses.create(model=deployment, input=FIRST_PROMPT)
            seconds = time.perf_counter() - started
    # 认证失败、HTTP 4xx/5xx、网络超时等都会落到这里；explain_failure 给出简短原因且不回显 endpoint 或响应原文。
    except Exception as error:
        print(explain_failure(error, deployment), file=sys.stderr)
        return EXIT_FAILED

    # 检查“最终响应”：状态必须是 completed 且 output_text 非空，否则视为没有可用答案（只有工具调用中的中间响应才没有文本）。
    problem = response_problem(response)
    if problem:
        print(f"No usable answer: {problem}.", file=sys.stderr)
        return EXIT_FAILED

    # 用量字段可能缺失：tokens_from_usage 只读取服务真正上报的数字，返回 None 表示“服务没报”，绝不估算。
    input_tokens, output_tokens = tokens_from_usage(getattr(response, "usage", None))
    # 默认文案用于服务未上报 token 的情况；两个数都拿到时才显示“输入 in, 输出 out”。
    tokens = "not reported by the service"
    if input_tokens is not None and output_tokens is not None:
        tokens = f"{input_tokens} in, {output_tokens} out"
    # 打印可读结果。printable 会把控制字符替换成 ? 并截断超长文本，防止模型输出里的终端转义序列干扰屏幕。
    print(f"Prompt:  {FIRST_PROMPT}")
    # 去掉首尾空白后展示回答；模型名最多显示 80 个字符，延迟保留两位小数。
    print(f"Answer:  {printable(response.output_text.strip())}")
    print(f"Model:   {printable(response.model, 80)}")
    print(f"Latency: {seconds:.2f} s (one request; the first sign-in is included)")
    print(f"Tokens:  {tokens}")
    # 全部步骤成功完成，返回退出码 0。
    return EXIT_OK


# 脚本入口：只有直接运行本文件时才执行 main；返回值交给 SystemExit 变成进程退出码（便于脚本和测试判断成败）。
if __name__ == "__main__":
    raise SystemExit(main())

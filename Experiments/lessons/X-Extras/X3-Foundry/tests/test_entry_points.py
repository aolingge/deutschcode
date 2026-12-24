"""Run each script as a real program, with no settings, to prove it stops early and says why.

OFFLINE TESTS: these tests never contact a Microsoft Foundry project. Each script is started in its own
process with the FOUNDRY_* settings removed, so it must stop before it signs in or sends anything. A dead local
proxy is also set, so that a request that slipped through would fail on this machine instead of leaving it.

Importing the Azure and OpenAI packages is slow the first time (a few seconds on a warm machine, up to a minute
on a cold one), so the processes are started together.
"""

# 本文件测试 4 个实验入口脚本（01_first_response、03_prompt_agent、04_agent_framework、05_agent_skill）的启动前配置校验。
# 测试目标：全程离线、不调用任何模型，只证明脚本缺少必要配置时会在发请求之前停下并说清原因。
# 做法：把入口脚本当成真正的独立程序启动，清空 FOUNDRY_/AZURE_ 环境变量，并把代理指向本机没人监听的端口。
# 这样万一脚本没有拦住、真的尝试发请求，也会在本机立刻连接失败，不会把数据发到云端。
# 验证的是“配置缺失时的退出码、错误提示和输出内容”，不是模型回答质量。
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _support as support  # noqa: E402
import foundry_common as fc  # noqa: E402

# 四个入口脚本的相对文件名；它们都放在 lessons/X-Extras/X3-Foundry/ 目录下。
# 以后改脚本名或增删入口脚本，需要同步维护这个元组，否则测试会漏掉或找不到对应脚本。
SCRIPTS = ("01_first_response.py", "03_prompt_agent.py", "04_agent_framework.py", "05_agent_skill.py")
# “断网保险丝”：指向本机回环地址的 9 端口。通常没有程序监听这个端口，连接会被立刻拒绝。
# 把它设为 HTTP(S)_PROXY/ALL_PROXY 后，任何漏网的联网请求都会失败在本机，而不是真的访问外网。
DEAD_PROXY = "http://127.0.0.1:9"  # nothing listens on port 9
# 单个脚本子进程最多等 300 秒。首次导入 Azure/OpenAI SDK 比较慢，冷启动可能接近一分钟，所以留足余量。
TIMEOUT_SECONDS = 300


# 构造一个“干净”的子进程环境：复制当前环境，但删除所有 FOUNDRY_ 和 AZURE_ 前缀的变量。
# 参数 **extra：测试想额外设置的环境变量，例如只设置 FOUNDRY_PROJECT_ENDPOINT，用来模拟“只配置了一半”。
# 返回值：一个新的字典，可直接传给 subprocess；不会修改父测试进程的 os.environ。
def clean_environment(**extra):
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("FOUNDRY_", "AZURE_"))}
# 强制子进程用 UTF-8 读写（避免 Windows 管道中文乱码）；PYTHONDONTWRITEBYTECODE=1 避免在实验目录生成 __pycache__。
# HTTP_PROXY、HTTPS_PROXY、ALL_PROXY 全部指向 DEAD_PROXY，让断网保险丝生效。
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        HTTP_PROXY=DEAD_PROXY,
        HTTPS_PROXY=DEAD_PROXY,
        ALL_PROXY=DEAD_PROXY,
    )
# 最后写入调用方指定的额外变量，覆盖上面的默认值；例如把 FOUNDRY_PROJECT_ENDPOINT 设为测试用的假端点。
    env.update(extra)
# 返回这份新的环境变量字典，原 os.environ 保持不变。
    return env


# 以独立子进程启动一个入口脚本。
# 参数 script：SCRIPTS 里的脚本文件名；env：clean_environment() 构造好的环境字典。
# 返回值：Popen 对象；调用方之后用 communicate() 取退出码、标准输出和标准错误。
def start(script, env):
        # 中文补充：工作目录故意设成实验文件夹的上一级而不是脚本所在目录，用来验证脚本不依赖“从哪个目录运行”。
    # The working directory is NOT the lesson folder: a script must not depend on where it is started from.
# 用当前测试解释器启动脚本；stdin 接空设备防止等待输入，stdout/stderr 用管道收集并按 UTF-8 解码成文本。
    return subprocess.Popen(
        [sys.executable, str(support.EXTRA_DIR / script)],
        cwd=support.EXTRA_DIR.parent,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


# 测试类：一次性启动 4 个脚本 × 2 种缺配置场景 = 8 个子进程，再逐个断言退出码和提示信息。
# 分批启动、统一等待，可以让耗时的 SDK 导入并行进行，也最接近用户直接运行脚本的真实方式。
class EntryPointTests(unittest.TestCase):
    # 类属性 results：缓存每个场景的 (退出码, 标准输出, 标准错误)，键为 (脚本文件名, 场景名)，供下面的测试方法共享。
    # 放在类属性里是因为 unittest 每个测试方法都会新建实例，只有类属性能在方法之间保留 setUpClass 的结果。
    results: dict = {}

    # setUpClass 在整个测试类开始前只执行一次（unittest 约定）：准备两种缺配置场景并并行启动 8 个子进程。
    # 场景 1 “nothing set”：所有 FOUNDRY_/AZURE_ 变量都不设置；场景 2 “only the endpoint set”：只设置端点。
    @classmethod
    def setUpClass(cls):
        # 两种场景的环境字典：完全清空配置，以及只给端点、故意不给模型部署名。
        scenarios = {
            "nothing set": clean_environment(),
            "only the endpoint set": clean_environment(FOUNDRY_PROJECT_ENDPOINT=support.ENDPOINT),
        }
        # 字典推导式：对 4 个脚本 × 2 个场景分别调用 start()，一次启动全部 8 个子进程（并行导入 SDK 更快）。
        # started 的键是 (脚本文件名, 场景名)，值是 Popen 对象。
        started = {(script, name): start(script, env) for script in SCRIPTS for name, env in scenarios.items()}
        # 依次等待每个子进程结束并收集输出；如果某个进程卡住超过 300 秒，就 kill 它并把超时提示拼进 stderr。
        for key, process in started.items():
            try:
                out, err = process.communicate(timeout=TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                out, err = process.communicate()
                err = f"TIMED OUT after {TIMEOUT_SECONDS} s\n{err}"
        # 把 (退出码, 标准输出, 标准错误) 存进类级 results，供下面两个测试方法按场景取用。
            cls.results[key] = (process.returncode, out, err)

    # 测试 1：什么配置都没有时，4 个脚本都必须以退出码 2 提前退出，并明确指出缺失 FOUNDRY_PROJECT_ENDPOINT。
    # 退出码 2 是这些脚本约定的“配置错误”；不能抛出未捕获异常（stderr 不应出现 Traceback）。
    # 同时 stdout 应只打印“真实联网验证”的横幅 BANNER，不能提前输出回答或其他内容。
    def test_without_any_setting_each_script_exits_2_and_names_the_endpoint_variable(self):
        # 用 subTest 逐个脚本检查：某个脚本失败时错误能定位到具体文件名，同时其余脚本继续检查。
        for script in SCRIPTS:
            with self.subTest(script=script):
                # 取出该脚本在“完全没设置”场景下的退出码、标准输出和标准错误。
                code, out, err = self.results[(script, "nothing set")]
                # 断言 1：退出码必须是 2（配置缺失），不能是 0 或 1；失败时把 stderr 作为说明信息带出来方便排查。
                self.assertEqual(code, 2, err)
                # 断言 2：stderr 必须点名缺失的环境变量 FOUNDRY_PROJECT_ENDPOINT，让初学者知道该设置哪一个。
                self.assertIn("FOUNDRY_PROJECT_ENDPOINT is not set", err)
                # 断言 3：stderr 里不能出现 Traceback——这是预期内的配置校验，而不是程序崩溃。
                self.assertNotIn("Traceback", err)
                # 断言 4：stdout 只允许出现“联网验证”横幅 BANNER（去掉首尾空白后比较），不能有提前打印的多余内容。
                self.assertEqual(out.strip(), fc.BANNER, "only the live-validation banner is printed")

    # 测试 2：只设置端点时，脚本应继续检查下一个必填项——模型部署名 FOUNDRY_MODEL_DEPLOYMENT。
    # 关键要求：脚本不能私自给部署名提供默认值，必须明确告诉用户“没有默认值，需要自己设置”。
    # 安全要求：端点地址可能含内部信息，stdout/stderr 都不能回显端点的值。
    def test_with_only_the_endpoint_each_script_asks_for_the_deployment_name_and_offers_no_default(self):
        # 逐个脚本检查“只设置端点”场景；subTest(script=script) 让失败报告能指出是哪个脚本。
        for script in SCRIPTS:
            with self.subTest(script=script):
                # 取出该脚本在“只设置端点”场景下的退出码、标准输出和标准错误。
                code, out, err = self.results[(script, "only the endpoint set")]
                # 断言 1：仍然必须用退出码 2 提前退出，而不是带着不完整的配置尝试联网。
                self.assertEqual(code, 2, err)
                # 断言 2：stderr 必须明确指出缺少 FOUNDRY_MODEL_DEPLOYMENT。
                self.assertIn("FOUNDRY_MODEL_DEPLOYMENT is not set", err)
                # 断言 3：必须说明“这个实验没有为它提供默认值”，避免用户误以为脚本会自动猜一个模型名。
                self.assertIn("this extra has no default for it", err)
                # 断言 4：stderr 不能出现 Traceback，说明是主动校验而不是异常崩溃。
                self.assertNotIn("Traceback", err)
                # 断言 5：把 stdout 和 stderr 拼起来检查，绝不能出现端点 URL 原文，避免把配置细节泄露到日志。
                self.assertNotIn(support.ENDPOINT, out + err, "the endpoint is never echoed")
                # 断言 6：stdout 仍然只允许出现“联网验证”横幅 BANNER。
                self.assertEqual(out.strip(), fc.BANNER)


# 直接运行本文件（python test_entry_points.py）时执行 unittest 主入口；被 pytest/unittest 发现时不会走这里。
if __name__ == "__main__":
    unittest.main()

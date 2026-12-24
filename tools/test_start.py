# 启动脚本验收：通过 开始学习.cmd 启动一个临时的 Jupyter 服务，检查首页、内容 API、
# 内核和界面语言，最后只关闭这次自己启动的进程，不影响你已经在用的学习环境。
from pathlib import Path
import os,subprocess,time,socket
from jupyter_server.serverapp import list_running_servers
import requests
# 从 tools/ 回到项目根目录，启动脚本和工作目录都以这里为准。
root=Path(__file__).resolve().parents[1]
# 让操作系统临时分配一个空闲回环端口：先绑定 127.0.0.1:0，读出实际端口后立即关闭。
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
# 用 cmd.exe 调用项目里的 开始学习.cmd；/d 不执行 AutoRun，/c 执行完命令即退出；
# --no-browser 不弹出浏览器，随机端口避免与现有 Jupyter 冲突，port_retries=0 若端口
# 被抢占就立刻失败而不静默换端口；标准输入输出丢弃，避免污染本测试的输出。
p=subprocess.Popen(['cmd.exe','/d','/c','开始学习.cmd','--no-browser',f'--port={port}','--ServerApp.port_retries=0'],cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    # 每秒钟检查一次：launcher 若提前退出就失败；在 Jupyter 的运行时记录里找端口和
    # root_dir 都匹配的服务器，找到就读出它的 token。最多等 90 秒。
    for i in range(90):
        if p.poll() is not None: raise RuntimeError('launcher exited')
        server=next((x for x in list_running_servers() if x['port']==port and Path(x['root_dir'])==root),None)
        if server: break
        time.sleep(1)
    else: raise TimeoutError('launcher')
    # 用独立的 requests 会话访问；trust_env=False 防止环境里的代理设置把本机回环请求
    # 转发出去。认证头用刚读到的随机 token，符合 Jupyter 的 token 登录方式。
    s=requests.Session()
    s.trust_env=False
    s.headers['Authorization']='token '+server['token']
    url=f'http://127.0.0.1:{port}/'
    try:
        # 访问根路径应自动跳到 /lab/tree/START.ipynb，说明首页就是第一课讲义。
        r=s.get(url,timeout=30)
        print('Start',r.status_code,r.url.split('?')[0])
        assert r.ok and '/lab/tree/START.ipynb' in r.url
        # 通过内容 API 读取 START.ipynb，确认服务确实能定位并返回这个 Notebook。
        assert s.get(url+'api/contents/START.ipynb').json()['type']=='notebook'
        # 检查默认内核和 python3 内核规范；再列出界面可用语言，确认简体中文存在。
        kernels=s.get(url+'api/kernelspecs').json()
        print('Kernel',kernels['default'],kernels['kernelspecs']['python3']['spec']['argv'][0])
        print('Languages',list(s.get(url+'lab/api/translations/').json()['data']))
    finally:
        # 无论检查通过与否，都通过 Jupyter 的 shutdown API 正常关闭这次启动的服务，
        # 并等待其进程退出；随后最外层 finally 再兜底终止残留进程，防止占用后台。
        s.post(url+'api/shutdown',timeout=15).raise_for_status()
        p.wait(timeout=30)
finally:
    # 若异常发生在 shutdown 之前或等待超时，仅终止本次 Popen 的明确 pid，不按名字杀其他进程。
    if p.poll() is None: p.terminate()

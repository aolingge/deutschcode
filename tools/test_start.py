from pathlib import Path
import os,subprocess,time,socket
from jupyter_server.serverapp import list_running_servers
import requests
root=Path(__file__).resolve().parents[1]
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
p=subprocess.Popen(['cmd.exe','/d','/c','开始学习.cmd','--no-browser',f'--port={port}','--ServerApp.port_retries=0'],cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for i in range(90):
        if p.poll() is not None: raise RuntimeError('launcher exited')
        server=next((x for x in list_running_servers() if x['port']==port and Path(x['root_dir'])==root),None)
        if server: break
        time.sleep(1)
    else: raise TimeoutError('launcher')
    s=requests.Session()
    s.trust_env=False
    s.headers['Authorization']='token '+server['token']
    url=f'http://127.0.0.1:{port}/'
    try:
        r=s.get(url,timeout=30)
        print('Start',r.status_code,r.url.split('?')[0])
        assert r.ok and '/lab/tree/START.ipynb' in r.url
        assert s.get(url+'api/contents/START.ipynb').json()['type']=='notebook'
        kernels=s.get(url+'api/kernelspecs').json()
        print('Kernel',kernels['default'],kernels['kernelspecs']['python3']['spec']['argv'][0])
        print('Languages',list(s.get(url+'lab/api/translations/').json()['data']))
    finally:
        s.post(url+'api/shutdown',timeout=15).raise_for_status()
        p.wait(timeout=30)
finally:
    if p.poll() is None: p.terminate()

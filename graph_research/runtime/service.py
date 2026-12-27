"""Operate only a verified station-owned GraphResearch vLLM service, between jobs."""
from pathlib import Path
import os,signal,subprocess,sys,time,urllib.request,json

root=Path(__file__).resolve().parents[1]
def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(') ')[1][0] != 'Z'
    except FileNotFoundError:return False
def stop(port):
    name=root/f'runs/gr2/service{port}.pid'
    if not name.exists():return
    pid=int(name.read_text())
    if not alive(pid):return
    path=Path(f"/proc/{pid}")
    cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    if not (path.stat().st_uid==os.getuid() and (path/'cwd').resolve()==root and
            'vllm.entrypoints.openai.api_server' in cmd and f'--port {port} ' in cmd and
            f'{root}/private/gr2/models/' in cmd):
        raise ValueError('Unexpected process identity, not stopping')
    os.kill(pid,signal.SIGTERM)
    for i in range(120):
        if not alive(pid):break
        time.sleep(1)
    if alive(pid):raise TimeoutError('service still running')
    print('stopped',port,pid,flush=True)
    time.sleep(6)
def launch(card,model,seq,window,frac,decode):
    port=18901+card
    path=root/f'logs/gr2/serve_{card}_{model}_{int(time.time())}'
    with path.open('xb') as log:
        p=subprocess.Popen(['bash','v2lab/serve.sh',str(card),model,str(window),str(seq),str(frac)],
            env=dict(os.environ,GR2_DECODE=decode),stdout=log,stderr=log,
            stdin=subprocess.DEVNULL,cwd=root,start_new_session=True)
    print('starting',p.pid,port,path.name,flush=True)
    for _ in range(180):
        if p.poll() is not None:raise RuntimeError(f'failed launch, inspect {path}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as r:
                m=json.load(r)['data'][0]
            if m['id']!=model:raise ValueError('wrong model')
            print('ready',port,m['id'],m['max_model_len'],flush=True)
            return
        except OSError:time.sleep(4)
    raise TimeoutError('launch timeout')
if __name__=='__main__':
    os.umask(0o077)
    card=int(sys.argv[1])
    assert card in [0,1]
    stop(18901+card)
    if len(sys.argv)>2:launch(card,*sys.argv[2:])

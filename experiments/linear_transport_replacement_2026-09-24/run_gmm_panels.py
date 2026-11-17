"""Consume completed GMM checkpoints on the original CPU evaluation protocol."""
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    jobs=[j for j in json.loads((HERE/'training_plan.json').read_text()) if j['gmm_metadata']]
    env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
    for job in jobs:
        name=job['id'];marker=HERE/'work/completed'/f'{name}.panel.json'
        if marker.exists():continue
        while not (HERE/'work/completed'/f'{name}.json').exists():time.sleep(20)
        with (HERE/'work/logs'/f'{name}.panel.log').open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-u',str(HERE/'replay_gmm_evaluation.py'),name],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=HERE)
        if code:raise RuntimeError(f'{name} panel failed; see log')
        marker.write_text(json.dumps({'status':'complete','completed':datetime.datetime.now().astimezone().isoformat()}),encoding='utf-8')
        print(f'COMPLETE panel {name}',flush=True)
    out=HERE/'work/results'
    header='STAGE B -- linear-transport Gaussian mixture replay\n32 tasks; K_T=5; 8 paired noise draws; device cpu\n'
    (out/'B_panel.txt').write_text(header+'\n'.join((out/f"{j['id']}.panel.txt").read_text(encoding='utf-8') for j in jobs),encoding='utf-8')
if __name__=='__main__':main()

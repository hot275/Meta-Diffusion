"""Sequential replay queue with persistent logs and explicit completion checks."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--only',nargs='*');a=ap.parse_args()
    jobs=json.loads((HERE/'training_plan.json').read_text())
    if a.only:jobs=[j for j in jobs if j['id'] in a.only]
    work=HERE/'work';logs=work/'logs';logs.mkdir(parents=True,exist_ok=True)
    status_path=work/'queue_status.json'
    state={'pid':os.getpid(),'started':now(),'jobs':{}}
    def save():
        temp=status_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(status_path)
    for job in jobs:
        name=job['id'];record=state['jobs'][name]={'status':'pending'};save()
        marker=work/'completed'/f'{name}.json'
        if marker.exists():record.update(status='complete',cached=True);save();continue
        if not job['gmm_metadata']:
            record.update(status='waiting_for_gpu',required_free_mib=12500);save()
            while True:
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if free>=12500:break
                time.sleep(20)
        record.update(status='running',started=now());save()
        cmd=[sys.executable,'-u',str(HERE/'replay_train.py'),name]
        env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
        with (logs/f'{name}.train.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=HERE,env=env)
            record['pid']=proc.pid;save();code=proc.wait()
        record.update(exit_code=code,finished=now())
        if code:
            record['status']='failed';save();print(f'FAILED {name}: see {logs/name}',flush=True);return code
        output=work/'checkpoints'/Path(job['source']).name
        if not output.is_file():
            record['status']='missing_output';save();return 2
        record.update(status='complete',checkpoint=str(output));save()
        marker.parent.mkdir(parents=True,exist_ok=True);marker.write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(f'COMPLETE {name}',flush=True)
    state['finished']=now();save();return 0
if __name__=='__main__':sys.exit(main())

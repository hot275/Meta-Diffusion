"""Persistent evaluation queue; it waits for training to release the GPU."""
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE/'work'
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def main():
    env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8'
    previous=json.loads((WORK/'evaluation_status.json').read_text()) if (WORK/'evaluation_status.json').exists() else {}
    state={'pid':os.getpid(),'status':'waiting_for_training','jobs':previous.get('jobs',{})}
    def save():
        tmp=WORK/'evaluation_status.tmp';tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');tmp.replace(WORK/'evaluation_status.json')
    save()
    while True:
        status=json.loads((WORK/'queue_status.json').read_text())
        if any(j.get('status') in ('failed','missing_output') for j in status['jobs'].values()):
            state['status']='blocked_by_training_failure';save();return 1
        if status.get('finished'):break
        time.sleep(20)
    state['status']='running';save()
    jobs=json.loads((HERE/'evaluation_plan.json').read_text())
    if (HERE/'r3_inputs/execution_plan_R3.md').exists():
        # Neither the old deployment table nor a new hyperparameter search is
        # part of R3. Keep the original frozen FT settings and do not change
        # any remaining run's arguments or experiment configuration.
        omitted={'cifar_ds3_table','A9_cifar_ft_select'}
        state['scope']='R3 existing packages only; original FT budget frozen'
        state['omitted_jobs']={name:'not required by R3; original frozen selection retained' for name in sorted(omitted)}
        jobs=[j for j in jobs if j['id'] not in omitted]
        save()
    for job in jobs:
        name=job['id'];marker=WORK/'completed'/f'{name}.eval.json'
        if marker.exists():state['jobs'][name]={**json.loads(marker.read_text()),'status':'complete','cached':True};save();continue
        assert all((WORK/'completed'/f'{dep}.json').exists() for dep in job['dependencies'])
        record=state['jobs'][name]={'status':'running','started':now()};save()
        stdout_path=WORK/'logs'/f'{name}.eval.stdout.log'
        with stdout_path.open('w',encoding='utf-8') as stdout, (WORK/'logs'/f'{name}.eval.stderr.log').open('w',encoding='utf-8') as stderr:
            cmd=[sys.executable,'-u',str(HERE/'replay_eval.py'),name]
            child=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,env=env,cwd=HERE);record['pid']=child.pid;save();code=child.wait()
        record.update(status='failed' if code else 'complete',finished=now(),exit_code=code);save()
        if code:return code
        if job['module'] not in ('cifar_full_ft','a2_refine_probe'):
            shutil.copy2(stdout_path,WORK/'results'/f'{name}.txt')
        marker.write_text(json.dumps(record,indent=2),encoding='utf-8');print(f'COMPLETE {name}',flush=True)
    # Main analytic evaluation uses the exact RNG state following its own training run.
    # R3 explicitly excludes the absent GMM deployment tables; the completed
    # calibration panels are the only GMM rerun package still required here.
    gmm_jobs=[] if (HERE/'r3_inputs/execution_plan_R3.md').exists() else json.loads((HERE/'training_plan.json').read_text())
    for job in gmm_jobs:
        if not job['gmm_metadata']:continue
        name=job['id'];marker=WORK/'completed'/f'{name}.main.json'
        if marker.exists():continue
        with (WORK/'results'/f'{name}.main.txt').open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-u',str(HERE/'replay_gmm_evaluation.py'),name,'--mode','main'],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=HERE)
        if code:state.update(status='gmm_evaluation_failed',failed=name);save();return code
        marker.write_text(json.dumps({'status':'complete','finished':now()}),encoding='utf-8')
    state.update(status='complete',finished=now());save();return 0
if __name__=='__main__':sys.exit(main())

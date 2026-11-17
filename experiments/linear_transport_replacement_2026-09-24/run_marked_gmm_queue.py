"""Serial extra GMM evaluations requested by the new main; no boundary work."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
REFERENCE_CHECKPOINTS=[f'stage1_linear_k{k}_s{s}_unrelated.pt' for k in (16,64) for s in (80000,320000)]+[f'stage1_linear_k16_s80000_related{p}.pt' for p in (.1,.25,.5,1.)]


def main():
    status={'pid':os.getpid(),'status':'waiting_for_original_evaluations','jobs':{}}
    path=HERE/'work/marked_gmm_status.json'
    def save():path.write_text(json.dumps(status,indent=2),encoding='utf-8')
    save()
    while True:
        d=json.loads((HERE/'work/evaluation_status.json').read_text())
        if d['status']=='complete':break
        if 'failed' in d['status'] or 'blocked' in d['status']:
            status.update(status='blocked_by_original_evaluation',details=d);save();return 1
        time.sleep(20)
    # Original MLP-model oracle diagnostics were explicitly retired by the authors.
    jobs=[('routes',None),('paired',None)]
    for mode,checkpoint in jobs:
        name=mode+('_'+Path(checkpoint).stem if checkpoint else '')
        output=HERE/'work/results/marked_gmm'/f'{name}.json'
        if output.exists():status['jobs'][name]={'status':'complete','cached':True};save();continue
        status.update(status='running',current=name);status['jobs'][name]={'status':'running'};save()
        cmd=[sys.executable,'-u',str(HERE/'replay_marked_gmm.py'),mode]
        if checkpoint:cmd+=['--checkpoint',checkpoint]
        with (HERE/'work/logs'/f'marked_gmm_{name}.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=HERE)
            status['jobs'][name]['pid']=child.pid;save();code=child.wait()
        status['jobs'][name].update(status='failed' if code else 'complete',exit_code=code);save()
        if code:status['status']='failed';save();return code
    status.update(status='complete',finished=datetime.datetime.now().astimezone().isoformat());save();return 0


if __name__=='__main__':sys.exit(main())

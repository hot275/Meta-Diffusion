"""Evaluate replacement checkpoints using the frozen original measurement scripts."""
import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from method_contract import PRIMARY_METHOD,configure_cifar
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('job');ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    job=next(j for j in json.loads((HERE/'evaluation_plan.json').read_text()) if j['id']==a.job)
    engine=HERE/'engines/current'
    sys.path[:0]=[str(engine/'scripts'),str(engine),str(HERE)]
    os.environ['CIFAR100_ROOT']=str(ROOT.parents[2]/'dataset/cifar-100-python')
    os.chdir(engine)
    if a.check_only:
        for dep in job['dependencies']:
            assert any(j['id']==dep for j in json.loads((HERE/'training_plan.json').read_text()))
        configure_cifar(importlib.import_module(job['module']))
        print(json.dumps(job,indent=2));return
    from domains import cifar100
    cifar100.load_cifar100.__defaults__=(os.environ['CIFAR100_ROOT'],)
    mod=importlib.import_module(job['module'])
    configure_cifar(mod)
    print('PRIMARY METHOD: linear transport without refinement (J=0); refinement is a separate ablation.',flush=True)
    capture={};grid_capture={}
    report_grid=job['id']=='E14_generation_strategies'
    if job['module']=='a2_refine_probe':
        mod.ARMS=[(label,str(HERE/'work/checkpoints'/Path(path).name)) for label,path in mod.ARMS]
    if job['module'] in ('a2_refine_probe','posthoc_controls','gen_specificity') or report_grid:
        def profile(frame,event,arg):
            if event=='return' and frame.f_code is mod.main.__code__:
                data=frame.f_locals
                if job['module']=='a2_refine_probe':capture.update(data.get('out',{}))
                elif job['module']=='posthoc_controls':
                    for key in ('per','prof_own','prof_oth'):
                        if key in data:capture[key]=data[key]
                elif job['module']=='gen_specificity':
                    capture['per_episode']=data['res']
                    capture['episodes']=[{'fid':e.get('fid'),'cor':e['cor']} for e in data['episodes']]
                    capture['real_hf']=data['real']
                elif report_grid:
                    for key in ('grid_rows','grid_real','k_grid'):grid_capture[key]=data[key]
        sys.setprofile(profile)
    sys.argv=[mod.__file__,*job['args']]
    try:mod.main()
    finally:sys.setprofile(None)
    if report_grid:
        from report_figures import render_strategy_grid
        path=next(p for p in job['outputs'] if Path(p).name=='strategy_grid.png')
        capture['reported_grid_routes']=render_strategy_grid(**grid_capture,path=path)
        capture['refinement_results_omitted']=True
    if capture:
        (HERE/'work/results'/f'{a.job}.raw.json').write_text(json.dumps(capture,indent=2,default=lambda x:x.tolist()),encoding='utf-8')
    for path in job['outputs']:assert Path(path).is_file(),f'Missing output: {path}'
    # Cross-check saved episode protocol against the old data when that exact alias exists.
    import torch
    for dep in job['dependencies']:
        sd=torch.load(HERE/'work/checkpoints'/f'{dep}_step50000.pt',map_location='cpu',weights_only=False,mmap=True)
        assert sd['config']['model']['transport_kind']=='linear'
        assert 'A.weight' in sd['transport'] and not any(k.startswith('net.') for k in sd['transport'])
    for path in job['outputs']:
        if path.endswith('.json'):
            p=Path(path);data=json.loads(p.read_text());data['transport_kind']='linear'
            if any(route in data.get('per_episode',{}) for route in ('transport','correct source + transport')):
                data['primary_method']=PRIMARY_METHOD
            previous=ROOT/'handoff/results'/p.name
            if previous.is_file() and 'per_episode' in data:
                original=json.loads(previous.read_text(encoding='utf-8'))
                for field in ('episodes','k_shots','n_samples','ddim_steps','split','m_source','nested_source','k','arm','film_mode'):
                    if field in original:assert data.get(field)==original[field],f'Changed evaluation protocol: {p.name} {field}'
            def check(value):
                if isinstance(value,dict):
                    for item in value.values():check(item)
                elif isinstance(value,list):
                    for item in value:check(item)
                elif isinstance(value,float):assert math.isfinite(value),f'Nonfinite result: {p.name}'
            check(data)
            p.write_text(json.dumps(data),encoding='utf-8')
    print(f'VERIFIED {a.job}: evaluated linear-transport checkpoint(s)',flush=True)
if __name__=='__main__':main()

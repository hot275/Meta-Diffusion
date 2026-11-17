"""Capture original GMM evaluation loops at task level for the marked manuscript.

Original budgets, task counts, route order and explicit RNG streams are retained.
Capacity/relatedness are oracle diagnostics on the original checkpoints; no claim
is made that those bypass diagnostics are new linear main-method experiments.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'work/results/marked_gmm'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('routes','paired','reference'))
    ap.add_argument('--checkpoint');ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    engine=HERE/'engines/current'
    sys.path[:0]=[str(engine/'scripts'),str(engine),str(HERE)];os.chdir(engine)
    import torch
    torch.set_num_threads(1)
    from method_contract import PRIMARY_METHOD,guard_adapt
    from affine_transport import LinearTransport
    from runner import stage1_gmm as runner
    from config.base_config import BaseConfig
    import ft_reference
    original_load=ft_reference.load
    reference=a.mode=='reference'
    ckname=a.checkpoint or 'stage1_linear_k16_s80000_unrelated.pt'
    checkpoint=(ROOT/'checkpoints'/ckname if reference else HERE/'work/checkpoints/stage1_linear_k16_s80000_unrelated.pt')
    assert checkpoint.is_file()
    def load(_,dev):
        if reference:return original_load(str(checkpoint),dev)
        ck=torch.load(checkpoint,map_location=dev,weights_only=False)
        assert ck['transport_kind']=='linear'
        cfg=BaseConfig();cfg.model.k=ck['k'];cfg.model.n_relations=4
        runner.Transport=LinearTransport
        model,enc,tr=runner.build(cfg,dev,ck['decoder'])
        for key,mod in [('model',model),('encoder',enc),('transport',tr)]:mod.load_state_dict(ck[key]);mod.eval()
        return cfg,model,enc,tr,ck
    ft_reference.load=load
    module=importlib.import_module({'routes':'final_table','paired':'paired_ci','reference':'ft_reference'}[a.mode])
    if hasattr(module,'load'):module.load=load
    module.adapt=guard_adapt(module.adapt)
    if a.check_only:
        cfg,model,enc,tr,ck=load(None,torch.device('cpu'))
        print(json.dumps({'checkpoint':str(checkpoint),'mode':a.mode,'k':ck['k'],'steps':ck['steps'],
                          'transport_kind':'original diagnostic checkpoint' if reference else ck['transport_kind'],
                          'model_state_loaded':True,'source_script':str(Path(module.__file__))}),flush=True)
        return
    # Original scripts did not record the process-level RNG for adaptation.
    # Freeze it now, leaving their explicit episode/metric seed streams intact.
    torch.manual_seed(12345)
    rows=[]
    original_score=module.score_field_error
    def score(*args,**kwargs):
        result=original_score(*args,**kwargs)
        f=sys._getframe(1);v=f.f_locals
        if a.mode=='routes':
            row={'k':v['kt'],'task_index':v['ti'],'task_id':v['b'].task.task_id,
                 'strategy':v['strat'],'score_rel_err':result['score_rel_err'],
                 'adaptation_steps':v['st'].steps_taken}
        elif a.mode=='paired':
            row={'k':v['kt'],'task_index':v['ti'],'task_id':v['batch'].task.task_id,
                 'evaluation_seed_index':v['seed'],'pair':[v['a'],v['b']],
                 'strategy':v['strat'],'score_rel_err':result['score_rel_err'],
                 'adaptation_steps':v['st'].steps_taken}
        else:
            row={'k':20,'task_index':v['ti'],'task_id':v['batch'].task.task_id,
                 'strategy':v['strat'],'score_rel_err':result['score_rel_err'],
                 'adaptation_steps':v['budget'].steps,
                 'lr_weights':v['budget'].lr_weights}
        rows.append(row)
        return result
    module.score_field_error=score
    if a.mode=='routes':
        original_sw=module.sliced_wasserstein
        def sw(*args,**kwargs):
            value=original_sw(*args,**kwargs);rows[-1]['SW2']=value;return value
        module.sliced_wasserstein=sw
    if a.mode=='paired':
        # Direct comparisons with the designated J=0 main, not a rebasing of
        # rounded contrasts against the old refined reference.
        module.PAIRS=[('transport_no_refine',r) for r in ('zero','target_only','source_reuse')]
    sys.argv=[str(Path(module.__file__)),ckname]
    module.main()
    expected={'routes':8*3*12,'paired':3*3*3*32*2,'reference':6*6}[a.mode]
    assert len(rows)==expected,(len(rows),expected)
    assert all(r['adaptation_steps']==0 for r in rows if r['strategy']=='transport_no_refine')
    proof={'mode':a.mode,'checkpoint':str(checkpoint),
           'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
           'primary_method':None if reference else PRIMARY_METHOD,'rows':rows,
           'process_rng_seed':12345,'script':str(Path(module.__file__)),
           'script_sha256':hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
           'uncertainty_unit':'matched task identity; original route-specific draws retained',
           'protocol':{'routes':{'n_tasks':12,'k_shots':[1,5,20],'n_gen':1024,'ddim_steps':50,'score_points':1024},
                       'paired':{'n_tasks':32,'evaluation_seeds':3,'k_shots':[1,5,20],'score_points':512},
                       'reference':{'n_tasks':6,'k_shot':20,'oracle_support':2048,'oracle_steps':500,
                                    'ft_grid':[[500,.0003],[2000,.0003],[8000,.0003],[8000,.0001]],'score_points':1024}}[a.mode]}
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/(a.mode+('_'+checkpoint.stem if reference else '')+'.json')
    dest.write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(f'COMPLETE: {dest}',flush=True)


if __name__=='__main__':main()

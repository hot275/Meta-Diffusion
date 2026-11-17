"""Original GMM evaluations; preserve their seeds, task counts and noise budgets."""
import argparse
import json
import os
import sys
from pathlib import Path
from method_contract import PRIMARY_METHOD,guard_adapt
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('--mode',choices=('panel','main'),default='panel');a=ap.parse_args()
    engine=HERE/'engines'/('current' if a.mode=='panel' else 'legacy')
    sys.path[:0]=[str(engine/'scripts'),str(engine),str(HERE)];os.chdir(engine)
    import torch
    from runner import stage1_gmm as runner
    from affine_transport import LinearTransport
    runner.Transport=LinearTransport
    ckpt=HERE/'work/checkpoints'/f'{a.run}.pt'
    sd=torch.load(ckpt,map_location='cpu',weights_only=False)
    assert sd['transport_kind']=='linear' and 'A.weight' in sd['transport']
    out=HERE/'work/results';out.mkdir(parents=True,exist_ok=True)
    if a.mode=='panel':
        import stage_b_panel as panel
        captured={};lines=[]
        def emit(s=''):print(s,flush=True);lines.append(s)
        def profile(frame,event,arg):
            if event=='return' and frame.f_code is panel.panel.__wrapped__.__code__:
                for key in ('per','prof_own','prof_other'):
                    captured[key]=frame.f_locals[key]
        sys.setprofile(profile)
        try:res=panel.panel(str(ckpt),torch.device('cpu'),32,5,8,profile=True,out=emit)
        finally:sys.setprofile(None)
        captured.update(summary=res,checkpoint=ckpt.name,transport_kind='linear',
                        protocol=dict(n_tasks=32,k_shot=5,n_noise=8,device='cpu',seed=sd['seed']+1))
        (out/f'{a.run}.panel.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (out/f'{a.run}.panel.json').write_text(json.dumps(captured,indent=2),encoding='utf-8')
    else:
        runner.adapt=guard_adapt(runner.adapt)
        from config.base_config import BaseConfig
        from adaptation.budget import AdaptBudget
        dev=torch.device('cuda');cfg=BaseConfig();cfg.model.k=sd['k'];cfg.model.n_relations=4;cfg.train.lr=2e-3
        model,enc,tr=runner.build(cfg,dev,sd['decoder'])
        for key,mod in [('model',model),('encoder',enc),('transport',tr)]:mod.load_state_dict(sd[key]);mod.eval()
        fam=(runner.build_related_task_family(n_train=192,n_test=32,n_components=4,perturb=sd['perturb'],seed=sd['seed'],device=dev)
             if sd['family']=='related' else runner.build_task_family(n_train=192,n_test=32,n_components=4,seed=sd['seed'],device=dev))
        loader=runner.GMMEpisodeLoader(fam['test'],dev,m_source=256,query_batch=1024,k_shots=cfg.episodes.k_shots,seed=sd['seed']+1)
        budget=AdaptBudget(steps=cfg.adapt.steps,lr=cfg.adapt.lr,beta0=cfg.adapt.beta0)
        torch.set_rng_state(sd['rng_cpu']);torch.cuda.set_rng_state_all(sd['rng_cuda'])
        captured={}
        def profile(frame,event,arg):
            if event=='return' and frame.f_code is runner.evaluate.__code__:
                captured.update({f'{k}|{strategy}':v for (k,strategy),v in frame.f_locals['rows'].items()})
        sys.setprofile(profile)
        try:res=runner.evaluate(model,enc,tr,loader,cfg,cfg.episodes.k_shots,4,budget,n_gen=2048)
        finally:sys.setprofile(None)
        result={'checkpoint':ckpt.name,'transport_kind':'linear','primary_method':PRIMARY_METHOD,
                'strategy_labels':{'transport_no_refine':'transport (primary, no refinement)','transport':'transport + refinement (ablation)'},
                'n_tasks_per_budget':4,'n_gen':2048,
                'k_shots':cfg.episodes.k_shots,'per_task':captured,
                'means':{f'{k}|{strategy}':v for (k,strategy),v in res.items()}}
        (out/f'{a.run}.main.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('PRIMARY METHOD: transport_no_refine (J=0). The legacy strategy key transport denotes the separate refinement ablation.')
        print('K_T strategy score_rel_err denoise SW2 MMD |z|')
        for (k,strategy),r in res.items():print(k,strategy,*[f'{r[key]:.4f}' for key in ('score_rel_err','denoise','SW2','MMD','|z|')],flush=True)
if __name__=='__main__':main()

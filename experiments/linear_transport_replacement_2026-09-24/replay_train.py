"""Run one original experiment with only its transport architecture replaced."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def hash_state(mod):
    h=hashlib.sha256()
    for k,v in mod.state_dict().items(): h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    job=next(j for j in json.loads((HERE/'training_plan.json').read_text()) if j['id']==a.run)
    engine=HERE/'engines'/job['engine'];sys.path.insert(0,str(engine));sys.path.append(str(HERE))
    os.environ['CIFAR100_ROOT']=str(ROOT.parents[2]/'dataset/cifar-100-python')
    os.chdir(engine)
    import torch
    from config.base_config import BaseConfig
    from affine_transport import LinearTransport
    cfg=BaseConfig()
    dest=HERE/'work/checkpoints';dest.mkdir(parents=True,exist_ok=True)
    audit=HERE/'work/config_audits';audit.mkdir(parents=True,exist_ok=True)
    if job['gmm_metadata']:
        from runner import stage1_gmm as runner
        m=job['gmm_metadata'];cfg.model.k=m['k'];cfg.model.n_relations=len(runner.RELATIONS);cfg.train.lr=2e-3
        cfg.global_seed=m['seed']
        original=dataclasses.asdict(cfg)
        dev=torch.device('cuda')
        torch.manual_seed(m['seed']);base_model,base_enc,_=runner.build(cfg,dev,m['decoder'])
        initial=(hash_state(base_model),hash_state(base_enc));del base_model,base_enc,_;torch.cuda.empty_cache()
        runner.Transport=LinearTransport
        torch.manual_seed(m['seed'])
        fam=(runner.build_related_task_family(n_train=192,n_test=32,n_components=4,perturb=m['perturb'],seed=m['seed'],device=dev)
             if m.get('family','unrelated')=='related' else runner.build_task_family(n_train=192,n_test=32,n_components=4,seed=m['seed'],device=dev))
        loader=runner.GMMEpisodeLoader(fam['train'],dev,m_source=256,query_batch=256,k_shots=cfg.episodes.k_shots,seed=m['seed'])
        model,enc,tr=runner.build(cfg,dev,m['decoder'])
        assert initial==(hash_state(model),hash_state(enc)), 'Non-transport initial weights changed'
        assert set(tr.state_dict())=={'A.weight','bias_table.weight','relation_emb.weight'}
        assert dataclasses.asdict(cfg)==original
        proof={'run':a.run,'engine':job['engine'],'original_config':original,'changed_field':'transport_kind: residual_mlp -> linear',
               'non_transport_initial_weights_identical':True,'training_steps':m['steps'],'train_tasks':192,'test_tasks':32,'source_samples':256,'query_batch':256,
               'effective_optimizer':{'name':'AdamW','lr':0.002,'weight_decay':0.01,'warmup_steps':200},
               'effective_optimizer_note':'The original stage1 runner uses its own optimizer defaults and 200-step warmup, not the unused BaseConfig fields.'}
        (audit/f'{a.run}.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
        if a.check_only: print(json.dumps(proof,indent=2));return
        print(f"REPLAY {a.run}: transport=linear; decoder={m['decoder']}; steps={m['steps']}; seed={m['seed']}",flush=True)
        runner.train(model,enc,tr,loader,cfg,m['steps'])
        output=dest/Path(job['source']).name
        torch.save({'model':model.state_dict(),'encoder':enc.state_dict(),'transport':tr.state_dict(),**m,
                    'transport_kind':'linear','replay_config':original,'source_checkpoint':job['source'],
                    'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()},output)
        print(f'COMPLETE {output}',flush=True)
    else:
        from training import loop
        # Frozen historical sources resolve data relative to their own location.
        # Keep the same dataset, changing only that filesystem resolution.
        from domains import cifar100
        cifar100.load_cifar100.__defaults__=(os.environ['CIFAR100_ROOT'],)
        source=job['source_config']
        for section,values in source.items():
            if isinstance(values,dict) and hasattr(cfg,section):
                obj=getattr(cfg,section)
                for key,value in values.items(): setattr(obj,key,value)
            else: setattr(cfg,section,values)
        # Historical cifar_ds3 recorded the old filename; n_relations=3 and original
        # evaluation commands establish that the exact _c3 manifest is the data used.
        if a.run=='cifar_ds3': cfg.episodes.domainshift_path=str(engine/'artifacts/cifar100_domainshift_c3.json')
        else:
            for key in ('domainshift_path','split_path'):
                if hasattr(cfg.episodes,key):
                    name=str(getattr(cfg.episodes,key)).replace('\\','/').split('/')[-1]
                    if (engine/'artifacts'/name).exists():setattr(cfg.episodes,key,str(engine/'artifacts'/name))
        cfg.train.ckpt_dir=str(dest)
        cfg.model.transport_kind='linear'
        if job['engine']=='legacy': loop.Transport=LinearTransport
        before=dataclasses.asdict(cfg)
        proof={'run':a.run,'engine':job['engine'],'original_config':source,'replay_config':before,
               'only_scientific_change':'transport_kind=linear','path_changes':'output directory and equivalent frozen split files',
               'legacy_diagnostics':'8 episodes, 1 noise draw' if job['engine']=='legacy' else 'checkpoint configuration'}
        for section,values in source.items():
            if not isinstance(values,dict):
                assert getattr(cfg,section)==values,(section,values);continue
            for key,value in values.items():
                if (section,key) in [('model','transport_kind'),('train','ckpt_dir'),('episodes','domainshift_path'),('episodes','split_path')]:continue
                assert getattr(getattr(cfg,section),key)==value,(section,key)
        # Building the two variants on CPU verifies that changing the transport
        # cannot silently change the backbone/encoder initialisation. train() below
        # resets both global seeds as in the original runner.
        from models.transport import Transport as ResidualTransport
        cfg.model.transport_kind='residual_mlp'
        if job['engine']=='legacy':loop.Transport=ResidualTransport
        torch.manual_seed(cfg.global_seed)
        model0,enc0,tr0=loop.build(cfg,torch.device('cpu'))
        initial=(hash_state(model0),hash_state(enc0));del model0,enc0,tr0
        cfg.model.transport_kind='linear'
        if job['engine']=='legacy':loop.Transport=LinearTransport
        torch.manual_seed(cfg.global_seed)
        model1,enc1,tr1=loop.build(cfg,torch.device('cpu'))
        assert initial==(hash_state(model1),hash_state(enc1)), 'Non-transport initial weights changed'
        assert 'A.weight' in tr1.state_dict()
        del model1,enc1,tr1
        proof['non_transport_initial_weights_identical']=True
        proof['non_transport_initial_sha256']={'model':initial[0],'encoder':initial[1]}
        (audit/f'{a.run}.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
        if a.check_only: print(json.dumps(proof,indent=2));return
        original_save=loop.save_checkpoint
        def save(path,step,cfg,model,encoder,transport,opt,ema):
            # Serialize explicit kind even when replaying the pre-ablation dataclass.
            conf=dataclasses.asdict(cfg);conf['model']['transport_kind']='linear'
            torch.save({'step':step,'config':conf,'model':model.state_dict(),'encoder':encoder.state_dict(),
                        'transport':transport.state_dict(),'optimizer':opt.state_dict(),'ema':ema.shadow},path)
        loop.save_checkpoint=save
        print(f'REPLAY {a.run}: source checkpoint configuration, transport=linear',flush=True)
        loop.train(cfg)

if __name__=='__main__':main()

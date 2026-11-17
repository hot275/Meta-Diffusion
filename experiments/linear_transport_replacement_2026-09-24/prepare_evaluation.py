"""Record original evaluation commands without changing experimental budgets."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=HERE/'work'
OUT=WORK/'results'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (HERE/'delivery/plots').mkdir(parents=True,exist_ok=True)
    ck=lambda name:str(WORK/'checkpoints'/f'{name}_step50000.pt')
    ds=str(HERE/'engines/current/artifacts/cifar100_domainshift_c3.json')
    jobs=[]
    def add(name,module,args,dependencies,outputs,device='cuda'):
        jobs.append(dict(id=name,module=module,args=[str(x) for x in args],dependencies=dependencies,
                         outputs=[str(x) for x in outputs],device=device))
    def gen(name,run,extra=(),classes=20,samples=96,json_name=None,grid=None):
        data=OUT/(json_name or name+'_per_episode.json')
        args=[ck(run),'--domainshift-path',ds,'--n-classes',classes,'--n-samples',samples,
              '--ddim-steps',50,'--seed',4321,'--progress',20,'--json-out',data,*extra]
        outputs=[data]
        if grid:args+=['--grid-out',grid];outputs.append(grid)
        add(name,'gen_strategies',args,[run],outputs)
    gen('A1_source_dependence','cifar_ds3',['--source-controls'],json_name='A1_per_episode.json',grid=OUT/'A1_grid.png')
    gen('A3_kt_curve','cifar_ds3',['--k-shots',1,2,5,10,20],grid=OUT/'A3_grid.png')
    for m in (16,32,64,128,256,300):
        gen(f'A4_ms{m}','cifar_ds3',['--m-source',m,'--k-shots',1])
    gen('A6_zero_shot','cifar_ds3',['--zero-shot','--semantic'],json_name='A6_zero_shot.json')
    gen('E14_generation_strategies','cifar_ds3',classes=4,grid=HERE/'delivery/plots/strategy_grid.png')
    gen('E14_strategies_n60','cifar_ds3',['--k-shots',1,20],classes=20,samples=64)
    for arm in ('basis','film'):
        gen('A2_'+arm+'_gen','a2_'+arm,['--semantic'],json_name=f'A2_{arm}_per_episode.json',grid=OUT/f'A2_{arm}_grid.png')
    gen('A7_film_source_dependence','a2_film',['--source-controls-only','--semantic'],json_name='A7_film_source_dependence.json')
    for fraction in (50,25):
        for arm in ('basis','film'):
            name=f'C7_cifar_train{fraction}_{arm}'
            subset_ds=HERE/'engines/current/artifacts'/f'cifar100_domainshift_c3_train{fraction}_stratified_v1.json'
            gen(name,f'cifar_train{fraction}_{arm}_k16',['--domainshift-path',subset_ds,'--m-source',64,'--semantic','--transport-only'],grid=OUT/f'{name}_grid.png')
    # Evaluation seed repetitions are distinct original results, not new training seeds.
    for seed in (1001,2002,3003):
        gen(f'SEED{seed}_source_dependence','cifar_ds3',['--source-controls','--seed',seed],json_name=f'SEED{seed}_per_episode.json')
    add('E12a_controls','posthoc_controls',[ck('cifar_ds3'),'--domainshift-path',ds,
        '--n-episodes',24,'--n-noise',4,'--query-batch',64,'--k-shot',1,'--seed',1234],['cifar_ds3'],[])
    add('E12b_generation','gen_specificity',[ck('cifar_ds3'),'--domainshift-path',ds,
        '--n-classes',8,'--n-samples',128,'--ddim-steps',50,'--seed',4321,
        '--grid-out',HERE/'delivery/plots/gen_grid.png'],['cifar_ds3'],[HERE/'delivery/plots/gen_grid.png'])
    add('cifar_ds3_table','cifar_table',[ck('cifar_ds3'),'--domainshift-path',ds,
        '--n-episodes',40,'--n-noise',6,'--split','test'],['cifar_ds3'],[])
    budget=json.loads((ROOT/'handoff/results/A9_cifar_ft_budget.json').read_text())
    # Preserve actual original selected step/lr settings. Old mean_sw is not a new result.
    for value in budget['chosen'].values():value.pop('mean_sw',None)
    budget['provenance']='Original validation-selected step/lr settings, frozen for transport-only replay.'
    budget_path=WORK/'A9_frozen_original_budget.json';budget_path.write_text(json.dumps(budget,indent=2),encoding='utf-8')
    common=[ck('cifar_ds3'),'--domainshift-path',ds,'--seed',4321,'--n-samples',96,'--ddim-steps',50]
    add('A9_cifar_ft_select','cifar_full_ft',[*common,'--mode','select','--split','val','--n-classes',4,
        '--ft-steps',25,100,400,'--ft-lrs',1e-5,1e-4,'--budget-out',OUT/'A9_replay_validation_choices.json',
        '--out-prefix',OUT/'A9_cifar_ft_select'],['cifar_ds3'],[OUT/'A9_cifar_ft_select.json'])
    add('A9_cifar_full_ft','cifar_full_ft',[*common,'--mode','evaluate','--split','test','--n-classes',20,
        '--budget',budget_path,'--out-prefix',OUT/'A9_cifar_full_ft'],['cifar_ds3'],[OUT/'A9_cifar_full_ft.json'])
    add('A2_refine_probe','a2_refine_probe',['--domainshift-path',ds,'--n-classes',20,'--seed',4321,
        '--out',OUT/'A2_refine_probe.txt'],['a2_basis','a2_film'],[OUT/'A2_refine_probe.raw.json'])
    (HERE/'evaluation_plan.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
    print(f'Recorded {len(jobs)} original evaluation jobs')
if __name__=='__main__':main()

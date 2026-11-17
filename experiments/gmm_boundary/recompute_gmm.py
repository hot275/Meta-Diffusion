from pathlib import Path
from collections import defaultdict
import json
import numpy as np

ROOT = Path(__file__).resolve().parent / 'data' / 'gmm'
records = [json.loads(s) for p in sorted((ROOT / 'rows').glob('*.jsonl')) for s in p.read_text().splitlines() if s.strip()]
groups = defaultdict(list)
for r in records:
    groups[r['alpha'], r['eta']].append(r)
assert len(records) == 210 and len(groups) == 42
assert all(len(v) == 5 and len({r['seed'] for r in v}) == 5 for v in groups.values())
cells = []
for (a, e), rs in sorted(groups.items()):
    c = {'alpha': a, 'eta': e}
    for name in ['bayes_id', 'learned_id', 'oracle_r2', 'pairwise_sw']:
        c[name] = float(np.mean([r['diagnostics'][name] for r in rs]))
    c['G_source'] = float(np.mean([v['SW_wrong'] - v['SW_correct'] for r in rs for v in r['rows']]))
    c['route_means'] = {metric: {name:float(np.mean([v[f'{metric}_{name}'] for r in rs for v in r['rows']])) for name in ['correct','wrong','relation_only','source_reuse','oracle']} for metric in ['SW','MMD']}
    cells.append(c)

def rank(v):
    v = np.asarray(v)
    return np.array([(np.sum(v < x) + (np.sum(v == x) + 1) / 2) for x in v])

def rho(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])

y = np.array([c['G_source'] for c in cells])
B = np.array([c['bayes_id'] for c in cells])
L = np.array([c['learned_id'] for c in cells])
R = np.array([c['oracle_r2'] for c in cells])
summary = {
    'n_records': len(records), 'n_cells': len(cells),
    'n_tasks': sum(len(r['rows']) for r in records),
    'record_keys': sorted(set().union(*(set(r) for r in records))),
    'diagnostic_keys': sorted(set().union(*(set(r['diagnostics']) for r in records))),
    'task_row_keys': sorted(set().union(*(set(v) for r in records for v in r['rows']))),
    'seed_ids': sorted({r['seed'] for r in records}),
    'spearman_average_ranks': {k: rho(x,y) for k,x in [('bayes',B),('learned',L),('relation',R)]},
    'spearman_argsort_argsort_bayes': float(np.corrcoef(np.argsort(np.argsort(B)), np.argsort(np.argsort(y)))[0,1]),
    'saturated_subset': {'n':int((B>.99).sum()), 'rho_learned':rho(L[B>.99],y[B>.99])},
    'phase_profile': [{ 'alpha': a, **{k:float(np.mean([c[k] for c in cells if c['alpha']==a])) for k in ['bayes_id','learned_id']} } for a in sorted({c['alpha'] for c in cells})],
    'regressions': {},
    'selected_gains': [c for c in cells if c['alpha']==1 and c['eta'] in (0,2)]
}
for name, cols in [('bayes_interaction',[B,R,B*R]),('learned_interaction',[L,R,L*R]),('both_main_effects',[B,L,R])]:
    X=np.column_stack([np.ones(42),*cols])
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    resid=y-X@coef
    sse=float(resid@resid)
    se=np.sqrt(np.diag(sse/(42-X.shape[1])*np.linalg.inv(X.T@X)))
    summary['regressions'][name]={'r2':1-sse/float(((y-y.mean())**2).sum()),'coef':coef.tolist(),'ci95_normal':np.column_stack([coef-1.96*se,coef+1.96*se]).tolist()}
source_manifest = json.loads((ROOT / 'source_manifest.json').read_text())
cached = json.loads((ROOT / 'tableC_gmm_boundary_learnedid.json').read_text())
cached_by_key = {(c['alpha'],c['eta']):c for c in cached}
for c in cells:
    old = cached_by_key[c['alpha'],c['eta']]
    for k in ['G_source','bayes_id','learned_id','oracle_r2']:
        assert abs(c[k]-old[k])<1e-12,(c['alpha'],c['eta'],k,c[k],old[k])
(Path(__file__).resolve().parent / 'gmm_raw_statistics.json').write_text(json.dumps({'provenance':source_manifest,'method':{'cell_unit':'Five equally weighted model/data seeds, each with 64 held-out tasks','spearman':'Pearson correlation of average ranks, including ties; computed from unrounded cell means','ols':'Unweighted 42-cell OLS; coefficient intervals beta +/- 1.96 SE with residual degrees of freedom 42-p','legacy_report_note':'The repository narrative reports Bayes rho=.690; standard average-rank Spearman recomputed from the archived records is .8891578434911706. The legacy narrative value is not propagated.','scope_excluded':['Independent transported/raw coordinate retrieval records are unavailable','Independent lambda shift-sweep records are unavailable','Existing generation-route bootstrap intervals are preserved; this export verifies their effect estimates but does not claim to regenerate those intervals']},'summary':summary,'cells':cells},indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))

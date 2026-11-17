"""Class-cluster percentile intervals for archived, explicitly paired CIFAR packages."""
from pathlib import Path
import json, hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=Path(__file__).resolve().parents[2]
DATA=REPO/"experiments/linear_transport_replacement_2026-09-24/work/results"
HIST=REPO/"linear_no_refine_delivery/evidence/historical_ablation"
SEED=20261020
NBOOT=10000
paths={
 "A6":DATA/"A6_zero_shot.json", "A9":DATA/"A9_cifar_full_ft.json",
 "A1":DATA/"A1_per_episode.json", "A3":DATA/"A3_kt_curve_per_episode.json",
 "A2_basis":DATA/"A2_basis_per_episode.json", "A2_film":DATA/"A2_film_per_episode.json",
 "A7":DATA/"A7_film_source_dependence.json",
 "hist_basis_mlp":REPO/"handoff/results/A1_per_episode.json",
 "hist_basis_linear":REPO/"handoff/results/A5_linear_per_episode.json",
 "hist_film_mlp":REPO/"handoff/results/A2_film_per_episode.json",
 "hist_film_linear":REPO/"handoff/results/A8_film_linear_per_episode.json",
}
paths.update({f"A4_{n}":DATA/f"A4_ms{n}_per_episode.json" for n in [16,32,64,128,256,300]})
paths.update({f"C7_{n}_{arm}":DATA/f"C7_cifar_train{n}_{arm}_per_episode.json"
              for n in [25,50] for arm in ["basis","film"]})
packages={name:json.loads(path.read_text(encoding="utf-8")) for name,path in paths.items()}
results={}
effects={}

def values(package,route,k,metric):
    p=packages[package]
    eps=[e for e in p["episodes"] if e["k"]==int(k)]
    vals=p["per_episode"][route][str(k)][metric]
    if not vals: return {}
    assert len(vals)==len(eps), (package,route,k,metric)
    keys=[(e["fid"],e["cor"]) for e in eps]
    assert len(set(keys))==len(keys), "duplicate paired key"
    return dict(zip(keys,vals))

def summarize(v,paired=False):
    classes=sorted({k[0] for k in v})
    assert len(classes)==20
    cors={c:{co for f,co in v if f==c} for c in classes}
    assert all(x=={"contrast","gaussian_blur","gaussian_noise"} for x in cors.values())
    x=np.array([np.mean([v[(c,co)] for co in sorted(cors[c])]) for c in classes])
    inds=np.random.default_rng(SEED).integers(len(x),size=(NBOOT,len(x)))
    boot=x[inds].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    arr=np.array(list(v.values()))
    old_h=1.96*arr.std(ddof=1)/np.sqrt(len(arr))
    assert abs(x.mean()-arr.mean())<1e-12, "estimand changed"
    return dict(mean=float(x.mean()),ci95=[float(lo),float(hi)], n_classes=20,n_episodes=len(v),
                paired=paired,significant=bool(paired and (lo>0 or hi<0)),
                old_episode_halfwidth=float(old_h),
                old_episode_significant=bool(paired and abs(x.mean())>old_h))

def contrast(key,left,right,route_l="transport",route_r="transport",metrics=None):
    p=packages[left]
    assert packages[left]["split"]==packages[right]["split"]
    out={}
    for k in p["k_shots"]:
        out[str(k)]={}
        for m in (metrics or p["per_episode"][route_l][str(k)]):
            l=values(left,route_l,k,m);r=values(right,route_r,k,m)
            if not l or not r:continue
            assert l.keys()==r.keys(),(key,k,m,"unmatched key")
            out[str(k)][m]=summarize({idx:l[idx]-r[idx] for idx in sorted(l)},True)
    effects[key]=out

for name,p in packages.items():
    results[name]={}
    main="correct source + transport" if name=="A6" else "transport"
    for route,ks in p["per_episode"].items():
        results[name][route]={}
        for k,ms in ks.items():
            results[name][route][k]={}
            for m in ms:
                v=values(name,route,k,m)
                if not v: continue
                out={"absolute":summarize(v)}
                if route!=main:
                    ref=values(name,main,k,m)
                    sign=-1 if m in ("cls","sup") else 1
                    out["main_relative"]=summarize({idx:sign*(v[idx]-ref[idx]) for idx in sorted(v)},True)
                results[name][route][k][m]=out

contrast("conditioning_film_minus_basis","A2_film","A2_basis")
contrast("basis_linear_minus_mlp","hist_basis_linear","hist_basis_mlp")
contrast("film_mlp_minus_linear","hist_film_mlp","hist_film_linear")
contrast("refinement_gain","A3","A3","transport","transport + refine",["sig"])
for n in [25,50]:contrast(f"scarcity{n}_film_minus_basis",f"C7_{n}_film",f"C7_{n}_basis")
for n in [32,64,128,256,300]:contrast(f"source{n}_minus16",f"A4_{n}","A4_16")

manifest={name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                   checkpoint=packages[name].get("checkpoint"), split=packages[name]["split"],
                   pairing="(fine class ID, corruption, K); compare within named package only")
          for name,p in paths.items()}
output=dict(method=dict(unit="semantic class",resamples=NBOOT,seed=SEED,ci="percentile 2.5/97.5",
                        training_seed_variation=False,multiplicity_adjusted=False),
            manifest=manifest, packages=results, effects=effects)
(HERE/"class_cluster_results.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
lines=[]
for name in ["conditioning_film_minus_basis","basis_linear_minus_mlp","film_mlp_minus_linear",
             "refinement_gain","source64_minus16","scarcity50_film_minus_basis"]:
    for k,ms in effects[name].items():
        for m,s in ms.items():
            if m not in ("sw","mmd","sig","sup"): continue
            lines.append(f"{name} K={k} {m}: {s['mean']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}]"
                         f" star={s['significant']} old={s['old_episode_significant']}")
(HERE/"class_cluster_key_results.txt").write_text("\n".join(lines),encoding="utf-8")
print("\n".join(lines))

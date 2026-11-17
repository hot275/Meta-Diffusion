"""B3 Office supplement: matched archived route results plus same-query calibration."""
from pathlib import Path
import os, sys, json, hashlib
import numpy as np
import torch
from PIL import Image
HERE=Path(__file__).resolve().parent
REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/"experiments/meta_diffusion_officehome_crc"
os.environ.setdefault("HF_HOME",str(REPO/".hf-office-crc"))
os.environ.setdefault("HF_HUB_OFFLINE","1")
sys.path.insert(0,str(REPO))
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from transformers import CLIPModel, CLIPProcessor
torch.set_num_threads(4)
source=ROOT/"officehome/rerun_effective64/metrics/outer_test.json"
manifest=ROOT/"officehome/manifests/officehome_manifest.json"
data=json.loads(source.read_text())
split=load_officehome_split(str(manifest))
rows=[r for r in data["rows"] if r["arm"] in ("correct_transport","target_only","full_ft") and r["K_T"] in (1,5,10)]
keys={(r["class"],r["repeat"],r["K_T"],r["arm"]):r for r in rows}
assert len(keys)==720
for r in rows:
    base=keys[(r["class"],r["repeat"],r["K_T"],"correct_transport")]
    assert r["target_query_ids"]==base["target_query_ids"] and r["seed"]==base["seed"]
    assert not set(r["target_support_ids"]).intersection(r["target_query_ids"])
    assert (ROOT/r["sample_path"]).exists()
loader=OfficeHomeLoader(split,"test",device="cpu",image_size=64,seed=4321)
cm=CLIPModel.from_pretrained("openai/clip-vit-base-patch32",local_files_only=True).eval()
cp=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32",local_files_only=True)
names=split["class_names"]
display=[x.replace("_"," ") for x in names];display[names.index("Postit_Notes")]="Post-it Notes"
prompts=[f"{p} {c}" for c in display for p in ("a picture of a","an image of a","a photo of a")]
def norm(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
with torch.inference_mode():
    tf=cm.get_text_features(**cp(text=prompts,return_tensors="pt",padding=True))
    if hasattr(tf,"pooler_output"):tf=tf.pooler_output
    tf=norm(norm(tf).reshape(65,3,-1).mean(1))
cal=[]
for cls in split["split"]["test"]:
    ids=keys[(cls,0,1,"correct_transport")]["target_query_ids"]
    assert all(r["target_query_ids"]==ids for r in rows if r["class"]==cls)
    x=loader._fetch(ids)
    ims=[Image.fromarray(((v.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()) for v in x]
    with torch.inference_mode():
        cf=cm.get_image_features(**cp(images=ims,return_tensors="pt"))
        if hasattr(cf,"pooler_output"):cf=cf.pooler_output
        pred=(norm(cf)@tf.T).argmax(1)
    cal.append(dict(class_name=cls,query_ids=ids,n_query=len(ids),predictions=pred.tolist(),
                    semantic_fraction=float((pred==names.index(cls)).float().mean())))
    print("Office real-query calibration",cls,flush=True)
def ci(a,paired=False):
    a=np.array(a,float)
    b=a[np.random.default_rng(20261020).integers(len(a),size=(10000,len(a)))].mean(1)
    lo,hi=np.quantile(b,[.025,.975])
    return dict(mean=float(a.mean()),ci95=[float(lo),float(hi)],
                significant=bool(paired and (lo>0 or hi<0)))
summary={}
class_means=[]
for k in [1,5,10]:
    summary[str(k)]={}
    for arm in ["correct_transport","target_only","full_ft"]:
        vals=[]
        for c in split["split"]["test"]:
            rr=[r for r in rows if r["K_T"]==k and r["arm"]==arm and r["class"]==c]
            assert len(rr)==8
            v=float(np.mean([r["semantic_fraction"] for r in rr]));vals.append(v)
            class_means.append(dict(K_T=k,arm=arm,class_name=c,semantic_fraction=v))
        summary[str(k)][arm]=ci(vals)
        if arm=="correct_transport":main=np.array(vals)
        else:summary[str(k)][arm]["main_minus_comparator"]=ci(main-np.array(vals),True)
out=dict(status="matched reanalysis of archived generation records, with newly evaluated same-query real calibration",
         source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
         manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
         evaluator="frozen CLIP ViT-B/32; same 65 candidates, three-prompt ensemble and image preprocessing as archived route evaluation",
         n_classes=10,repeats=8,n_generated_per_repeat=96,bootstrap_seed=20261020,
         bootstrap="10000 class resamples after repeat averaging; pointwise, unadjusted",
         paired_query_and_noise_checks="PASS",summary=summary,
         real_query_calibration=cal,real_summary=ci([r["semantic_fraction"] for r in cal]),
         class_means=class_means,
         checkpoint=data["checkpoint"],steps=data["step"],ema=data["ema"])
(HERE/"experiments/B3_office_matched_semantics.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(dict(summary=summary,real=out["real_summary"]),indent=2))

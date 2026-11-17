"""Frozen Office-Home outer-test evaluation for all six required arms."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from transformers import AutoImageProcessor,AutoModel,CLIPModel,CLIPProcessor

REPO=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(REPO),str(REPO/"scripts")]
from adaptation.budget import AdaptBudget
from adaptation.coordinate import adapt
from diffusion.sampler import ddim_sample,make_eps_fn
from episodes.officehome import OfficeHomeLoader,load_officehome_split
from evaluation.metrics_analytic import energy_mmd,sliced_wasserstein
from posthoc_controls import load_checkpoint

def norm(x): return x/x.norm(dim=1,keepdim=True).clamp_min(1e-12)
def pil(x): return [Image.fromarray(((v.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).cpu().numpy()) for v in x]
@torch.inference_mode()
def dfeat(x,m,p,d):
 out=[]
 for ims in [pil(x)[i:i+96] for i in range(0,len(x),96)]: out.append(norm(m(pixel_values=p(images=ims,return_tensors="pt")["pixel_values"].to(d)).last_hidden_state[:,0]))
 return torch.cat(out)
@torch.inference_mode()
def cfeat(x,m,p,d):
 out=[]
 for ims in [pil(x)[i:i+96] for i in range(0,len(x),96)]:
  z=m.get_image_features(**{k:v.to(d) for k,v in p(images=ims,return_tensors="pt").items()}); z=z.pooler_output if hasattr(z,"pooler_output") else z; out.append(norm(z))
 return torch.cat(out)
@torch.inference_mode()
def gen(m,z,seed,d): return ddim_sample(m.schedule,make_eps_fn(m,z),(96,3,64,64),d,50,0,torch.Generator(device=d).manual_seed(seed))
def boot(x,seed=4321):
 x=np.asarray(x,float); r=np.random.default_rng(seed); b=x[r.integers(0,len(x),(10000,len(x)))].mean(1); return [float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("checkpoint"); ap.add_argument("--budget",required=True); ap.add_argument("--target-budget"); ap.add_argument("--out",required=True); ap.add_argument("--sample-dir"); a=ap.parse_args()
 d=torch.device("cuda"); model,enc,tr,cfg,step,ema=load_checkpoint(a.checkpoint,d)
 root=REPO/"experiments/meta_diffusion_officehome_crc"; sp=load_officehome_split(str(root/"officehome/manifests/officehome_manifest.json")); loader=OfficeHomeLoader(sp,"test",d,64,4321); budgets=json.load(open(a.budget))["chosen"]
 target_budgets=json.load(open(a.target_budget))["chosen"] if a.target_budget else None
 dm=AutoModel.from_pretrained("facebook/dinov2-small",local_files_only=True).to(d).eval(); dp=AutoImageProcessor.from_pretrained("facebook/dinov2-small",local_files_only=True)
 cm=CLIPModel.from_pretrained("openai/clip-vit-base-patch32",local_files_only=True).to(d).eval(); cp=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32",local_files_only=True)
 names=sp["class_names"]; display=[x.replace("_"," ") for x in names]; display[names.index("Postit_Notes")]="Post-it Notes"; prompts=[f"{q} {c}" for c in display for q in ("a picture of a","an image of a","a photo of a")]
 inp={k:v.to(d) for k,v in cp(text=prompts,return_tensors="pt",padding=True).items()}
 with torch.inference_mode():
  tf=cm.get_text_features(**inp); tf=tf.pooler_output if hasattr(tf,"pooler_output") else tf; tf=norm(tf).reshape(65,3,-1).mean(1); tf=norm(tf)
 cache=np.load(root/"cache/office_dinov2_small.npz"); X=cache["features"]; dom=cache["domains"]; lab=cache["labels"]; splitof={c:s for s,cs in sp["split"].items() for c in cs}; ss=np.array([splitof[names[int(y)]] for y in lab]); yd=(dom=="Clipart").astype(int)
 domclf=LogisticRegression(C=10,max_iter=2000,class_weight="balanced",solver="lbfgs",random_state=12345).fit(X[ss=="train"],yd[ss=="train"])
 sample_dir=Path(a.sample_dir).resolve() if a.sample_dir else root/"officehome/samples"
 try: sample_dir.relative_to(root.resolve())
 except ValueError as exc: raise ValueError("sample directory must stay within the experiment root") from exc
 sample_dir.mkdir(parents=True,exist_ok=True); rows=[]; efficiency=[]
 classes=sp["split"]["test"]
 for ci,cls in enumerate(classes):
  target_label=names.index(cls)
  for rep in range(8):
   base=loader.sample(1,cls); rf=dfeat(base.tgt_query,dm,dp,d).cpu(); zs=enc(base.src_support); zc=tr(zs.unsqueeze(0),None).squeeze(0); zr=tr(torch.zeros_like(zs).unsqueeze(0),None).squeeze(0); arms={"correct_transport":(model,zc),"relation_only":(model,zr),"source_reuse":(model,zs)}
   source_ids={arm:base.provenance["source_support_ids"] for arm in arms}
   for wi,wc in enumerate(sp["wrong_source_assignments"][cls]):
    wb=loader.sample(1,wc); wz=tr(enc(wb.src_support).unsqueeze(0),None).squeeze(0); arms[f"wrong_transport:{wc}"]=(model,wz); source_ids[f"wrong_transport:{wc}"]=wb.provenance["source_support_ids"]
   seed=4321+1000*ci+rep
   for arm,(gm,z) in arms.items():
    torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter(); x=gen(gm,z,seed,d); elapsed=time.perf_counter()-t0; peak=torch.cuda.max_memory_allocated()
    ff=dfeat(x,dm,dp,d); cf=cfeat(x,cm,cp,d); g=torch.Generator().manual_seed(4321); path=sample_dir/f"{cls}_r{rep}_{arm.replace(':','-')}.pt"; torch.save(x.cpu().half(),path)
    rows.append({"class":cls,"repeat":rep,"K_T":0,"arm":arm,"source":arm.split(":",1)[1] if ":" in arm else cls,"source_support_ids":source_ids[arm] if arm!="relation_only" else [],"target_support_ids":[],"target_query_ids":base.provenance["target_query_ids"],"seed":seed,"sw":float(sliced_wasserstein(ff.cpu(),rf,256,generator=g)),"mmd":float(energy_mmd(ff.cpu(),rf)),"mmd_legacy_first64":float(energy_mmd(ff.cpu()[:64],rf)),"semantic_fraction":float(((cf@tf.T).argmax(1)==target_label).float().mean()),"clipart_share":float(domclf.predict(ff.cpu().numpy()).mean()),"sample_path":str(path.relative_to(root)),"generation_seconds":elapsed,"peak_bytes":peak})
   for k in (1,5,10):
    b=loader.sample(k,cls)
    for arm in ("target_only","full_ft"):
     target_choice=target_budgets[str(k)] if target_budgets else {"steps":cfg.adapt.steps,"lr":cfg.adapt.lr,"beta0":cfg.adapt.beta0}
     bud=(AdaptBudget(steps=int(target_choice["steps"]),lr=float(target_choice["lr"]),beta0=float(target_choice["beta0"]),noise_batch=cfg.adapt.noise_batch) if arm=="target_only" else AdaptBudget(steps=int(budgets[str(k)]["steps"]),lr_weights=float(budgets[str(k)]["lr_weights"]),noise_batch=32))
     torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter(); st=adapt(arm,model,enc,tr,b,bud,cfg.diffusion.loss_weighting,generator=torch.Generator(device=d).manual_seed(seed+1)); torch.cuda.synchronize(); adapt_sec=time.perf_counter()-t0; gm=st.model or model; x=gen(gm,st.z,seed,d); peak=torch.cuda.max_memory_allocated(); ff=dfeat(x,dm,dp,d); cf=cfeat(x,cm,cp,d); g=torch.Generator().manual_seed(4321); path=sample_dir/f"{cls}_r{rep}_{arm}_k{k}.pt"; torch.save(x.cpu().half(),path)
     rows.append({"class":cls,"repeat":rep,"K_T":k,"arm":arm,"source":None,"source_support_ids":[],"target_support_ids":b.provenance["target_support_ids"],"target_query_ids":b.provenance["target_query_ids"],"seed":seed,"sw":float(sliced_wasserstein(ff.cpu(),rf,256,generator=g)),"mmd":float(energy_mmd(ff.cpu(),rf)),"mmd_legacy_first64":float(energy_mmd(ff.cpu()[:64],rf)),"semantic_fraction":float(((cf@tf.T).argmax(1)==target_label).float().mean()),"clipart_share":float(domclf.predict(ff.cpu().numpy()).mean()),"sample_path":str(path.relative_to(root)),"adaptation_seconds":adapt_sec,"target_steps":st.steps_taken,"peak_bytes":peak}); del st; torch.cuda.empty_cache()
   # correct transport is unchanged across positive K by locked no-refinement design
   src=[r for r in rows if r["class"]==cls and r["repeat"]==rep and r["K_T"]==0 and r["arm"]=="correct_transport"][0]
   for k in (1,5,10): rows.append({**src,"K_T":k,"sample_path":src["sample_path"]})
  print("CLASS",cls,"done",flush=True)
 # Aggregate wrong sources within class/repeat, then task-level means and paired class bootstrap.
 for r in rows:
  if r["arm"].startswith("wrong_transport:"): r["arm_group"]="wrong_transport"
  else:r["arm_group"]=r["arm"]
 task=[]
 for cls in classes:
  for k in (0,1,5,10):
   for arm in sorted({r["arm_group"] for r in rows if r["class"]==cls and r["K_T"]==k}):
    q=[r for r in rows if r["class"]==cls and r["K_T"]==k and r["arm_group"]==arm]
    task.append({"class":cls,"K_T":k,"arm":arm,**{m:float(np.mean([x[m] for x in q])) for m in ("sw","mmd","semantic_fraction","clipart_share")}})
 comparisons={}
 for k,comp in [(0,"wrong_transport"),(0,"relation_only"),(0,"source_reuse"),(1,"target_only"),(1,"full_ft"),(5,"target_only"),(5,"full_ft"),(10,"target_only"),(10,"full_ft")]:
  corr={x["class"]:x for x in task if x["K_T"]==k and x["arm"]=="correct_transport"}; other={x["class"]:x for x in task if x["K_T"]==k and x["arm"]==comp}; key=f"K{k}:{comp}"; comparisons[key]={}
  for m in ("sw","mmd"):
   vals=[other[c][m]-corr[c][m] for c in classes]; comparisons[key][m]={"delta_comparator_minus_correct":boot(vals),"per_class":dict(zip(classes,vals))}
 out={"checkpoint":str(Path(a.checkpoint).resolve()),"step":step,"ema":ema,"n_samples":96,"repeats":8,"ddim_steps":50,"rows":rows,"task_level":task,"comparisons":comparisons,"efficiency_note":"adaptation_seconds and CUDA peak bytes recorded per cell; correct transport target steps=0"}
 output_path=Path(a.out); output_path.parent.mkdir(parents=True,exist_ok=True)
 output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()

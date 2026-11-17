"""O-G5 validation-only full-fine-tuning grid in frozen DINOv2 feature space."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModel

REPO=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(REPO),str(REPO/"scripts")]
from adaptation.budget import AdaptBudget
from adaptation.coordinate import adapt
from diffusion.sampler import ddim_sample,make_eps_fn
from episodes.officehome import OfficeHomeLoader,load_officehome_split
from evaluation.metrics_analytic import sliced_wasserstein
from posthoc_controls import load_checkpoint

@torch.inference_mode()
def feats(x,m,p,d):
    ims=[Image.fromarray(((v.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).cpu().numpy()) for v in x]
    out=[]
    for i in range(0,len(ims),96):
        z=m(pixel_values=p(images=ims[i:i+96],return_tensors="pt")["pixel_values"].to(d)).last_hidden_state[:,0]; out.append(z/z.norm(dim=1,keepdim=True).clamp_min(1e-12))
    return torch.cat(out)

@torch.inference_mode()
def gen(m,z,seed,d):
    g=torch.Generator(device=d).manual_seed(seed)
    return ddim_sample(m.schedule,make_eps_fn(m,z),(96,3,64,64),d,n_steps=50,eta=0,generator=g)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("checkpoint"); ap.add_argument("--out",required=True); a=ap.parse_args()
    d=torch.device("cuda"); model,enc,tr,cfg,step,ema=load_checkpoint(a.checkpoint,d)
    sp=load_officehome_split(str(REPO/"experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json")); loader=OfficeHomeLoader(sp,"val",d,64,4321)
    dm=AutoModel.from_pretrained("facebook/dinov2-small",local_files_only=True).to(d).eval(); dp=AutoImageProcessor.from_pretrained("facebook/dinov2-small",local_files_only=True)
    episodes=[]
    for ci,c in enumerate(sp["split"]["val"]):
        for k in (1,5,10):
            b=loader.sample(k,c); episodes.append((c,k,b,feats(b.tgt_query,dm,dp,d),4321+100*ci+k))
    grid=[]; t0=time.time()
    for steps in (25,100,400):
      for lr in (1e-5,3e-5,1e-4):
        byk={1:[],5:[],10:[]}; failures=[]
        for ei,(c,k,b,rf,seed) in enumerate(episodes):
            try:
                bud=AdaptBudget(steps=steps,lr_weights=lr,noise_batch=32)
                state=adapt("full_ft",model,enc,tr,b,bud,cfg.diffusion.loss_weighting,generator=torch.Generator(device=d).manual_seed(seed+1))
                ff=feats(gen(state.model,state.z,seed,d),dm,dp,d).cpu(); g=torch.Generator().manual_seed(4321)
                byk[k].append(float(sliced_wasserstein(ff,rf.cpu(),256,generator=g))); del state; torch.cuda.empty_cache()
            except Exception as e: failures.append({"class":c,"K_T":k,"error":repr(e)})
        row={"steps":steps,"lr":lr,"failures":failures,"per_K":{str(k):{"values":byk[k],"mean":float(np.mean(byk[k])) if byk[k] else None} for k in byk}}
        grid.append(row); print("GRID",steps,lr,{k:row["per_K"][str(k)]["mean"] for k in byk},flush=True)
    chosen={}
    for k in (1,5,10):
        valid=[r for r in grid if r["per_K"][str(k)]["mean"] is not None and not r["failures"]]
        best=min(valid,key=lambda r:r["per_K"][str(k)]["mean"])
        chosen[str(k)]={"steps":best["steps"],"lr_weights":best["lr"],"mean_validation_dino_sw":best["per_K"][str(k)]["mean"]}
    out={"checkpoint":str(Path(a.checkpoint).resolve()),"checkpoint_step":step,"selected_on":"10 validation classes only","metric":"DINOv2 feature SW","n_generated":96,"grid":grid,"chosen":chosen,"target_only_provenance":{"status":"pre-existing fixed strongest coordinate/refinement baseline","steps":cfg.adapt.steps,"lr":cfg.adapt.lr,"beta0":cfg.adapt.beta0,"noise_batch":cfg.adapt.noise_batch},"seconds":time.time()-t0}
    Path(a.out).write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8"); print("CHOSEN",chosen)
if __name__=="__main__":main()

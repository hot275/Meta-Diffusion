"""O-G3: validation-only checkpoint selection by DINOv2 feature SW at K_T=0."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from diffusion.sampler import ddim_sample, make_eps_fn
from episodes.officehome import OfficeHomeLoader, load_officehome_split
from evaluation.metrics_analytic import sliced_wasserstein
from posthoc_controls import load_checkpoint


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()


@torch.inference_mode()
def features(x, model, proc, dev):
    out=[]
    for chunk in x.split(96):
        ims=[Image.fromarray(((v.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).cpu().numpy()) for v in chunk]
        pix=proc(images=ims,return_tensors="pt")["pixel_values"].to(dev)
        y=model(pixel_values=pix).last_hidden_state[:,0]
        y=y/y.norm(dim=1,keepdim=True).clamp_min(1e-12); out.append(y.cpu())
    return torch.cat(out)


@torch.inference_mode()
def generate(model,z,seed,dev):
    g=torch.Generator(device=dev).manual_seed(seed)
    return ddim_sample(model.schedule,make_eps_fn(model,z),(96,3,64,64),dev,n_steps=50,eta=0,generator=g)


def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoints",nargs="+"); p.add_argument("--out",required=True); a=p.parse_args()
    dev=torch.device("cuda")
    manifest=REPO/"experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json"
    split=load_officehome_split(str(manifest)); loader=OfficeHomeLoader(split,"val",device=dev,image_size=64,seed=4321)
    dn="facebook/dinov2-small"; dino=AutoModel.from_pretrained(dn,local_files_only=True).to(dev).eval(); proc=AutoImageProcessor.from_pretrained(dn,local_files_only=True)
    rows=[]
    for ckpt in a.checkpoints:
        model,enc,tr,cfg,step,ema=load_checkpoint(ckpt,dev); vals=[]; per={}
        for j,cls in enumerate(split["split"]["val"]):
            b=loader.sample(k_shot=1,condition=cls); z=tr(enc(b.src_support).unsqueeze(0),None).squeeze(0)
            fake=generate(model,z,4321+j,dev); ff=features(fake,dino,proc,dev); rf=features(b.tgt_query,dino,proc,dev)
            g=torch.Generator().manual_seed(4321)
            sw=sliced_wasserstein(ff,rf,n_proj=256,generator=g); vals.append(sw); per[cls]=sw
        rows.append({"checkpoint":str(Path(ckpt).resolve()),"step":step,"sha256":sha256(ckpt),"used_ema":ema,"mean_validation_dino_sw":float(np.mean(vals)),"per_class":per})
        print(step,np.mean(vals),flush=True)
        del model,enc,tr; torch.cuda.empty_cache()
    chosen=min(rows,key=lambda x:x["mean_validation_dino_sw"])
    payload={"selection":"lowest mean validation-class DINOv2 feature SW, correct transport K_T=0","n_generated_per_class":96,"ddim_steps":50,"eta":0,"seed":4321,"rows":rows,"chosen":chosen}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print("CHOSEN",chosen["checkpoint"],chosen["mean_validation_dino_sw"])

if __name__=="__main__": main()

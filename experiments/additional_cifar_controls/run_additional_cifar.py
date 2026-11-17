"""Approved B1/B2/B3 additions; frozen engine, append-only per-route records."""
import os
from pathlib import Path
import sys, os, json, hashlib, time, dataclasses, argparse
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("META_DIFF_REPO", str(HERE.parents[1])))
EXP = REPO / "experiments/linear_transport_replacement_2026-09-24"
ENGINE = EXP / "engines/current"
os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
os.environ.setdefault("HF_HOME", str(REPO / ".hf-office-crc"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path[:0] = [str(ENGINE), str(ENGINE / "scripts")]
import torch
import torch.nn.functional as F
from PIL import Image
from posthoc_controls import load_checkpoint
from domains.cifar100 import load_cifar100
from domains.corruptions import apply_corruption
from episodes.domainshift import DomainShiftLoader, load_domainshift
from adaptation.coordinate import adapt
from adaptation.budget import AdaptBudget
from cifar_full_ft import generate
from evaluation.metrics_analytic import sliced_wasserstein, energy_mmd

OUT = HERE / "experiments"
OUT.mkdir(exist_ok=True)
DEVICE = torch.device("cuda")
torch.set_num_threads(8)
CKPT = EXP / "work/checkpoints/cifar_ds3_step50000.pt"
SPLIT = ENGINE / "artifacts/cifar100_domainshift_c3.json"
SEED = 4321

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, value):
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

class TrackedLoader(DomainShiftLoader):
    def _fetch(self, idx, corruption):
        self.fetch_ids.append(list(map(int, idx)))
        return super()._fetch(idx, corruption)

class Dino:
    def __init__(self, loader, split):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
        self.model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(DEVICE).eval()
        self.classes = list(range(100))
        cache = OUT / "dino100_prototypes.pt"
        if cache.exists():
            obj = torch.load(cache, map_location=DEVICE, weights_only=True)
            assert obj["split_sha256"] == digest(SPLIT)
            self.protos = obj["prototypes"]
        else:
            proto = []
            for fid in self.classes:
                ids = split.classes[fid].src_support[:20]
                assert not set(ids).intersection(split.classes[fid].tgt_query)
                x = loader._fetch(ids, None)
                proto.append(F.normalize(self.features(x).mean(0), dim=0))
            self.protos = torch.stack(proto).to(DEVICE)
            torch.save(dict(prototypes=self.protos.cpu(), classes=self.classes,
                            split_sha256=digest(SPLIT)), cache)

    @torch.inference_mode()
    def features(self, x):
        feats = []
        for j in range(0, len(x), 32):
            ims = [Image.fromarray(((v.detach().float().clamp(-1,1)+1)*127.5).byte()
                                  .permute(1,2,0).cpu().numpy()) for v in x[j:j+32]]
            pixels = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(DEVICE)
            feats.append(F.normalize(self.model(pixel_values=pixels).last_hidden_state[:,0].float(), dim=1).cpu())
        return torch.cat(feats)

    def score(self, x, fid):
        feats = self.features(x).to(DEVICE)
        pred = (feats @ self.protos.T).argmax(1).cpu()
        return dict(semantic_fraction=float((pred == fid).float().mean()),
                    predictions=pred.tolist())

def setup(which):
    model, enc, tr, cfg, step, ema = load_checkpoint(str(CKPT), DEVICE)
    split = load_domainshift(str(SPLIT))
    raw = load_cifar100()
    loader = TrackedLoader(raw, split, which, device=DEVICE,
                           enc_source_images=cfg.episodes.enc_source_images,
                           query_batch=128, seed=SEED)
    loader.fetch_ids = []
    return model, enc, tr, cfg, split, loader

def episodes(loader, split, which, n=None, nested=False):
    rows = []
    fids = split.fine_ids(which)[:n]
    for fid in fids:
        loader.fids = [fid]
        for cor in split.config.corruptions:
            shared = None
            for k in (1,5,20):
                loader.fetch_ids = []
                if nested and shared is not None:
                    b0, id0 = shared
                    tid = split.classes[fid].tgt_support_reserve[:k]
                    b = dataclasses.replace(b0, tgt_support=loader._fetch(tid, cor),
                                            provenance=dict(fine=fid, corruption=cor, k=k))
                    ids = [id0[0], id0[1], list(map(int, tid)), id0[3]]
                else:
                    b = loader.sample(k_shot=k, corruption=cor)
                    ids = loader.fetch_ids[:]
                    if nested: shared = (b, ids)
                assert not set(ids[2]).intersection(ids[3])
                rows.append(dict(fid=fid, cor=cor, k=k, batch=b,
                                 image_ids=dict(zip(("source_support","source_query",
                                                    "target_support","target_query"), ids))))
    return rows

def metrics(x, real):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    return dict(sw=sliced_wasserstein(x.flatten(1), real.flatten(1), n_proj=256, generator=g),
                mmd=energy_mmd(x.flatten(1)[:64], real.flatten(1)[:64]))

def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False)+"\n")

def run_route(model, enc, tr, cfg, ep, strategy, budget, seed):
    # Full-FT puts the U-Net in train mode; its dropout uses the global RNG.
    # Reset it independently of the explicitly supplied diffusion-noising stream.
    torch.manual_seed(seed+2)
    torch.cuda.manual_seed_all(seed+2)
    torch.cuda.synchronize()
    t = time.perf_counter()
    st = adapt(strategy, model, enc, tr, ep["batch"], budget, cfg.diffusion.loss_weighting,
               generator=torch.Generator(device=DEVICE).manual_seed(seed+1))
    torch.cuda.synchronize()
    adap_seconds = time.perf_counter()-t
    x = generate(st.model if st.model is not None else model, st.z, 96, seed, 50, DEVICE)
    torch.cuda.synchronize()
    total_seconds = time.perf_counter()-t
    return x, dict(adaptation_seconds=adap_seconds, total_seconds=total_seconds,
                   adaptation_steps=st.steps_taken, dropout_seed=seed+2)

def preregister():
    protocol = dict(
        version=2,
        status="settings locked before new validation/test outcome inspection",
        correction="Version 1 was archived and excluded after identifying unseeded full-FT dropout. Repeat the identical validation grid/criterion with fixed per-episode dropout. Existing A9 full-FT outputs cannot be reproduced bitwise because their dropout stream was not recorded.",
        random_streams=dict(generation="episode seed",denoising="episode seed + 1",dropout="episode seed + 2"),
        seed=SEED, checkpoint_sha256=digest(CKPT), split_sha256=digest(SPLIT),
        engine_directory=str(ENGINE), script_sha256=digest(__file__),
        B1="On the K=1 A9 test episodes, generate from the clean-source coordinate and apply the known severity-3 corruption. No target image is used. Shared DDIM noise and reference queries with transport.",
        B2=dict(selection_split="first 4 validation classes in split-file order",
                classes=load_domainshift(str(SPLIT)).fine_ids("val")[:4],
                grid=dict(steps=[25,100], lr_weights=[1e-5,1e-4]),
                selection="one global steps/lr pair minimizing equally weighted validation pixel SW over K=1,5,20 and all 3 corruptions",
                fixed_effective_batch=20,
                matching="same full-FT update count and exactly 20 denoising examples per update across K; same architecture/precision; not equal wall-clock across coordinate vs weight adaptation",
                target_only=dict(steps=25, lr=.01, beta0=1, effective_batch=20),
                episodes="nested target support; identical source/query IDs and DDIM initial noise across K",
                inference="post-hoc controlled-budget experiment; no additional independent training seeds"),
        B3=dict(evaluator="frozen facebook/dinov2-small, normalized CLS cosine nearest prototype",
                candidates=100, prototypes="first 20 clean source-support images of each class",
                no_target_query_in_prototypes=True, image_conversion="[-1,1] to uint8 PIL, cached HuggingFace processor",
                calibration="same real target queries for every route",
                arms="transport, target-only, original budget-selected full-FT on exactly regenerated A9 episodes",
                terminology="DINO-100 requested-class fraction; distinct from old CNN consistency and DINO-80 diagnostics"),
        bootstrap=dict(unit="class", paired=True, resamples=10000, seed=20261020,
                       aggregation="equal corruption mean within class, equal class mean",
                       coverage="pointwise, unadjusted; conditional on one trained checkpoint"),
        historical_A9_budget_source="A9_cifar_full_ft.json; no manuscript addition of its previously deferred reproduction fields")
    p = OUT / "protocol_locked.json"
    if p.exists():
        old = json.loads(p.read_text())
        assert old == protocol, "Protocol changed after lock; create a new version rather than overwrite."
    else: write(p, protocol)

def select():
    model, enc, tr, cfg, split, loader = setup("val")
    eps = episodes(loader, split, "val", n=4, nested=True)
    p = OUT / "B2_validation.jsonl"
    done = {(r["episode"], r["route"]) for r in read_rows(p)}
    for i, ep in enumerate(eps):
        seed = SEED + 100*(i//3)
        for steps in (25,100):
            for lr in (1e-5,1e-4):
                name = f"full_ft_J{steps}_lr{lr:g}"
                if (i,name) in done: continue
                b = AdaptBudget(steps=steps, noise_batch=20, lr_weights=lr)
                x, times = run_route(model, enc, tr, cfg, ep, "full_ft", b, seed)
                append(p, dict(episode=i, route=name, fid=ep["fid"], cor=ep["cor"], k=ep["k"],
                               steps=steps, lr_weights=lr, image_ids=ep["image_ids"],
                               generation_seed=seed, **metrics(x,ep["batch"].tgt_query), **times))
                print(f"selection {i+1}/{len(eps)} {name}", flush=True)
    rows = read_rows(p)
    means = {name:float(np.mean([r["sw"] for r in rows if r["route"]==name]))
             for name in sorted({r["route"] for r in rows})}
    assert len(rows)==144
    best = min(means, key=lambda name:(means[name],name))
    r = next(r for r in rows if r["route"]==best)
    write(OUT/"B2_frozen_budget.json", dict(chosen=dict(steps=r["steps"], lr_weights=r["lr_weights"],
                                                      noise_batch=20), selected_on="validation only",
          criterion="one common budget for all K", mean_sw_by_candidate=means,
          validation_sha256=digest(p), protocol_sha256=digest(OUT/"protocol_locked.json")))
    print("Global B2 validation selection frozen.", flush=True)

def evaluate(mode):
    model, enc, tr, cfg, split, loader = setup("test")
    eps = episodes(loader, split, "test", nested=mode=="B2")
    dino = Dino(loader, split)
    original = json.loads((EXP/"work/results/A9_cifar_full_ft.json").read_text())
    selected = json.loads((OUT/"B2_frozen_budget.json").read_text())["chosen"]
    p = OUT/f"{mode}_test.jsonl"
    done = {(r["episode"],r["route"]) for r in read_rows(p)}
    budget = AdaptBudget(steps=cfg.adapt.steps, lr=cfg.adapt.lr, beta0=cfg.adapt.beta0,
                        noise_batch=cfg.adapt.noise_batch if mode=="B1_B3" else 20)
    for i, ep in enumerate(eps):
        seed = SEED+100*(i if mode=="B1_B3" else i//3)
        names = [("transport","transport_no_refine",budget),
                 ("target_only","target_only",budget),
                 ("full_ft","full_ft",budget.replace(**(original["frozen_budget"][str(ep["k"])]
                      if mode=="B1_B3" else selected)))]
        if mode=="B1_B3" and ep["k"]==1:
            names.append(("source_then_corruption","source_reuse_no_refine",budget))
        pending = [a for a in names if (i,a[0]) not in done]
        if not pending: continue
        calibration = dino.score(ep["batch"].tgt_query, ep["fid"])
        for name, strategy, bud in pending:
            # The zero-target route is exactly invariant over K in the nested B2 panel.
            cache = next((r for r in read_rows(p) if mode=="B2" and name=="transport"
                          and r["fid"]==ep["fid"] and r["cor"]==ep["cor"] and r["route"]==name),None)
            if cache:
                row = {**cache, "episode":i, "k":ep["k"], "image_ids":ep["image_ids"],
                       "reused_identical_zero_target_output":True}
            else:
                x, times = run_route(model, enc, tr, cfg, ep, strategy, bud, seed)
                if name=="source_then_corruption":
                    # Synthetic image identifiers: distinct deterministic stream, no real-image ID reuse.
                    gids = torch.arange(96,device=DEVICE)+1_000_000+96*i
                    x = apply_corruption(x, ep["cor"], split.config.severity, gids)
                mm = metrics(x, ep["batch"].tgt_query)
                sc = dino.score(x, ep["fid"])
                row = dict(episode=i, route=name, fid=ep["fid"], cor=ep["cor"], k=ep["k"],
                           image_ids=ep["image_ids"], generation_seed=seed, n_generated=96,
                           n_query=len(ep["batch"].tgt_query), semantic_fraction=sc["semantic_fraction"],
                           semantic_predictions=sc["predictions"],
                           real_semantic_fraction=calibration["semantic_fraction"],
                           real_semantic_predictions=calibration["predictions"],
                           budget=dataclasses.asdict(bud), **mm, **times)
                if i<9:
                    torch.save(x[:8].cpu(), OUT/f"{mode}_{i:03d}_{name}_examples.pt")
                if mode=="B1_B3" and name!="source_then_corruption":
                    oldname={"transport":"transport","target_only":"target only","full_ft":"full fine-tune"}[name]
                    j=i//3
                    row["archived_sw"] = original["per_episode"][oldname][str(ep["k"])]["sw"][j]
                    row["regeneration_sw_difference"] = row["sw"]-row["archived_sw"]
            append(p,row)
        print(f"{mode} {i+1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']}", flush=True)
    print(f"{mode} complete", flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all","select","B1_B3","B2"], default="all")
    a=parser.parse_args()
    preregister()
    if a.stage in ("all","select"): select()
    if a.stage in ("all","B1_B3"): evaluate("B1_B3")
    if a.stage in ("all","B2"): evaluate("B2")

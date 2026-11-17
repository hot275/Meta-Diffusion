"""ICLR 2027 rebuttal, external baselines: the CDM mechanism on the matched CIFAR backbone.

CDM is reviewer CFKS's reference [2]: Gupta, Hayat, Dhall and Do, "Conditional Distribution
Modelling for Few-Shot Image Synthesis with Diffusion Models", ACCV 2024 (arXiv 2404.16556).
No official implementation is public, and the paper's pipeline trains a VQ-VAE, a ResNet-50
feature extractor and a latent diffusion model from scratch (about 24 h per dataset on the
authors' GPU) before 50k inversion steps. This script is therefore NOT the official CDM. It
transplants CDM's three test-time steps onto the frozen headline Meta-Diff checkpoint, whose
per-image coordinate z = r_psi({x}) plays the role of CDM's conditioning feature f(x):

  1. seen-class statistics: for every training (class, domain) concept, the per-dimension
     mean and unbiased variance of per-image coordinates (CDM eqs. 1-3); clean concepts use
     the class's source pool, corrupted ones its target pool, 100 images each
  2. unseen class: mu = mean of the K_T support coordinates (eq. 4); sigma^2 = mean of the
     variances of the 2 nearest seen concepts by Euclidean distance between means (eq. 5,
     the paper's setting of 2 neighbours)
  3. inversion: (mu, log sigma) refined by the denoising loss on the K_T support images with
     reparameterised z = mu + sigma * xi (eq. 8, Algorithm 2), Adam; J and the learning
     rate chosen on validation episodes (grid J in {0, 25, 100, 400}, lr in {1e-3, 1e-2})
Generation: one z_j = mu + sigma * xi_j per sample (xi seeded with episode seed + 3), the
shared DDIM-50 initial noise of the episode. CDM's classifier-free guidance has no
counterpart here (the backbone was not trained with condition dropout) and is omitted.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
_spec = importlib.util.spec_from_file_location("lora_cifar_ro", HERE / "lora_cifar.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)
B, EA = L.B, L.EA

import torch                                                  # noqa: E402
from diffusion.forward import q_sample                        # noqa: E402
from diffusion.losses import denoising_loss                   # noqa: E402
from diffusion.sampler import ddim_sample                     # noqa: E402

GRID_J = (0, 25, 100, 400)
GRID_LR = (1e-3, 1e-2)
N_SEEN = 100
N_NEIGHBOURS = 2


@torch.no_grad()
def per_image(enc, x: torch.Tensor) -> torch.Tensor:
    return torch.stack([enc(x[i:i + 1]) for i in range(len(x))])


@torch.no_grad()
def seen_statistics(enc, dev) -> dict:
    path = WORK / "cdm_seen_stats.pt"
    if path.exists():
        return torch.load(path, map_location=dev, weights_only=False)
    _, _, _, cfg, split, loader = L.setup("train", dev)
    means, vars_, meta = [], [], []
    for fid in split.fine_ids("train"):
        cs = split.classes[fid]
        src = np.concatenate([cs.src_support, cs.src_query])[:N_SEEN]
        tgt = np.concatenate([cs.tgt_support_reserve, cs.tgt_query])[:N_SEEN]
        for dom, ids in [("clean", src)] + [(c, tgt) for c in split.config.corruptions]:
            z = per_image(enc, loader._fetch(ids, None if dom == "clean" else dom))
            means.append(z.mean(0)); vars_.append(z.var(0, unbiased=True))
            meta.append(dict(fid=int(fid), domain=dom))
    out = dict(mean=torch.stack(means), var=torch.stack(vars_), meta=meta, n_per_concept=N_SEEN)
    assert out["mean"].shape[0] == 240
    torch.save(out, path)
    return out


def unseen_prior(enc, support, stats):
    z = per_image(enc, support)
    mu = z.mean(0)
    d = (stats["mean"] - mu).norm(dim=1)
    nn_idx = torch.topk(d, N_NEIGHBOURS, largest=False).indices
    var = stats["var"][nn_idx].mean(0)
    return mu, var, nn_idx.tolist()


def invert(model, mu, var, support, steps, lr, noise_batch, weighting, gen):
    m = mu.detach().clone().requires_grad_(True)
    ls = (0.5 * var.clamp_min(1e-12).log()).detach().clone().requires_grad_(True)
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)
    snaps = {0: (m.detach().clone(), ls.detach().clone())}
    if steps:
        opt = torch.optim.Adam([m, ls], lr=lr)
        k = int(support.shape[0])
        for s in range(1, max(steps) + 1):
            reps = max(1, noise_batch // k)
            x0 = support.repeat(reps, 1, 1, 1)
            nb = q_sample(model.schedule, x0, generator=gen)
            xi = torch.randn(x0.shape[0], m.shape[0], device=x0.device, generator=gen)
            z = m.unsqueeze(0) + ls.exp().unsqueeze(0) * xi
            loss = denoising_loss(nb.eps, model.eps_hat(nb.x_t, nb.t, z), nb.t, model.schedule, weighting, 5.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if s in steps:
                snaps[s] = (m.detach().clone(), ls.detach().clone())
    for p, was in saved:
        p.requires_grad_(was)
    return snaps


@torch.no_grad()
def generate(model, mu, log_sigma, n, seed, dev):
    xi = torch.randn(n, mu.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(seed + 3))
    Z = mu.unsqueeze(0) + log_sigma.exp().unsqueeze(0) * xi
    g = torch.Generator(device=dev).manual_seed(seed)
    return ddim_sample(model.schedule, lambda x_t, t: model.eps_hat(x_t, t, Z), (n, 3, 32, 32), dev,
                       n_steps=50, eta=0.0, generator=g, clip_x0=1.0)


def run(a, which: str) -> None:
    from single_instance import hold_job_lock
    hold_job_lock(WORK / "locks" / f"cdm_{which}.lock")
    dev = torch.device(a.device)
    B.DEVICE = dev
    WORK.mkdir(parents=True, exist_ok=True)
    model, enc, tr, cfg, split, loader = L.setup(which, dev)
    stats = seen_statistics(enc, dev)
    if which == "val":
        eps = B.episodes(loader, split, "val", n=L.VAL_CLASSES)
        grid = [(j, lr) for lr in GRID_LR for j in GRID_J]
        rows_path = WORK / "cdm_val_rows.jsonl"
    else:
        chosen = json.loads((WORK / "cdm_frozen_budget.json").read_text(encoding="utf-8"))["chosen"]
        eps = B.episodes(loader, split, "test")
        rows_path = WORK / "cdm_test_rows.jsonl"
        from evaluation.instruments import train_class_instrument
        dino = B.Dino(loader, split)
        cnn, cnn_meta = train_class_instrument(B.load_cifar100(), split, "test", dev, seed=B.SEED, epochs=8)
        cnn.eval()
        arch = {r["episode"]: r for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl") if r["route"] == "transport"}
    done = {(r["episode"], r.get("J"), r.get("lr")) for r in EA.read_rows(rows_path)}
    for i, ep in enumerate(eps):
        if a.limit and i >= a.limit:
            break
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        sup = ep["batch"].tgt_support
        if which == "test":
            assert arch[i]["image_ids"] == ep["image_ids"]
            c = chosen[str(ep["k"])]
            grid = [(c["J"], c["lr"])]
            if (i, None, None) not in done:
                # transport regenerated in this run, scored by the same instrument instances, so
                # the paired comparison never mixes instruments trained in different runs
                st = B.adapt("transport_no_refine", model, enc, tr, ep["batch"], L.AdaptBudget(steps=0),
                             cfg.diffusion.loss_weighting)
                xt = B.generate(model, st.z, a.n_samples, seed, 50, dev)
                mt = B.metrics(xt, real)
                trow = dict(episode=i, route="transport", J=None, lr=None, fid=ep["fid"], cor=ep["cor"],
                            k=ep["k"], seed=seed, sw=mt["sw"], mmd=mt["mmd"],
                            dino=dino.score(xt, ep["fid"])["semantic_fraction"],
                            cnn=float((cnn(xt).argmax(1) == cnn_meta["fine_to_row"][ep["fid"]]).float().mean()),
                            real_dino=dino.score(real, ep["fid"])["semantic_fraction"],
                            target_images_used=0, trainable_params_at_test=0)
                if a.n_samples == 96:
                    trow["archived_sw_gap"] = abs(trow["sw"] - arch[i]["sw"])
                    assert trow["archived_sw_gap"] < 1e-5, (i, trow["archived_sw_gap"])
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(trow) + "\n")
        todo = [(j, lr) for j, lr in grid if (i, j, lr) not in done]
        if not todo:
            continue
        mu, var, nn_idx = unseen_prior(enc, sup, stats)
        for lr in sorted({lr for _, lr in todo}):
            js = sorted({j for j, l2 in todo if l2 == lr})
            gen = torch.Generator(device=dev).manual_seed(seed + 1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            snaps = invert(model, mu, var, sup, set(j for j in js if j), lr, cfg.adapt.noise_batch,
                           cfg.diffusion.loss_weighting, gen)
            secs = time.perf_counter() - t0
            for j in js:
                m, ls = snaps[j]
                x = generate(model, m, ls, a.n_samples, seed, dev)
                mm = B.metrics(x, real)
                row = dict(episode=i, route="cdm_mech", J=j, lr=lr, fid=ep["fid"], cor=ep["cor"], k=ep["k"],
                           seed=seed, sw=mm["sw"], mmd=mm["mmd"], neighbours=[stats["meta"][n] for n in nn_idx],
                           sigma_mean=float(ls.exp().mean()), inversion_seconds_upto_max=secs,
                           trainable_params_at_test=2 * int(mu.numel()), target_images_used=int(ep["k"]))
                if which == "test":
                    row.update(dino=dino.score(x, ep["fid"])["semantic_fraction"],
                               cnn=float((cnn(x).argmax(1) == cnn_meta["fine_to_row"][ep["fid"]]).float().mean()),
                               real_dino=dino.score(real, ep["fid"])["semantic_fraction"])
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        print(f"{which} {i + 1}/{len(eps)} class={ep['fid']} {ep['cor']} K={ep['k']}", flush=True)
    if which == "test" and not a.limit:
        summarise(rows_path)
    if which == "val" and not a.limit:
        rows = EA.read_rows(rows_path)
        chosen = {}
        for k in (1, 5, 20):
            means = {}
            for r in rows:
                if r["k"] == k:
                    means.setdefault((r["J"], r["lr"]), []).append(r["sw"])
            assert all(len(v) == 3 * L.VAL_CLASSES for v in means.values()), "incomplete grid"
            means = {c: float(np.mean(v)) for c, v in means.items()}
            best = min(means, key=lambda c: (means[c], c[0], c[1]))
            chosen[str(k)] = dict(J=best[0], lr=best[1], mean_val_sw=means[best])
        (WORK / "cdm_frozen_budget.json").write_text(json.dumps(dict(
            chosen=chosen, selected_on="validation only (first 4 validation classes)",
            criterion="per K_T, minimum mean validation pixel SW", grid=dict(J=GRID_J, lr=GRID_LR),
            validation_rows_sha256=L.digest(rows_path)), indent=2), encoding="utf-8")
        print(json.dumps(chosen, indent=1))


def summarise(rows_path: Path) -> dict:
    """Means and paired CDM-style transplant - transport (same episodes, seeds and instrument
    instances), per K_T and pooled; class-cluster bootstrap, 10,000 resamples, seed 20261020."""
    rows = EA.read_rows(rows_path)
    key = {(r["episode"], r["route"]): r for r in rows}
    n_cls = len({r["fid"] for r in rows})
    idx = np.random.default_rng(20261020).integers(0, n_cls, size=(10000, n_cls))
    out = {"label": "CDM-style transplant on the Meta-Diff backbone, NOT the official CDM (no public code)",
           "note": "paired effect = cdm_mech - transport for SW/MMD, transport - cdm_mech for DINO/CNN; "
                   "positive favours zero-target transport. CDM uses K_T target images; transport none.",
           "means": {}, "paired": {}}
    for slice_k in (1, 5, 20, "pooled"):
        sel = [r for r in rows if slice_k == "pooled" or r["k"] == slice_k]
        for route in ("transport", "cdm_mech"):
            for m in ("sw", "mmd", "dino", "cnn", "real_dino"):
                by = {}
                for r in sel:
                    if r["route"] == route:
                        by.setdefault(r["fid"], []).append(r[m])
                if by:
                    out["means"][f"{route}|K={slice_k}|{m}"] = EA.class_boot(by, idx)
        for m in ("sw", "mmd", "dino", "cnn"):
            by = {}
            for r in sel:
                if r["route"] == "cdm_mech":
                    o = key[(r["episode"], "transport")]
                    by.setdefault(r["fid"], []).append(r[m] - o[m] if m in ("sw", "mmd") else o[m] - r[m])
            out["paired"][f"cdm_mech vs transport|K={slice_k}|{m}"] = EA.class_boot(by, idx)
    cd = [r for r in rows if r["route"] == "cdm_mech"]
    out["cost"] = {f"K={k}": dict(J=sorted({r["J"] for r in cd if r["k"] == k}),
                                  trainable_params_at_test=sorted({r["trainable_params_at_test"] for r in cd if r["k"] == k}),
                                  mean_inversion_seconds=float(np.mean([r["inversion_seconds_upto_max"] for r in cd if r["k"] == k])))
                   for k in (1, 5, 20)}
    (WORK / "cdm_test_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("select", "test"), required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--smoke", action="store_true", help="own folder, tiny grid; never reported")
    a = ap.parse_args()
    if a.smoke:
        global WORK, GRID_J, GRID_LR
        WORK, GRID_J, GRID_LR = HERE / "work" / "cdm_smoke", (0, 2), (1e-2,)
    run(a, "val" if a.mode == "select" else "test")


if __name__ == "__main__":
    main()

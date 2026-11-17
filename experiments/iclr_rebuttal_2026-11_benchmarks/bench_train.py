"""Train one arm on one benchmark (E3, E4, E2): Meta-Diff or the direct-conditioned generator.

Architecture and optimisation are the Office-Home E4 protocol of
experiments/iclr_rebuttal_2026-11/office_relation.py, unchanged: FiLM U-Net (per-block
modulation, 64 base channels, channel_mult (1, 2, 2), two residual blocks, attention at 16),
k = 16, linear transport z_tilde_T = A z_S + b_c (shared A, one bias per relation), M_S = 16,
16 source and 20 target queries, K_T = 10, two accumulated noise draws (effective batch 64),
AdamW 2e-4 with 500 warm-up steps, EMA 0.999, bf16 autocast, seed 12345.

Arms (both evaluate every branch on every update, so the episode stream, the noise draws
and the initial weights are identical and only the back-propagated loss differs):

    meta    L_S + lam_T L_T + lam_tr L_tr + lam_z (|z_S|^2 + |z_T|^2)   Meta-Diff (training/meta_train.py)
    direct  lam_tr L_tr + lam_z |z_S|^2       epsilon(x_t, t, A r(D_S) + b_c): conditioned on the
                                              source set and relation only, never decoding a
                                              source set or a target set in a shared coordinate

The direct arm is the CIFAR `direct` arm of iclr_rebuttal_2026-11/train_arm.py moved to this
architecture. Its conditioning input A r(D_S) + b_c is a learned linear function of (z_S, c),
i.e. epsilon(x_t, t, z_S, c) with exactly the Meta-Diff conditioning parameter count.

Usage (from any directory):
    python bench_train.py domainnet meta                       # 50k updates on the GPU
    python bench_train.py domainnet direct --n-train 20        # E4 subset
    python bench_train.py officehome_smoke meta --verify       # equivalence and scope checks
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

ARMS = ("meta", "direct")
OBJECTIVE = {
    "meta": "L_S + lam_T*L_T + lam_tr*L_tr + lam_z*(|z_S|^2+|z_T|^2)",
    "direct": "lam_tr*L_tr + lam_z*|z_S|^2",
}


def hash_state(mod) -> str:
    h = hashlib.sha256()
    for k, v in mod.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_step(arm: str):
    """training/meta_train.meta_step line for line, with the loss assembled per arm."""
    import torch
    from training import meta_train as mt

    def step(model, encoder, transport, batch, cfg):
        sched = model.schedule
        w, gamma = cfg.diffusion.loss_weighting, cfg.diffusion.min_snr_gamma
        z_s, z_enc_t, z_tld_t = mt.compute_coordinates(encoder, transport, batch)
        if model.training:
            model.update_center(z_s, z_enc_t)
        nb_s = mt.q_sample(sched, batch.src_query)
        n_s = batch.src_query.shape[0]
        eps_s = model.eps_hat(nb_s.x_t, nb_s.t, z_s.unsqueeze(0).expand(n_s, -1))
        l_src = mt.denoising_loss(nb_s.eps, eps_s, nb_s.t, sched, w, gamma)
        nb_t = mt.q_sample(sched, batch.tgt_query)
        n_t = batch.tgt_query.shape[0]
        eps_tgt, eps_trans = model.eps_hat_many(
            nb_t.x_t, nb_t.t,
            [z_enc_t.unsqueeze(0).expand(n_t, -1), z_tld_t.unsqueeze(0).expand(n_t, -1)])
        l_tgt = mt.denoising_loss(nb_t.eps, eps_tgt, nb_t.t, sched, w, gamma)
        l_trans = mt.denoising_loss(nb_t.eps, eps_trans, nb_t.t, sched, w, gamma)
        t = cfg.train
        zs2, zt2 = z_s.pow(2).sum(), z_enc_t.pow(2).sum()
        if arm == "meta":
            l_z = zs2 + zt2
            loss = l_src + t.lambda_tgt * l_tgt + t.lambda_trans * l_trans + t.lambda_z * l_z
        elif arm == "direct":
            l_z = zs2
            loss = t.lambda_trans * l_trans + t.lambda_z * l_z
        else:
            raise ValueError(arm)
        with torch.no_grad():
            metrics = {
                "L_meta": loss.item(), "L_src": l_src.item(), "L_tgt": l_tgt.item(),
                "L_trans": l_trans.item(), "L_z": l_z.item(),
                "trans_gain": (l_tgt - l_trans).item(), "|z_S|": z_s.norm().item(),
                "z_center_norm": model.z_center.norm().item(),
                "|z_enc_T|": z_enc_t.norm().item(),
                "|dz_transport|": (z_tld_t - z_s).norm().item(),
                "|z_tld-z_enc|": (z_tld_t - z_enc_t).norm().item(),
                "M_S": float(batch.src_support.shape[0]), "K_T": float(batch.tgt_support.shape[0]),
                "n_src_query": float(batch.src_query.shape[0]),
                "n_tgt_query": float(batch.tgt_query.shape[0]),
                "relation": float(batch.relation),
            }
        return mt.MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_tld_t, metrics=metrics)

    return step


def configure(dataset: str, arm: str, n_train: int | None, steps: int | None, device: str | None,
              tag: str = ""):
    from config.base_config import BaseConfig
    table = bc.load_table(dataset)
    cfg = BaseConfig()
    cfg.episodes.scheme = "officehome"     # selects the effective-64 accumulation in training/loop._run
    cfg.episodes.officehome_path = ""      # not read: the loaders below are passed to _run directly
    cfg.episodes.enc_source_images = bc.PROTOCOL["m_s"]
    cfg.episodes.query_batch = bc.PROTOCOL["n_tgt_query_train"]
    cfg.episodes.k_shots = (bc.PROTOCOL["k_train"],)
    cfg.model.k = 16
    cfg.model.backbone = "film_unet"
    cfg.model.score_model = "film"
    cfg.model.backbone_kwargs = dict(base_channels=64, channel_mult=(1, 2, 2), num_res_blocks=2,
                                     attn_resolutions=(16,), image_size=bc.PROTOCOL["image_size"],
                                     image_channels=3, k=16, film_mode="per_block")
    cfg.model.transport_kind = "linear"
    n_rel = len(table.targets)
    cfg.model.n_relations = n_rel if n_rel > 1 else None
    cfg.train.steps = steps or 50000
    cfg.train.ckpt_every = 5000 if not steps else max(steps, 1)
    cfg.train.diagnose_every = 5000 if not steps else max(steps, 1)
    cfg.train.log_every = 50
    cfg.train.lr = 2e-4
    cfg.train.ema_decay = .999
    cfg.train.grad_accum_steps = 2
    cfg.global_seed = 12345
    if device:
        cfg.device = device
    classes = bc.train_class_subset(table, n_train)
    n_tag = f"_n{len(classes)}" if n_train else ""
    cfg.run_name = f"{dataset}_{arm}{n_tag}_film_linear_seed12345{tag}" + ("_smoke" if steps else "")
    return cfg, table, classes


def build_loaders(cfg, table, classes, device):
    import torch
    Loader = bc.make_loader_class()
    pools = bc.load_pools(table, create=True)
    loader = Loader(table, "train", device, classes=classes, seed=cfg.global_seed).to_device()
    diag = Loader(table, "val", device, pools=pools, seed=cfg.global_seed + 1).share_images_with(loader)
    assert set(loader.fids) == set(classes) and set(classes) <= set(table.split["train"])
    assert not set(loader.fids) & (set(table.split["val"]) | set(table.split["test"]))
    return loader, diag, pools


def initial_hashes(cfg) -> dict:
    import torch
    from training import loop
    torch.manual_seed(cfg.global_seed)
    m0, e0, t0 = loop.build(cfg, torch.device("cpu"))
    return {"model": hash_state(m0), "encoder": hash_state(e0), "transport": hash_state(t0)}


def verify(cfg, table, classes, device) -> dict:
    """The meta arm reproduces training/meta_train.meta_step exactly; the direct arm's
    gradient reaches the encoder, A and the backbone, and its loss contains no source or
    target-set denoising term; both arms start from identical weights."""
    import numpy as np
    import torch
    from training import loop
    from training.meta_train import meta_step

    dev = torch.device(device)
    loader, diag, _ = build_loaders(cfg, table, classes, dev)
    torch.manual_seed(cfg.global_seed)
    model, enc, tr = loop.build(cfg, dev)
    batch = loader.sample()
    rep = {"train_classes": len(classes), "relations": table.relation_names,
           "short_training_pairs": loader.short}
    for m in (model, enc, tr):
        m.train()
    torch.manual_seed(0)
    ref = meta_step(model, enc, tr, batch, cfg).loss
    torch.manual_seed(0)
    mine = make_step("meta")(model, enc, tr, batch, cfg).loss
    assert torch.equal(ref, mine), f"meta arm differs from meta_step: {ref.item()} vs {mine.item()}"
    rep["meta_equals_meta_step"] = float(ref.detach())

    def touched(params) -> bool:
        return any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)

    # The FiLM projection of z starts at zero, so at initialisation no gradient can reach
    # the transport through the denoiser. A few meta steps make z matter before the scope
    # of each arm's gradient is checked.
    opt = torch.optim.Adam([p for m in (model, enc, tr) for p in m.parameters()], lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        make_step("meta")(model, enc, tr, loader.sample(), cfg).loss.backward()
        opt.step()
    for arm in ARMS:
        for m in (model, enc, tr):
            m.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        out = make_step(arm)(model, enc, tr, batch, cfg)
        out.loss.backward()
        got = {"encoder": touched(enc.parameters()), "transport_A": touched([tr.A.weight]),
               "transport_bias": touched(tr.bias_table.parameters()),
               "backbone": touched(model.parameters())}
        assert all(got.values()), (arm, got)
        rep[f"grad_scope_{arm}"] = got
        lam = cfg.train
        m_ = out.metrics
        if arm == "direct":
            expect = lam.lambda_trans * m_["L_trans"] + lam.lambda_z * m_["L_z"]
            assert abs(expect - m_["L_meta"]) < 1e-4 * max(1, abs(expect)), (expect, m_["L_meta"])
    # the direct arm's loss must not change when the source queries are replaced
    torch.manual_seed(0)
    a = make_step("direct")(model, enc, tr, batch, cfg).loss
    b2 = type(batch)(batch.src_support, torch.randn_like(batch.src_query), batch.tgt_support,
                     batch.tgt_query, batch.relation, batch.provenance)
    torch.manual_seed(0)
    b = make_step("direct")(model, enc, tr, b2, cfg).loss
    assert torch.allclose(a, b), "direct arm reads the source queries"
    rep["direct_ignores_source_queries"] = True
    # identical initial weights across arms: the build consumes the same seed in both
    h1 = initial_hashes(cfg)
    h2 = initial_hashes(cfg)
    assert h1 == h2
    rep["initial_sha256"] = h1
    # episode stream: two loaders with the training seed give the same first episodes
    Loader = bc.make_loader_class()
    l1 = Loader(table, "train", dev, classes=classes, seed=cfg.global_seed).share_images_with(loader)
    l2 = Loader(table, "train", dev, classes=classes, seed=cfg.global_seed).share_images_with(loader)
    for _ in range(5):
        e1, e2 = l1.sample(), l2.sample()
        assert e1.provenance == e2.provenance and torch.equal(e1.src_support, e2.src_support)
    rep["episode_stream_deterministic"] = True
    # relations are sampled and every training class has images in every domain
    rels = [l1.sample().provenance["relation"] for _ in range(60)]
    assert set(rels) == set(range(len(table.targets))), rels
    n_params = {"phi": sum(p.numel() for p in model.parameters()),
                "encoder": sum(p.numel() for p in enc.parameters()),
                "transport": sum(p.numel() for p in tr.parameters())}
    rep["parameters"] = n_params
    del np
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--n-train", type=int, default=None, help="E4: number of training classes")
    ap.add_argument("--steps", type=int, default=None, help="override, smoke tests only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    import numpy as np
    import torch
    from training import loop

    cfg, table, classes = configure(a.dataset, a.arm, a.n_train, a.steps, a.device, a.tag)
    out = bc.WORK / a.dataset
    ckdir = (out / "checkpoints").resolve()
    ckdir.mkdir(parents=True, exist_ok=True)
    cfg.train.ckpt_dir = str(ckdir)
    if a.verify:
        rep = verify(cfg, table, classes, a.device)
        print(json.dumps(rep, indent=1))
        bc.write_json(out / f"verify_{a.arm}{'_n' + str(a.n_train) if a.n_train else ''}.json", rep)
        return
    if any(ckdir.glob(f"{cfg.run_name}_step*.pt")):
        raise FileExistsError(f"refusing to overwrite {cfg.run_name}")
    # One copy per run: an orphaned launcher once survived TaskStop on this machine (the
    # the baseline experiments hit the same), and two copies would write the same checkpoints.
    import os
    lock = ckdir / f"{cfg.run_name}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)       # raises if another copy holds it
    os.write(fd, f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
    os.close(fd)

    torch.manual_seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    loader, diag, pools = build_loaders(cfg, table, classes, dev)
    init = initial_hashes(cfg)
    torch.manual_seed(cfg.global_seed)          # initial_hashes consumed the stream; restart it
    np.random.seed(cfg.global_seed)
    meta = {"dataset": a.dataset, "arm": a.arm, "objective": OBJECTIVE[a.arm],
            "train_classes": classes, "n_train_classes": len(classes),
            "relations": table.relation_names, "table_provenance": table.provenance,
            "pools_sha256": bc.sha256_file(bc.pools_path(a.dataset)),
            "short_training_pairs": loader.short, "initial_sha256": init,
            "steps_override": a.steps}

    def save(path, step, cfg_, model, encoder, transport, opt, ema):
        torch.save({"step": step, "config": dataclasses.asdict(cfg_), "bench": meta,
                    "model": model.state_dict(), "encoder": encoder.state_dict(),
                    "transport": transport.state_dict(), "optimizer": opt.state_dict(),
                    "ema": ema.shadow}, path)

    loop.save_checkpoint = save
    loop.meta_step = make_step(a.arm)
    bc.write_json(out / f"train_{cfg.run_name}.json",
                  {**meta, "config": dataclasses.asdict(cfg), "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"ARM {a.arm} on {a.dataset}: {OBJECTIVE[a.arm]} | {len(classes)} training classes | "
          f"relations {table.relation_names} | steps {cfg.train.steps}", flush=True)
    t0 = time.time()
    torch.manual_seed(cfg.global_seed)
    loop._run(cfg, dev, loader, diag, None)
    rec = json.loads((out / f"train_{cfg.run_name}.json").read_text(encoding="utf-8"))
    rec.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=time.time() - t0)
    bc.write_json(out / f"train_{cfg.run_name}.json", rec)


if __name__ == "__main__":
    main()

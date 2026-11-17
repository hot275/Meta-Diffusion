"""ICLR 2027 rebuttal, experiments E1 and E2: matched training arms on the headline path.

Each arm replays the exact training path of the headline CIFAR checkpoint, the `cifar_ds3`
job of experiments/linear_transport_replacement_2026-09-24/replay_train.py: legacy engine,
linear transport A z + b_c, seed 12345, 50,000 updates, the same episode stream. The only
change is which terms of the meta-objective are back-propagated.

    meta    L_S + lam_T L_T + lam_tr L_tr + lam_z (|z_S|^2 + |z_T|^2)   headline objective
    direct  lam_tr L_tr + lam_z |z_S|^2       generator conditioned on A r(D_S) + b_c only
    notgt   L_S + lam_tr L_tr + lam_z |z_S|^2  Meta-Diff with lam_T = 0
    fsdm    lam_T L_T + lam_z |z_T|^2          generator conditioned on r(D_T) only

Every branch is still evaluated on every update. The random-number streams, the episodes
and the initial weights therefore match the headline run exactly, and only the gradient
differs. `meta` exists to prove that equivalence (--verify); at the headline seed it is not
retrained.

Extra training seeds (STATUS.md, N2). `--seed S` with S != 12345 replaces the global seed,
which drives the initial weights, the episode stream and the noising draws. Run names carry
the seed (`rebuttal_<arm>_seed<S>`), `meta` may then be trained, and the check against the
headline initial weights is replaced by two others: the weights must differ from the
headline's, and every arm trained with the same S must start from identical weights
(`work/init_seed<S>.json`, written by the first arm and asserted by the rest).

Usage (from any directory):
    python train_arm.py direct                 # full 50k-update run on the GPU
    python train_arm.py fsdm --verify          # CPU equivalence and gradient-scope checks
    python train_arm.py meta --seed 23456      # headline objective, second training seed
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments" / "linear_transport_replacement_2026-09-24"
ENGINE = EXP / "engines" / "legacy"
ARMS = ("meta", "direct", "notgt", "fsdm")
HEADLINE_SEED = 12345
OBJECTIVE = {
    "meta": "L_S + lam_T*L_T + lam_tr*L_tr + lam_z*(|z_S|^2+|z_T|^2)",
    "direct": "lam_tr*L_tr + lam_z*|z_S|^2",
    "notgt": "L_S + lam_tr*L_tr + lam_z*|z_S|^2",
    "fsdm": "lam_T*L_T + lam_z*|z_T|^2",
}


def hash_state(mod) -> str:
    h = hashlib.sha256()
    for k, v in mod.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_step(arm: str, mt, torch):
    """The legacy meta_step, line for line, with the loss assembled per arm."""

    def step(model, encoder, transport, batch, cfg):
        sched = model.schedule
        w, gamma = cfg.diffusion.loss_weighting, cfg.diffusion.min_snr_gamma
        z_s, z_enc_t, z_tld_t = mt.compute_coordinates(encoder, transport, batch)

        nb_s = mt.q_sample(sched, batch.src_query)
        n_s = batch.src_query.shape[0]
        eps_s = model.eps_hat(nb_s.x_t, nb_s.t, z_s.unsqueeze(0).expand(n_s, -1))
        l_src = mt.denoising_loss(nb_s.eps, eps_s, nb_s.t, sched, w, gamma)

        nb_t = mt.q_sample(sched, batch.tgt_query)
        n_t = batch.tgt_query.shape[0]
        eps_tgt, eps_trans = model.eps_hat_many(
            nb_t.x_t, nb_t.t,
            [z_enc_t.unsqueeze(0).expand(n_t, -1), z_tld_t.unsqueeze(0).expand(n_t, -1)],
        )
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
        elif arm == "notgt":
            l_z = zs2
            loss = l_src + t.lambda_trans * l_trans + t.lambda_z * l_z
        elif arm == "fsdm":
            l_z = zt2
            loss = t.lambda_tgt * l_tgt + t.lambda_z * l_z
        else:
            raise ValueError(arm)

        with torch.no_grad():
            metrics = {
                "L_meta": loss.item(), "L_src": l_src.item(), "L_tgt": l_tgt.item(),
                "L_trans": l_trans.item(), "L_z": l_z.item(),
                "trans_gain": (l_tgt - l_trans).item(),
                "|z_S|": z_s.norm().item(), "|z_enc_T|": z_enc_t.norm().item(),
                "|dz_transport|": (z_tld_t - z_s).norm().item(),
                "|z_tld-z_enc|": (z_tld_t - z_enc_t).norm().item(),
                "M_S": float(batch.src_support.shape[0]), "K_T": float(batch.tgt_support.shape[0]),
                "n_src_query": float(batch.src_query.shape[0]),
                "n_tgt_query": float(batch.tgt_query.shape[0]),
            }
        return mt.MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_tld_t,
                              metrics=metrics)

    return step


def configure(arm: str, steps: int | None, device: str | None, out: Path,
              seed: int = HEADLINE_SEED):
    """Reproduce replay_train.py's cifar_ds3 configuration and return (cfg, modules)."""
    job = next(j for j in json.loads((EXP / "training_plan.json").read_text())
               if j["id"] == "cifar_ds3")
    sys.path.insert(0, str(ENGINE))
    sys.path.append(str(EXP))
    os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
    os.chdir(ENGINE)
    import torch
    from affine_transport import LinearTransport
    from config.base_config import BaseConfig
    from domains import cifar100
    from training import loop
    from training import meta_train as mt

    cifar100.load_cifar100.__defaults__ = (os.environ["CIFAR100_ROOT"],)
    cfg = BaseConfig()
    for section, values in job["source_config"].items():
        if isinstance(values, dict) and hasattr(cfg, section):
            obj = getattr(cfg, section)
            for key, value in values.items():
                setattr(obj, key, value)
        else:
            setattr(cfg, section, values)
    cfg.episodes.domainshift_path = str(ENGINE / "artifacts" / "cifar100_domainshift_c3.json")
    ckdir = out / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)
    cfg.train.ckpt_dir = str(ckdir)
    assert cfg.global_seed == HEADLINE_SEED, "headline job no longer uses seed 12345"
    cfg.global_seed = seed
    cfg.run_name = (f"rebuttal_{arm}" + ("" if seed == HEADLINE_SEED else f"_seed{seed}")
                    + ("_smoke" if steps else ""))
    if steps:
        cfg.train.steps = steps
    if device:
        cfg.device = device
    cfg.model.transport_kind = "linear"
    loop.Transport = LinearTransport
    return cfg, torch, loop, mt, job


def initial_hashes(cfg, torch, loop) -> dict:
    torch.manual_seed(cfg.global_seed)
    m0, e0, t0 = loop.build(cfg, torch.device("cpu"))
    out = {"model": hash_state(m0), "encoder": hash_state(e0)}
    del m0, e0, t0
    return out


def verify(arm: str, cfg, torch, loop, mt) -> dict:
    """CPU checks: `meta` reproduces the legacy loss exactly; each arm's gradient reaches
    only the modules its objective names."""
    from domains.cifar100 import load_cifar100
    from episodes.domainshift import DomainShiftLoader, load_domainshift

    dev = torch.device("cpu")
    split = load_domainshift(cfg.episodes.domainshift_path)
    raw = load_cifar100()
    loader = DomainShiftLoader(raw, split, "train", device=dev,
                               enc_source_images=cfg.episodes.enc_source_images,
                               query_batch=cfg.episodes.query_batch,
                               k_shots=cfg.episodes.k_shots, seed=cfg.global_seed)
    assert set(loader.fids) == set(split.fine_ids("train")), "training loader left the train split"
    torch.manual_seed(cfg.global_seed)
    model, enc, tr = loop.build(cfg, dev)
    batch = loader.sample()
    report = {"train_fids": len(loader.fids)}

    torch.manual_seed(0)
    ref = mt.meta_step(model, enc, tr, batch, cfg).loss
    torch.manual_seed(0)
    mine = make_step("meta", mt, torch)(model, enc, tr, batch, cfg).loss
    assert torch.equal(ref, mine), f"meta arm differs from legacy: {ref.item()} vs {mine.item()}"
    report["meta_equals_legacy_loss"] = float(ref.detach())

    for name in ("direct", "notgt", "fsdm"):
        for m in (model, enc, tr):
            m.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        out = make_step(name, mt, torch)(model, enc, tr, batch, cfg)
        out.loss.backward()
        def touched(params) -> bool:
            return any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)

        got = {"encoder": touched(enc.parameters()), "transport_A": touched([tr.A.weight]),
               "backbone": touched(model.parameters())}
        want_transport = name in ("direct", "notgt")
        assert got["encoder"] and got["backbone"], (name, got)
        assert got["transport_A"] == want_transport, (name, got)
        report[f"grad_scope_{name}"] = got
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--steps", type=int, default=None, help="override, smoke tests only")
    ap.add_argument("--device", default=None, help="override, smoke tests only")
    ap.add_argument("--out", default=str(HERE / "work"))
    ap.add_argument("--verify", action="store_true", help="CPU checks, then exit")
    ap.add_argument("--seed", type=int, default=HEADLINE_SEED,
                    help="training seed; anything but 12345 is an extra seed (N2)")
    a = ap.parse_args()
    out = Path(a.out).resolve()       # configure() changes into the engine directory
    cfg, torch, loop, mt, job = configure(a.arm, a.steps, a.device, out, a.seed)

    audit = json.loads((EXP / "work" / "config_audits" / "cifar_ds3.json").read_text())
    init = initial_hashes(cfg, torch, loop)
    headline_seed = a.seed == HEADLINE_SEED
    if headline_seed:
        assert init == audit["non_transport_initial_sha256"], "initial weights differ from headline"
    else:
        assert init["model"] != audit["non_transport_initial_sha256"]["model"], \
            "seed override had no effect on the initial weights"
        shared = out / f"init_seed{a.seed}.json"
        mine = json.dumps({"arm": a.arm, "seed": a.seed, "initial_sha256": init}, indent=2)
        try:                          # exclusive create: two arms may start together
            if a.verify or a.steps:
                raise FileExistsError
            with shared.open("x", encoding="utf-8") as f:
                f.write(mine)
        except FileExistsError:
            if shared.exists():
                import time
                for _ in range(50):   # the other arm may still be writing
                    text = shared.read_text(encoding="utf-8")
                    if text.strip().endswith("}"):
                        break
                    time.sleep(0.2)
                first = json.loads(text)
                assert init == first["initial_sha256"], \
                    f"{a.arm} seed {a.seed}: initial weights differ from arm {first['arm']}"

    proof = {"arm": a.arm, "objective": OBJECTIVE[a.arm], "engine": "legacy",
             "headline_job": "cifar_ds3", "seed": a.seed,
             "initial_sha256_match_headline": headline_seed,
             "initial_sha256": init, "config": dataclasses.asdict(cfg),
             "steps_override": a.steps, "device_override": a.device}
    if a.verify:
        proof["verify"] = verify(a.arm, cfg, torch, loop, mt)
        print(json.dumps(proof["verify"], indent=2))
        name = f"verify_{a.arm}" + ("" if headline_seed else f"_seed{a.seed}")
        (out / f"{name}.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
        return
    if a.arm == "meta" and headline_seed:
        raise SystemExit("the headline objective is not retrained; use --verify")

    def save(path, step, cfg_, model, encoder, transport, opt, ema):
        conf = dataclasses.asdict(cfg_)
        conf["model"]["transport_kind"] = "linear"
        torch.save({"step": step, "config": conf, "rebuttal_arm": a.arm,
                    "objective": OBJECTIVE[a.arm], "model": model.state_dict(),
                    "encoder": encoder.state_dict(), "transport": transport.state_dict(),
                    "optimizer": opt.state_dict(), "ema": ema.shadow}, path)

    loop.save_checkpoint = save
    loop.meta_step = make_step(a.arm, mt, torch)
    (out / f"train_{cfg.run_name}.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"ARM {a.arm}: {OBJECTIVE[a.arm]} | steps {cfg.train.steps} | seed {cfg.global_seed}",
          flush=True)
    loop.train(cfg)


if __name__ == "__main__":
    main()

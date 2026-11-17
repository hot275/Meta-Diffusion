"""ICLR 2027 rebuttal, N3: the FiLM direct-conditioning arm (plan E1, "additive and FiLM
variants if feasible").

The paper's FiLM row (validation SW 0.1973 / 0.1942 / 0.1987 at K_T = 1 / 5 / 20) comes from
checkpoints/a8_film_linear_step50000.pt (SHA-256 prefix f7c1369cf775; manifest entry
hist_film_linear of the 2026-10-20 class-cluster results). This script replays that run's
stored config with the frozen current engine (engines/current, where FiLMScoreModel lives)
and changes only which loss terms are back-propagated:

    meta    L_S + lam_T L_T + lam_tr L_tr + lam_z (|z_S|^2 + |z_T|^2)   a8's objective
    direct  lam_tr L_tr + lam_z |z_S|^2       generator conditioned on A r(D_S) + b_c only

as train_arm.py does for the additive basis. Every branch is still evaluated each update,
so episodes, noise draws and initial weights match a8; only the gradient differs.

--verify trains `meta` for one update into a scratch directory and asserts that its logged
step-1 losses equal a8's own step-1 log line. That is the evidence that config, initial
weights, episode stream and noising draws all match the paper's FiLM run.

Usage:
    python train_film_arm.py meta --verify --out <scratch dir>
    python train_film_arm.py direct          # full 50k-update run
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
ENGINE = REPO / "experiments" / "linear_transport_replacement_2026-09-24" / "engines" / "current"
A8 = REPO / "checkpoints" / "a8_film_linear_step50000.pt"
A8_LOG = REPO / "checkpoints" / "a8_film_linear_log.jsonl"
OBJECTIVE = {"meta": "L_S + lam_T*L_T + lam_tr*L_tr + lam_z*(|z_S|^2+|z_T|^2)",
             "direct": "lam_tr*L_tr + lam_z*|z_S|^2"}
CHECK_KEYS = ("L_meta", "L_src", "L_tgt", "L_trans", "L_z", "|z_S|", "|z_enc_T|", "grad_norm")


def make_step(arm: str, mt, torch):
    """The current engine's meta_step, line for line, with the loss assembled per arm."""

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
            }
        return mt.MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_tld_t, metrics=metrics)

    return step


def configure(arm: str, steps: int | None, out: Path):
    sys.path.insert(0, str(ENGINE))
    os.environ.setdefault("CIFAR100_ROOT", str(Path(os.environ.get("META_DIFF_DATA_ROOT", "data")) / "cifar-100-python"))
    os.chdir(ENGINE)
    import torch
    from config.base_config import BaseConfig
    from domains import cifar100
    from training import loop
    from training import meta_train as mt

    cifar100.load_cifar100.__defaults__ = (os.environ["CIFAR100_ROOT"],)
    stored = torch.load(A8, map_location="cpu", weights_only=False)["config"]
    cfg = BaseConfig()
    for section, values in stored.items():
        if isinstance(values, dict) and hasattr(cfg, section):
            obj = getattr(cfg, section)
            for key, value in values.items():
                assert hasattr(obj, key), f"engine config has no field {section}.{key}"
                setattr(obj, key, value)
        else:
            setattr(cfg, section, values)
    assert cfg.model.score_model == "film" and cfg.model.transport_kind == "linear"
    assert cfg.global_seed == 12345
    ckdir = out / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)
    cfg.train.ckpt_dir = str(ckdir)
    cfg.run_name = f"rebuttal_film_{arm}" + ("_smoke" if steps else "")
    if steps:
        cfg.train.steps = steps
    return cfg, torch, loop, mt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", choices=tuple(OBJECTIVE))
    ap.add_argument("--out", default=str(HERE / "work"))
    ap.add_argument("--verify", action="store_true",
                    help="one update of `meta`; assert it reproduces a8's step-1 log")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if a.verify and a.arm != "meta":
        raise SystemExit("--verify replays the a8 objective; use arm meta")
    a8_sha = hashlib.sha256(A8.read_bytes()).hexdigest()
    assert a8_sha.startswith("f7c1369cf775"), "a8 checkpoint changed"
    cfg, torch, loop, mt = configure(a.arm, 1 if a.verify else None, out)
    dshift = Path(cfg.episodes.domainshift_path)
    proof = {"arm": a.arm, "objective": OBJECTIVE[a.arm], "engine": str(ENGINE),
             "replays": str(A8), "replays_sha256": a8_sha,
             "domainshift_sha256": hashlib.sha256(dshift.read_bytes()).hexdigest(),
             "config": dataclasses.asdict(cfg)}

    def save(path, step, cfg_, model, encoder, transport, opt, ema):
        torch.save({"step": step, "config": dataclasses.asdict(cfg_), "rebuttal_arm": f"film_{a.arm}",
                    "objective": OBJECTIVE[a.arm], "replays": str(A8),
                    "model": model.state_dict(), "encoder": encoder.state_dict(),
                    "transport": transport.state_dict(), "optimizer": opt.state_dict(),
                    "ema": ema.shadow}, path)

    loop.save_checkpoint = save
    loop.meta_step = make_step(a.arm, mt, torch)
    print(f"FiLM ARM {a.arm}: {OBJECTIVE[a.arm]} | steps {cfg.train.steps} | seed {cfg.global_seed}",
          flush=True)
    loop.train(cfg)
    if a.verify:
        mine = json.loads((out / "checkpoints" / f"{cfg.run_name}_log.jsonl")
                          .read_text(encoding="utf-8").splitlines()[0])
        ref = json.loads(A8_LOG.read_text(encoding="utf-8").splitlines()[0])
        assert mine["step"] == ref["step"] == 1
        gaps = {k: abs(mine[k] - ref[k]) for k in CHECK_KEYS}
        proof["verify_step1_abs_gaps"] = gaps
        print(json.dumps(gaps, indent=2))
        assert max(gaps.values()) < 1e-4, f"step-1 replay differs from a8: {gaps}"
        (out / "verify_film_meta.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
        print("verify OK: step 1 reproduces a8")
        return
    (out / f"train_{cfg.run_name}.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

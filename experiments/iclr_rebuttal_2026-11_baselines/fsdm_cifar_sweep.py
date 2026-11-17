"""ICLR 2027 rebuttal, external baselines: official FSDM on CIFAR-100, sampling-step sweep at K_T = 1.

A check of whether the result keeps improving as the number of sampling steps grows, in the
comparison of zero-target Meta-Diff with FSDM given one target image. Fixed before any result,
reported whatever its direction:

  routes fsdm_s{N}_ck080000, N = 100, 500, 1000: checkpoint 80,000 (the frozen validation selection),
  EMA weights, the official ancestral sampler (p_sample_loop, clip_denoised) on N respaced steps
  (timestep_respacing "N"). N = 1000 keeps every timestep: the same chain as the official default
  "", which create_gaussian_diffusion turns into [1000] (asserted: timestep_map == 0..999).
  The 60 Table 1B test episodes with K_T = 1 (20 test classes x 3 corruptions), indexed i as in the
  180-episode list, 96 samples, noise seed 4321 + 100 i (as fsdm_cifar_test; the step counts share
  their seed), the same instruments (pixel SW, energy MMD, DINO requested-class fraction, and the
  8-epoch CNN retrained in this run, seed 4321). Meta-Diff transport (DDIM-50, K_T = 0) is
  regenerated once per episode with its archived Table 1B SW gap asserted < 1e-5.

50 and 250 steps exist and are not rerun: fsdm_test_rows_steps50.jsonl (route fsdm_s50_ck080000)
and fsdm_test_rows.jsonl (route fsdm). The summary copies their K_T = 1 rows as reference routes,
after asserting the same episodes, seeds and transport scores (SW, MMD and DINO are deterministic;
the CNN is retrained per run, so its reference rows are not on this run's instrument and are left out).

fsdm_cifar.py and fsdm_cifar_steps.py are imported, not edited; the repository (commit 8bba697) is
unmodified. Outputs are new files in work/fsdm/ tagged _sweep; every earlier FSDM CIFAR rows,
summary and results file is hashed before and after and asserted unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fsdm_cifar_ro", HERE / "fsdm_cifar.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)                      # imported, never edited

import torch                                     # noqa: E402

TAG = "_sweep"
CKPT = 80_000
STEPS = (100, 500, 1000)
ROUTES = {f"fsdm_s{n}_ck080000": n for n in STEPS}
REFS = {"fsdm_s50_ck080000": (50, F.WORK / "fsdm_test_rows_steps50.jsonl", "fsdm_s50_ck080000"),
        "fsdm_s250_ck080000": (250, F.WORK / "fsdm_test_rows.jsonl", "fsdm")}
LADDER = (50, 100, 250, 500, 1000)
PROTECTED = (F.WORK / "fsdm_test_rows.jsonl", F.WORK / "fsdm_test_summary.json", HERE / "FSDM_RESULTS.md",
             F.WORK / "fsdm_test_rows_steps50.jsonl", F.WORK / "fsdm_test_summary_steps50.json",
             HERE / "FSDM_STEPS50_RESULTS.md")
N_BOOT, BOOT_SEED = 10_000, 20261020


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def route_of(n: int) -> str:
    return f"fsdm_s{n}_ck080000"


def load_arm(n: int, dev):
    """The 80k checkpoint on the n-step chain. Only the model is kept (the checkpoint dict, with its
    training state, is dropped), so three copies cost about 3 x 120 MB."""
    model, sd = F.load_fsdm(F.WORK / f"fsdm_step{CKPT:06d}.pt", dev, str(n))
    step = int(sd["step"])
    assert step == CKPT, (step, CKPT)
    del sd
    tm = [int(t) for t in model.diffusion.timestep_map]
    assert model.diffusion.num_timesteps == n and len(set(tm)) == n and tm[0] == 0 and tm[-1] == 999, (n, tm[:3], tm[-3:])
    if n == 1000:
        assert tm == list(range(1000)), "the 1000-step route is not the full chain"
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, step


def check(a) -> None:
    """CPU checks before any GPU launch: the frozen choice, each route's chain, a 2-sample draw per
    route, the reference rows, and that no output of this sweep exists yet."""
    fz = json.loads((F.WORK / "fsdm_frozen_ckpt.json").read_text(encoding="utf-8"))
    assert fz["chosen_step"] == CKPT, fz["chosen_step"]
    for p in PROTECTED:
        assert p.exists(), p
    refs = load_refs()
    for route, rr in refs.items():
        print(f"check reference {route}: {len(rr)} rows at K_T = 1", flush=True)
    dev = torch.device(a.device)
    sup = torch.rand((1, 3, 32, 32), device=dev) * 2 - 1
    for route, n in ROUTES.items():
        if a.limit and n > a.limit:
            model, _ = load_arm(n, dev)          # chain checked; the draw is skipped
            print(f"check {route}: chain ok, draw skipped (--limit {a.limit})", flush=True)
            continue
        model, _ = load_arm(n, dev)
        t0 = time.perf_counter()
        x = F.fsdm_sample(model, sup, 2, 4321, dev)
        assert x.shape == (2, 3, 32, 32) and torch.isfinite(x).all() and x.abs().max() <= 1.0 + 1e-6
        print(f"check {route}: ok, {model.diffusion.num_timesteps} steps, range [{x.min():.3f}, {x.max():.3f}], "
              f"{time.perf_counter() - t0:.1f} s", flush=True)
    print("check: ok", flush=True)


def load_refs() -> dict:
    """The K_T = 1 rows of the 50- and 250-step runs, and their transport rows, keyed by episode."""
    out = {}
    for route, (n, path, src) in REFS.items():
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        rr = {r["episode"]: r for r in rows if r["route"] == src and r["k"] == 1}
        tr = {r["episode"]: r for r in rows if r["route"] == "transport" and r["k"] == 1}
        assert len(rr) == 60 and set(rr) == set(tr), (route, len(rr))
        out[route] = {i: dict(rr[i], route=route, n_steps=n, transport=tr[i]) for i in rr}
    assert len({frozenset(v) for v in out.values()}) == 1, "the reference runs cover different episodes"
    return out


def test(a) -> None:
    from single_instance import hold_job_lock
    out = Path(a.out_dir)
    (out / "locks").mkdir(parents=True, exist_ok=True)
    hold_job_lock(out / "locks" / f"fsdm_test{TAG}.lock")
    before = {p.name: digest(p) for p in PROTECTED}
    fz = json.loads((F.WORK / "fsdm_frozen_ckpt.json").read_text(encoding="utf-8"))
    assert fz["chosen_step"] == CKPT, fz["chosen_step"]
    refs = load_refs()
    dev = torch.device(a.device)
    models = {route: load_arm(n, dev) for route, n in ROUTES.items()}
    lc = importlib.util.spec_from_file_location("lora_cifar_ro", HERE / "lora_cifar.py")
    L = importlib.util.module_from_spec(lc)
    lc.loader.exec_module(L)                     # brings B (frozen evaluation module) and EA
    B, EA = L.B, L.EA
    B.DEVICE = dev
    from evaluation.instruments import train_class_instrument
    head, enc, tr, cfg, split, loader = L.setup("test", dev)
    eps = B.episodes(loader, split, "test")
    assert len(eps) == 180
    archived = {r["episode"]: r for r in EA.read_rows(B.OUT / "B1_B3_test.jsonl") if r["route"] == "transport"}
    for i, e in enumerate(eps):
        assert archived[i]["image_ids"] == e["image_ids"], f"episode {i} differs from Table 1B"
    k1 = [i for i, e in enumerate(eps) if e["k"] == 1]
    assert len(k1) == 60 and len({eps[i]["fid"] for i in k1}) == 20 and len({eps[i]["cor"] for i in k1}) == 3
    assert set(k1) == set(next(iter(refs.values()))), "K_T = 1 episodes differ from the reference runs"
    dino = B.Dino(loader, split)
    raw = B.load_cifar100()
    cnn, cnn_meta = train_class_instrument(raw, split, "test", dev, seed=B.SEED, epochs=8)
    cnn.eval()

    @torch.no_grad()
    def cnn_score(x, fid):
        return float((cnn(x.to(dev)).argmax(1) == cnn_meta["fine_to_row"][fid]).float().mean())

    rows_path = out / f"fsdm_test_rows{TAG}.jsonl"
    done = {(r["episode"], r["route"]) for r in EA.read_rows(rows_path)}
    routes = ("transport",) + tuple(ROUTES)
    for j, i in enumerate(k1):
        if a.limit and j >= a.limit:
            break
        ep = eps[i]
        seed = B.SEED + 100 * i
        real = ep["batch"].tgt_query
        pending = [r for r in routes if (i, r) not in done]
        if not pending:
            continue
        real_dino = dino.score(real, ep["fid"])["semantic_fraction"]
        real_cnn = cnn_score(real, ep["fid"])
        for route in pending:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if route == "transport":
                st = B.adapt("transport_no_refine", head, enc, tr, ep["batch"], L.AdaptBudget(steps=0),
                             cfg.diffusion.loss_weighting)
                x = B.generate(head, st.z, 96, seed, 50, dev)
                info = dict(target_images_used=0, sampler="DDIM-50", trainable_params_at_test=0)
            else:
                model, step = models[route]
                n = ROUTES[route]
                x = F.fsdm_sample(model, ep["batch"].tgt_support, 96, seed, dev)
                info = dict(target_images_used=int(ep["k"]), n_steps=n,
                            sampler=f"ancestral, {n} respaced steps" + (" (full chain)" if n == 1000 else ""),
                            trainable_params_at_test=0, fsdm_params=sum(p.numel() for p in model.parameters()),
                            ckpt_step=step, selected_on_validation=True)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            mm = B.metrics(x, real)
            row = dict(episode=i, route=route, fid=ep["fid"], cor=ep["cor"], k=ep["k"], seed=seed,
                       sw=mm["sw"], mmd=mm["mmd"], dino=dino.score(x, ep["fid"])["semantic_fraction"],
                       cnn=cnn_score(x, ep["fid"]), real_dino=real_dino, real_cnn=real_cnn,
                       generation_seconds=secs, n_generated=96, n_query=len(real), **info)
            if route == "transport":
                row["archived_sw_gap"] = abs(row["sw"] - archived[i]["sw"])
                assert row["archived_sw_gap"] < 1e-5, (i, row["archived_sw_gap"])
            if j < 3:
                torch.save(((x[:8].clamp(-1, 1) + 1) * 127.5).round().byte().cpu(),
                           out / f"fsdm_test{TAG}_{i:03d}_{route}_examples.pt")
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(f"test{TAG} {j + 1}/{len(k1)} episode={i} class={ep['fid']} {ep['cor']}", flush=True)
    if not a.limit:
        summarise(rows_path, EA, out, refs)
    after = {p.name: digest(p) for p in PROTECTED}
    assert after == before, "a file of an earlier FSDM CIFAR run changed"


def summarise(rows_path: Path, EA, out: Path, refs: dict) -> dict:
    """Means for every step count (this run's routes and the two reference routes), each FSDM route
    paired with transport, and each step count paired with the next lower one on the ladder."""
    rows = EA.read_rows(rows_path)
    assert len(rows) == 240 and len({(r["episode"], r["route"]) for r in rows}) == 240, len(rows)
    key = {(r["episode"], r["route"]): r for r in rows}
    eps = sorted({r["episode"] for r in rows})
    assert set(eps) == set(next(iter(refs.values()))) and len(eps) == 60
    for route, rr in refs.items():                       # same episodes, seeds and transport scores
        for i in eps:
            t, o = key[(i, "transport")], rr[i]["transport"]
            assert rr[i]["seed"] == t["seed"] and rr[i]["fid"] == t["fid"] and rr[i]["cor"] == t["cor"], (route, i)
            for m in ("sw", "mmd", "dino"):
                assert abs(t[m] - o[m]) < 1e-6, (route, i, m, t[m], o[m])
    by_n = {n: {i: key[(i, route_of(n))] for i in eps} for n in STEPS}
    for route, rr in refs.items():
        by_n[rr[eps[0]]["n_steps"]] = rr
    assert sorted(by_n) == list(LADDER)
    n_cls = len({r["fid"] for r in rows})
    assert n_cls == 20
    idx = np.random.default_rng(BOOT_SEED).integers(0, n_cls, size=(N_BOOT, n_cls))

    def boot(vals):                                      # vals: list of (fid, value)
        by = {}
        for fid, v in vals:
            by.setdefault(fid, []).append(v)
        return EA.class_boot(by, idx)

    res = {"means": {}, "paired_vs_transport": {}, "paired_vs_previous": {},
           "routes": {**{route_of(n): dict(n_steps=n, ckpt_step=CKPT, source="this run") for n in STEPS},
                      **{route: dict(n_steps=n, ckpt_step=CKPT, source=f"route {src} in {path.name}")
                         for route, (n, path, src) in REFS.items()}},
           "note": "K_T = 1 only: 60 episodes, 20 classes x 3 corruptions, 1 repeat, 96 samples each. "
                   "paired_vs_transport = fsdm - transport for SW/MMD, transport - fsdm for DINO/CNN "
                   "(positive favours zero-target transport). paired_vs_previous = (N steps) - (previous "
                   "step count on the ladder 50, 100, 250, 500, 1000) for every metric: lower is better "
                   "for SW and MMD, higher for DINO and CNN. Class-cluster bootstrap, 10,000 resamples, seed "
                   "20261020. The 50- and 250-step rows come from earlier runs on the same episodes and seeds; "
                   "their CNN scores are on another instance of the retrained CNN and are left out."}
    tr = [key[(i, "transport")] for i in eps]
    for m in ("sw", "mmd", "dino", "cnn", "real_dino", "real_cnn", "generation_seconds"):
        res["means"][f"transport|{m}"] = boot([(r["fid"], r[m]) for r in tr])
    for n in LADDER:
        ms = ("sw", "mmd", "dino", "generation_seconds") + (("cnn",) if n in STEPS else ())
        for m in ms:
            res["means"][f"{route_of(n)}|{m}"] = boot([(by_n[n][i]["fid"], by_n[n][i][m]) for i in eps])
        for m in ("sw", "mmd", "dino") + (("cnn",) if n in STEPS else ()):
            res["paired_vs_transport"][f"{route_of(n)}|{m}"] = boot(
                [(by_n[n][i]["fid"], (by_n[n][i][m] - key[(i, "transport")][m]) if m in ("sw", "mmd")
                  else (key[(i, "transport")][m] - by_n[n][i][m])) for i in eps])
    for a_, b_ in zip(LADDER[:-1], LADDER[1:]):
        ms = ("sw", "mmd", "dino") + (("cnn",) if a_ in STEPS and b_ in STEPS else ())
        for m in ms:
            res["paired_vs_previous"][f"{b_} vs {a_}|{m}"] = boot(
                [(by_n[b_][i]["fid"], by_n[b_][i][m] - by_n[a_][i][m]) for i in eps])
    (out / f"fsdm_test_summary{TAG}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("check", "test"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default=str(F.WORK))
    a = ap.parse_args()
    {"check": check, "test": test}[a.mode](a)


if __name__ == "__main__":
    main()

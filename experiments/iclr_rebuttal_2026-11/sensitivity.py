"""ICLR 2027 rebuttal, E3b: empirical counterpart of sqrt(C_T) in Proposition 2.

Deterministic DDIM-50 (eta = 0) from a shared initial noise is a synchronous coupling of the
generated laws P_z and P_z'. For every K_T = 1 test episode of Table 1B, z is the
transported coordinate of the headline checkpoint, and z' = z + delta takes two forms:
    random   delta = s |z| u,  u uniform on the unit sphere, s in {0.05, 0.1, 0.2}, 3 draws
    wrong    delta = z_wrong - z, the transported coordinate of the wrong-source partner
Each pair is sampled with 96 shared noises. Recorded:
    coupled_rms / |delta| = sqrt(mean_i |X_i^z - X_i^z'|^2) / |delta|
        an upper bound on W_2(P_z, P_z') / |delta|, hence a lower bound on sqrt(C_T)
        for the discretised sampler
    sw / |delta|          pixel SW(P_z, P_z') / |delta|, the distributional counterpart
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-samples", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "work"))
    a = ap.parse_args()

    from evaluate_arms import load_b, partners
    b = load_b()
    import torch

    dev = torch.device(a.device)
    b.DEVICE = dev
    model, enc, tr, cfg, split, loader = b.setup("test")
    eps = b.episodes(loader, split, "test")
    part = partners(eps)
    chosen = [i for i, e in enumerate(eps) if e["k"] == 1][: a.limit or None]
    rows = []
    for i in chosen:
        ep, seed = eps[i], b.SEED + 100 * i
        rel = ep["batch"].relation.reshape(1)
        with torch.no_grad():
            z = tr(enc(ep["batch"].src_support).unsqueeze(0), rel).squeeze(0)
            zw = tr(enc(eps[part[i]]["batch"].src_support).unsqueeze(0), rel).squeeze(0)
        x0 = b.generate(model, z, a.n_samples, seed, 50, dev)
        gen = torch.Generator(device="cpu").manual_seed(seed + 7)
        deltas = [("wrong", 1.0, zw - z)]
        for s in (0.05, 0.1, 0.2):
            for j in range(3):
                u = torch.randn(z.shape[0], generator=gen).to(dev)
                deltas.append(("random", s, s * z.norm() * u / u.norm()))
        for kind, s, dz in deltas:
            x1 = b.generate(model, z + dz, a.n_samples, seed, 50, dev)
            dn = float(dz.norm())
            rms = float((x1 - x0).flatten(1).pow(2).sum(1).mean().sqrt())
            sw = b.metrics(x1, x0)["sw"]
            rows.append(dict(episode=i, fid=ep["fid"], cor=ep["cor"], kind=kind, scale=s,
                             delta_norm=dn, z_norm=float(z.norm()),
                             coupled_rms=rms, coupled_rms_per_delta=rms / dn,
                             sw=sw, sw_per_delta=sw / dn))
        print(f"episode {i}: wrong |dz|={rows[-10]['delta_norm']:.3f} "
              f"rms/|dz|={rows[-10]['coupled_rms_per_delta']:.3f}", flush=True)

    def stats(sel, key):
        v = np.array([r[key] for r in sel])
        return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)),
                    max=float(v.max()), mean=float(v.mean()), n=len(v))

    summary = {}
    for kind, s in [("wrong", 1.0), ("random", 0.05), ("random", 0.1), ("random", 0.2)]:
        sel = [r for r in rows if r["kind"] == kind and r["scale"] == s]
        if sel:
            summary[f"{kind}@{s}"] = {k: stats(sel, k) for k in
                                      ("delta_norm", "coupled_rms_per_delta", "sw_per_delta")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sensitivity.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1),
                                          encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

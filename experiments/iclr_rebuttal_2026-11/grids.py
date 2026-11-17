"""ICLR 2027 rebuttal, N6: same-noise, labelled image grids (plan Fig. 3).

For selected Table 1B test episodes, every generated row starts from the same DDIM noise
(seed 4321 + 100 * episode index, as in evaluate_arms.py), so rows differ only by the
coordinate and the generator that decodes it.

Rows:
    real source (clean)      8 of the episode's source-support images
    real target              8 of its target-query images (corrupted)
    transport                headline Meta-Diff, z~_T = A z_S + b_c, no refinement
    direct conditioning      the `direct` arm's transport route
    ridge transfer           N1 ridge prediction of z_T, decoded by the headline generator
    wrong source             headline transport from another class's source set
    target-only (K_T=5)      headline coordinate fitted to the K_T target images (J = 25)
    FSDM-style (K_T=5)       the `fsdm` arm's amortised r(D_T), no refinement

Episode selection, fixed before looking at any image: among the K_T = 5 test episodes, the
three with the highest and the three with the lowest DINO-100 requested-class fraction of
headline transport in work/eval_rows.jsonl (successes and failures), ties broken by index.

Usage:  python grids.py [--n 8]      writes work/grids/*.png and work/grids/samples.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_arms import HERE, load_b, read_rows

ROWS = ("real source", "real target", "transport", "direct conditioning", "ridge transfer",
        "wrong source", "target-only", "FSDM-style")


def select_episodes(rows: list[dict], k: int = 5, n_each: int = 3) -> dict:
    tr = sorted((r for r in rows if r["arm"] == "headline" and r["route"] == "transport"
                 and r["k"] == k), key=lambda r: (-r["dino"], r["episode"]))
    assert len(tr) == 60, f"expected 60 K_T={k} transport rows, found {len(tr)}"
    return {"success": [r["episode"] for r in tr[:n_each]],
            "failure": [r["episode"] for r in tr[-n_each:]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    b = load_b()
    import torch
    from PIL import Image, ImageDraw
    from coord_transfer import Predictors
    from episodes.domainshift import CORRUPTION_ID

    dev = torch.device(a.device)
    b.DEVICE = dev
    out = HERE / "work" / "grids"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(HERE / "work" / "eval_rows.jsonl")
    chosen = select_episodes(rows)
    model, enc, tr, cfg, split, loader = b.setup("test")
    assert b.digest(b.CKPT).startswith("be2b86b158cf"), "headline checkpoint changed"
    arms = {"headline": (model, enc, tr, cfg)}
    for arm in ("direct", "fsdm"):
        m, e, t, c, step, used_ema = b.load_checkpoint(
            str(HERE / "work" / "checkpoints" / f"rebuttal_{arm}_step50000.pt"), dev)
        assert used_ema and step == 50000
        arms[arm] = (m, e, t, c)
    pred = Predictors()
    eps = b.episodes(loader, split, "test")
    for i, e in enumerate(eps):
        e["index"] = i
    by_index = {e["index"]: e for e in eps}

    def partner(ep):
        same = [f for f in eps if f["cor"] == ep["cor"] and f["k"] == ep["k"]]
        pos = same.index(ep)
        for step in range(1, len(same)):
            f = same[(pos + step) % len(same)]
            if f["fid"] != ep["fid"]:
                return f
        raise AssertionError("no partner")

    def to_uint8(x):
        return ((x.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    saved, meta = {}, []
    for label, idxs in chosen.items():
        for i in idxs:
            ep = by_index[i]
            seed = b.SEED + 100 * i
            batch = ep["batch"]
            assert int(batch.relation.reshape(-1)[0]) == CORRUPTION_ID[ep["cor"]]
            imgs = {"real source": to_uint8(batch.src_support[: a.n]),
                    "real target": to_uint8(batch.tgt_query[: a.n])}

            def route(arm, strat, override=None, steps=None, z=None):
                m, e_, t_, c = arms[arm]
                if z is None:
                    torch.manual_seed(seed + 2)
                    torch.cuda.manual_seed_all(seed + 2)
                    bud = b.AdaptBudget(steps=c.adapt.steps if steps is None else steps,
                                        lr=c.adapt.lr, beta0=c.adapt.beta0,
                                        noise_batch=c.adapt.noise_batch)
                    st = b.adapt(strat, m, e_, t_, batch, bud, c.diffusion.loss_weighting,
                                 z_s_override=override,
                                 generator=torch.Generator(device=dev).manual_seed(seed + 1))
                    z = st.z
                return to_uint8(b.generate(m, z, a.n, seed, 50, dev))

            with torch.no_grad():
                wrong = enc(partner(ep)["batch"].src_support)
                z_s = enc(batch.src_support).float().cpu().numpy()
            z_ridge = torch.as_tensor(pred.predict("ridge", z_s, ep["cor"])[0],
                                      dtype=torch.float32, device=dev)
            imgs["transport"] = route("headline", "transport_no_refine")
            imgs["direct conditioning"] = route("direct", "transport_no_refine")
            imgs["ridge transfer"] = route("headline", None, z=z_ridge)
            imgs["wrong source"] = route("headline", "transport_no_refine", override=wrong)
            imgs["target-only"] = route("headline", "target_only")
            imgs["FSDM-style"] = route("fsdm", "target_only", steps=0)
            # labelled grid: one row per route, scaled x3
            cell, pad, lw = 32 * 3, 2, 170
            W = lw + a.n * (cell + pad)
            H = len(ROWS) * (cell + pad) + 24
            canvas = Image.new("RGB", (W, H), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((4, 4), f"episode {i} | class {ep['fid']} | {ep['cor']} | K_T={ep['k']} | "
                              f"{label} | noise seed {seed}", fill="black")
            for r, name in enumerate(ROWS):
                y = 24 + r * (cell + pad)
                draw.text((4, y + cell // 2 - 6), name, fill="black")
                for j, im in enumerate(imgs[name][: a.n]):
                    canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST),
                                 (lw + j * (cell + pad), y))
            name = f"{label}_episode{i:03d}_class{ep['fid']}_{ep['cor']}.png"
            canvas.save(out / name)
            for k_, v in imgs.items():
                saved[f"{i}|{k_}"] = v
            meta.append(dict(file=name, episode=i, fid=ep["fid"], cor=ep["cor"], k=ep["k"],
                             selection=label, noise_seed=seed))
            print(f"wrote {name}", flush=True)
    np.savez_compressed(out / "samples.npz", **saved)
    (out / "grids.json").write_text(json.dumps({"rows": ROWS, "selection_rule": select_episodes.__doc__
                                                or "top/bottom 3 by headline transport DINO at K_T=5",
                                                "chosen": chosen, "grids": meta}, indent=2),
                                    encoding="utf-8")


if __name__ == "__main__":
    main()

"""Train/validation-only pathway and sampler diagnosis before semantic repair."""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from semantic_repair_common import *
from diffusion.sampler import ddim_sample, make_eps_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=32)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "diagnosis.json").exists():
        raise FileExistsError("Diagnosis already exists; preserve it")
    split, loader = load_data("train")
    instruments = Instruments(split)
    cache = frozen_features(loader, instruments)
    model, enc, tr, cfg, step, ema = load_checkpoint(str(BASE), DEVICE)
    # Resolution calibration uses all development images, never test images.
    pred = (cache["clip"].to(DEVICE) @ instruments.text.T).argmax(1).cpu()
    real = []
    for which in ("train", "val"):
        for domain in ("Product", "Clipart"):
            values = []
            for c in split["split"][which]:
                lab = split["class_names"].index(c)
                idx = [i for i, (l, d) in enumerate(zip(cache["labels"], cache["domains"])) if l == lab and d == domain]
                score = float((pred[idx] == lab).float().mean())
                values.append(score)
                real.append(dict(split=which, domain=domain, **{"class": c}, n=len(idx), semantic_fraction=score))
            print(f"real64 {which} {domain}: {np.mean(values):.4f}", flush=True)
    write_json(OUT / "real64_calibration.json", {"rows": real})
    rows, panels = [], []
    start = time.time()
    for which in ("train", "val"):
        loader.which = which; loader.fids = list(split["split"][which])
        classes = loader.fids[:6] if which == "train" else loader.fids
        for ci, cls in enumerate(classes):
            batch = canonical_supports(loader, loader.sample(10, cls))
            wrong = canonical_supports(loader, loader.sample(10, classes[(ci + 1) % len(classes)]))
            with torch.no_grad():
                zs, zt = enc(batch.src_support), enc(batch.tgt_support)
                coords = {
                    "source_reuse": zs,
                    "target_oracle_k10": zt,
                    "correct_transport": tr(zs[None], None)[0],
                    "wrong_transport": tr(enc(wrong.src_support)[None], None)[0],
                    "relation_only": tr(torch.zeros_like(zs)[None], None)[0],
                }
                ref, _ = instruments.features(batch.tgt_query)
            panel = [batch.src_support[0], batch.tgt_query[0]]
            for route, z in coords.items():
                steps_grid = (50, 200) if route == "correct_transport" and which == "val" else (50,)
                for steps in steps_grid:
                    seed = 4321 + 1000 * ci
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        x = ddim_sample(model.schedule, make_eps_fn(model, z), (args.samples, 3, 64, 64), DEVICE,
                                        steps, 0, torch.Generator(device=DEVICE).manual_seed(seed))
                    metric = instruments.metrics(x, ref, split["class_names"].index(cls))
                    path = OUT / "diagnosis_samples" / f"{which}_{cls}_{route}_{steps}.pt"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(x.cpu().half(), path)
                    rows.append(dict(split=which, **{"class": cls}, route=route, steps=steps, seed=seed,
                                     n=args.samples, sample_path=str(path.relative_to(OUT)), provenance=batch.provenance,
                                     wrong_class=wrong.provenance["condition"] if route == "wrong_transport" else None, **metric))
                    if steps == 50:
                        panel.append(x[0])
            panels.append((f"{which}: {cls}", [im.cpu() for im in panel]))
            write_json(OUT / "diagnosis_progress.json", {"rows": rows, "summary": aggregate(rows), "seconds": time.time() - start})
            print(f"diagnosis {which} {cls} {time.time()-start:.0f}s", flush=True)
    grid(OUT / "figures/diagnosis.png", panels, ["Product", "Clipart", "source", "target K10", "correct", "wrong", "relation"])
    write_json(OUT / "diagnosis.json", dict(checkpoint=str(BASE), checkpoint_sha256=sha256(BASE), used_ema=ema,
               note="Exploratory train/validation diagnostics. Target oracle uses 10 support images, disjoint from query. No test evaluation.",
               seconds=time.time()-start, samples=args.samples, rows=rows, summary=aggregate(rows)))
    print(json.dumps(aggregate(rows), indent=2), flush=True)


if __name__ == "__main__":
    main()

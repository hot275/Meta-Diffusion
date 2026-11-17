"""Paired validation evaluation; refuses test access by construction."""
from __future__ import annotations

import argparse
import time

from semantic_repair_common import *
from train_office_semantic_repair import FeatureBank, encode, load_pilot
from diffusion.sampler import ddim_sample


def guided_eps(model, coordinate, null, scale):
    def eps_fn(x, t):
        cond = model.eps_hat(x, t, coordinate[None].expand(len(x), -1))
        if scale == 1:
            return cond
        uncond = model.eps_hat(x, t, null[None].expand(len(x), -1))
        return uncond + scale * (cond - uncond)
    return eps_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--output-name", default="validation")
    ap.add_argument("--split", choices=("train", "val"), default="val")
    ap.add_argument("--scales", nargs="+", type=float)
    args = ap.parse_args()
    checkpoint = Path(args.checkpoint)
    output = checkpoint.parent / args.output_name
    if (output / "metrics.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    split, loader = load_data(args.split, seed=20260923 + args.seed_offset)
    cache = torch.load(OUT / "cache/train_val_dino64.pt", map_location="cpu", weights_only=True)
    assert cache["manifest_sha256"] == sha256(MANIFEST)
    bank = FeatureBank(cache)
    instruments = Instruments(split)
    model, enc, tr, null, arm, state = load_pilot(checkpoint)
    scales = args.scales or ([1, 2, 3] if arm.endswith("cfg") else [1])
    if not arm.endswith("cfg") and scales != [1]:
        raise ValueError("Guidance requires a dropout-trained checkpoint")
    rows, panels = [], []
    start = time.time()
    classes = split["split"][args.split][:6] if args.split == "train" else split["split"]["val"]
    for ci, cls in enumerate(classes):
        for rep in range(args.repeats):
            b = canonical_supports(loader, loader.sample(10, cls))
            wrong_class = classes[(ci + 1) % len(classes)]
            wb = canonical_supports(loader, loader.sample(10, wrong_class))
            with torch.no_grad():
                zs = encode(enc, bank, b, "source", arm)
                coords = {
                    "correct_transport": tr(zs[None], None)[0],
                    "wrong_transport": tr(encode(enc, bank, wb, "source", arm)[None], None)[0],
                    "relation_only": tr(torch.zeros_like(zs)[None], None)[0],
                    "target_oracle_k10": encode(enc, bank, b, "target", arm),
                    "source_reuse": zs,
                }
                ref, _ = instruments.features(b.tgt_query)
            panel = [b.src_support[0], b.tgt_query[0]]
            titles = ["Product", "Clipart"]
            for scale in scales:
                for route, z in coords.items():
                    if scale != 1 and route not in ("correct_transport", "wrong_transport", "relation_only"):
                        continue
                    seed = 4321 + args.seed_offset + ci*1000 + rep
                    null_coord = null.weight[0 if route == "source_reuse" else 1]
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        x = ddim_sample(model.schedule, guided_eps(model, z, null_coord, scale),
                                        (args.samples, 3, 64, 64), DEVICE, 50, 0,
                                        torch.Generator(device=DEVICE).manual_seed(seed))
                    metrics = instruments.metrics(x, ref, split["class_names"].index(cls))
                    sample = f"{cls}_r{rep}_{route}_g{scale:g}.pt"
                    torch.save(x.cpu().half(), output / sample)
                    rows.append(dict(arm=arm, **{"class": cls}, repeat=rep, route=route, guidance=scale,
                                     seed=seed, samples=args.samples, sample_path=sample,
                                     provenance=b.provenance,
                                     wrong_source_ids=wb.provenance["source_support_ids"] if route == "wrong_transport" else [],
                                     **metrics))
                    if rep == 0 and route in ("correct_transport", "wrong_transport", "target_oracle_k10"):
                        panel.append(x[0]); titles.append(f"{route.split('_')[0]} g{scale:g}")
            if rep == 0:
                panels.append((cls, [im.cpu() for im in panel]))
            write_json(output / "progress.json", dict(rows=rows, summary=aggregate(rows, ("arm", "route", "guidance"))))
        print(f"evaluate {arm} {cls} {time.time()-start:.0f}s", flush=True)
    grid(output / "generation.png", panels, titles)
    result = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint),
                  split=args.split, samples=args.samples, repeats=args.repeats, seed_offset=args.seed_offset,
                  note="Development train/validation only; all arms share support and noise seeds",
                  rows=rows, summary=aggregate(rows, ("arm", "route", "guidance")), seconds=time.time()-start)
    write_json(output / "metrics.json", result)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Add the strict z=0 generation control missing from the Fitzpatrick C4 sweep.

The existing ``population only`` arm is Delta_gamma(0), not the null coordinate.  This
script evaluates the literal null without rerunning the already completed arms, using the
same held-out tasks, real target sets, generation seeds, and metric definitions recorded in
the reference C4 JSON.  Results are paired at disease level, as in the primary report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from diffusion.sampler import ddim_sample, make_eps_fn                    # noqa: E402
from domains.fitzpatrick import load_fitzpatrick                          # noqa: E402
from episodes.fitzpatrick import FitzLoader, load_fitz_split              # noqa: E402
from evaluation.fitz_instruments import phototype_signature               # noqa: E402
from evaluation.metrics_analytic import energy_mmd, sliced_wasserstein     # noqa: E402
from posthoc_controls import load_checkpoint                              # noqa: E402


def ci95(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return mu, 1.96 * math.sqrt(var / len(xs))


@torch.no_grad()
def generate(model, z, n: int, seed: int, steps: int, device, size: int):
    generator = torch.Generator(device=device).manual_seed(seed)
    return ddim_sample(model.schedule, make_eps_fn(model, z),
                       (n, 3, size, size), device, n_steps=steps, eta=0.0,
                       generator=generator, clip_x0=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--fitz-path", required=True)
    ap.add_argument("--reference-json", required=True)
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--txt-out", required=True)
    ap.add_argument("--progress", type=int, default=4)
    a = ap.parse_args()

    def resolve(path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(_ROOT, path)

    with open(resolve(a.reference_json), encoding="utf-8") as f:
        ref = json.load(f)
    split = load_fitz_split(resolve(a.fitz_path))
    if ref["split_checksum"] != split.checksum:
        raise SystemExit("reference result and split checksums differ")
    if ref["zero_shot"]:
        raise SystemExit("the reference must be the few-shot demographic sweep")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _, cfg, step, _ = load_checkpoint(resolve(a.ckpt), device)
    if os.path.basename(a.ckpt) != ref["checkpoint"] or step != ref["step"]:
        raise SystemExit("checkpoint does not match the reference result")

    conditions = list(ref["conditions"])
    k_shots = [int(k) for k in ref["k_shots"]]
    repeats = int(ref["repeats"])
    n_samples = int(ref["n_samples"])
    ddim_steps = int(ref["ddim_steps"])
    seed0 = int(ref["seed"])
    size = int(ref["image_size"])

    raw = load_fitzpatrick(image_size=size, hashes=split.all_hashes())
    loader = FitzLoader(raw, split, ref["split"], device=device, query_batch=512,
                        k_shots=tuple(k_shots), seed=seed0)
    real = {c: loader.sample(k_shot=1, condition=c).tgt_query for c in conditions}
    all_real_sig = torch.cat([phototype_signature(v) for v in real.values()])
    sig_sd = all_real_sig.std(0).clamp_min(1e-6)

    zero = torch.zeros(model.k, device=device)
    base = {c: {m: [] for m in ("sig", "sw", "mmd")} for c in conditions}
    done = 0
    for ci, condition in enumerate(conditions):
        real_c = real[condition]
        real_sig = phototype_signature(real_c).mean(0)
        for repeat in range(repeats):
            cell_seed = seed0 + 10000 * ci + repeat
            x = generate(model, zero, n_samples, cell_seed + 500000,
                         ddim_steps, device, size)
            sig = phototype_signature(x).mean(0)
            base[condition]["sig"].append(
                float((((sig - real_sig) / sig_sd) ** 2).sum().sqrt()))
            flat_x, flat_real = x.flatten(1), real_c.flatten(1)
            generator = torch.Generator(device=device).manual_seed(0)
            base[condition]["sw"].append(
                sliced_wasserstein(flat_x, flat_real, n_proj=256, generator=generator))
            base[condition]["mmd"].append(energy_mmd(flat_x[:64], flat_real[:64]))
            done += 1
            if a.progress and done % a.progress == 0:
                print(f"strict z=0: {done}/{len(conditions) * repeats} cells", flush=True)

    per_cell = {str(k): base for k in k_shots}
    payload = {
        "checkpoint": ref["checkpoint"], "step": step, "split": ref["split"],
        "split_checksum": split.checksum, "conditions": conditions,
        "k_shots": k_shots, "repeats": repeats, "n_samples": n_samples,
        "ddim_steps": ddim_steps, "seed": seed0, "arm": "strict z=0",
        "definition": "literal all-zero coordinate; no source, relation, or target support",
        "per_cell": per_cell,
    }
    out_json = resolve(a.json_out)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    arms = ["correct source + transport", "source reuse", "target only"]
    metrics = {
        "sig": "phototype-statistic distance",
        "sw": "sliced Wasserstein, pixel space",
        "mmd": "energy MMD, pixel space",
    }
    lines: list[str] = []

    def emit(line: str = "") -> None:
        print(line)
        lines.append(line)

    emit("Fitzpatrick17k demographic scarcity: strict z=0 control")
    emit("=" * 72)
    emit(f"{len(conditions)} held-out diseases; {repeats} paired repeats; "
         f"{n_samples} samples/cell; DDIM-{ddim_steps}")
    emit("Absolute intervals use disease-level means. Lower is better for every metric.")
    emit("The strict-zero generation is K-invariant; repeated columns preserve pairing with "
         "the original sweep.")

    for metric, title in metrics.items():
        emit(f"\n{title}")
        head = f"  {'arm':<30}" + "".join(f"{'K_T=' + str(k):>19}" for k in k_shots)
        emit(head)
        emit("  " + "-" * (len(head) - 3))
        for arm in [*arms, "strict z=0"]:
            row = f"  {arm:<30}"
            for k in k_shots:
                source = (base if arm == "strict z=0"
                          else ref["per_cell"][arm][str(k)])
                disease_means = [float(np.mean(source[c][metric])) for c in conditions]
                mu, h = ci95(disease_means)
                row += f"{mu:>11.4f} +-{h:<6.4f}"
            emit(row)

        emit("  paired difference: comparator minus correct transport; positive means "
             "correct transport is better")
        for arm in ["source reuse", "target only", "strict z=0"]:
            row = f"  {'vs ' + arm:<30}"
            for k in k_shots:
                comp = base if arm == "strict z=0" else ref["per_cell"][arm][str(k)]
                corr = ref["per_cell"]["correct source + transport"][str(k)]
                diffs = [float(np.mean(comp[c][metric]) - np.mean(corr[c][metric]))
                         for c in conditions]
                mu, h = ci95(diffs)
                mark = "*" if abs(mu) > h else " "
                row += f"{mu:>+11.4f} +-{h:<6.4f}{mark}"
            emit(row)
    emit("\n* = paired 95% interval over disease-level mean differences excludes zero.")
    emit("population only is intentionally absent: it is Delta_gamma(0), not z=0.")

    out_txt = resolve(a.txt_out)
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

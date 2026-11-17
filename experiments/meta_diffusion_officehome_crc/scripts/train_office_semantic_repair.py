"""Matched continuation ablations for the Office-Home semantic bottleneck.

New artifacts only. Frozen DINO features are inputs, never learned image IDs or
test class embeddings. Semantic prototypes contain training Clipart images only.
"""
from __future__ import annotations

import argparse
import copy
import time

from semantic_repair_common import *
from torch import nn
from diffusion.forward import q_sample
from episodes.officehome import effective64_microbatches
from training.loop import EMA

ARMS = ("cnn_continue", "dino", "dino_semantic", "dino_semantic_cfg")


class FeatureEncoder(nn.Module):
    def __init__(self, k=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(384, 256), nn.SiLU(), nn.Linear(256, k))

    def forward(self, features):
        return self.net(features.mean(0))


class FeatureBank:
    def __init__(self, cache):
        self.features = cache["dino"].to(DEVICE)
        self.index = {rid: i for i, rid in enumerate(cache["ids"])}

    def get(self, ids):
        return self.features[[self.index[rid] for rid in ids]]


def encode(enc, bank, batch, side, arm):
    if arm == "cnn_continue":
        return enc(batch.src_support if side == "source" else batch.tgt_support)
    return enc(bank.get(batch.provenance[f"{side}_support_ids"]))


def prepare_initialization(loader, teacher, bank):
    """Train-only head distillation, shared by all DINO arms."""
    path = OUT / "dino_initialization.pt"
    if path.exists():
        return torch.load(path, map_location=DEVICE, weights_only=True)
    torch.manual_seed(12345)
    loader.rng = np.random.default_rng(81173)
    xs, ys, domains = [], [], []
    with torch.no_grad():
        for i in range(768):
            b = canonical_supports(loader, loader.sample(10))
            for domain, side, pixels in ((0, "source", b.src_support), (1, "target", b.tgt_support)):
                xs.append(bank.get(b.provenance[f"{side}_support_ids"]).mean(0))
                ys.append(teacher(pixels)); domains.append(domain)
    x, y = torch.stack(xs), torch.stack(ys)
    encoder = FeatureEncoder().to(DEVICE)
    opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3, weight_decay=0)
    for i in range(1500):
        idx = torch.randint(0, len(x) - 128, (128,), device=DEVICE)
        loss = F.mse_loss(encoder.net(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        train_mse = float(F.mse_loss(encoder.net(x[:-128]), y[:-128]))
        holdout_mse = float(F.mse_loss(encoder.net(x[-128:]), y[-128:]))
        d = torch.tensor(domains, device=DEVICE)
        null = torch.stack([encoder.net(x[d == i]).mean(0) for i in (0, 1)])
    result = dict(encoder=encoder.state_dict(), null=null.detach(), train_mse=train_mse,
                  train_episode_holdout_mse=holdout_mse, episodes=768, updates=1500,
                  base_sha256=sha256(BASE), manifest_sha256=sha256(MANIFEST))
    torch.save(result, path)
    write_json(OUT / "initialization.json", {k: v for k, v in result.items() if k not in ("encoder", "null")})
    print(f"DINO head initialization MSE train={train_mse:.6f}, held-out training episodes={holdout_mse:.6f}", flush=True)
    return result


def semantic_features(x, instruments):
    """Differentiable approximation to the frozen DINO processor; no pixel quantization."""
    size = instruments.dp.size["shortest_edge"]
    crop = instruments.dp.crop_size["height"]
    x = F.interpolate((x.float().clamp(-1, 1) + 1) / 2, (size, size), mode="bicubic", align_corners=False, antialias=True)
    off = (size - crop) // 2
    x = x[:, :, off:off + crop, off:off + crop]
    mean = x.new_tensor(instruments.dp.image_mean)[None, :, None, None]
    std = x.new_tensor(instruments.dp.image_std)[None, :, None, None]
    return norm(instruments.dino(pixel_values=(x - mean) / std).last_hidden_state[:, 0])


def build_prototypes(cache, split):
    features = cache["dino"].to(DEVICE)
    classes = list(split["split"]["train"])
    protos = []
    for cls in classes:
        label = split["class_names"].index(cls)
        idx = [i for i, (lab, dom) in enumerate(zip(cache["labels"], cache["domains"])) if lab == label and dom == "Clipart"]
        protos.append(norm(features[idx].mean(0)))
    return torch.stack(protos), classes


def save_pilot(path, arm, step, model, enc, tr, null, ema, settings):
    payload = dict(format="office_semantic_repair_v1", arm=arm, step=step,
                   model=model.state_dict(), encoder=enc.state_dict(), transport=tr.state_dict(),
                   null=null.state_dict(), ema=ema.shadow, settings=settings)
    torch.save(payload, path)


def load_pilot(path):
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    model, old_enc, tr, cfg, _, _ = load_checkpoint(str(BASE), DEVICE)
    arm = state["arm"]
    enc = old_enc if arm == "cnn_continue" else FeatureEncoder().to(DEVICE)
    null = nn.Embedding(2, 16).to(DEVICE)
    mods = [model, enc, tr, null]
    for module, key in zip(mods, ("model", "encoder", "transport", "null")):
        module.load_state_dict(state[key])
    from posthoc_controls import apply_ema
    apply_ema(mods, state["ema"])
    for module in mods:
        module.eval()
    return model, enc, tr, null, arm, state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--semantic-weight", type=float, default=0.01)
    parser.add_argument("--tag", default="pilot")
    args = parser.parse_args()
    output = OUT / args.tag / args.arm
    if (output / "training.jsonl").exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    split, loader = load_data("train")
    cache = torch.load(OUT / "cache/train_val_dino64.pt", map_location="cpu", weights_only=True)
    assert cache["manifest_sha256"] == sha256(MANIFEST)
    bank = FeatureBank(cache)
    model, old_enc, tr, cfg, _, _ = load_checkpoint(str(BASE), DEVICE)
    init = prepare_initialization(loader, old_enc, bank)
    torch.manual_seed(12345)
    loader.rng = np.random.default_rng(12345)
    enc = old_enc if args.arm == "cnn_continue" else FeatureEncoder().to(DEVICE)
    if args.arm != "cnn_continue":
        enc.load_state_dict(init["encoder"])
    null = nn.Embedding(2, 16).to(DEVICE)
    with torch.no_grad():
        null.weight.copy_(init["null"])
    use_semantic = "semantic" in args.arm
    use_cfg = args.arm.endswith("cfg")
    null.weight.requires_grad_(use_cfg)
    instruments = Instruments(split) if use_semantic else None
    prototypes, classes = build_prototypes(cache, split)
    mods = [model, enc, tr, null]
    for m in mods:
        m.train()
    params = [p for m in mods for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    ema = EMA(mods, 0.999)
    settings = dict(arm=args.arm, steps=args.steps, learning_rate=5e-5, seed=12345, effective_query_observations=64,
                    semantic_weight=args.semantic_weight if use_semantic else 0,
                    semantic_images=4, semantic_every=2, semantic_time_range=[250, 750],
                    cfg_dropout=0.15 if use_cfg else 0, semantic_temperature=0.1,
                    base_sha256=sha256(BASE), manifest_sha256=sha256(MANIFEST),
                    support_preprocessing="canonical 64px all arms", k=16,
                    encoder="CNN" if args.arm == "cnn_continue" else "frozen DINOv2-S/14 + 384-256-16 mean set head",
                    feature_classes=cache["classes"], train_classes=classes,
                    note="Warm-start continuation pilot; validation only; not a from-scratch or outer-test comparison")
    write_json(output / "settings.json", settings)
    start = time.time()
    with open(output / "training.jsonl", "w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            torch.manual_seed(12345 + step)
            generator = torch.Generator(device=DEVICE).manual_seed(999123 + step)
            batch = canonical_supports(loader, loader.sample(10))
            micros = effective64_microbatches(batch)
            opt.zero_grad(set_to_none=True)
            sums = dict(src=0.0, tgt=0.0, trans=0.0, semantic=0.0, loss=0.0)
            for mi, b in enumerate(micros):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zs = encode(enc, bank, b, "source", args.arm)
                    zt = encode(enc, bank, b, "target", args.arm)
                    zc = tr(zs[None], None)[0]
                    ns = q_sample(model.schedule, b.src_query, generator=generator)
                    nt = q_sample(model.schedule, b.tgt_query, generator=generator)
                    zs_batch = zs[None].expand(16, -1)
                    zt_batch = zt[None].expand(16, -1)
                    zc_batch = zc[None].expand(16, -1)
                    if use_cfg:
                        drop_gen = torch.Generator(device=DEVICE).manual_seed(788000 + 2*step + mi)
                        ds = torch.rand((16, 1), device=DEVICE, generator=drop_gen) < .15
                        dt = torch.rand((16, 1), device=DEVICE, generator=drop_gen) < .15
                        zs_batch = torch.where(ds, null.weight[0], zs_batch)
                        zt_batch = torch.where(dt, null.weight[1], zt_batch)
                        zc_batch = torch.where(dt, null.weight[1], zc_batch)
                    es = model.eps_hat(ns.x_t, ns.t, zs_batch)
                    et = model.eps_hat(nt.x_t, nt.t, zt_batch)
                    ec = model.eps_hat(nt.x_t, nt.t, zc_batch)
                    ls = F.mse_loss(es.float(), ns.eps)
                    lt = F.mse_loss(et.float(), nt.eps)
                    lc = F.mse_loss(ec.float(), nt.eps)
                    loss = ls + lt + lc + 1e-4 * (zs.square().sum() + zt.square().sum())
                    sem = loss.new_zeros(())
                    if use_semantic and mi == 1 and step % 2 == 0:
                        # A separate, moderate-noise draw avoids near-zero-SNR x0 instability.
                        sem_gen = torch.Generator(device=DEVICE).manual_seed(3444000 + step)
                        st = torch.randint(250, 751, (4,), device=DEVICE, generator=sem_gen)
                        sb = q_sample(model.schedule, b.tgt_query[:4], t=st, generator=sem_gen)
                        se = model.eps_hat(sb.x_t, sb.t, zc[None].expand(4, -1))
                        x0 = (sb.x_t - model.schedule.sigma_t(st, 4) * se) / model.schedule.alpha_t(st, 4)
                        features = semantic_features(x0, instruments)
                        target = torch.full((4,), classes.index(b.provenance["condition"]), device=DEVICE, dtype=torch.long)
                        sem = F.cross_entropy(features @ prototypes.T / .1, target)
                        # Two microbatches and one semantic update per two steps.
                        loss = loss + 4 * args.semantic_weight * sem
                (loss / 2).backward()
                for key, value in (("src", ls), ("tgt", lt), ("trans", lc), ("semantic", sem), ("loss", loss)):
                    sums[key] += float(value.detach()) / 2
            if not all(np.isfinite(v) for v in sums.values()):
                raise FloatingPointError(sums)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); ema.update()
            if step == 1 or step % 50 == 0:
                row = dict(step=step, seconds=time.time()-start, grad_norm=float(gn), **sums)
                log.write(json.dumps(row) + "\n"); log.flush()
                print(f"{args.arm} {step}/{args.steps} loss={sums['loss']:.5f} sem={sums['semantic']:.3f} {row['seconds']:.0f}s", flush=True)
            if step == args.steps or step % 1000 == 0:
                save_pilot(output / f"step{step}.pt", args.arm, step, model, enc, tr, null, ema, settings)
    write_json(output / "complete.json", dict(steps=args.steps, seconds=time.time()-start, settings=settings))


if __name__ == "__main__":
    main()

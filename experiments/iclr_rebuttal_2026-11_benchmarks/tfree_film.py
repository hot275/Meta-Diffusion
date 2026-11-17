"""Transport-free (z_S, c) control on DomainNet E3, for the FiLM backbone.

It is the CIFAR control of
experiments/iclr_rebuttal_2026-11/tfree_arm.py, moved to the benchmark's FiLM generator.
RelationTokens, TembHook and attach are copied from that file, not imported, so that a later
change there cannot alter a run here.

    tfree   L_S(z_S, none) + lam_T L_T(z_T, none) + lam_tr L_tr(z_S, c) + lam_z (|z_S|^2 + |z_T|^2)

  - The source coordinate z_S = r(D_S) enters FiLM unchanged. No A z_S + b_c is built
    anywhere a loss can see it. compute_coordinates still evaluates the transport, so the
    logged metrics stay those of `meta`. The transport receives no gradient and stays at
    its initial identity map.
  - The relation c enters as a learned token added to the time embedding (a forward hook on
    backbone.time_mlp). That is the standard class-conditioning path of a DDPM; it reaches
    every residual block non-linearly. A further token, "none", marks the source and
    target-set branches, which carry no shift.
  - Everything else is `meta` of bench_train.py: encoder, FiLM U-Net, initial weights
    (asserted against meta's recorded hashes), the 80 training classes and the episode
    stream, the three denoising terms with the same weights, the regulariser, AdamW, EMA,
    50,000 updates, and the checkpoint rule.
  - The tokens start at zero and draw no random numbers when built. So at update 1 every
    loss term equals meta's exactly: `verify` checks that on one batch, and `checkstep1`
    checks it on the GPU against meta's training log.
  - Trainable conditioning parameters: tokens 4 x 256 = 1,024. Meta's A and b_c have 352.

Evaluation uses the E3 test episodes (20 held-out classes x 3 relations x 4 repeats), with
the same seeds, scorer and DDIM-50 as meta, paired by episode. Routes:
    source         z_S of the episode's source set, token c   (meta: transport, A z_S + b_c)
    wrong_source   z_S of the partner class's source set, token c   (meta: wrong_source)
    relation_only  z = 0 in place of z_S, token c   (meta: relation_only = A*0 + b_c = b_c,
                   the relation alone with the source coordinate removed)

Subcommands (from any directory):
    python tfree_film.py verify                  # one batch: init, exact loss equality, RNG, gradient scope
    python tfree_film.py train --steps 1         # GPU smoke run for the step-1 check
    python tfree_film.py checkstep1 RUN_NAME     # step 1 against meta's log; raises unless every gap is 0
    python tfree_film.py train                   # the 50,000-update run
    python tfree_film.py select                  # validation classes: training length
    python tfree_film.py routes                  # test episodes, three routes, resumable rows
    python tfree_film.py summarise               # paired results from the rows
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402
import bench_train as bt  # noqa: E402

DATASET = "domainnet"
ARM = "tfree"
OBJECTIVE = "L_S(z_S,none) + lam_T*L_T(z_T,none) + lam_tr*L_tr(z_S,c) + lam_z*(|z_S|^2+|z_T|^2)"
META_STEM = "domainnet_meta_film_linear_seed12345"
RUN_NAME = "domainnet_tfree_film_linear_seed12345"
TOKEN_PREFIX = "rel_tokens."
LOSS_KEYS = ("L_meta", "L_src", "L_tgt", "L_trans", "L_z")
STEP1_KEYS = LOSS_KEYS + ("|z_S|", "|z_enc_T|", "z_center_norm", "|dz_transport|", "|z_tld-z_enc|",
                          "M_S", "K_T", "n_src_query", "n_tgt_query", "relation")
ROUTES = ("source", "wrong_source", "relation_only")
META_ROUTE = {"source": "transport", "wrong_source": "wrong_source", "relation_only": "relation_only"}
SELECT_STEPS = "30000,35000,40000,45000,50000"          # E3's grid (bench_chain default)
TEST_TAG = "e3_tfree_test"
META_TAG = "e3_test"
REPORT_METRICS = ("feat_sw", "feat_mmd", "class_top1", "target_share")
ALL_METRICS = ("feat_sw", "feat_mmd", "pixel_sw", "pixel_mmd", "class_top1", "class_top1_zeroshot",
               "target_share")
LOWER = ("feat_sw", "feat_mmd", "pixel_sw", "pixel_mmd")


# --------------------------------------------------------------------------------------
# the relation token (copied from iclr_rebuttal_2026-11/tfree_arm.py)
# --------------------------------------------------------------------------------------

class RelationTokens(nn.Module):
    """One learned time-embedding offset per relation, plus a last one meaning "no shift"."""

    def __init__(self, n_relations: int, temb_dim: int) -> None:
        super().__init__()
        self.n_relations = int(n_relations)
        self.temb_dim = int(temb_dim)
        # _weight skips the random initialisation, so building the tokens draws no random
        # numbers and the training stream stays meta's
        self.table = nn.Embedding(self.n_relations + 1, self.temb_dim,
                                  _weight=torch.zeros(self.n_relations + 1, self.temb_dim))

    @property
    def none_index(self) -> int:
        return self.n_relations

    def none(self) -> torch.Tensor:
        return self.table.weight[self.none_index].unsqueeze(0)


class TembHook:
    """Forward hook on backbone.time_mlp: adds `vec` to the time embedding while it is set."""

    def __init__(self) -> None:
        self.vec: torch.Tensor | None = None

    def __call__(self, module, inputs, out):
        return out if self.vec is None else out + self.vec.to(out.dtype)


def attach(model, n_relations: int) -> RelationTokens:
    """Zero tokens as a submodule of the score model (so AdamW, clipping and EMA cover them),
    hooked into the time embedding."""
    bb = model.backbone
    tokens = RelationTokens(n_relations, bb.temb_dim).to(next(model.parameters()).device)
    model.add_module("rel_tokens", tokens)
    hook = TembHook()
    bb.time_mlp.register_forward_hook(hook)
    model._tfree_hook = hook
    return tokens


def split_tokens(sd: dict) -> tuple[dict, dict]:
    rest = {k: v for k, v in sd.items() if not k.startswith(TOKEN_PREFIX)}
    tok = {k[len(TOKEN_PREFIX):]: v for k, v in sd.items() if k.startswith(TOKEN_PREFIX)}
    return rest, tok


class _SD:
    def __init__(self, sd: dict) -> None:
        self._sd = sd

    def state_dict(self) -> dict:
        return self._sd


# --------------------------------------------------------------------------------------
# training step: bench_train.make_step("meta") with z_tld replaced by (z_S, token c)
# --------------------------------------------------------------------------------------

def make_step():
    from training import meta_train as mt

    def step(model, encoder, transport, batch, cfg):
        sched = model.schedule
        w, gamma = cfg.diffusion.loss_weighting, cfg.diffusion.min_snr_gamma
        # transport evaluated for the parity of the logged metrics only; no loss reads z_tld_t
        z_s, z_enc_t, z_tld_t = mt.compute_coordinates(encoder, transport, batch)
        if model.training:
            model.update_center(z_s, z_enc_t)
        tok, hook = model.rel_tokens, model._tfree_hook
        rel = torch.as_tensor(batch.relation, device=z_s.device).long().reshape(1)
        try:
            hook.vec = tok.none()
            nb_s = mt.q_sample(sched, batch.src_query)
            n_s = batch.src_query.shape[0]
            eps_s = model.eps_hat(nb_s.x_t, nb_s.t, z_s.unsqueeze(0).expand(n_s, -1))
            l_src = mt.denoising_loss(nb_s.eps, eps_s, nb_s.t, sched, w, gamma)
            nb_t = mt.q_sample(sched, batch.tgt_query)
            n_t = batch.tgt_query.shape[0]
            # the FiLM model's eps_hat_many is these two passes in this order, so the dropout
            # draws are meta's
            eps_tgt = model.eps_hat(nb_t.x_t, nb_t.t, z_enc_t.unsqueeze(0).expand(n_t, -1))
            hook.vec = tok.table(rel)
            eps_trans = model.eps_hat(nb_t.x_t, nb_t.t, z_s.unsqueeze(0).expand(n_t, -1))
        finally:
            hook.vec = None
        l_tgt = mt.denoising_loss(nb_t.eps, eps_tgt, nb_t.t, sched, w, gamma)
        l_trans = mt.denoising_loss(nb_t.eps, eps_trans, nb_t.t, sched, w, gamma)
        t = cfg.train
        zs2, zt2 = z_s.pow(2).sum(), z_enc_t.pow(2).sum()
        l_z = zs2 + zt2
        loss = l_src + t.lambda_tgt * l_tgt + t.lambda_trans * l_trans + t.lambda_z * l_z
        with torch.no_grad():
            metrics = {
                "L_meta": loss.item(), "L_src": l_src.item(), "L_tgt": l_tgt.item(),
                "L_trans": l_trans.item(), "L_z": l_z.item(),
                "trans_gain": (l_tgt - l_trans).item(), "|z_S|": z_s.norm().item(),
                "z_center_norm": model.z_center.norm().item(),
                "|z_enc_T|": z_enc_t.norm().item(),
                "|dz_transport|": (z_tld_t - z_s).norm().item(),        # unused map, stays at identity
                "|z_tld-z_enc|": (z_tld_t - z_enc_t).norm().item(),
                "|z_S-z_enc_T|": (z_s - z_enc_t).norm().item(),
                "|token_c|": tok.table(rel).norm().item(), "|token_none|": tok.none().norm().item(),
                "M_S": float(batch.src_support.shape[0]), "K_T": float(batch.tgt_support.shape[0]),
                "n_src_query": float(batch.src_query.shape[0]),
                "n_tgt_query": float(batch.tgt_query.shape[0]),
                "relation": float(batch.relation),
            }
        return mt.MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_s, metrics=metrics)

    return step


def meta_record() -> dict:
    return json.loads((bc.WORK / DATASET / f"train_{META_STEM}.json").read_text(encoding="utf-8"))


def _rng(dev) -> list:
    st = [torch.get_rng_state()]
    if dev.type == "cuda":
        st.append(torch.cuda.get_rng_state(dev))
    return st


def cmd_verify(a) -> None:
    """One batch: initial weights equal meta's record; the tokens draw no random numbers and
    start at zero; the tfree step reproduces meta's losses and coordinates exactly and leaves
    the random-number streams where meta's step leaves them; the gradient reaches the
    encoder, the backbone and exactly two token rows (c and none), and never the transport."""
    from training import loop
    dev = torch.device(a.device)
    cfg, table, classes = bt.configure(DATASET, ARM, None, None, a.device)
    rec = meta_record()
    assert classes == rec["train_classes"], "training classes differ from meta's"
    loader, _, _ = bt.build_loaders(cfg, table, classes, dev)
    torch.manual_seed(cfg.global_seed)
    model, enc, tr = loop.build(cfg, dev)
    before = _rng(dev)
    tokens = attach(model, cfg.model.n_relations)
    assert all(torch.equal(x, y) for x, y in zip(before, _rng(dev))), "building the tokens drew random numbers"
    rest, tok = split_tokens(model.state_dict())
    want = rec["initial_sha256"]
    assert bt.hash_state(_SD(rest)) == want["model"], "model init differs from meta's"
    assert bt.hash_state(enc) == want["encoder"], "encoder init differs from meta's"
    assert bt.hash_state(tr) == want["transport"], "transport init differs from meta's"
    assert all(float(v.abs().sum()) == 0.0 for v in tok.values()), "tokens do not start at zero"
    rep = {"device": a.device, "initial_weights_equal_meta_record": True, "tokens_start_at_zero": True,
           "token_parameters": sum(p.numel() for p in tokens.parameters()),
           "transport_parameters_meta": sum(p.numel() for p in tr.parameters()),
           "n_relations": cfg.model.n_relations, "temb_dim": tokens.temb_dim}
    for m in (model, enc, tr):
        m.train()
    batch = loader.sample()
    zc = model.z_center.clone()
    torch.manual_seed(0)
    ref = bt.make_step("meta")(model, enc, tr, batch, cfg)
    ref_rng = _rng(dev)
    with torch.no_grad():
        model.z_center.copy_(zc)
    torch.manual_seed(0)
    mine = make_step()(model, enc, tr, batch, cfg)
    assert all(torch.equal(x, y) for x, y in zip(ref_rng, _rng(dev))), "random-number position differs after the step"
    for k in STEP1_KEYS:
        assert mine.metrics[k] == ref.metrics[k], (k, mine.metrics[k], ref.metrics[k])
    assert torch.equal(mine.loss, ref.loss), (mine.loss.item(), ref.loss.item())
    rep["step_equal_to_meta"] = {k: mine.metrics[k] for k in LOSS_KEYS}

    def touched(params) -> bool:
        return any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)

    for m in (model, enc, tr):
        m.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.z_center.copy_(zc)
    torch.manual_seed(0)
    make_step()(model, enc, tr, batch, cfg).loss.backward()
    base = [p for n, p in model.named_parameters() if not n.startswith(TOKEN_PREFIX)]
    got = {"encoder": touched(enc.parameters()), "backbone": touched(base),
           "tokens": touched(tokens.parameters()), "transport": touched(tr.parameters())}
    assert got == {"encoder": True, "backbone": True, "tokens": True, "transport": False}, got
    assert all(p.grad is None for p in tr.parameters()), "the transport is in the graph of the loss"
    g = tokens.table.weight.grad
    rel = int(torch.as_tensor(batch.relation).reshape(-1)[0])
    rows = {i for i in range(g.shape[0]) if float(g[i].abs().sum()) > 0}
    assert rows == {rel, tokens.none_index}, (rows, rel)
    rep["grad_scope"] = got
    rep["token_rows_with_gradient"] = sorted(rows)
    rep["relation_of_batch"] = rel
    print(json.dumps(rep, indent=1))
    bc.write_json(bc.WORK / DATASET / "verify_tfree.json", rep)


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------

def cmd_train(a) -> None:
    from training import loop
    cfg, table, classes = bt.configure(DATASET, ARM, None, a.steps, a.device)
    assert cfg.run_name.startswith(RUN_NAME), cfg.run_name
    out = bc.WORK / DATASET
    ckdir = (out / "checkpoints").resolve()
    ckdir.mkdir(parents=True, exist_ok=True)
    cfg.train.ckpt_dir = str(ckdir)
    if any(ckdir.glob(f"{cfg.run_name}_step*.pt")) or (ckdir / f"{cfg.run_name}_log.jsonl").exists():
        raise FileExistsError(f"refusing to overwrite {cfg.run_name}")
    lock = ckdir / f"{cfg.run_name}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)       # raises if another copy holds it
    os.write(fd, f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
    os.close(fd)
    rec = meta_record()
    assert classes == rec["train_classes"], "training classes differ from meta's"

    # the same sequence of seeds and draws as bench_train.main for meta
    torch.manual_seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    loader, diag, pools = bt.build_loaders(cfg, table, classes, dev)
    init = bt.initial_hashes(cfg)
    torch.manual_seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    assert init == rec["initial_sha256"], "initial weights differ from meta's record"
    meta = {"dataset": DATASET, "arm": ARM, "objective": OBJECTIVE, "matched_to": META_STEM,
            "train_classes": classes, "n_train_classes": len(classes),
            "relations": table.relation_names, "table_provenance": table.provenance,
            "pools_sha256": bc.sha256_file(bc.pools_path(DATASET)),
            "short_training_pairs": loader.short, "initial_sha256": init,
            "steps_override": a.steps}

    original_build = loop.build

    def build(cfg_, device, model_cls=None):
        model, encoder, transport = original_build(cfg_, device, model_cls)
        attach(model, cfg_.model.n_relations)
        return model, encoder, transport

    def save(path, step, cfg_, model, encoder, transport, opt, ema):
        msd, tok = split_tokens(model.state_dict())
        ema_model, ema_tok = split_tokens(ema.shadow[0])
        assert set(tok) == {"table.weight"} and set(ema_tok) == {"table.weight"}, (tok.keys(), ema_tok.keys())
        torch.save({"step": step, "config": dataclasses.asdict(cfg_), "bench": meta,
                    "rebuttal_arm": ARM, "objective": OBJECTIVE, "matched_to": META_STEM,
                    "model": msd, "encoder": encoder.state_dict(), "transport": transport.state_dict(),
                    "rel_tokens": tok,
                    "rel_tokens_meta": {"n_relations": model.rel_tokens.n_relations,
                                        "temb_dim": model.rel_tokens.temb_dim,
                                        "none_index": model.rel_tokens.none_index},
                    "optimizer": opt.state_dict(),
                    "ema": [ema_model, ema.shadow[1], ema.shadow[2]], "ema_rel_tokens": ema_tok}, path)

    loop.build = build
    loop.save_checkpoint = save
    loop.meta_step = make_step()
    bc.write_json(out / f"train_{cfg.run_name}.json",
                  {**meta, "config": dataclasses.asdict(cfg), "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"ARM {ARM} on {DATASET}: {OBJECTIVE} | matched to {META_STEM} | {len(classes)} training classes | "
          f"relations {table.relation_names} | steps {cfg.train.steps}", flush=True)
    t0 = time.time()
    torch.manual_seed(cfg.global_seed)
    loop._run(cfg, dev, loader, diag, None)
    r = json.loads((out / f"train_{cfg.run_name}.json").read_text(encoding="utf-8"))
    r.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=time.time() - t0)
    bc.write_json(out / f"train_{cfg.run_name}.json", r)


def cmd_checkstep1(a) -> None:
    """Step 1 of a tfree run against step 1 of meta's training log: same weights, episode and
    noise, so every loss term and coordinate must agree exactly. grad_norm is reported, not
    compared: the token gradients enter the clipped norm."""
    ck = bc.WORK / DATASET / "checkpoints"
    mine = json.loads((ck / f"{a.run}_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ref = json.loads((ck / f"{META_STEM}_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert mine["step"] == ref["step"] == 1, (mine["step"], ref["step"])
    gaps = {k: abs(mine[k] - ref[k]) for k in STEP1_KEYS}
    out = {"run": a.run, "reference": f"{META_STEM}_log.jsonl line 1", "gaps": gaps,
           "tfree": {k: mine[k] for k in STEP1_KEYS}, "meta": {k: ref[k] for k in STEP1_KEYS},
           "grad_norm": {"tfree": mine["grad_norm"], "meta": ref["grad_norm"]},
           "token_norms": {"|token_c|": mine["|token_c|"], "|token_none|": mine["|token_none|"]},
           "all_zero": max(gaps.values()) == 0.0, "checked": time.strftime("%Y-%m-%dT%H:%M:%S")}
    bc.write_json(bc.WORK / DATASET / f"tfree_step1_check_{a.run}.json", out)
    print(json.dumps(out, indent=1))
    assert max(gaps.values()) == 0.0, f"step 1 differs from meta: {gaps}"
    print("exact step-1 match with meta: same weights, episode and noise")


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------

class TfreeArm:
    """A tfree checkpoint rebuilt from its own config (EMA weights), tokens included."""

    def __init__(self, path: Path, device) -> None:
        import bench_eval as be
        base = be.Arm(ARM, path, device)          # EMA weights of model, encoder and transport
        assert base.kind == ARM, base.kind
        sd = torch.load(path, map_location="cpu", weights_only=False)
        assert sd["rebuttal_arm"] == ARM, sd["rebuttal_arm"]
        tm = sd["rel_tokens_meta"]
        self.tokens = RelationTokens(tm["n_relations"], tm["temb_dim"]).to(device)
        self.tokens.load_state_dict(sd["ema_rel_tokens"])
        self.tokens.eval()
        del sd
        self.base, self.model, self.enc, self.cfg = base, base.model, base.enc, base.cfg
        self.step, self.path, self.device = base.step, path, device
        self.hook = TembHook()
        self.model.backbone.time_mlp.register_forward_hook(self.hook)
        self.n_params = dict(base.n_params, tokens=sum(p.numel() for p in self.tokens.parameters()))

    def generate(self, z, c: int, seed: int, n: int | None = None):
        """DDIM-50, eta 0, fp32, the episode's seed: bench_eval.Arm.generate with token c set."""
        import bench_eval as be
        from diffusion.sampler import ddim_sample, make_eps_fn
        size = self.cfg.model.backbone_kwargs.get("image_size", 64)
        g = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.no_grad():
            self.hook.vec = self.tokens.table(torch.tensor([c], device=self.device))
            try:
                return ddim_sample(self.model.schedule, make_eps_fn(self.model, z),
                                   (n or be.N_SAMPLES, 3, size, size), self.device, be.DDIM_STEPS, 0.0, g)
            finally:
                self.hook.vec = None


def route_coords(arm: TfreeArm, ep: dict, partner: dict, loader) -> dict:
    with torch.no_grad():
        z_s = arm.enc(loader.fetch(ep["source_support_ids"]))
        z_wrong = arm.enc(loader.fetch(partner["source_support_ids"]))
    return {"source": z_s, "wrong_source": z_wrong, "relation_only": torch.zeros_like(z_s)}


def cmd_select(a) -> None:
    """Validation classes only, as E3's select for meta: among the checkpoints at
    30k..50k, the lowest mean feature-space SW of the zero-target route (here `source`)."""
    import bench_eval as be
    dev, table, scorer, loader = be.setup(DATASET, "val", a.device)
    eps = be.episodes_with_partners(scorer, a.repeats)
    if a.limit:
        eps = eps[: a.limit]
    out_path = bc.WORK / DATASET / "select" / f"{a.select_tag}.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    res.setdefault(ARM, {})
    steps = [int(s) for s in a.steps.split(",")]
    for s in steps:
        if str(s) in res[ARM]:
            continue
        arm = TfreeArm(be.resolve_ckpt(DATASET, f"{a.run}_step{s}"), dev)
        vals = {"feat_sw": [], "pixel_sw": [], "class_top1": [], "target_share": []}
        for ep, partner in eps:
            z = route_coords(arm, ep, partner, loader)["source"]
            x = bc.to_uint8(arm.generate(z, ep["relation"], ep["seed"]))
            m = scorer.score(x, ep["class_name"], ep["relation"])
            for k in vals:
                vals[k].append(m[k])
        res[ARM][str(s)] = {k: float(np.mean(v)) for k, v in vals.items()}
        print(f"select tfree step {s}: {res[ARM][str(s)]}", flush=True)
        bc.write_json(out_path, res)
        del arm
        torch.cuda.empty_cache()
    res[ARM]["chosen_step"] = int(min(steps, key=lambda s: res[ARM][str(s)]["feat_sw"]))
    res[ARM]["rule"] = "lowest mean validation feature-space SW of the source route (E3's rule for meta)"
    res[ARM]["n_episodes"] = len(eps)
    bc.write_json(out_path, res)
    print(json.dumps(res[ARM], indent=1))


def cmd_routes(a) -> None:
    import bench_eval as be
    dev, table, scorer, loader = be.setup(DATASET, "test", a.device)
    sel = json.loads((bc.WORK / DATASET / "select" / f"{a.select_tag}.json").read_text(encoding="utf-8"))
    step = int(a.step or sel[ARM]["chosen_step"])
    arm = TfreeArm(be.resolve_ckpt(DATASET, f"{a.run}_step{step}"), dev)
    rows_path = bc.WORK / DATASET / "eval" / f"{a.tag}_rows.jsonl"
    done = {r["episode_id"] for r in be.read_rows(rows_path)}
    eps = be.episodes_with_partners(scorer, a.repeats)
    eps.sort(key=lambda t: (t[0]["repeat"], t[0]["class_index"], t[0]["relation"]))
    # the episodes and seeds of meta's E3 rows, exactly
    meta_rows = [r for r in be.read_rows(bc.WORK / DATASET / "eval" / f"{META_TAG}_rows.jsonl") if r["arm"] == "meta"]
    meta_seed = {r["episode_id"]: r["seed"] for r in meta_rows}
    assert {e["episode_id"] for e, _ in eps} == set(meta_seed), "episodes differ from meta's E3 rows"
    assert all(meta_seed[e["episode_id"]] == e["seed"] for e, _ in eps), "seeds differ from meta's E3 rows"
    if a.limit:
        eps = eps[: a.limit]
    bc.write_json(bc.WORK / DATASET / "eval" / f"{a.tag}_config.json",
                  dict(arm=dict(checkpoint=str(arm.path), step=arm.step, kind=ARM, n_params=arm.n_params,
                                train_classes=len(arm.base.bench["train_classes"])),
                       paired_with=dict(rows=f"{META_TAG}_rows.jsonl", arm="meta", routes=META_ROUTE),
                       routes=list(ROUTES), repeats=a.repeats, split="test", n_samples=be.N_SAMPLES,
                       ddim_steps=be.DDIM_STEPS, episode_order="repeat, class, relation",
                       relation_only="z = 0 in place of z_S, token c (meta: A*0 + b_c)"))
    t_all = time.time()
    for n, (ep, partner) in enumerate(eps):
        if ep["episode_id"] in done:
            continue
        c, cls, seed = ep["relation"], ep["class_name"], ep["seed"]
        common = dict(episode_id=ep["episode_id"], class_name=cls, class_index=ep["class_index"],
                      relation=c, target_domain=ep["target_domain"], repeat=ep["repeat"], seed=seed,
                      arm=ARM, arm_kind=ARM, checkpoint=arm.path.name, step=arm.step)
        rows, arrays = [], {}
        for r, z in route_coords(arm, ep, partner, loader).items():
            be.sync(dev)
            t0 = time.perf_counter()
            x = bc.to_uint8(arm.generate(z, c, seed))
            be.sync(dev)
            arrays[r] = x
            rows.append(dict(common, route=r, K_T=0, target_steps=0, adapt_seconds=0.0,
                             gen_seconds=time.perf_counter() - t0,
                             partner_class=partner["class_name"] if r == "wrong_source" else None,
                             **scorer.score(x, cls, c)))
        be.save_samples(bc.WORK / DATASET / "samples" / a.tag / f"{be.safe(ep['episode_id'])}__{ARM}.npz",
                        arrays, dict(episode=ep, arm=ARM, checkpoint=arm.path.name, step=arm.step,
                                     routes=list(arrays), ddim_steps=be.DDIM_STEPS))
        for r in rows:                                   # all three rows after the samples: no partial episode
            be.append_row(rows_path, r)
        if (n + 1) % 10 == 0 or n + 1 == len(eps):
            print(f"{a.tag}: episode {n + 1}/{len(eps)} {ep['episode_id']} "
                  f"({(time.time() - t_all) / 60:.1f} min)", flush=True)


def cmd_summarise(a) -> None:
    """Paired results from the rows alone. Positive favours the reference route:
    (a) tfree.source against meta.transport;
    (b) tfree.wrong_source and tfree.relation_only against tfree.source;
    (c) meta.wrong_source and meta.relation_only against meta.transport, on the same episodes."""
    import bench_eval as be
    from bench_score import class_boot
    ev = bc.WORK / DATASET / "eval"
    tf = be.read_rows(ev / f"{a.tag}_rows.jsonl")
    me = [r for r in be.read_rows(ev / f"{META_TAG}_rows.jsonl")
          if r["arm"] == "meta" and r["K_T"] == 0 and r["route"] in META_ROUTE.values()]
    key = {}
    for r in tf:
        k = (r["episode_id"], "tfree", r["route"])
        assert k not in key, f"duplicate row {k}"
        key[k] = r
    for r in me:
        k = (r["episode_id"], "meta", r["route"])
        assert k not in key, f"duplicate row {k}"
        key[k] = r
    eps_t = {r["episode_id"] for r in tf}
    eps_m = {r["episode_id"] for r in me}
    assert len(eps_t) == 240 and eps_t == eps_m, (len(eps_t), len(eps_m))
    for e in eps_t:
        for route in ROUTES:
            t, m = key[(e, "tfree", route)], key[(e, "meta", META_ROUTE[route])]
            assert t["seed"] == m["seed"] and t["n_query"] == m["n_query"] and t["n_generated"] == m["n_generated"], e
            assert t["class_name"] == m["class_name"] and t["relation"] == m["relation"], e
            if route == "wrong_source":
                assert t["partner_class"] == m["partner_class"], e
    steps = {r["step"] for r in tf}
    assert len(steps) == 1, steps
    doms = sorted({r["target_domain"] for r in tf})
    comps = {"a": [(("tfree", "source"), ("meta", "transport"))],
             "b": [(("tfree", "wrong_source"), ("tfree", "source")),
                   (("tfree", "relation_only"), ("tfree", "source"))],
             "c": [(("meta", "wrong_source"), ("meta", "transport")),
                   (("meta", "relation_only"), ("meta", "transport"))]}
    out = {"note": "paired by episode; positive favours the reference (the second of each pair); "
                   "intervals: class-cluster bootstrap over the 20 held-out classes, 10,000 resamples, "
                   "seed 20261020 (bench_score.class_boot)",
           "tfree_checkpoint": sorted({r["checkpoint"] for r in tf}), "tfree_step": steps.pop(),
           "meta_checkpoint": sorted({r["checkpoint"] for r in me}), "meta_step": sorted({r["step"] for r in me}),
           "n_episodes": len(eps_t), "means": {}, "paired": {}}
    for dom in doms + ["pooled"]:
        ids = [e for e in sorted(eps_t) if dom == "pooled" or key[(e, "tfree", "source")]["target_domain"] == dom]
        for arm, routes in (("tfree", ROUTES), ("meta", tuple(META_ROUTE.values()))):
            for route in routes:
                for m in ALL_METRICS:
                    by = {}
                    for e in ids:
                        r = key[(e, arm, route)]
                        by.setdefault(r["class_name"], []).append(r[m])
                    out["means"][f"{dom}|{arm}.{route}|{m}"] = class_boot(by)
        for part, pairs in comps.items():
            for (xa, xr), (ra, rr) in pairs:
                for m in ALL_METRICS:
                    by = {}
                    for e in ids:
                        x, o = key[(e, xa, xr)], key[(e, ra, rr)]
                        d = x[m] - o[m] if m in LOWER else o[m] - x[m]
                        by.setdefault(x["class_name"], []).append(d)
                    out["paired"][f"{part}|{dom}|{xa}.{xr} vs {ra}.{rr}|{m}"] = class_boot(by)
    # (c) recomputed here must equal E3's own summary of the same rows (same function, same seed)
    e3 = json.loads((ev / f"{META_TAG}_summary.json").read_text(encoding="utf-8"))["paired"]
    for dom in doms + ["pooled"]:
        for route in ("wrong_source", "relation_only"):
            for m in ALL_METRICS:
                mine = out["paired"][f"c|{dom}|meta.{route} vs meta.transport|{m}"]
                theirs = e3[f"{dom}|meta.{route}|K=0 vs meta.transport|K=0|{m}"]
                assert abs(mine["mean"] - theirs["mean"]) < 1e-12 and abs(mine["lo"] - theirs["lo"]) < 1e-12 \
                    and abs(mine["hi"] - theirs["hi"]) < 1e-12, (dom, route, m, mine, theirs)
    out["check_c_equals_e3_summary"] = True
    bc.write_json(ev / f"{a.tag}_summary.json", out)

    def cell(s):
        return f"{s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"

    def mcell(s):
        return f"{s['mean']:.4f} [{s['lo']:.4f}, {s['hi']:.4f}]"

    lines = [f"# DomainNet E3: transport-free (z_S, c) control against Meta-Diff", "",
             f"tfree checkpoint: {out['tfree_checkpoint'][0]} (step {out['tfree_step']}); "
             f"meta checkpoint: {out['meta_checkpoint'][0]} (step {out['meta_step'][0]}). "
             f"{out['n_episodes']} test episodes (20 held-out classes x 3 relations x 4 repeats), "
             "the same seeds, scorer, 96 samples and DDIM-50 for both arms, paired by episode.", "",
             "Paired differences: positive favours the reference (the second route of each comparison). "
             "For feat_sw and feat_mmd (energy distance on DINOv2 features) the difference is "
             "other minus reference; for class_top1 and target_share it is reference minus other. "
             "Intervals: class-cluster bootstrap over the 20 held-out classes, 10,000 resamples.", ""]
    titles = {"a": "(a) tfree correct source against meta.transport",
              "b": "(b) within tfree: wrong_source and relation_only against correct source",
              "c": "(c) within meta, same episodes: wrong_source and relation_only against transport"}
    for part, pairs in comps.items():
        lines += [f"## {titles[part]}", "", "| relation | comparison | " + " | ".join(REPORT_METRICS) + " |",
                  "|---|---|" + "---|" * len(REPORT_METRICS)]
        for dom in doms + ["pooled"]:
            for (xa, xr), (ra, rr) in pairs:
                cells = " | ".join(cell(out["paired"][f"{part}|{dom}|{xa}.{xr} vs {ra}.{rr}|{m}"]) for m in REPORT_METRICS)
                lines.append(f"| {dom} | {xa}.{xr} vs {ra}.{rr} | {cells} |")
        lines.append("")
    lines += ["## Means", "", "| relation | arm.route | " + " | ".join(REPORT_METRICS) + " |",
              "|---|---|" + "---|" * len(REPORT_METRICS)]
    for dom in doms + ["pooled"]:
        for arm, routes in (("tfree", ROUTES), ("meta", tuple(META_ROUTE.values()))):
            for route in routes:
                cells = " | ".join(mcell(out["means"][f"{dom}|{arm}.{route}|{m}"]) for m in REPORT_METRICS)
                lines.append(f"| {dom} | {arm}.{route} | {cells} |")
    lines += ["", "Routes of tfree: source = (z_S of the episode's source set, token c); wrong_source = "
              "(z_S of the partner class's source set, token c); relation_only = (z = 0 in place of z_S, "
              "token c), the analogue of meta's relation_only A*0 + b_c = b_c.",
              "Checks (assertions in tfree_film.py summarise): 240 episodes in both arms with identical "
              "episode ids, seeds, query counts, sample counts and wrong-source partners; one tfree "
              "checkpoint; (c) recomputed from the rows equals E3's own summary to 1e-12.",
              "pixel_sw, pixel_mmd and class_top1_zeroshot are in the json, not in these tables."]
    results = "e3_tfree_results.md" if a.tag == TEST_TAG else f"{a.tag}_results.md"
    (ev / results).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    p = sub.add_parser("train")
    p.add_argument("--steps", type=int, default=None, help="override: the step-1 smoke run only")
    p = sub.add_parser("checkstep1")
    p.add_argument("run")
    p = sub.add_parser("select")
    p.add_argument("--steps", default=SELECT_STEPS)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="smoke only: first N episodes")
    p = sub.add_parser("routes")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--step", type=int, default=None, help="override the selected checkpoint (smoke only)")
    p.add_argument("--limit", type=int, default=0, help="smoke only: first N episodes")
    p = sub.add_parser("summarise")
    for s in sub.choices.values():
        s.add_argument("--device", default="cuda")
        s.add_argument("--run", default=RUN_NAME, help="checkpoint stem (smoke tests only)")
        s.add_argument("--tag", default=TEST_TAG, help="rows tag (smoke tests only)")
        s.add_argument("--select-tag", default="e3_tfree_val_select", help="selection file (smoke tests only)")
        s.add_argument("--smoke", action="store_true", help="16 samples, 10 DDIM steps; never reported")
    a = ap.parse_args()
    if a.smoke:
        import bench_eval as be
        be.N_SAMPLES, be.DDIM_STEPS = 16, 10
        assert "smoke" in a.tag and "smoke" in a.select_tag and "smoke" in a.run, \
            "a smoke run must write only files named smoke"
    {"verify": cmd_verify, "train": cmd_train, "checkstep1": cmd_checkstep1, "select": cmd_select,
     "routes": cmd_routes, "summarise": cmd_summarise}[a.cmd](a)


if __name__ == "__main__":
    main()

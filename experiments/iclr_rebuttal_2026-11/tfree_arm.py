"""ICLR 2027 rebuttal, item A1 of STATUS.md: the transport-free (z_S, c) control.

The 14 November internal assessment notes that the `direct` arm of E1 still feeds the
generator A r(D_S) + b_c and differs from Meta-Diff only in which losses are active, so it
tests joint training, not explicit transport. The 9 November plan's P0 baseline is
eps(x_t, t, z_S, c) with no explicit z_T. This arm is that baseline, with the supervision of
Meta-Diff kept:

    the source coordinate z_S = r(D_S) enters the additive basis unchanged (no A, no b_c);
    the relation c enters as a learned token added to the time embedding, the standard
    class-conditioning path of a DDPM, which reaches every residual block non-linearly and
    so cannot be absorbed into a coordinate offset. A further token, "none", marks
    branches with no shift.

    tfree        L_S(z_S, none) + lam_T L_T(r(D_T), none) + lam_tr L_tr(z_S, c)
                 + lam_z (|z_S|^2 + |z_T|^2)                    matched to `meta`
    tfree_notgt  L_S(z_S, none) + lam_tr L_tr(z_S, c) + lam_z |z_S|^2
                                                                matched to `notgt`

Everything else is the headline path of train_arm.py: legacy engine, seed 12345, the same
initial weights (asserted), the same episode stream and 50,000 updates. The tokens start at
zero and the transport starts at the identity, so at step 1 every loss equals Meta-Diff's
exactly (checked on the CPU by --verify, and on the GPU log by `checkstep1`). The two
target-query passes (none token, then c) replay one random-number state, so they share one
dropout mask, as Meta-Diff's single shared pass does; the noise stream therefore stays the
one every other arm saw. The transport module is built but unused; it receives no gradient
and stays at the identity.

Trainable conditioning parameters: tokens 4 x 512 = 2,048, against A and b_c's 256 + 48 for
Meta-Diff; both under 0.01 % of the generator.

Extra training seeds (user, 2026-11-14 ~19:10, "Yes, two more seeds"). `tfree --seed S` for
S in {23456, 34567} starts from the initial weights of the N2 runs at that seed
(work/init_seed<S>.json) and is paired with `meta` at that seed, whose objective it shares;
its step 1 equals that run's exactly. Run names carry the seed (rebuttal_tfree_seed<S>).

Usage (from any directory):
    python tfree_arm.py tfree --verify                 # CPU checks: init, step 1, gradients
    python tfree_arm.py tfree                          # full 50k-update run on the GPU
    python tfree_arm.py tfree --seed 23456             # extra seed, paired with meta_s23456
    python tfree_arm.py checkstep1 tfree [--seed S]    # exact step-1 match on the GPU log
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
TFREE_ARMS = ("tfree", "tfree_notgt")
HEADLINE_SEED = 12345
REFERENCE = {"tfree": "meta", "tfree_notgt": "notgt"}   # the arm whose losses each one matches
OBJECTIVE = {
    "tfree": "L_S(z_S,none) + lam_T*L_T(z_T,none) + lam_tr*L_tr(z_S,c) + lam_z*(|z_S|^2+|z_T|^2)",
    "tfree_notgt": "L_S(z_S,none) + lam_tr*L_tr(z_S,c) + lam_z*|z_S|^2",
}
TOKEN_PREFIX = "rel_tokens."
STEP1_KEYS = ("L_src", "L_tgt", "L_trans", "|z_S|", "|z_enc_T|", "M_S", "K_T")


# ---- the relation token: shared by training (legacy engine) and evaluation (current) ----

class RelationTokens(nn.Module):
    """One learned time-embedding offset per relation, plus a last one meaning "no shift"."""

    def __init__(self, n_relations: int, temb_dim: int) -> None:
        super().__init__()
        self.n_relations = int(n_relations)
        self.temb_dim = int(temb_dim)
        # _weight skips the random initialisation, so building the tokens draws no random
        # numbers and the training stream stays the headline's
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
    """Register zero tokens as a submodule of the score model, so the optimiser, gradient
    clipping and EMA of the training loop cover them, and hook them into the time embedding."""
    bb = model.backbone
    tokens = RelationTokens(n_relations, bb.temb_dim).to(next(model.parameters()).device)
    model.add_module("rel_tokens", tokens)
    hook = TembHook()
    bb.time_mlp.register_forward_hook(hook)
    model._tfree_hook = hook
    return tokens


def _rng_get(dev):
    return torch.cuda.get_rng_state(dev) if dev.type == "cuda" else torch.get_rng_state()


def _rng_set(dev, state) -> None:
    if dev.type == "cuda":
        torch.cuda.set_rng_state(state, dev)
    else:
        torch.set_rng_state(state)


def make_step(arm: str, mt):
    """The legacy meta_step with z_tld = z_S and the relation carried by the token."""
    assert arm in TFREE_ARMS, arm
    calls = [0]

    def step(model, encoder, transport, batch, cfg):
        sched = model.schedule
        w, gamma = cfg.diffusion.loss_weighting, cfg.diffusion.min_snr_gamma
        # transport is evaluated for parity of the metrics only; nothing below reads z_tld_t
        z_s, z_enc_t, z_tld_t = mt.compute_coordinates(encoder, transport, batch)
        tok, hook = model.rel_tokens, model._tfree_hook
        rel = batch.relation.reshape(1)
        try:
            hook.vec = tok.none()
            nb_s = mt.q_sample(sched, batch.src_query)
            n_s = batch.src_query.shape[0]
            eps_s = model.eps_hat(nb_s.x_t, nb_s.t, z_s.unsqueeze(0).expand(n_s, -1))
            l_src = mt.denoising_loss(nb_s.eps, eps_s, nb_s.t, sched, w, gamma)

            nb_t = mt.q_sample(sched, batch.tgt_query)
            n_t = batch.tgt_query.shape[0]
            dev = nb_t.x_t.device
            state = _rng_get(dev)                      # one dropout mask for both passes
            z_t_in = z_enc_t.unsqueeze(0).expand(n_t, -1)
            if arm == "tfree":
                eps_tgt = model.eps_hat(nb_t.x_t, nb_t.t, z_t_in)
            else:                                      # not in this objective: metric only
                with torch.no_grad():
                    eps_tgt = model.eps_hat(nb_t.x_t, nb_t.t, z_t_in)
            _rng_set(dev, state)
            hook.vec = tok.table(rel)
            eps_trans = model.eps_hat(nb_t.x_t, nb_t.t, z_s.unsqueeze(0).expand(n_t, -1))
        finally:
            hook.vec = None
        l_tgt = mt.denoising_loss(nb_t.eps, eps_tgt, nb_t.t, sched, w, gamma)
        l_trans = mt.denoising_loss(nb_t.eps, eps_trans, nb_t.t, sched, w, gamma)

        t = cfg.train
        zs2, zt2 = z_s.pow(2).sum(), z_enc_t.pow(2).sum()
        if arm == "tfree":
            l_z = zs2 + zt2
            loss = l_src + t.lambda_tgt * l_tgt + t.lambda_trans * l_trans + t.lambda_z * l_z
        else:
            l_z = zs2
            loss = l_src + t.lambda_trans * l_trans + t.lambda_z * l_z

        calls[0] += 1
        if calls[0] == 50 and dev.type == "cuda":
            print(f"  [memory] max reserved {torch.cuda.max_memory_reserved(dev) / 2**20:.0f} MiB, "
                  f"max allocated {torch.cuda.max_memory_allocated(dev) / 2**20:.0f} MiB",
                  flush=True)
        with torch.no_grad():
            metrics = {
                "L_meta": loss.item(), "L_src": l_src.item(), "L_tgt": l_tgt.item(),
                "L_trans": l_trans.item(), "L_z": l_z.item(),
                "trans_gain": (l_tgt - l_trans).item(),
                "|z_S|": z_s.norm().item(), "|z_enc_T|": z_enc_t.norm().item(),
                "|dz_transport|": 0.0,                 # no coordinate map in this arm
                "|z_tld-z_enc|": (z_s - z_enc_t).norm().item(),
                "|token_c|": tok.table(rel).norm().item(), "|token_none|": tok.none().norm().item(),
                "M_S": float(batch.src_support.shape[0]), "K_T": float(batch.tgt_support.shape[0]),
                "n_src_query": float(batch.src_query.shape[0]),
                "n_tgt_query": float(batch.tgt_query.shape[0]),
            }
        return mt.MetaOutputs(loss=loss, z_s=z_s, z_enc_t=z_enc_t, z_tld_t=z_s, metrics=metrics)

    return step


# ---- evaluation wrappers (current engine; evaluate_arms.py --tfree) ----

class TokenScoreModel(nn.Module):
    """The trained score model behind the coordinate interface the evaluation code expects.

    A coordinate of length k + T (z, then a one-hot token) conditions on z and that token;
    one of length k conditions on z and the "none" token."""

    def __init__(self, model, tokens: RelationTokens) -> None:
        super().__init__()
        self.model, self.tokens = model, tokens
        self.k, self.schedule = model.k, model.schedule
        self.n_tokens = tokens.n_relations + 1
        self._hook = TembHook()
        model.backbone.time_mlp.register_forward_hook(self._hook)

    def _split(self, z, batch: int):
        if z is not None and z.shape[-1] == self.k + self.n_tokens:
            idx = z[..., self.k:].argmax(-1)
            vec = self.tokens.table(idx.reshape(-1))
            if vec.shape[0] == 1:
                vec = vec.expand(batch, -1)
            return z[..., : self.k], vec
        return z, self.tokens.none()

    def eps_hat(self, x_t, t, z=None):
        z, self._hook.vec = self._split(z, x_t.shape[0])
        try:
            return self.model.eps_hat(x_t, t, z)
        finally:
            self._hook.vec = None


class TokenTransport(nn.Module):
    """Stands in for A z + b_c: returns z_S unchanged, followed by the one-hot relation."""

    def __init__(self, n_relations: int) -> None:
        super().__init__()
        self.n_tokens = n_relations + 1
        self.relation_emb = True                       # adapt() passes the relation when set

    def forward(self, z_s, relation=None):
        assert relation is not None, "the transport-free arm needs the relation"
        oh = torch.nn.functional.one_hot(relation.reshape(-1).long(), self.n_tokens).to(z_s.dtype)
        return torch.cat([z_s, oh.expand(z_s.shape[0], -1)], dim=-1)


def load_for_eval(path, dev, load_checkpoint):
    """Rebuild the arm from its own checkpoint: the basis model, encoder and config through the
    usual loader, then the EMA tokens."""
    m, e, _, c, step, used_ema = load_checkpoint(str(path), dev)
    sd = torch.load(path, map_location=dev, weights_only=False)
    meta = sd["rel_tokens_meta"]
    tokens = RelationTokens(meta["n_relations"], meta["temb_dim"]).to(dev)
    tokens.load_state_dict(sd["ema_rel_tokens"] if used_ema else sd["rel_tokens"])
    tokens.eval()
    assert sd["rebuttal_arm"] in TFREE_ARMS, sd["rebuttal_arm"]
    return TokenScoreModel(m, tokens).eval(), e, TokenTransport(meta["n_relations"]), c, step, used_ema


# ---- training, verification and the step-1 check ----

def _split_tokens(sd: dict) -> tuple[dict, dict]:
    rest = {k: v for k, v in sd.items() if not k.startswith(TOKEN_PREFIX)}
    tok = {k[len(TOKEN_PREFIX):]: v for k, v in sd.items() if k.startswith(TOKEN_PREFIX)}
    return rest, tok


def reference_arm(arm: str, seed: int) -> str:
    """The train_arm.py objective whose step 1 this arm reproduces exactly."""
    return REFERENCE[arm] if seed == HEADLINE_SEED else "meta"


def expected_init(seed: int, ta) -> dict:
    """Initial weights this seed must start from: the headline's at 12345; otherwise those
    every N2 arm of that seed started from (work/init_seed<S>.json)."""
    if seed == HEADLINE_SEED:
        audit = json.loads((ta.EXP / "work" / "config_audits" / "cifar_ds3.json").read_text())
        return audit["non_transport_initial_sha256"]
    rec = json.loads((HERE / "work" / f"init_seed{seed}.json").read_text(encoding="utf-8"))
    assert rec["seed"] == seed, rec
    return rec["initial_sha256"]


def verify(arm, cfg, torch_, loop, mt, ta) -> dict:
    """CPU: initial weights, exact step-1 equality with the matched arm, RNG position, and
    gradient scope."""
    from domains.cifar100 import load_cifar100
    from episodes.domainshift import DomainShiftLoader, load_domainshift

    dev = torch.device("cpu")
    split = load_domainshift(cfg.episodes.domainshift_path)
    loader = DomainShiftLoader(load_cifar100(), split, "train", device=dev,
                               enc_source_images=cfg.episodes.enc_source_images,
                               query_batch=cfg.episodes.query_batch,
                               k_shots=cfg.episodes.k_shots, seed=cfg.global_seed)
    cfg.model.n_relations = len(split.config.corruptions)   # as loop.train sets it
    torch.manual_seed(cfg.global_seed)
    model, enc, tr = loop.build(cfg, dev)
    tokens = attach(model, cfg.model.n_relations)
    rest, tok = _split_tokens(model.state_dict())
    want = expected_init(cfg.global_seed, ta)
    h = ta.hash_state
    assert h(enc) == want["encoder"], "encoder init differs"
    class _SD:                                                # hash the basis model alone
        def __init__(self, sd): self._sd = sd
        def state_dict(self): return self._sd
    assert h(_SD(rest)) == want["model"], "model init differs"
    assert all(float(v.abs().sum()) == 0.0 for v in tok.values()), "tokens do not start at zero"
    report = {"seed": cfg.global_seed, "initial_weights_match": True, "tokens_start_at_zero": True,
              "token_parameters": sum(p.numel() for p in tokens.parameters()),
              "transport_parameters_meta": tr.A.weight.numel() + tr.bias_table.weight.numel()}

    batch = loader.sample()
    ref_arm = reference_arm(arm, cfg.global_seed)
    torch.manual_seed(0)
    ref = ta.make_step(ref_arm, mt, torch)(model, enc, tr, batch, cfg)
    ref_rng = torch.get_rng_state()
    torch.manual_seed(0)
    mine = make_step(arm, mt)(model, enc, tr, batch, cfg)
    assert torch.equal(torch.get_rng_state(), ref_rng), "random-number position differs after step"
    for key in ("L_meta", "L_src", "L_tgt", "L_trans", "L_z", "|z_S|", "|z_enc_T|"):
        assert mine.metrics[key] == ref.metrics[key], (key, mine.metrics[key], ref.metrics[key])
    assert torch.equal(mine.loss, ref.loss)
    report["step1_equal_to"] = ref_arm
    report["step1_loss"] = mine.loss.item()

    for m in (model, enc, tr):
        m.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    make_step(arm, mt)(model, enc, tr, batch, cfg).loss.backward()

    def touched(params) -> bool:
        return any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params)

    base_params = [p for n, p in model.named_parameters() if not n.startswith(TOKEN_PREFIX)]
    got = {"encoder": touched(enc.parameters()), "backbone": touched(base_params),
           "tokens": touched(tokens.parameters()), "transport": touched(tr.parameters())}
    assert got == {"encoder": True, "backbone": True, "tokens": True, "transport": False}, got
    g = tokens.table.weight.grad
    rel = int(batch.relation.reshape(-1)[0])
    used_rows = {i for i in range(g.shape[0]) if float(g[i].abs().sum()) > 0}
    assert used_rows == {rel, tokens.none_index}, (used_rows, rel)
    report["grad_scope"] = got
    report["token_rows_with_gradient"] = sorted(used_rows)
    return report


def train_main(a) -> None:
    sys.path.insert(0, str(HERE))
    import train_arm as ta
    if a.seed != HEADLINE_SEED:
        assert a.arm == "tfree", "extra seeds exist for meta only, so only tfree has a matched pair"
    out = Path(a.out).resolve()
    cfg, torch_, loop, mt, job = ta.configure(a.arm, a.steps, a.device, out, a.seed)
    init = ta.initial_hashes(cfg, torch, loop)
    assert init == expected_init(a.seed, ta), f"initial weights differ from seed {a.seed}'s record"
    matched = reference_arm(a.arm, a.seed)
    proof = {"arm": a.arm, "objective": OBJECTIVE[a.arm], "matched_to": matched,
             "engine": "legacy", "headline_job": "cifar_ds3", "seed": cfg.global_seed,
             "initial_sha256_match": ("headline" if a.seed == HEADLINE_SEED
                                      else f"work/init_seed{a.seed}.json"),
             "initial_sha256": init,
             "config": dataclasses.asdict(cfg), "steps_override": a.steps,
             "device_override": a.device}
    if a.verify:
        proof["verify"] = verify(a.arm, cfg, torch, loop, mt, ta)
        print(json.dumps(proof["verify"], indent=2))
        vname = f"verify_{a.arm}" + ("" if a.seed == HEADLINE_SEED else f"_seed{a.seed}")
        (out / f"{vname}.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
        return

    original_build = loop.build

    def build(cfg_, device):
        model, encoder, transport = original_build(cfg_, device)
        attach(model, cfg_.model.n_relations)
        return model, encoder, transport

    def save(path, step, cfg_, model, encoder, transport, opt, ema):
        conf = dataclasses.asdict(cfg_)
        conf["model"]["transport_kind"] = "linear"
        msd, tok = _split_tokens(model.state_dict())
        ema_model, ema_tok = _split_tokens(ema.shadow[0])
        torch.save({"step": step, "config": conf, "rebuttal_arm": a.arm,
                    "objective": OBJECTIVE[a.arm], "matched_to": matched,
                    "model": msd, "encoder": encoder.state_dict(),
                    "transport": transport.state_dict(), "rel_tokens": tok,
                    "rel_tokens_meta": {"n_relations": model.rel_tokens.n_relations,
                                        "temb_dim": model.rel_tokens.temb_dim,
                                        "none_index": model.rel_tokens.none_index},
                    "optimizer": opt.state_dict(),
                    "ema": [ema_model, ema.shadow[1], ema.shadow[2]], "ema_rel_tokens": ema_tok},
                   path)

    loop.build = build
    loop.save_checkpoint = save
    loop.meta_step = make_step(a.arm, mt)
    (out / f"train_{cfg.run_name}.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"ARM {a.arm}: {OBJECTIVE[a.arm]} | matched to {matched} | steps "
          f"{cfg.train.steps} | seed {cfg.global_seed}", flush=True)
    loop.train(cfg)


def run_name(arm: str, seed: int) -> str:
    return f"rebuttal_{arm}" + ("" if seed == HEADLINE_SEED else f"_seed{seed}")


def checkstep1(arm: str, work: Path, seed: int = HEADLINE_SEED) -> None:
    """GPU: step 1 of this arm against step 1 of an existing run with the same weights,
    episode and noise. At seed 12345 that is `notgt` (E1), whose L_meta is also compared for
    tfree_notgt; at an extra seed it is `meta` at that seed (N2), whose L_meta tfree shares."""
    ck = work / "checkpoints"
    name = run_name(arm, seed)
    ref_name = "rebuttal_notgt" if seed == HEADLINE_SEED else f"rebuttal_meta_seed{seed}"
    mine = json.loads((ck / f"{name}_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ref = json.loads((ck / f"{ref_name}_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert mine["step"] == ref["step"] == 1, (mine["step"], ref["step"])
    same_objective = (arm == "tfree_notgt") or seed != HEADLINE_SEED
    keys = STEP1_KEYS + (("L_meta",) if same_objective else ())
    gaps = {k: abs(mine[k] - ref[k]) for k in keys}
    print(f"step-1 gaps against {ref_name}: {json.dumps(gaps)}")
    if arm == "tfree":   # meta's objective from the shared components (lam from the config)
        cfgd = json.loads((work / f"train_{name}.json").read_text())["config"]["train"]
        want = (mine["L_src"] + cfgd["lambda_tgt"] * mine["L_tgt"]
                + cfgd["lambda_trans"] * mine["L_trans"] + cfgd["lambda_z"] * mine["L_z"])
        print(f"L_meta {mine['L_meta']!r} against components {want!r}")
        assert abs(mine["L_meta"] - want) < 1e-4 * max(1.0, abs(want)), "L_meta is not meta's objective"
    assert max(gaps.values()) == 0.0, f"step 1 differs from {ref_name}"
    print(f"exact step-1 match: same weights, episode and noise as {ref_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", choices=TFREE_ARMS + ("checkstep1",))
    ap.add_argument("check_arm", nargs="?", choices=TFREE_ARMS)
    ap.add_argument("--steps", type=int, default=None, help="override, smoke tests only")
    ap.add_argument("--device", default=None, help="override, smoke tests only")
    ap.add_argument("--out", default=str(HERE / "work"))
    ap.add_argument("--verify", action="store_true", help="CPU checks, then exit")
    ap.add_argument("--seed", type=int, default=HEADLINE_SEED,
                    help="training seed; 23456 / 34567 pair tfree with the N2 meta runs")
    a = ap.parse_args()
    if a.arm == "checkstep1":
        checkstep1(a.check_arm, Path(a.out), a.seed)
        return
    train_main(a)


if __name__ == "__main__":
    main()

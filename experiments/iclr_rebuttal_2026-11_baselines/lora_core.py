"""LoRA adapters and the adapter training loop, independent of which engine supplies the model.

Copied from lora_cifar.py (whose CIFAR-100 results are recorded) with the logic unchanged. The
only difference is that q_sample and denoising_loss are passed in, because the CIFAR engine
(engines/current) and the main repository (used by the benchmarks) both define packages named
`adaptation`, `diffusion` and `models`, and one process must import only one of them.

    y = W x + (alpha / r) * Up(Down(x)), alpha = r (scale 1); Down has the base kernel, stride and
    padding, Up is 1x1 (or a Linear) initialised to zero, so the wrapped model starts exactly at
    the base model. Adapters go on every Conv2d and Linear of `model.backbone` and on
    `model.base_head`; the basis head is never wrapped.
"""
from __future__ import annotations

import copy
import math
import time

import torch
from torch import nn


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float):
        super().__init__()
        assert base.groups == 1, "grouped convolution not expected in this backbone"
        self.base = base
        self.down = nn.Conv2d(base.in_channels, rank, base.kernel_size, base.stride,
                              base.padding, base.dilation, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


def is_adapter_key(k: str) -> bool:
    return ".down." in k or ".up." in k


def attach_lora(model, rank: int, alpha: float | None = None):
    """A deep copy of the score model with adapters on backbone + base head. Returns the copy,
    its adapter parameters and the number of wrapped layers; every original weight is frozen."""
    alpha = float(rank if alpha is None else alpha)
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    targets = []
    for root_name, root in (("backbone", m.backbone), ("", m)):
        for name, mod in list(root.named_modules()):
            if root_name == "" and name != "base_head":
                continue
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                targets.append((root, name))
    n_wrapped = 0
    for root, name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        base = getattr(parent, attr)
        wrap = LoRAConv2d(base, rank, alpha) if isinstance(base, nn.Conv2d) else LoRALinear(base, rank, alpha)
        wrap.to(next(base.parameters()).device)
        setattr(parent, attr, wrap)
        n_wrapped += 1
    params = [p for n, p in m.named_parameters() if is_adapter_key(n)]
    for p in params:
        p.requires_grad_(True)
    assert all(not p.requires_grad for n, p in m.named_parameters() if not is_adapter_key(n)), \
        "a base weight is trainable"
    assert not any(isinstance(x, (LoRAConv2d, LoRALinear)) for x in m.basis_head.modules())
    return m, params, n_wrapped


def lora_train(model, z, tgt, rank, lr, max_steps, snap_steps, noise_batch, weighting,
               gen, dropout_seed, dev, q_sample, denoising_loss):
    """Train adapters to max_steps; return {step: adapter state} for each snap step and the
    adaptation seconds to reach it. Mirrors adaptation.coordinate.full_finetune line for line
    (noise batch, (t, eps) stream, dropout on, Adam, loss weighting, gamma 5) except that only
    adapter parameters are optimised and z is the variant's fixed coordinate."""
    torch.manual_seed(dropout_seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(dropout_seed)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    m, params, n_wrapped = attach_lora(model, rank)
    m.train()
    opt = torch.optim.Adam(params, lr=lr)
    n = int(tgt.shape[0])
    zb = None
    snaps, secs, losses = {}, {}, []

    def snap(step):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        secs[step] = time.perf_counter() - t0
        snaps[step] = {k: v.detach().clone() for k, v in m.state_dict().items() if is_adapter_key(k)}

    if 0 in snap_steps:
        snap(0)
    for step in range(1, max_steps + 1):
        reps = max(1, noise_batch // n)
        x0 = tgt.repeat(reps, *([1] * (tgt.dim() - 1)))
        nb = q_sample(m.schedule, x0, generator=gen)
        if zb is None or zb.shape[0] != x0.shape[0]:
            zb = z.unsqueeze(0).expand(x0.shape[0], -1)
        pred = m.eps_hat(nb.x_t, nb.t, zb)
        loss = denoising_loss(nb.eps, pred, nb.t, m.schedule, weighting, 5.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step in snap_steps:
            snap(step)
    m.eval()
    n_params = sum(p.numel() for p in params)
    return m, snaps, secs, losses, n_params, n_wrapped


def load_snap(m, state) -> None:
    missing = m.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    assert all(not is_adapter_key(k) for k in missing.missing_keys)

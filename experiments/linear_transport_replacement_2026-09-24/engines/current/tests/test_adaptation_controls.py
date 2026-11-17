"""Regression checks for no-target demographic control strategies.

Run with::

    python -m tests.test_adaptation_controls
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from adaptation.budget import AdaptBudget
from adaptation.coordinate import adapt


class RecordingEncoder:
    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.inputs.append(x)
        return x.mean(0)


class AddOneTransport:
    relation_emb = None

    def __call__(self, z: torch.Tensor, relation) -> torch.Tensor:
        return z + 1.0


def main() -> int:
    src = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    empty_target = torch.empty((0, 2))
    batch = SimpleNamespace(
        src_support=src,
        tgt_support=empty_target,
        relation=torch.tensor(0),
    )
    encoder = RecordingEncoder()
    transport = AddOneTransport()
    budget = AdaptBudget(steps=25)

    reuse = adapt("source_reuse_no_refine", SimpleNamespace(k=2), encoder,
                  transport, batch, budget)
    expected_source = src.mean(0)
    assert torch.equal(reuse.z, expected_source)
    assert reuse.steps_taken == 0

    transported = adapt("transport_no_refine", SimpleNamespace(k=2), encoder,
                        transport, batch, budget)
    assert torch.equal(transported.z, expected_source + 1.0)
    assert transported.steps_taken == 0

    relation_only = adapt("relation_only", SimpleNamespace(k=2), encoder,
                          transport, batch, budget)
    assert torch.equal(relation_only.z, torch.ones_like(expected_source))
    assert relation_only.steps_taken == 0

    # All three controls must be valid with K_T=0, and the encoder must only have seen
    # source tensors. This catches accidental target-only encoding or refinement.
    assert all(x.data_ptr() == src.data_ptr() for x in encoder.inputs)
    target = torch.tensor([[5.0, 6.0]])
    target_batch = SimpleNamespace(src_support=src, tgt_support=target,
                                   relation=torch.tensor(0))
    target_encoder = RecordingEncoder()
    target_only = adapt("target_only", torch.nn.Linear(2, 2), target_encoder,
                        transport, target_batch, AdaptBudget(steps=0))
    assert torch.equal(target_only.z, target.mean(0))
    assert len(target_encoder.inputs) == 1
    assert target_encoder.inputs[0].data_ptr() == target.data_ptr()
    print("3 / 3 no-target adaptation control checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

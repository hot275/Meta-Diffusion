"""Scientific invariants of the isolated Office semantic-repair experiment."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/meta_diffusion_officehome_crc/scripts"))
from semantic_repair_common import load_data
from train_office_semantic_repair import FeatureEncoder
from evaluate_office_semantic_repair import guided_eps


def main():
    torch.manual_seed(7)
    encoder = FeatureEncoder()
    x = torch.randn(16, 384)
    assert torch.allclose(encoder(x), encoder(x[torch.randperm(16)]), atol=1e-7)
    assert encoder(x[:1]).shape == (16,)
    encoder(x).square().sum().backward()
    assert encoder.net[0].weight.grad.abs().sum() > 0
    try:
        load_data("test")
    except ValueError:
        pass
    else:
        raise AssertionError("Test tasks must be inaccessible")

    class Toy:
        def eps_hat(self, x, t, z):
            return x + z[:, :1, None, None]

    xx, tt = torch.randn(2, 1, 2, 2), torch.zeros(2, dtype=torch.long)
    z, null = torch.tensor([3.0]), torch.tensor([1.0])
    assert torch.allclose(guided_eps(Toy(), z, null, 1)(xx, tt), xx + 3)
    assert torch.allclose(guided_eps(Toy(), z, null, 2)(xx, tt), xx + 5)
    assert torch.allclose(guided_eps(Toy(), null, null, 3)(xx, tt), xx + 1)
    print("Semantic-repair invariants passed: set permutation, gradients, test exclusion, CFG arithmetic")


if __name__ == "__main__":
    main()

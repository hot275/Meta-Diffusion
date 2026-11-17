from __future__ import annotations
import torch
from torch import Tensor, nn

class LinearTransport(nn.Module):
    """z_T = A z_S + b_c: one shared matrix, one bias per relation.

    A is shared across relations and the bias is not, which is the natural reading of
    "a linear map" for a family of relations; the alternative, a separate A per relation,
    would give this arm more parameters than the nonlinear map it is compared against.
    A starts at the identity and b at zero, so this too begins at reuse.
    """

    def __init__(self, k: int = 16, n_relations: int | None = None, **_) -> None:
        super().__init__()
        self.k = int(k)
        self.n_relations = n_relations
        self.out_moments = False
        n = 1 if n_relations is None else int(n_relations)
        self.relation_emb = nn.Embedding(n, self.k) if n_relations is not None else None
        self.A = nn.Linear(self.k, self.k, bias=False)
        self.bias_table = nn.Embedding(n, self.k)
        with torch.no_grad():
            self.A.weight.copy_(torch.eye(self.k))
        nn.init.zeros_(self.bias_table.weight)

    def _index(self, z_s: Tensor, relation: Tensor | None) -> Tensor:
        if self.n_relations is None:
            return torch.zeros(z_s.shape[0], device=z_s.device, dtype=torch.long)
        if relation is None:
            raise ValueError("this transport is indexed by relation; a relation id is required")
        if relation.dim() == 0:
            relation = relation.expand(z_s.shape[0])
        return relation

    def delta(self, z_s: Tensor, relation: Tensor | None = None) -> Tensor:
        """The increment alone, so that this arm reports |dz| on the same axis as the others."""
        return self.forward(z_s, relation) - z_s

    def forward(self, z_s: Tensor, relation: Tensor | None = None) -> Tensor:
        z, squeeze = (z_s.unsqueeze(0), True) if z_s.dim() == 1 else (z_s, False)
        if z.shape[-1] != self.k:
            raise ValueError(f"z_S should have dimension {self.k}, got {z.shape[-1]}")
        out = self.A(z) + self.bias_table(self._index(z, relation))
        return out.squeeze(0) if squeeze else out

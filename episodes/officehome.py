"""Office-Home Product-to-Clipart semantic-task episodes."""
from __future__ import annotations
import os

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import Tensor


@dataclass(frozen=True)
class OfficeBatch:
    src_support: Tensor
    src_query: Tensor
    tgt_support: Tensor
    tgt_query: Tensor
    relation: Tensor
    provenance: dict


def effective64_microbatches(batch: OfficeBatch) -> tuple[OfficeBatch, OfficeBatch]:
    """Two 32-observation views of one fixed 16+20-query Office episode.

    Each view uses all 16 source-query images and 16 target-query images. The
    second target view includes the four images omitted by the first, so all
    20 target-query images contribute to the optimiser update. Calling
    meta_step separately on the views samples independent diffusion
    timesteps/noise: 2 * (16 + 16) = 64 stochastic training observations,
    although there are 36 distinct underlying query images.
    """
    if batch.src_query.shape[0] != 16 or batch.tgt_query.shape[0] != 20:
        raise ValueError("Office effective-64 accumulation requires 16 source and 20 target queries")
    perm = torch.randperm(20, device=batch.tgt_query.device)
    first = perm[:16]
    second = torch.cat((perm[16:], perm[:12]))
    if torch.unique(torch.cat((first, second))).numel() != 20:
        raise AssertionError("The two target microbatches must cover all 20 target queries")
    return tuple(
        OfficeBatch(batch.src_support, batch.src_query, batch.tgt_support,
                    batch.tgt_query.index_select(0, indices), batch.relation,
                    {**batch.provenance, "microbatch": number})
        for number, indices in enumerate((first, second))
    )


def load_officehome_split(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if len(data.get("class_names", [])) != 65:
        raise ValueError(f"{path} is not the frozen Office-Home manifest")
    return data


class OfficeHomeLoader:
    def __init__(self, split: dict, which: str, device="cuda", image_size=64, seed=0):
        self.split, self.which = split, which
        self.device, self.image_size = torch.device(device), int(image_size)
        self.rng = np.random.default_rng(seed)
        self.fids = list(split["split"][which])
        self.k_shots = (10,) if which == "train" else (1, 5, 10)
        self.records = []
        self.images = self._load_images()
        self.id_to_i = {r[0]: i for i, r in enumerate(self.records)}

    def _load_images(self):
        size = self.image_size + (8 if self.image_size >= 64 else 4)
        base = Path(os.environ.get("META_DIFF_DATA_ROOT", "data"), "officehome_mirror")
        ims = []
        for shard in sorted(base.glob("*.parquet")):
            records = pq.read_table(shard, columns=["image", "domain", "label"]).to_pylist()
            for row, rec in enumerate(records):
                im = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
                w, h = im.size; scale = size / min(w, h)
                im = im.resize((round(w*scale), round(h*scale)), Image.Resampling.BICUBIC)
                left=(im.width-size)//2; top=(im.height-size)//2
                ims.append(np.asarray(im.crop((left, top, left+size, top+size)), dtype=np.uint8))
                self.records.append((f"{shard.name}:{row}", rec["domain"], int(rec["label"])))
        return torch.from_numpy(np.stack(ims)).to(self.device)

    def _fetch(self, ids, augment=False):
        idx = torch.tensor([self.id_to_i[x] for x in ids], device=self.device)
        x = self.images.index_select(0, idx).permute(0,3,1,2)
        margin = x.shape[-1] - self.image_size
        if augment and margin:
            oy = int(self.rng.integers(margin+1)); ox = int(self.rng.integers(margin+1))
        else:
            oy = ox = margin // 2
        x = x[:, :, oy:oy+self.image_size, ox:ox+self.image_size]
        if augment and self.rng.random() < .5:
            x = x.flip(-1)
        return x.float().div_(127.5).sub_(1.0)

    def sample(self, k_shot=None, condition=None):
        cls = condition or self.fids[int(self.rng.integers(len(self.fids)))]
        k = int(k_shot if k_shot is not None else self.rng.choice(self.k_shots))
        pools = self.split["pools"].get(f"{self.which}:{cls}")
        if self.which == "train":
            label = self.split["class_names"].index(cls)
            prod = [r[0] for r in self.records if r[1] == "Product" and r[2] == label]
            clip = [r[0] for r in self.records if r[1] == "Clipart" and r[2] == label]
            po = self.rng.permutation(prod).tolist(); co = self.rng.permutation(clip).tolist()
            pools = {"product_query": po[:16], "product_support_pool": po[16:],
                     "clipart_query": co[:20], "clipart_support_order": co[20:]}
        if pools is None:
            raise ValueError(f"no frozen pools for {self.which}:{cls}")
        ss = self.rng.choice(pools["product_support_pool"], 16, replace=False).tolist()
        aug = self.which == "train"
        return OfficeBatch(
            self._fetch(ss, aug), self._fetch(pools["product_query"], aug),
            self._fetch(pools["clipart_support_order"][:k], aug), self._fetch(pools["clipart_query"], aug),
            torch.tensor(0, device=self.device, dtype=torch.long),
            {"condition": cls, "k": k, "split": self.which,
             "source_support_ids": ss,
             "source_query_ids": list(pools["product_query"]),
             "target_support_ids": list(pools["clipart_support_order"][:k]),
             "target_query_ids": list(pools["clipart_query"])},
        )

    def sample_many(self, n, k_shot=None):
        return [self.sample(k_shot) for _ in range(n)]

    def __len__(self):
        return len(self.fids) * len(self.k_shots)

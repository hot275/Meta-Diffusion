"""Audit the completed pilot's separation, pairing and numerical validity."""
from __future__ import annotations
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "officehome/semantic_repair_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    manifest = read(ROOT / "officehome/manifests/officehome_manifest.json")
    cache = torch.load(OUT / "cache/train_val_dino64.pt", map_location="cpu", weights_only=True)
    train = set(manifest["split"]["train"])
    val = set(manifest["split"]["val"])
    test = set(manifest["split"]["test"])
    assert set(cache["classes"]) == train | val
    assert not set(cache["classes"]) & test
    checks = {"feature_cache_excludes_test": True}
    arms = ("cnn_continue", "dino", "dino_semantic", "dino_semantic_cfg")
    reference = None
    for arm in arms:
        folder = OUT / "pilot" / arm
        settings = read(folder / "settings.json")
        assert set(settings["train_classes"]) == train
        assert settings["effective_query_observations"] == 64
        assert read(folder / "complete.json")["steps"] == 2000
        result = read(folder / "validation/metrics.json")
        rows = result["rows"]
        assert {r["class"] for r in rows} == val
        mapping = {}
        for row in rows:
            p = row["provenance"]
            assert p["split"] == "val" and p["condition"] == row["class"]
            assert not set(p["target_support_ids"]) & set(p["target_query_ids"])
            assert not set(p["source_support_ids"]) & set(p["source_query_ids"])
            if row["route"] == "correct_transport" and row["guidance"] == 1:
                mapping[(row["class"], row["repeat"])] = (p, row["seed"])
            x = torch.load(folder / "validation" / row["sample_path"], map_location="cpu", weights_only=True)
            assert x.shape == (32, 3, 64, 64) and torch.isfinite(x).all()
        if reference is None:
            reference = mapping
        else:
            assert mapping == reference, "Support or noise mismatch across arms"
        checks[arm] = dict(rows=len(rows), paired_classes=len(mapping), samples_finite=True,
                           query_support_disjoint=True, train_classes_only=True)
    result = dict(status="PASS", checks=checks)
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

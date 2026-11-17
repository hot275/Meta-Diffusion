"""Independent completeness/provenance audit for finished frozen-model diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OFFICE_ROOT = REPO / "experiments/meta_diffusion_officehome_crc/officehome"
OFFICE = OFFICE_ROOT / "priority_diagnostics_v1"
CIFAR = REPO / "artifacts/cifar_priority7_v1"
OUT = REPO / "artifacts/cifar_office_priority_diagnostics_v1/base_audit.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite(obj):
    if isinstance(obj, dict): return all(finite(v) for v in obj.values())
    if isinstance(obj, list): return all(finite(v) for v in obj)
    if isinstance(obj, (int,float)): return math.isfinite(obj)
    return True


def main():
    oc = load(OFFICE / "config.json")
    cc = load(CIFAR / "config.json")
    assert digest(Path(oc["checkpoint"])) == oc["checkpoint_sha256"]
    assert digest(OFFICE_ROOT / "manifests/officehome_manifest.json") == oc["manifest_sha256"]
    assert digest(Path(cc["checkpoint"])) == cc["checkpoint_sha256"]
    assert digest(Path(cc["split"])) == cc["split_sha256"]
    assert (oc["samples"],oc["ddim_steps"],oc["retrieval_repeats"]) == (96,50,20)
    assert (cc["generation_samples"],cc["ddim_steps"],cc["retrieval_repeats"]) == (96,50,20)
    result = {"office":{}, "cifar":{}, "checkpoint_hashes_match":True,
              "support_query_disjoint":True, "finite_metrics":True}
    ret = load(OFFICE / "transported_retrieval.json")
    assert len(ret["rows"]) == 80
    assert {r["route"] for r in ret["rows"]} == {
        "source_direct","correct_transport","wrong_source_transport","relation_only"}
    assert {r["repeat"] for r in ret["rows"]} == set(range(20))
    assert all(len(r["classes"]) == 10 for r in ret["rows"])
    for which, n in (("train",45),("test",10)):
        g = load(OFFICE / f"direct_target_{which}.json")
        t = load(OFFICE / f"timestep_{which}.json")
        assert len(g["rows"]) == n and len(t["rows"]) == 5*n
        assert {r["bin"] for r in t["rows"]} == set(range(5))
        assert all(r["n_images"] == 20 for r in t["rows"])
        for r in g["rows"]:
            assert r["generated_n"] == 96 and r["query_n"] == 20
            assert not set(r["target_support_ids"]) & set(r["query_ids"])
        assert finite(g["summary"]) and finite(t["summary"])
        result["office"][which] = {"classes":n,"generation_samples_per_class":96,
                                   "queries_per_class":20,"time_bins":5}
    for which, n in (("train",60),("test",20)):
        for rel in ("gaussian_blur","gaussian_noise","contrast"):
            ret = load(CIFAR / f"retrieval_{which}_{rel}.json")
            tim = load(CIFAR / f"timestep_{which}_{rel}.json")
            gen = load(CIFAR / f"direct_target_{which}_{rel}.json")
            assert len(ret["rows"]) == 80 and len(tim["rows"]) == 5*n and len(gen["rows"]) == n
            assert {r["repeat"] for r in ret["rows"]} == set(range(20))
            assert {r["bin"] for r in tim["rows"]} == set(range(5))
            assert all(r["n_images"] == 50 for r in tim["rows"])
            for r in gen["rows"]:
                assert r["generated_n"] == 96 and r["target_support_n"] == 200 and r["target_query_n"] == 50
                assert not set(r["target_support_ids"]) & set(r["target_query_ids"])
            assert finite(ret["summary"]) and finite(tim["summary"]) and finite(gen["summary"])
            result["cifar"][f"{which}/{rel}"] = {"classes":n,"generation_samples_per_class":96,
                                                 "support_per_class":200,"queries_per_class":50,"time_bins":5}
    result["status"] = "PASS"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"PASS {OUT}")


if __name__ == "__main__": main()

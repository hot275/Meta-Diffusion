"""CPU-only cross-domain class retrieval before/after the 16D projection."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
OUT = ROOT / "officehome/semantic_repair_v1"


def main():
    cache = torch.load(OUT / "cache/train_val_dino64.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((ROOT / "officehome/manifests/officehome_manifest.json").read_text())
    state = torch.load(OUT / "dino_initialization.pt", map_location="cpu", weights_only=True)["encoder"]
    net = torch.nn.Sequential(torch.nn.Linear(384, 256), torch.nn.SiLU(), torch.nn.Linear(256, 16))
    net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()})
    representations = [("DINO_384", lambda x: x), ("distilled_16_initialization", net)]
    for checkpoint in sorted((OUT / "pilot").glob("dino*/step2000.pt")):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        projected = torch.nn.Sequential(torch.nn.Linear(384, 256), torch.nn.SiLU(), torch.nn.Linear(256, 16))
        projected.load_state_dict({k.removeprefix("net."): v for k, v in saved["ema"][1].items()})
        representations.append((saved["arm"] + "_EMA", projected))
    rows = []
    with torch.no_grad():
        for which in ("train", "val"):
            classes = manifest["split"][which]
            features = []
            for domain in ("Product", "Clipart"):
                protos = []
                for c in classes:
                    lab = manifest["class_names"].index(c)
                    idx = [i for i, (l, d) in enumerate(zip(cache["labels"], cache["domains"])) if l == lab and d == domain]
                    protos.append(cache["dino"][idx].mean(0))
                features.append(torch.stack(protos))
            for name, transform in representations:
                src, tgt = [F.normalize(transform(f), dim=1) for f in features]
                sim = src @ tgt.T
                ranks = (sim > sim.diag()[:, None]).sum(1) + 1
                rows.append(dict(split=which, representation=name, classes=classes,
                                 top1=float((sim.argmax(1) == torch.arange(len(classes))).float().mean()),
                                 median_rank=float(torch.quantile(ranks.float(), .5)), ranks=ranks.tolist()))
    result = dict(note="Diagnostic retrieval with development-class centroids only; distilled head is a proxy for old coordinates, not the CNN itself; not a generation metric", rows=rows)
    (OUT / "representation_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

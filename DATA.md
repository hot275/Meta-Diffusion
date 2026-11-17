# Datasets

All datasets are public. None is redistributed here. Set `META_DIFF_DATA_ROOT` to an absolute path;
the layout below is relative to it unless a dedicated variable is named.

| Dataset | Used in | Expected location | Source |
|---|---|---|---|
| Gaussian mixtures | Section 5.1, Appendix B | none (generated from a seed) | none |
| CIFAR-100 | Section 5.2, Appendices C, F, I.1 to I.3, I.5 | `cifar-100-python/` (or `CIFAR100_ROOT`) | the Python version from https://www.cs.toronto.edu/~kriz/cifar.html |
| Office-Home | Section 5.3, Appendices D, F, I.4 | `officehome_mirror/*.parquet` | the three parquet shards of the Hugging Face dataset `flwrlabs/office-home` |
| DomainNet | Appendices I.4, I.6, I.7 | `domainnet/` | the cleaned release listed at http://ai.bu.edu/M3SDA/ |
| miniImageNet | Appendix I.4 | `miniimagenet/` | the Hugging Face dataset `timm/mini-imagenet` |
| ChestX-ray14 | Appendix E | `chestxray14/` (or `CHESTXRAY_ROOT`) | `python scripts/fetch_cxr.py` |
| Fitzpatrick17k | Appendix E | `fitzpatrick17k/` (or `FITZPATRICK_ROOT`) | `python scripts/fetch_fitz.py` |
| PathMNIST (64 px) | Appendix E | `pathmnist/pathmnist_64.npz` | MedMNIST, Zenodo record 10519652 |

## CIFAR-100

Unpack the archive so that `cifar-100-python/train`, `test` and `meta` exist. The class splits and
the corrupted-domain definitions are fixed in `artifacts/cifar100_split.json` and
`artifacts/cifar100_domainshift*.json`; nothing has to be prepared.

## Office-Home

Place the three shards `train-0000{0,1,2}-of-00003.parquet` in `officehome_mirror/`. The class
split, the pools and the checksums of the shards are in
`experiments/meta_diffusion_officehome_crc/officehome/manifests/officehome_manifest.json`. That
manifest can be rebuilt with

```bash
python experiments/meta_diffusion_officehome_crc/scripts/prepare_manifests.py
```

## DomainNet

```bash
bash experiments/iclr_rebuttal_2026-11_data/scripts/download_domainnet.sh
```

downloads the cleaned release for Real, Clipart, Painting and Sketch into `domainnet/_download/`.
Extract the images to `domainnet/extracted/`, then audit and build the cache:

```bash
python -I experiments/iclr_rebuttal_2026-11_data/scripts/domainnet_audit.py
```

```bash
python -I experiments/iclr_rebuttal_2026-11_data/scripts/domainnet_manifest.py
```

The frozen manifest `experiments/iclr_rebuttal_2026-11_data/manifests/domainnet_manifest.json` lists
the selected images, the class-disjoint split, the held-out pools and the checksum of each cache file
(`domainnet/cache/*.npz`). The loader compares a cache file with its recorded checksum before using
it. Image decoding and resizing can differ in the last bit between library versions; if a rebuilt
cache does not match, the comparison can be switched off with `META_DIFF_SKIP_CACHE_CHECK=1`, at the
cost of that guarantee.

## miniImageNet

```bash
bash experiments/iclr_rebuttal_2026-11_data/scripts/download_mini.sh <revision>
```

fetches the parquet shards of `timm/mini-imagenet` at the given revision, and

```bash
python -I experiments/iclr_rebuttal_2026-11_data/scripts/mini_build.py
```

builds the cache `miniimagenet/cache/miniimagenet_600_x72_x64.npz` and checks it against
`manifests/miniimagenet_timm_v1.json`. The class split is that of Ravi and Larochelle (64/16/20).

## ChestX-ray14 and Fitzpatrick17k

`scripts/fetch_cxr.py` and `scripts/fetch_fitz.py` download what is retrievable and record what
arrived. The splits used in the paper are fixed in `artifacts/chestxray_split_v2.json`,
`artifacts/fitzpatrick_split.json` and `experiments/meta_diffusion_final/manifests/`. Some
Fitzpatrick17k images are no longer served by their original hosts; the scripts report the missing
ones and the splits refer to images by content hash.

## PathMNIST

Download `pathmnist_64.npz` from the MedMNIST record and place it in `pathmnist/`. The folds and
pools are fixed in `experiments/meta_diffusion_officehome_crc/crc/manifests/pathmnist_manifest.json`.

## A note on the manifests

Paths inside the manifests are relative to `META_DIFF_DATA_ROOT`. The registry
`experiments/iclr_rebuttal_2026-11_data/manifests/MANIFEST.json` holds the checksum of each manifest
as shipped; the loaders refuse a manifest that differs from it.

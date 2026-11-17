# Meta-Diff: code for the experiments of the paper

Anonymised code for the submission "Bridging the Data Gap: Source-Informed Task-Space Transport for
Few-Shot Diffusion". It contains the library, the frozen copies of the library that the reported runs
used, every experiment script, the fixed splits and manifests, and the commands that produce each table
and figure. Datasets, checkpoints and result files are not included; the datasets are public and
`DATA.md` says where each one comes from.

## Layout

| Path | Content |
|---|---|
| `models/`, `diffusion/`, `episodes/`, `domains/`, `training/`, `adaptation/`, `evaluation/`, `runner/`, `config/`, `diagnostics/`, `baselines/`, `scripts/`, `tests/` | The library: set encoder, conditioned score model, samplers, episode construction, meta-training, adaptation routes, metrics, drivers and tests. `ALGORITHM.md` is the specification that the tests check. |
| `artifacts/` | Fixed class and image splits (CIFAR-100, ChestX-ray14, Fitzpatrick17k). |
| `experiments/linear_transport_replacement_2026-09-24/` | The runs of Sections 5.1 and 5.2 and Appendices B and C: two frozen copies of the library (`engines/current`, `engines/legacy`), the list of training jobs (`training_plan.json`) and the scripts that replay training and evaluation. |
| `experiments/gmm_boundary/` | The factorial Gaussian-mixture study of Appendix B: the copy of the library it ran with (`engine/`) and the script that computes its tables. |
| `experiments/meta_diffusion_officehome_crc/` | Office-Home (Section 5.3, Appendix D) and the histology preflight (Appendix E): scripts and frozen manifests. |
| `experiments/meta_diffusion_final/` | Configurations and folds of the Fitzpatrick17k study (Appendix E). |
| `experiments/additional_cifar_controls/` | The final-test episodes of CIFAR-100 and the matched controls of Appendix F. |
| `experiments/iclr_rebuttal_2026-11/` | Appendix I on CIFAR-100 and Office-Home: objective ablation, transport-free control, seeds, coordinate error, sampler steps, further relations, class-centroid analysis. |
| `experiments/iclr_rebuttal_2026-11_baselines/` | Appendix I.3 and I.5: official FSDM, LoRA and the CDM-inspired transplant. |
| `experiments/iclr_rebuttal_2026-11_benchmarks/` | Appendix I.4 and I.6: DomainNet and miniImageNet training, route evaluation, scoring, and the transport-free control on DomainNet. |
| `experiments/iclr_rebuttal_2026-11_data/` | Dataset preparation for DomainNet and miniImageNet, and their frozen manifests. |
| `tools/` | Set-up helpers: third-party code, evaluators, and a check of a fresh clone. |
| `REPRODUCE.md` | Which commands produce which table or figure. |
| `DATA.md` | Where each dataset comes from, where it is expected, how it is prepared. |
| `docs/CLI_REFERENCE.md` | The usage text of every command-line script. |

## Set-up

Python 3.11 or later (the results were produced with 3.12).

```bash
python -m venv .venv
```

```bash
. .venv/bin/activate
```

Install PyTorch for the local CUDA version from https://pytorch.org, then the remaining packages:

```bash
pip install -r requirements-experiments.txt
```

`requirements.txt` is the minimal set for the library and its tests (torch, numpy, matplotlib);
`requirements-experiments.txt` adds what the experiment scripts import, at the versions used.

Two more steps are needed once:

```bash
python tools/fetch_evaluators.py
```

```bash
bash tools/fetch_external.sh
```

The first downloads DINOv2-small and CLIP ViT-B/32, which are used only to score generated images; the
scripts read them offline from `.hf-office-crc/` inside the repository. The second clones the official
implementation of Few-Shot Diffusion Models, needed only for Appendix I.3 and I.5; that code has its
own requirements, listed in its repository, and was run in a separate environment.

Set the location of the datasets (an absolute path):

```bash
export META_DIFF_DATA_ROOT=/path/to/datasets
```

Individual datasets can be placed elsewhere with `CIFAR100_ROOT`, `FITZPATRICK_ROOT` and
`CHESTXRAY_ROOT`.

## Check a fresh clone

No dataset and no GPU are needed:

```bash
python tools/check_install.py
```

It compiles every file and runs the five dataset-free tests. With `--smoke` it also trains and
evaluates a very small Gaussian-mixture model on the CPU.

## Reproducing the results

`REPRODUCE.md` lists the commands for every table and figure, in the order in which they have to be
run. Most experiments train a model first (50,000 updates on one GPU for the image benchmarks) and
then evaluate it on fixed held-out episodes; evaluation scripts refuse to run when a checkpoint they
need is missing. All random seeds are fixed in the scripts and the plans.

## What is not here

- Datasets, model checkpoints, generated samples, result files and logs.
- The job-queue scripts used on the shared machine on which the experiments ran. The commands they
  issued are the ones listed in `REPRODUCE.md`.
- Version history: the repository has a single commit.

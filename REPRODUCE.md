# Reproducing the tables and figures

Commands are given from the repository root unless a `cd` precedes them. `python` is the interpreter
of the environment of `README.md`. Every script prints its options with `--help`; the usage text of
all of them is collected in `docs/CLI_REFERENCE.md`. Training writes checkpoints under `checkpoints/`
or under the `work/` folder of the experiment; evaluation scripts read them from there.

Where a section says "commands", the lines are those that were issued for the reported runs, with
the wrappers of the job queue removed. Where it says "scripts", the entry points are named and their
options are in the reference; the settings of the paper are the defaults unless the paper states a
value.

## Section 5.1 and Appendix B: Gaussian mixtures

Factorial study over source identifiability and relation heterogeneity (42 cells, five seeds,
64 held-out tasks per seed). It ran with its own copy of the library, frozen in
`experiments/gmm_boundary/engine`. Commands, one shard per GPU:

```bash
cd experiments/gmm_boundary/engine
```

```bash
mkdir -p ../data/gmm/rows
```

```bash
python -m runner.gmm_grid --shard 0 --nshards 4 --seeds 5 --out ../data/gmm/rows/gmm_rows_0.jsonl
```

Repeat with `--shard 1`, `2` and `3` and the matching file name. A quick check of three cells:
`python -m runner.gmm_boundary --smoke`. The cell means and the hierarchical intervals of the tables
are then computed, from the repository root, with

```bash
python experiments/gmm_boundary/recompute_gmm.py
```

Capacity, relatedness and route panels (Appendix B.4 to B.7). Scripts: training jobs
`stage1_linear_k16_s80000_*` of `experiments/linear_transport_replacement_2026-09-24/training_plan.json`,

```bash
cd experiments/linear_transport_replacement_2026-09-24
```

```bash
python replay_train.py stage1_linear_k16_s80000_unrelated
```

then `python replay_gmm_evaluation.py <job> --mode panel`, and `python replay_marked_gmm.py routes`,
`paired` and `reference`. A single model can also be trained and evaluated directly with
`python -m runner.stage1_gmm` (see its options).

## Section 5.2 and Appendix C: CIFAR-100

Scripts. The seven training jobs (`cifar_ds3`, `a2_basis`, `a2_film`, and the four task-scarcity
models) are in `training_plan.json`; each is run with

```bash
python replay_train.py cifar_ds3
```

from `experiments/linear_transport_replacement_2026-09-24`. The evaluation jobs are written by

```bash
python prepare_evaluation.py
```

into `evaluation_plan.json`: the 26 evaluation jobs of the paper (source dependence, target-budget
curve, source budget, FiLM and basis comparisons, post-hoc controls, full fine-tuning selection and
evaluation) and `A2_refine_probe`, a refinement probe that the paper does not report. Each job is
run with `python replay_eval.py <job>`, for example `python replay_eval.py A1_source_dependence`.
The underlying measurement scripts are `scripts/gen_strategies.py`, `scripts/posthoc_controls.py`,
`scripts/gen_specificity.py`, `scripts/cifar_table.py` and `scripts/cifar_full_ft.py`.

## Section 5.3 and Appendix D: Office-Home

Scripts, in this order: `python -m runner.train_officehome` (training),
`experiments/meta_diffusion_officehome_crc/scripts/select_office_checkpoint.py`,
`tune_office_target_only.py` and `tune_office_full_ft.py` (validation-only selection),
`validate_office_zero_controls.py` and `evaluate_office.py` (zero-target and target-budget routes),
`run_office_priority_diagnostics.py` and `probe_office_z_bottlenecks.py` (retrieval, denoising and
conditioning diagnostics), `train_office_class_capacity.py` (the supervised class embedding).

## Appendix E: clinical and external-domain stress tests

Scripts. ChestX-ray14: `runner/build_cxr_splits.py`, `scripts/c0_chestxray.py`,
`scripts/cxr_queue2.sh` (training and selection), `scripts/c4_cxr.py`. Fitzpatrick17k:
`runner/build_fitz_splits.py`, `scripts/build_fitz_family_folds.py`, `scripts/c4_scarcity.py`,
`scripts/fitz_zero_control.py`, `scripts/aggregate_p1_family.py`, with the configurations in
`experiments/meta_diffusion_final/configs/`. Histology preflight:
`experiments/meta_diffusion_officehome_crc/scripts/run_preflight_audits.py`.

## Appendix F: supplementary controlled experiments

Commands:

```bash
python experiments/additional_cifar_controls/run_additional_cifar.py --stage all
```

runs the known-corruption image-space baseline, the fixed fine-tuning budget across target-set
sizes and the matched semantic evaluation on CIFAR-100, on the 180 final-test episodes.
`experiments/additional_cifar_controls/office_semantic_supplement.py` is the matched semantic
evaluation on Office-Home, and `recompute_intervals.py` computes the class-cluster intervals.

## Appendix I.1 and I.2: objective ablation, transport-free control, coordinate error (Tables 51 to 54)

Commands, from `experiments/iclr_rebuttal_2026-11`. Training arms (50,000 updates each):

```bash
python train_arm.py direct
```

and likewise `notgt` and `fsdm`; the transport-free control and its variant without the target-set
branch:

```bash
python tfree_arm.py tfree
```

```bash
python tfree_arm.py tfree_notgt
```

Two further training seeds: `python train_arm.py meta --seed 23456`, `python train_arm.py direct --seed 23456`
and `python tfree_arm.py tfree --seed 23456`, and the same with `34567`. The FiLM arm:
`python train_film_arm.py direct`. Evaluation of all arms on the 180 final-test episodes (the reported evaluation was run in stages, with subsets of these flags):

```bash
python evaluate_arms.py --seeds 23456 34567 --film --tfree --tfree-seeds 23456 34567
```

Post-hoc coordinate predictors: `python coord_transfer.py fit`. Coordinate error:
`python coordinate_error.py`. Sensitivity to the loss weights: `python sensitivity.py`.

## Appendix I.3 and I.5: baselines on CIFAR-100 (Tables 55, 56 and 59)

Commands, from `experiments/iclr_rebuttal_2026-11_baselines`. Official FSDM (in the environment
of that code, after `bash tools/fetch_external.sh`):

```bash
python fsdm_cifar.py --mode train
```

then `--mode select` and `--mode test`; the comparison at 50 sampler steps is
`python fsdm_cifar_steps.py --mode test` and the step sweep `python fsdm_cifar_sweep.py --mode test`.
LoRA: `python lora_cifar.py --mode select`, then `--mode test` and `--mode summarise`. The
CDM-inspired transplant: `python cdm_cifar.py --mode select`, then `--mode test`. Meta-Diff at 250
sampler steps and its step sweep, from `experiments/iclr_rebuttal_2026-11`:

```bash
python metadiff_sampler_steps.py
```

```bash
python metadiff_step_sweep.py
```

The paired comparison of the official FSDM with the other routes: `python fsdm_official_cross_pairing.py`.

## Appendix I.4: additional relations and datasets (Tables 57 and 58)

DomainNet, commands from `experiments/iclr_rebuttal_2026-11_benchmarks`:

```bash
python bench_train.py domainnet meta
```

```bash
python bench_train.py domainnet direct
```

then `python bench_eval.py instrument domainnet`, `select`, `routes` and `summarise` (see their
options), and `python bench_eval.py g1 domainnet` for the abundant-target decoding test. miniImageNet
uses the same scripts with `miniimagenet` in place of `domainnet`; the retrieval diagnostic is
`python bench_eval.py coord miniimagenet`.

Further Office-Home relations, from `experiments/iclr_rebuttal_2026-11`, for each of `C2P`, `P2R`
and `P2A`:

```bash
python office_relation.py train C2P
```

```bash
python office_relation.py evaluate C2P
```

```bash
python office_relation.py direct C2P
```

## Appendix I.6: transport-free control on DomainNet (Table 60)

Commands, from `experiments/iclr_rebuttal_2026-11_benchmarks`, after the DomainNet models of
Appendix I.4 exist:

```bash
python tfree_film.py train
```

```bash
python tfree_film.py select
```

```bash
python tfree_film.py routes
```

```bash
python tfree_film.py summarise --device cpu
```

## Appendix I.7: class-centroid alignment (Table 61)

Commands, from `experiments/iclr_rebuttal_2026-11`, after the route evaluations of Appendix I.4
and I.6 have stored their samples:

```bash
python centroid_alignment.py features
```

```bash
python centroid_alignment.py summarise
```

```bash
python centroid_verify.py
```

The first extracts the features on the GPU and checks that they reproduce the stored identity and
target-domain share; the second computes the margins, retrieval and intervals; the third recomputes
everything with a second code path.

## Statistics

Intervals on CIFAR-100 come from the class-cluster bootstrap in
`experiments/iclr_rebuttal_2026-11/evaluate_arms.py` (10,000 resamples, seed 20261020); those on
DomainNet, Office-Home and miniImageNet resample the held-out classes
(`experiments/iclr_rebuttal_2026-11_benchmarks/bench_score.py`).

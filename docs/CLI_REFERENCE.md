# Command-line reference

The usage text of every command-line script of the repository, obtained by calling each one with `--help`
in the environment of `README.md` (151 scripts). `cwd` is the folder from which the command is started.

The following scripts belong to the official FSDM baseline and need the environment of that code
(see `README.md`); they were not called here:

- `experiments/iclr_rebuttal_2026-11_baselines/fsdm_cifar.py`
- `experiments/iclr_rebuttal_2026-11_baselines/fsdm_cifar_steps.py`
- `experiments/iclr_rebuttal_2026-11_baselines/fsdm_cifar_sweep.py`

## `experiments/additional_cifar_controls/`

### `run_additional_cifar.py`

cwd `experiments/additional_cifar_controls`, command `python run_additional_cifar.py --help`

```text
usage: run_additional_cifar.py [-h] [--stage {all,select,B1_B3,B2}]

options:
  -h, --help            show this help message and exit
  --stage {all,select,B1_B3,B2}
```

## `experiments/gmm_boundary/engine/runner/`

### `build_cifar100_splits.py`

cwd `experiments/gmm_boundary/engine`, command `python -m runner.build_cifar100_splits --help`

```text
usage: build_cifar100_splits.py [-h] [--scheme {sibling,domainshift}]
                                [--corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]]
                                [--severity {1,2,3,4,5}] [--out OUT]

Build a CIFAR-100 meta split

options:
  -h, --help            show this help message and exit
  --scheme {sibling,domainshift}
  --corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]
                        domainshift only: the relations of the task family
  --severity {1,2,3,4,5}
  --out OUT             output path; defaults to artifacts/cifar100_split.json
                        for the sibling scheme and
                        artifacts/cifar100_domainshift_c3.json for
                        domainshift. Existing split files are never
                        overwritten silently.
```

### `gmm_boundary.py`

cwd `experiments/gmm_boundary/engine`, command `python -m runner.gmm_boundary --help`

```text
usage: gmm_boundary.py [-h] [--smoke] [--cell ALPHA ETA] [--seed SEED]
                       [--steps STEPS] [--kt KT] [--transport {linear,mlp}]
                       [--out OUT]

options:
  -h, --help            show this help message and exit
  --smoke
  --cell ALPHA ETA
  --seed SEED
  --steps STEPS
  --kt KT
  --transport {linear,mlp}
  --out OUT
```

### `gmm_grid.py`

cwd `experiments/gmm_boundary/engine`, command `python -m runner.gmm_grid --help`

```text
usage: gmm_grid.py [-h] [--shard SHARD] [--nshards NSHARDS] [--seeds SEEDS]
                   [--steps STEPS] --out OUT

options:
  -h, --help         show this help message and exit
  --shard SHARD
  --nshards NSHARDS
  --seeds SEEDS
  --steps STEPS
  --out OUT
```

### `stage1_gmm.py`

cwd `experiments/gmm_boundary/engine`, command `python -m runner.stage1_gmm --help`

```text
usage: stage1_gmm.py [-h] [--steps STEPS] [--k K]
                     [--n-train-tasks N_TRAIN_TASKS]
                     [--n-test-tasks N_TEST_TASKS] [--eval-tasks EVAL_TASKS]
                     [--seed SEED] [--decoder {linear,nonlinear}]
                     [--family {unrelated,related}] [--perturb PERTURB]

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K
  --n-train-tasks N_TRAIN_TASKS
  --n-test-tasks N_TEST_TASKS
  --eval-tasks EVAL_TASKS
  --seed SEED
  --decoder {linear,nonlinear}
                        coordinate decoder h_eta; the matched comparison
                        required by 3.1
  --family {unrelated,related}
                        task family: mutually unrelated random GMMs, or a
                        template plus perturbation
  --perturb PERTURB     perturbation strength of the related family; 0 =
                        identical tasks, 1 = unrelated
```

### `train.py`

cwd `experiments/gmm_boundary/engine`, command `python -m runner.train --help`

```text
usage: train.py [-h] [--steps STEPS] [--k K] [--backbone BACKBONE] [--lr LR]
                [--lambda-z LAMBDA_Z] [--run-name RUN_NAME] [--device DEVICE]
                [--no-amp] [--center-coords] [--ckpt-every CKPT_EVERY]
                [--diagnose-every DIAGNOSE_EVERY] [--pooling {mean,mean_std}]
                [--base-channels BASE_CHANNELS] [--severity {1,2,3,4,5}]
                [--m-source M_SOURCE] [--scheme {sibling,domainshift}]
                [--domainshift-path DOMAINSHIFT_PATH] [--smoke]

Meta-Diffusion training

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K                 latent dimension; sweep {2,4,8,16,32}
  --backbone BACKBONE   registry name, e.g. small_unet
  --lr LR
  --lambda-z LAMBDA_Z   coordinate regularisation lambda_z
  --run-name RUN_NAME
  --device DEVICE
  --no-amp
  --center-coords       E13: centred coordinates z = z_center + delta_z
                        (absorb the shared offset)
  --ckpt-every CKPT_EVERY
  --diagnose-every DIAGNOSE_EVERY
  --pooling {mean,mean_std}
                        set pooling; mean_std adds second moments
  --base-channels BASE_CHANNELS
                        backbone base channels; shrinking it tests the
                        capacity-absorption diagnosis
  --severity {1,2,3,4,5}
                        transformation strength; used by the relatedness sweep
  --m-source M_SOURCE   M_S: source images fed to the encoder (source-evidence
                        sweep)
  --scheme {sibling,domainshift}
                        split scheme; domainshift = clean to corrupted
  --domainshift-path DOMAINSHIFT_PATH
                        which domain-shift split file to train on. Pass it
                        explicitly rather than relying on the default: the
                        split file fixes the task family, so two runs that
                        disagree here are not comparable.
  --smoke               small model, few steps; checks the pipeline only
```

## `experiments/iclr_rebuttal_2026-11/`

### `centroid_alignment.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python centroid_alignment.py --help`

```text
usage: centroid_alignment.py [-h] {features,summarise} ...

positional arguments:
  {features,summarise}

options:
  -h, --help            show this help message and exit
```

### `coord_transfer.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python coord_transfer.py --help`

```text
usage: coord_transfer.py [-h] [--device DEVICE] {fit}

ICLR 2027 rebuttal, N1: non-parametric coordinate transfer (plan section 3,
P1; reviewer E25X).

positional arguments:
  {fit}

options:
  -h, --help       show this help message and exit
  --device DEVICE
```

### `coordinate_error.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python coordinate_error.py --help`

```text
usage: coordinate_error.py [-h] [--splits SPLITS [SPLITS ...]] [--draws DRAWS]
                           [--device DEVICE] [--out OUT]

ICLR 2027 rebuttal, E3a: coordinate-space bias-variance check of the new
corollary.

options:
  -h, --help            show this help message and exit
  --splits SPLITS [SPLITS ...]
  --draws DRAWS
  --device DEVICE
  --out OUT
```

### `evaluate_arms.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python evaluate_arms.py --help`

```text
usage: evaluate_arms.py [-h] [--device DEVICE] [--work WORK]
                        [--ckpt-template CKPT_TEMPLATE]
                        [--limit-classes LIMIT_CLASSES] [--only-k ONLY_K]
                        [--only-cor ONLY_COR] [--n-samples N_SAMPLES]
                        [--instrument-epochs INSTRUMENT_EPOCHS] [--tag TAG]
                        [--seeds [SEEDS ...]] [--film] [--tfree]
                        [--tfree-seeds [TFREE_SEEDS ...]] [--skip-transfer]
                        [--summarise-only]

ICLR 2027 rebuttal, E1/E2 evaluation: new arms against the headline
checkpoint.

options:
  -h, --help            show this help message and exit
  --device DEVICE
  --work WORK
  --ckpt-template CKPT_TEMPLATE
  --limit-classes LIMIT_CLASSES
                        first N classes (smoke tests)
  --only-k ONLY_K       restrict to one K_T (smoke tests)
  --only-cor ONLY_COR   restrict to one corruption (smoke tests)
  --n-samples N_SAMPLES
  --instrument-epochs INSTRUMENT_EPOCHS
  --tag TAG
  --seeds [SEEDS ...]   extra training seeds whose meta/direct checkpoints to
                        score (N2)
  --film                score the FiLM arms: the paper's a8 run and the FiLM
                        direct arm (N3)
  --tfree               score the transport-free (z_S, c) arms of tfree_arm.py
                        (A1)
  --tfree-seeds [TFREE_SEEDS ...]
                        with --tfree: extra seeds of the tfree arm to score
                        (A1)
  --skip-transfer       do not score the N1 coordinate-transfer routes
  --summarise-only
```

### `grids.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python grids.py --help`

```text
usage: grids.py [-h] [--n N] [--device DEVICE]

ICLR 2027 rebuttal, N6: same-noise, labelled image grids (plan Fig. 3).

options:
  -h, --help       show this help message and exit
  --n N
  --device DEVICE
```

### `metadiff_sampler_steps.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python metadiff_sampler_steps.py --help`

```text
usage: metadiff_sampler_steps.py [-h]
                                 [--settings {ddim250,eta1_250} [{ddim250,eta1_250} ...]]
                                 [--device DEVICE] [--limit LIMIT]
                                 [--check-episodes CHECK_EPISODES]
                                 [--summarise-only]

Meta-Diff zero-target transport at 250 sampler steps, on the 180 Table 1B test
episodes.

options:
  -h, --help            show this help message and exit
  --settings {ddim250,eta1_250} [{ddim250,eta1_250} ...]
  --device DEVICE
  --limit LIMIT         smoke test: the first N episodes only
  --check-episodes CHECK_EPISODES
  --summarise-only
```

### `metadiff_step_sweep.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python metadiff_step_sweep.py --help`

```text
usage: metadiff_step_sweep.py [-h] [--device DEVICE] [--limit LIMIT]
                              [--summarise-only]

Meta-Diff zero-target transport against the number of sampler steps.

options:
  -h, --help        show this help message and exit
  --device DEVICE
  --limit LIMIT     smoke test: the first N of the 60 episodes
  --summarise-only
```

### `office_relation.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python office_relation.py --help`

```text
usage: office_relation.py [-h]
                          {pools,train,evaluate,direct,routes,coord,checkstep1}
                          ...

ICLR 2027 rebuttal, E4: Office-Home relations beyond Product->Clipart.

positional arguments:
  {pools,train,evaluate,direct,routes,coord,checkstep1}
    direct              G1 gate: decode z_T from abundant target support (N4)
    routes              new K_T = 0 routes paired with the E4 rows: direct
                        conditioning, N1 transfer, E5 M_S sweep
    coord               coordinate-space analysis, no generation
                        (heterogeneity, transport and N1 errors, retrieval)
    checkstep1          exact step-1 match of a GPU direct run with its meta
                        run

options:
  -h, --help            show this help message and exit
```

### `sensitivity.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python sensitivity.py --help`

```text
usage: sensitivity.py [-h] [--device DEVICE] [--n-samples N_SAMPLES]
                      [--limit LIMIT] [--out OUT]

ICLR 2027 rebuttal, E3b: empirical counterpart of sqrt(C_T) in Proposition 2.

options:
  -h, --help            show this help message and exit
  --device DEVICE
  --n-samples N_SAMPLES
  --limit LIMIT
  --out OUT
```

### `tfree_arm.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python tfree_arm.py --help`

```text
usage: tfree_arm.py [-h] [--steps STEPS] [--device DEVICE] [--out OUT]
                    [--verify] [--seed SEED]
                    {tfree,tfree_notgt,checkstep1} [{tfree,tfree_notgt}]

ICLR 2027 rebuttal, item A1 of STATUS.md: the transport-free (z_S, c) control.

positional arguments:
  {tfree,tfree_notgt,checkstep1}
  {tfree,tfree_notgt}

options:
  -h, --help            show this help message and exit
  --steps STEPS         override, smoke tests only
  --device DEVICE       override, smoke tests only
  --out OUT
  --verify              CPU checks, then exit
  --seed SEED           training seed; 23456 / 34567 pair tfree with the N2
                        meta runs
```

### `train_arm.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python train_arm.py --help`

```text
usage: train_arm.py [-h] [--steps STEPS] [--device DEVICE] [--out OUT]
                    [--verify] [--seed SEED]
                    {meta,direct,notgt,fsdm}

ICLR 2027 rebuttal, experiments E1 and E2: matched training arms on the
headline path.

positional arguments:
  {meta,direct,notgt,fsdm}

options:
  -h, --help            show this help message and exit
  --steps STEPS         override, smoke tests only
  --device DEVICE       override, smoke tests only
  --out OUT
  --verify              CPU checks, then exit
  --seed SEED           training seed; anything but 12345 is an extra seed
                        (N2)
```

### `train_film_arm.py`

cwd `experiments/iclr_rebuttal_2026-11`, command `python train_film_arm.py --help`

```text
usage: train_film_arm.py [-h] [--out OUT] [--verify] {meta,direct}

ICLR 2027 rebuttal, N3: the FiLM direct-conditioning arm (plan E1, "additive
and FiLM

positional arguments:
  {meta,direct}

options:
  -h, --help     show this help message and exit
  --out OUT
  --verify       one update of `meta`; assert it reproduces a8's step-1 log
```

## `experiments/iclr_rebuttal_2026-11_baselines/`

### `cdm_cifar.py`

cwd `experiments/iclr_rebuttal_2026-11_baselines`, command `python cdm_cifar.py --help`

```text
usage: cdm_cifar.py [-h] --mode {select,test} [--device DEVICE]
                    [--limit LIMIT] [--n-samples N_SAMPLES] [--smoke]

ICLR 2027 rebuttal, external baselines: the CDM mechanism on the matched CIFAR
backbone.

options:
  -h, --help            show this help message and exit
  --mode {select,test}
  --device DEVICE
  --limit LIMIT
  --n-samples N_SAMPLES
  --smoke               own folder, tiny grid; never reported
```

### `lora_cifar.py`

cwd `experiments/iclr_rebuttal_2026-11_baselines`, command `python lora_cifar.py --help`

```text
usage: lora_cifar.py [-h] --mode {smoke,select,test,summarise}
                     [--device DEVICE] [--val-classes VAL_CLASSES]
                     [--n-samples N_SAMPLES] [--limit LIMIT] [--tag TAG]

ICLR 2027 rebuttal, external baselines: LoRA and source-initialised LoRA on
CIFAR-100.

options:
  -h, --help            show this help message and exit
  --mode {smoke,select,test,summarise}
  --device DEVICE
  --val-classes VAL_CLASSES
  --n-samples N_SAMPLES
  --limit LIMIT         first N episodes only (smoke runs)
  --tag TAG
```

## `experiments/iclr_rebuttal_2026-11_benchmarks/`

### `bench_chain.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python bench_chain.py --help`

```text
usage: bench_chain.py [-h] --meta META --direct DIRECT --tag TAG
                      [--steps STEPS] [--repeats REPEATS]
                      [--route-set {full,e4}] [--g1] [--msweep] [--extras]
                      [--full-ft] [--max-used MAX_USED] [--priority PRIORITY]
                      dataset

positional arguments:
  dataset

options:
  -h, --help            show this help message and exit
  --meta META           Meta-Diff run name (checkpoint stem without _stepN)
  --direct DIRECT
  --tag TAG
  --steps STEPS
  --repeats REPEATS
  --route-set {full,e4}
  --g1
  --msweep
  --extras              relation heterogeneity and coordinate retrieval (CPU)
  --full-ft
  --max-used MAX_USED   14 GB minus ~4.5 GB per step
  --priority PRIORITY   smaller goes first (see the module docstring)
```

### `bench_eval.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python bench_eval.py --help`

```text
usage: bench_eval.py [-h] {instrument,g1,select,routes,summarise,coord} ...

Benchmark evaluation: G1 gate, validation selection, the route matrix
(E3/E4/E2), summaries.

positional arguments:
  {instrument,g1,select,routes,summarise,coord}

options:
  -h, --help            show this help message and exit
```

### `bench_extras.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python bench_extras.py --help`

```text
usage: bench_extras.py [-h] {hetero,coordx,curve,msweep,cost} ...

positional arguments:
  {hetero,coordx,curve,msweep,cost}

options:
  -h, --help            show this help message and exit
```

### `bench_train.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python bench_train.py --help`

```text
usage: bench_train.py [-h] [--n-train N_TRAIN] [--steps STEPS]
                      [--device DEVICE] [--tag TAG] [--verify]
                      dataset {meta,direct}

Train one arm on one benchmark (E3, E4, E2): Meta-Diff or the direct-
conditioned generator.

positional arguments:
  dataset
  {meta,direct}

options:
  -h, --help         show this help message and exit
  --n-train N_TRAIN  E4: number of training classes
  --steps STEPS      override, smoke tests only
  --device DEVICE
  --tag TAG
  --verify
```

### `routes_guard.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python routes_guard.py --help`

```text
usage: routes_guard.py [-h] --tag TAG --job JOB --deadline DEADLINE
                       [--repeats REPEATS] [--min-repeats MIN_REPEATS]
                       [--poll POLL]
                       dataset

positional arguments:
  dataset

options:
  -h, --help            show this help message and exit
  --tag TAG             route matrix tag, e.g. e2_test
  --job JOB             GPU_JOBS.log name of the routes step
  --deadline DEADLINE   UTC, e.g. 2026-11-16T06:00:00Z
  --repeats REPEATS
  --min-repeats MIN_REPEATS
  --poll POLL
```

### `run_eval_chain.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python run_eval_chain.py --help`

```text
usage: run_eval_chain.py [-h] --meta META --direct DIRECT --tag TAG
                         [--steps STEPS] [--repeats REPEATS] [--full-ft]
                         [--max-used MAX_USED] [--after AFTER]
                         dataset

positional arguments:
  dataset

options:
  -h, --help           show this help message and exit
  --meta META          Meta-Diff run name (checkpoint stem without _stepN)
  --direct DIRECT
  --tag TAG
  --steps STEPS
  --repeats REPEATS
  --full-ft
  --max-used MAX_USED
  --after AFTER        ';'-separated texts that must appear in GPU_JOBS.log
                       after this chain starts (a priority job's START line)
                       before the first GPU step
```

### `tfree_film.py`

cwd `experiments/iclr_rebuttal_2026-11_benchmarks`, command `python tfree_film.py --help`

```text
usage: tfree_film.py [-h]
                     {verify,train,checkstep1,select,routes,summarise} ...

Transport-free (z_S, c) control on DomainNet E3, for the FiLM backbone.

positional arguments:
  {verify,train,checkstep1,select,routes,summarise}

options:
  -h, --help            show this help message and exit
```

## `experiments/iclr_rebuttal_2026-11_data/scripts/`

### `audit_images_generic.py`

cwd `experiments/iclr_rebuttal_2026-11_data/scripts`, command `python audit_images_generic.py --help`

```text
usage: audit_images_generic.py [-h] [--workers WORKERS]
                               items audit_dir cache_dir

positional arguments:
  items
  audit_dir
  cache_dir

options:
  -h, --help         show this help message and exit
  --workers WORKERS
```

### `domainnet_audit.py`

cwd `experiments/iclr_rebuttal_2026-11_data/scripts`, command `python domainnet_audit.py --help`

```text
usage: domainnet_audit.py [-h] [--workers WORKERS]
                          download_dir out_dir cache_dir
                          {clipart,painting,real,sketch}

positional arguments:
  download_dir
  out_dir
  cache_dir
  {clipart,painting,real,sketch}

options:
  -h, --help            show this help message and exit
  --workers WORKERS
```

### `imagenet_download.py`

cwd `experiments/iclr_rebuttal_2026-11_data/scripts`, command `python imagenet_download.py --help`

```text
usage: imagenet_download.py [-h] {list,fetch,check} ...

positional arguments:
  {list,fetch,check}

options:
  -h, --help          show this help message and exit
```

### `imagenet_listing.py`

cwd `experiments/iclr_rebuttal_2026-11_data/scripts`, command `python imagenet_listing.py --help`

```text
usage: imagenet_listing.py [-h] [--local LOCAL] [--workers WORKERS]
                           files_json out_csv

positional arguments:
  files_json
  out_csv

options:
  -h, --help         show this help message and exit
  --local LOCAL
  --workers WORKERS
```

### `zip_image_audit.py`

cwd `experiments/iclr_rebuttal_2026-11_data/scripts`, command `python zip_image_audit.py --help`

```text
usage: zip_image_audit.py [-h] [--workers WORKERS] archive out class_depth

positional arguments:
  archive
  out
  class_depth

options:
  -h, --help         show this help message and exit
  --workers WORKERS
```

## `experiments/linear_transport_replacement_2026-09-24/engines/current/runner/`

### `build_cifar100_splits.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.build_cifar100_splits --help`

```text
usage: build_cifar100_splits.py [-h] [--scheme {sibling,domainshift}]
                                [--corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]]
                                [--severity {1,2,3,4,5}] [--out OUT]

Build a CIFAR-100 meta split

options:
  -h, --help            show this help message and exit
  --scheme {sibling,domainshift}
  --corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]
                        domainshift only: the relations of the task family
  --severity {1,2,3,4,5}
  --out OUT             output path; defaults to artifacts/cifar100_split.json
                        for the sibling scheme and
                        artifacts/cifar100_domainshift_c3.json for
                        domainshift. Existing split files are never
                        overwritten silently.
```

### `build_cxr_splits.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.build_cxr_splits --help`

```text
usage: build_cxr_splits.py [-h] [--root ROOT] [--out OUT]
                           [--edges EDGES [EDGES ...]]
                           [--source-bin SOURCE_BIN]
                           [--relation-bins RELATION_BINS [RELATION_BINS ...]]
                           [--allow-non-richest-source] [--m-source M_SOURCE]
                           [--src-query SRC_QUERY]
                           [--src-pool-cap SRC_POOL_CAP]
                           [--tgt-reserve TGT_RESERVE]
                           [--tgt-query-min TGT_QUERY_MIN] [--n-train N_TRAIN]
                           [--n-val N_VAL] [--seed SEED]

Build the ChestX-ray14 task split. Refuses to overwrite an existing file.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --out OUT
  --edges EDGES [EDGES ...]
  --source-bin SOURCE_BIN
  --relation-bins RELATION_BINS [RELATION_BINS ...]
  --allow-non-richest-source
                        the plan asks for a source-rich / target-sparse
                        relation; without this flag a source bin that is not
                        the richest is refused
  --m-source M_SOURCE
  --src-query SRC_QUERY
  --src-pool-cap SRC_POOL_CAP
                        largest source support pool per task, CIFAR's
                        src_support_size
  --tgt-reserve TGT_RESERVE
  --tgt-query-min TGT_QUERY_MIN
  --n-train N_TRAIN
  --n-val N_VAL
  --seed SEED
```

### `build_fitz_splits.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.build_fitz_splits --help`

```text
usage: build_fitz_splits.py [-h] [--root ROOT] [--m-source M_SOURCE]
                            [--max-kt MAX_KT] [--min-query MIN_QUERY]
                            [--no-dedup] [--n-val N_VAL] [--n-test N_TEST]
                            [--out OUT]

Build the Fitzpatrick17k task split: train / validation / test over
CONDITIONS.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --m-source M_SOURCE
  --max-kt MAX_KT       the support reserve = max(k_shots). Only the maximum
                        costs images: K_T draws a nested prefix of the
                        reserve.
  --min-query MIN_QUERY
                        smallest held-out target query set a condition may
                        have. It is a judgement, not a measurement; whatever
                        it is set to is recorded in the split file.
  --no-dedup            skip near-duplicate removal. Only for measuring what
                        it costs; a split built this way leaks between tasks.
  --n-val N_VAL         explicit number of held-out validation conditions; use
                        together with --n-test for the recovered full archive
  --n-test N_TEST       explicit number of held-out test conditions; use
                        together with --n-val for the recovered full archive
  --out OUT
```

### `stage1_gmm.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.stage1_gmm --help`

```text
usage: stage1_gmm.py [-h] [--steps STEPS] [--k K]
                     [--n-train-tasks N_TRAIN_TASKS]
                     [--n-test-tasks N_TEST_TASKS] [--eval-tasks EVAL_TASKS]
                     [--seed SEED] [--decoder {linear,nonlinear}]
                     [--family {unrelated,related}] [--perturb PERTURB]

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K
  --n-train-tasks N_TRAIN_TASKS
  --n-test-tasks N_TEST_TASKS
  --eval-tasks EVAL_TASKS
  --seed SEED
  --decoder {linear,nonlinear}
                        coordinate decoder h_eta; the matched comparison
                        required by 3.1
  --family {unrelated,related}
                        task family: mutually unrelated random GMMs, or a
                        template plus perturbation
  --perturb PERTURB     perturbation strength of the related family; 0 =
                        identical tasks, 1 = unrelated
```

### `subset_domainshift_tasks.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.subset_domainshift_tasks --help`

```text
usage: subset_domainshift_tasks.py [-h] --fraction {0.25,0.5} [--seed SEED]
                                   --out OUT
                                   parent

Create a nested CIFAR domain-shift meta-training-task subset.

positional arguments:
  parent

options:
  -h, --help            show this help message and exit
  --fraction {0.25,0.5}
  --seed SEED
  --out OUT
```

### `subset_fitz_tasks.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.subset_fitz_tasks --help`

```text
usage: subset_fitz_tasks.py [-h] --fraction {0.25,0.5} [--seed SEED] --out OUT
                            parent

Create a nested meta-training-task subset while preserving validation/test
diseases.

positional arguments:
  parent

options:
  -h, --help            show this help message and exit
  --fraction {0.25,0.5}
  --seed SEED
  --out OUT
```

### `train.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.train --help`

```text
usage: train.py [-h] [--steps STEPS] [--k K] [--backbone BACKBONE] [--lr LR]
                [--lambda-z LAMBDA_Z] [--run-name RUN_NAME] [--seed SEED]
                [--device DEVICE] [--no-amp] [--center-coords]
                [--ckpt-every CKPT_EVERY] [--diagnose-every DIAGNOSE_EVERY]
                [--pooling {mean,mean_std}] [--base-channels BASE_CHANNELS]
                [--severity {1,2,3,4,5}] [--m-source M_SOURCE]
                [--scheme {sibling,domainshift,fitzpatrick,chestxray}]
                [--cxr-path CXR_PATH] [--fitz-path FITZ_PATH]
                [--domainshift-path DOMAINSHIFT_PATH]
                [--transport-kind {residual_mlp,identity,constant,linear}]
                [--film-mode {per_block,temb}] [--smoke]

Meta-Diffusion training

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K                 latent dimension; sweep {2,4,8,16,32}
  --backbone BACKBONE   registry name, e.g. small_unet
  --lr LR
  --lambda-z LAMBDA_Z   coordinate regularisation lambda_z
  --run-name RUN_NAME
  --seed SEED           global training seed; exposed for independent-seed
                        replication runs
  --device DEVICE
  --no-amp
  --center-coords       E13: centred coordinates z = z_center + delta_z
                        (absorb the shared offset)
  --ckpt-every CKPT_EVERY
  --diagnose-every DIAGNOSE_EVERY
  --pooling {mean,mean_std}
                        set pooling; mean_std adds second moments
  --base-channels BASE_CHANNELS
                        backbone base channels; shrinking it tests the
                        capacity-absorption diagnosis
  --severity {1,2,3,4,5}
                        transformation strength; used by the relatedness sweep
  --m-source M_SOURCE   M_S: source images fed to the encoder (source-evidence
                        sweep)
  --scheme {sibling,domainshift,fitzpatrick,chestxray}
                        split scheme; domainshift = clean to corrupted,
                        fitzpatrick = Stage C's skin-phototype shift (one
                        relation), chestxray = Stage C's age shift on ChestX-
                        ray14 (three relations)
  --cxr-path CXR_PATH   which ChestX-ray14 task split to train on; pass it
                        explicitly, as the split file fixes the task partition
                        and the relation set
  --fitz-path FITZ_PATH
                        which Fitzpatrick condition split to train on. As with
```

### `train_officehome.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m runner.train_officehome --help`

```text
usage: train_officehome.py [-h] [--smoke] [--steps STEPS]
                           [--run-name RUN_NAME]
                           [--checkpoint-dir CHECKPOINT_DIR]

options:
  -h, --help            show this help message and exit
  --smoke
  --steps STEPS
  --run-name RUN_NAME
  --checkpoint-dir CHECKPOINT_DIR
```

## `experiments/linear_transport_replacement_2026-09-24/engines/current/scripts/`

### `a1_table.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.a1_table --help`

```text
usage: a1_table.py [-h] [--json JSON]

options:
  -h, --help   show this help message and exit
  --json JSON
```

### `a2_compare.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.a2_compare --help`

```text
usage: a2_compare.py [-h] [--metric {sw,sig,mmd,cls,sup}] [--title TITLE]
                     [--basis BASIS] [--film FILM] [--also [NAME=PATH ...]]
                     [--out OUT]

A2: the additive reverse-dynamics basis against matched FiLM conditioning, at
generation.

options:
  -h, --help            show this help message and exit
  --metric {sw,sig,mmd,cls,sup}
                        sw is the plan's headline; every metric present in
                        both files is also tabulated in the summary at the end
  --title TITLE
  --basis BASIS
  --film FILM
  --also [NAME=PATH ...]
                        further per-episode files to print absolute values
                        for, e.g. the cifar_ds3 checkpoint A1 and A3 were
                        measured on. They are not paired -- a different
                        checkpoint means different episodes.
  --out OUT
```

### `a2_refine_probe.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.a2_refine_probe --help`

```text
usage: a2_refine_probe.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                          [--split SPLIT] [--n-classes N_CLASSES]
                          [--seed SEED] [--out OUT]

A2, follow-up: is the basis's oracle advantage really about optimising z?

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split SPLIT
  --n-classes N_CLASSES
  --seed SEED
  --out OUT
```

### `a4_curve.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.a4_curve --help`

```text
usage: a4_curve.py [-h] [--glob GLOB] [--out-txt OUT_TXT] [--out-png OUT_PNG]

options:
  -h, --help         show this help message and exit
  --glob GLOB
  --out-txt OUT_TXT
  --out-png OUT_PNG
```

### `a5_compare.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.a5_compare --help`

```text
usage: a5_compare.py [-h] [--metric {sw,sig,mmd}] [--out OUT]

options:
  -h, --help            show this help message and exit
  --metric {sw,sig,mmd}
  --out OUT
```

### `aggregate_p1_family.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python scripts/aggregate_p1_family.py --help`

```text
usage: aggregate_p1_family.py [-h] [--run-dir RUN_DIR] [--prefix PREFIX]
                              [--folds FOLDS] [--out OUT]

Aggregate the three locked P1 family folds and apply the pre-registered gate.

options:
  -h, --help         show this help message and exit
  --run-dir RUN_DIR
  --prefix PREFIX
  --folds FOLDS
  --out OUT
```

### `aggregate_p2_hierarchical.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python scripts/aggregate_p2_hierarchical.py --help`

```text
usage: aggregate_p2_hierarchical.py [-h] [--run-dir RUN_DIR] [--out OUT]

options:
  -h, --help         show this help message and exit
  --run-dir RUN_DIR
  --out OUT
```

### `audit_fitz_phenotype_instrument.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.audit_fitz_phenotype_instrument --help`

```text
usage: audit_fitz_phenotype_instrument.py [-h] --root ROOT [--seed SEED]
                                          [--device DEVICE]
                                          manifests [manifests ...]

positional arguments:
  manifests

options:
  -h, --help       show this help message and exit
  --root ROOT
  --seed SEED
  --device DEVICE
```

### `build_fitz_family_folds.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.build_fitz_family_folds --help`

```text
usage: build_fitz_family_folds.py [-h] [--root ROOT] [--config CONFIG]
                                  [--out-dir OUT_DIR] [--force]

Build the pre-registered pathology-family cross-validation folds.

options:
  -h, --help         show this help message and exit
  --root ROOT
  --config CONFIG
  --out-dir OUT_DIR
  --force
```

### `c0_chestxray.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.c0_chestxray --help`

```text
usage: c0_chestxray.py [-h] [--root ROOT] [--edges EDGES [EDGES ...]]
                       [--source-bin SOURCE_BIN]
                       [--patient-policy {modal,drop}] [--include-no-finding]
                       [--out OUT]

C0 for NIH ChestX-ray14: the feasibility gate, from metadata alone.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --edges EDGES [EDGES ...]
                        age bin edges, half-open, chosen from the observed
                        counts
  --source-bin SOURCE_BIN
                        index of the source population bin; the rest are
                        candidate targets. The plan asks for a source-rich /
                        target-sparse relation, so the default is the richest
                        bin, 45-60. It was 30-45 until the audit of
                        2026-09-18.
  --patient-policy {modal,drop}
                        what to do with a patient carrying more than one
                        finding. They leak across the TASK split, which is the
                        split that makes the relation rather than the task the
                        object of generalisation. 'drop' removes them entirely
                        and costs 48 % of the rows; 'modal' keeps each patient
                        under their most frequent finding only, so no patient
                        appears under two tasks and nearly twice the data
                        survives.
  --include-no-finding  treat 'No Finding' as a fifteenth task. It is 60 361
                        of the 91 324 single-label rows, so it is a different
                        kind of object from the fourteen findings and is off
                        by default.
  --out OUT
```

### `c4_cxr.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.c4_cxr --help`

```text
usage: c4_cxr.py [-h] --mode {sanity,select-ft,c4,strict-reuse}
                 [--split-path SPLIT_PATH] [--instruments INSTRUMENTS]
                 [--film-ckpt FILM_CKPT] [--ft-budget FT_BUDGET]
                 [--ft-budget-out FT_BUDGET_OUT]
                 [--ft-steps FT_STEPS [FT_STEPS ...]]
                 [--ft-lrs FT_LRS [FT_LRS ...]]
                 [--k-shots K_SHOTS [K_SHOTS ...]] [--repeats REPEATS]
                 [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                 [--seed SEED] [--out-prefix OUT_PREFIX] [--progress PROGRESS]
                 ckpt

Stage C on ChestX-ray14: C3's sanity check, the fine-tuning budget selection,
and C4.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --mode {sanity,select-ft,c4,strict-reuse}
  --split-path SPLIT_PATH
  --instruments INSTRUMENTS
  --film-ckpt FILM_CKPT
  --ft-budget FT_BUDGET
                        JSON written by --mode select-ft
  --ft-budget-out FT_BUDGET_OUT
                        where --mode select-ft writes the chosen budget. Kept
                        apart from --out-prefix: sharing one path let the per-
                        cell dump overwrite it.
  --ft-steps FT_STEPS [FT_STEPS ...]
  --ft-lrs FT_LRS [FT_LRS ...]
  --k-shots K_SHOTS [K_SHOTS ...]
  --repeats REPEATS
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --out-prefix OUT_PREFIX
  --progress PROGRESS
```

### `c4_scarcity.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.c4_scarcity --help`

```text
usage: c4_scarcity.py [-h] [--fitz-path FITZ_PATH] [--split {train,val,test}]
                      [--k-shots K_SHOTS [K_SHOTS ...]] [--repeats REPEATS]
                      [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                      [--seed SEED] [--film-ckpt FILM_CKPT]
                      [--label-field LABEL_FIELD] [--headline-no-refine]
                      [--wrong-source-maps WRONG_SOURCE_MAPS] [--zero-shot]
                      [--no-instruments] [--instrument-split-only]
                      [--representation-only] [--json-out JSON_OUT]
                      [--grid-out GRID_OUT] [--progress N]
                      ckpt

C4: the demographic scarcity sweep on Fitzpatrick17k.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --split {train,val,test}
  --k-shots K_SHOTS [K_SHOTS ...]
  --repeats REPEATS     paired Monte Carlo repeats per (task, K_T); reduces
                        within-task sampling noise but creates no new tasks
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --film-ckpt FILM_CKPT
                        optional matched FiLM checkpoint; adds FiLM +
                        transport
  --label-field LABEL_FIELD
                        annotation column used by the frozen semantic
                        instrument; the family protocol uses
                        nine_partition_label
  --headline-no-refine  use frozen linear transport without target-time
                        coordinate refinement for correct/wrong-source
                        headline arms
  --wrong-source-maps WRONG_SOURCE_MAPS
                        optional JSON mapping from replacement wrong-arm names
                        to {target_condition: source_condition}; used by the
                        locked hierarchical disease control
  --zero-shot           run K_T=0 with the four source/relation arms; target-
                        only is undefined and omitted
  --no-instruments      skip the two trained predictors; the fixed ITA
                        statistic and the distributional metrics still report
  --instrument-split-only
                        train frozen instruments only from the verified,
                        deduplicated images allocated by the supplied manifest
  --representation-only
                        evaluate only additive-basis correct-source transport
                        and the matched FiLM arm; intended for
```

### `c_select_table.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.c_select_table --help`

```text
usage: c_select_table.py [-h] [--out OUT] [--chosen CHOSEN]

options:
  -h, --help       show this help message and exit
  --out OUT
  --chosen CHOSEN
```

### `check_fitz_episodes.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.check_fitz_episodes --help`

```text
usage: check_fitz_episodes.py [-h] [--fitz-path FITZ_PATH]
                              [--k-shots K_SHOTS [K_SHOTS ...]]

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --k-shots K_SHOTS [K_SHOTS ...]
```

### `check_fitz_split.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.check_fitz_split --help`

```text
usage: check_fitz_split.py [-h] [--root ROOT] split

positional arguments:
  split

options:
  -h, --help   show this help message and exit
  --root ROOT
```

### `check_source_controls.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.check_source_controls --help`

```text
usage: check_source_controls.py [-h] --domainshift-path DOMAINSHIFT_PATH ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
```

### `cifar_full_ft.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.cifar_full_ft --help`

```text
usage: cifar_full_ft.py [-h] --mode {select,evaluate}
                        [--domainshift-path DOMAINSHIFT_PATH]
                        [--split {train,val,test}] [--n-classes N_CLASSES]
                        [--k-shots K_SHOTS [K_SHOTS ...]]
                        [--ft-steps FT_STEPS [FT_STEPS ...]]
                        [--ft-lrs FT_LRS [FT_LRS ...]]
                        [--budget-out BUDGET_OUT] [--budget BUDGET]
                        [--out-prefix OUT_PREFIX] [--n-samples N_SAMPLES]
                        [--ddim-steps DDIM_STEPS] [--seed SEED]
                        [--progress PROGRESS]
                        ckpt

Validation-select and evaluate the unconstrained CIFAR full-fine-tuning
reference.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --mode {select,evaluate}
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
  --k-shots K_SHOTS [K_SHOTS ...]
  --ft-steps FT_STEPS [FT_STEPS ...]
  --ft-lrs FT_LRS [FT_LRS ...]
  --budget-out BUDGET_OUT
  --budget BUDGET
  --out-prefix OUT_PREFIX
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --progress PROGRESS
```

### `cifar_table.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.cifar_table --help`

```text
usage: cifar_table.py [-h] [--n-episodes N_EPISODES]
                      [--k-shots K_SHOTS [K_SHOTS ...]] [--n-noise N_NOISE]
                      [--m-source M_SOURCE] [--split {train,val,test}]
                      [--domainshift-path DOMAINSHIFT_PATH]
                      ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --n-noise N_NOISE     how many (t, eps) draws to average
  --m-source M_SOURCE   M_S: source images per episode (the source-evidence
                        sweep). Training used a fixed value; this varies it at
                        evaluation only.
  --split {train,val,test}
                        protocol: sweeps run on val; test is for the final
                        number only
  --domainshift-path DOMAINSHIFT_PATH
                        which split file to evaluate against; must be the one
                        the checkpoint was trained on, or the corruption-count
                        guard below fires
```

### `cifar_taskscarcity_compare.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.cifar_taskscarcity_compare --help`

```text
usage: cifar_taskscarcity_compare.py [-h] --full-basis FULL_BASIS --full-film
                                     FULL_FILM --half-basis HALF_BASIS
                                     --half-film HALF_FILM --out OUT
                                     [--subset-label SUBSET_LABEL]
                                     [--subset-count SUBSET_COUNT]

Compare full-task and 50%-task CIFAR representation-strength runs.

options:
  -h, --help            show this help message and exit
  --full-basis FULL_BASIS
  --full-film FULL_FILM
  --half-basis HALF_BASIS
  --half-film HALF_FILM
  --out OUT
  --subset-label SUBSET_LABEL
                        label for the reduced meta-training-task arm
  --subset-count SUBSET_COUNT
                        number of retained training fine classes
```

### `compare_film_transport.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.compare_film_transport --help`

```text
usage: compare_film_transport.py [-h] [--out OUT] nonlinear_json linear_json

Compare nonlinear and linear FiLM transport from paired generation JSON files.

positional arguments:
  nonlinear_json
  linear_json

options:
  -h, --help      show this help message and exit
  --out OUT
```

### `cxr_age_separation.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.cxr_age_separation --help`

```text
usage: cxr_age_separation.py [-h] [--split-path SPLIT_PATH] [--n N]
                             [--repeats REPEATS] [--seed SEED]
                             [--view {all,PA,AP}] [--out OUT]

options:
  -h, --help            show this help message and exit
  --split-path SPLIT_PATH
  --n N                 films per set -- the generated set size
  --repeats REPEATS
  --seed SEED
  --view {all,PA,AP}    restrict to one view. The 0-30 bin carries the most AP
                        films, and AP and PA films differ far more than age
                        groups do, so a separation seen on all films may be
                        the view mix rather than age.
  --out OUT
```

### `cxr_select.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.cxr_select --help`

```text
usage: cxr_select.py [-h] --out OUT runs [runs ...]

positional arguments:
  runs

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `fetch_cxr.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.fetch_cxr --help`

```text
usage: fetch_cxr.py [-h] [--root ROOT] [--only {csv,zips,all}]

Fetch NIH ChestX-ray14 into CHESTXRAY_ROOT. Resumable; re-running costs
nothing.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --only {csv,zips,all}
```

### `fetch_fitz.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.fetch_fitz --help`

```text
usage: fetch_fitz.py [-h] [--limit LIMIT] [--workers WORKERS] [--host HOST]
                     [--manifest MANIFEST]

options:
  -h, --help           show this help message and exit
  --limit LIMIT        sample this many rows instead of all
  --workers WORKERS
  --host HOST          only fetch rows served by this host; empty string means
                       every host
  --manifest MANIFEST
```

### `fitz_compression_compare.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.fitz_compression_compare --help`

```text
usage: fitz_compression_compare.py [-h] --result K=JSON --out OUT

Summarise the matched Fitzpatrick coordinate-compression evaluations.

options:
  -h, --help       show this help message and exit
  --result K=JSON
  --out OUT
```

### `fitz_select.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.fitz_select --help`

```text
usage: fitz_select.py [-h] --out OUT runs [runs ...]

Select Fitzpatrick17k checkpoints using validation diseases only.

positional arguments:
  runs

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `fitz_zero_control.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.fitz_zero_control --help`

```text
usage: fitz_zero_control.py [-h] --fitz-path FITZ_PATH --reference-json
                            REFERENCE_JSON --json-out JSON_OUT --txt-out
                            TXT_OUT [--progress PROGRESS]
                            ckpt

Add the strict z=0 generation control missing from the Fitzpatrick C4 sweep.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --reference-json REFERENCE_JSON
  --json-out JSON_OUT
  --txt-out TXT_OUT
  --progress PROGRESS
```

### `gen_specificity.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.gen_specificity --help`

```text
usage: gen_specificity.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                          [--split {train,val,test}] [--n-classes N_CLASSES]
                          [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                          [--seed SEED] [--grid-out GRID_OUT]
                          [--skip-classifier]
                          ckpt

Does the task coordinate change what the model *generates*?

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
                        val classes to cover
  --n-samples N_SAMPLES
                        samples per (episode, coordinate)
  --ddim-steps DDIM_STEPS
  --seed SEED
  --grid-out GRID_OUT   write a paired visual grid here
  --skip-classifier
```

### `gen_strategies.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.gen_strategies --help`

```text
usage: gen_strategies.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                         [--split {train,val,test}] [--n-classes N_CLASSES]
                         [--n-samples N_SAMPLES]
                         [--k-shots K_SHOTS [K_SHOTS ...]]
                         [--ddim-steps DDIM_STEPS] [--seed SEED]
                         [--m-source M_SOURCE] [--json-out JSON_OUT]
                         [--progress N] [--semantic] [--source-controls]
                         [--zero-shot] [--source-controls-only]
                         [--transport-only] [--grid-out GRID_OUT]
                         ckpt

Do the deployment strategies differ, when compared where the effect is
visible?

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
  --n-samples N_SAMPLES
  --k-shots K_SHOTS [K_SHOTS ...]
  --ddim-steps DDIM_STEPS
  --seed SEED
  --m-source M_SOURCE   how many source images the encoder sees (M_S). Passing
                        it also switches the source support to nested prefixes
                        so that a sweep varies set size alone; the upper bound
                        is the source support pool, 300 by default
  --json-out JSON_OUT   write every per-episode value to this file. Summaries
                        are cheap to recompute from it and expensive to
                        recompute from nothing: without it, asking a different
                        question of the same run means generating every sample
                        again.
  --progress N          report progress to stderr every N episodes. The tables
                        are only printed once the whole sweep is done, so
                        without this a long run is indistinguishable from a
                        stalled one. Goes to stderr so the results file stays
                        clean; redirect the two streams separately.
  --semantic            add the two semantic readings A2 asks for: the share
                        of generated samples the 20-way instrument assigns to
                        the episode's own class, and a pooled KID in that
                        instrument's feature space. Costs a few minutes to
                        train the instrument, and its own held-out ceiling is
                        printed beside every verdict.
  --source-controls     add the mean, within-relation shuffled
```

### `gen_tree_tex.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.gen_tree_tex --help`

```text
usage: gen_tree_tex.py [-h] [-o OUT] [--split-file SPLIT_FILE]

Emit the three-way class split as a TikZ picture, read from the split file
itself. The report shows which superclasses and fine classes fall into train,
validation and test. Typing that figure by hand would let it drift silently
from what the code loads, and a split diagram that disagrees with the split is
worse than no diagram. So the figure is generated from
artifacts/cifar100_domainshift.json, the same file the episode loader reads.
Usage: python scripts/gen_tree_tex.py [-o OUT.tex] [--split-file PATH] The
output is a bare tikzpicture body, meant to be pasted between
\begin{tikzpicture} and \end{tikzpicture} in the report. It expects the
colours `shared`, `coord` to be defined by the document preamble.

options:
  -h, --help            show this help message and exit
  -o OUT, --out OUT
  --split-file SPLIT_FILE
```

### `p3_fitz_separability.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.p3_fitz_separability --help`

```text
usage: p3_fitz_separability.py [-h] [--split SPLIT] [--mapping MAPPING]
                               [--p2-zero P2_ZERO] [--root ROOT] [--out OUT]
                               [--batch BATCH] [--seed SEED]

Locked P3 source-only ResNet-18 separability diagnostic.

options:
  -h, --help         show this help message and exit
  --split SPLIT
  --mapping MAPPING
  --p2-zero P2_ZERO
  --root ROOT
  --out OUT
  --batch BATCH
  --seed SEED
```

### `plot_kt_curve.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.plot_kt_curve --help`

```text
usage: plot_kt_curve.py [-h] --out OUT table

positional arguments:
  table

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `plot_panel.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.plot_panel --help`

```text
usage: plot_panel.py [-h] [--gmm GMM] [--cifar CIFAR] [--out OUT]

The coordinate-loss profile, Gaussian mixtures beside CIFAR.

options:
  -h, --help     show this help message and exit
  --gmm GMM
  --cifar CIFAR
  --out OUT
```

### `posthoc_controls.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.posthoc_controls --help`

```text
usage: posthoc_controls.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                           [--split {train,val,test}]
                           [--n-episodes N_EPISODES] [--n-noise N_NOISE]
                           [--query-batch QUERY_BATCH] [--k-shot K_SHOT]
                           [--seed SEED] [--no-profile] [--by-timestep]
                           ckpt

The four-way control panel and the coordinate-loss profile, read off a
checkpoint.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
                        must be the split the checkpoint was trained on
  --split {train,val,test}
                        protocol: read on val; test is for the final number
                        only
  --n-episodes N_EPISODES
  --n-noise N_NOISE     (t, eps) draws per episode
  --query-batch QUERY_BATCH
                        target query images per episode; split in half, one
                        half to encode the abundant coordinate and one half to
                        score on
  --k-shot K_SHOT
  --seed SEED
  --no-profile
  --by-timestep         where in the noise schedule does the coordinate pay?
```

### `probe_cifar_z_bottlenecks.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.probe_cifar_z_bottlenecks --help`

```text
usage: probe_cifar_z_bottlenecks.py [-h] [--out OUT] [--n-classes N_CLASSES]
                                    [--samples SAMPLES]
                                    [--ddim-steps DDIM_STEPS]
                                    [--retrieval-repeats RETRIEVAL_REPEATS]
                                    [--resume]

options:
  -h, --help            show this help message and exit
  --out OUT
  --n-classes N_CLASSES
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --resume
```

### `probe_transport.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.probe_transport --help`

```text
usage: probe_transport.py [-h] [--split {train,val,test}]
                          [--n-episodes N_EPISODES]
                          [--k-shots K_SHOTS [K_SHOTS ...]]
                          [--m-abundant M_ABUNDANT]
                          ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --split {train,val,test}
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --m-abundant M_ABUNDANT
                        target images used for the reference
```

### `run_cifar_priority7.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.run_cifar_priority7 --help`

```text
usage: run_cifar_priority7.py [-h] [--out OUT]
                              [--phase {retrieval,timestep,generation,all}]
                              [--samples SAMPLES] [--ddim-steps DDIM_STEPS]
                              [--retrieval-repeats RETRIEVAL_REPEATS]
                              [--smoke]

options:
  -h, --help            show this help message and exit
  --out OUT
  --phase {retrieval,timestep,generation,all}
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --smoke
```

### `seed_spread.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.seed_spread --help`

```text
usage: seed_spread.py [-h] [--metric {sw,sig}] [--out OUT]

options:
  -h, --help         show this help message and exit
  --metric {sw,sig}
  --out OUT
```

### `select_checkpoints.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.select_checkpoints --help`

```text
usage: select_checkpoints.py [-h] [--title TITLE] --out OUT runs [runs ...]

Validation-select matched training runs from their diagnostic logs.

positional arguments:
  runs

options:
  -h, --help     show this help message and exit
  --title TITLE
  --out OUT
```

### `stage_b_panel.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.stage_b_panel --help`

```text
usage: stage_b_panel.py [-h] [--ckpt CKPT] [--sweep] [--n-tasks N_TASKS]
                        [--k-shot K_SHOT] [--n-noise N_NOISE]
                        [--device DEVICE] [--out OUT]

Stage B: the cheap positive control on two-dimensional Gaussian mixtures.

options:
  -h, --help         show this help message and exit
  --ckpt CKPT
  --sweep            run the panel across the relatedness family as well
  --n-tasks N_TASKS
  --k-shot K_SHOT
  --n-noise N_NOISE
  --device DEVICE    cpu by default: this is the control that must not queue
                     behind anything on the GPU
  --out OUT
```

### `verify_fitz_archive.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/current`, command `python -m scripts.verify_fitz_archive --help`

```text
usage: verify_fitz_archive.py [-h] [--source-root SOURCE_ROOT]
                              [--output-root OUTPUT_ROOT]

options:
  -h, --help            show this help message and exit
  --source-root SOURCE_ROOT
  --output-root OUTPUT_ROOT
```

## `experiments/linear_transport_replacement_2026-09-24/engines/legacy/runner/`

### `stage1_gmm.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/legacy`, command `python -m runner.stage1_gmm --help`

```text
usage: stage1_gmm.py [-h] [--steps STEPS] [--k K]
                     [--n-train-tasks N_TRAIN_TASKS]
                     [--n-test-tasks N_TEST_TASKS] [--eval-tasks EVAL_TASKS]
                     [--seed SEED] [--decoder {linear,nonlinear}]
                     [--family {unrelated,related}] [--perturb PERTURB]

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K
  --n-train-tasks N_TRAIN_TASKS
  --n-test-tasks N_TEST_TASKS
  --eval-tasks EVAL_TASKS
  --seed SEED
  --decoder {linear,nonlinear}
                        coordinate decoder h_eta; the matched comparison
                        required by 3.1
  --family {unrelated,related}
                        task family: mutually unrelated random GMMs, or a
                        template plus perturbation
  --perturb PERTURB     perturbation strength of the related family; 0 =
                        identical tasks, 1 = unrelated
```

### `train.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/legacy`, command `python -m runner.train --help`

```text
usage: train.py [-h] [--steps STEPS] [--k K] [--backbone BACKBONE] [--lr LR]
                [--lambda-z LAMBDA_Z] [--run-name RUN_NAME] [--device DEVICE]
                [--no-amp] [--ckpt-every CKPT_EVERY]
                [--diagnose-every DIAGNOSE_EVERY] [--pooling {mean,mean_std}]
                [--base-channels BASE_CHANNELS] [--severity {1,2,3,4,5}]
                [--m-source M_SOURCE] [--scheme {sibling,domainshift}]
                [--smoke]

Meta-Diffusion training

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K                 latent dimension; sweep {2,4,8,16,32}
  --backbone BACKBONE   registry name, e.g. small_unet
  --lr LR
  --lambda-z LAMBDA_Z   coordinate regularisation lambda_z
  --run-name RUN_NAME
  --device DEVICE
  --no-amp
  --ckpt-every CKPT_EVERY
  --diagnose-every DIAGNOSE_EVERY
  --pooling {mean,mean_std}
                        set pooling; mean_std adds second moments
  --base-channels BASE_CHANNELS
                        backbone base channels; shrinking it tests the
                        capacity-absorption diagnosis
  --severity {1,2,3,4,5}
                        transformation strength; used by the relatedness sweep
  --m-source M_SOURCE   M_S: source images fed to the encoder (source-evidence
                        sweep)
  --scheme {sibling,domainshift}
                        split scheme; domainshift = clean to corrupted
  --smoke               small model, few steps; checks the pipeline only
```

## `experiments/linear_transport_replacement_2026-09-24/engines/legacy/scripts/`

### `cifar_table.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/legacy`, command `python -m scripts.cifar_table --help`

```text
usage: cifar_table.py [-h] [--n-episodes N_EPISODES]
                      [--k-shots K_SHOTS [K_SHOTS ...]] [--n-noise N_NOISE]
                      ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --n-noise N_NOISE     how many (t, eps) draws to average
```

### `probe_transport.py`

cwd `experiments/linear_transport_replacement_2026-09-24/engines/legacy`, command `python -m scripts.probe_transport --help`

```text
usage: probe_transport.py [-h] [--split {train,val,test}]
                          [--n-episodes N_EPISODES]
                          [--k-shots K_SHOTS [K_SHOTS ...]]
                          [--m-abundant M_ABUNDANT]
                          ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --split {train,val,test}
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --m-abundant M_ABUNDANT
                        target images used for the reference
```

## `experiments/linear_transport_replacement_2026-09-24/`

### `replay_eval.py`

cwd `experiments/linear_transport_replacement_2026-09-24`, command `python replay_eval.py --help`

```text
usage: replay_eval.py [-h] [--check-only] job

positional arguments:
  job

options:
  -h, --help    show this help message and exit
  --check-only
```

### `replay_gmm_evaluation.py`

cwd `experiments/linear_transport_replacement_2026-09-24`, command `python replay_gmm_evaluation.py --help`

```text
usage: replay_gmm_evaluation.py [-h] [--mode {panel,main}] run

positional arguments:
  run

options:
  -h, --help           show this help message and exit
  --mode {panel,main}
```

### `replay_marked_gmm.py`

cwd `experiments/linear_transport_replacement_2026-09-24`, command `python replay_marked_gmm.py --help`

```text
usage: replay_marked_gmm.py [-h] [--checkpoint CHECKPOINT] [--check-only]
                            {routes,paired,reference}

positional arguments:
  {routes,paired,reference}

options:
  -h, --help            show this help message and exit
  --checkpoint CHECKPOINT
  --check-only
```

### `replay_train.py`

cwd `experiments/linear_transport_replacement_2026-09-24`, command `python replay_train.py --help`

```text
usage: replay_train.py [-h] [--check-only] run

positional arguments:
  run

options:
  -h, --help    show this help message and exit
  --check-only
```

### `run_queue.py`

cwd `experiments/linear_transport_replacement_2026-09-24`, command `python run_queue.py --help`

```text
usage: run_queue.py [-h] [--only [ONLY ...]]

options:
  -h, --help         show this help message and exit
  --only [ONLY ...]
```

## `experiments/meta_diffusion_officehome_crc/scripts/`

### `diagnose_office_semantics.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python diagnose_office_semantics.py --help`

```text
usage: diagnose_office_semantics.py [-h] [--samples SAMPLES]

options:
  -h, --help         show this help message and exit
  --samples SAMPLES
```

### `evaluate_office.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python evaluate_office.py --help`

```text
usage: evaluate_office.py [-h] --budget BUDGET [--target-budget TARGET_BUDGET]
                          --out OUT [--sample-dir SAMPLE_DIR]
                          checkpoint

positional arguments:
  checkpoint

options:
  -h, --help            show this help message and exit
  --budget BUDGET
  --target-budget TARGET_BUDGET
  --out OUT
  --sample-dir SAMPLE_DIR
```

### `evaluate_office_semantic_repair.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python evaluate_office_semantic_repair.py --help`

```text
usage: evaluate_office_semantic_repair.py [-h] [--samples SAMPLES]
                                          [--repeats REPEATS]
                                          [--seed-offset SEED_OFFSET]
                                          [--output-name OUTPUT_NAME]
                                          [--split {train,val}]
                                          [--scales SCALES [SCALES ...]]
                                          checkpoint

positional arguments:
  checkpoint

options:
  -h, --help            show this help message and exit
  --samples SAMPLES
  --repeats REPEATS
  --seed-offset SEED_OFFSET
  --output-name OUTPUT_NAME
  --split {train,val}
  --scales SCALES [SCALES ...]
```

### `measure_office_efficiency.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python measure_office_efficiency.py --help`

```text
usage: measure_office_efficiency.py [-h] [--checkpoint CHECKPOINT]
                                    [--budget BUDGET]
                                    [--target-budget TARGET_BUDGET]
                                    [--out OUT]

options:
  -h, --help            show this help message and exit
  --checkpoint CHECKPOINT
  --budget BUDGET
  --target-budget TARGET_BUDGET
  --out OUT
```

### `probe_office_z_bottlenecks.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python probe_office_z_bottlenecks.py --help`

```text
usage: probe_office_z_bottlenecks.py [-h] [--out OUT] [--samples SAMPLES]
                                     [--ddim-steps DDIM_STEPS]
                                     [--retrieval-repeats RETRIEVAL_REPEATS]
                                     [--n-classes N_CLASSES] [--resume]

options:
  -h, --help            show this help message and exit
  --out OUT
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --n-classes N_CLASSES
  --resume
```

### `run_office_priority_diagnostics.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python run_office_priority_diagnostics.py --help`

```text
usage: run_office_priority_diagnostics.py [-h] [--out OUT]
                                          [--phase {retrieval,timestep,generation,all}]
                                          [--samples SAMPLES]
                                          [--ddim-steps DDIM_STEPS]
                                          [--retrieval-repeats RETRIEVAL_REPEATS]
                                          [--smoke]

options:
  -h, --help            show this help message and exit
  --out OUT
  --phase {retrieval,timestep,generation,all}
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --smoke
```

### `select_office_checkpoint.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python select_office_checkpoint.py --help`

```text
usage: select_office_checkpoint.py [-h] --out OUT
                                   checkpoints [checkpoints ...]

positional arguments:
  checkpoints

options:
  -h, --help   show this help message and exit
  --out OUT
```

### `train_office_class_capacity.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python train_office_class_capacity.py --help`

```text
usage: train_office_class_capacity.py [-h] [--out OUT]
                                      [--phase {train,evaluate,all}]
                                      [--resume] [--smoke]

options:
  -h, --help            show this help message and exit
  --out OUT
  --phase {train,evaluate,all}
  --resume
  --smoke
```

### `train_office_semantic_repair.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python train_office_semantic_repair.py --help`

```text
usage: train_office_semantic_repair.py [-h] --arm
                                       {cnn_continue,dino,dino_semantic,dino_semantic_cfg}
                                       [--steps STEPS]
                                       [--semantic-weight SEMANTIC_WEIGHT]
                                       [--tag TAG]

options:
  -h, --help            show this help message and exit
  --arm {cnn_continue,dino,dino_semantic,dino_semantic_cfg}
  --steps STEPS
  --semantic-weight SEMANTIC_WEIGHT
  --tag TAG
```

### `tune_office_full_ft.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python tune_office_full_ft.py --help`

```text
usage: tune_office_full_ft.py [-h] --out OUT checkpoint

positional arguments:
  checkpoint

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `tune_office_target_only.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python tune_office_target_only.py --help`

```text
usage: tune_office_target_only.py [-h] --out OUT checkpoint

positional arguments:
  checkpoint

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `validate_office_zero_controls.py`

cwd `experiments/meta_diffusion_officehome_crc/scripts`, command `python validate_office_zero_controls.py --help`

```text
usage: validate_office_zero_controls.py [-h] --out OUT checkpoint

positional arguments:
  checkpoint

options:
  -h, --help  show this help message and exit
  --out OUT
```

## `runner/`

### `build_cifar100_splits.py`

cwd `.`, command `python -m runner.build_cifar100_splits --help`

```text
usage: build_cifar100_splits.py [-h] [--scheme {sibling,domainshift}]
                                [--corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]]
                                [--severity {1,2,3,4,5}] [--out OUT]

Build a CIFAR-100 meta split

options:
  -h, --help            show this help message and exit
  --scheme {sibling,domainshift}
  --corruptions {gaussian_blur,gaussian_noise,contrast} [{gaussian_blur,gaussian_noise,contrast} ...]
                        domainshift only: the relations of the task family
  --severity {1,2,3,4,5}
  --out OUT             output path; defaults to artifacts/cifar100_split.json
                        for the sibling scheme and
                        artifacts/cifar100_domainshift_c3.json for
                        domainshift. Existing split files are never
                        overwritten silently.
```

### `build_cxr_splits.py`

cwd `.`, command `python -m runner.build_cxr_splits --help`

```text
usage: build_cxr_splits.py [-h] [--root ROOT] [--out OUT]
                           [--edges EDGES [EDGES ...]]
                           [--source-bin SOURCE_BIN]
                           [--relation-bins RELATION_BINS [RELATION_BINS ...]]
                           [--allow-non-richest-source] [--m-source M_SOURCE]
                           [--src-query SRC_QUERY]
                           [--src-pool-cap SRC_POOL_CAP]
                           [--tgt-reserve TGT_RESERVE]
                           [--tgt-query-min TGT_QUERY_MIN] [--n-train N_TRAIN]
                           [--n-val N_VAL] [--seed SEED]

Build the ChestX-ray14 task split. Refuses to overwrite an existing file.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --out OUT
  --edges EDGES [EDGES ...]
  --source-bin SOURCE_BIN
  --relation-bins RELATION_BINS [RELATION_BINS ...]
  --allow-non-richest-source
                        the plan asks for a source-rich / target-sparse
                        relation; without this flag a source bin that is not
                        the richest is refused
  --m-source M_SOURCE
  --src-query SRC_QUERY
  --src-pool-cap SRC_POOL_CAP
                        largest source support pool per task, CIFAR's
                        src_support_size
  --tgt-reserve TGT_RESERVE
  --tgt-query-min TGT_QUERY_MIN
  --n-train N_TRAIN
  --n-val N_VAL
  --seed SEED
```

### `build_fitz_splits.py`

cwd `.`, command `python -m runner.build_fitz_splits --help`

```text
usage: build_fitz_splits.py [-h] [--root ROOT] [--m-source M_SOURCE]
                            [--max-kt MAX_KT] [--min-query MIN_QUERY]
                            [--no-dedup] [--n-val N_VAL] [--n-test N_TEST]
                            [--out OUT]

Build the Fitzpatrick17k task split: train / validation / test over
CONDITIONS.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --m-source M_SOURCE
  --max-kt MAX_KT       the support reserve = max(k_shots). Only the maximum
                        costs images: K_T draws a nested prefix of the
                        reserve.
  --min-query MIN_QUERY
                        smallest held-out target query set a condition may
                        have. It is a judgement, not a measurement; whatever
                        it is set to is recorded in the split file.
  --no-dedup            skip near-duplicate removal. Only for measuring what
                        it costs; a split built this way leaks between tasks.
  --n-val N_VAL         explicit number of held-out validation conditions; use
                        together with --n-test for the recovered full archive
  --n-test N_TEST       explicit number of held-out test conditions; use
                        together with --n-val for the recovered full archive
  --out OUT
```

### `stage1_gmm.py`

cwd `.`, command `python -m runner.stage1_gmm --help`

```text
usage: stage1_gmm.py [-h] [--steps STEPS] [--k K]
                     [--n-train-tasks N_TRAIN_TASKS]
                     [--n-test-tasks N_TEST_TASKS] [--eval-tasks EVAL_TASKS]
                     [--seed SEED] [--decoder {linear,nonlinear}]
                     [--family {unrelated,related}] [--perturb PERTURB]

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K
  --n-train-tasks N_TRAIN_TASKS
  --n-test-tasks N_TEST_TASKS
  --eval-tasks EVAL_TASKS
  --seed SEED
  --decoder {linear,nonlinear}
                        coordinate decoder h_eta; the matched comparison
                        required by 3.1
  --family {unrelated,related}
                        task family: mutually unrelated random GMMs, or a
                        template plus perturbation
  --perturb PERTURB     perturbation strength of the related family; 0 =
                        identical tasks, 1 = unrelated
```

### `subset_domainshift_tasks.py`

cwd `.`, command `python -m runner.subset_domainshift_tasks --help`

```text
usage: subset_domainshift_tasks.py [-h] --fraction {0.25,0.5} [--seed SEED]
                                   --out OUT
                                   parent

Create a nested CIFAR domain-shift meta-training-task subset.

positional arguments:
  parent

options:
  -h, --help            show this help message and exit
  --fraction {0.25,0.5}
  --seed SEED
  --out OUT
```

### `subset_fitz_tasks.py`

cwd `.`, command `python -m runner.subset_fitz_tasks --help`

```text
usage: subset_fitz_tasks.py [-h] --fraction {0.25,0.5} [--seed SEED] --out OUT
                            parent

Create a nested meta-training-task subset while preserving validation/test
diseases.

positional arguments:
  parent

options:
  -h, --help            show this help message and exit
  --fraction {0.25,0.5}
  --seed SEED
  --out OUT
```

### `train.py`

cwd `.`, command `python -m runner.train --help`

```text
usage: train.py [-h] [--steps STEPS] [--k K] [--backbone BACKBONE] [--lr LR]
                [--lambda-z LAMBDA_Z] [--run-name RUN_NAME] [--seed SEED]
                [--device DEVICE] [--no-amp] [--center-coords]
                [--ckpt-every CKPT_EVERY] [--diagnose-every DIAGNOSE_EVERY]
                [--pooling {mean,mean_std}] [--base-channels BASE_CHANNELS]
                [--severity {1,2,3,4,5}] [--m-source M_SOURCE]
                [--scheme {sibling,domainshift,fitzpatrick,chestxray}]
                [--cxr-path CXR_PATH] [--fitz-path FITZ_PATH]
                [--domainshift-path DOMAINSHIFT_PATH]
                [--transport-kind {residual_mlp,identity,constant,linear}]
                [--film-mode {per_block,temb}] [--smoke]

Meta-Diffusion training

options:
  -h, --help            show this help message and exit
  --steps STEPS
  --k K                 latent dimension; sweep {2,4,8,16,32}
  --backbone BACKBONE   registry name, e.g. small_unet
  --lr LR
  --lambda-z LAMBDA_Z   coordinate regularisation lambda_z
  --run-name RUN_NAME
  --seed SEED           global training seed; exposed for independent-seed
                        replication runs
  --device DEVICE
  --no-amp
  --center-coords       E13: centred coordinates z = z_center + delta_z
                        (absorb the shared offset)
  --ckpt-every CKPT_EVERY
  --diagnose-every DIAGNOSE_EVERY
  --pooling {mean,mean_std}
                        set pooling; mean_std adds second moments
  --base-channels BASE_CHANNELS
                        backbone base channels; shrinking it tests the
                        capacity-absorption diagnosis
  --severity {1,2,3,4,5}
                        transformation strength; used by the relatedness sweep
  --m-source M_SOURCE   M_S: source images fed to the encoder (source-evidence
                        sweep)
  --scheme {sibling,domainshift,fitzpatrick,chestxray}
                        split scheme; domainshift = clean to corrupted,
                        fitzpatrick = Stage C's skin-phototype shift (one
                        relation), chestxray = Stage C's age shift on ChestX-
                        ray14 (three relations)
  --cxr-path CXR_PATH   which ChestX-ray14 task split to train on; pass it
                        explicitly, as the split file fixes the task partition
                        and the relation set
  --fitz-path FITZ_PATH
                        which Fitzpatrick condition split to train on. As with
```

### `train_officehome.py`

cwd `.`, command `python -m runner.train_officehome --help`

```text
usage: train_officehome.py [-h] [--smoke] [--steps STEPS]
                           [--run-name RUN_NAME]
                           [--checkpoint-dir CHECKPOINT_DIR]

options:
  -h, --help            show this help message and exit
  --smoke
  --steps STEPS
  --run-name RUN_NAME
  --checkpoint-dir CHECKPOINT_DIR
```

## `scripts/`

### `a1_table.py`

cwd `.`, command `python -m scripts.a1_table --help`

```text
usage: a1_table.py [-h] [--json JSON]

options:
  -h, --help   show this help message and exit
  --json JSON
```

### `a2_compare.py`

cwd `.`, command `python -m scripts.a2_compare --help`

```text
usage: a2_compare.py [-h] [--metric {sw,sig,mmd,cls,sup}] [--title TITLE]
                     [--basis BASIS] [--film FILM] [--also [NAME=PATH ...]]
                     [--out OUT]

A2: the additive reverse-dynamics basis against matched FiLM conditioning, at
generation.

options:
  -h, --help            show this help message and exit
  --metric {sw,sig,mmd,cls,sup}
                        sw is the plan's headline; every metric present in
                        both files is also tabulated in the summary at the end
  --title TITLE
  --basis BASIS
  --film FILM
  --also [NAME=PATH ...]
                        further per-episode files to print absolute values
                        for, e.g. the cifar_ds3 checkpoint A1 and A3 were
                        measured on. They are not paired -- a different
                        checkpoint means different episodes.
  --out OUT
```

### `a2_refine_probe.py`

cwd `.`, command `python -m scripts.a2_refine_probe --help`

```text
usage: a2_refine_probe.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                          [--split SPLIT] [--n-classes N_CLASSES]
                          [--seed SEED] [--out OUT]

A2, follow-up: is the basis's oracle advantage really about optimising z?

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split SPLIT
  --n-classes N_CLASSES
  --seed SEED
  --out OUT
```

### `a4_curve.py`

cwd `.`, command `python -m scripts.a4_curve --help`

```text
usage: a4_curve.py [-h] [--glob GLOB] [--out-txt OUT_TXT] [--out-png OUT_PNG]

options:
  -h, --help         show this help message and exit
  --glob GLOB
  --out-txt OUT_TXT
  --out-png OUT_PNG
```

### `a5_compare.py`

cwd `.`, command `python -m scripts.a5_compare --help`

```text
usage: a5_compare.py [-h] [--metric {sw,sig,mmd}] [--out OUT]

options:
  -h, --help            show this help message and exit
  --metric {sw,sig,mmd}
  --out OUT
```

### `aggregate_p1_family.py`

cwd `.`, command `python scripts/aggregate_p1_family.py --help`

```text
usage: aggregate_p1_family.py [-h] [--run-dir RUN_DIR] [--prefix PREFIX]
                              [--folds FOLDS] [--out OUT]

Aggregate the three locked P1 family folds and apply the pre-registered gate.

options:
  -h, --help         show this help message and exit
  --run-dir RUN_DIR
  --prefix PREFIX
  --folds FOLDS
  --out OUT
```

### `aggregate_p2_hierarchical.py`

cwd `.`, command `python scripts/aggregate_p2_hierarchical.py --help`

```text
usage: aggregate_p2_hierarchical.py [-h] [--run-dir RUN_DIR] [--out OUT]

options:
  -h, --help         show this help message and exit
  --run-dir RUN_DIR
  --out OUT
```

### `audit_fitz_phenotype_instrument.py`

cwd `.`, command `python -m scripts.audit_fitz_phenotype_instrument --help`

```text
usage: audit_fitz_phenotype_instrument.py [-h] --root ROOT [--seed SEED]
                                          [--device DEVICE]
                                          manifests [manifests ...]

positional arguments:
  manifests

options:
  -h, --help       show this help message and exit
  --root ROOT
  --seed SEED
  --device DEVICE
```

### `build_fitz_family_folds.py`

cwd `.`, command `python -m scripts.build_fitz_family_folds --help`

```text
usage: build_fitz_family_folds.py [-h] [--root ROOT] [--config CONFIG]
                                  [--out-dir OUT_DIR] [--force]

Build the pre-registered pathology-family cross-validation folds.

options:
  -h, --help         show this help message and exit
  --root ROOT
  --config CONFIG
  --out-dir OUT_DIR
  --force
```

### `c0_chestxray.py`

cwd `.`, command `python -m scripts.c0_chestxray --help`

```text
usage: c0_chestxray.py [-h] [--root ROOT] [--edges EDGES [EDGES ...]]
                       [--source-bin SOURCE_BIN]
                       [--patient-policy {modal,drop}] [--include-no-finding]
                       [--out OUT]

C0 for NIH ChestX-ray14: the feasibility gate, from metadata alone.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --edges EDGES [EDGES ...]
                        age bin edges, half-open, chosen from the observed
                        counts
  --source-bin SOURCE_BIN
                        index of the source population bin; the rest are
                        candidate targets. The plan asks for a source-rich /
                        target-sparse relation, so the default is the richest
                        bin, 45-60. It was 30-45 until the audit of
                        2026-09-18.
  --patient-policy {modal,drop}
                        what to do with a patient carrying more than one
                        finding. They leak across the TASK split, which is the
                        split that makes the relation rather than the task the
                        object of generalisation. 'drop' removes them entirely
                        and costs 48 % of the rows; 'modal' keeps each patient
                        under their most frequent finding only, so no patient
                        appears under two tasks and nearly twice the data
                        survives.
  --include-no-finding  treat 'No Finding' as a fifteenth task. It is 60 361
                        of the 91 324 single-label rows, so it is a different
                        kind of object from the fourteen findings and is off
                        by default.
  --out OUT
```

### `c4_cxr.py`

cwd `.`, command `python -m scripts.c4_cxr --help`

```text
usage: c4_cxr.py [-h] --mode {sanity,select-ft,c4,strict-reuse}
                 [--split-path SPLIT_PATH] [--instruments INSTRUMENTS]
                 [--film-ckpt FILM_CKPT] [--ft-budget FT_BUDGET]
                 [--ft-budget-out FT_BUDGET_OUT]
                 [--ft-steps FT_STEPS [FT_STEPS ...]]
                 [--ft-lrs FT_LRS [FT_LRS ...]]
                 [--k-shots K_SHOTS [K_SHOTS ...]] [--repeats REPEATS]
                 [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                 [--seed SEED] [--out-prefix OUT_PREFIX] [--progress PROGRESS]
                 ckpt

Stage C on ChestX-ray14: C3's sanity check, the fine-tuning budget selection,
and C4.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --mode {sanity,select-ft,c4,strict-reuse}
  --split-path SPLIT_PATH
  --instruments INSTRUMENTS
  --film-ckpt FILM_CKPT
  --ft-budget FT_BUDGET
                        JSON written by --mode select-ft
  --ft-budget-out FT_BUDGET_OUT
                        where --mode select-ft writes the chosen budget. Kept
                        apart from --out-prefix: sharing one path let the per-
                        cell dump overwrite it.
  --ft-steps FT_STEPS [FT_STEPS ...]
  --ft-lrs FT_LRS [FT_LRS ...]
  --k-shots K_SHOTS [K_SHOTS ...]
  --repeats REPEATS
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --out-prefix OUT_PREFIX
  --progress PROGRESS
```

### `c4_scarcity.py`

cwd `.`, command `python -m scripts.c4_scarcity --help`

```text
usage: c4_scarcity.py [-h] [--fitz-path FITZ_PATH] [--split {train,val,test}]
                      [--k-shots K_SHOTS [K_SHOTS ...]] [--repeats REPEATS]
                      [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                      [--seed SEED] [--film-ckpt FILM_CKPT]
                      [--label-field LABEL_FIELD] [--headline-no-refine]
                      [--wrong-source-maps WRONG_SOURCE_MAPS] [--zero-shot]
                      [--no-instruments] [--instrument-split-only]
                      [--representation-only] [--json-out JSON_OUT]
                      [--grid-out GRID_OUT] [--progress N]
                      ckpt

C4: the demographic scarcity sweep on Fitzpatrick17k.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --split {train,val,test}
  --k-shots K_SHOTS [K_SHOTS ...]
  --repeats REPEATS     paired Monte Carlo repeats per (task, K_T); reduces
                        within-task sampling noise but creates no new tasks
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --film-ckpt FILM_CKPT
                        optional matched FiLM checkpoint; adds FiLM +
                        transport
  --label-field LABEL_FIELD
                        annotation column used by the frozen semantic
                        instrument; the family protocol uses
                        nine_partition_label
  --headline-no-refine  use frozen linear transport without target-time
                        coordinate refinement for correct/wrong-source
                        headline arms
  --wrong-source-maps WRONG_SOURCE_MAPS
                        optional JSON mapping from replacement wrong-arm names
                        to {target_condition: source_condition}; used by the
                        locked hierarchical disease control
  --zero-shot           run K_T=0 with the four source/relation arms; target-
                        only is undefined and omitted
  --no-instruments      skip the two trained predictors; the fixed ITA
                        statistic and the distributional metrics still report
  --instrument-split-only
                        train frozen instruments only from the verified,
                        deduplicated images allocated by the supplied manifest
  --representation-only
                        evaluate only additive-basis correct-source transport
                        and the matched FiLM arm; intended for
```

### `c_select_table.py`

cwd `.`, command `python -m scripts.c_select_table --help`

```text
usage: c_select_table.py [-h] [--out OUT] [--chosen CHOSEN]

options:
  -h, --help       show this help message and exit
  --out OUT
  --chosen CHOSEN
```

### `check_fitz_episodes.py`

cwd `.`, command `python -m scripts.check_fitz_episodes --help`

```text
usage: check_fitz_episodes.py [-h] [--fitz-path FITZ_PATH]
                              [--k-shots K_SHOTS [K_SHOTS ...]]

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --k-shots K_SHOTS [K_SHOTS ...]
```

### `check_fitz_split.py`

cwd `.`, command `python -m scripts.check_fitz_split --help`

```text
usage: check_fitz_split.py [-h] [--root ROOT] split

positional arguments:
  split

options:
  -h, --help   show this help message and exit
  --root ROOT
```

### `check_source_controls.py`

cwd `.`, command `python -m scripts.check_source_controls --help`

```text
usage: check_source_controls.py [-h] --domainshift-path DOMAINSHIFT_PATH ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
```

### `cifar_full_ft.py`

cwd `.`, command `python -m scripts.cifar_full_ft --help`

```text
usage: cifar_full_ft.py [-h] --mode {select,evaluate}
                        [--domainshift-path DOMAINSHIFT_PATH]
                        [--split {train,val,test}] [--n-classes N_CLASSES]
                        [--k-shots K_SHOTS [K_SHOTS ...]]
                        [--ft-steps FT_STEPS [FT_STEPS ...]]
                        [--ft-lrs FT_LRS [FT_LRS ...]]
                        [--budget-out BUDGET_OUT] [--budget BUDGET]
                        [--out-prefix OUT_PREFIX] [--n-samples N_SAMPLES]
                        [--ddim-steps DDIM_STEPS] [--seed SEED]
                        [--progress PROGRESS]
                        ckpt

Validation-select and evaluate the unconstrained CIFAR full-fine-tuning
reference.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --mode {select,evaluate}
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
  --k-shots K_SHOTS [K_SHOTS ...]
  --ft-steps FT_STEPS [FT_STEPS ...]
  --ft-lrs FT_LRS [FT_LRS ...]
  --budget-out BUDGET_OUT
  --budget BUDGET
  --out-prefix OUT_PREFIX
  --n-samples N_SAMPLES
  --ddim-steps DDIM_STEPS
  --seed SEED
  --progress PROGRESS
```

### `cifar_table.py`

cwd `.`, command `python -m scripts.cifar_table --help`

```text
usage: cifar_table.py [-h] [--n-episodes N_EPISODES]
                      [--k-shots K_SHOTS [K_SHOTS ...]] [--n-noise N_NOISE]
                      [--m-source M_SOURCE] [--split {train,val,test}]
                      [--domainshift-path DOMAINSHIFT_PATH]
                      ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --n-noise N_NOISE     how many (t, eps) draws to average
  --m-source M_SOURCE   M_S: source images per episode (the source-evidence
                        sweep). Training used a fixed value; this varies it at
                        evaluation only.
  --split {train,val,test}
                        protocol: sweeps run on val; test is for the final
                        number only
  --domainshift-path DOMAINSHIFT_PATH
                        which split file to evaluate against; must be the one
                        the checkpoint was trained on, or the corruption-count
                        guard below fires
```

### `cifar_taskscarcity_compare.py`

cwd `.`, command `python -m scripts.cifar_taskscarcity_compare --help`

```text
usage: cifar_taskscarcity_compare.py [-h] --full-basis FULL_BASIS --full-film
                                     FULL_FILM --half-basis HALF_BASIS
                                     --half-film HALF_FILM --out OUT
                                     [--subset-label SUBSET_LABEL]
                                     [--subset-count SUBSET_COUNT]

Compare full-task and 50%-task CIFAR representation-strength runs.

options:
  -h, --help            show this help message and exit
  --full-basis FULL_BASIS
  --full-film FULL_FILM
  --half-basis HALF_BASIS
  --half-film HALF_FILM
  --out OUT
  --subset-label SUBSET_LABEL
                        label for the reduced meta-training-task arm
  --subset-count SUBSET_COUNT
                        number of retained training fine classes
```

### `compare_film_transport.py`

cwd `.`, command `python -m scripts.compare_film_transport --help`

```text
usage: compare_film_transport.py [-h] [--out OUT] nonlinear_json linear_json

Compare nonlinear and linear FiLM transport from paired generation JSON files.

positional arguments:
  nonlinear_json
  linear_json

options:
  -h, --help      show this help message and exit
  --out OUT
```

### `cxr_age_separation.py`

cwd `.`, command `python -m scripts.cxr_age_separation --help`

```text
usage: cxr_age_separation.py [-h] [--split-path SPLIT_PATH] [--n N]
                             [--repeats REPEATS] [--seed SEED]
                             [--view {all,PA,AP}] [--out OUT]

options:
  -h, --help            show this help message and exit
  --split-path SPLIT_PATH
  --n N                 films per set -- the generated set size
  --repeats REPEATS
  --seed SEED
  --view {all,PA,AP}    restrict to one view. The 0-30 bin carries the most AP
                        films, and AP and PA films differ far more than age
                        groups do, so a separation seen on all films may be
                        the view mix rather than age.
  --out OUT
```

### `cxr_select.py`

cwd `.`, command `python -m scripts.cxr_select --help`

```text
usage: cxr_select.py [-h] --out OUT runs [runs ...]

positional arguments:
  runs

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `fetch_cxr.py`

cwd `.`, command `python -m scripts.fetch_cxr --help`

```text
usage: fetch_cxr.py [-h] [--root ROOT] [--only {csv,zips,all}]

Fetch NIH ChestX-ray14 into CHESTXRAY_ROOT. Resumable; re-running costs
nothing.

options:
  -h, --help            show this help message and exit
  --root ROOT
  --only {csv,zips,all}
```

### `fetch_fitz.py`

cwd `.`, command `python -m scripts.fetch_fitz --help`

```text
usage: fetch_fitz.py [-h] [--limit LIMIT] [--workers WORKERS] [--host HOST]
                     [--manifest MANIFEST]

options:
  -h, --help           show this help message and exit
  --limit LIMIT        sample this many rows instead of all
  --workers WORKERS
  --host HOST          only fetch rows served by this host; empty string means
                       every host
  --manifest MANIFEST
```

### `fitz_compression_compare.py`

cwd `.`, command `python -m scripts.fitz_compression_compare --help`

```text
usage: fitz_compression_compare.py [-h] --result K=JSON --out OUT

Summarise the matched Fitzpatrick coordinate-compression evaluations.

options:
  -h, --help       show this help message and exit
  --result K=JSON
  --out OUT
```

### `fitz_select.py`

cwd `.`, command `python -m scripts.fitz_select --help`

```text
usage: fitz_select.py [-h] --out OUT runs [runs ...]

Select Fitzpatrick17k checkpoints using validation diseases only.

positional arguments:
  runs

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `fitz_zero_control.py`

cwd `.`, command `python -m scripts.fitz_zero_control --help`

```text
usage: fitz_zero_control.py [-h] --fitz-path FITZ_PATH --reference-json
                            REFERENCE_JSON --json-out JSON_OUT --txt-out
                            TXT_OUT [--progress PROGRESS]
                            ckpt

Add the strict z=0 generation control missing from the Fitzpatrick C4 sweep.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --fitz-path FITZ_PATH
  --reference-json REFERENCE_JSON
  --json-out JSON_OUT
  --txt-out TXT_OUT
  --progress PROGRESS
```

### `gen_specificity.py`

cwd `.`, command `python -m scripts.gen_specificity --help`

```text
usage: gen_specificity.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                          [--split {train,val,test}] [--n-classes N_CLASSES]
                          [--n-samples N_SAMPLES] [--ddim-steps DDIM_STEPS]
                          [--seed SEED] [--grid-out GRID_OUT]
                          [--skip-classifier]
                          ckpt

Does the task coordinate change what the model *generates*?

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
                        val classes to cover
  --n-samples N_SAMPLES
                        samples per (episode, coordinate)
  --ddim-steps DDIM_STEPS
  --seed SEED
  --grid-out GRID_OUT   write a paired visual grid here
  --skip-classifier
```

### `gen_strategies.py`

cwd `.`, command `python -m scripts.gen_strategies --help`

```text
usage: gen_strategies.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                         [--split {train,val,test}] [--n-classes N_CLASSES]
                         [--n-samples N_SAMPLES]
                         [--k-shots K_SHOTS [K_SHOTS ...]]
                         [--ddim-steps DDIM_STEPS] [--seed SEED]
                         [--m-source M_SOURCE] [--json-out JSON_OUT]
                         [--progress N] [--semantic] [--source-controls]
                         [--zero-shot] [--source-controls-only]
                         [--transport-only] [--grid-out GRID_OUT]
                         ckpt

Do the deployment strategies differ, when compared where the effect is
visible?

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
  --split {train,val,test}
  --n-classes N_CLASSES
  --n-samples N_SAMPLES
  --k-shots K_SHOTS [K_SHOTS ...]
  --ddim-steps DDIM_STEPS
  --seed SEED
  --m-source M_SOURCE   how many source images the encoder sees (M_S). Passing
                        it also switches the source support to nested prefixes
                        so that a sweep varies set size alone; the upper bound
                        is the source support pool, 300 by default
  --json-out JSON_OUT   write every per-episode value to this file. Summaries
                        are cheap to recompute from it and expensive to
                        recompute from nothing: without it, asking a different
                        question of the same run means generating every sample
                        again.
  --progress N          report progress to stderr every N episodes. The tables
                        are only printed once the whole sweep is done, so
                        without this a long run is indistinguishable from a
                        stalled one. Goes to stderr so the results file stays
                        clean; redirect the two streams separately.
  --semantic            add the two semantic readings A2 asks for: the share
                        of generated samples the 20-way instrument assigns to
                        the episode's own class, and a pooled KID in that
                        instrument's feature space. Costs a few minutes to
                        train the instrument, and its own held-out ceiling is
                        printed beside every verdict.
  --source-controls     add the mean, within-relation shuffled
```

### `gen_tree_tex.py`

cwd `.`, command `python -m scripts.gen_tree_tex --help`

```text
usage: gen_tree_tex.py [-h] [-o OUT] [--split-file SPLIT_FILE]

Emit the three-way class split as a TikZ picture, read from the split file
itself. The report shows which superclasses and fine classes fall into train,
validation and test. Typing that figure by hand would let it drift silently
from what the code loads, and a split diagram that disagrees with the split is
worse than no diagram. So the figure is generated from
artifacts/cifar100_domainshift.json, the same file the episode loader reads.
Usage: python scripts/gen_tree_tex.py [-o OUT.tex] [--split-file PATH] The
output is a bare tikzpicture body, meant to be pasted between
\begin{tikzpicture} and \end{tikzpicture} in the report. It expects the
colours `shared`, `coord` to be defined by the document preamble.

options:
  -h, --help            show this help message and exit
  -o OUT, --out OUT
  --split-file SPLIT_FILE
```

### `p3_fitz_separability.py`

cwd `.`, command `python -m scripts.p3_fitz_separability --help`

```text
usage: p3_fitz_separability.py [-h] [--split SPLIT] [--mapping MAPPING]
                               [--p2-zero P2_ZERO] [--root ROOT] [--out OUT]
                               [--batch BATCH] [--seed SEED]

Locked P3 source-only ResNet-18 separability diagnostic.

options:
  -h, --help         show this help message and exit
  --split SPLIT
  --mapping MAPPING
  --p2-zero P2_ZERO
  --root ROOT
  --out OUT
  --batch BATCH
  --seed SEED
```

### `plot_kt_curve.py`

cwd `.`, command `python -m scripts.plot_kt_curve --help`

```text
usage: plot_kt_curve.py [-h] --out OUT table

positional arguments:
  table

options:
  -h, --help  show this help message and exit
  --out OUT
```

### `plot_panel.py`

cwd `.`, command `python -m scripts.plot_panel --help`

```text
usage: plot_panel.py [-h] [--gmm GMM] [--cifar CIFAR] [--out OUT]

The coordinate-loss profile, Gaussian mixtures beside CIFAR.

options:
  -h, --help     show this help message and exit
  --gmm GMM
  --cifar CIFAR
  --out OUT
```

### `posthoc_controls.py`

cwd `.`, command `python -m scripts.posthoc_controls --help`

```text
usage: posthoc_controls.py [-h] [--domainshift-path DOMAINSHIFT_PATH]
                           [--split {train,val,test}]
                           [--n-episodes N_EPISODES] [--n-noise N_NOISE]
                           [--query-batch QUERY_BATCH] [--k-shot K_SHOT]
                           [--seed SEED] [--no-profile] [--by-timestep]
                           ckpt

The four-way control panel and the coordinate-loss profile, read off a
checkpoint.

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --domainshift-path DOMAINSHIFT_PATH
                        must be the split the checkpoint was trained on
  --split {train,val,test}
                        protocol: read on val; test is for the final number
                        only
  --n-episodes N_EPISODES
  --n-noise N_NOISE     (t, eps) draws per episode
  --query-batch QUERY_BATCH
                        target query images per episode; split in half, one
                        half to encode the abundant coordinate and one half to
                        score on
  --k-shot K_SHOT
  --seed SEED
  --no-profile
  --by-timestep         where in the noise schedule does the coordinate pay?
```

### `probe_cifar_z_bottlenecks.py`

cwd `.`, command `python -m scripts.probe_cifar_z_bottlenecks --help`

```text
usage: probe_cifar_z_bottlenecks.py [-h] [--out OUT] [--n-classes N_CLASSES]
                                    [--samples SAMPLES]
                                    [--ddim-steps DDIM_STEPS]
                                    [--retrieval-repeats RETRIEVAL_REPEATS]
                                    [--resume]

options:
  -h, --help            show this help message and exit
  --out OUT
  --n-classes N_CLASSES
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --resume
```

### `probe_transport.py`

cwd `.`, command `python -m scripts.probe_transport --help`

```text
usage: probe_transport.py [-h] [--split {train,val,test}]
                          [--n-episodes N_EPISODES]
                          [--k-shots K_SHOTS [K_SHOTS ...]]
                          [--m-abundant M_ABUNDANT]
                          ckpt

positional arguments:
  ckpt

options:
  -h, --help            show this help message and exit
  --split {train,val,test}
  --n-episodes N_EPISODES
  --k-shots K_SHOTS [K_SHOTS ...]
  --m-abundant M_ABUNDANT
                        target images used for the reference
```

### `run_cifar_priority7.py`

cwd `.`, command `python -m scripts.run_cifar_priority7 --help`

```text
usage: run_cifar_priority7.py [-h] [--out OUT]
                              [--phase {retrieval,timestep,generation,all}]
                              [--samples SAMPLES] [--ddim-steps DDIM_STEPS]
                              [--retrieval-repeats RETRIEVAL_REPEATS]
                              [--smoke]

options:
  -h, --help            show this help message and exit
  --out OUT
  --phase {retrieval,timestep,generation,all}
  --samples SAMPLES
  --ddim-steps DDIM_STEPS
  --retrieval-repeats RETRIEVAL_REPEATS
  --smoke
```

### `seed_spread.py`

cwd `.`, command `python -m scripts.seed_spread --help`

```text
usage: seed_spread.py [-h] [--metric {sw,sig}] [--out OUT]

options:
  -h, --help         show this help message and exit
  --metric {sw,sig}
  --out OUT
```

### `select_checkpoints.py`

cwd `.`, command `python -m scripts.select_checkpoints --help`

```text
usage: select_checkpoints.py [-h] [--title TITLE] --out OUT runs [runs ...]

Validation-select matched training runs from their diagnostic logs.

positional arguments:
  runs

options:
  -h, --help     show this help message and exit
  --title TITLE
  --out OUT
```

### `stage_b_panel.py`

cwd `.`, command `python -m scripts.stage_b_panel --help`

```text
usage: stage_b_panel.py [-h] [--ckpt CKPT] [--sweep] [--n-tasks N_TASKS]
                        [--k-shot K_SHOT] [--n-noise N_NOISE]
                        [--device DEVICE] [--out OUT]

Stage B: the cheap positive control on two-dimensional Gaussian mixtures.

options:
  -h, --help         show this help message and exit
  --ckpt CKPT
  --sweep            run the panel across the relatedness family as well
  --n-tasks N_TASKS
  --k-shot K_SHOT
  --n-noise N_NOISE
  --device DEVICE    cpu by default: this is the control that must not queue
                     behind anything on the GPU
  --out OUT
```

### `verify_fitz_archive.py`

cwd `.`, command `python -m scripts.verify_fitz_archive --help`

```text
usage: verify_fitz_archive.py [-h] [--source-root SOURCE_ROOT]
                              [--output-root OUTPUT_ROOT]

options:
  -h, --help            show this help message and exit
  --source-root SOURCE_ROOT
  --output-root OUTPUT_ROOT
```

# Detailed usage guide

All commands are run from the repository root with `uv run`, e.g.
`uv run python campaign_cli.py ...`. See the [README](../README.md) for setup.

Contents

1. [Concepts](#1-concepts)
2. [Data preparation: `preprocess_data.py`](#2-data-preparation)
3. [Fingerprints: `ecfp.py`](#3-fingerprints)
4. [Running campaigns: `campaign_cli.py`](#4-running-campaigns)
5. [Configuration reference](#5-configuration-reference)
6. [Strategies in detail](#6-strategies-in-detail)
7. [Campaign output files](#7-campaign-output-files)
8. [Cumulative hits statistics](#8-cumulative-hits-statistics)
9. [Vendi score of hits](#9-vendi-score-of-hits)
10. [Troubleshooting](#10-troubleshooting)

## 1. Concepts

- **Dataset**: a CSV with one molecule per row: an ID, a SMILES string and a
  numeric target (here `pCMC` for SurfPro).
- **Hit**: a molecule whose target lies inside the inclusive range `bounds = [low, high]`.
- **Campaign**: starts from an *initial set* of labelled molecules. In each
  *iteration* the strategy picks `batch_size` molecules from the *pool* (all
  not-yet-chosen molecules) and their true values are "revealed" from the CSV.
  After `n_iter` iterations (or when the pool is empty) the campaign stops.
- **Seed**: a random-number seed. Each seed gives an independent repeat
  (different initial set and random choices); statistics are mean and standard
  deviation across seeds.
- **Fingerprint (representation)**: a numeric vector per molecule (count-ECFP,
  2048 values). Strategies use these to compare molecules.
- **Vendi score**: a diversity measure. Roughly, the effective number of
  distinct molecules in a set (1 = all identical; N = all completely different).
  It is computed from Tanimoto similarity between fingerprints.

## 2. Data preparation

```sh
uv run python preprocess_data.py SurfPro
uv run python preprocess_data.py AqueousSolu
```

Reads `data/original/...` and writes `data/processed/<name>_processed.csv`.
Steps: remove rows without a target; remove all rows whose original SMILES is
duplicated; canonicalize SMILES with RDKit into a new `SMILES_canonical`
column and drop unparsable ones; remove rows that become duplicates after
canonicalization. Run from the repository root, since the paths are relative.
Processed files are already included, so this step is only needed to reproduce
them or add a dataset (add an entry to `DATASETS` at the top of the script).

## 3. Fingerprints

`ecfp.py` has two modes.

**Generate** count-based Morgan (ECFP) fingerprints, saved as JSON
`{smiles: [counts...]}`:

```sh
uv run python ecfp.py generate \
  --input data/processed/SurfPro_processed.csv \
  --smiles-column SMILES_canonical \
  --radius 3 --fp-size 2048 \
  --output representations/SurfPro_processed_count_ecfp_r3_n2048.json
```

If `--output` is omitted a descriptive name is created next to the input file.
Defaults: radius 3, size 2048. Stereochemistry is included in the atom
invariants. Fingerprint files are git-ignored, so generate them before running campaigns.

For AqueousSolu (large, about 160 MB):

```sh
uv run python ecfp.py generate -i data/processed/AqueousSolu_processed.csv \
  -o representations/AqueousSolu_processed_count_ecfp_r3_n2048.json
```

**Unique**: check how many molecules end up with identical fingerprints
(collisions make molecules indistinguishable to the strategies):

```sh
uv run python ecfp.py unique -i data/processed/SurfPro_processed.csv \
  --show-duplicates --save-duplicates representations/groups_duplicates/duplicates_SurfPro.json
```

## 4. Running campaigns

Everything is controlled by one TOML file.

```sh
uv run python campaign_cli.py --config examples/surfpro_ridge.toml --validate-only
uv run python campaign_cli.py --config examples/surfpro_ridge.toml
```

- `--validate-only` checks the config and all input files (columns, duplicate
  IDs, finite targets, fingerprint coverage) without running or writing anything.
- A run prints the strategy, the number of campaigns (seeds x k values), progress
  bars, and for each campaign its stopping reason and output folder.
- Exit code 2 = configuration error, 1 = execution error.
- Every run adds new files (UUID names); earlier results are never overwritten.
- Paths inside the TOML are resolved relative to the **TOML file's folder**;
  absolute paths and `~` also work.

Provided examples: [`surfpro_random.toml`](../examples/surfpro_random.toml),
[`surfpro_similarity.toml`](../examples/surfpro_similarity.toml),
[`surfpro_ridge.toml`](../examples/surfpro_ridge.toml). Copy one and edit it for
your own experiment.

Annotated version of the ridge example:

```toml
[data]
dataset    = "../data/processed/SurfPro_processed.csv"   # molecules + targets
features   = "../representations/SurfPro_processed_count_ecfp_r3_n2048.json"
id_col     = "SMILES_canonical"   # unique identifier column
smiles_col = "SMILES_canonical"   # column used to look up fingerprints
target_col = "pCMC"               # value to optimise

[campaign]
bounds     = [5.0, 7.0]           # hit range (inclusive)
n_iter     = 500                  # acquisition iterations
batch_size = 1                    # molecules picked per iteration
seeds      = [2, 6, 10, 14, 16, 20, 24, 28, 32, 36]   # one repeat per seed

[initialization]
method = "random"                 # or "diverse"
size   = 8                        # initial labelled molecules

[strategy]
kind        = "surrogate"         # random | similarity | surrogate
model       = "ridge"
acquisition = "target_center"     # prefer predictions close to the range centre
k_model     = [1]                 # sample from the top-k scored candidates

[execution]
n_jobs          = 10              # parallel processes (1 = sequential)
output_root     = "../results/campaigns"
save_predictions = false
```

## 5. Configuration reference

Unknown keys or sections are rejected. Required unless a default is shown.

| Section | Key | Meaning / constraints |
| --- | --- | --- |
| `data` | `dataset`, `features` | CSV file; JSON mapping SMILES to numeric vectors |
| `data` | `id_col`, `smiles_col`, `target_col` | Column names; IDs unique, targets finite numbers |
| `campaign` | `bounds` | Two floats, low < high |
| `campaign` | `n_iter` | Integer >= 0 |
| `campaign` | `batch_size` | Integer >= 1; similarity requires 1 |
| `campaign` | `seeds` | Unique integers in 0 ... 4294967295 |
| `initialization` | `method` | `random`, or `diverse` (greedily builds the initial set with the highest Vendi score; requires ID == SMILES in every row and non-negative fingerprints) |
| `initialization` | `size` | Integer >= 1, at most the number of rows |
| `strategy` | `kind` | `random`, `similarity`, `surrogate` |
| `strategy` | `model` | Surrogate only: `ridge`, `random_forest`, `gpr_rbf` |
| `strategy` | `acquisition` | Surrogate only: `target_center` or `probability_in_bounds` (the latter needs `gpr_rbf`) |
| `strategy` | `k_model` | Surrogate only: list of integers, each >= `batch_size` |
| `strategy` | `k_sim` | Similarity only: list of integers >= 1 |
| `strategy` | `sigma_scaler` | Width of the target-centred score, default 1.0 |
| `strategy` | `probability_epsilon` | Numerical floor, default 1e-12 |
| `model` (optional) | `alpha` | Ridge regularization, default 1.0 |
| `model` | `n_estimators` | Random-forest trees, default 200 |
| `model` | `normalize_y`, `n_restarts_optimizer`, `warm_start` | GPR options, defaults true, 10, true |
| `model` | `constant_value`, `length_scale`, `noise_level` | GPR kernel start values, defaults 1.0, 1.0, 0.01 |
| `model` | `constant_bounds`, `length_scale_bounds`, `noise_level_bounds` | GPR kernel bounds, defaults [1e-3,1e3], [1e-2,1e2], [1e-8,1e1] |
| `execution` | `n_jobs` | Parallel processes, default 1 |
| `execution` | `output_root` | Output folder (created if missing) |
| `execution` | `save_predictions` | Surrogate only: also save predictions for every iteration (default false) |

One campaign is run for every combination of seed and k value (`random` has one
per seed). Requesting more iterations than the pool allows only gives a
warning; the campaign stops when the pool is exhausted.

## 6. Strategies in detail

- **random**: picks molecules uniformly at random from the pool. Baseline.
- **similarity** (`k_sim`): picks one at random of the `k_sim` labelled molecules
  whose measured target is closest to the centre of `bounds`, then selects the unlabelled molecule most similar
  to it (Tanimoto on count fingerprints). Batch size must be 1. Larger `k_sim`
  explores more.
- **surrogate**: trains a model on labelled molecules, predicts all pool
  molecules and scores them. 
  - Models: `ridge` (linear), `random_forest`, `gpr_rbf` (Gaussian process).
  - `target_center`: score is a Gaussian bump centred on the middle of
    `bounds`; molecules predicted closest to the centre score highest.
  - `probability_in_bounds`: probability that the true value is inside
    `bounds` (uses GPR uncertainty).
  - `k_model`: the batch is drawn from the `k_model` highest-scoring molecules.
    `k_model = [1]` with batch size 1 is pure greedy selection. List several
    values (e.g. `[1, 5, 10]`) to run all of them.

## 7. Campaign output files

Each experiment folder has a short name derived from a fingerprint of the
resolved settings and input hashes. The per-run metadata contains the full
configuration, input hashes, and fingerprint. Existing results with older,
longer names can still be read; new runs are written to the shorter folder.

```
results/campaigns/<experiment_name>/
    seed_2/    seed_6/ ...    # files of one seed
    all/                      # copies of every seed's files  <-- use this for statistics
```

Per completed campaign (each with a UUID in the name):

| File | Content |
| --- | --- |
| `*_sampled_global_indices_<uuid>.json` | `{"indices": [...]}` cumulative CSV row indices: initial set first, then each iteration's picks |
| `*_sampled_ids_<uuid>.json` | Same, as ID values |
| `*_metadata_<uuid>.json` | Full resolved config, input hashes, seed, k, actual iteration count, stop reason |
| `*_target_unlab_pred_<uuid>.npz` | Only if `save_predictions = true` (surrogate) |

State 0 is the initial set; state *i* is after iteration *i*.

## 8. Cumulative hits statistics

```sh
uv run python campaign_cumulative_hits_stats.py \
  --results results/campaigns/<experiment_name>/all \
  --dataset data/processed/SurfPro_processed.csv \
  --target-column pCMC --target-range 5 7 \
  --output results/campaigns/ridge_cumulative_stats.csv
```

| Option | Meaning |
| --- | --- |
| `--results` | One experiment's `all/` folder (do not mix experiments) |
| `--dataset` | The CSV the campaign used |
| `--target-column`, `--target-range LOW HIGH` | Target and inclusive hit range |
| `--output` | CSV to write |
| `--source indices\|ids` | Read stored row indices (default) or IDs; with `ids` also give `--id-column` |
| `--ddof` | 0 (default) = population SD, 1 = sample SD |

Output columns: `iteration`; `target_column`, `target_lower`, `target_upper`;
`mean_count`, `std_count` (hits acquired at that iteration, averaged over
seeds); `mean_cumulative_count`, `std_cumulative_count` (total hits found up to
and including that iteration - the main quantity); `n_runs` (number of seeds).
Iteration 0 is the initial set.

## 9. Vendi score of hits

Takes only the hits found so far in each seed, computes their Vendi score
(from Tanimoto similarity of fingerprints), and averages over seeds per iteration.

```sh
uv run python campaign_vendi_hits_stats.py \
  --results results/campaigns/<experiment_name>/all \
  --dataset data/processed/SurfPro_processed.csv \
  --representations representations/SurfPro_processed_count_ecfp_r3_n2048.json \
  --target-column pCMC --target-range 5 7 \
  --smiles-column SMILES_canonical \
  --output results/campaigns/ridge_vendi_hits_5-7.csv
```

| Option | Meaning |
| --- | --- |
| `--representations` | Fingerprint JSON (same as `features` in the campaign) |
| `--smiles-column` | CSV column with SMILES for fingerprint lookup; repeat for multi-component mixtures |
| `--q` | Vendi order parameter, default 1 |
| `--missing raise\|skip` | What to do if a hit has no fingerprint (default: error) |
| `--combine concat\|mean` | How to combine fingerprints of several SMILES columns (default concat) |
| `--source`, `--id-column`, `--ddof` | As above |

Output columns: `iteration`, range, `q`, `mean`, `std`, `n_seeds`. A seed with
no hits yet contributes 0. Higher means the hits found are more diverse.

## 10. Troubleshooting

- *Config error (exit 2)*: read the message; run `--validate-only` first.
- *Fingerprint missing for some SMILES*: regenerate fingerprints from the same
  CSV and column that the campaign uses.
- *Slow or memory heavy*: lower `n_jobs`; Gaussian-process runs are the most expensive.
- *Windows output path too long*: set `execution.output_root` to a shorter absolute
  path, such as `C:/results`. Before running, the campaign enforces a conservative
  259 UTF-16 code-unit path limit even on systems with long-path support enabled.
- *Different environment name/location*: `UV_PROJECT_ENVIRONMENT=<dir> uv sync`, and use the same variable with `uv run`.

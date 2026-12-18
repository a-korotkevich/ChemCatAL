# Active learning for hit discovery

Offline, single-target active-learning (AL) campaigns on molecular datasets.
Starting from a small labelled set, a campaign repeatedly picks the next molecule
to "measure" from a pool of known values, with the aim of finding many
molecules whose target value falls in a chosen range ("hits"). Strategies:
random, similarity search, and surrogate models (ridge, random forest, GPR).
Two statistics are provided: cumulative number of hits and Vendi score
(diversity) of hits.

Full documentation: [docs/USAGE.md](docs/USAGE.md).

## Tested environment

This project was tested on macOS 15.5, Apple M4 (ARM64), using zsh 5.9.
The multi-line commands below use Unix shell syntax; on Windows PowerShell,
enter them on one line or use PowerShell's backtick line continuation.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (Python 3.13 is installed automatically if missing).

### 1. Set up the environment

```sh
git clone https://github.com/a-korotkevich/ChemCatAL.git
cd ChemCatAL
uv sync
```

This creates `.venv/` with all pinned dependencies from `uv.lock`. Run commands
with `uv run ...` (no manual activation needed). To use a different environment
folder: `UV_PROJECT_ENVIRONMENT=.venv-al uv sync`.

### 2. Generate ECFP fingerprints for SurfPro

Fingerprints are not stored in the repository. Generate count-based ECFPs
(radius 3, 2048 bits) from the processed dataset:

```sh
uv run python ecfp.py generate \
  --input data/processed/SurfPro_processed.csv \
  --smiles-column SMILES_canonical \
  --radius 3 --fp-size 2048 \
  --output representations/SurfPro_processed_count_ecfp_r3_n2048.json
```

### 3. Run an active-learning campaign

[examples/surfpro_ridge.toml](examples/surfpro_ridge.toml) runs a ridge-regression
campaign on the SurfPro dataset (target `pCMC`, hit range 5.0-7.0, 8 random
initial molecules, 500 iterations, 10 seeds, 10 parallel workers). Adjust
`n_jobs` to your CPU count.

```sh
# check inputs without running
uv run python campaign_cli.py --config examples/surfpro_ridge.toml --validate-only

# run
uv run python campaign_cli.py --config examples/surfpro_ridge.toml
```

Results are written to `results/campaigns/<experiment_name>/`, where the short
experiment name is based on a configuration fingerprint. Each experiment folder
contains one `seed_<n>/` folder per seed and an `all/` folder with copies of
every seed's files. The metadata JSON records the configuration and input hashes.
Statistics below are computed from `all/`. Older result folders remain readable.

### 4. Cumulative hits

Copy the path of the intended campaign's existing `all` folder and replace
`<path-to-campaign-all-folder>` after `--results` with that path. Keep the
quotes, especially if the path contains spaces. The folder should contain
`sampled_global_indices` JSON files; do not create an empty `all` folder.

```sh
uv run python campaign_cumulative_hits_stats.py \
  --results "<path-to-campaign-all-folder>" \
  --dataset data/processed/SurfPro_processed.csv \
  --target-column pCMC \
  --target-range 5 7 \
  --output results/campaigns/ridge_cumulative_stats.csv
```

Columns: `iteration`, `mean_count`/`std_count` (hits found at each iteration),
`mean_cumulative_count`/`std_cumulative_count` (running total), `n_runs`.

### 5. Vendi score of hits

Copy the same campaign's `all` folder path after `--results`, replacing the
placeholder and keeping the quotes:

```sh
uv run python campaign_vendi_hits_stats.py \
  --results "<path-to-campaign-all-folder>" \
  --dataset data/processed/SurfPro_processed.csv \
  --representations representations/SurfPro_processed_count_ecfp_r3_n2048.json \
  --target-column pCMC \
  --target-range 5 7 \
  --smiles-column SMILES_canonical \
  --output results/campaigns/ridge_vendi_hits_5-7.csv
```

Columns: `iteration`, `mean`/`std` (Vendi score of the hits found up to that
iteration, across seeds), `n_seeds`, plus the range and `q` used.

Use the same `--target-range` as the campaign's `bounds`.

## Repository contents

| File | Purpose |
| --- | --- |
| `preprocess_data.py` | Clean raw datasets (drop missing/duplicate/invalid SMILES, canonicalize) |
| `ecfp.py` | Generate count-ECFP fingerprints; check fingerprint uniqueness |
| `campaign_cli.py` | Command-line entry point for AL campaigns |
| `campaign_config.py`, `campaign_data.py`, `campaign_engine.py`, `acquisition_functions.py`, `mixture_representations.py` | Campaign internals |
| `campaign_cumulative_hits_stats.py` | Cumulative-hit statistics CSV |
| `campaign_vendi_hits_stats.py`, `campaign_vendi_stats.py`, `campaign_results.py` | Vendi-score statistics CSV and result reading |
| `examples/` | Ready-to-run TOML configurations |
| `data/` | Original and processed datasets |

Fingerprints (`representations/`) are git-ignored and must be generated with `ecfp.py`.

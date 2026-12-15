"""Execution of independent, reproducible single-target campaign simulations.

The caller supplies an already validated and resolved configuration. Persistence
uses the descriptive ``CampaignData.save_results`` API, not the legacy API.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from campaign_data import CampaignData


def _tanimoto(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Generalized Tanimoto kernel for nonnegative count fingerprints.

    Two zero vectors are treated as identical; one zero and one nonzero are
    dissimilar. This also gives a unit diagonal for Vendi's similarity matrix.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dot = x @ y.T
    denominator = np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - dot
    return np.divide(dot, denominator, out=np.ones_like(dot), where=denominator > 0)


def _diverse_initial_indices(X: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Greedily maximize Vendi score, breaking exact ties by dataset order."""
    if size == 0:
        return np.empty(0, dtype=np.int64)
    selected = [int(rng.integers(len(X)))]
    if size == 1:
        return np.asarray(selected, dtype=np.int64)
    from vendi_score import vendi

    available = np.ones(len(X), dtype=bool)
    available[selected] = False
    kernel = _tanimoto(X[selected], X[selected])
    while len(selected) < size:
        candidates = np.flatnonzero(available)
        cross = _tanimoto(X[selected], X[candidates])
        best_score = -np.inf
        best_index = None
        best_kernel = None
        for j, index in enumerate(candidates):
            trial = np.empty((len(selected) + 1, len(selected) + 1), dtype=float)
            trial[:-1, :-1] = kernel
            trial[:-1, -1] = trial[-1, :-1] = cross[:, j]
            trial[-1, -1] = 1.0
            score = float(vendi.score_K(trial, q=1))
            if score > best_score:
                best_score, best_index, best_kernel = score, int(index), trial
        if best_index is None:
            raise ValueError("Could not compute a finite Vendi score for initialization")
        selected.append(best_index)
        available[best_index] = False
        kernel = best_kernel
    return np.asarray(selected, dtype=np.int64)


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _experiment(config: dict, k: int | None, input_hashes: dict) -> tuple[str, str]:
    # Scheduling and seed lists do not change the scientific experiment.
    identity = copy.deepcopy(config)
    identity["campaign"].pop("seeds", None)
    identity["execution"].pop("n_jobs", None)
    identity["execution"].pop("output_root", None)
    identity["strategy"].pop("k_model", None)
    identity["strategy"].pop("k_sim", None)
    identity["selected_k"] = k
    identity["input_sha256"] = input_hashes
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()
    # Keep both the directory and the filename prefix short. Full settings and
    # the complete fingerprint are recorded in each run's metadata.
    return f"exp_{digest[:20]}", digest


def _validate_output_paths(output_root: Path, tasks: list[tuple], *, windows: bool) -> None:
    """Reject paths exceeding the conservative Windows MAX_PATH limit before running."""
    if not windows:
        return
    # This is the longest filename save_results writes, including a UUID.
    for _, seed, _, name, _, _, _ in tasks:
        filename = f"{name}_sampled_global_indices_{'0' * 36}.json"
        for folder in (f"seed_{seed}", "all"):
            path = output_root / name / folder / filename
            # Windows counts UTF-16 code units, including a terminating NUL.
            length = len(str(path).encode("utf-16-le")) // 2
            if length > 259:
                raise ValueError(
                    f"Campaign output path is {length} UTF-16 characters, exceeding "
                    f"the conservative Windows limit of 259: {path}. "
                    "Set execution.output_root to a shorter absolute path, such as "
                    "C:/results, and rerun the campaign."
                )


def _model(config: dict, seed: int, previous_kernel):
    strategy, settings = config["strategy"], config["model"]
    if strategy["model"] == "ridge":
        return Ridge(alpha=settings["alpha"])
    if strategy["model"] == "random_forest":
        return RandomForestRegressor(n_estimators=settings["n_estimators"], random_state=seed, n_jobs=1)
    if strategy["model"] == "gpr_rbf":
        kernel = previous_kernel
        if kernel is None or not settings["warm_start"]:
            kernel = (ConstantKernel(settings["constant_value"], tuple(settings["constant_bounds"]))
                      * RBF(settings["length_scale"], tuple(settings["length_scale_bounds"]))
                      + WhiteKernel(settings["noise_level"], tuple(settings["noise_level_bounds"])))
        return GaussianProcessRegressor(kernel=clone(kernel), normalize_y=settings["normalize_y"],
                                        n_restarts_optimizer=settings["n_restarts_optimizer"],
                                        random_state=seed)
    raise ValueError(f"Unsupported model: {strategy['model']!r}")


def _top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Highest scores first, with ties resolved by ascending pool order."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Acquisition scores must be finite")
    return np.argsort(-scores, kind="stable")[:min(k, len(scores))]


def _run_one(config: dict, seed: int, k: int | None, name: str,
             fingerprint: str, input_hashes: dict, position: int = 0) -> dict:
    # Thread limits also apply in the serial path and restore on exit.
    with threadpool_limits(limits=1):
        return _run_one_limited(config, seed, k, name, fingerprint, input_hashes, position)


def _run_one_limited(config: dict, seed: int, k: int | None, name: str,
                     fingerprint: str, input_hashes: dict, position: int = 0) -> dict:
    data, campaign = config["data"], config["campaign"]
    init, strategy, execution = config["initialization"], config["strategy"], config["execution"]
    rng = np.random.default_rng(seed)
    df = pd.read_csv(data["dataset"])
    if init["method"] == "diverse" and df[data["smiles_col"]].duplicated().any():
        raise ValueError("Diverse initialization requires unique dataset SMILES")

    # No global random seed: CampaignData's random_seed mutates global RNG state.
    state = CampaignData(df_labelled_source=df, feature_json_path=data["features"],
                         id_col=data["id_col"], component_smiles_cols=[data["smiles_col"]],
                         target_col=data["target_col"], allow_missing_components=False)
    if not np.all(np.isfinite(state.X)) or not np.all(np.isfinite(state.y_true)):
        raise ValueError("Feature vectors and targets must be finite")
    if init["size"] > state.n:
        raise ValueError("Initial size exceeds dataset size")
    if (init["method"] == "diverse" or strategy["kind"] == "similarity") and np.any(state.X < 0):
        raise ValueError("Tanimoto similarity requires nonnegative fingerprints")
    if init["method"] == "diverse":
        initial = _diverse_initial_indices(state.X, init["size"], rng)
        # Construct with initial_labelled_ids, as for externally selected samples.
        state = CampaignData(df_labelled_source=df, feature_json_path=data["features"],
                             id_col=data["id_col"], component_smiles_cols=[data["smiles_col"]],
                             target_col=data["target_col"], allow_missing_components=False,
                             initial_labelled_ids=state.ids[initial].tolist())
    else:
        initial = rng.choice(state.n, size=init["size"], replace=False)
        state.reveal_targets(initial)

    if strategy["kind"] != "random" and not len(initial):
        raise ValueError("Similarity and surrogate strategies require at least one initial sample")

    previous_kernel = None
    iterations = 0
    strategy_label = strategy["kind"]
    if strategy["kind"] == "surrogate":
        strategy_label = f"{strategy['model']}/{strategy['acquisition']}"
    progress = tqdm(
        total=campaign["n_iter"],
        desc=f"seed={seed} {strategy_label} k={k}",
        position=position,
        leave=True,
        dynamic_ncols=True,
        unit="iter",
    )
    while True:
        labelled = state.get_labelled_pool()
        unlabelled = state.get_unlabelled_pool()
        remaining = len(unlabelled.global_indices)
        predict = strategy["kind"] == "surrogate" and (iterations < campaign["n_iter"] or execution["save_predictions"])
        means = std = None
        if predict and remaining:
            model = _model(config, seed, previous_kernel)
            model.fit(labelled.X, labelled.y[:, 0])
            if strategy["model"] == "gpr_rbf":
                means, std = model.predict(unlabelled.X, return_std=True)
                previous_kernel = clone(model.kernel_)
            else:
                means = model.predict(unlabelled.X)
        elif predict:
            means = np.empty(0, dtype=float)

        # Each prediction array is aligned with the unlabelled pool implied by
        # the same entry in sampled_global_indices, including the final state.
        state.record_iteration(sampled_global_indices=labelled.global_indices,
                               sampled_targets=labelled.y,
                               unlab_predictions=means if execution["save_predictions"] else None)
        if remaining == 0 or iterations >= campaign["n_iter"]:
            progress.set_postfix(status="pool exhausted" if remaining == 0 else "complete",
                                 remaining=remaining)
            break

        batch = min(campaign["batch_size"], remaining)
        if strategy["kind"] == "random":
            chosen = rng.choice(remaining, size=batch, replace=False)
        elif strategy["kind"] == "similarity":
            from acquisition_functions import get_scores
            scores = get_scores(labelled.y[:, 0], campaign["bounds"], strategy["sigma_scaler"])
            best = _top_indices(scores, k)
            chosen_label = int(rng.choice(best))
            similarities = _tanimoto(labelled.X[chosen_label:chosen_label + 1], unlabelled.X)[0]
            chosen = np.asarray([int(np.argmax(similarities))])
        elif strategy["kind"] == "surrogate":
            from acquisition_functions import find_proba_in_bounds, get_scores
            if strategy["acquisition"] == "probability_in_bounds":
                scores = find_proba_in_bounds(means, std, campaign["bounds"], strategy["probability_epsilon"])
            else:
                scores = get_scores(means, campaign["bounds"], strategy["sigma_scaler"])
            best = _top_indices(scores, k)
            chosen = rng.choice(best, size=batch, replace=False)
        else:
            raise ValueError(f"Unsupported strategy: {strategy['kind']!r}")
        state.reveal_targets(unlabelled.global_indices[chosen])
        iterations += 1
        progress.update(1)
        progress.set_postfix(remaining=remaining - batch)

    progress.close()

    exhausted = remaining == 0
    metadata = {"config": copy.deepcopy(config), "seed": seed, "k": k,
                "experiment_name": name, "config_fingerprint": fingerprint,
                "input_sha256": input_hashes, "actual_iterations": iterations,
                "pool_exhausted": exhausted,
                "stop_reason": "pool_exhausted" if exhausted else "iteration_limit"}
    output_dir = Path(execution["output_root"]) / name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = state.save_results(experiment_name=name, output_dir=str(output_dir),
                               metadata=metadata, save_predictions=execution["save_predictions"])
    return {"seed": seed, "k": k, "experiment_name": name, "metadata": metadata,
            "saved_paths": paths, "status": "completed"}


def _copy_to_all(result: dict, output_root: Path) -> None:
    seed_dir = (output_root / result["experiment_name"] / f"seed_{result['seed']}").resolve()
    all_dir = seed_dir.parent / "all"
    all_dir.mkdir(parents=True, exist_ok=True)
    copies = {}
    for key, value in result["saved_paths"].items():
        if key in {"dir", "file_id"}:
            continue
        source = Path(value).resolve(strict=True)
        if source.parent != seed_dir or not source.is_file():
            raise ValueError(f"Saved result is not a file in the job directory: {source}")
        destination = all_dir / source.name
        # Exclusive creation makes collisions explicit, including concurrent runs.
        with source.open("rb") as reader:
            with destination.open("xb") as writer:
                try:
                    shutil.copyfileobj(reader, writer)
                except BaseException:
                    writer.close()
                    destination.unlink(missing_ok=True)
                    raise
        copies[key] = str(destination)
    result["all_paths"] = copies


def run_campaigns(config: dict) -> list[dict]:
    """Run the seed-by-k sweep and return per-job paths, metadata and status.

    The input is a validated, resolved configuration. The result order follows
    the k list, then the seed list, in both serial and process-parallel modes.
    Failed jobs or copies raise rather than silently reporting partial success.
    """
    config = copy.deepcopy(config)
    campaign, strategy, execution = config["campaign"], config["strategy"], config["execution"]
    if not Path(execution["output_root"]).is_absolute():
        raise ValueError("execution.output_root must be absolute")
    if strategy["kind"] == "similarity" and campaign["batch_size"] != 1:
        raise ValueError("Similarity strategy requires batch_size=1")
    if strategy["kind"] == "surrogate":
        if any(k < campaign["batch_size"] for k in strategy["k_model"]):
            raise ValueError("Each k_model must be at least batch_size")
        if strategy["acquisition"] == "probability_in_bounds" and strategy["model"] != "gpr_rbf":
            raise ValueError("probability_in_bounds requires gpr_rbf")
        ks = strategy["k_model"]
    elif strategy["kind"] == "similarity":
        ks = strategy["k_sim"]
    elif strategy["kind"] == "random":
        ks = [None]
    else:
        raise ValueError(f"Unsupported strategy: {strategy['kind']!r}")
    input_hashes = {key: _file_hash(config["data"][key]) for key in ("dataset", "features")}
    tasks = []
    for k in ks:
        name, fingerprint = _experiment(config, k, input_hashes)
        for seed in campaign["seeds"]:
            tasks.append((config, seed, k, name, fingerprint, input_hashes, len(tasks)))
    _validate_output_paths(Path(execution["output_root"]), tasks, windows=os.name == "nt")
    if execution["n_jobs"] == 1:
        results = [_run_one(*task) for task in tasks]
    else:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=execution["n_jobs"])(delayed(_run_one)(*task) for task in tasks)
    for result in results:
        _copy_to_all(result, Path(execution["output_root"]))
    return results
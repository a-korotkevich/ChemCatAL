"""Load and validate the TOML configuration for offline campaigns."""

from __future__ import annotations

import json
import math
import tomllib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ConfigError(ValueError):
    """A configuration or one of its input files is invalid."""


_SECTIONS = {
    "data": {"dataset", "features", "id_col", "smiles_col", "target_col"},
    "campaign": {"bounds", "n_iter", "batch_size", "seeds"},
    "initialization": {"method", "size"},
    "strategy": {"kind", "model", "acquisition", "k_model", "k_sim", "sigma_scaler", "probability_epsilon"},
    "model": {"alpha", "n_estimators", "normalize_y", "n_restarts_optimizer", "warm_start", "constant_value", "constant_bounds", "length_scale", "length_scale_bounds", "noise_level", "noise_level_bounds"},
    "execution": {"n_jobs", "output_root", "save_predictions"},
}
_MODEL_DEFAULTS: dict[str, Any] = {
    "alpha": 1.0,
    "n_estimators": 200,
    "normalize_y": True,
    "n_restarts_optimizer": 10,
    "warm_start": True,
    "constant_value": 1.0,
    "constant_bounds": [1e-3, 1e3],
    "length_scale": 1.0,
    "length_scale_bounds": [1e-2, 1e2],
    "noise_level": 0.01,
    "noise_level_bounds": [1e-8, 1e1],
}


def _required(table: dict[str, Any], key: str, section: str) -> Any:
    if key not in table:
        raise ConfigError(f"Missing required setting {section}.{key}")
    return table[key]


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a nonempty string")
    return value


def _integer(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: Any, name: str, *, minimum: float | None = None, strict: bool = False) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be a finite number")
    if minimum is not None and (result <= minimum if strict else result < minimum):
        operator = ">" if strict else ">="
        raise ConfigError(f"{name} must be {operator} {minimum}")
    return result


def _boolean(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ConfigError(f"{name} must be a boolean")
    return value


def _choice(value: Any, name: str, choices: set[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(f"{name} must be one of {', '.join(sorted(choices))}")
    return value


def _range(value: Any, name: str, *, positive: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"{name} must be an array of two numbers")
    result = [_number(v, name, minimum=0 if positive else None, strict=positive) for v in value]
    if result[0] >= result[1]:
        raise ConfigError(f"{name} must have a lower bound strictly below its upper bound")
    return result


def _int_list(value: Any, name: str, minimum: int) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{name} must be a nonempty array of integers")
    result = [_integer(v, name, minimum) for v in value]
    if len(set(result)) != len(result):
        raise ConfigError(f"{name} must contain unique values")
    return result


def _path(value: Any, name: str, base: Path) -> str:
    path = Path(_string(value, name)).expanduser()
    return str((base / path).resolve())


def _validate_inputs(config: dict[str, Any]) -> int:
    data = config["data"]
    for key in ("dataset", "features"):
        if not Path(data[key]).is_file():
            raise ConfigError(f"data.{key} is not an existing file: {data[key]}")

    columns = list(dict.fromkeys((data["id_col"], data["smiles_col"], data["target_col"])))
    try:
        frame = pd.read_csv(data["dataset"], usecols=lambda col: col in columns)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise ConfigError(f"Cannot read data.dataset CSV: {exc}") from exc
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ConfigError(f"data.dataset is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ConfigError("data.dataset must contain at least one row")
    ids = frame[data["id_col"]]
    smiles = frame[data["smiles_col"]]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise ConfigError("data.dataset IDs must not be missing or empty")
    if ids.duplicated().any():
        raise ConfigError("data.dataset IDs must be unique")
    if smiles.isna().any() or smiles.astype(str).str.strip().eq("").any():
        raise ConfigError("data.dataset SMILES must not be missing or empty")
    targets = pd.to_numeric(frame[data["target_col"]], errors="coerce")
    if not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ConfigError("data.dataset targets must be finite numeric values")
    if config["initialization"]["size"] > len(frame):
        raise ConfigError("initialization.size cannot exceed the number of dataset rows")
    if config["initialization"]["method"] == "diverse" and not ids.equals(smiles):
        raise ConfigError("diverse initialization requires IDs equal to SMILES for every row")

    try:
        with open(data["features"], encoding="utf-8") as handle:
            features = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ConfigError(f"Cannot read data.features JSON: {exc}") from exc
    if not isinstance(features, dict) or not features:
        raise ConfigError("data.features must be a nonempty JSON object keyed by SMILES")
    # CampaignData infers its vector dimension from the first entry, even if it
    # is not in the dataset. Validate it as well as all referenced entries.
    keys = set(smiles.astype(str))
    absent = keys.difference(features)
    if absent:
        raise ConfigError(f"data.features is missing {len(absent)} dataset SMILES; examples: {sorted(absent)[:3]}")
    first = next(iter(features))
    dimension = None
    for key in [first, *sorted(keys - {first})]:
        vector = features[key]
        if not isinstance(vector, list) or not vector or any(type(v) not in (int, float) for v in vector):
            raise ConfigError(f"Feature vector for {key!r} must be a nonempty array of finite numbers")
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                array = np.asarray(vector, dtype=np.float32)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ConfigError(f"Invalid feature vector for {key!r}: {exc}") from exc
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ConfigError(f"Feature vector for {key!r} must contain finite float32 values")
        if (key in keys and (config["strategy"]["kind"] == "similarity"
                or config["initialization"]["method"] == "diverse") and np.any(array < 0)):
            raise ConfigError(f"Tanimoto similarity requires nonnegative features; found negative value for {key!r}")
        if dimension is None:
            dimension = len(array)
        elif len(array) != dimension:
            raise ConfigError(f"Feature vector for {key!r} has length {len(array)}; expected {dimension}")
    return len(frame)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, normalize and validate a configuration and its CSV/JSON inputs.

    Relative paths are resolved against the TOML file's directory. Invalid
    inputs raise ConfigError; requested iterations beyond the pool warn.
    """
    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot load configuration {config_path}: {exc}") from exc
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ConfigError(f"Unknown configuration section(s): {', '.join(sorted(unknown))}")
    for section, allowed in _SECTIONS.items():
        if section not in raw:
            if section == "model":
                raw[section] = {}
            else:
                raise ConfigError(f"Missing required section [{section}]")
        if not isinstance(raw[section], dict):
            raise ConfigError(f"{section} must be a table")
        unknown = set(raw[section]) - allowed
        if unknown:
            raise ConfigError(f"Unknown setting(s) in [{section}]: {', '.join(sorted(unknown))}")

    d, c, i, s, m, e = (raw[name] for name in ("data", "campaign", "initialization", "strategy", "model", "execution"))
    data = {key: _path(_required(d, key, "data"), f"data.{key}", config_path.parent) for key in ("dataset", "features")}
    data.update({key: _string(_required(d, key, "data"), f"data.{key}") for key in ("id_col", "smiles_col", "target_col")})
    campaign = {
        "bounds": _range(_required(c, "bounds", "campaign"), "campaign.bounds"),
        "n_iter": _integer(_required(c, "n_iter", "campaign"), "campaign.n_iter", 0),
        "batch_size": _integer(_required(c, "batch_size", "campaign"), "campaign.batch_size", 1),
        "seeds": _int_list(_required(c, "seeds", "campaign"), "campaign.seeds", 0),
    }
    if any(seed > 2**32 - 1 for seed in campaign["seeds"]):
        raise ConfigError("campaign.seeds must be <= 4294967295")
    initialization = {
        "method": _choice(_required(i, "method", "initialization"), "initialization.method", {"random", "diverse"}),
        "size": _integer(_required(i, "size", "initialization"), "initialization.size", 1),
    }
    kind = _choice(_required(s, "kind", "strategy"), "strategy.kind", {"random", "similarity", "surrogate"})
    relevant = {"random": set(), "similarity": {"k_sim"}, "surrogate": {"model", "acquisition", "k_model"}}[kind]
    irrelevant = set(s).intersection({"model", "acquisition", "k_model", "k_sim"}) - relevant
    if irrelevant:
        raise ConfigError(f"Settings not applicable to strategy {kind!r}: {', '.join(sorted(irrelevant))}")
    strategy: dict[str, Any] = {
        "kind": kind,
        "sigma_scaler": _number(s.get("sigma_scaler", 1.0), "strategy.sigma_scaler", minimum=0, strict=True),
        "probability_epsilon": _number(s.get("probability_epsilon", 1e-12), "strategy.probability_epsilon", minimum=0, strict=True),
    }
    if kind == "similarity":
        if campaign["batch_size"] != 1:
            raise ConfigError("similarity strategy requires campaign.batch_size = 1")
        strategy["k_sim"] = _int_list(_required(s, "k_sim", "strategy"), "strategy.k_sim", 1)
    elif kind == "surrogate":
        strategy["model"] = _choice(_required(s, "model", "strategy"), "strategy.model", {"ridge", "random_forest", "gpr_rbf"})
        strategy["acquisition"] = _choice(_required(s, "acquisition", "strategy"), "strategy.acquisition", {"target_center", "probability_in_bounds"})
        strategy["k_model"] = _int_list(_required(s, "k_model", "strategy"), "strategy.k_model", 1)
        if min(strategy["k_model"]) < campaign["batch_size"]:
            raise ConfigError("every strategy.k_model must be >= campaign.batch_size")
        if strategy["acquisition"] == "probability_in_bounds" and strategy["model"] != "gpr_rbf":
            raise ConfigError("probability_in_bounds requires strategy.model = 'gpr_rbf'")
    model = {**_MODEL_DEFAULTS, **m}
    for key in ("alpha", "constant_value", "length_scale", "noise_level"):
        model[key] = _number(model[key], f"model.{key}", minimum=0, strict=key != "alpha")
    for key in ("n_estimators", "n_restarts_optimizer"):
        model[key] = _integer(model[key], f"model.{key}", 1 if key == "n_estimators" else 0)
    for key in ("normalize_y", "warm_start"):
        model[key] = _boolean(model[key], f"model.{key}")
    for key in ("constant_bounds", "length_scale_bounds", "noise_level_bounds"):
        model[key] = _range(model[key], f"model.{key}", positive=True)
    execution = {
        "n_jobs": _integer(e.get("n_jobs", 1), "execution.n_jobs", 1),
        "output_root": _path(_required(e, "output_root", "execution"), "execution.output_root", config_path.parent),
        "save_predictions": _boolean(e.get("save_predictions", False), "execution.save_predictions"),
    }
    config = {"data": data, "campaign": campaign, "initialization": initialization, "strategy": strategy, "model": model, "execution": execution}
    count = _validate_inputs(config)
    if initialization["size"] + campaign["n_iter"] * campaign["batch_size"] > count:
        warnings.warn("Requested iterations exceed the available pool; the campaign must stop when the pool is exhausted.", UserWarning, stacklevel=2)
    return config
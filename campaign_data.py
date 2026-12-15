from __future__ import annotations

import os
import json
import uuid
import random

from dataclasses import dataclass
from typing import Optional, Sequence, Literal

import numpy as np
import pandas as pd

from mixture_representations import (
    MixtureFeatureBuilder,
    MixtureRepresentationConfig,
)


TargetNormalization = Literal["none", "zscore", "minmax"]

@dataclass
class PoolView:
    global_indices: np.ndarray
    ids: np.ndarray
    component_smiles: np.ndarray
    X: np.ndarray
    y: Optional[np.ndarray]


class CampaignData:
    """
    General campaign container for active learning.

    Main design:
    - Every row is treated as a mixture.
    - A single molecule is a one-component mixture.
    - Duplicate rows are not dropped.
    - External row IDs must be unique.
    - Optional composition column containing SMILES can be provided
    - Molecular representations are built from a JSON mapping keyed by SMILES.
    - Optional parameters (extra tabular variables) can be appended.
    - Targets can be hidden/revealed for simulation or externally assigned
      for real campaigns.
    """

    def __init__(
        self,
        df_labelled_source: Optional[pd.DataFrame] = None,
        df_candidates: Optional[pd.DataFrame] = None,
        feature_json_path: Optional[str] = None,
        id_col: str = "row_id",
        component_smiles_cols: Optional[Sequence[str]] = ("SMILES_canonical",),
        component_weight_cols: Optional[Sequence[str]] = None,
        parameter_cols: Optional[Sequence[str]] = None,
        mixture_aggregation: Literal["mean",
                                     "sum",
                                     "weighted_mean",
                                     "mean_std",
                                     "concat",]
                                     = "mean",
        target_col: Optional[str] = None,
        target_cols: Optional[Sequence[str]] = None,
        initial_labelled_ids: Optional[Sequence] = None,
        num_init_rand_guess: Optional[int] = None,
        random_seed: Optional[int] = None,
        target_normalization: TargetNormalization = "none",
        normalize_parameters: bool = False,
        allow_missing_components: bool = True,
        dtype_features=np.float32,
        dtype_targets=np.float32,
    ):
        self.id_col = id_col
        self.component_smiles_cols = list(component_smiles_cols or [])
        self.has_composition_features = len(self.component_smiles_cols) > 0

        self.parameter_cols = list(parameter_cols or [])

        self.component_weight_cols = (
            list(component_weight_cols)
            if component_weight_cols is not None
            else None
        )

        if self.component_weight_cols is not None and not self.has_composition_features:
            raise ValueError(
                "component_weight_cols were provided, but component_smiles_cols is empty. "
                "Weights only make sense when composition features are used."
    )
        
        if self.has_composition_features and not feature_json_path:
            raise ValueError(
                "feature_json_path is required when component_smiles_cols are provided."
            )

        if not self.has_composition_features and not self.parameter_cols:
            raise ValueError(
                "Either component_smiles_cols or parameter_cols must be provided."
            )
        self.mixture_aggregation = mixture_aggregation #how are the features aggregated
        
        if target_cols is not None and target_col is not None:
            raise ValueError("Provide either target_col or target_cols, not both.")

        if target_cols is None and target_col is not None:
            target_cols = [target_col]

        self.target_cols = list(target_cols or [])
        self.target_col = self.target_cols[0] if len(self.target_cols) == 1 else None

        self.target_normalization = target_normalization
        self.normalize_parameters = normalize_parameters
        self.allow_missing_components = allow_missing_components #can some smiles be missing in some rows?
        self.dtype_features = dtype_features
        self.dtype_targets = dtype_targets
        
        #Make sure the necessary things are provided
        if not feature_json_path:
            raise ValueError("feature_json_path is required.")

        if df_labelled_source is None and df_candidates is None:
            raise ValueError("At least one dataframe must be provided.")

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        #Load features and dataframes
        self.feature_map = (
            self._load_feature_map(feature_json_path)
            if self.has_composition_features
            else None
        )

        self.df_all = self._build_master_dataframe(
            df_labelled_source=df_labelled_source,
            df_candidates=df_candidates,
        )
        
        #Make sure necessary columns are provided
        self._validate_columns()
        self._validate_unique_ids()

        self.n = len(self.df_all)
        
        #ids - numpy array with ids, id_to_idx - dict{id:idx]}
        self.ids = self.df_all[self.id_col].to_numpy()
        self.id_to_idx = {row_id: i for i, row_id in enumerate(self.ids)}
        
        #get components smiles if smiles are present, otherwise fill w nans
        if self.has_composition_features:
            self.component_smiles = (
                self.df_all[self.component_smiles_cols]
                .astype(object)
                .to_numpy()
            )
        else:
            self.component_smiles = np.full(
                (self.n, 1),
                np.nan,
                dtype=object,
            )
        
        #Build inputs
        self.X_composition = (
            self._build_mixture_feature_matrix()
            if self.has_composition_features
            else None
        )

        self.X_parameters_raw = self._build_parameter_feature_matrix()
        self.parameter_stats = self._compute_parameter_stats(self.X_parameters_raw)
        self.X_parameters = self._normalize_parameter_matrix(self.X_parameters_raw)

        self.X = self._combine_feature_blocks()
        
        #Build outputs
        self.y_true_raw = self._build_true_targets_array()
        self.target_stats = self._compute_target_stats(self.y_true_raw)
        self.y_true = self._normalize_targets_array(self.y_true_raw)
        
        #Starting candidates and samples
        if "candidates" in self.df_all["_source"].values:
            #If we have a real unlabelled catalogue
            self.in_candidate_pool = (self.df_all["_source"].eq("candidates").to_numpy())
                                                                        
        else:
            #If we run a simulation campaign
            self.in_candidate_pool = np.ones(self.n, dtype=bool)

        self.is_sampled = np.zeros(self.n, dtype=bool)
        if self.y_true is None:
            self.y_observed = None
        else:
            self.y_observed = np.full_like(self.y_true, np.nan, dtype=self.dtype_targets)

        if df_candidates is not None:
            self._initialize_observed_from_labelled_source()

        
        #histroy dict for logging
        self.history = {
            "num_in_range": [],
            "sampled_global_indices": [],
            "sampled_ids": [],
            "sampled_component_smiles": [],
            "sampled_targets": [],
            "unlab_predictions": [],
        }
        
        #Seeding the campaign
        if initial_labelled_ids is not None:
            #Externaly provided samples
            init_idxs = self.ids_to_indices(initial_labelled_ids)
            self.reveal_targets(init_idxs)

        elif num_init_rand_guess is not None:
            #Random sampling of some elements
            if num_init_rand_guess > self.n:
                raise ValueError(
                    "num_init_rand_guess cannot be larger than number of rows."
                )
            self._get_init_random_set(num_init_rand_guess)
            

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    
    #Load {smiles:fea} json
    def _load_feature_map(self, feature_json_path: str) -> dict:
        with open(feature_json_path, "r") as f:
            feature_map = json.load(f)
        
        if not isinstance(feature_map, dict):
            raise ValueError("Feature JSON must decode to a dictionary.")

        return feature_map
    
    #Construct a master dataframe from labelled and candidate dataframes
    def _build_master_dataframe(
        self,
        df_labelled_source: Optional[pd.DataFrame],
        df_candidates: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        frames = []

        if df_labelled_source is not None:
            df1 = df_labelled_source.copy()
            df1["_source"] = "labelled_source"
            frames.append(df1)

        if df_candidates is not None:
            df2 = df_candidates.copy()
            df2["_source"] = "candidates"
            frames.append(df2)

        df = pd.concat(frames, ignore_index=True)
        return df.reset_index(drop=True)

    def _validate_columns(self) -> None:
        
        required = [self.id_col]

        if self.has_composition_features:
            required += self.component_smiles_cols

            if self.component_weight_cols is not None:
                required += self.component_weight_cols

        missing = [c for c in required if c not in self.df_all.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        for col in self.target_cols:
            if col not in self.df_all.columns:
                self.df_all[col] = np.nan

        missing_parameters = [
            c for c in self.parameter_cols
            if c not in self.df_all.columns
        ]
        if missing_parameters:
            raise ValueError(f"Missing parameter columns: {missing_parameters}")

        if self.target_normalization not in {"none", "zscore", "minmax"}:
            raise ValueError(
                "target_normalization must be one of: 'none', 'zscore', 'minmax'."
            )
    
    #Check if every row has a unique id
    def _validate_unique_ids(self) -> None:
        duplicated = self.df_all[self.id_col].duplicated(keep=False)
        if duplicated.any():
            dup_examples = self.df_all.loc[duplicated, self.id_col].head(5).tolist()
            raise ValueError(
                f"id_col='{self.id_col}' must be unique. "
                f"Duplicate examples: {dup_examples}"
            )
    #Building a matrix of SMILES-derived features (row is a fea vector)
    def _build_mixture_feature_matrix(self) -> Optional[np.ndarray]:
        
        if not self.has_composition_features:
            return None

        if self.feature_map is None:
            raise ValueError("feature_map is unavailable.")

        config = MixtureRepresentationConfig(
            component_smiles_cols=self.component_smiles_cols,
            component_weight_cols=self.component_weight_cols,
            aggregation=self.mixture_aggregation,
            allow_missing_components=self.allow_missing_components,
            dtype=self.dtype_features,
        )

        builder = MixtureFeatureBuilder(
            feature_map=self.feature_map,
            config=config,
        )

        return builder.build_matrix(self.df_all)
    
    def _build_parameter_feature_matrix(self) -> Optional[np.ndarray]:
        
        if not self.parameter_cols:
            return None

        return self.df_all[self.parameter_cols].to_numpy(
            dtype=self.dtype_features
    )
    
    #Concat of molecular features and parameters
    def _combine_feature_blocks(self) -> np.ndarray:
        
        if self.X_composition is None and self.X_parameters is None:
            raise ValueError(
                "No features were built. Provide component_smiles_cols or parameter_cols."
            )

        if self.X_composition is None:
            return self.X_parameters.astype(self.dtype_features, copy=False)

        if self.X_parameters is None:
            return self.X_composition.astype(self.dtype_features, copy=False)

        return np.concatenate(
            [self.X_composition, self.X_parameters],
            axis=1,
        ).astype(self.dtype_features, copy=False)
    
    #Construct array of targets
    def _build_true_targets_array(self) -> Optional[np.ndarray]:
        if not self.target_cols:
            return None

        return self.df_all[self.target_cols].to_numpy(dtype=self.dtype_targets)
    
    def _initialize_observed_from_labelled_source(self) -> None:
        """
        For a real campaign: fill known y_observed values from labelled source.

        Multi-target behavior:
        - Individual NaNs are allowed.
        - A labelled-source row with all targets NaN is rejected.
        """

        if self.y_true is None:
            return

        labelled_source_mask = self.df_all["_source"].eq("labelled_source").to_numpy()

        if not np.any(labelled_source_mask):
            return

        labelled_indices = np.flatnonzero(labelled_source_mask)

        all_missing_truth = np.all(np.isnan(self.y_true[labelled_indices]), axis=1)

        if np.any(all_missing_truth):
            bad = labelled_indices[all_missing_truth][:5]
            raise ValueError(
                "df_labelled_source contains rows where all target values are NaN. "
                f"Example indices: {bad.tolist()}"
            )

        self.y_observed[labelled_indices] = self.y_true[labelled_indices]
        self.is_sampled[labelled_indices] = True
        self.in_candidate_pool[labelled_indices] = False

    def _get_init_random_set(self, num_init_rand_guess: int) -> None:
        
        init_idxs = random.sample(range(self.n), num_init_rand_guess)
        self.reveal_targets(init_idxs)


    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    #z-score statistics of parameters
    
    def _compute_parameter_stats(
        
        self,
        X: Optional[np.ndarray],
    ) -> Optional[dict]:
        if X is None:
            return None

        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std = np.where(std == 0, 1.0, std)

        return {
            "mean": mean,
            "std": std,
        }


    #selected statistics of targets
    def _compute_target_stats(
        self,
        y: Optional[np.ndarray],
    ) -> Optional[dict]:
        if y is None:
            return None

        y = np.asarray(y, dtype=self.dtype_targets)

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if self.target_normalization == "none":
            return None

        n_targets = y.shape[1]

        if self.target_normalization == "zscore":
            mean = np.full(n_targets, np.nan, dtype=self.dtype_targets)
            std = np.ones(n_targets, dtype=self.dtype_targets)

            for j in range(n_targets):
                valid = ~np.isnan(y[:, j])
                if np.any(valid):
                    mean[j] = np.nanmean(y[:, j])
                    s = np.nanstd(y[:, j])
                    std[j] = 1.0 if s == 0 else s

            return {
                "mode": "zscore",
                "mean": mean,
                "std": std,
            }

        if self.target_normalization == "minmax":
            y_min = np.full(n_targets, np.nan, dtype=self.dtype_targets)
            y_max = np.full(n_targets, np.nan, dtype=self.dtype_targets)
            scale = np.ones(n_targets, dtype=self.dtype_targets)

            for j in range(n_targets):
                valid = ~np.isnan(y[:, j])
                if np.any(valid):
                    y_min[j] = np.nanmin(y[:, j])
                    y_max[j] = np.nanmax(y[:, j])
                    s = y_max[j] - y_min[j]
                    scale[j] = 1.0 if s == 0 else s

            return {
                "mode": "minmax",
                "min": y_min,
                "max": y_max,
                "scale": scale,
            }

        raise ValueError(f"Unknown target_normalization: {self.target_normalization}")
        
    #Normalize parameters
    def _normalize_parameter_matrix(
        
        self,
        X: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if X is None:
            return None

        if not self.normalize_parameters:
            return X.astype(self.dtype_features, copy=False)

        if self.parameter_stats is None:
            raise ValueError("Parameter normalization stats are unavailable.")

        mean = self.parameter_stats["mean"]
        std = self.parameter_stats["std"]

        Xn = (X - mean) / std
        return Xn.astype(self.dtype_features, copy=False)
    
    #Normalize targets once at the start
    def _normalize_targets_array(
        self,
        y: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if y is None:
            return None

        return self.transform_targets(y)
        
    #Denormalize targets
    def inverse_transform_targets(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=self.dtype_targets)

        original_ndim = y.ndim

        if y.ndim == 1:
            if len(self.target_cols) == 1:
                yy = y.reshape(-1, 1)
            else:
                yy = y.reshape(1, -1)
        else:
            yy = y.copy()

        if self.target_normalization == "none" or self.target_stats is None:
            return y

        yy = yy.astype(self.dtype_targets, copy=True)

        if self.target_stats["mode"] == "zscore":
            yy = yy * self.target_stats["std"] + self.target_stats["mean"]

        elif self.target_stats["mode"] == "minmax":
            yy = yy * self.target_stats["scale"] + self.target_stats["min"]

        else:
            raise ValueError(f"Unknown target stats mode: {self.target_stats['mode']}")

        if original_ndim == 1:
            return yy.reshape(-1)

        return yy
    
    #Denormalize parameters
    def transform_parameters(self, X_parameters_new: np.ndarray) -> np.ndarray:
        
        X_parameters_new = np.asarray(X_parameters_new, dtype=self.dtype_features)

        if not self.normalize_parameters:
            return X_parameters_new

        if self.parameter_stats is None:
            raise ValueError("No parameter normalization stats are available.")

        mean = self.parameter_stats["mean"]
        std = self.parameter_stats["std"]

        return ((X_parameters_new - mean) / std).astype(
            self.dtype_features,
            copy=False,
        )

    
    #General target normalization method
    def transform_targets(self, y_raw: np.ndarray) -> np.ndarray:
        """
        Normalize target values using fixed campaign statistics.

        Supports:
        - shape (n_targets,)
        - shape (n_rows, n_targets)

        NaNs are preserved.
        """
        y_raw = np.asarray(y_raw, dtype=self.dtype_targets)

        original_ndim = y_raw.ndim

        if y_raw.ndim == 1:
            if len(self.target_cols) == 1:
                y = y_raw.reshape(-1, 1)
            else:
                y = y_raw.reshape(1, -1)
        else:
            y = y_raw.copy()

        if self.target_normalization == "none" or self.target_stats is None:
            return y_raw.astype(self.dtype_targets, copy=False)

        y = y.astype(self.dtype_targets, copy=True)

        if self.target_stats["mode"] == "zscore":
            mean = self.target_stats["mean"]
            std = self.target_stats["std"]

            for j in range(y.shape[1]):
                valid = ~np.isnan(y[:, j])
                y[valid, j] = (y[valid, j] - mean[j]) / std[j]

        elif self.target_stats["mode"] == "minmax":
            y_min = self.target_stats["min"]
            scale = self.target_stats["scale"]

            for j in range(y.shape[1]):
                valid = ~np.isnan(y[:, j])
                y[valid, j] = (y[valid, j] - y_min[j]) / scale[j]

        else:
            raise ValueError(f"Unknown target stats mode: {self.target_stats['mode']}")

        y = y.astype(self.dtype_targets, copy=False)

        if original_ndim == 1 and len(self.target_cols) > 1:
            return y.reshape(-1)

        if original_ndim == 1 and len(self.target_cols) == 1:
            return y.reshape(-1)

        return y
    # ------------------------------------------------------------------
    # ID/index mapping
    # ------------------------------------------------------------------

    def ids_to_indices(self, ids: Sequence) -> np.ndarray:
        missing = [x for x in ids if x not in self.id_to_idx]
        if missing:
            raise ValueError(f"{len(missing)} ids not found. Example: {missing[:5]}")

        return np.array([self.id_to_idx[x] for x in ids], dtype=np.int64)

    def indices_to_ids(self, indices: Sequence[int]) -> np.ndarray:
        return self.ids[np.asarray(indices, dtype=np.int64)]

    def indices_to_component_smiles(self, indices: Sequence[int]) -> np.ndarray:
        return self.component_smiles[np.asarray(indices, dtype=np.int64)]
    
    @property
    def is_labelled(self) -> np.ndarray:
        """
        Row-level labelled mask.

        A row is labelled if at least one target value is observed.
        """
        if self.y_observed is None:
            return np.zeros(self.n, dtype=bool)

        return np.any(~np.isnan(self.y_observed), axis=1)


    @property
    def is_fully_labelled(self) -> np.ndarray:
        """
        Row-level fully-labelled mask.

        A row is fully labelled if all target columns are observed.
        """
        if self.y_observed is None:
            return np.zeros(self.n, dtype=bool)

        return np.all(~np.isnan(self.y_observed), axis=1)


    @property
    def is_unlabelled(self) -> np.ndarray:
        """
        Row-level unlabelled mask.

        A row is unlabelled if all target values are missing.
        """
        if self.y_observed is None:
            return np.ones(self.n, dtype=bool)

        return np.all(np.isnan(self.y_observed), axis=1)


    @property
    def is_partially_labelled(self) -> np.ndarray:
        """
        Row-level partially-labelled mask.

        A row is partially labelled if some but not all targets are observed.
        """
        if self.y_observed is None:
            return np.zeros(self.n, dtype=bool)

        has_some = np.any(~np.isnan(self.y_observed), axis=1)
        has_missing = np.any(np.isnan(self.y_observed), axis=1)

        return has_some & has_missing

    @property
    def is_available_for_acquisition(self) -> np.ndarray:
        return self.in_candidate_pool & self.is_unlabelled

    # ------------------------------------------------------------------
    # Campaign state operations
    # ------------------------------------------------------------------

    def reveal_targets(
        self,
        indices,
        record_history: bool = False,
        num_in_range: Optional[int] = None,
    ) -> np.ndarray:

        idx = np.asarray(indices, dtype=np.int64)

        if self.y_true is None:
            raise ValueError("No stored targets are available to reveal.")

        all_missing_truth = np.all(np.isnan(self.y_true[idx]), axis=1)

        if np.any(all_missing_truth):
            bad = idx[all_missing_truth][:5]
            raise ValueError(
                "Stored targets are unavailable for sampled rows because all target "
                f"columns are NaN. Example indices: {bad.tolist()}"
            )

        vals = self.y_true[idx].copy()

        self.is_sampled[idx] = True
        self.y_observed[idx] = vals

        if record_history:
            if num_in_range is None:
                raise ValueError(
                    "num_in_range must be provided when record_history=True."
                )

            self.record_iteration(
                num_in_range=num_in_range,
                sampled_global_indices=idx,
                sampled_targets=vals,
            )

        return vals

    def set_observed_targets(
        self,
        indices,
        targets,
        record_history: bool = False,
        num_in_range: Optional[int] = None,
    ) -> np.ndarray:

        if self.y_observed is None:
            raise ValueError("No target columns were configured.")

        idx = np.asarray(indices, dtype=np.int64)
        vals_raw = np.asarray(targets, dtype=self.dtype_targets)

        if vals_raw.ndim == 1:
            if len(idx) == 1:
                vals_raw = vals_raw.reshape(1, -1)
            elif len(self.target_cols) == 1:
                vals_raw = vals_raw.reshape(-1, 1)
            else:
                raise ValueError(
                    "For multiple indices and multiple target columns, targets must "
                    "have shape (n_indices, n_targets)."
                )

        if vals_raw.shape[0] != len(idx):
            raise ValueError("targets must have the same number of rows as indices.")

        if vals_raw.shape[1] != len(self.target_cols):
            raise ValueError(
                f"targets must have {len(self.target_cols)} columns, one for each "
                f"target column: {self.target_cols}"
            )

        vals_store = self.transform_targets(vals_raw)

        self.is_sampled[idx] = True
        self.y_observed[idx] = vals_store

        if record_history:
            if num_in_range is None:
                raise ValueError(
                    "num_in_range must be provided when record_history=True."
                )

            self.record_iteration(
                num_in_range=num_in_range,
                sampled_global_indices=idx,
                sampled_targets=vals_store,
            )

        return vals_store
    

    def mark_sampled_without_targets(self, indices: Sequence[int]) -> None:
        #Useful if a campaign is just a1 iteration, and we want to suggest the nex round
        idx = np.asarray(indices, dtype=np.int64)
        self.is_sampled[idx] = True

    def exclude_from_candidates(self, indices: Sequence[int]) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        self.in_candidate_pool[idx] = False

    def include_as_candidates(self, indices: Sequence[int]) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        self.in_candidate_pool[idx] = True

    # ------------------------------------------------------------------
    # Accessing pools 
    # ------------------------------------------------------------------

    def get_labelled_pool(self) -> PoolView:
        
        idx = np.flatnonzero(self.is_labelled)

        return PoolView(
            global_indices=idx,
            ids=self.ids[idx],
            component_smiles=self.component_smiles[idx],
            X=self.X[idx],
            y=self.y_observed[idx] if self.y_observed is not None else None,
        )

    def get_unlabelled_pool(self) -> PoolView:
        
        idx = np.flatnonzero(self.is_unlabelled)

        return PoolView(
            global_indices=idx,
            ids=self.ids[idx],
            component_smiles=self.component_smiles[idx],
            X=self.X[idx],
            y=None,
        )
    
    def get_available_for_acquisition(self) -> PoolView:
        #Those that are candidates and have a target which is not revealed
        idx = np.flatnonzero(self.is_available_for_acquisition)

        return PoolView(
            global_indices=idx,
            ids=self.ids[idx],
            component_smiles=self.component_smiles[idx],
            X=self.X[idx],
            y=None,
        )

    def get_sampled_pool(self) -> PoolView:
        idx = np.flatnonzero(self.is_sampled)

        y = None
        if self.y_observed is not None:
            y = self.y_observed[idx]
            if np.all(np.isnan(y)):
                y = None

        return PoolView(
            global_indices=idx,
            ids=self.ids[idx],
            component_smiles=self.component_smiles[idx],
            X=self.X[idx],
            y=y,
        )

    def get_row_features(self, indices: Sequence[int]) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        return self.X[idx]

    def get_row_targets_if_stored(
        self,
        indices: Sequence[int],
    ) -> Optional[np.ndarray]:
        if self.y_true is None:
            return None

        idx = np.asarray(indices, dtype=np.int64)
        return self.y_true[idx]

    def get_row_dataframe(self, indices: Sequence[int]) -> pd.DataFrame:
        idx = np.asarray(indices, dtype=np.int64)
        return self.df_all.iloc[idx].copy()
    

    #-------------------------------
    #Getting NaNs information
    #-------------------------------

    def get_labelled_nan_indices(
        self,
        target_col: Optional[str] = None,
    ) -> dict | np.ndarray:
        """
        Find global indices in the labelled pool where observed target values are NaN.

        Parameters
        ----------
        target_col:
            If provided, return indices where this specific target column is NaN.
            If None, return a dictionary {target_col: indices} for all target columns.

        Returns
        -------
        dict or np.ndarray
            Global row indices from the labelled pool with NaN observed targets.
        """
        if self.y_observed is None:
            raise ValueError("No observed target array is available.")

        labelled_idx = np.flatnonzero(self.is_labelled)

        if len(labelled_idx) == 0:
            if target_col is None:
                return {col: np.array([], dtype=np.int64) for col in self.target_cols}
            return np.array([], dtype=np.int64)

        y_lab = self.y_observed[labelled_idx]

        if y_lab.ndim == 1:
            y_lab = y_lab.reshape(-1, 1)

        if target_col is not None:
            if target_col not in self.target_cols:
                raise ValueError(
                    f"Unknown target_col={target_col!r}. "
                    f"Available target columns: {self.target_cols}"
                )

            j = self.target_cols.index(target_col)
            return labelled_idx[np.isnan(y_lab[:, j])]

        return {
            col: labelled_idx[np.isnan(y_lab[:, j])]
            for j, col in enumerate(self.target_cols)
        }
    # ------------------------------------------------------------------
    # Campaign logs
    # ------------------------------------------------------------------

    def count_labelled_in_bounds(
        self,
        bounds,
        return_closest_if_empty: bool = False,
    ) -> dict:
        labelled = self.get_labelled_pool()
        y_lab = labelled.y
        
        if y_lab.shape[1] > 1:
            raise ValueError('only single target is supported by this method')

        if y_lab is None or len(y_lab) == 0:
            return {
                "num_in_range": 0,
                "closest_index": None,
                "closest_id": None,
                "closest_component_smiles": None,
                "closest_value": None,
            }

        y_lab = np.asarray(y_lab)
        low, high = bounds

        mask = (y_lab >= low) & (y_lab <= high)
        num_in_range = int(mask.sum())

        result = {
            "num_in_range": num_in_range,
            "closest_index": None,
            "closest_id": None,
            "closest_component_smiles": None,
            "closest_value": None,
        }

        if num_in_range == 0 and return_closest_if_empty:
            dist = np.where(
                y_lab < low,
                low - y_lab,
                np.where(y_lab > high, y_lab - high, 0.0),
            )
            local_idx = int(np.argmin(dist))
            global_idx = int(labelled.global_indices[local_idx])
            

            result["closest_index"] = global_idx
            result["closest_id"] = labelled.ids[local_idx]
            result["closest_component_smiles"] = (
                labelled.component_smiles[local_idx].tolist()
            )
            result["closest_value"] = float(y_lab[local_idx][0])

        return result

    def record_iteration(
        self,
        sampled_global_indices,
        sampled_targets=None,
        unlab_predictions=None,
    ) -> None:
        idx = np.asarray(sampled_global_indices, dtype=np.int64)
        

        self.history["sampled_global_indices"].append(idx.copy())
        self.history["sampled_ids"].append(self.ids[idx].tolist())

        if sampled_targets is None:
            self.history["sampled_targets"].append(None)
        else:
            vals = np.asarray(sampled_targets, dtype=self.dtype_targets)
            self.history["sampled_targets"].append(vals.tolist())

        if unlab_predictions is not None:
            self.history["unlab_predictions"].append(
                np.asarray(unlab_predictions, dtype=np.float32).copy()
            )

    def save_results(
        self,
        experiment_name: str,
        output_dir: str,
        metadata: Optional[dict] = None,
        save_predictions: bool = True,
    ) -> dict:
        """
        Save cumulative campaign histories using a caller-supplied name.

        ``experiment_name`` must be a single filename component. Additional
        campaign settings can be supplied in ``metadata``; they must not
        override the dataset and file identifiers recorded here.

        Files saved
        -----------
        sampled_global_indices:
            JSON file with structure:
                {"indices": [[...], [...], ...]}

        sampled_ids:
            JSON file with structure:
                {"ids": [[...], [...], ...]}

        target_unlab_pred:
            NPZ file:
                <experiment_name>_target_unlab_pred_<file_id>.npz

            Saved with:
                np.savez_compressed(path, *self.history["unlab_predictions"])

        Notes
        -----
        The reader expects selection JSON files to contain either the key
        "indices" or "ids".
        """

        if (not isinstance(experiment_name, str) or not experiment_name
                or experiment_name in {".", ".."}
                or os.path.basename(experiment_name) != experiment_name
                or "/" in experiment_name or "\\" in experiment_name):
            raise ValueError("experiment_name must be a nonempty filename component")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")

        result_metadata = {
            "id_col": self.id_col,
            "target_col": self.target_col,
            "target_cols": self.target_cols,
            "component_smiles_cols": self.component_smiles_cols,
            "component_weight_cols": self.component_weight_cols,
            "mixture_aggregation": self.mixture_aggregation,
            "parameter_cols": self.parameter_cols,
            "target_normalization": self.target_normalization,
            "normalize_parameters": self.normalize_parameters,
        }
        if metadata:
            overlap = (result_metadata.keys() | {"file_id"}) & metadata.keys()
            if overlap:
                raise ValueError(f"metadata cannot override reserved keys: {sorted(overlap)}")
            result_metadata.update(metadata)

        out_dir = os.fspath(output_dir)
        os.makedirs(out_dir, exist_ok=True)

        file_id = str(uuid.uuid4())
        result_metadata["file_id"] = file_id

        saved_paths = {
            "dir": out_dir,
            "file_id": file_id,
        }

        prefix = experiment_name

        def save_json(name: str, obj: dict) -> str:
            file_name = f"{prefix}_{name}_{file_id}.json"
            file_path = os.path.join(out_dir, file_name)

            with open(file_path, "x", encoding="utf-8") as f:
                json.dump(obj, f)

            saved_paths[name] = file_path
            return file_path

        # ------------------------------------------------------------------
        # Save sampled dataframe/global indices
        # ------------------------------------------------------------------
        sampled_global_indices = [
            np.asarray(x, dtype=np.int64).tolist()
            for x in self.history["sampled_global_indices"]
        ]

        save_json(
            "sampled_global_indices",
            {
                "indices": sampled_global_indices,
            },
        )

        # ------------------------------------------------------------------
        # Save sampled IDs
        # ------------------------------------------------------------------
        save_json(
            "sampled_ids",
            {
                "ids": self.history["sampled_ids"],
            },
        )

        # ------------------------------------------------------------------
        # Optional metadata
        # ------------------------------------------------------------------
        save_json(
            "metadata",
            {
                "metadata": result_metadata,
            },
        )

        # ------------------------------------------------------------------
        # Save surrogate predictions for the unlabelled pool
        # ------------------------------------------------------------------
        if save_predictions and len(self.history["unlab_predictions"]) > 0:
            fname_unlab_pred = f"{prefix}_target_unlab_pred_{file_id}.npz"
            fpath_unlab_pred = os.path.join(out_dir, fname_unlab_pred)

            with open(fpath_unlab_pred, "xb") as f:
                np.savez_compressed(f, *self.history["unlab_predictions"])

            saved_paths["target_unlab_pred"] = fpath_unlab_pred

        return saved_paths
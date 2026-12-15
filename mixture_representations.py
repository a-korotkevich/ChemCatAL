# mixture_representations.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd


MixtureAggregation = Literal[
    "mean",
    "sum",
    "weighted_mean",
    "mean_std",
    "concat",
]


@dataclass(frozen=True)
class MixtureRepresentationConfig:
    component_smiles_cols: Sequence[str]
    component_weight_cols: Optional[Sequence[str]] = None
    aggregation: MixtureAggregation = "mean"
    allow_missing_components: bool = True
    require_at_least_one_component: bool = True
    dtype: Any = np.float32


class MixtureFeatureBuilder:
    """
    Builds one fixed-length representation per dataframe row.

    A single molecule is represented as a one-component mixture.
    """

    def __init__(
        self,
        feature_map: dict[str, Sequence[float]],
        config: MixtureRepresentationConfig,
    ):
        self.feature_map = feature_map
        self.config = config
        self.feature_dim = self._infer_feature_dim()
        self._validate_config()

    def _validate_config(self) -> None:
        if len(self.config.component_smiles_cols) == 0:
            raise ValueError("component_smiles_cols must contain at least one column.")

        if self.config.component_weight_cols is not None:
            if len(self.config.component_weight_cols) != len(
                self.config.component_smiles_cols
            ):
                raise ValueError(
                    "component_weight_cols must have the same length as "
                    "component_smiles_cols."
                )

        if self.config.aggregation == "weighted_mean":
            if self.config.component_weight_cols is None:
                raise ValueError(
                    "component_weight_cols is required for aggregation='weighted_mean'."
                )

    def _infer_feature_dim(self) -> int:
        if not self.feature_map:
            raise ValueError("feature_map is empty.")

        first_key = next(iter(self.feature_map))
        first_vec = np.asarray(self.feature_map[first_key], dtype=self.config.dtype)

        if first_vec.ndim != 1:
            raise ValueError("Feature vectors must be one-dimensional.")

        return int(first_vec.shape[0])

    def build_matrix(self, df: pd.DataFrame) -> np.ndarray:
        self._validate_dataframe_columns(df)

        rows = [
            self.build_row_vector(row, row_index=i)
            for i, row in df.iterrows()
        ]

        try:
            return np.stack(rows).astype(self.config.dtype, copy=False)
        except Exception as e:
            raise ValueError(
                "Could not stack row representations. Check that every row "
                "produces a same-length numeric vector."
            ) from e

    def build_row_vector(
        self,
        row: pd.Series,
        row_index: Optional[int] = None,
    ) -> np.ndarray:
        smiles, weights = self._extract_components(row, row_index=row_index)
        vectors = self._lookup_vectors(smiles, row_index=row_index)

        aggregation = self.config.aggregation

        if aggregation == "mean":
            return np.mean(vectors, axis=0)

        if aggregation == "sum":
            return np.sum(vectors, axis=0)

        if aggregation == "weighted_mean":
            weights_arr = np.asarray(weights, dtype=self.config.dtype)

            weight_sum = np.sum(weights_arr)
            if weight_sum == 0:
                raise ValueError(f"Component weights sum to zero at row {row_index}.")

            weights_arr = weights_arr / weight_sum
            return np.sum(vectors * weights_arr[:, None], axis=0)

        if aggregation == "mean_std":
            mean = np.mean(vectors, axis=0)
            std = np.std(vectors, axis=0)
            return np.concatenate([mean, std], axis=0)

        if aggregation == "concat":
            expected_components = len(self.config.component_smiles_cols)

            if len(vectors) != expected_components:
                raise ValueError(
                    f"aggregation='concat' requires exactly {expected_components} "
                    f"valid components per row. Row {row_index} has {len(vectors)}."
                )

            return np.concatenate(vectors, axis=0)

        raise ValueError(f"Unknown aggregation: {aggregation}")

    def _extract_components(
        self,
        row: pd.Series,
        row_index: Optional[int],
    ) -> tuple[list[str], list[float]]:
        smiles: list[str] = []
        weights: list[float] = []

        for component_idx, smiles_col in enumerate(self.config.component_smiles_cols):
            raw_smiles = row[smiles_col]

            if self._is_missing(raw_smiles):
                if self.config.allow_missing_components:
                    continue

                raise ValueError(
                    f"Missing component SMILES in column '{smiles_col}' "
                    f"at row {row_index}."
                )

            smiles.append(str(raw_smiles))

            if self.config.component_weight_cols is not None:
                weight_col = self.config.component_weight_cols[component_idx]
                raw_weight = row[weight_col]

                if self._is_missing(raw_weight):
                    raise ValueError(
                        f"Missing component weight in column '{weight_col}' "
                        f"at row {row_index}."
                    )

                weights.append(float(raw_weight))

        if self.config.require_at_least_one_component and len(smiles) == 0:
            raise ValueError(f"No valid components found at row {row_index}.")

        return smiles, weights

    def _lookup_vectors(
        self,
        smiles: Sequence[str],
        row_index: Optional[int],
    ) -> np.ndarray:
        missing = [s for s in smiles if s not in self.feature_map]
        if missing:
            raise ValueError(
                f"{len(missing)} SMILES missing in feature_map at row {row_index}. "
                f"Examples: {missing[:5]}"
            )

        vectors = [
            np.asarray(self.feature_map[s], dtype=self.config.dtype)
            for s in smiles
        ]

        for s, v in zip(smiles, vectors):
            if v.ndim != 1:
                raise ValueError(
                    f"Feature vector for SMILES '{s}' is not one-dimensional."
                )

            if len(v) != self.feature_dim:
                raise ValueError(
                    f"Feature vector for SMILES '{s}' has length {len(v)}, "
                    f"expected {self.feature_dim}."
                )

        return np.stack(vectors)

    def _validate_dataframe_columns(self, df: pd.DataFrame) -> None:
        required = list(self.config.component_smiles_cols)

        if self.config.component_weight_cols is not None:
            required += list(self.config.component_weight_cols)

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required mixture columns: {missing}")

    @staticmethod
    def _is_missing(x: Any) -> bool:
        if x is None:
            return True

        try:
            if pd.isna(x):
                return True
        except Exception:
            pass

        if isinstance(x, str) and x.strip() == "":
            return True

        return False
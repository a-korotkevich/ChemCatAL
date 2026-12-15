"""Read campaign selection histories and summarize in-range acquisition hits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd

SelectionSource = Literal["indices", "ids"]


class CampaignReader:
    """Read saved campaign selections and map them to a master dataframe.

    Campaign outputs may contain both index and ID histories. Select one source
    per reader to avoid counting the same acquisitions twice.
    """

    def __init__(
        self,
        campaign_dir: str | Path,
        master_df: pd.DataFrame,
        *,
        id_column: Optional[str] = None,
        source: SelectionSource = "indices",
    ):
        self.campaign_dir = Path(campaign_dir)
        self.master_df = master_df.copy()
        self.id_column = id_column
        self.source = source

        if not self.campaign_dir.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {self.campaign_dir}")
        if source not in {"indices", "ids"}:
            raise ValueError(f"Unknown source: {source}")
        if source == "ids":
            if id_column is None:
                raise ValueError("id_column is required when source='ids'.")
            if id_column not in self.master_df.columns:
                raise ValueError(f"id_column={id_column!r} not found in dataframe.")
            if self.master_df[id_column].duplicated().any():
                raise ValueError(f"id_column={id_column!r} contains duplicate values.")

    def find_selection_files(
        self,
        *,
        source: Optional[SelectionSource] = None,
    ) -> list[Path]:
        """Find selection-history JSON files for one source in this directory."""
        selected_source = source or self.source
        if selected_source == "indices":
            pattern = "*sampled_global_indices*.json"
        elif selected_source == "ids":
            pattern = "*sampled_ids*.json"
        else:
            raise ValueError(f"Unknown source: {selected_source}")
        return sorted(self.campaign_dir.glob(pattern))

    @staticmethod
    def _source_to_json_key(source: SelectionSource) -> str:
        if source == "indices":
            return "indices"
        if source == "ids":
            return "ids"
        raise ValueError(f"Unknown source: {source}")

    @staticmethod
    def _read_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return data

    def read_selection_history(
        self,
        path: str | Path,
        *,
        source: Optional[SelectionSource] = None,
    ) -> list[pd.Index]:
        """Read cumulative selections from one JSON file."""
        selected_source = source or self.source
        path = Path(path)
        data = self._read_json(path)
        key = self._source_to_json_key(selected_source)
        if key not in data:
            raise ValueError(
                f"Expected key {key!r} in {path}, but found keys {list(data.keys())}."
            )
        values = data[key]
        if not isinstance(values, list):
            raise ValueError(f"Expected a list in JSON key {key!r} in {path}")
        if not values:
            return []
        if not isinstance(values[0], list):
            return [pd.Index(values, name=key)]
        return [pd.Index(value, name=key) for value in values]

    def read_acquisition_history(
        self,
        path: str | Path,
        *,
        source: Optional[SelectionSource] = None,
    ) -> list[pd.Index]:
        """Convert cumulative histories to newly acquired batches.

        The first returned batch is the initial set; each subsequent entry is
        the difference from the preceding cumulative state.
        """
        selected_source = source or self.source
        key = self._source_to_json_key(selected_source)
        cumulative = self.read_selection_history(path, source=selected_source)
        acquired = []
        previous = pd.Index([], name=key)
        for current in cumulative:
            acquired.append(current.difference(previous, sort=False))
            previous = current
        return acquired

    def _rows_from_values(
        self,
        values: pd.Index,
        *,
        source: SelectionSource,
        strict: bool,
    ) -> pd.DataFrame:
        if source == "indices":
            indices = pd.Index(values.astype(int), name="indices")
            valid_mask = (indices >= 0) & (indices < len(self.master_df))
            invalid = indices[~valid_mask]
            if strict and len(invalid):
                raise IndexError(
                    f"{len(invalid)} indices are out of bounds. "
                    f"Examples: {invalid[:5].tolist()}"
                )
            return self.master_df.iloc[indices[valid_mask]].copy()

        if source == "ids":
            if self.id_column is None:
                raise ValueError("id_column is required when source='ids'.")
            ids = pd.Index(values, name="ids")
            indexed_df = self.master_df.set_index(self.id_column, drop=False)
            missing = ids.difference(indexed_df.index)
            if strict and len(missing):
                raise KeyError(
                    f"{len(missing)} ids were not found in column {self.id_column!r}. "
                    f"Examples: {missing[:5].tolist()}"
                )
            valid_ids = ids.intersection(indexed_df.index)
            return indexed_df.loc[valid_ids].copy()

        raise ValueError(f"Unknown source: {source}")

    def acquired_rows_from_selection_file(
        self,
        path: str | Path,
        *,
        source: Optional[SelectionSource] = None,
        strict: bool = True,
        add_metadata_columns: bool = True,
    ) -> list[pd.DataFrame]:
        """Return master-dataframe rows newly acquired at each recorded state."""
        selected_source = source or self.source
        path = Path(path)
        batches = self.read_acquisition_history(path, source=selected_source)
        tables = []
        for iteration, values in enumerate(batches):
            rows = self._rows_from_values(values, source=selected_source, strict=strict)
            if add_metadata_columns:
                rows = rows.copy()
                rows.insert(0, "iteration", iteration)
                rows.insert(0, "source", selected_source)
                rows.insert(0, "source_file", path.name)
                rows.insert(0, "selection_type", "acquired")
            tables.append(rows)
        return tables

    def combined_acquired_rows(
        self,
        *,
        source: Optional[SelectionSource] = None,
        strict: bool = True,
        ignore_index: bool = True,
    ) -> pd.DataFrame:
        """Combine newly acquired dataframe rows from histories in this folder."""
        selected_source = source or self.source
        tables = []
        for path in self.find_selection_files(source=selected_source):
            tables.extend(self.acquired_rows_from_selection_file(
                path,
                source=selected_source,
                strict=strict,
                add_metadata_columns=True,
            ))
        if not tables:
            return pd.DataFrame()
        return pd.concat(tables, axis=0, ignore_index=ignore_index)

    def count_values_in_ranges(
        self,
        ranges: dict[str, tuple[float, float]],
        *,
        source: Optional[SelectionSource] = None,
        strict: bool = True,
    ) -> pd.DataFrame:
        """Count in-range acquisitions and cumulative hits per result file.

        All specified ranges are inclusive and a row must satisfy every range.
        """
        if not ranges:
            raise ValueError("`ranges` must contain at least one column range.")
        for column, bounds in ranges.items():
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(f"Invalid bounds for column {column!r}: {bounds}")

        rows = self.combined_acquired_rows(source=source, strict=strict, ignore_index=True)
        result_columns = ["source_file", "iteration", "count", "cumulative_count"]
        if rows.empty:
            return pd.DataFrame(columns=result_columns)
        missing = [column for column in ranges if column not in rows.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")

        in_ranges = pd.Series(True, index=rows.index)
        for column, (lower, upper) in ranges.items():
            in_ranges &= rows[column].between(lower, upper)
        rows["_in_ranges"] = in_ranges.astype(int)
        counts = (rows.groupby(["source_file", "iteration"])["_in_ranges"]
                  .sum().reset_index(name="count")
                  .sort_values(["source_file", "iteration"]))
        counts["cumulative_count"] = counts.groupby("source_file")["count"].cumsum()
        return counts[result_columns]

    def count_values_in_ranges_stats(
        self,
        ranges: dict[str, tuple[float, float]],
        *,
        source: Optional[SelectionSource] = None,
        strict: bool = True,
        ddof: int = 1,
        window: Optional[tuple[int, int]] = None,
        run_column: str = "source_file",
    ) -> pd.DataFrame:
        """Aggregate per-run hit counts and cumulative hits by iteration."""
        if ddof < 0:
            raise ValueError("ddof must be nonnegative")
        counts = self.count_values_in_ranges(ranges, source=source, strict=strict)
        result_columns = [
            "iteration", "mean_count", "std_count",
            "mean_cumulative_count", "std_cumulative_count",
        ]
        if counts.empty:
            return pd.DataFrame(columns=result_columns)

        if window is not None:
            start_iteration, end_iteration = window
            if start_iteration > end_iteration:
                raise ValueError(
                    "The window start iteration must be less than or equal to the end iteration."
                )
            counts = counts.loc[counts["iteration"].between(
                start_iteration, end_iteration, inclusive="both"
            )].copy()
            if counts.empty:
                return pd.DataFrame(columns=result_columns)
            if run_column not in counts.columns:
                raise KeyError(
                    f"Run column {run_column!r} was not found. "
                    f"Available columns: {list(counts.columns)}"
                )
            counts = counts.sort_values([run_column, "iteration"])
            counts["cumulative_count"] = counts.groupby(run_column, sort=False)["count"].cumsum()

        return (counts.groupby("iteration", as_index=False)
                .agg(
                    mean_count=("count", "mean"),
                    std_count=("count", lambda values: values.std(ddof=ddof)),
                    mean_cumulative_count=("cumulative_count", "mean"),
                    std_cumulative_count=("cumulative_count", lambda values: values.std(ddof=ddof)),
                )
                .sort_values("iteration")
                .reset_index(drop=True))

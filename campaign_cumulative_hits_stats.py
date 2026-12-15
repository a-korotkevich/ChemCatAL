"""Export per-iteration cumulative in-range hit statistics for campaign runs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from campaign_results import CampaignReader


def export_cumulative_statistics(
    results_dir: str | Path,
    dataset: str | Path,
    target_column: str,
    target_range: tuple[float, float],
    output: str | Path,
    *,
    source: str = "indices",
    id_column: str | None = None,
    ddof: int = 0,
) -> Path:
    """Write hit count and cumulative-hit statistics by campaign state.

    ``results_dir`` is a directory containing one or more selection history
    JSON files, typically an experiment's ``all`` directory. CSV rows in the
    output include mean/std acquired hits, mean/std cumulative hits, and the
    number of runs contributing at each iteration. Range endpoints are
    inclusive. ``ddof=0`` uses population standard deviation.
    """
    if target_range[0] > target_range[1]:
        raise ValueError("The target range lower bound must not exceed its upper bound")
    if ddof < 0:
        raise ValueError("ddof must be nonnegative")
    if source == "ids" and not id_column:
        raise ValueError("id_column is required when source='ids'")
    if source not in {"indices", "ids"}:
        raise ValueError("source must be 'indices' or 'ids'")

    frame = pd.read_csv(dataset)
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing from {dataset}")
    values = pd.to_numeric(frame[target_column], errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Target column {target_column!r} must contain finite numeric values")

    directory = Path(results_dir).expanduser().resolve()
    reader = CampaignReader(directory, frame, id_column=id_column, source=source)
    files = reader.find_selection_files(source=source)
    if not files:
        pattern = "sampled_global_indices" if source == "indices" else "sampled_ids"
        raise ValueError(f"No {pattern} JSON files found in {directory}")

    ranges = {target_column: target_range}
    stats = reader.count_values_in_ranges_stats(ranges, source=source, ddof=ddof)
    if stats.empty:
        raise ValueError(f"No acquired rows could be counted in {directory}")

    per_run = reader.count_values_in_ranges(ranges, source=source)
    run_counts = (
        per_run.groupby("iteration")["source_file"]
        .nunique()
        .rename("n_runs")
        .reset_index()
    )
    result = stats.merge(run_counts, on="iteration", how="left", validate="one_to_one")
    result["n_runs"] = result["n_runs"].fillna(0).astype(int)
    result.insert(1, "target_column", target_column)
    result.insert(2, "target_lower", float(target_range[0]))
    result.insert(3, "target_upper", float(target_range[1]))

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export cumulative in-range hit statistics to CSV."
    )
    parser.add_argument("--results", required=True, metavar="DIR",
                        help="One campaign result directory, typically its all/ folder")
    parser.add_argument("--dataset", required=True, help="Master CSV used by the campaign")
    parser.add_argument("--target-column", required=True, help="Target column to check")
    parser.add_argument("--target-range", nargs=2, type=float, required=True,
                        metavar=("LOW", "HIGH"), help="Inclusive target interval")
    parser.add_argument("--output", required=True, help="Destination CSV path")
    parser.add_argument("--source", choices=("indices", "ids"), default="indices",
                        help="Read global row indices (default) or saved IDs")
    parser.add_argument("--id-column", help="Master CSV ID column; required with --source ids")
    parser.add_argument("--ddof", type=int, default=0,
                        help="Standard-deviation ddof (default 0, population SD)")
    args = parser.parse_args(argv)

    if args.source == "ids" and not args.id_column:
        parser.error("--id-column is required when --source ids")
    try:
        output_path = export_cumulative_statistics(
            args.results,
            args.dataset,
            args.target_column,
            tuple(args.target_range),
            args.output,
            source=args.source,
            id_column=args.id_column,
            ddof=args.ddof,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not export cumulative campaign statistics: {exc}", file=sys.stderr)
        return 2
    print(f"Saved cumulative campaign statistics to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

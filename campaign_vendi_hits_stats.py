"""Export per-iteration Vendi statistics for campaign hits in a target range."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from campaign_results import CampaignReader
from campaign_vendi_stats import vendi_stats_across_seeds_for_target_range


def export_vendi_hit_statistics(
    results_dir: str | Path,
    dataset: str | Path,
    representations: str | Path,
    target_column: str,
    target_range: tuple[float, float],
    output: str | Path,
    *,
    smiles_columns: list[str],
    source: str = "indices",
    id_column: str | None = None,
    q: float = 1.0,
    ddof: int = 0,
    missing: str = "raise",
    combine: str = "concat",
) -> Path:
    """Compute and save mean/std cumulative hit Vendi score by iteration.

    ``results_dir`` contains selection JSON files, typically one experiment's
    ``all`` directory. CampaignReader converts cumulative selections to newly
    acquired rows; campaign_vendi_stats computes the cumulative Vendi score using only
    rows whose target is inclusively within ``target_range``.
    """
    if len(target_range) != 2 or target_range[0] > target_range[1]:
        raise ValueError("target_range must contain two bounds in increasing order")
    if not smiles_columns:
        raise ValueError("Provide at least one SMILES column")
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q must be a positive finite number")
    if ddof < 0:
        raise ValueError("ddof must be nonnegative")
    if source not in {"indices", "ids"}:
        raise ValueError("source must be 'indices' or 'ids'")
    if source == "ids" and not id_column:
        raise ValueError("id_column is required when source='ids'")
    if missing not in {"raise", "skip"}:
        raise ValueError("missing must be 'raise' or 'skip'")
    if combine not in {"concat", "mean"}:
        raise ValueError("combine must be 'concat' or 'mean'")

    master_df = pd.read_csv(dataset)
    required = [target_column, *smiles_columns]
    absent_columns = [column for column in required if column not in master_df.columns]
    if absent_columns:
        raise ValueError(f"Dataset columns not found: {absent_columns}")
    numeric_target = pd.to_numeric(master_df[target_column], errors="coerce")
    if not np.isfinite(numeric_target.to_numpy(dtype=float)).all():
        raise ValueError(f"Target column {target_column!r} must contain finite numeric values")
    master_df[target_column] = numeric_target

    reader = CampaignReader(
        results_dir,
        master_df,
        id_column=id_column,
        source=source,
    )
    if not reader.find_selection_files(source=source):
        pattern = "sampled_global_indices" if source == "indices" else "sampled_ids"
        raise ValueError(f"No {pattern} JSON files found in {results_dir}")
    acquired = reader.combined_acquired_rows(source=source)
    if acquired.empty:
        raise ValueError(f"No acquired rows found in {results_dir}")

    stats = vendi_stats_across_seeds_for_target_range(
        acquired,
        smiles_columns,
        representations,
        target_column=target_column,
        target_range=target_range,
        missing=missing,
        combine=combine,
        q=q,
        ddof=ddof,
    )
    if stats.empty:
        raise ValueError("No per-iteration Vendi statistics were computed")

    stats.insert(1, "target_column", target_column)
    stats.insert(2, "target_lower", float(target_range[0]))
    stats.insert(3, "target_upper", float(target_range[1]))
    stats.insert(4, "q", float(q))
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(output_path, index=False)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export mean/std cumulative Vendi scores for in-range campaign hits."
    )
    parser.add_argument("--results", required=True, metavar="DIR",
                        help="Campaign results directory containing selection JSONs (usually all/)")
    parser.add_argument("--dataset", required=True, help="Master dataframe CSV used by the campaign")
    parser.add_argument("--representations", required=True,
                        help="JSON mapping SMILES to feature/fingerprint vectors")
    parser.add_argument("--target-column", required=True, help="Target column in the master CSV")
    parser.add_argument("--target-range", nargs=2, type=float, required=True,
                        metavar=("LOW", "HIGH"), help="Inclusive target interval")
    parser.add_argument("--smiles-column", action="append", dest="smiles_columns",
                        help="SMILES column used for fingerprints; repeat for multiple components")
    parser.add_argument("--source", choices=("indices", "ids"), default="indices",
                        help="Read saved global indices (default) or saved IDs")
    parser.add_argument("--id-column", help="Master CSV ID column; required with --source ids")
    parser.add_argument("--q", type=float, default=1.0, help="Vendi score q parameter (default 1)")
    parser.add_argument("--ddof", type=int, default=0,
                        help="Standard-deviation ddof (default 0, population SD)")
    parser.add_argument("--missing", choices=("raise", "skip"), default="raise",
                        help="Behavior if a hit has no representation")
    parser.add_argument("--combine", choices=("concat", "mean"), default="concat",
                        help="Combine multiple component fingerprints")
    parser.add_argument("--output", required=True, help="Destination CSV path")
    args = parser.parse_args(argv)

    if args.source == "ids" and not args.id_column:
        parser.error("--id-column is required when --source ids")
    if not args.smiles_columns:
        parser.error("Provide at least one --smiles-column")
    try:
        output_path = export_vendi_hit_statistics(
            args.results,
            args.dataset,
            args.representations,
            args.target_column,
            tuple(args.target_range),
            args.output,
            smiles_columns=args.smiles_columns,
            source=args.source,
            id_column=args.id_column,
            q=args.q,
            ddof=args.ddof,
            missing=args.missing,
            combine=args.combine,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not export Vendi hit statistics: {exc}", file=sys.stderr)
        return 2
    print(f"Saved per-iteration Vendi hit statistics to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from vendi_score import vendi


def tanimoto_similarity_matrix(fingerprints: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Tanimoto similarity matrix for binary or count fingerprints.

    Tanimoto(a, b) = dot(a, b) / (||a||^2 + ||b||^2 - dot(a, b))
    """
    fingerprints = np.asarray(fingerprints, dtype=float)

    if fingerprints.ndim != 2:
        raise ValueError("`fingerprints` must be a 2D array.")

    intersection = fingerprints @ fingerprints.T

    squared_norms = np.sum(fingerprints * fingerprints, axis=1)

    denominator = (
        squared_norms[:, None]
        + squared_norms[None, :]
        - intersection
    )

    similarity = np.divide(
        intersection,
        denominator,
        out=np.zeros_like(intersection, dtype=float),
        where=denominator > 0,
    )

    return similarity


def update_tanimoto_with_one_fp(
    fingerprints: np.ndarray,
    similarity: np.ndarray,
    new_fp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Add one fingerprint and incrementally update its Tanimoto matrix.
    """
    fingerprints = np.asarray(fingerprints)
    similarity = np.asarray(similarity)
    new_fp = np.asarray(new_fp).reshape(-1)

    n, d = fingerprints.shape

    if new_fp.shape[0] != d:
        raise ValueError(
            f"new_fp has {new_fp.shape[0]} features; expected {d}."
        )

    if similarity.shape != (n, n):
        raise ValueError(
            f"similarity has shape {similarity.shape}; expected {(n, n)}."
        )

    intersection = fingerprints @ new_fp

    existing_squared_norms = np.sum(fingerprints**2, axis=1)
    new_squared_norm = np.sum(new_fp**2)

    denominator = (
        existing_squared_norms
        + new_squared_norm
        - intersection
    )

    new_similarities = np.divide(
        intersection,
        denominator,
        out=np.zeros_like(intersection, dtype=float),
        where=denominator != 0,
    )

    updated_similarity = np.empty((n + 1, n + 1), dtype=float)
    updated_similarity[:n, :n] = similarity
    updated_similarity[:n, n] = new_similarities
    updated_similarity[n, :n] = new_similarities
    updated_similarity[n, n] = 1.0

    updated_fingerprints = np.vstack([fingerprints, new_fp])

    return updated_fingerprints, updated_similarity

def vendi_score_from_tanimoto_fingerprints(
    fingerprints: np.ndarray,
    q: float = 1.0,
) -> float:
    """
    Compute Vendi score from fingerprints using a Tanimoto similarity matrix.
    """
    fingerprints = np.asarray(fingerprints, dtype=float)

    if fingerprints.ndim != 2:
        raise ValueError("`fingerprints` must be a 2D array.")

    n = len(fingerprints)

    if n == 0:
        return np.nan

    if n == 1:
        return 1.0

    similarity_matrix = tanimoto_similarity_matrix(fingerprints)

    return float(vendi.score_K(similarity_matrix, q=q))


def cumulative_vendi_score_from_smiles(
    df: pd.DataFrame,
    smiles_columns: Sequence[str],
    representations_json: str | Path,
    *,
    source_file_column: str = "source_file",
    iteration_column: str = "iteration",
    missing: Literal["raise", "skip"] = "raise",
    combine: Literal["concat", "mean"] = "concat",
    q: float = 1.0,
) -> pd.DataFrame:
    """
    Compute cumulative Vendi score at every iteration for every source_file
    using Tanimoto similarity between fingerprint vectors.

    At iteration t, the score is computed using all fingerprints from the same
    source_file with iteration <= t.

    Parameters
    ----------
    df
        DataFrame containing source_file, iteration, and SMILES columns for every iteration

    smiles_columns
        One or more columns containing SMILES strings.

    representations_json
        JSON mapping SMILES strings to fingerprint vectors.
        Example:
            {
                "CCO": [0, 1, 0, 1],
                "c1ccccc1": [1, 0, 1, 1]
            }

    source_file_column
        Column identifying the seed / source file.

    iteration_column
        Column identifying the iteration.

    missing
        "raise" to raise an error for missing SMILES representations.
        "skip" to skip rows with missing representations.

    combine
        How to combine multiple SMILES fingerprints from the same row.
        "concat" concatenates fingerprints.
        "mean" averages fingerprints.

        For Tanimoto fingerprints, "concat" is usually preferable when
        different SMILES columns represent different roles, such as ligand
        and solvent.

    q
        Vendi q parameter.

    Returns
    -------
    pd.DataFrame
        Columns:
            source_file, iteration, cumulative_vendi_score, n_fingerprints
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                source_file_column,
                iteration_column,
                "cumulative_vendi_score",
                "n_fingerprints",
            ]
        )
    
    #Check for missing columns in the provided acquired_df
    if not smiles_columns:
        raise ValueError("`smiles_columns` must contain at least one column.")

    required_columns = [source_file_column, iteration_column, *smiles_columns]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Columns not found in df: {missing_columns}")
    
    #Check for column validity in the provided acquired_df
    if missing not in {"raise", "skip"}:
        raise ValueError("`missing` must be either 'raise' or 'skip'.")

    if combine not in {"concat", "mean"}:
        raise ValueError("`combine` must be either 'concat' or 'mean'.")
    
    #Read molecular representations from a .json
    with open(representations_json, "r") as f:
        representations = json.load(f)

    work_df = df.copy()

    row_fingerprints = []
    valid_indices = []

    for idx, row in work_df.iterrows():
    
        fingerprints_for_row = []

        for column in smiles_columns:
            smiles = row[column]

            if pd.isna(smiles) or smiles not in representations:
                if missing == "raise":
                    raise ValueError(
                        f"Missing fingerprint for SMILES {smiles!r} "
                        f"in column {column!r}, row index {idx}."
                    )

                fingerprints_for_row = None
                break

            fingerprint = np.asarray(representations[smiles], dtype=float)
            fingerprints_for_row.append(fingerprint)

        if fingerprints_for_row is None:
            continue

        if combine == "concat":
            row_fingerprint = np.concatenate(fingerprints_for_row)
        else:
            row_fingerprint = np.mean(np.vstack(fingerprints_for_row), axis=0)

        row_fingerprints.append(row_fingerprint)
        valid_indices.append(idx)

    if not row_fingerprints:
        return pd.DataFrame(
            columns=[
                source_file_column,
                iteration_column,
                "cumulative_vendi_score",
                "n_fingerprints",
            ]
        )

    work_df = work_df.loc[valid_indices].copy()
    work_df["_fingerprint"] = row_fingerprints

    work_df = work_df.sort_values([source_file_column, iteration_column])

    results = []

    for source_file, source_df in work_df.groupby(source_file_column, sort=False):
        cumulative_fingerprints = []
        print(f'Source file {source_file}')
        for iteration, iteration_df in source_df.groupby(iteration_column, sort=True):
            # print(f'Computing Vendi for iteration {iteration}')
            
            if cumulative_fingerprints == []:
                
                cumulative_fingerprints.extend(iteration_df["_fingerprint"].tolist())
                fingerprints_array = np.vstack(cumulative_fingerprints)

                similarity = tanimoto_similarity_matrix(fingerprints_array)
            
            else:
                

                new_fp = iteration_df["_fingerprint"].tolist()
                _, similarity = update_tanimoto_with_one_fp(fingerprints_array,
                                                            similarity,
                                                            new_fp)
                
                cumulative_fingerprints.extend(iteration_df["_fingerprint"].tolist())
                fingerprints_array = np.vstack(cumulative_fingerprints)

            # vendi_score = vendi_score_from_tanimoto_fingerprints(
            #     fingerprints_array,
            #     q=q,
            # )

            vendi_score = float(vendi.score_K(similarity, q=q))
            # print(f'Vendi score = {vendi_score}')

            results.append(
                {
                    source_file_column: source_file,
                    iteration_column: iteration,
                    "cumulative_vendi_score": vendi_score,
                    "n_fingerprints": len(cumulative_fingerprints),
                }
            )

    return pd.DataFrame(results)

def vendi_stats_across_seeds(
    vendi_df: pd.DataFrame,
    *,
    iteration_column: str = "iteration",
    score_column: str = "cumulative_vendi_score",
    ddof: int = 1,
) -> pd.DataFrame:
    """
    Compute mean and standard deviation of cumulative Vendi score
    across seeds/source files for every iteration.

    Parameters
    ----------
    vendi_df
        Output of cumulative_vendi_score_from_smiles_df.

    iteration_column
        Column identifying the iteration.

    score_column
        Column containing the Vendi score.

    ddof
        Delta degrees of freedom for std.
        Use ddof=1 for sample standard deviation.

    Returns
    -------
    pd.DataFrame
        Columns:
            iteration, mean, std, n_seeds
    """
    required_columns = [iteration_column, score_column]
    missing_columns = [
        column for column in required_columns
        if column not in vendi_df.columns
    ]

    if missing_columns:
        raise ValueError(f"Columns not found in vendi_df: {missing_columns}")

    summary = (
        vendi_df
        .groupby(iteration_column)[score_column]
        .agg(
            mean="mean",
            std=lambda x: x.std(ddof=ddof),
            n_seeds="count",
        )
        .reset_index()
        .sort_values(iteration_column)
    )

    return summary


def cumulative_vendi_score_for_target_range_from_smiles(
    df: pd.DataFrame,
    smiles_columns: Sequence[str],
    representations_json: str | Path,
    *,
    target_column: str = "target",
    target_range: tuple[float, float] = (0.0, 1.0),
    source_file_column: str = "source_file",
    iteration_column: str = "iteration",
    missing: Literal["raise", "skip"] = "raise",
    combine: Literal["concat", "mean"] = "concat",
    q: float = 1.0,
) -> pd.DataFrame:
    """
    Compute cumulative Vendi score for each seed at every iteration using only
    rows whose target value falls in the requested range.

    This mirrors ``cumulative_vendi_score_from_smiles`` but keeps only the hit
    rows within ``target_range``. If a seed has no hits at a given iteration, the
    last valid cumulative hit-only score is preserved and the no-hit point is set
    to 0.0 to keep the iteration timeline aligned.
    """
    if len(target_range) != 2:
        raise ValueError("`target_range` must contain exactly two bounds: (min, max).")

    required_columns = [source_file_column, iteration_column, target_column, *smiles_columns]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Columns not found in df: {missing_columns}")

    if missing not in {"raise", "skip"}:
        raise ValueError("`missing` must be either 'raise' or 'skip'.")

    if combine not in {"concat", "mean"}:
        raise ValueError("`combine` must be either 'concat' or 'mean'.")

    with open(representations_json, "r") as f:
        representations = json.load(f)

    per_seed_records: list[dict] = []

    for source_file, source_df in df.groupby(source_file_column, sort=False):
        print(f"Processing source file: {source_file}")
        ordered = source_df.sort_values(iteration_column, kind="mergesort")
        cumulative_fingerprints: list[np.ndarray] = []
        similarity = None

        for iteration, iteration_df in ordered.groupby(iteration_column, sort=True):
            hit_rows = iteration_df[
                iteration_df[target_column].between(target_range[0], target_range[1], inclusive="both")
            ].copy()

            if hit_rows.empty:
                if cumulative_fingerprints:
                    vendi_score = float(vendi.score_K(similarity, q=q))
                else:
                    vendi_score = 0.0
            else:
                row_fingerprints = []

                for idx, row in hit_rows.iterrows():
                    fingerprints_for_row = []
                    for column in smiles_columns:
                        smiles = row[column]

                        if pd.isna(smiles) or smiles not in representations:
                            if missing == "raise":
                                raise ValueError(
                                    f"Missing fingerprint for SMILES {smiles!r} "
                                    f"in column {column!r}, row index {idx}."
                                )
                            fingerprints_for_row = None
                            break

                        fingerprint = np.asarray(representations[smiles], dtype=float)
                        fingerprints_for_row.append(fingerprint)

                    if fingerprints_for_row is None:
                        continue

                    if combine == "concat":
                        row_fingerprint = np.concatenate(fingerprints_for_row)
                    else:
                        row_fingerprint = np.mean(np.vstack(fingerprints_for_row), axis=0)

                    row_fingerprints.append(row_fingerprint)

                if not row_fingerprints:
                    if cumulative_fingerprints:
                        vendi_score = float(vendi.score_K(similarity, q=q))
                    else:
                        vendi_score = 0.0
                else:
                    cumulative_fingerprints.extend(row_fingerprints)
                    fingerprints_array = np.vstack(cumulative_fingerprints)

                    if len(fingerprints_array) == 1:
                        similarity = np.array([[1.0]], dtype=float)
                    else:
                        similarity = tanimoto_similarity_matrix(fingerprints_array)

                    vendi_score = float(vendi.score_K(similarity, q=q))

            per_seed_records.append(
                {
                    source_file_column: source_file,
                    iteration_column: int(iteration),
                    "cumulative_vendi_score": vendi_score,
                    "n_fingerprints": len(cumulative_fingerprints),
                }
            )

    if not per_seed_records:
        return pd.DataFrame(
            columns=[source_file_column, iteration_column, "cumulative_vendi_score", "n_fingerprints"]
        )

    return pd.DataFrame(per_seed_records)


def vendi_stats_across_seeds_for_target_range(
    df: pd.DataFrame,
    smiles_columns: Sequence[str],
    representations_json: str | Path,
    *,
    target_column: str = "target",
    target_range: tuple[float, float] = (0.0, 1.0),
    source_file_column: str = "source_file",
    iteration_column: str = "iteration",
    missing: Literal["raise", "skip"] = "raise",
    combine: Literal["concat", "mean"] = "concat",
    q: float = 1.0,
    ddof: int = 1,
) -> pd.DataFrame:
    """
    Summary statistics across seeds for cumulative hit-only Vendi scores.

    This mirrors the workflow used for the full sampled pool:
    1. compute per-seed cumulative Vendi over the campaign timeline
    2. aggregate by iteration with mean/std across seeds
    """
    cumulative_df = cumulative_vendi_score_for_target_range_from_smiles(
        df,
        smiles_columns,
        representations_json,
        target_column=target_column,
        target_range=target_range,
        source_file_column=source_file_column,
        iteration_column=iteration_column,
        missing=missing,
        combine=combine,
        q=q,
    )

    if cumulative_df.empty:
        return pd.DataFrame(columns=[iteration_column, "mean", "std", "n_seeds"])

    return vendi_stats_across_seeds(
        cumulative_df,
        iteration_column=iteration_column,
        score_column="cumulative_vendi_score",
        ddof=ddof,
    )


def vendi_for_range_in_source(fps_path,
                              master_df,
                              target_col,
                              target_range):
    
    with open(fps_path, 'r') as f:
        feature_map = json.load(f)
    
    subset_range = master_df[master_df[target_col].between(target_range[0], target_range[1])]
    print("Number of samples in range:", len(subset_range))

    smiles = subset_range['SMILES_canonical']
    fingerprints = [
    np.asarray(feature_map[s]) for s in smiles
    ]

    vendi_score = vendi_score_from_tanimoto_fingerprints(fingerprints)
    
    print("Vendi score:", vendi_score)


    

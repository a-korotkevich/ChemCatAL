#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem


DATASETS = {
    "SurfPro": {
        "path": Path("data/original/surfpro_literature_original.csv"),
        "target_name": "pCMC",
        "smiles_column": "SMILES",
        "output_path": Path("data/processed/SurfPro_processed.csv"),
    },
    "AqueousSolu": {
        "path": Path("data/original/AqueousSolu_original.csv"),
        "target_name": "logS_aq_avg",
        "smiles_column": "smiles solute",
        "output_path": Path("data/processed/AqueousSolu_processed.csv"),
    },
}


def canonicalize_smiles(smiles: object) -> str | None:
    """
    Return an RDKit canonical SMILES string.

    Return None if the input is missing, empty, not a string,
    or cannot be parsed by RDKit.
    """
    if pd.isna(smiles) or not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return Chem.MolToSmiles(mol, canonical=True)


def process_dataset(dataset: str) -> pd.DataFrame:
    config = DATASETS[dataset]

    input_path = config["path"]
    output_path = config["output_path"]
    target_name = config["target_name"]
    smiles_column = config["smiles_column"]

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Processing dataset: {dataset}")
    print(f"Reading: {input_path}")

    df = pd.read_csv(input_path)

    required_columns = {smiles_column, target_name}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns in {input_path}: {missing}")

    print(f"Initial rows: {len(df)}")
    df.info()

    # Keep only rows where the target is present.
    missing_target_count = df[target_name].isna().sum()
    df = df[df[target_name].notna()].copy()

    print(f"Removed {missing_target_count} rows with missing targets.")

    # Remove all occurrences of duplicated original SMILES.
    duplicate_mask = df[smiles_column].duplicated(keep=False)
    duplicate_count = duplicate_mask.sum()

    print(
        "All original SMILES are unique? "
        f"{df[smiles_column].nunique(dropna=False) == len(df)}"
    )

    if duplicate_count > 0:
        print(
            "\nDuplicated original SMILES:\n",
            df.loc[
                duplicate_mask,
                [smiles_column, target_name],
            ].sort_values(smiles_column),
        )

        print(
            f"\nRemoving all {duplicate_count} rows belonging to "
            "duplicated original SMILES."
        )

        df = df.loc[~duplicate_mask].copy()

    # Canonicalize SMILES.
    df["SMILES_canonical"] = df[smiles_column].apply(canonicalize_smiles)

    invalid_mask = df["SMILES_canonical"].isna()
    invalid_count = invalid_mask.sum()

    if invalid_count > 0:
        print(f"Removing {invalid_count} rows with invalid SMILES.")
        df = df.loc[~invalid_mask].copy()

    # Different input strings can represent the same molecule, so check for
    # duplicates again after canonicalization.
    canonical_duplicate_mask = df["SMILES_canonical"].duplicated(keep=False)
    canonical_duplicate_count = canonical_duplicate_mask.sum()

    print(
        "All canonical SMILES are unique? "
        f"{not canonical_duplicate_mask.any()}"
    )

    if canonical_duplicate_count > 0:
        print(
            "\nDuplicated canonical SMILES:\n",
            df.loc[
                canonical_duplicate_mask,
                [smiles_column, "SMILES_canonical", target_name],
            ].sort_values("SMILES_canonical"),
        )

        print(
            f"\nRemoving all {canonical_duplicate_count} rows belonging to "
            "duplicated canonical SMILES."
        )

        df = df.loc[~canonical_duplicate_mask].copy()

    # Keep only relevant columns.
    df = df[
        [
            smiles_column,
            "SMILES_canonical",
            target_name,
        ]
    ].copy()

    # Create data/processed if it does not exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Final rows: {len(df)}")
    print(f"Saved processed dataset to: {output_path}")

    return df


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a molecular dataset."
    )

    parser.add_argument(
        "dataset",
        choices=DATASETS.keys(),
        help="Dataset to process.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    process_dataset(args.dataset)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


def stable_uint31(text: str) -> int:
    """
    Return a stable nonnegative integer in [0, 2**31 - 1].

    Suitable for use as an RDKit custom atom invariant.
    """
    digest = hashlib.blake2b(
        text.encode("utf-8"),
        digest_size=8,
    ).digest()

    value = int.from_bytes(
        digest,
        byteorder="big",
        signed=False,
    )

    return value & 0x7FFFFFFF


def stereo_atom_invariants(mol: Chem.Mol) -> List[int]:
    """
    Generate custom atom invariants containing atomic and stereochemical
    information.
    """
    Chem.AssignStereochemistry(
        mol,
        cleanIt=True,
        force=True,
    )

    invariants = []

    for atom in mol.GetAtoms():
        chiral_tag = str(atom.GetChiralTag())
        cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""

        token = (
            f"Z={atom.GetAtomicNum()};"
            f"D={atom.GetDegree()};"
            f"Q={atom.GetFormalCharge()};"
            f"A={int(atom.GetIsAromatic())};"
            f"H={atom.GetTotalNumHs()};"
            f"R={int(atom.IsInRing())};"
            f"CT={chiral_tag};"
            f"CIP={cip};"
        )

        invariants.append(stable_uint31(token))

    return invariants


def load_smiles(
    input_path: str,
    smiles_column: str,
) -> List[str]:
    """
    Load SMILES from a CSV, TSV, or plain-text file.

    CSV/TSV files use the specified SMILES column.
    Plain-text files must contain one SMILES per line.
    """
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"Input dataset does not exist: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path)

        if smiles_column not in df.columns:
            available_columns = ", ".join(map(str, df.columns))

            raise ValueError(
                f"Column {smiles_column!r} was not found in {path}. "
                f"Available columns: {available_columns}"
            )

        values = df[smiles_column].tolist()

    elif suffix in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t")

        if smiles_column not in df.columns:
            available_columns = ", ".join(map(str, df.columns))

            raise ValueError(
                f"Column {smiles_column!r} was not found in {path}. "
                f"Available columns: {available_columns}"
            )

        values = df[smiles_column].tolist()

    else:
        with path.open("r", encoding="utf-8") as file:
            values = [
                line.strip()
                for line in file
                if line.strip()
            ]

    smiles = []

    for row_index, value in enumerate(values):
        if pd.isna(value):
            raise ValueError(
                f"Missing SMILES at input index {row_index}"
            )

        smiles_value = str(value).strip()

        if not smiles_value:
            raise ValueError(
                f"Empty SMILES at input index {row_index}"
            )

        smiles.append(smiles_value)

    if not smiles:
        raise ValueError(f"No SMILES were found in {path}")

    return smiles


def validate_fingerprint_arguments(
    radius: int,
    fp_size: int,
) -> None:
    """Validate Morgan fingerprint parameters."""
    if radius < 0:
        raise ValueError("Fingerprint radius must be zero or greater")

    if fp_size <= 0:
        raise ValueError("Fingerprint size must be greater than zero")


def get_count_ecfp(
    smiles: Sequence[str],
    radius: int,
    fp_size: int,
) -> Tuple[Dict[str, List[int]], List[List[int]]]:
    """
    Generate count-based Morgan/ECFP fingerprints.

    Returns
    -------
    fingerprints_by_smiles
        Dictionary mapping each SMILES to its fingerprint. Repeated SMILES
        occur once in this dictionary.

    fingerprints
        Fingerprints in the same order as the input SMILES.
    """
    validate_fingerprint_arguments(radius, fp_size)

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_size,
        includeChirality=True,
    )

    fingerprints_by_smiles = {}
    fingerprints = []

    for index, smiles_value in enumerate(smiles):
        mol = Chem.MolFromSmiles(smiles_value)

        if mol is None:
            raise ValueError(
                f"Invalid SMILES at input index {index}: "
                f"{smiles_value!r}"
            )

        fingerprint = generator.GetCountFingerprintAsNumPy(
            mol,
            customAtomInvariants=stereo_atom_invariants(mol),
        )

        fingerprint_list = fingerprint.astype(int).tolist()

        fingerprints_by_smiles[smiles_value] = fingerprint_list
        fingerprints.append(fingerprint_list)

    return fingerprints_by_smiles, fingerprints


def find_duplicate_fingerprint_groups(
    smiles: Sequence[str],
    fingerprints: Sequence[Sequence[int]],
) -> List[dict]:
    """
    Find groups of input records that produce identical fingerprints.

    Each returned group contains:
      - fingerprint group number
      - input indices
      - SMILES strings
      - number of records in the group
    """
    groups = defaultdict(list)

    for index, fingerprint in enumerate(fingerprints):
        fingerprint_array = np.asarray(
            fingerprint,
            dtype=np.int64,
        )

        groups[fingerprint_array.tobytes()].append(index)

    duplicate_groups = []
    group_number = 1

    for indices in groups.values():
        if len(indices) <= 1:
            continue

        duplicate_groups.append(
            {
                "group": group_number,
                "count": len(indices),
                "indices": indices,
                "smiles": [
                    smiles[index]
                    for index in indices
                ],
            }
        )

        group_number += 1

    return duplicate_groups


def assess_unique_fingerprints(
    smiles: Sequence[str],
    radius: int,
    fp_size: int,
    include_duplicate_groups: bool = False,
) -> dict:
    """
    Assess fingerprint uniqueness.

    Duplicate groups are included when include_duplicate_groups=True.
    """
    _, fingerprints = get_count_ecfp(
        smiles=smiles,
        radius=radius,
        fp_size=fp_size,
    )

    fingerprint_array = np.asarray(
        fingerprints,
        dtype=np.int64,
    )

    number_total = len(fingerprint_array)
    number_unique = np.unique(
        fingerprint_array,
        axis=0,
    ).shape[0]

    result = {
        "radius": radius,
        "fp_size": fp_size,
        "number_smiles": number_total,
        "number_unique_fingerprints": int(number_unique),
        "number_non_unique_entries": int(
            number_total - number_unique
        ),
        "fraction_unique": float(
            number_unique / number_total
        ),
    }

    if include_duplicate_groups:
        duplicate_groups = find_duplicate_fingerprint_groups(
            smiles=smiles,
            fingerprints=fingerprints,
        )

        result["number_duplicate_groups"] = len(
            duplicate_groups
        )
        result["duplicate_groups"] = duplicate_groups

    return result


def make_default_output_path(
    input_path: str,
    mode: str,
    radius: int,
    fp_size: int,
) -> Path:
    """
    Construct an informative output filename next to the input dataset.

    Examples
    --------
    SurfPro_processed_count_ecfp_r3_n2048.json

    SurfPro_processed_unique_ecfp_r3_n2048.json

    SurfPro_processed_duplicate_groups_r3_n2048.json
    """
    input_file = Path(input_path)

    suffix_by_mode = {
        "generate": "count_ecfp",
        "unique": "unique_ecfp",
        "duplicates": "duplicate_groups",
    }

    if mode not in suffix_by_mode:
        raise ValueError(f"Unknown output mode: {mode}")

    output_name = (
        f"{input_file.stem}_"
        f"{suffix_by_mode[mode]}_"
        f"r{radius}_n{fp_size}.json"
    )

    return input_file.parent / output_name

def save_json(
    data: object,
    output_path: Path,
) -> None:
    """Save data as formatted JSON."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved: {output_path}")


def run_generate(args: argparse.Namespace) -> None:
    """Generate and save count-based ECFP fingerprints."""
    smiles = load_smiles(
        input_path=args.input,
        smiles_column=args.smiles_column,
    )

    smiles_to_fp, _ = get_count_ecfp(
        smiles=smiles,
        radius=args.radius,
        fp_size=args.fp_size,
    )

    if args.output is None:
        output_path = make_default_output_path(
            input_path=args.input,
            mode="generate",
            radius=args.radius,
            fp_size=args.fp_size,
        )
    else:
        output_path = Path(args.output)

    save_json(smiles_to_fp, output_path)

    print(
        f"Generated and saved {len(smiles_to_fp)} fingerprints "
        f"using radius={args.radius}, fp_size={args.fp_size}."
    )



def run_unique(args: argparse.Namespace) -> None:
    """Run fingerprint-uniqueness assessment mode."""
    smiles = load_smiles(
        input_path=args.input,
        smiles_column=args.smiles_column,
    )

    # Duplicate groups are needed if they will be printed or saved.
    collect_duplicate_groups = (
        args.show_duplicates
        or args.save_duplicates is not None
    )

    result = assess_unique_fingerprints(
        smiles=smiles,
        radius=args.radius,
        fp_size=args.fp_size,
        include_duplicate_groups=collect_duplicate_groups,
    )

    print(f"Radius: {result['radius']}")
    print(f"Fingerprint size: {result['fp_size']}")
    print(f"Number of SMILES: {result['number_smiles']}")
    print(
        "Unique fingerprints: "
        f"{result['number_unique_fingerprints']}"
    )
    print(
        "Non-unique entries: "
        f"{result['number_non_unique_entries']}"
    )
    print(
        f"Unique fraction: {result['fraction_unique']:.6f}"
    )

    if collect_duplicate_groups:
        print(
            "Duplicate fingerprint groups: "
            f"{result['number_duplicate_groups']}"
        )

    if args.show_duplicates:
        for group in result["duplicate_groups"]:
            print(
                f"\nDuplicate group {group['group']} "
                f"({group['count']} entries)"
            )
            print(f"  Indices: {group['indices']}")

            for smiles_value in group["smiles"]:
                print(f"  SMILES: {smiles_value}")

    # Save the complete uniqueness assessment only when requested.
    if args.output is not None:
        uniqueness_output_path = Path(args.output)
        save_json(result, uniqueness_output_path)

    # nargs="?" with const="" distinguishes:
    #
    #   no --save-duplicates       -> None
    #   --save-duplicates          -> ""
    #   --save-duplicates PATH     -> PATH
    if args.save_duplicates is not None:
        if args.save_duplicates:
            duplicates_output_path = Path(
                args.save_duplicates
            )
        else:
            duplicates_output_path = make_default_output_path(
                input_path=args.input,
                mode="duplicates",
                radius=args.radius,
                fp_size=args.fp_size,
            )

        duplicate_output = {
            "source": str(Path(args.input)),
            "smiles_column": args.smiles_column,
            "radius": args.radius,
            "fp_size": args.fp_size,
            "number_duplicate_groups": result[
                "number_duplicate_groups"
            ],
            "duplicate_groups": result["duplicate_groups"],
        }

        save_json(
            duplicate_output,
            duplicates_output_path,
        )


def add_common_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    """Add CLI arguments shared by both modes."""
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help=(
            "Required input dataset. Supported formats are "
            "CSV, TSV, and plain text with one SMILES per line."
        ),
    )

    parser.add_argument(
        "--smiles-column",
        default="SMILES_canonical",
        help=(
            "Name of the SMILES column for CSV or TSV input. "
            "Ignored for plain-text input."
        ),
    )

    parser.add_argument(
        "--radius",
        "-r",
        type=int,
        default=3,
        help="Morgan fingerprint radius.",
    )

    parser.add_argument(
        "--fp-size",
        "-n",
        type=int,
        default=2048,
        help="Fingerprint vector size.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface."""
    parser = argparse.ArgumentParser(
        prog="ecfp.py",
        description=(
            "Generate count-based ECFP fingerprints or assess "
            "fingerprint uniqueness for a SMILES dataset."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        required=True,
        title="modes",
        metavar="{generate,unique}",
    )

    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate and save count-based ECFP fingerprints.",
        description=(
            "Generate count-based ECFP fingerprints. If --output "
            "is omitted, the result is saved next to the input file "
            "using an automatically generated filename."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    add_common_arguments(generate_parser)

    generate_parser.add_argument(
        "--output",
        "-o",
        help=(
            "Fingerprint output JSON path. If omitted, an informative "
            "filename is generated next to the input dataset."
        ),
    )

    generate_parser.set_defaults(function=run_generate)

    unique_parser = subparsers.add_parser(
        "unique",
        help="Assess the number of unique fingerprints.",
        description=(
            "Generate fingerprints and report the number of unique "
            "fingerprint vectors. Duplicate groups can be printed "
            "or saved separately."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    add_common_arguments(unique_parser)

    unique_parser.add_argument(
        "--output",
        "-o",
        help=(
            "Optional JSON path for the complete uniqueness assessment."
        ),
    )

    unique_parser.add_argument(
        "--show-duplicates",
        action="store_true",
        help="Print duplicate fingerprint groups to the terminal.",
    )

    unique_parser.add_argument(
        "--save-duplicates",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Save duplicate groups as JSON. PATH is optional. "
            "If PATH is omitted, an informative output filename "
            "is generated next to the input dataset."
        ),
    )

    unique_parser.set_defaults(function=run_unique)

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.function(args)
    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
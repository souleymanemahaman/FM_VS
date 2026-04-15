#!/usr/bin/env python3

import pandas as pd
from rdkit import Chem

INPUT_CSV = "merged_final_top1pct_deduplicated.csv"
OUTPUT_SDF = "final_selection.sdf"

SMILES_COL = "smiles"
ID_COL = "mol_id"


def main():
    df = pd.read_csv(INPUT_CSV)

    if SMILES_COL not in df.columns:
        raise ValueError(f"Column '{SMILES_COL}' not found in {INPUT_CSV}")
    if ID_COL not in df.columns:
        raise ValueError(f"Column '{ID_COL}' not found in {INPUT_CSV}")

    writer = Chem.SDWriter(OUTPUT_SDF)

    total = 0
    written = 0
    invalid = 0

    for _, row in df.iterrows():
        total += 1

        smiles = str(row[SMILES_COL]).strip()
        mol_id = str(row[ID_COL]).strip()

        if not smiles or smiles.lower() == "nan":
            invalid += 1
            continue

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid += 1
            continue

        # title line
        mol.SetProp("_Name", mol_id)

        # keep only these 2 properties
        mol.SetProp("mol_id", mol_id)
        mol.SetProp("smiles", smiles)

        writer.write(mol)
        written += 1

    writer.close()

    print(f"Input CSV: {INPUT_CSV}")
    print(f"Output SDF: {OUTPUT_SDF}")
    print(f"Total rows: {total}")
    print(f"Written molecules: {written}")
    print(f"Invalid/skipped: {invalid}")


if __name__ == "__main__":
    main()
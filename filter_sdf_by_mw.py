#!/usr/bin/env python3

import os
from rdkit import Chem
from rdkit.Chem import Descriptors

INPUT_FILES = [
    "iissc-000-000-000--000-499-999.sdf",
    "iissc-000-500-000--000-999-999.sdf",
    "iissc-001-000-000--001-499-999.sdf",
    "iissc-001-500-000--001-999-999.sdf",
    "iissc-002-000-000--002-499-999.sdf",
    "iissc-002-500-000--002-999-999.sdf",
    "iissc-003-000-000--003-499-999.sdf",
    "iissc-003-500-000--003-999-999.sdf",
    "iissc-004-000-000--004-499-999.sdf",
    "iissc-004-500-000--004-999-999.sdf",
    "iissc-005-000-000--005-499-999.sdf",
]

OUTPUT_DIR = "filtered_sdf"
MW_MIN = 250.0
MW_MAX = 600.0


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    grand_total = 0
    grand_kept = 0
    grand_invalid = 0

    for input_file in INPUT_FILES:
        base = os.path.basename(input_file)
        output_file = os.path.join(OUTPUT_DIR, base.replace(".sdf", "_mw250_600.sdf"))

        print(f"\nReading: {input_file}")
        supplier = Chem.SDMolSupplier(input_file, sanitize=True, removeHs=False)
        writer = Chem.SDWriter(output_file)

        total = 0
        kept = 0
        invalid = 0

        for mol in supplier:
            total += 1
            grand_total += 1

            if mol is None:
                invalid += 1
                grand_invalid += 1
                continue

            try:
                mw = Descriptors.ExactMolWt(mol)
                if MW_MIN <= mw <= MW_MAX:
                    mol.SetProp("molecular_weight", f"{mw:.4f}")
                    writer.write(mol)
                    kept += 1
                    grand_kept += 1
            except Exception:
                invalid += 1
                grand_invalid += 1

        writer.close()

        print(f"  Total:   {total}")
        print(f"  Kept:    {kept}")
        print(f"  Invalid: {invalid}")
        print(f"  Output:  {output_file}")

    print("\n=== Global summary ===")
    print(f"Total records: {grand_total}")
    print(f"Kept:          {grand_kept}")
    print(f"Invalid:       {grand_invalid}")


if __name__ == "__main__":
    main()
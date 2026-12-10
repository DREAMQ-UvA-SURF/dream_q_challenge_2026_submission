"""Build one row per molecule with three feature groups and the hit label.

    identity : CatalogID, Label, RDKit_SMILES           (copied from the input, unchanged)
    E_0000.. : ECFP4, 2048 bits    - Morgan radius 2, chirality on (same as the pipeline)
    P_0000.. : 2D pharmacophore, 2048 bits - RDKit Gobbi_Pharm2D (39,972 bits), folded
    R_<name> : 113 RDKit descriptors - the agreed list (Aalt-Jan, 2026-10-20)
    diagnostics (not features): canonical_smiles, descriptor_status, descriptor_errors,
                                pharm_status

RAW values only: nothing is filled, scaled or selected, and labels are never used
to compute anything. A blank cell means "no value" (invalid structure, failed
descriptor) and is never replaced by 0. Filling and
scaling belong inside each training fold, later in the pipeline.

Writes <out>.parquet (for the pipeline), <out>.csv (for inspection, opens in
Excel) and <out>.meta.json (settings, versions, checksums, counts). Existing
files are never overwritten.

    python src/build_feature_table.py --input data/retrospective_revealed_labels.csv \
        --out data/feature_table
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdPartialCharges
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D

from classical_encoding import ClassicalEncoder

ECFP_BITS, ECFP_RADIUS, ECFP_CHIRALITY = 2048, 2, True
PHARM_BITS = 2048

# The agreed 113 RDKit descriptors, in group order 3 + 1 + 1 + 5 + 18 + 85.
DESCRIPTOR_GROUPS = {
    'hydrogen_bonding_polarity': [
        'NumHDonors', 'NumHAcceptors', 'TPSA',
    ],
    'hydrophobicity': [
        'MolLogP',
    ],
    'molecular_size': [
        'MolWt',
    ],
    'flexibility_shape': [
        'NumRotatableBonds', 'FractionCSP3', 'Kappa1', 'Kappa2', 'Kappa3',
    ],
    'electrostatics': [
        'PEOE_VSA1', 'PEOE_VSA2', 'PEOE_VSA3', 'PEOE_VSA4', 'PEOE_VSA5', 'PEOE_VSA6',
        'PEOE_VSA7', 'PEOE_VSA8', 'PEOE_VSA9', 'PEOE_VSA10', 'PEOE_VSA11', 'PEOE_VSA12',
        'PEOE_VSA13', 'PEOE_VSA14', 'MaxPartialCharge', 'MinPartialCharge', 'MaxAbsPartialCharge', 'MinAbsPartialCharge',
    ],
    'functional_groups': [
        'fr_Al_COO', 'fr_Al_OH', 'fr_Al_OH_noTert', 'fr_ArN', 'fr_Ar_COO', 'fr_Ar_N',
        'fr_Ar_NH', 'fr_Ar_OH', 'fr_COO', 'fr_COO2', 'fr_C_O', 'fr_C_O_noCOO',
        'fr_C_S', 'fr_HOCCN', 'fr_Imine', 'fr_NH0', 'fr_NH1', 'fr_NH2',
        'fr_N_O', 'fr_Ndealkylation1', 'fr_Ndealkylation2', 'fr_Nhpyrrole', 'fr_SH', 'fr_aldehyde',
        'fr_alkyl_carbamate', 'fr_alkyl_halide', 'fr_allylic_oxid', 'fr_amide', 'fr_amidine', 'fr_aniline',
        'fr_aryl_methyl', 'fr_azide', 'fr_azo', 'fr_barbitur', 'fr_benzene', 'fr_benzodiazepine',
        'fr_bicyclic', 'fr_diazo', 'fr_dihydropyridine', 'fr_epoxide', 'fr_ester', 'fr_ether',
        'fr_furan', 'fr_guanido', 'fr_halogen', 'fr_hdrzine', 'fr_hdrzone', 'fr_imidazole',
        'fr_imide', 'fr_isocyan', 'fr_isothiocyan', 'fr_ketone', 'fr_ketone_Topliss', 'fr_lactam',
        'fr_lactone', 'fr_methoxy', 'fr_morpholine', 'fr_nitrile', 'fr_nitro', 'fr_nitro_arom',
        'fr_nitro_arom_nonortho', 'fr_nitroso', 'fr_oxazole', 'fr_oxime', 'fr_para_hydroxylation', 'fr_phenol',
        'fr_phenol_noOrthoHbond', 'fr_phos_acid', 'fr_phos_ester', 'fr_piperdine', 'fr_piperzine', 'fr_priamide',
        'fr_prisulfonamd', 'fr_pyridine', 'fr_quatN', 'fr_sulfide', 'fr_sulfonamd', 'fr_sulfone',
        'fr_term_acetylene', 'fr_tetrazole', 'fr_thiazole', 'fr_thiocyan', 'fr_thiophene', 'fr_unbrch_alkane',
        'fr_urea',
    ],
}

# ---------------------------------------------------------------------------
# Per-molecule calculations
# ---------------------------------------------------------------------------
def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def descriptor_functions() -> dict:
    """name -> RDKit function for the 113 agreed descriptors (fails if any is missing)."""
    names = [name for group in DESCRIPTOR_GROUPS.values() for name in group]
    if len(names) != 113 or len(names) != len(set(names)):
        raise ValueError("Expected the agreed 113 distinct descriptor names.")
    registry = dict(Descriptors.descList)
    missing = set(names) - registry.keys()
    if missing:
        raise ValueError(f"Installed RDKit lacks required descriptors: {sorted(missing)}")
    return {name: registry[name] for name in names}


def parse_smiles(smiles: str):
    """(mol, '') or (None, reason). Same parser settings as the descriptor notebook."""
    if not smiles.strip():
        return None, "empty_smiles"
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        try:
            mol = Chem.MolFromSmiles(smiles.strip(), params)
        except Exception as exc:
            return None, f"invalid_smiles: {exc}"
    if mol is None or mol.GetNumAtoms() == 0:
        return None, "invalid_smiles"
    return mol, ""


def calculate_descriptors(mol, functions: dict):
    """(values, status, errors). A failed descriptor stays NaN; never replaced by 0."""
    values = dict.fromkeys(functions, np.nan)
    # Fail explicitly for unsupported Gasteiger atom parameters or nonfinite charges.
    charge_error = ""
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol, throwOnParamFailure=True)
        for atom in mol.GetAtoms():
            for prop in ("_GasteigerCharge", "_GasteigerHCharge"):
                if not math.isfinite(float(atom.GetProp(prop))):
                    raise ValueError("nonfinite Gasteiger charge")
    except Exception as exc:
        charge_error = str(exc)
    errors = []
    for name, function in functions.items():
        try:
            if charge_error and ("PartialCharge" in name or name.startswith("PEOE_VSA")):
                raise ValueError(charge_error)
            value = float(function(mol))
            if not math.isfinite(value):
                raise ValueError("nonfinite descriptor")
            values[name] = value
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return values, ("partial" if errors else "ok"), " | ".join(errors)


def pharmacophore_bits(mol, n_bits: int = PHARM_BITS) -> np.ndarray:
    """Gobbi 2D pharmacophore fingerprint (topological distances), folded to n_bits.

    RDKit's Gobbi signature has 39,972 possible bits; bit i is set in the folded
    vector at position i % n_bits (several pharmacophores can share a position).
    """
    fp = Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)
    out = np.zeros(n_bits, dtype=np.int8)
    on = np.fromiter(fp.GetOnBits(), dtype=np.int64)
    out[on % n_bits] = 1
    return out


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
def build_feature_table(input_csv, out_base, id_col="CatalogID", smiles_col="RDKit_SMILES",
                        label_col="Label",
                        pharm_bits=PHARM_BITS, progress_every=1000):
    source = Path(input_csv).resolve()
    base = Path(out_base).resolve()
    if base.suffix:
        raise ValueError("--out is a base name without extension, e.g. data/feature_table")
    parquet_path, csv_path, meta_path = (base.with_name(base.name + ext)
                                         for ext in (".parquet", ".csv", ".meta.json"))
    for target in (parquet_path, csv_path, meta_path):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite: {target}")

    raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    identity = [c for c in (id_col, label_col, smiles_col) if c]
    absent = [c for c in identity if c not in raw.columns]
    if absent:
        raise ValueError(f"{source} lacks columns {absent}; found {list(raw.columns)}")
    ids = raw[id_col].str.strip()
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError(f"{id_col} must be non-blank and unique (it is the join key)")
    n = len(raw)

    functions = descriptor_functions()
    encoder = ClassicalEncoder(n_bits=ECFP_BITS, radius=ECFP_RADIUS, include_chirality=ECFP_CHIRALITY)
    E = np.zeros((n, ECFP_BITS), dtype=np.int8)
    P = np.zeros((n, pharm_bits), dtype=np.int8)
    R = np.full((n, len(functions)), np.nan)
    valid = np.zeros(n, dtype=bool)
    pharm_ok = np.zeros(n, dtype=bool)
    diag = {k: [""] * n for k in ("canonical_smiles", "descriptor_status", "descriptor_errors", "pharm_status")}

    for i, smiles in enumerate(raw[smiles_col]):
        mol, error = parse_smiles(smiles)
        if mol is None:
            diag["descriptor_status"][i] = diag["pharm_status"][i] = "invalid_smiles"
            diag["descriptor_errors"][i] = error
        else:
            bits = encoder.encode(smiles.strip())
            if bits is None:                          # parser disagreement: keep row, no features
                diag["descriptor_status"][i] = diag["pharm_status"][i] = "invalid_smiles"
                diag["descriptor_errors"][i] = "ECFP encoder could not parse the SMILES"
                continue
            valid[i] = True
            diag["canonical_smiles"][i] = Chem.MolToSmiles(mol, isomericSmiles=True)
            E[i] = bits
            values, status, errors = calculate_descriptors(mol, functions)
            R[i] = [values[name] for name in functions]
            diag["descriptor_status"][i], diag["descriptor_errors"][i] = status, errors
            try:
                P[i] = pharmacophore_bits(mol, pharm_bits)
                pharm_ok[i] = True
                diag["pharm_status"][i] = "ok"
            except Exception as exc:
                diag["pharm_status"][i] = f"failed: {exc}"
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  {i + 1:,}/{n:,} molecules", flush=True)

    e_cols = [f"E_{j:04d}" for j in range(ECFP_BITS)]
    p_cols = [f"P_{j:04d}" for j in range(pharm_bits)]
    r_cols = [f"R_{name}" for name in functions]
    E_df = pd.DataFrame(E, columns=e_cols).astype("Int8")
    E_df.loc[~valid, :] = pd.NA                       # no structure -> no bits, not zeros
    P_df = pd.DataFrame(P, columns=p_cols).astype("Int8")
    P_df.loc[~pharm_ok, :] = pd.NA
    parts = [raw[identity].reset_index(drop=True), E_df, P_df, pd.DataFrame(R, columns=r_cols)]

    parts.append(pd.DataFrame(diag))
    df = pd.concat(parts, axis=1)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "src/build_feature_table.py",
        "input_file": source.name, "input_sha256": sha256(source), "row_count": n,
        "identity_columns": identity,
        "groups": {
            "E": {"columns": f"E_0000..E_{ECFP_BITS - 1:04d}", "count": ECFP_BITS,
                  "definition": f"Morgan/ECFP radius {ECFP_RADIUS}, {ECFP_BITS} bits, "
                                f"includeChirality={ECFP_CHIRALITY} (src/classical_encoding.py)"},
            "P": {"columns": f"P_0000..P_{pharm_bits - 1:04d}", "count": pharm_bits,
                  "definition": "RDKit Gobbi_Pharm2D 2D pharmacophore fingerprint, topological "
                                "distances, signature bit i folded to i % "
                                f"{pharm_bits} (logical OR)"},
            "R": {"columns": r_cols, "count": len(r_cols),
                  "definition": "RDKit Descriptors, agreed 113-name list", "groups": DESCRIPTOR_GROUPS},
        },
        "diagnostic_columns_not_features": list(diag),
        "status_counts": {"descriptor_status": dict(Counter(diag["descriptor_status"]))},
        "pharm_status_counts": dict(Counter(s if not s.startswith("failed") else "failed"
                                            for s in diag["pharm_status"])),
        "missing_counts": {c: int(df[c].isna().sum()) for c in r_cols
                           if df[c].isna().any()},
        "label_counts": dict(Counter(raw[label_col])) if label_col else None,
        "versions": {"rdkit": rdBase.rdkitVersion, "python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__},
        "notes": [
            "Raw values: no filling, scaling, selection or label use. Blank = no value, never 0.",
            "Fit any filling/scaling/feature selection inside training folds only.",
            "Rows and their order are exactly those of the input file.",
        ],
    }

    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    try:
        df.to_parquet(parquet_path, index=False)
        written.append(parquet_path)
        with csv_path.open("x", encoding="utf-8-sig", newline="") as handle:
            written.append(csv_path)
            df.to_csv(handle, index=False)
        meta["parquet_sha256"], meta["csv_sha256"] = sha256(parquet_path), sha256(csv_path)
        with meta_path.open("x", encoding="utf-8") as handle:
            written.append(meta_path)
            json.dump(meta, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return df, meta, (parquet_path, csv_path, meta_path)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="One row per molecule: ECFP | pharmacophore | RDKit.")
    p.add_argument("--input", default="data/retrospective_revealed_labels.csv")
    p.add_argument("--out", default="data/feature_table", help="base name; .parquet/.csv/.meta.json added")
    p.add_argument("--id-col", default="CatalogID")
    p.add_argument("--smiles-col", default="RDKit_SMILES")
    p.add_argument("--label-col", default="Label", help="'' for an unlabelled file")
    p.add_argument("--pharm-bits", type=int, default=PHARM_BITS)
    args = p.parse_args(argv)

    df, meta, paths = build_feature_table(args.input, args.out, args.id_col, args.smiles_col,
                                          label_col=args.label_col or None, pharm_bits=args.pharm_bits)
    g = meta["groups"]
    print(f"rows       : {meta['row_count']}  labels {meta['label_counts']}")
    print(f"columns    : {df.shape[1]} = {len(meta['identity_columns'])} identity + "
          f"E {g['E']['count']} + P {g['P']['count']} + R {g['R']['count']} + "
          f"{len(meta['diagnostic_columns_not_features'])} diagnostics")
    print(f"status     : {meta['status_counts']}  pharmacophore {meta['pharm_status_counts']}")
    print(f"missing    : {meta['missing_counts']}")
    for path in paths:
        print(f"wrote      : {path}")


if __name__ == "__main__":
    main()

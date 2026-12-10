"""Classical baseline encoding: SMILES -> ECFP fingerprint.

This is step 1 of the encoding project. The ECFP (Morgan) fingerprint is the
standard "classical" way to turn a molecule into a fixed-length numeric vector:
a 2048-slot bit-vector where each slot flags the presence of one local
substructure. Every quantum encoding we build later will start from this same
vector, so we define it once, cleanly, here.

Design: `ClassicalEncoder` is a small self-contained component (composition, not
inheritance) with one job -- turn a SMILES string into a vector. The dataset
helper `encode_dataframe` just *uses* an encoder instance, so later we can drop
in an AngleEncoder / AmplitudeEncoder with the same `.encode()` method and reuse
all the CSV plumbing unchanged.

CLI:
    python src/classical_encoding.py \
        --in  data/retrospective_revealed_labels.csv \
        --out data/labeled_classical.csv \
        --smiles-col RDKit_SMILES
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")  # silence RDKit's parse chatter


@dataclass
class ClassicalEncoder:
    """Turn a SMILES string into an ECFP (Morgan) bit-vector.

    Parameters
    ----------
    n_bits : length of the fingerprint (number of slots).
    radius : Morgan radius. radius=2 == "ECFP4", the common default.
    """

    n_bits: int = 2048
    radius: int = 2
    include_chirality: bool = True   # match the baseline notebook (encodes stereochemistry)

    def __post_init__(self) -> None:
        # One generator, reused for every molecule -> faster and deterministic.
        self._gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits, includeChirality=self.include_chirality
        )

    @property
    def name(self) -> str:
        return f"ecfp{self.radius * 2}_{self.n_bits}"

    def encode(self, smiles: str) -> np.ndarray | None:
        """SMILES -> float32 vector of 0/1, or None if the SMILES won't parse."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = self._gen.GetFingerprint(mol)
        arr = np.zeros((self.n_bits,), dtype=np.float32)
        Chem.DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    def encode_many(self, smiles_list) -> tuple[np.ndarray, list[int]]:
        """Encode a list of SMILES. Returns (matrix, indices_that_parsed)."""
        vectors, ok = [], []
        for i, smi in enumerate(smiles_list):
            v = self.encode(smi)
            if v is not None:
                vectors.append(v)
                ok.append(i)
        matrix = np.stack(vectors) if vectors else np.empty((0, self.n_bits), np.float32)
        return matrix, ok


def unpack_bits(packed: str) -> np.ndarray:
    """Inverse of the packed column: "b0100..." -> float32 array of 0/1."""
    return np.array(list(packed[1:]), dtype=np.float32)


def encode_dataframe(
    df: pd.DataFrame,
    encoder: ClassicalEncoder,
    smiles_col: str,
    packed: bool = True,
) -> pd.DataFrame:
    """Attach the encoding to the original rows.

    packed=True  -> one extra column holding the 2048-bit vector as a string.
                    It is prefixed with 'b' (e.g. "b0100...") so CSV readers keep
                    it as text; a bare digit string would be parsed as one huge
                    number and overflow. Use `unpack_bits()` to get the array back.
    packed=False -> one column per bit (bit_0000 ... bit_2047). Big, but handy
                    if you want to load features straight from the CSV.
    Rows whose SMILES fail to parse are dropped (and reported by the caller).
    """
    matrix, ok = encoder.encode_many(df[smiles_col].tolist())
    out = df.iloc[ok].reset_index(drop=True).copy()

    if packed:
        bits = ["b" + "".join(str(int(b)) for b in row) for row in matrix.astype(int)]
        out[encoder.name] = bits
    else:
        cols = [f"bit_{i:04d}" for i in range(encoder.n_bits)]
        feats = pd.DataFrame(matrix.astype(np.int8), columns=cols)
        out = pd.concat([out, feats], axis=1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Attach ECFP encoding to a SMILES CSV.")
    p.add_argument("--in", dest="inp", default="data/retrospective_revealed_labels.csv")
    p.add_argument("--out", dest="out", default="data/labeled_classical.csv")
    p.add_argument("--smiles-col", default="RDKit_SMILES")
    p.add_argument("--n-bits", type=int, default=2048)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--explode", action="store_true",
                   help="one column per bit instead of a single packed string")
    args = p.parse_args()

    df = pd.read_csv(args.inp)
    if args.smiles_col not in df.columns:
        raise SystemExit(
            f"column '{args.smiles_col}' not in {args.inp}; "
            f"found {list(df.columns)}"
        )

    encoder = ClassicalEncoder(n_bits=args.n_bits, radius=args.radius)
    out = encode_dataframe(df, encoder, args.smiles_col, packed=not args.explode)

    dropped = len(df) - len(out)
    out.to_csv(args.out, index=False)
    print(f"encoder    : {encoder.name}")
    print(f"read       : {len(df)} rows from {args.inp}")
    print(f"encoded    : {len(out)} rows ({dropped} dropped for unparseable SMILES)")
    print(f"wrote      : {args.out}  ({'exploded bit columns' if args.explode else 'packed bit-string column'})")


if __name__ == "__main__":
    main()
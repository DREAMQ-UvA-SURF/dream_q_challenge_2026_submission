"""PCA reduction: 2048-bit ECFP -> a handful of dense components.

Step 2 of the encoding project. A quantum circuit can hold only a few numbers,
so before any quantum encoding we compress the sparse 2048-bit fingerprint down
to `n_components` dense features with PCA. This is the bridge between the
classical encoding (step 1) and the quantum encoders (next).

Design mirrors `ClassicalEncoder`: `PCAReducer` is a small component with
`fit` / `transform` / `name`. It takes the ECFP matrix and returns the reduced
features. The dataset helper reads the step-1 CSV, reduces, and writes a new CSV
with the original data + ECFP + PCA columns.

Note on leakage: here we fit PCA on whatever file you pass, which is fine for
inspecting the data. For real model evaluation, PCA must be fit on the TRAIN
fold only -- we'll handle that when we build the comparison. The fitted model is
saved (joblib) so the same components can be reused to transform the pool later.

CLI:
    python src/pca_reduction.py \
        --in  data/labeled_classical.csv \
        --out data/labeled_pca.csv \
        --n-components 8
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from classical_encoding import unpack_bits


@dataclass
class PCAReducer:
    """Reduce an ECFP matrix to `n_components` dense PCA features."""

    n_components: int = 64
    seed: int = 42
    _pca: PCA = field(init=False, repr=False, default=None)

    @property
    def name(self) -> str:
        return f"pca{self.n_components}"

    def fit(self, X: np.ndarray) -> "PCAReducer":
        self._pca = PCA(n_components=self.n_components, random_state=self.seed).fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("call fit() before transform()")
        return self._pca.transform(X).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self._pca.explained_variance_ratio_


def _matrix_from_packed(df: pd.DataFrame, ecfp_col: str) -> np.ndarray:
    """Rebuild the (n, n_bits) float matrix from the packed 'b0101...' column."""
    return np.stack([unpack_bits(s) for s in df[ecfp_col].astype(str)])


def pack_vector(vec: np.ndarray) -> str:
    """Store a float vector in one cell: ';'-joined. Stays text on CSV read."""
    return ";".join(f"{x:.6g}" for x in vec)


def unpack_vector(cell: str) -> np.ndarray:
    """Inverse of pack_vector: '0.12;1.3;...' -> float32 array."""
    return np.array(cell.split(";"), dtype=np.float32)


def reduce_dataframe(
    df: pd.DataFrame, reducer: PCAReducer, ecfp_col: str, packed: bool = True
) -> pd.DataFrame:
    """Add the PCA reduction next to the existing data.

    packed=True  -> one column (e.g. 'pca64') holding the whole vector as a
                    ';'-joined string. Recover it with unpack_vector().
    packed=False -> one column per component (pca_0 ... pca_{k-1}).
    """
    X = _matrix_from_packed(df, ecfp_col)
    Z = reducer.fit_transform(X)
    out = df.copy()
    if packed:
        out[reducer.name] = [pack_vector(row) for row in Z]
    else:
        out[[f"pca_{i}" for i in range(reducer.n_components)]] = Z
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Add PCA reduction of ECFP to a CSV.")
    p.add_argument("--in", dest="inp", default="data/labeled_classical.csv")
    p.add_argument("--out", dest="out", default="data/labeled_pca.csv")
    p.add_argument("--ecfp-col", default="ecfp4_2048")
    p.add_argument("--n-components", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--explode", action="store_true",
                   help="one column per component instead of a single vector cell")
    p.add_argument("--model-out", default="data/pca_model.joblib",
                   help="where to save the fitted PCA (set '' to skip)")
    args = p.parse_args()

    df = pd.read_csv(args.inp)
    if args.ecfp_col not in df.columns:
        raise SystemExit(
            f"column '{args.ecfp_col}' not in {args.inp}; "
            f"run src/classical_encoding.py first. found {list(df.columns)}"
        )

    reducer = PCAReducer(n_components=args.n_components, seed=args.seed)
    out = reduce_dataframe(df, reducer, args.ecfp_col, packed=not args.explode)
    out.to_csv(args.out, index=False)

    evr = reducer.explained_variance_ratio
    print(f"reducer    : {reducer.name}")
    print(f"read       : {len(df)} rows from {args.inp}")
    print(f"reduced    : 2048 bits -> {args.n_components} PCA components")
    print(f"variance   : per-comp {np.round(evr, 3).tolist()}")
    print(f"             cumulative {evr.sum():.1%} of total variance kept")
    print(f"wrote      : {args.out}")

    if args.model_out:
        import joblib
        joblib.dump(reducer._pca, args.model_out)
        print(f"model      : {args.model_out} (reuse to transform the pool consistently)")


if __name__ == "__main__":
    main()
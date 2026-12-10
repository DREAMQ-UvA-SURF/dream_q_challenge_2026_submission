"""Fill and scale the per-molecule feature table, fitted on the TRAIN fold only.

The table built by ``src/build_feature_table.py`` stores raw values, with blanks
where no value exists. Models need complete numbers, so per cross-validation fold:

  * fingerprint bits (``E_*``, ``P_*``): kept as 0/1. A blank (only possible for
    a structure RDKit could not read) is filled with the train-fold median bit.
  * descriptors and OPERA values (``R_*``, ``O_*``): blanks filled with the
    train-fold median, then standardized with the train-fold mean and standard
    deviation (a constant column is centred but not divided by zero).
  * missingness flags: for ``O_pKa_acidic_1`` / ``O_pKa_basic_1`` a blank means
    OPERA predicted no acidic / basic site, which is information. A flag column
    ``<name>_missing`` (1 = no site predicted) keeps it. Molecules OPERA did not
    return at all (``opera_status != returned``) get flag 0: unknown, not "no site".

Everything is learned in ``fit(train)`` and applied unchanged by ``transform``,
so test-fold molecules never influence the numbers. Labels are never used.

    prep = FoldPreprocessor(feature_columns(table, ["E", "O"])).fit(table.iloc[tr])
    X_train, X_test = prep.transform(table.iloc[tr]), prep.transform(table.iloc[te])
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GROUPS = ("E", "P", "R", "O")          # ECFP | pharmacophore | RDKit descriptors | OPERA
BIT_GROUPS = ("E", "P")                # 0/1 fingerprints: filled, never scaled
DEFAULT_FLAGS = ("O_pKa_acidic_1", "O_pKa_basic_1")


def feature_columns(table: pd.DataFrame, groups) -> list[str]:
    """Columns of the chosen groups, in table order (prefix ``<group>_`` at the START)."""
    groups = list(groups)
    unknown = [g for g in groups if g not in GROUPS]
    if not groups or unknown:
        raise ValueError(f"groups must be a non-empty subset of {list(GROUPS)}; got {groups}")
    cols = [c for c in table.columns if c.split("_", 1)[0] in groups and "_" in c]
    missing = [g for g in groups if not any(c.startswith(g + "_") for c in cols)]
    if missing:
        raise ValueError(f"the table has no columns for group(s) {missing}")
    return cols


@dataclass
class FoldPreprocessor:
    """Train-fold median fill + standardization of R/O + OPERA 'no site' flags."""

    columns: list
    flag_columns: tuple = DEFAULT_FLAGS
    standardize: bool = True
    _median: np.ndarray = field(init=False, default=None, repr=False)
    _mean: np.ndarray = field(init=False, default=None, repr=False)
    _std: np.ndarray = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.columns = list(self.columns)
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("columns must be a non-empty list of distinct names")
        # Flags only for requested columns that are actually selected (e.g. not when O is off).
        self.flag_columns = tuple(c for c in self.flag_columns if c in self.columns)
        self._is_bit = np.array([c.split("_", 1)[0] in BIT_GROUPS for c in self.columns])
        self._flag_idx = [self.columns.index(c) for c in self.flag_columns]

    @property
    def output_names(self) -> list[str]:
        return self.columns + [f"{c}_missing" for c in self.flag_columns]

    @property
    def width(self) -> int:
        return len(self.output_names)

    def _matrix(self, table: pd.DataFrame) -> np.ndarray:
        absent = [c for c in self.columns if c not in table.columns]
        if absent:
            raise ValueError(f"table lacks feature columns {absent[:5]}")
        X = table[self.columns].astype("float64").to_numpy(na_value=np.nan)
        if np.isinf(X).any():
            raise ValueError("feature table contains infinite values")
        return X

    @staticmethod
    def _returned(table: pd.DataFrame) -> np.ndarray:
        if "opera_status" not in table.columns:
            return np.ones(len(table), dtype=bool)
        return table["opera_status"].eq("returned").fillna(False).to_numpy(dtype=bool)

    def fit(self, train: pd.DataFrame) -> "FoldPreprocessor":
        X = self._matrix(train)
        observed = ~np.isnan(X)
        empty = [c for c, ok in zip(self.columns, observed.any(axis=0)) if not ok]
        if empty:
            raise ValueError(f"columns with no values in the training fold: {empty[:5]}")
        with np.errstate(all="ignore"):
            self._median = np.nanmedian(X, axis=0)
        filled = np.where(observed, X, self._median)
        self._mean = np.zeros(X.shape[1])
        self._std = np.ones(X.shape[1])
        if self.standardize:
            scale = ~self._is_bit
            self._mean[scale] = filled[:, scale].mean(axis=0)
            std = filled[:, scale].std(axis=0)
            # Constant (or numerically constant) in the train fold: centre only, never divide
            # by ~0, which would turn a different test value into an astronomically large number.
            tiny = std <= 1e-12 * np.maximum(1.0, np.abs(self._mean[scale]))
            self._std[scale] = np.where(tiny, 1.0, std)
        return self

    def transform(self, table: pd.DataFrame) -> np.ndarray:
        if self._median is None:
            raise RuntimeError("call fit() before transform()")
        X = self._matrix(table)
        missing = np.isnan(X)
        values = (np.where(missing, self._median, X) - self._mean) / self._std
        flags = missing[:, self._flag_idx] & self._returned(table)[:, None]
        return np.hstack([values, flags.astype(np.float64)]).astype(np.float32)

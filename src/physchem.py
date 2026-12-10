"""Physical-property featurizers: SMILES -> dense descriptor vector.

Two reduction methods, both shaped like PCAReducer (compute -> impute ->
standardize -> select to n_components), so they drop into the pipeline next to
pca/graph and keep the hard-negative mining + QNN + comparison plumbing intact.

  physchem     : general 2D physicochemical / topological descriptors (full RDKit
                 panel, ~200): MW, LogP, TPSA, HBD/HBA, rings, fraction Csp3,
                 Chi/Kappa, BertzCT, ... Supervised selection keeps the most
                 discriminative for the qubit budget (Mensa-style).

  physchem_qm  : electronic / charge / polarizability descriptors only -- a fast,
                 dependency-free proxy for quantum-mechanical features:
                   * BCUT2D_*   eigenvalues of charge- & polarizability-weighted matrices
                   * PEOE_VSA*  surface area binned by partial charge
                   * SMR_VSA*   surface area binned by molar refractivity (~polarizability)
                   * SlogP_VSA* / EState_VSA* / VSA_EState* electronic-surface descriptors
                   * Gasteiger partial-charge stats, valence electrons, TPSA, MolMR
                 True xTB/DFT HOMO-LUMO-dipole is a heavier drop-in upgrade behind
                 this same interface (compute from a 3D conformer); not enabled here.

Selection is fit on the TRAIN fold only (ANOVA F-test, supervised) -> no leakage.
Descriptors are computed once per run and cached across folds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif

RDLogger.DisableLog("rdApp.*")

# QM-flavored descriptor families (electronic / charge / polarizability)
_QM_PREFIXES = ("BCUT2D_", "PEOE_VSA", "SMR_VSA", "SlogP_VSA", "EState_VSA", "VSA_EState")
_QM_EXTRA = {"MaxPartialCharge", "MinPartialCharge", "MaxAbsPartialCharge",
             "MinAbsPartialCharge", "NumValenceElectrons", "NumRadicalElectrons",
             "TPSA", "MolMR"}


def _descriptor_list(kind: str):
    names, funcs = [], []
    for name, fn in Descriptors._descList:
        keep = (name.startswith(_QM_PREFIXES) or name in _QM_EXTRA) if kind == "physchem_qm" else True
        if keep:
            names.append(name); funcs.append(fn)
    return names, funcs


_CACHE: dict = {}


def compute_descriptors(smiles, kind: str):
    """(n_molecules, n_descriptors) float matrix. NaN where a descriptor fails."""
    key = (kind, len(smiles), smiles[0] if len(smiles) else "", smiles[-1] if len(smiles) else "")
    if key in _CACHE:
        return _CACHE[key]
    names, funcs = _descriptor_list(kind)
    rows = []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            rows.append([np.nan] * len(funcs)); continue
        vals = []
        for fn in funcs:
            try:
                vals.append(float(fn(m)))
            except Exception:
                vals.append(np.nan)
        rows.append(vals)
    X = np.asarray(rows, dtype=np.float64)
    X[~np.isfinite(X)] = np.nan
    _CACHE[key] = (X, names)
    return X, names


@dataclass
class DescriptorReducer:
    """Impute -> drop constant cols -> standardize -> select to n_components."""

    n_components: int = 64
    select: str = "anova"   # anova (supervised) | pca
    seed: int = 42
    _imp: object = field(init=False, default=None, repr=False)
    _vt: object = field(init=False, default=None, repr=False)
    _sc: object = field(init=False, default=None, repr=False)
    _sel: object = field(init=False, default=None, repr=False)

    @property
    def name(self) -> str:
        return f"descr{self.n_components}"

    def fit(self, X, y=None):
        self._imp = SimpleImputer(strategy="median").fit(X)
        Xi = self._imp.transform(X)
        self._vt = VarianceThreshold(0.0).fit(Xi)
        Xv = self._vt.transform(Xi)
        self._sc = StandardScaler().fit(Xv)
        Xs = self._sc.transform(Xv)
        k = min(self.n_components, Xs.shape[1])
        if self.select == "pca":
            self._sel = PCA(k, random_state=self.seed).fit(Xs)
        else:
            self._sel = SelectKBest(f_classif, k=k).fit(Xs, y)
        return self

    def transform(self, X):
        Xs = self._sc.transform(self._vt.transform(self._imp.transform(X)))
        return self._sel.transform(Xs).astype(np.float32)

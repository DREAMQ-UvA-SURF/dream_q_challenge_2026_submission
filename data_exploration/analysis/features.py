"""Load the DREAM-Q retrospective data and compute per-molecule properties.

Everything expensive is cached as parquet in `.cache/`, keyed on the source files' size and mtime
plus SCHEMA_VERSION, so the first run takes a few minutes and later runs are instant.
Bump SCHEMA_VERSION whenever the computed columns change.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator
from rdkit.Chem import rdMolDescriptors as rd
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "data"  # the repo's copy of the DREAM-Q CSVs
CACHE = ROOT / ".cache"
SCHEMA_VERSION = 3

DESCRIPTORS = {
    "MW": Descriptors.MolWt,
    "logP": Descriptors.MolLogP,
    "TPSA": rd.CalcTPSA,
    "HBD": rd.CalcNumHBD,
    "HBA": rd.CalcNumHBA,
    "RotB": rd.CalcNumRotatableBonds,
    "Rings": rd.CalcNumRings,
    "AroRings": rd.CalcNumAromaticRings,
    "HeavyAtoms": lambda m: m.GetNumHeavyAtoms(),
    "Fsp3": rd.CalcFractionCSP3,
    "Heteroatoms": rd.CalcNumHeteroatoms,
    "Charge": Chem.GetFormalCharge,
    "QED": QED.qed,
}

# Substructure counts motivated a priori by ATP-site (hinge-binding) kinase ligands.
COUNTS = {
    "aromatic NH": "[nH]",
    "aromatic N acceptor": "[n;H0;X2]",
    "amide": "C(=O)[NX3]",
    "halogen": "[Cl,Br,I]",
    "nitrile": "C#N",
    "phenol OH": "c[OH]",
}

# Substructures that recur among the 39 positives, plus a few common groups for contrast.
# MINED marks the ones picked by looking at the positives: any score on them is optimistic.
MINED = {"indazole", "benzothiazole", "aryl-5-ring heteroaryl", "pyrazole NH"}
MOTIFS = {
    "indazole": "c1ccc2[nH]ncc2c1",
    "anilide (aryl-NH-C=O)": "c[NX3H1]C(=O)",
    "benzothiazole": "c1ccc2scnc2c1",
    "aryl-5-ring heteroaryl": "[c;r6]-[a;r5]",
    "pyrazole NH": "[nH]1nccc1",
    "urea": "[NX3]C(=O)[NX3]",
    "sulfonamide": "S(=O)(=O)[NX3]",
    "carboxylic acid": "C(=O)[OH]",
    "tertiary amide": "C(=O)[NX3H0]([#6])[#6]",
    "piperidine/piperazine": "[N;R]1CC[C,N]CC1",
}


def _cached(name, sources, build):
    """Return the parquet cache `name`, rebuilding it if any source file changed."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.parquet"
    stamp = f"v{SCHEMA_VERSION};" + ";".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in sources)
    stamp_file = path.with_suffix(".stamp")
    if path.exists() and stamp_file.exists() and stamp_file.read_text() == stamp:
        return pd.read_parquet(path)
    df = build()
    df.to_parquet(path)
    stamp_file.write_text(stamp)
    return df


def candidate_features(df):
    """Every numeric per-molecule feature worth screening (descriptors, counts, fractions, motifs)."""
    lab = df[df["set"] != "unlabeled"]
    cols = [c for c in DESCRIPTORS if lab[c].nunique() > 1]  # drops Charge: all labeled molecules are neutral
    return (cols + list(COUNTS) + ["sp2 fraction", "aromatic fraction", "Brenk alerts"]
            + [f"motif:{k}" for k in MOTIFS])


def load_raw():
    """Labeled and unlabeled tables as shipped, with a canonical SMILES column."""
    lab = pd.read_csv(DATA / "retrospective_revealed_labels.csv").rename(columns={"RDKit_SMILES": "SMILES"})
    unl = pd.read_csv(DATA / "retrospective_split_nolabels.csv")
    return lab, unl


def largest_sp2_system(m):
    """Atom indices of the largest connected group of aromatic/sp2 heavy atoms (the flat conjugated core)."""
    flat = {a.GetIdx() for a in m.GetAtoms()
            if a.GetIsAromatic() or a.GetHybridization() == Chem.HybridizationType.SP2}
    seen, best = set(), set()
    for start in flat:
        if start in seen:
            continue
        stack, group = [start], {start}
        seen.add(start)
        while stack:
            for nb in m.GetAtomWithIdx(stack.pop()).GetNeighbors():
                if nb.GetIdx() in flat and nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    group.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        best = max(best, group, key=len)
    return best


def sp2_fraction(m):
    """Fraction of heavy atoms in the largest connected aromatic/sp2 system."""
    return len(largest_sp2_system(m)) / m.GetNumHeavyAtoms()


def _alert_catalog(which):
    params = FilterCatalogParams()
    params.AddCatalog(which)
    return FilterCatalog(params)


def _props(smiles):
    pains = _alert_catalog(FilterCatalogParams.FilterCatalogs.PAINS)
    brenk = _alert_catalog(FilterCatalogParams.FilterCatalogs.BRENK)
    counts = {k: Chem.MolFromSmarts(v) for k, v in COUNTS.items()}
    motifs = {k: Chem.MolFromSmarts(v) for k, v in MOTIFS.items()}
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            rows.append({"valid": False})
            continue
        r = {"valid": True, "canonical": Chem.MolToSmiles(m),
             "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=m)}
        r |= {k: f(m) for k, f in DESCRIPTORS.items()}
        r |= {k: len(m.GetSubstructMatches(q)) for k, q in counts.items()}
        r["sp2 fraction"] = sp2_fraction(m)
        r["PAINS"] = pains.HasMatch(m)          # assay-interference substructures
        r["Brenk alerts"] = len(brenk.GetMatches(m))  # unwanted/reactive groups
        r["aromatic fraction"] = sum(a.GetIsAromatic() for a in m.GetAtoms()) / m.GetNumHeavyAtoms()
        r |= {f"motif:{k}": m.HasSubstructMatch(q) for k, q in motifs.items()}
        rows.append(r)
    return pd.DataFrame(rows)


def load():
    """One table: every molecule in the unlabeled file, with `Label` = 1/0 where revealed, NaN otherwise."""
    lab, unl = load_raw()
    srcs = [DATA / "retrospective_revealed_labels.csv", DATA / "retrospective_split_nolabels.csv"]

    def build():
        df = unl.merge(lab, on="CatalogID", how="left", suffixes=("", "_lab"))
        df["SMILES"] = df["SMILES_lab"].fillna(df["SMILES"])
        df = df.drop(columns="SMILES_lab").reset_index(drop=True)
        return pd.concat([df, _props(df["SMILES"])], axis=1)

    df = _cached("molecules", srcs, build)
    df["set"] = df["Label"].map({1: "positive", 0: "negative"}).fillna("unlabeled")
    return df


def structure_mismatches():
    """Labeled IDs whose canonical structure differs between the two source files."""
    lab, unl = load_raw()
    ov = lab.merge(unl, on="CatalogID", suffixes=("_labeled", "_unlabeled"))
    can = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
    ov = ov[ov["SMILES_labeled"].map(can) != ov["SMILES_unlabeled"].map(can)]
    return ov.reset_index(drop=True)


def fingerprints(smiles, radius=2, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def fp_matrix(fps):
    X = np.zeros((len(fps), fps[0].GetNumBits()), dtype=np.uint8)
    for i, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, X[i])
    return X


def nearest_similarity(query_fps, ref_fps, exclude_self=False):
    """Max Tanimoto of each query to the reference set (optionally skipping identical index)."""
    out = np.empty(len(query_fps))
    for i, fp in enumerate(query_fps):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
        if exclude_self:
            sims[i] = -1
        out[i] = sims.max()
    return out


def butina_clusters(fps, cutoff=0.6):
    """Butina clustering at Tanimoto *distance* `cutoff`; returns a cluster id per molecule (0 = largest)."""
    dists = []
    for i in range(1, len(fps)):
        dists.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    ids = np.empty(len(fps), dtype=int)
    for cid, members in enumerate(sorted(clusters, key=len, reverse=True)):
        ids[list(members)] = cid
    return ids

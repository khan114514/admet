"""Chemistry utilities for temporal QSAR maintenance experiments."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError("RDKit is required for QSAR chemistry utilities in this project.") from exc


def canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(scaffold, canonical=True)


def compute_basic_descriptors(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return {
            "mw": np.nan,
            "logp": np.nan,
            "tpsa": np.nan,
        }
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
    }


def ecfp_bit_matrix(smiles_values: Iterable[str], n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    generator = None
    if hasattr(AllChem, "GetMorganGenerator"):
        generator = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)

    rows = []
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles or "")
        if mol is None:
            rows.append(np.zeros(n_bits, dtype=np.float32))
            continue
        if generator is not None:
            fingerprint = generator.GetFingerprint(mol)
        else:  # pragma: no cover - older RDKit fallback
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        array = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fingerprint, array)
        rows.append(array)
    return np.vstack(rows)


def attach_chemistry_columns(frame: pd.DataFrame, smiles_column: str) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["canonical_smiles"] = prepared[smiles_column].fillna("").astype(str).map(canonicalize_smiles)
    prepared["murcko_scaffold"] = prepared["canonical_smiles"].map(murcko_scaffold_smiles)
    descriptors = prepared["canonical_smiles"].map(compute_basic_descriptors).apply(pd.Series)
    return pd.concat([prepared, descriptors], axis=1)

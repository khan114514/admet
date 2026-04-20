"""Feature builders reused from the earlier ADMET scaffold, adapted here for temporal endpoint maintenance."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError("RDKit is required for QSAR feature generation in this project.") from exc


def smiles_to_feature_dict(smiles: str) -> dict:
    smiles = smiles or ""
    tokens = []
    for ngram_size in (1, 2, 3):
        for index in range(max(len(smiles) - ngram_size + 1, 0)):
            tokens.append(smiles[index : index + ngram_size])
    if not tokens:
        tokens = ["<empty>"]
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _hashed_smiles_features(smiles_values: Iterable[str], num_features: int) -> np.ndarray:
    hasher = FeatureHasher(n_features=num_features, input_type="dict", alternate_sign=False)
    feature_matrix = hasher.transform(smiles_to_feature_dict(value) for value in smiles_values)
    return feature_matrix.toarray().astype(np.float32)


def _ecfp_features(smiles_values: Iterable[str], num_features: int, ecfp_radius: int) -> np.ndarray:
    generator = None
    if hasattr(AllChem, "GetMorganGenerator"):
        generator = AllChem.GetMorganGenerator(radius=ecfp_radius, fpSize=num_features)

    rows: List[np.ndarray] = []
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(smiles or "")
        if mol is None:
            rows.append(np.zeros(num_features, dtype=np.float32))
            continue
        if generator is not None:
            fingerprint = generator.GetFingerprint(mol)
        else:  # pragma: no cover - older RDKit fallback
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=ecfp_radius, nBits=num_features)
        array = np.zeros((num_features,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fingerprint, array)
        rows.append(array)
    return np.vstack(rows)


def _rdkit_descriptor_vector(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return np.zeros((20,), dtype=np.float32)
    values = [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.RingCount(mol),
        Lipinski.FractionCSP3(mol),
        Descriptors.HeavyAtomCount(mol),
        Descriptors.NumValenceElectrons(mol),
        Descriptors.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcNumAliphaticRings(mol),
        rdMolDescriptors.CalcNumSaturatedRings(mol),
        rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumHBD(mol),
        rdMolDescriptors.CalcLabuteASA(mol),
        rdMolDescriptors.CalcChi0v(mol),
        rdMolDescriptors.CalcChi1v(mol),
        Descriptors.BalabanJ(mol),
        Descriptors.BertzCT(mol),
    ]
    array = np.asarray(values, dtype=np.float32)
    array[~np.isfinite(array)] = 0.0
    return array


def _rdkit_descriptor_features(smiles_values: Iterable[str]) -> np.ndarray:
    rows = [_rdkit_descriptor_vector(smiles) for smiles in smiles_values]
    return np.vstack(rows).astype(np.float32)


def build_feature_frame(smiles_values: Iterable[str], feature_method: str, num_features: int, ecfp_radius: int = 2) -> pd.DataFrame:
    if feature_method == "hashed_smiles":
        dense = _hashed_smiles_features(smiles_values, num_features=num_features)
    elif feature_method == "ecfp":
        dense = _ecfp_features(smiles_values, num_features=num_features, ecfp_radius=ecfp_radius)
    elif feature_method == "rdkit_descriptors":
        dense = _rdkit_descriptor_features(smiles_values)
    else:
        raise ValueError("Unsupported feature_method %s" % feature_method)

    feature_columns = ["feature_%04d" % index for index in range(dense.shape[1])]
    return pd.DataFrame(dense, columns=feature_columns)

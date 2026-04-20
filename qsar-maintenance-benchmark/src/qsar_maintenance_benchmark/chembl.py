"""ChEMBL download and extraction helpers for the temporal maintenance benchmark."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


def load_endpoint_spec(spec_path: Path) -> dict:
    return json.loads(spec_path.read_text(encoding="utf-8"))


def extract_endpoint_measurements(sqlite_path: Path, endpoint_spec: dict, global_filters: dict) -> pd.DataFrame:
    accessions = list(endpoint_spec["target_accessions"])
    placeholders = ",".join(["?"] * len(accessions))
    standard_types = list(global_filters["standard_types"])
    unit_values = list(global_filters["standard_units"])
    type_placeholders = ",".join(["?"] * len(standard_types))
    unit_placeholders = ",".join(["?"] * len(unit_values))

    query = """
    SELECT
        md.chembl_id AS molecule_chembl_id,
        cs.canonical_smiles AS canonical_smiles,
        act.standard_type AS standard_type,
        act.standard_relation AS standard_relation,
        act.standard_value AS standard_value,
        act.standard_units AS standard_units,
        act.pchembl_value AS pchembl_value,
        act.activity_comment AS activity_comment,
        d.chembl_id AS document_chembl_id,
        d.year AS publication_year,
        ass.chembl_id AS assay_chembl_id,
        ass.description AS assay_description,
        ass.assay_type AS assay_type,
        ass.confidence_score AS confidence_score,
        td.chembl_id AS target_chembl_id,
        td.pref_name AS target_pref_name,
        cs.canonical_smiles AS smiles,
        cseq.accession AS target_accession
    FROM activities act
    JOIN assays ass ON act.assay_id = ass.assay_id
    JOIN target_dictionary td ON ass.tid = td.tid
    JOIN target_components tc ON td.tid = tc.tid
    JOIN component_sequences cseq ON tc.component_id = cseq.component_id
    JOIN docs d ON ass.doc_id = d.doc_id
    JOIN molecule_dictionary md ON act.molregno = md.molregno
    LEFT JOIN compound_structures cs ON md.molregno = cs.molregno
    WHERE cseq.accession IN (""" + placeholders + """)
      AND td.target_type = ?
      AND ass.confidence_score >= ?
      AND act.standard_relation = ?
      AND act.standard_units IN (""" + unit_placeholders + """)
      AND act.standard_type IN (""" + type_placeholders + """)
      AND act.standard_value IS NOT NULL
      AND d.year IS NOT NULL
      AND cs.canonical_smiles IS NOT NULL
    """

    parameters: List[object] = []
    parameters.extend(accessions)
    parameters.append(global_filters["target_type"])
    parameters.append(int(global_filters["minimum_confidence_score"]))
    parameters.append(global_filters["standard_relation"])
    parameters.extend(unit_values)
    parameters.extend(standard_types)

    with sqlite3.connect(str(sqlite_path)) as connection:
        frame = pd.read_sql_query(query, connection, params=parameters)

    frame["endpoint_id"] = str(endpoint_spec["endpoint_id"])
    frame["target_pref_name_hint"] = str(endpoint_spec.get("target_pref_name_hint", ""))
    return frame


def clean_endpoint_measurements(frame: pd.DataFrame, global_filters: dict) -> tuple[pd.DataFrame, dict]:
    cleaned = frame.copy()
    cleaned["publication_year"] = pd.to_numeric(cleaned["publication_year"], errors="coerce")
    cleaned["standard_value"] = pd.to_numeric(cleaned["standard_value"], errors="coerce")
    cleaned["pchembl_value"] = pd.to_numeric(cleaned["pchembl_value"], errors="coerce")
    cleaned = cleaned.dropna(subset=["canonical_smiles", "publication_year", "standard_value"]).copy()
    cleaned = cleaned[cleaned["standard_value"] > 0].copy()
    cleaned["publication_year"] = cleaned["publication_year"].astype(int)

    active_threshold = float(global_filters["active_threshold_nM"])
    inactive_threshold = float(global_filters["inactive_threshold_nM"])
    cleaned["label"] = np.where(
        cleaned["standard_value"] <= active_threshold,
        1,
        np.where(cleaned["standard_value"] >= inactive_threshold, 0, np.nan),
    )
    cleaned = cleaned.dropna(subset=["label"]).copy()
    cleaned["label"] = cleaned["label"].astype(int)

    grouped_records = []
    conflict_rows = 0
    for _, group in cleaned.groupby(["endpoint_id", "canonical_smiles", "publication_year"], sort=True):
        labels = group["label"].astype(int)
        label_mean = float(labels.mean())
        if np.isclose(label_mean, 0.5):
            conflict_rows += int(len(group))
            continue
        grouped_records.append(
            {
                "sample_id": "%s_%s_%d" % (group["endpoint_id"].iloc[0], group["molecule_chembl_id"].iloc[0], int(group["publication_year"].iloc[0])),
                "endpoint": str(group["endpoint_id"].iloc[0]),
                "molecule_chembl_id": str(group["molecule_chembl_id"].iloc[0]),
                "canonical_smiles": str(group["canonical_smiles"].iloc[0]),
                "label": int(label_mean >= 0.5),
                "publication_year": int(group["publication_year"].iloc[0]),
                "num_measurements": int(len(group)),
                "median_standard_value_nM": float(group["standard_value"].median()),
                "median_pchembl_value": float(group["pchembl_value"].median()) if group["pchembl_value"].notna().any() else np.nan,
                "target_chembl_id": str(group["target_chembl_id"].iloc[0]),
                "target_pref_name": str(group["target_pref_name"].iloc[0]),
                "target_accession": str(group["target_accession"].iloc[0]),
                "assay_chembl_id_example": str(group["assay_chembl_id"].iloc[0]),
                "document_chembl_id_example": str(group["document_chembl_id"].iloc[0]),
            }
        )

    deduplicated = pd.DataFrame.from_records(grouped_records)
    deduplicated = deduplicated.sort_values(["publication_year", "sample_id"]).reset_index(drop=True)

    summary = {
        "endpoint_id": str(cleaned["endpoint_id"].iloc[0]) if not cleaned.empty else "",
        "raw_rows": int(len(frame)),
        "rows_after_numeric_filters": int(len(cleaned)),
        "rows_dropped_due_to_tie_conflicts": int(conflict_rows),
        "rows_after_deduplication": int(len(deduplicated)),
        "positive_fraction": float(deduplicated["label"].mean()) if not deduplicated.empty else float("nan"),
        "year_min": int(deduplicated["publication_year"].min()) if not deduplicated.empty else None,
        "year_max": int(deduplicated["publication_year"].max()) if not deduplicated.empty else None,
        "unique_scaffolds_not_computed_yet": None,
    }
    return deduplicated, summary


def extract_and_clean_all_endpoints(sqlite_path: Path, spec: dict) -> tuple[List[pd.DataFrame], pd.DataFrame]:
    cleaned_frames: List[pd.DataFrame] = []
    manifest_records = []
    for endpoint_spec in spec["endpoints"]:
        raw_frame = extract_endpoint_measurements(sqlite_path, endpoint_spec=endpoint_spec, global_filters=spec["global_filters"])
        cleaned_frame, summary = clean_endpoint_measurements(raw_frame, global_filters=spec["global_filters"])
        cleaned_frames.append(cleaned_frame)
        manifest_records.append(summary)
    return cleaned_frames, pd.DataFrame.from_records(manifest_records)

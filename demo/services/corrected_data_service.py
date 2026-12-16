"""
Module 6 Service Layer: Corrected Module 1-5 Artifact Loaders & PCA Utilities.

Provides cached, memory-safe access to:
- Module 1: data/module1_corrected/ (manifest, scalers, quality report, patient-scoped splits)
- Module 2: data/module2_corrected/ (mapping audit, ontology stats, RDF sample triples)
- Module 3: data/module3_corrected/ (graph manifest, stats, per-patient NetworkX .pkl & lazy PyG)
- Module 4: data/module4_corrected/ (untrained GCN init embeddings & PCA projection helpers)
- Module 5: data/module5_corrected/ (6-model metrics, ablation, unseen-patient, histories, residuals)
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch_geometric.data import Data

from module2.graph.nx_knowledge_graph import CorrectedPyGConverter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve_path(rel_path: str, base_dir: Optional[str] = None) -> str:
    root = base_dir or BASE_DIR
    return rel_path if os.path.isabs(rel_path) else os.path.join(root, rel_path)


def _read_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _read_text(path: str, max_chars: Optional[int] = None) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read(max_chars) if max_chars else f.read()
        return text
    except Exception:
        return ""


# ==============================================================================
# MODULE 1: CORRECTED PREPROCESSING & CAUSAL FEATURES
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_module1_feature_manifest(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module1_corrected/reports/feature_manifest.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module1_scaler_params(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module1_corrected/scalers/scaler_params.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module1_quality_report(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module1_corrected/reports/quality_report.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module1_validation_report_md(base_dir: Optional[str] = None) -> str:
    return _read_text(resolve_path("data/reports/module1_validation_report.md", base_dir))


@st.cache_data(show_spinner=False)
def get_module1_patient_ids(split: str = "test", base_dir: Optional[str] = None) -> List[str]:
    manifest = load_module3_graph_manifest(split=split, base_dir=base_dir)
    if not manifest.empty and "patient_id" in manifest.columns:
        pids = sorted(manifest["patient_id"].astype(str).unique().tolist())
        return pids
    return ["540", "544", "552", "559", "563", "567", "570", "575", "584", "588", "591", "596"]


@st.cache_data(show_spinner=False)
def load_module1_canonical_patient(
    split: str,
    patient_id: str,
    max_rows: Optional[int] = None,
    base_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Memory-safe patient-filtered reader for corrected canonical CSVs."""
    if split not in {"train", "val", "test"}:
        return pd.DataFrame()
    path = resolve_path(f"data/module1_corrected/processed/canonical_{split}.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()

    pid_str = str(patient_id).strip()
    chunks: List[pd.DataFrame] = []
    try:
        for chunk in pd.read_csv(path, chunksize=25000, low_memory=False):
            sub = chunk[chunk["patient_id"].astype(str) == pid_str]
            if not sub.empty:
                chunks.append(sub)
    except Exception:
        return pd.DataFrame()

    if not chunks:
        return pd.DataFrame()

    df = pd.concat(chunks, ignore_index=True)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)
    if max_rows is not None and len(df) > int(max_rows):
        df = df.iloc[: int(max_rows)].copy()
    return df


# ==============================================================================
# MODULE 2: OWL 2 ONTOLOGY & RDFLIB POPULATION
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_module2_mapping_audit(base_dir: Optional[str] = None) -> pd.DataFrame:
    path = resolve_path("data/module2_corrected/mapping_audit.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_module2_rdf_stats(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module2_corrected/rdf_population_stats.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module2_validation_report_md(base_dir: Optional[str] = None) -> str:
    md = _read_text(resolve_path("data/reports/module2_validation_report.md", base_dir))
    if not md:
        md = _read_text(resolve_path("data/module2_corrected/ontology_validation_report.md", base_dir))
    return md


@st.cache_data(show_spinner=False)
def load_module2_patient_ttl_preview(
    patient_id: str,
    max_lines: int = 120,
    sample_window_only: bool = False,
    base_dir: Optional[str] = None,
) -> str:
    if sample_window_only:
        path = resolve_path("data/module2_corrected/rdf/sample_patient_559_window.ttl", base_dir)
    else:
        path = resolve_path(f"data/module2_corrected/rdf/patient_{str(patient_id).strip()}_test.ttl", base_dir)
    if not os.path.exists(path):
        return ""
    lines: List[str] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                lines.append(line.rstrip("\n"))
        return "\n".join(lines)
    except Exception:
        return ""


# ==============================================================================
# MODULE 3: NETWORKX KNOWLEDGE GRAPHS & PYTORCH GEOMETRIC CONVERSION
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_module3_generation_stats(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module3_corrected/reports/module3_generation_stats.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module3_validation_summary(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module3_corrected/validation/validation_summary.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module3_graph_manifest(
    split: Optional[str] = None,
    patient_id: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> pd.DataFrame:
    path = resolve_path("data/module3_corrected/manifests/graph_manifest.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"patient_id": str})
    if split is not None:
        df = df[df["split_label"].astype(str) == str(split)]
    if patient_id is not None:
        df = df[df["patient_id"].astype(str) == str(patient_id)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_module3_patient_nx_graphs(
    split: str,
    patient_id: str,
    base_dir: Optional[str] = None,
) -> List[nx.DiGraph]:
    """Loads per-patient NetworkX archive (~100-540 KB) for instant interactive inspection."""
    if split not in {"train", "val", "test"}:
        return []
    path = resolve_path(f"data/module3_corrected/networkx/{split}_patient_{str(patient_id).strip()}_nx.pkl", base_dir)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "rb") as f:
            graphs = pickle.load(f)
        return list(graphs) if isinstance(graphs, list) else []
    except Exception:
        return []


def get_module3_window_nx_and_pyg(
    split: str,
    patient_id: str,
    graph_idx: Optional[int] = None,
    graph_id: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> Tuple[Optional[nx.DiGraph], Optional[Data]]:
    """
    Retrieves the NetworkX DiGraph and converts it on demand to a Module-3/4/5 compatible
    PyTorch Geometric Data object without loading 798 MB train.pt into memory.
    """
    graphs = load_module3_patient_nx_graphs(split=split, patient_id=patient_id, base_dir=base_dir)
    if not graphs:
        return None, None

    selected: Optional[nx.DiGraph] = None
    if graph_id is not None:
        for g in graphs:
            if str(g.graph.get("window_id", "")) == str(graph_id):
                selected = g
                break
    elif graph_idx is not None and 0 <= int(graph_idx) < len(graphs):
        selected = graphs[int(graph_idx)]

    if selected is None:
        return None, None

    pyg_data = CorrectedPyGConverter.to_pyg_data(selected)
    return selected, pyg_data


# ==============================================================================
# MODULE 4: GCN ENCODER & UNTRAINED VS LEARNED EMBEDDINGS
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_module4_generation_stats(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module4_corrected/reports/module4_generation_stats.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module4_embedding_manifest(
    split: Optional[str] = None,
    patient_id: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> pd.DataFrame:
    path = resolve_path("data/module4_corrected/manifests/embedding_manifest.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"patient_id": str})
    if split is not None:
        df = df[df["split_label"].astype(str) == str(split)]
    if patient_id is not None:
        df = df[df["patient_id"].astype(str) == str(patient_id)]
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_module4_embeddings_payload(split: str = "test", base_dir: Optional[str] = None) -> Dict[str, Any]:
    if split not in {"train", "val", "test"}:
        return {}
    path = resolve_path(f"data/module4_corrected/embeddings/{split}_embeddings.pt", base_dir)
    if not os.path.exists(path):
        return {}
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def compute_embedding_pca_2d(
    embeddings: np.ndarray,
    max_points: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic NumPy SVD PCA projection from [N, 64] -> [M, 2].
    Returns (coords_2d [M, 2], explained_variance_ratio [2], sampled_indices [M]).
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        idx = np.arange(arr.shape[0])
        return np.zeros((arr.shape[0], 2), dtype=np.float64), np.array([0.0, 0.0]), idx

    n = arr.shape[0]
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
        sub = arr[idx]
    else:
        idx = np.arange(n)
        sub = arr

    centered = sub - np.mean(sub, axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    var = (s ** 2) / max(len(sub) - 1, 1)
    total_var = float(np.sum(var))
    ratio = (var[:2] / total_var) if total_var > 0 else np.array([0.0, 0.0])
    return coords, ratio, idx


# ==============================================================================
# MODULE 5: BENCHMARKS, ABLATION, UNSEEN PATIENTS, HISTORIES & PREDICTIONS
# ==============================================================================


@st.cache_data(show_spinner=False)
def load_module5_comparison_table(base_dir: Optional[str] = None) -> pd.DataFrame:
    path = resolve_path("data/module5_corrected/results/model_comparison_table.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_module5_execution_summary(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module5_corrected/reports/module5_execution_summary.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_ablation(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module5_corrected/results/weighted_vs_unweighted_ablation.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_unseen_experiment(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module5_corrected/results/unseen_patient_experiment.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_training_history(model_key: str, base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path(f"data/module5_corrected/training_history/{model_key}_history.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_test_metrics(model_key: str, base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path(f"data/module5_corrected/results/{model_key}_test_metrics.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_test_predictions(
    model_key: str,
    patient_id: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> pd.DataFrame:
    path = resolve_path(f"data/module5_corrected/results/{model_key}_test_predictions.csv", base_dir)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"patient_id": str})
    if patient_id is not None:
        df = df[df["patient_id"].astype(str) == str(patient_id)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_module5_leakage_audit(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module5_corrected/validation/leakage_and_stability_audit.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_checkpoint_compatibility(base_dir: Optional[str] = None) -> Dict[str, Any]:
    return _read_json(resolve_path("data/module6_corrected/checkpoint_compatibility.json", base_dir))


@st.cache_data(show_spinner=False)
def load_module5_validation_report_md(base_dir: Optional[str] = None) -> str:
    return _read_text(resolve_path("data/reports/module5_validation_report.md", base_dir))

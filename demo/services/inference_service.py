"""
Module 6 Leakage-Safe Model Loading & Inference Service.

Loads actual verified Module 5 checkpoints from `data/module5_corrected/checkpoints/`
using their paired `data/module5_corrected/models/*_config.json` files, enforces zero
target leakage and causal tensor integrity before inference, and isolates ground-truth
`y` strictly for retrospective post-prediction comparison.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import torch
from torch_geometric.data import Batch, Data

from module2.ontology.schema_types import NodeType
from module3.models.fusion_models import (
    GraphTemporalFusionModel,
    Module5ModelConfig,
    build_module5_model,
)
from module3.pipeline.module5_pipeline import Module5Pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PRIMARY_MODEL_KEYS: List[str] = [
    "lstm",
    "gru",
    "bilstm",
    "gcn_lstm",
    "gcn_gru",
    "gcn_bilstm",
]

ALL_MODEL_KEYS: List[str] = PRIMARY_MODEL_KEYS + [
    "gru_unweighted",
    "gcn_gru_unweighted",
    "gcn_gru_unseen_p591_p596",
]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "lstm": "B1: LSTM (Baseline)",
    "gru": "B2: GRU (Baseline)",
    "bilstm": "B3: BiLSTM (Baseline)",
    "gcn_lstm": "P1: GCN + LSTM (Graph-Temporal)",
    "gcn_gru": "P2: GCN + GRU (Graph-Temporal)",
    "gcn_bilstm": "P3: GCN + BiLSTM (Graph-Temporal)",
    "gru_unweighted": "Ablation: GRU (Unweighted Loss)",
    "gcn_gru_unweighted": "Ablation: GCN + GRU (Unweighted Loss)",
    "gcn_gru_unseen_p591_p596": "Unseen-Patient: GCN + GRU (Held-Out 591 & 596)",
}

ACADEMIC_RESEARCH_DISCLAIMER: str = (
    "This application is developed for academic research and retrospective insulin bolus "
    "dosage prediction. Predictions are experimental model outputs and must not be used for "
    "clinical treatment decisions or insulin dosing."
)


class InferenceValidationError(ValueError):
    """Raised when graph inputs fail schema, finiteness, or zero-leakage validation."""


def _resolve(rel_path: str, base_dir: Optional[str] = None) -> str:
    root = base_dir or BASE_DIR
    return rel_path if os.path.isabs(rel_path) else os.path.join(root, rel_path)


def load_model_config_json(model_key: str, base_dir: Optional[str] = None) -> Dict[str, Any]:
    if model_key not in ALL_MODEL_KEYS:
        raise FileNotFoundError(f"Unknown Module 5 model key: '{model_key}'. Valid keys: {ALL_MODEL_KEYS}")
    cfg_path = _resolve(f"data/module5_corrected/models/{model_key}_config.json", base_dir)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Model configuration file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_trained_model(
    model_key: str,
    base_dir: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    Loads a Module 5 trained checkpoint paired with its verified config JSON.
    Caches loaded model per `model_key` + `base_dir`.
    """
    cfg_payload = load_model_config_json(model_key=model_key, base_dir=base_dir)
    raw_mc = cfg_payload.get("model_config", cfg_payload)
    valid_fields = set(Module5ModelConfig.__dataclass_fields__.keys())
    mc = Module5ModelConfig(**{k: v for k, v in raw_mc.items() if k in valid_fields})

    ckpt_path = _resolve(f"data/module5_corrected/checkpoints/{model_key}_best.pt", base_dir)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

    model = build_module5_model(mc)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model, cfg_payload


def validate_pyg_input_for_inference(
    pyg_data: Data,
    expected_node_dim: int = 15,
) -> None:
    """
    Strictly validates PyG graph tensors before model forward pass:
    1. Non-null `x` with expected 15-d node feature dimension and finite entries.
    2. Valid `edge_index` bounds within `[0, num_nodes)`.
    3. Zero current-bolus target leakage (`BOLUS_INSULIN` nodes at `delta_tau == 0.0` rejected).
    """
    if pyg_data is None:
        raise InferenceValidationError("Input PyG graph object is None.")
    if not hasattr(pyg_data, "x") or pyg_data.x is None or pyg_data.x.ndim != 2:
        raise InferenceValidationError("PyG input must define 2D node feature matrix `x`.")
    if pyg_data.num_nodes == 0:
        raise InferenceValidationError("PyG graph has 0 nodes.")
    if int(pyg_data.x.shape[1]) != int(expected_node_dim):
        raise InferenceValidationError(
            f"Expected {expected_node_dim}-dimensional node features, got {int(pyg_data.x.shape[1])}."
        )
    if not torch.isfinite(pyg_data.x).all():
        raise InferenceValidationError("PyG node feature tensor `x` contains NaN or Inf values.")

    if hasattr(pyg_data, "edge_index") and pyg_data.edge_index is not None and pyg_data.edge_index.numel() > 0:
        ei = pyg_data.edge_index
        if ei.ndim != 2 or ei.shape[0] != 2:
            raise InferenceValidationError(f"Invalid `edge_index` shape: {tuple(ei.shape)}.")
        if int(ei.min().item()) < 0 or int(ei.max().item()) >= int(pyg_data.num_nodes):
            raise InferenceValidationError("`edge_index` contains out-of-bounds node index.")

    # Explicit check so RuntimeError from assert_batch_zero_leakage converts to clean ValidationError
    if hasattr(pyg_data, "node_types") and pyg_data.node_types is not None:
        delta_tau = pyg_data.x[:, 1]
        at_pred = torch.isclose(delta_tau, torch.tensor(0.0, device=delta_tau.device), atol=1e-4)
        is_bolus = pyg_data.node_types == int(NodeType.BOLUS_INSULIN)
        if bool((at_pred & is_bolus).any().item()):
            raise InferenceValidationError(
                "TARGET LEAKAGE DETECTED: Found BolusInsulinAdministration node at prediction instant (delta_tau = 0.0)."
            )
    Module5Pipeline.assert_batch_zero_leakage(pyg_data)


def extract_historical_boluses_from_pyg(pyg_data: Data) -> List[Dict[str, float]]:
    """Extracts strictly historical (delta_tau < 0) bolus nodes from PyG graph for transparency."""
    if not hasattr(pyg_data, "node_types") or pyg_data.node_types is None or pyg_data.x is None:
        return []
    out: List[Dict[str, float]] = []
    nt_np = pyg_data.node_types.detach().cpu().numpy()
    x_np = pyg_data.x.detach().cpu().numpy()
    for i in range(pyg_data.num_nodes):
        if int(nt_np[i]) == int(NodeType.BOLUS_INSULIN) and float(x_np[i, 1]) < -1e-4:
            out.append({
                "node_idx": float(i),
                "scaled_dose": float(x_np[i, 0]),
                "delta_tau": float(x_np[i, 1]),
            })
    return out


def run_leakage_safe_inference(
    model_key: str,
    pyg_data: Data,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes leakage-safe deterministic forward inference using an actual Module 5 checkpoint.

    Ground truth `pyg_data.y` is stripped from the cloned input batch before forward execution
    and extracted solely for post-hoc retrospective comparison.
    """
    model, cfg_payload = load_trained_model(model_key=model_key, base_dir=base_dir)
    expected_dim = int(cfg_payload.get("model_config", {}).get("node_in_channels", 15))

    validate_pyg_input_for_inference(pyg_data, expected_node_dim=expected_dim)

    # Strip ground-truth target before model input assembly so y cannot ever influence inference
    sanitized = pyg_data.clone()
    sanitized.y = torch.zeros((1,), dtype=torch.float32)

    batch = Batch.from_data_list([sanitized])
    model.eval()
    intermediates: Dict[str, Any] = {}
    graph_emb: Optional[np.ndarray] = None

    with torch.no_grad():
        if isinstance(model, GraphTemporalFusionModel):
            out = model.forward_with_intermediates(batch)
            pred_val = float(out["y_pred"].view(-1)[0].item())
            graph_emb = out["graph_embedding"].squeeze(0).detach().cpu().numpy()
            intermediates = {k: list(v.shape) for k, v in out.items() if hasattr(v, "shape")}
            gcn_regime = "trained_end_to_end_module5"
        else:
            pred = model(batch)
            pred_val = float(pred.view(-1)[0].item())
            gcn_regime = "baseline_temporal_no_gcn"

    actual_bolus: Optional[float] = None
    abs_error: Optional[float] = None
    if hasattr(pyg_data, "y") and pyg_data.y is not None and pyg_data.y.numel() > 0:
        actual_bolus = float(pyg_data.y.view(-1)[0].item())
        abs_error = abs(pred_val - actual_bolus)

    return {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "predicted_bolus_U": max(0.0, pred_val),
        "raw_output_U": pred_val,
        "actual_bolus_U": actual_bolus,
        "abs_error_U": abs_error,
        "units": "U",
        "gcn_regime": gcn_regime,
        "parameters": int(cfg_payload.get("parameters", sum(p.numel() for p in model.parameters()))),
        "model_config": cfg_payload.get("model_config", {}),
        "intermediate_shapes": intermediates,
        "graph_embedding": graph_emb,
        "target_isolated": True,
        "historical_input_only": True,
        "future_info_used": False,
        "patient_id": str(getattr(pyg_data, "patient_id", "")),
        "prediction_time": str(getattr(pyg_data, "prediction_time", getattr(pyg_data, "timestamp", ""))),
        "window_id": str(getattr(pyg_data, "window_id", "")),
        "num_nodes": int(pyg_data.num_nodes),
        "num_edges": int(pyg_data.edge_index.shape[1]) if hasattr(pyg_data, "edge_index") else 0,
    }

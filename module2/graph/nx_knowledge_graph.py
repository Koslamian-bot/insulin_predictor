"""
Module 3: Corrected NetworkX Clinical Knowledge Graph Builder, PyG Converter & Validator.

Consumes corrected Module 1 tabular splits (`data/module1_corrected/`) and ontology
definitions (`diabetes_insulin_ontology.owl`, `module2/ontology/schema_types.py`) to:
1. Slice strictly chronological, zero-leakage 120-minute windows without target-conditioned
   selection bias.
2. Construct directed NetworkX knowledge graphs (`nx.DiGraph`) with deterministic node IDs,
   real physical values + clinical units, train-fitted standardized values, explicit event
   flags/missingness masks, strict historical bolus isolation (`k < pred_idx`), and
   clinically grounded directed edges (avoiding spurious sensor co-occurrence links).
3. Convert NetworkX graphs into Module 4-compatible PyTorch Geometric `Data` objects
   (`x` shape `[N, 15]`, `edge_index`, `edge_attr`, `node_types`, separate target `y`).
4. Validate graph topology, temporal causality, patient isolation, zero-leakage,
   non-fabrication of missing sensors, and tensor integrity.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from module2.graph.window_slicer import TimeWindowSlice
from module2.ontology.schema_types import (
    EDGE_TYPE_TO_OWL_PROPERTY,
    EdgeType,
    NODE_TYPE_TO_OWL_CLASS,
    NodeType,
    TOTAL_NODE_TYPES,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. Corrected Chronological Window Slicer
# ==============================================================================
class CorrectedWindowSlicer:
    """
    Fast, causal sliding-window extractor for corrected Module 1 DataFrames.

    Enforces:
    - Strict patient grouping (zero cross-patient windows)
    - Strict 5-minute grid continuity (rejects windows spanning internal timestamp gaps)
    - Max consecutive CGM missingness limit (`cgm_missing_mask`)
    - Unbiased timestamp-stride sampling by default (`include_all_bolus=False`)
    """

    def __init__(
        self,
        window_minutes: int = 120,
        step_minutes: int = 5,
        stride_minutes: int = 15,
        max_cgm_missing_steps: int = 6,
        include_all_bolus: bool = False,
    ):
        self.window_minutes = int(window_minutes)
        self.step_minutes = int(step_minutes)
        self.stride_minutes = int(stride_minutes)
        self.window_steps = self.window_minutes // self.step_minutes
        self.stride_steps = max(1, self.stride_minutes // self.step_minutes)
        self.max_cgm_missing_steps = int(max_cgm_missing_steps)
        self.include_all_bolus = bool(include_all_bolus)
        self.expected_span_seconds = (self.window_steps - 1) * self.step_minutes * 60

    def slice_dataframe(
        self,
        df: pd.DataFrame,
        drop_invalid_cgm: bool = True,
        patient_ids: Optional[Iterable[str]] = None,
        max_windows_per_patient: Optional[int] = None,
    ) -> Generator[TimeWindowSlice, None, None]:
        """Yield strictly validated TimeWindowSlice objects from a Module 1 DataFrame."""
        if df.empty:
            return

        work_df = df if pd.api.types.is_datetime64_any_dtype(df["timestamp"]) else df.copy()
        if not pd.api.types.is_datetime64_any_dtype(work_df["timestamp"]):
            work_df["timestamp"] = pd.to_datetime(work_df["timestamp"])

        filter_pids = {str(p) for p in patient_ids} if patient_ids is not None else None

        for pid, df_p in work_df.groupby("patient_id", sort=False):
            pid_str = str(pid)
            if filter_pids is not None and pid_str not in filter_pids:
                continue

            df_p = df_p.sort_values("timestamp").reset_index(drop=True)
            n_rows = len(df_p)
            if n_rows < self.window_steps:
                continue

            ts_arr = df_p["timestamp"].to_numpy()
            mask_arr = (
                df_p["cgm_missing_mask"].fillna(1).to_numpy(dtype=np.int64)
                if "cgm_missing_mask" in df_p.columns
                else np.zeros(n_rows, dtype=np.int64)
            )
            target_arr = (
                df_p["target_current_bolus_dose"].fillna(0.0).to_numpy(dtype=np.float64)
                if "target_current_bolus_dose" in df_p.columns
                else np.zeros(n_rows, dtype=np.float64)
            )
            split_arr = (
                df_p["split_label"].astype(str).to_numpy()
                if "split_label" in df_p.columns
                else np.array(["unknown"] * n_rows)
            )

            emitted = 0
            for end_idx in range(self.window_steps - 1, n_rows):
                is_stride_point = ((end_idx - (self.window_steps - 1)) % self.stride_steps == 0)
                target_dose = float(target_arr[end_idx])
                is_active_bolus = target_dose > 0.0

                if not is_stride_point and not (self.include_all_bolus and is_active_bolus):
                    continue

                start_idx = end_idx - self.window_steps + 1
                start_ts = pd.Timestamp(ts_arr[start_idx])
                pred_ts = pd.Timestamp(ts_arr[end_idx])

                # Enforce strict contiguous 5-min window span (zero internal time gaps)
                if int((pred_ts - start_ts).total_seconds()) != self.expected_span_seconds:
                    continue

                if drop_invalid_cgm:
                    win_m = mask_arr[start_idx : end_idx + 1]
                    consec_missing = 0
                    cur_c = 0
                    for v in win_m:
                        if v == 1:
                            cur_c += 1
                            if cur_c > consec_missing:
                                consec_missing = cur_c
                        else:
                            cur_c = 0
                    if consec_missing > self.max_cgm_missing_steps:
                        continue

                window_df = df_p.iloc[start_idx : end_idx + 1].copy()
                split_lbl = str(split_arr[end_idx])
                start_str = start_ts.strftime("%Y%m%d_%H%M")
                pred_str = pred_ts.strftime("%Y%m%d_%H%M")
                window_id = f"p{pid_str}_{start_str}_{pred_str}"

                yield TimeWindowSlice(
                    window_id=window_id,
                    patient_id=pid_str,
                    start_time=start_ts,
                    prediction_time=pred_ts,
                    data=window_df,
                    target_dose=max(0.0, target_dose),
                    split_label=split_lbl,
                )

                emitted += 1
                if max_windows_per_patient is not None and emitted >= max_windows_per_patient:
                    break

    def iter_window_specs(
        self,
        df_p: pd.DataFrame,
        drop_invalid_cgm: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        High-throughput window iterator for a single-patient DataFrame.
        Pre-converts patient rows to dicts and timestamp strings ONCE instead of copying
        per window slice.
        """
        if df_p.empty:
            return
        work = df_p.sort_values("timestamp").reset_index(drop=True)
        n_rows = len(work)
        if n_rows < self.window_steps:
            return

        if not pd.api.types.is_datetime64_any_dtype(work["timestamp"]):
            work["timestamp"] = pd.to_datetime(work["timestamp"])

        pid_str = str(work.iloc[0]["patient_id"])
        ts_series = work["timestamp"]
        ts_arr = ts_series.to_numpy()
        ts_str_list = ts_series.dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        ts_id_list = ts_series.dt.strftime("%Y%m%d_%H%M").tolist()

        mask_arr = (
            work["cgm_missing_mask"].fillna(1).to_numpy(dtype=np.int64)
            if "cgm_missing_mask" in work.columns
            else np.zeros(n_rows, dtype=np.int64)
        )
        target_arr = (
            work["target_current_bolus_dose"].fillna(0.0).to_numpy(dtype=np.float64)
            if "target_current_bolus_dose" in work.columns
            else np.zeros(n_rows, dtype=np.float64)
        )
        split_arr = (
            work["split_label"].astype(str).tolist()
            if "split_label" in work.columns
            else ["unknown"] * n_rows
        )
        sleep_arr = (
            (work["sleep_flag"].fillna(0) == 1).to_numpy(dtype=np.int64)
            if "sleep_flag" in work.columns
            else np.zeros(n_rows, dtype=np.int64)
        )
        ex_arr = (
            (work["exercise_flag"].fillna(0) == 1).to_numpy(dtype=np.int64)
            if "exercise_flag" in work.columns
            else np.zeros(n_rows, dtype=np.int64)
        )

        # Keep only columns read by graph builder for 4x faster row dict access
        needed_cols = {
            cfg["scaled_col"] for cfg in _DIRECT_MODALITY_CONFIGS
        } | {
            cfg["raw_col"] for cfg in _DIRECT_MODALITY_CONFIGS if cfg["raw_col"] is not None
        } | {
            cfg["avail_col"] for cfg in _DIRECT_MODALITY_CONFIGS if cfg["avail_col"] is not None
        } | {
            cfg["missing_col"] for cfg in _DIRECT_MODALITY_CONFIGS if cfg["missing_col"] is not None
        } | {
            cfg["presence_col"] for cfg in _DIRECT_MODALITY_CONFIGS if cfg["presence_col"] is not None
        } | {"target_has_bolus", "target_current_bolus_dose"}
        keep_cols = [c for c in work.columns if c in needed_cols]
        records = work[keep_cols].to_dict("records")

        for end_idx in range(self.window_steps - 1, n_rows):
            is_stride_point = ((end_idx - (self.window_steps - 1)) % self.stride_steps == 0)
            target_dose = float(target_arr[end_idx])
            if not is_stride_point and not (self.include_all_bolus and target_dose > 0.0):
                continue

            start_idx = end_idx - self.window_steps + 1
            start_ts = pd.Timestamp(ts_arr[start_idx])
            pred_ts = pd.Timestamp(ts_arr[end_idx])
            if int((pred_ts - start_ts).total_seconds()) != self.expected_span_seconds:
                continue

            if drop_invalid_cgm:
                win_m = mask_arr[start_idx : end_idx + 1]
                consec_missing = 0
                cur_c = 0
                for v in win_m:
                    if v == 1:
                        cur_c += 1
                        if cur_c > consec_missing:
                            consec_missing = cur_c
                    else:
                        cur_c = 0
                if consec_missing > self.max_cgm_missing_steps:
                    continue

            yield {
                "window_id": f"p{pid_str}_{ts_id_list[start_idx]}_{ts_id_list[end_idx]}",
                "patient_id": pid_str,
                "start_time_str": ts_str_list[start_idx],
                "prediction_time_str": ts_str_list[end_idx],
                "split_label": split_arr[end_idx],
                "target_dose": max(0.0, target_dose),
                "sleep_steps_count": int(sleep_arr[start_idx : end_idx + 1].sum()),
                "exercise_steps_count": int(ex_arr[start_idx : end_idx + 1].sum()),
                "records": records[start_idx : end_idx + 1],
                "ts_strs": ts_str_list[start_idx : end_idx + 1],
            }


# ==============================================================================
# 2. Corrected NetworkX Knowledge Graph Builder
# ==============================================================================
# Modality emission table matching 13 ontology-aligned NodeTypes (PyG dim=15 compatible)
_DIRECT_MODALITY_CONFIGS: List[Dict[str, Any]] = [
    {
        "canonical_feature": "cgm_glucose",
        "node_type": NodeType.GLUCOSE_OBSERVATION,
        "subtype": "CGM",
        "unit": "mg/dL",
        "raw_col": "cgm_glucose_raw",
        "scaled_col": "cgm_glucose",
        "avail_col": None,
        "missing_col": "cgm_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "fingerstick_glucose",
        "node_type": NodeType.GLUCOSE_OBSERVATION,
        "subtype": "Fingerstick",
        "unit": "mg/dL",
        "raw_col": None,
        "scaled_col": "fingerstick_glucose",
        "avail_col": None,
        "missing_col": None,
        "presence_col": None,
    },
    {
        "canonical_feature": "meal_carbs",
        "node_type": NodeType.MEAL_OBSERVATION,
        "subtype": "Meal",
        "unit": "g",
        "raw_col": "meal_carbs_raw",
        "scaled_col": "meal_carbs",
        "avail_col": None,
        "missing_col": None,
        "presence_col": "has_meal_event",
    },
    {
        "canonical_feature": "basal_rate",
        "node_type": NodeType.BASAL_INSULIN,
        "subtype": "ScheduledBasal",
        "unit": "U/hr",
        "raw_col": "basal_rate_raw",
        "scaled_col": "basal_rate",
        "avail_col": None,
        "missing_col": "basal_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "temp_basal_rate",
        "node_type": NodeType.TEMP_BASAL_INSULIN,
        "subtype": "TempBasal",
        "unit": "U/hr",
        "raw_col": "temp_basal_rate_raw",
        "scaled_col": "temp_basal_rate",
        "avail_col": None,
        "missing_col": None,
        "presence_col": "has_temp_basal_event",
    },
    # NOTE: historical_bolus_dose (NodeType.BOLUS_INSULIN) is handled separately
    # under strict causal enforcement k < pred_idx (target_has_bolus == 1).
    {
        "canonical_feature": "heart_rate",
        "node_type": NodeType.HEART_RATE_OBSERVATION,
        "subtype": "WearableHR",
        "unit": "BPM",
        "raw_col": None,
        "scaled_col": "heart_rate",
        "avail_col": "has_heart_rate",
        "missing_col": "heart_rate_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "skin_temperature",
        "node_type": NodeType.SKIN_TEMP_OBSERVATION,
        "subtype": "WearableSkinTemp",
        "unit": "degF",
        "raw_col": None,
        "scaled_col": "skin_temperature",
        "avail_col": "has_skin_temperature",
        "missing_col": "skin_temperature_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "air_temperature",
        "node_type": NodeType.AIR_TEMP_OBSERVATION,
        "subtype": "WearableAirTemp",
        "unit": "degF",
        "raw_col": None,
        "scaled_col": "air_temperature",
        "avail_col": "has_air_temperature",
        "missing_col": "air_temperature_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "gsr",
        "node_type": NodeType.GSR_OBSERVATION,
        "subtype": "WearableGSR",
        "unit": "Siemens",
        "raw_col": None,
        "scaled_col": "gsr",
        "avail_col": "has_gsr",
        "missing_col": "gsr_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "acceleration",
        "node_type": NodeType.ACCELERATION_OBSERVATION,
        "subtype": "WearableAccel",
        "unit": "g_accel",
        "raw_col": None,
        "scaled_col": "acceleration",
        "avail_col": "has_acceleration",
        "missing_col": "acceleration_missing_mask",
        "presence_col": None,
    },
    {
        "canonical_feature": "steps",
        "node_type": NodeType.STEP_OBSERVATION,
        "subtype": "WearableSteps",
        "unit": "steps",
        "raw_col": "steps_raw",
        "scaled_col": "steps",
        "avail_col": "has_steps",
        "missing_col": None,
        "presence_col": "has_steps_event",
    },
]


class CorrectedNetworkXGraphBuilder:
    """
    Constructs a directed, ontology-grounded NetworkX Knowledge Graph (`nx.DiGraph`)
    from a single 120-minute TimeWindowSlice.

    Key scientific guarantees:
    1. Event detection uses explicit binary presence flags (`has_meal_event`,
       `has_steps_event`, `has_temp_basal_event`, `has_<sensor>`) and missingness
       masks (`*_missing_mask`), NEVER `scaled_feature > 0`.
    2. Historical boluses come strictly from `k < pred_idx` (`t_obs < t_pred`), using
       physical doses from `target_current_bolus_dose` (where `target_has_bolus == 1`)
       and scaling via the train-only `bolus_dose` scaler in `scaler_params.json`.
    3. Current target bolus at `k == pred_idx` is NEVER emitted as any graph node.
    4. Directed edges obey ontology semantics (`hasTimeWindow`, `hasPatientObservation`,
       `hasObservation`, `occursInTimeWindow`, `temporallyPrecedes`) and clinically
       valid same-step glycaemic dependencies (never connecting ambient wearables
       like air temperature directly to glucose).
    """

    DEFAULT_SCALER_PATH = os.path.join("data", "module1_corrected", "scalers", "scaler_params.json")

    def __init__(self, scaler_params_path: Optional[str] = DEFAULT_SCALER_PATH):
        self.feature_dim = 1 + 1 + TOTAL_NODE_TYPES  # 1 (scaled value) + 1 (delta_tau) + 13 (one-hot) = 15
        self.scaler_stats: Dict[str, Tuple[float, float]] = {}

        if scaler_params_path and os.path.exists(scaler_params_path):
            with open(scaler_params_path, "r", encoding="utf-8") as f:
                sp = json.load(f)
            for feat, m_v, s_v in zip(sp.get("features", []), sp.get("means", []), sp.get("scales", [])):
                s_float = float(s_v) if float(s_v) != 0.0 else 1.0
                self.scaler_stats[feat] = (float(m_v), s_float)

    def _scale_raw_value(self, feat: str, raw_val: float) -> float:
        if feat in self.scaler_stats:
            mean_v, scale_v = self.scaler_stats[feat]
            return float((raw_val - mean_v) / scale_v)
        return float(raw_val)

    def _unscale_value(self, feat: str, scaled_val: float) -> float:
        if feat in self.scaler_stats:
            mean_v, scale_v = self.scaler_stats[feat]
            return float(scaled_val * scale_v + mean_v)
        return float(scaled_val)

    def _extract_feature_values(
        self, row: Dict[str, Any], cfg: Dict[str, Any]
    ) -> Optional[Tuple[float, float]]:
        """
        Return `(scaled_value, physical_value)` if observation is present and valid,
        otherwise `None` without fabricating missing values.
        """
        avail_col = cfg["avail_col"]
        if avail_col is not None and avail_col in row:
            v = row[avail_col]
            if v is None or pd.isna(v) or int(v) != 1:
                return None

        miss_col = cfg["missing_col"]
        if miss_col is not None and miss_col in row:
            v = row[miss_col]
            if v is None or pd.isna(v) or int(v) != 0:
                return None

        pres_col = cfg["presence_col"]
        if pres_col is not None:
            if pres_col not in row:
                return None
            v = row[pres_col]
            if v is None or pd.isna(v) or int(v) != 1:
                return None

        scaled_col = cfg["scaled_col"]
        raw_col = cfg["raw_col"]

        scaled_raw = row.get(scaled_col)
        raw_raw = row.get(raw_col) if raw_col is not None else None

        has_scaled = scaled_raw is not None and pd.notna(scaled_raw) and np.isfinite(float(scaled_raw))
        has_raw = raw_raw is not None and pd.notna(raw_raw) and np.isfinite(float(raw_raw))

        if not has_scaled and not has_raw:
            return None

        if has_scaled:
            scaled_val = float(scaled_raw)
            phys_val = float(raw_raw) if has_raw else self._unscale_value(scaled_col, scaled_val)
        else:
            phys_val = float(raw_raw)
            scaled_val = self._scale_raw_value(scaled_col, phys_val)

        if not (np.isfinite(scaled_val) and np.isfinite(phys_val)):
            return None
        return scaled_val, phys_val

    def _add_directed_edge(
        self,
        G: nx.DiGraph,
        src: str,
        dst: str,
        edge_type: EdgeType,
        clinical_rationale: str,
    ) -> None:
        G.add_edge(
            src,
            dst,
            edge_type=int(edge_type),
            edge_type_name=edge_type.name,
            ontology_property=EDGE_TYPE_TO_OWL_PROPERTY[edge_type],
            clinical_rationale=clinical_rationale,
        )

    def build_nx_graph(self, window_slice: TimeWindowSlice) -> nx.DiGraph:
        """Build a directed, ontology-grounded NetworkX Knowledge Graph for one window."""
        df = window_slice.data
        sleep_count = int((df["sleep_flag"].fillna(0) == 1).sum()) if "sleep_flag" in df.columns else 0
        exercise_count = int((df["exercise_flag"].fillna(0) == 1).sum()) if "exercise_flag" in df.columns else 0
        records = df.to_dict("records")
        ts_strs = [pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S") for r in records]
        return self.build_nx_graph_from_records(
            window_id=window_slice.window_id,
            patient_id=str(window_slice.patient_id),
            start_time_str=window_slice.start_time.strftime("%Y-%m-%d %H:%M:%S"),
            prediction_time_str=window_slice.prediction_time.strftime("%Y-%m-%d %H:%M:%S"),
            split_label=str(window_slice.split_label),
            target_dose=float(max(0.0, window_slice.target_dose)),
            sleep_steps_count=sleep_count,
            exercise_steps_count=exercise_count,
            records=records,
            ts_strs=ts_strs,
        )

    def build_nx_graph_from_records(
        self,
        window_id: str,
        patient_id: str,
        start_time_str: str,
        prediction_time_str: str,
        split_label: str,
        target_dose: float,
        sleep_steps_count: int,
        exercise_steps_count: int,
        records: List[Dict[str, Any]],
        ts_strs: List[str],
    ) -> nx.DiGraph:
        """Fast NetworkX graph construction directly from pre-extracted step record dicts."""
        n_steps = len(records)
        pred_idx = n_steps - 1
        wid = window_id
        pid = str(patient_id)
        pred_ts_str = prediction_time_str

        G = nx.DiGraph(
            window_id=wid,
            patient_id=pid,
            start_time=start_time_str,
            prediction_time=pred_ts_str,
            split_label=str(split_label),
            num_steps=int(n_steps),
            feature_dim=int(self.feature_dim),
            target_dose=float(max(0.0, target_dose)),
            has_active_target=bool(target_dose > 0.0),
            sleep_steps_count=int(sleep_steps_count),
            exercise_steps_count=int(exercise_steps_count),
        )

        # ------------------------------------------------------------------
        # 1. Deterministic Structural Anchor Nodes (Indices 0 & 1)
        # ------------------------------------------------------------------
        patient_nid = f"patient:{pid}"
        window_nid = f"window:{wid}"

        G.add_node(
            patient_nid,
            node_type=int(NodeType.PATIENT),
            node_type_name=NodeType.PATIENT.name,
            owl_class=NODE_TYPE_TO_OWL_CLASS[NodeType.PATIENT],
            canonical_feature="patient_id",
            subtype="PatientEntity",
            patient_id=pid,
            step=-1,
            timestamp=pred_ts_str,
            delta_tau=0.0,
            scaled_value=0.0,
            physical_value=None,
            unit="",
        )
        G.add_node(
            window_nid,
            node_type=int(NodeType.TIME_WINDOW),
            node_type_name=NodeType.TIME_WINDOW.name,
            owl_class=NODE_TYPE_TO_OWL_CLASS[NodeType.TIME_WINDOW],
            canonical_feature="window_id",
            subtype="TimeWindow120m",
            patient_id=pid,
            step=-1,
            timestamp=pred_ts_str,
            delta_tau=0.0,
            scaled_value=1.0,
            physical_value=float(n_steps * 5),
            unit="min",
        )
        self._add_directed_edge(
            G, patient_nid, window_nid, EdgeType.HAS_TIME_WINDOW,
            "Patient owns 120-minute retrospective TimeWindow",
        )

        # Stream trackers strictly separated by canonical_feature
        stream_nodes: Dict[str, List[str]] = {}
        # Step trackers for clinically grounded same-step dependencies
        step_obs_by_feat: Dict[int, Dict[str, str]] = {k: {} for k in range(n_steps)}
        historical_bolus_count = 0

        # ------------------------------------------------------------------
        # 2. Chronological Observation Nodes across k = 0 .. pred_idx
        # ------------------------------------------------------------------
        for k, row in enumerate(records):
            ts_val = ts_strs[k]
            delta_tau = float((k - pred_idx) / max(1, pred_idx))

            # A. Standard physiological, dietary, basal, and wearable modalities
            for cfg in _DIRECT_MODALITY_CONFIGS:
                extracted = self._extract_feature_values(row, cfg)
                if extracted is None:
                    continue
                scaled_val, phys_val = extracted
                feat = cfg["canonical_feature"]
                ntype = cfg["node_type"]
                nid = f"{wid}:k{k:02d}:{feat}"

                G.add_node(
                    nid,
                    node_type=int(ntype),
                    node_type_name=ntype.name,
                    owl_class=NODE_TYPE_TO_OWL_CLASS[ntype],
                    canonical_feature=feat,
                    subtype=cfg["subtype"],
                    patient_id=pid,
                    step=int(k),
                    timestamp=ts_val,
                    delta_tau=delta_tau,
                    scaled_value=scaled_val,
                    physical_value=phys_val,
                    unit=cfg["unit"],
                )
                self._add_directed_edge(
                    G, patient_nid, nid, EdgeType.HAS_PATIENT_OBSERVATION,
                    "Ontology link Patient -> Observation",
                )
                self._add_directed_edge(
                    G, window_nid, nid, EdgeType.HAS_OBSERVATION,
                    "Window contains clinical observation",
                )
                self._add_directed_edge(
                    G, nid, window_nid, EdgeType.OCCURS_IN_TIME_WINDOW,
                    "Observation context feeds enclosing TimeWindow anchor",
                )
                stream_nodes.setdefault(feat, []).append(nid)
                step_obs_by_feat[k][feat] = nid

            # B. Historical Bolus Insulin (STRICT ZERO-LEAKAGE: ONLY k < pred_idx)
            if k < pred_idx:
                has_b = row.get("target_has_bolus", 0)
                t_dose = row.get("target_current_bolus_dose", 0.0)
                if (
                    has_b is not None
                    and pd.notna(has_b)
                    and int(has_b) == 1
                    and t_dose is not None
                    and pd.notna(t_dose)
                    and float(t_dose) > 0.0
                ):
                    phys_bolus = float(t_dose)
                    scaled_bolus = self._scale_raw_value("bolus_dose", phys_bolus)
                    if np.isfinite(scaled_bolus) and np.isfinite(phys_bolus):
                        feat = "historical_bolus_dose"
                        nid = f"{wid}:k{k:02d}:{feat}"
                        G.add_node(
                            nid,
                            node_type=int(NodeType.BOLUS_INSULIN),
                            node_type_name=NodeType.BOLUS_INSULIN.name,
                            owl_class=NODE_TYPE_TO_OWL_CLASS[NodeType.BOLUS_INSULIN],
                            canonical_feature=feat,
                            subtype="HistoricalRapidBolus",
                            patient_id=pid,
                            step=int(k),
                            timestamp=ts_val,
                            delta_tau=delta_tau,
                            scaled_value=scaled_bolus,
                            physical_value=phys_bolus,
                            unit="U",
                        )
                        self._add_directed_edge(
                            G, patient_nid, nid, EdgeType.HAS_PATIENT_OBSERVATION,
                            "Ontology link Patient -> Historical Bolus",
                        )
                        self._add_directed_edge(
                            G, window_nid, nid, EdgeType.HAS_OBSERVATION,
                            "Window contains strictly historical bolus observation",
                        )
                        self._add_directed_edge(
                            G, nid, window_nid, EdgeType.OCCURS_IN_TIME_WINDOW,
                            "Historical bolus context feeds TimeWindow anchor",
                        )
                        stream_nodes.setdefault(feat, []).append(nid)
                        step_obs_by_feat[k][feat] = nid
                        historical_bolus_count += 1
            # Notice: At k == pred_idx (time t), current target bolus NEVER becomes a node.

        G.graph["historical_bolus_count"] = historical_bolus_count

        # ------------------------------------------------------------------
        # 3. Sparse Directed Chronological Edges: obs(t_i) -> obs(t_{i+1})
        # ------------------------------------------------------------------
        for feat, nids in stream_nodes.items():
            for i in range(len(nids) - 1):
                src_nid = nids[i]
                dst_nid = nids[i + 1]
                self._add_directed_edge(
                    G, src_nid, dst_nid, EdgeType.SEQUENTIAL_TEMPORAL,
                    f"Chronological progression within {feat} stream",
                )

        # ------------------------------------------------------------------
        # 4. Clinically Grounded Same-Step Dependencies (No spurious links)
        # ------------------------------------------------------------------
        for k in range(n_steps):
            feats_at_k = step_obs_by_feat[k]
            primary_glucose_nid = feats_at_k.get("cgm_glucose") or feats_at_k.get("fingerstick_glucose")

            # Fingerstick calibration / reference pairing with CGM
            if "fingerstick_glucose" in feats_at_k and "cgm_glucose" in feats_at_k:
                self._add_directed_edge(
                    G,
                    feats_at_k["fingerstick_glucose"],
                    feats_at_k["cgm_glucose"],
                    EdgeType.CONTEMPORANEOUS,
                    "Fingerstick reference paired with CGM reading",
                )

            # Temporary basal modifies scheduled basal delivery at step k
            if "temp_basal_rate" in feats_at_k and "basal_rate" in feats_at_k:
                self._add_directed_edge(
                    G,
                    feats_at_k["temp_basal_rate"],
                    feats_at_k["basal_rate"],
                    EdgeType.CONTEMPORANEOUS,
                    "Temporary basal rate override modifying scheduled basal infusion",
                )

            if primary_glucose_nid is not None:
                # Meal carbohydrates <-> concurrent glycaemic state
                if "meal_carbs" in feats_at_k:
                    self._add_directed_edge(
                        G,
                        feats_at_k["meal_carbs"],
                        primary_glucose_nid,
                        EdgeType.CONTEMPORANEOUS,
                        "Carbohydrate intake linked to concurrent glucose state",
                    )
                # Strictly historical bolus <-> glucose state at delivery step (k < pred_idx)
                if "historical_bolus_dose" in feats_at_k:
                    self._add_directed_edge(
                        G,
                        feats_at_k["historical_bolus_dose"],
                        primary_glucose_nid,
                        EdgeType.CONTEMPORANEOUS,
                        "Historical insulin bolus paired with concurrent glucose state",
                    )
                # Scheduled basal infusion <-> concurrent glycaemic state
                if "basal_rate" in feats_at_k:
                    self._add_directed_edge(
                        G,
                        feats_at_k["basal_rate"],
                        primary_glucose_nid,
                        EdgeType.CONTEMPORANEOUS,
                        "Continuous basal infusion paired with concurrent glucose state",
                    )

        return G


# ==============================================================================
# 3. Corrected PyTorch Geometric Converter
# ==============================================================================
class CorrectedPyGConverter:
    """
    Converts validated NetworkX `nx.DiGraph` objects into Module 4-compatible
    `torch_geometric.data.Data` objects (`x` shape `[N, 15]`).
    """

    FEATURE_DIM = 1 + 1 + TOTAL_NODE_TYPES  # 15

    @classmethod
    def to_pyg_data(cls, G: nx.DiGraph) -> Data:
        node_list = list(G.nodes())
        node_to_idx = {nid: idx for idx, nid in enumerate(node_list)}
        num_nodes = len(node_list)

        x_arr = np.zeros((num_nodes, cls.FEATURE_DIM), dtype=np.float32)
        node_types_arr = np.zeros((num_nodes,), dtype=np.int64)

        for i, nid in enumerate(node_list):
            attrs = G.nodes[nid]
            ntype_int = int(attrs["node_type"])
            scaled_val = float(attrs["scaled_value"])
            delta_tau = float(attrs["delta_tau"])

            x_arr[i, 0] = scaled_val
            x_arr[i, 1] = delta_tau
            x_arr[i, 2 + ntype_int] = 1.0
            node_types_arr[i] = ntype_int

        edges = list(G.edges(data=True))
        if edges:
            src_idx = [node_to_idx[u] for u, _, _ in edges]
            dst_idx = [node_to_idx[v] for _, v, _ in edges]
            edge_types = [int(edata["edge_type"]) for _, _, edata in edges]
            edge_index_tensor = torch.tensor([src_idx, dst_idx], dtype=torch.long)
            edge_attr_tensor = torch.tensor(edge_types, dtype=torch.long)
        else:
            edge_index_tensor = torch.zeros((2, 0), dtype=torch.long)
            edge_attr_tensor = torch.zeros((0,), dtype=torch.long)

        target_dose = float(G.graph.get("target_dose", 0.0))

        data = Data(
            x=torch.from_numpy(x_arr),
            edge_index=edge_index_tensor,
            edge_attr=edge_attr_tensor,
            y=torch.tensor([target_dose], dtype=torch.float32),
        )
        data.node_types = torch.from_numpy(node_types_arr)
        data.num_nodes = num_nodes
        data.window_id = str(G.graph.get("window_id", "unknown"))
        data.patient_id = str(G.graph.get("patient_id", "unknown"))
        data.timestamp = str(G.graph.get("prediction_time", "unknown"))
        data.split_label = str(G.graph.get("split_label", "unknown"))
        return data


# ==============================================================================
# 4. Scientific Integrity & Leakage Validator (NetworkX + PyG)
# ==============================================================================
class CorrectedGraphValidator:
    """
    Performs exhaustive structural, causal, leakage, and Module 4 compatibility audits
    on both a NetworkX `nx.DiGraph` and its converted PyTorch Geometric `Data` object.
    """

    def __init__(self, expected_feature_dim: int = 15, expected_num_steps: int = 24):
        self.expected_feature_dim = expected_feature_dim
        self.expected_num_steps = expected_num_steps

    def validate(self, G: nx.DiGraph, pyg_data: Optional[Data] = None) -> Tuple[bool, List[str]]:
        issues: List[str] = []

        if not isinstance(G, nx.DiGraph):
            return False, ["Graph must be a directed networkx.DiGraph."]

        node_list = list(G.nodes())
        num_nodes = len(node_list)
        if num_nodes < 2:
            issues.append("Graph lacks mandatory Patient and TimeWindow anchor nodes.")
            return False, issues

        # Anchor positions 0 & 1
        n0 = G.nodes[node_list[0]]
        n1 = G.nodes[node_list[1]]
        if int(n0.get("node_type", -1)) != int(NodeType.PATIENT):
            issues.append(f"Node 0 must be PATIENT, got {n0.get('node_type_name')}")
        if int(n1.get("node_type", -1)) != int(NodeType.TIME_WINDOW):
            issues.append(f"Node 1 must be TIME_WINDOW, got {n1.get('node_type_name')}")

        graph_pid = str(G.graph.get("patient_id", ""))
        num_steps = int(G.graph.get("num_steps", self.expected_num_steps))
        pred_step = num_steps - 1

        # Node checks: patient isolation, finite values, causal bolus isolation
        for nid in node_list:
            attrs = G.nodes[nid]
            if str(attrs.get("patient_id", "")) != graph_pid:
                issues.append(f"Patient isolation violation on node {nid}: {attrs.get('patient_id')} != {graph_pid}")

            scaled_val = attrs.get("scaled_value")
            if scaled_val is None or not np.isfinite(float(scaled_val)):
                issues.append(f"Non-finite scaled_value on node {nid}: {scaled_val}")

            delta_tau = attrs.get("delta_tau")
            if delta_tau is None or not np.isfinite(float(delta_tau)):
                issues.append(f"Non-finite delta_tau on node {nid}: {delta_tau}")

            ntype = int(attrs.get("node_type", -1))
            step = int(attrs.get("step", -1))
            if ntype == int(NodeType.BOLUS_INSULIN):
                if step >= pred_step or np.isclose(float(delta_tau), 0.0, atol=1e-4):
                    issues.append(
                        f"CRITICAL LEAKAGE: Bolus node {nid} at step={step}, delta_tau={delta_tau}!"
                    )
                phys = attrs.get("physical_value")
                if phys is None or not np.isfinite(float(phys)) or float(phys) <= 0.0:
                    issues.append(f"Historical bolus node {nid} has invalid physical dose: {phys}")

        # Directed temporal edge ordering audit
        for u, v, edata in G.edges(data=True):
            et = int(edata.get("edge_type", -1))
            if et == int(EdgeType.SEQUENTIAL_TEMPORAL):
                su = int(G.nodes[u].get("step", -1))
                sv = int(G.nodes[v].get("step", -1))
                if su < 0 or sv < 0 or su >= sv:
                    issues.append(f"Temporal ordering violation: {u} (step {su}) -> {v} (step {sv})")

        # Sparsity audit
        num_edges = G.number_of_edges()
        if num_nodes > 5:
            density = num_edges / max(1, num_nodes * (num_nodes - 1))
            if density > 0.40:
                issues.append(f"Graph density {density:.3f} exceeds 0.40 sparsity threshold.")

        # Target check
        target_val = G.graph.get("target_dose", 0.0)
        if not np.isfinite(float(target_val)) or float(target_val) < 0.0:
            issues.append(f"Invalid target_dose metadata: {target_val}")

        # PyG tensor audit
        if pyg_data is not None:
            if tuple(pyg_data.x.shape) != (num_nodes, self.expected_feature_dim):
                issues.append(f"PyG x shape {tuple(pyg_data.x.shape)} != ({num_nodes}, {self.expected_feature_dim})")
            if pyg_data.x.dtype != torch.float32:
                issues.append(f"PyG x dtype {pyg_data.x.dtype} != torch.float32")
            if not torch.isfinite(pyg_data.x).all():
                issues.append("PyG x contains NaN or Inf values.")

            if pyg_data.edge_index.shape[0] != 2 or pyg_data.edge_index.shape[1] != num_edges:
                issues.append(f"PyG edge_index shape mismatch: {tuple(pyg_data.edge_index.shape)}")
            if pyg_data.edge_index.dtype != torch.long:
                issues.append(f"PyG edge_index dtype {pyg_data.edge_index.dtype} != torch.long")
            if num_edges > 0:
                if int(pyg_data.edge_index.min()) < 0 or int(pyg_data.edge_index.max()) >= num_nodes:
                    issues.append("PyG edge_index contains out-of-bounds node index.")

            if pyg_data.edge_attr.shape != (num_edges,) or pyg_data.edge_attr.dtype != torch.long:
                issues.append("PyG edge_attr shape or dtype mismatch.")
            if pyg_data.node_types.shape != (num_nodes,) or pyg_data.node_types.dtype != torch.long:
                issues.append("PyG node_types shape or dtype mismatch.")
            if pyg_data.y.shape != (1,) or not torch.isfinite(pyg_data.y).all() or float(pyg_data.y.item()) < 0.0:
                issues.append(f"PyG target y invalid: {pyg_data.y}")

        return len(issues) == 0, issues

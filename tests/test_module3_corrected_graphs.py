"""
Comprehensive Test Suite for Phase 3 (Module 3):
Corrected NetworkX Knowledge Graph Construction & PyTorch Geometric Conversion.

Covers all 16 scientific, structural, leakage, split-integrity, serialization,
and Module 4 compatibility requirements.
"""

import json
import os
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd
import torch

from module2.graph.nx_knowledge_graph import (
    CorrectedGraphValidator,
    CorrectedNetworkXGraphBuilder,
    CorrectedPyGConverter,
    CorrectedWindowSlicer,
)
from module2.graph.window_slicer import TimeWindowSlice
from module2.ontology.schema_types import EdgeType, NodeType
from module2.pipeline.corrected_graph_pipeline import CorrectedGraphPipeline
from module3.config import ModelConfig
from module3.data.graph_dataset import (
    create_dataloader,
    extract_node_step_indices,
    extract_temporal_sequence_from_batch,
    load_pyg_split,
)
from module3.inference import BolusPredictor
from module3.models import build_model


def _make_synthetic_window_df(
    patient_id: str = "559",
    include_wearables_2018: bool = True,
    target_bolus_at_t: float = 0.0,
    historical_bolus_at_k10: float = 2.5,
    small_meal_scaled: float = -0.15,
    small_meal_raw: float = 0.4,
) -> pd.DataFrame:
    """Construct a synthetic 24-step Module 1 corrected DataFrame for deterministic unit tests."""
    timestamps = pd.date_range("2022-01-18 17:15:00", periods=24, freq="5min")
    rows = []
    for k, ts in enumerate(timestamps):
        is_meal = 1 if k == 6 else 0
        is_hist_b = 1 if (k == 10 and historical_bolus_at_k10 > 0) else 0
        is_target_b = 1 if (k == 23 and target_bolus_at_t > 0) else 0
        dose_val = historical_bolus_at_k10 if k == 10 else (target_bolus_at_t if k == 23 else 0.0)
        has_b = is_hist_b or is_target_b

        rows.append({
            "timestamp": ts,
            "patient_id": patient_id,
            "split_label": "test",
            "cgm_glucose": -0.2 + 0.02 * k,
            "cgm_glucose_raw": 145.0 + 1.2 * k,
            "cgm_missing_mask": 0,
            "fingerstick_glucose": 0.1 if k == 12 else np.nan,
            "meal_carbs": small_meal_scaled if is_meal else -0.09,
            "meal_carbs_raw": small_meal_raw if is_meal else 0.0,
            "has_meal_event": is_meal,
            "basal_rate": -0.4,
            "basal_rate_raw": 0.85,
            "basal_missing_mask": 0,
            "temp_basal_rate": np.nan,
            "temp_basal_rate_raw": 0.0,
            "has_temp_basal_event": 0,
            "heart_rate": -0.3 if include_wearables_2018 else np.nan,
            "has_heart_rate": 1 if include_wearables_2018 else 0,
            "heart_rate_missing_mask": 0 if include_wearables_2018 else 1,
            "skin_temperature": 0.2,
            "has_skin_temperature": 1,
            "skin_temperature_missing_mask": 0,
            "air_temperature": 0.05 if include_wearables_2018 else np.nan,
            "has_air_temperature": 1 if include_wearables_2018 else 0,
            "air_temperature_missing_mask": 0 if include_wearables_2018 else 1,
            "gsr": -0.1,
            "has_gsr": 1,
            "gsr_missing_mask": 0,
            "acceleration": np.nan if include_wearables_2018 else 0.4,
            "has_acceleration": 0 if include_wearables_2018 else 1,
            "acceleration_missing_mask": 1 if include_wearables_2018 else 0,
            "steps": -0.18 if (include_wearables_2018 and k == 4) else np.nan,
            "steps_raw": 12.0 if (include_wearables_2018 and k == 4) else 0.0,
            "has_steps": 1 if include_wearables_2018 else 0,
            "has_steps_event": 1 if (include_wearables_2018 and k == 4) else 0,
            "sleep_flag": 0,
            "exercise_flag": 1 if k in (4, 5) else 0,
            "target_current_bolus_dose": float(dose_val),
            "target_has_bolus": int(has_b),
        })
    return pd.DataFrame(rows)


def _make_slice(df: pd.DataFrame) -> TimeWindowSlice:
    return TimeWindowSlice(
        window_id=f"p{df.iloc[0]['patient_id']}_{df.iloc[0]['timestamp'].strftime('%Y%m%d_%H%M')}_{df.iloc[-1]['timestamp'].strftime('%Y%m%d_%H%M')}",
        patient_id=str(df.iloc[0]["patient_id"]),
        start_time=pd.Timestamp(df.iloc[0]["timestamp"]),
        prediction_time=pd.Timestamp(df.iloc[-1]["timestamp"]),
        data=df,
        target_dose=float(df.iloc[-1]["target_current_bolus_dose"]),
        split_label=str(df.iloc[-1]["split_label"]),
    )


class TestModule3CorrectedGraphs(unittest.TestCase):
    """Test suite verifying all 16 Module 3 corrected NetworkX & PyG criteria."""

    @classmethod
    def setUpClass(cls):
        cls.builder = CorrectedNetworkXGraphBuilder()
        cls.validator = CorrectedGraphValidator()
        cls.pyg_dir = os.path.join("data", "module3_corrected", "pyg")
        cls.nx_dir = os.path.join("data", "module3_corrected", "networkx")
        cls.manifest_path = os.path.join("data", "module3_corrected", "manifests", "graph_manifest.csv")

    def test_01_networkx_graph_construction(self):
        df = _make_synthetic_window_df(target_bolus_at_t=4.2)
        G = self.builder.build_nx_graph(_make_slice(df))
        self.assertIsInstance(G, nx.DiGraph)
        self.assertEqual(G.graph["patient_id"], "559")
        self.assertEqual(G.graph["target_dose"], 4.2)

    def test_02_node_and_edge_counts(self):
        df = _make_synthetic_window_df(include_wearables_2018=True)
        G = self.builder.build_nx_graph(_make_slice(df))
        # 2 anchors + 24*CGM + 1*Fingerstick + 1*Meal + 24*Basal + 1*HistBolus
        # + 24*HR + 24*SkinTemp + 24*AirTemp + 24*GSR + 1*Steps = 150
        self.assertEqual(G.number_of_nodes(), 150)
        self.assertGreater(G.number_of_edges(), 400)

    def test_03_directed_edge_semantics_no_spurious_wearable_glucose(self):
        df = _make_synthetic_window_df(include_wearables_2018=True)
        G = self.builder.build_nx_graph(_make_slice(df))
        edge_props = {e["ontology_property"] for _, _, e in G.edges(data=True)}
        for expected in [
            "hasTimeWindow",
            "hasPatientObservation",
            "hasObservation",
            "occursInTimeWindow",
            "temporallyPrecedes",
            "coOccursWith",
        ]:
            self.assertIn(expected, edge_props)

        # Ambient air temperature / HR must NOT invent spurious direct edges to glucose
        for u, v, _ in G.edges(data=True):
            u_type = G.nodes[u]["node_type"]
            v_type = G.nodes[v]["node_type"]
            if u_type in (int(NodeType.AIR_TEMP_OBSERVATION), int(NodeType.HEART_RATE_OBSERVATION)):
                self.assertNotEqual(
                    v_type,
                    int(NodeType.GLUCOSE_OBSERVATION),
                    "Unjustified contemporaneous edge from wearable sensor to Glucose!",
                )

    def test_04_temporal_ordering_directed(self):
        df = _make_synthetic_window_df()
        G = self.builder.build_nx_graph(_make_slice(df))
        for u, v, e in G.edges(data=True):
            if e["edge_type"] == int(EdgeType.SEQUENTIAL_TEMPORAL):
                self.assertLess(G.nodes[u]["step"], G.nodes[v]["step"])

    def test_05_stable_node_identifiers(self):
        df = _make_synthetic_window_df()
        G1 = self.builder.build_nx_graph(_make_slice(df))
        G2 = self.builder.build_nx_graph(_make_slice(df.copy()))
        self.assertEqual(list(G1.nodes()), list(G2.nodes()))
        self.assertEqual(list(G1.edges()), list(G2.edges()))

    def test_06_patient_isolation_across_boundaries(self):
        df_a = _make_synthetic_window_df(patient_id="559")
        df_b = _make_synthetic_window_df(patient_id="563")
        df_b["timestamp"] = df_b["timestamp"] + pd.Timedelta(hours=3)
        multi = pd.concat([df_a, df_b], ignore_index=True)

        slicer = CorrectedWindowSlicer(window_minutes=120, step_minutes=5, stride_minutes=15)
        slices = list(slicer.slice_dataframe(multi))
        self.assertEqual(len(slices), 2)
        for s in slices:
            self.assertEqual(s.data["patient_id"].nunique(), 1)
            G = self.builder.build_nx_graph(s)
            for _, attrs in G.nodes(data=True):
                self.assertEqual(attrs["patient_id"], G.graph["patient_id"])

    def test_07_feature_dimensional_consistency_and_negative_zscore_events(self):
        df = _make_synthetic_window_df(small_meal_scaled=-0.15, small_meal_raw=0.4)
        G = self.builder.build_nx_graph(_make_slice(df))
        pyg = CorrectedPyGConverter.to_pyg_data(G)
        self.assertEqual(pyg.x.shape[1], 15)
        # Small meal (-0.15 z-score) MUST still exist because has_meal_event==1
        meal_nodes = [a for _, a in G.nodes(data=True) if a["node_type"] == int(NodeType.MEAL_OBSERVATION)]
        self.assertEqual(len(meal_nodes), 1)
        self.assertAlmostEqual(meal_nodes[0]["scaled_value"], -0.15, places=5)
        self.assertAlmostEqual(meal_nodes[0]["physical_value"], 0.4, places=5)

    def test_08_missing_modality_handling_no_fabrication(self):
        df_2020 = _make_synthetic_window_df(patient_id="540", include_wearables_2018=False)
        G = self.builder.build_nx_graph(_make_slice(df_2020))
        ntypes = {a["node_type"] for _, a in G.nodes(data=True)}
        self.assertNotIn(int(NodeType.HEART_RATE_OBSERVATION), ntypes)
        self.assertNotIn(int(NodeType.AIR_TEMP_OBSERVATION), ntypes)
        self.assertNotIn(int(NodeType.STEP_OBSERVATION), ntypes)
        self.assertIn(int(NodeType.ACCELERATION_OBSERVATION), ntypes)

    def test_09_nan_and_infinity_prevention(self):
        df = _make_synthetic_window_df()
        df.loc[5, "gsr"] = np.nan
        df.loc[5, "gsr_missing_mask"] = 1
        df.loc[7, "skin_temperature"] = np.inf
        G = self.builder.build_nx_graph(_make_slice(df))
        pyg = CorrectedPyGConverter.to_pyg_data(G)
        ok, issues = self.validator.validate(G, pyg)
        self.assertTrue(ok, f"Unexpected validation failure: {issues}")
        self.assertTrue(torch.isfinite(pyg.x).all())
        self.assertTrue(torch.isfinite(pyg.y).all())

    def test_10_pyg_edge_index_validity(self):
        df = _make_synthetic_window_df()
        G = self.builder.build_nx_graph(_make_slice(df))
        pyg = CorrectedPyGConverter.to_pyg_data(G)
        self.assertEqual(pyg.edge_index.shape[0], 2)
        self.assertEqual(pyg.edge_index.dtype, torch.long)
        self.assertGreaterEqual(int(pyg.edge_index.min()), 0)
        self.assertLess(int(pyg.edge_index.max()), pyg.num_nodes)
        self.assertEqual(pyg.edge_attr.shape[0], pyg.edge_index.shape[1])

    def test_11_target_label_separation(self):
        df = _make_synthetic_window_df(target_bolus_at_t=7.5, historical_bolus_at_k10=0.0)
        G = self.builder.build_nx_graph(_make_slice(df))
        pyg = CorrectedPyGConverter.to_pyg_data(G)
        self.assertAlmostEqual(float(pyg.y.item()), 7.5, places=4)
        self.assertFalse((pyg.node_types == int(NodeType.BOLUS_INSULIN)).any())

    def test_12_current_time_bolus_leakage_prevention(self):
        df_zero = _make_synthetic_window_df(target_bolus_at_t=0.0, historical_bolus_at_k10=1.8)
        df_pert = _make_synthetic_window_df(target_bolus_at_t=14.5, historical_bolus_at_k10=1.8)
        G_zero = self.builder.build_nx_graph(_make_slice(df_zero))
        G_pert = self.builder.build_nx_graph(_make_slice(df_pert))
        pyg_zero = CorrectedPyGConverter.to_pyg_data(G_zero)
        pyg_pert = CorrectedPyGConverter.to_pyg_data(G_pert)

        self.assertTrue(torch.equal(pyg_zero.x, pyg_pert.x))
        self.assertTrue(torch.equal(pyg_zero.edge_index, pyg_pert.edge_index))
        self.assertTrue(torch.equal(pyg_zero.edge_attr, pyg_pert.edge_attr))
        self.assertTrue(torch.equal(pyg_zero.node_types, pyg_pert.node_types))
        self.assertAlmostEqual(float(pyg_zero.y.item()), 0.0, places=4)
        self.assertAlmostEqual(float(pyg_pert.y.item()), 14.5, places=4)

    def test_13_historical_bolus_inclusion(self):
        df = _make_synthetic_window_df(target_bolus_at_t=3.5, historical_bolus_at_k10=2.5)
        G = self.builder.build_nx_graph(_make_slice(df))
        pyg = CorrectedPyGConverter.to_pyg_data(G)
        ok, issues = self.validator.validate(G, pyg)
        self.assertTrue(ok, f"Validation issues: {issues}")
        bolus_nodes = [(nid, a) for nid, a in G.nodes(data=True) if a["node_type"] == int(NodeType.BOLUS_INSULIN)]
        self.assertEqual(len(bolus_nodes), 1)
        self.assertEqual(bolus_nodes[0][1]["step"], 10)
        self.assertAlmostEqual(bolus_nodes[0][1]["physical_value"], 2.5, places=4)
        # Ensure clinical link from historical bolus -> glucose at step 10 exists
        out_edges = list(G.out_edges(bolus_nodes[0][0], data=True))
        self.assertTrue(any(edata["edge_type"] == int(EdgeType.CONTEMPORANEOUS) for _, _, edata in out_edges))

    def test_14_split_integrity_and_chronology(self):
        if not os.path.exists(self.manifest_path):
            self.skipTest("Full Module 3 manifest not generated yet.")
        manifest = pd.read_csv(self.manifest_path)
        self.assertEqual(set(manifest["split_label"].unique()), {"train", "val", "test"})
        manifest["ts"] = pd.to_datetime(manifest["prediction_timestamp"])
        for pid, grp in manifest.groupby("patient_id"):
            tr = grp[grp["split_label"] == "train"]["ts"]
            va = grp[grp["split_label"] == "val"]["ts"]
            te = grp[grp["split_label"] == "test"]["ts"]
            self.assertLess(tr.max(), va.min(), f"Patient {pid}: train overlaps val")
            self.assertLess(va.max(), te.min(), f"Patient {pid}: val overlaps test")

    def test_15_serialization_and_reload(self):
        pilot_nx = os.path.join(self.nx_dir, "samples", "pilot_test_patient_559.json.gz")
        pilot_pyg = os.path.join(self.nx_dir, "samples", "pilot_test_patient_559_pyg.pt")
        if os.path.exists(pilot_nx) and os.path.exists(pilot_pyg):
            nx_list = CorrectedGraphPipeline.load_nx_archive(pilot_nx)
            pyg_list = torch.load(pilot_pyg, weights_only=False)
            self.assertEqual(len(nx_list), len(pyg_list))
            self.assertGreater(len(nx_list), 0)
            self.assertEqual(nx_list[0].number_of_nodes(), pyg_list[0].num_nodes)
            self.assertEqual(nx_list[0].number_of_edges(), int(pyg_list[0].edge_index.shape[1]))
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                df = _make_synthetic_window_df()
                G = self.builder.build_nx_graph(_make_slice(df))
                arch = os.path.join(tmpdir, "test.json.gz")
                CorrectedGraphPipeline._save_nx_archive([G], arch)
                loaded = CorrectedGraphPipeline.load_nx_archive(arch)
                self.assertEqual(loaded[0].number_of_nodes(), G.number_of_nodes())

    def test_16_module4_compatibility_all_models_and_predictor(self):
        samples = [CorrectedPyGConverter.to_pyg_data(
            self.builder.build_nx_graph(_make_slice(_make_synthetic_window_df(target_bolus_at_t=float(i % 2))))
        ) for i in range(4)]

        loader = create_dataloader(samples, batch_size=4, shuffle=False)
        batch = next(iter(loader))
        step_idx = extract_node_step_indices(batch.x, batch.node_types, num_steps=24)
        self.assertEqual(step_idx.shape[0], batch.x.shape[0])
        x_seq, y_seq = extract_temporal_sequence_from_batch(batch, num_steps=24)
        self.assertEqual(x_seq.shape, (4, 24, 15))
        self.assertEqual(y_seq.shape, (4,))

        for mtype in ["lstm", "gru", "bilstm", "gcn_lstm", "gcn_gru", "gcn_bilstm"]:
            cfg = ModelConfig(model_type=mtype, in_channels=15, gcn_hidden_dim=64, temporal_hidden_dim=64, bidirectional=("bi" in mtype))
            m = build_model(cfg)
            m.eval()
            with torch.no_grad():
                out = m(batch) if "gcn" in mtype else m(x_seq)
            self.assertEqual(out.shape, (4,))
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.all(out >= 0.0))

        ckpt = os.path.join("data", "models", "gcn_lstm_best.pt")
        if os.path.exists(ckpt):
            pred = BolusPredictor(model_type="gcn_lstm", checkpoint_path=ckpt)
            res = pred.predict_graph(samples[0])
            self.assertGreaterEqual(res["predicted_bolus_dose"], 0.0)


if __name__ == "__main__":
    unittest.main()

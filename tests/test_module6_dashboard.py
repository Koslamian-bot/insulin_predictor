"""
Comprehensive Verification Suite for Module 6: Integrated Streamlit Dashboard.

Covers all 24 Module 6 validation checks:
1. Entry point & syntax compilation
2. All 7 pages present & AppTest smoke checks
3. HUPA Cross-Dataset Demonstration preservation
4. Navigation & required non-clinical academic disclaimer
5-9. Corrected Modules 1-5 artifact & PCA loading
10-13. Checkpoint loading, live inference, feature ordering, 15-d / head dims
14-16. Target leakage rejection, target y invariance, deterministic inference
17-19. Missing file, invalid patient/window, and empty DataFrame handling
20-23. Metric parity, 6-edge graph rendering, 6-model comparison, demo mode metadata
24. Legacy compatibility & NaN input rejection
"""

import os
import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from demo.components.graph_visualizer import (
    audit_target_isolation,
    parse_nx_to_network,
    parse_pyg_to_network,
)
from demo.components.timeline_chart import render_patient_timeline
from demo.data_loader import (
    get_dataset_metadata,
    get_raw_to_canonical_example,
    load_ontology_schema,
)
from demo.services.corrected_data_service import (
    compute_embedding_pca_2d,
    get_module1_patient_ids,
    get_module3_window_nx_and_pyg,
    load_module1_canonical_patient,
    load_module1_feature_manifest,
    load_module1_quality_report,
    load_module1_scaler_params,
    load_module2_mapping_audit,
    load_module2_patient_ttl_preview,
    load_module2_rdf_stats,
    load_module3_generation_stats,
    load_module3_graph_manifest,
    load_module4_embeddings_payload,
    load_module4_generation_stats,
    load_module5_ablation,
    load_module5_checkpoint_compatibility,
    load_module5_comparison_table,
    load_module5_leakage_audit,
    load_module5_test_predictions,
    load_module5_training_history,
    load_module5_unseen_experiment,
)
from demo.services.inference_service import (
    ACADEMIC_RESEARCH_DISCLAIMER,
    ALL_MODEL_KEYS,
    PRIMARY_MODEL_KEYS,
    InferenceValidationError,
    load_trained_model,
    run_leakage_safe_inference,
    validate_pyg_input_for_inference,
)
from module2.ontology.schema_types import EdgeType, NodeType


class TestModule6Dashboard(unittest.TestCase):
    """Test suite validating integrated Modules 1-6 Streamlit platform."""

    @classmethod
    def setUpClass(cls):
        cls.app_path = os.path.join(BASE_DIR, "demo", "app.py")
        cls.G_nx, cls.sample_pyg = get_module3_window_nx_and_pyg(
            split="test", patient_id="559", graph_idx=0
        )

    def test_01_streamlit_app_entry_point(self):
        self.assertTrue(os.path.exists(self.app_path))
        src = Path(self.app_path).read_text(encoding="utf-8")
        compile(src, self.app_path, "exec")
        self.assertIn("st.set_page_config", src)

    def test_02_all_existing_seven_pages_present_and_render(self):
        src = Path(self.app_path).read_text(encoding="utf-8")
        expected_pages = [
            "1. Project Overview",
            "2. Module 1: Preprocessing & Timeline",
            "3. Module 2: Knowledge Graph & Zero-Leakage",
            "4. Ontology Explorer",
            "5. Integrity & Verification",
            "6. Module 3: Deep Learning Prediction & Benchmark",
            "7. HUPA Cross-Dataset Demonstration",
            "8. Module 4: GCN Graph Embeddings",
            "9. Module 5: Graph-Temporal Fusion & Evaluation",
        ]
        for p in expected_pages:
            self.assertIn(f'"{p}"', src)

        # Streamlit AppTest smoke render on initial Overview page
        try:
            from streamlit.testing.v1 import AppTest
            at = AppTest.from_file(self.app_path, default_timeout=30)
            at.run()
            self.assertFalse(at.exception, f"AppTest raised exception: {at.exception}")
        except ImportError:
            self.skipTest("streamlit.testing.v1.AppTest unavailable in this Streamlit version")

    def test_03_hupa_page_preservation(self):
        from module1.adapters.hupa_demo_adapter import get_hupa_demo_patient_info
        info = get_hupa_demo_patient_info()
        self.assertIn("HUPA", str(info.get("patient_id", "HUPA")))
        src = Path(self.app_path).read_text(encoding="utf-8")
        self.assertIn("7. HUPA Cross-Dataset Demonstration", src)
        self.assertIn("get_hupa_demo_patient_info", src)

    def test_04_navigation_and_disclaimer_text(self):
        mv_src = Path(os.path.join(BASE_DIR, "demo", "components", "module_views.py")).read_text(encoding="utf-8")
        app_src = Path(self.app_path).read_text(encoding="utf-8")
        self.assertIn("academic research and retrospective insulin bolus", ACADEMIC_RESEARCH_DISCLAIMER)
        self.assertIn("must not be used for clinical treatment decisions", ACADEMIC_RESEARCH_DISCLAIMER)
        self.assertIn("render_research_disclaimer", mv_src)
        self.assertIn("render_research_disclaimer(compact=True)", app_src)

    def test_05_module1_corrected_loading(self):
        manifest = load_module1_feature_manifest()
        qrep = load_module1_quality_report()
        scalers = load_module1_scaler_params()
        df_559 = load_module1_canonical_patient("test", "559", max_rows=200)
        self.assertEqual(len(manifest.get("model_input_columns", [])), 80)
        self.assertIn("patients", qrep)
        self.assertGreater(len(qrep["patients"]), 0)
        self.assertIn("features", scalers)
        self.assertIn("means", scalers)
        self.assertIn("scales", scalers)
        self.assertFalse(df_559.empty)
        self.assertTrue((df_559["patient_id"].astype(str) == "559").all())

    def test_06_module2_corrected_loading(self):
        rdf_stats = load_module2_rdf_stats()
        mapping = load_module2_mapping_audit()
        ttl = load_module2_patient_ttl_preview("559", max_lines=50)
        self.assertEqual(rdf_stats.get("ontology_validation", {}).get("classes_count"), 18)
        self.assertFalse(mapping.empty)
        self.assertIn("@prefix", ttl)

    def test_07_module3_corrected_loading(self):
        stats = load_module3_generation_stats()
        manifest = load_module3_graph_manifest(split="test", patient_id="559")
        self.assertEqual(stats.get("overall", {}).get("total_graphs"), 54175)
        self.assertFalse(manifest.empty)
        self.assertIsNotNone(self.G_nx)
        self.assertIsNotNone(self.sample_pyg)
        self.assertGreater(self.G_nx.number_of_nodes(), 0)

    def test_08_module4_corrected_loading_and_pca(self):
        stats4 = load_module4_generation_stats()
        emb_payload = load_module4_embeddings_payload("test")
        self.assertEqual(stats4.get("encoder_config", {}).get("embedding_regime"), "randomly_initialized_untrained")
        self.assertEqual(tuple(emb_payload["embeddings"].shape), (10288, 64))
        coords, ratio, idx = compute_embedding_pca_2d(emb_payload["embeddings"].numpy(), max_points=300)
        self.assertEqual(coords.shape, (300, 2))
        self.assertTrue(np.all(np.isfinite(coords)))
        self.assertEqual(len(ratio), 2)

    def test_09_module5_corrected_loading(self):
        df_comp = load_module5_comparison_table()
        ab = load_module5_ablation()
        unseen = load_module5_unseen_experiment()
        hist = load_module5_training_history("gcn_gru")
        preds = load_module5_test_predictions("gcn_gru", patient_id="559")
        leak = load_module5_leakage_audit()
        self.assertEqual(len(df_comp), 6)
        self.assertIn("gcn_gru", ab)
        self.assertEqual(unseen.get("held_out_test_patients"), ["591", "596"])
        self.assertIn("history", hist)
        self.assertFalse(preds.empty)
        self.assertEqual(leak.get("status"), "PASS")

    def test_10_all_primary_checkpoints_load_and_verify(self):
        expected_params = {
            "lstm": 36417,
            "gru": 28097,
            "bilstm": 71745,
            "gcn_lstm": 42881,
            "gcn_gru": 34561,
            "gcn_bilstm": 78209,
        }
        compat = load_module5_checkpoint_compatibility()
        self.assertTrue(bool(compat))
        for k in ALL_MODEL_KEYS:
            model, cfg = load_trained_model(k)
            cnt = sum(p.numel() for p in model.parameters())
            self.assertEqual(cnt, cfg["parameters"])
            if k in expected_params:
                self.assertEqual(cnt, expected_params[k])

    def test_11_live_inference_execution_all_six_models(self):
        for k in PRIMARY_MODEL_KEYS:
            res = run_leakage_safe_inference(k, self.sample_pyg)
            self.assertGreaterEqual(res["predicted_bolus_U"], 0.0)
            self.assertTrue(np.isfinite(res["predicted_bolus_U"]))
            self.assertTrue(res["target_isolated"])

    def test_12_feature_ordering_and_compatibility(self):
        cols = load_module1_feature_manifest().get("model_input_columns", [])
        self.assertNotIn("target_current_bolus_dose", cols)
        self.assertNotIn("target_has_bolus", cols)

    def test_13_dimension_verification_15d_and_verified_heads(self):
        self.assertEqual(int(self.sample_pyg.x.shape[1]), 15)
        r_lstm = run_leakage_safe_inference("gcn_lstm", self.sample_pyg)
        r_gru = run_leakage_safe_inference("gcn_gru", self.sample_pyg)
        r_bi = run_leakage_safe_inference("gcn_bilstm", self.sample_pyg)
        self.assertEqual(r_lstm["intermediate_shapes"]["fused_head_vec"], [1, 128])
        self.assertEqual(r_gru["intermediate_shapes"]["fused_head_vec"], [1, 128])
        self.assertEqual(r_bi["intermediate_shapes"]["fused_head_vec"], [1, 192])
        self.assertEqual(r_lstm["graph_embedding"].shape, (64,))

    def test_14_target_leakage_rejection(self):
        # Construct an explicit violating PyG Data with a BOLUS node at delta_tau = 0.0
        bad_x = torch.zeros((2, 15), dtype=torch.float32)
        bad_x[1, 0] = 5.0
        bad_x[1, 1] = 0.0  # Prediction instant t
        bad_x[1, 2 + int(NodeType.BOLUS_INSULIN)] = 1.0
        bad_data = Data(
            x=bad_x,
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            edge_attr=torch.tensor([1], dtype=torch.long),
            node_types=torch.tensor([int(NodeType.TIME_WINDOW), int(NodeType.BOLUS_INSULIN)], dtype=torch.long),
            y=torch.tensor([5.0], dtype=torch.float32),
        )
        with self.assertRaises(InferenceValidationError):
            run_leakage_safe_inference("gcn_gru", bad_data)

    def test_15_target_y_isolation_invariance(self):
        g_zero = self.sample_pyg.clone()
        g_zero.y = torch.tensor([0.0], dtype=torch.float32)
        g_large = self.sample_pyg.clone()
        g_large.y = torch.tensor([25.0], dtype=torch.float32)

        r1 = run_leakage_safe_inference("gcn_gru", g_zero)
        r2 = run_leakage_safe_inference("gcn_gru", g_large)
        self.assertAlmostEqual(r1["predicted_bolus_U"], r2["predicted_bolus_U"], places=6)
        self.assertTrue(np.allclose(r1["graph_embedding"], r2["graph_embedding"], atol=1e-6))

    def test_16_deterministic_inference(self):
        r1 = run_leakage_safe_inference("gcn_lstm", self.sample_pyg)
        r2 = run_leakage_safe_inference("gcn_lstm", self.sample_pyg)
        self.assertEqual(r1["predicted_bolus_U"], r2["predicted_bolus_U"])

    def test_17_missing_file_handling(self):
        bad_dir = os.path.join(BASE_DIR, "nonexistent_dir_xyz")
        self.assertEqual(load_module1_quality_report(base_dir=bad_dir), {})
        self.assertEqual(load_module3_generation_stats(base_dir=bad_dir), {})
        self.assertTrue(load_module5_comparison_table(base_dir=bad_dir).empty)
        with self.assertRaises(FileNotFoundError):
            load_trained_model("unknown_model_xyz")

    def test_18_invalid_patient_and_window_selection(self):
        df_bad = load_module1_canonical_patient("test", "999999")
        self.assertTrue(df_bad.empty)
        g_bad, p_bad = get_module3_window_nx_and_pyg("test", "559", graph_id="DOES_NOT_EXIST")
        self.assertIsNone(g_bad)
        self.assertIsNone(p_bad)

    def test_19_empty_dataframe_handling(self):
        empty_df = pd.DataFrame(columns=["patient_id", "timestamp", "cgm_glucose"])
        fig = render_patient_timeline(empty_df, "559")
        self.assertIsNotNone(fig)
        nodes, edges = parse_nx_to_network(nx.DiGraph())
        self.assertEqual(nodes, [])
        self.assertEqual(edges, [])

    def test_20_metric_rendering_matches_module5(self):
        df_dash = load_module5_comparison_table()
        csv_path = os.path.join(BASE_DIR, "data", "module5_corrected", "results", "model_comparison_table.csv")
        df_disk = pd.read_csv(csv_path)
        pd.testing.assert_frame_equal(df_dash, df_disk)
        # Confirm negative R² is preserved openly (not hidden)
        self.assertLess(float(df_dash.loc[df_dash["model_name"] == "LSTM", "r2"].iloc[0]), 0.0)

    def test_21_graph_visualization_six_edge_types(self):
        audit = audit_target_isolation(self.sample_pyg)
        self.assertTrue(audit["is_leak_free"])
        nodes, edges = parse_pyg_to_network(self.sample_pyg)
        self.assertEqual(len(nodes), self.sample_pyg.num_nodes)
        self.assertEqual(len(edges), self.sample_pyg.edge_index.shape[1])
        # Verify all 6 edge types in NX graph serialize without fallback error
        nodes_nx, edges_nx = parse_nx_to_network(self.G_nx, include_hub_edges=True)
        self.assertEqual(len(nodes_nx), self.G_nx.number_of_nodes())
        self.assertEqual(len(edges_nx), self.G_nx.number_of_edges())
        seen_edge_types = {int(edata["edge_type"]) for _, _, edata in self.G_nx.edges(data=True)}
        for et in (
            EdgeType.HAS_TIME_WINDOW,
            EdgeType.HAS_OBSERVATION,
            EdgeType.SEQUENTIAL_TEMPORAL,
            EdgeType.HAS_PATIENT_OBSERVATION,
            EdgeType.OCCURS_IN_TIME_WINDOW,
        ):
            self.assertIn(int(et), seen_edge_types)

    def test_22_model_comparison_display_completeness(self):
        names = set(load_module5_comparison_table()["model_name"].tolist())
        self.assertEqual(names, {"LSTM", "GRU", "BILSTM", "GCN_LSTM", "GCN_GRU", "GCN_BILSTM"})

    def test_23_research_demonstration_mode_metadata(self):
        res = run_leakage_safe_inference("gcn_gru", self.sample_pyg)
        self.assertTrue(res["historical_input_only"])
        self.assertTrue(res["target_isolated"])
        self.assertFalse(res["future_info_used"])
        self.assertEqual(res["gcn_regime"], "trained_end_to_end_module5")

    def test_24_legacy_and_error_handling_regression(self):
        meta = get_dataset_metadata()
        self.assertIn("train", meta)
        self.assertIsNotNone(load_ontology_schema())
        self.assertIn("raw_xml_glucose", get_raw_to_canonical_example())
        nan_data = self.sample_pyg.clone()
        nan_data.x[0, 0] = float("nan")
        with self.assertRaises(InferenceValidationError):
            validate_pyg_input_for_inference(nan_data)


if __name__ == "__main__":
    unittest.main()

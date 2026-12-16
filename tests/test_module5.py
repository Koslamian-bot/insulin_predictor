"""
Restored & Verified Test Suite for Module 5: Graph-Temporal Modeling,
Weighted Smooth-L1 Regression, Checkpoint Compatibility & Evaluation Integrity.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from typing import List

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from module2.ontology.schema_types import EdgeType, NodeType
from module3.models.fusion_models import (
    GraphTemporalFusionModel,
    Module5ModelConfig,
    RecurrentSequenceBaseline,
    build_module5_model,
)
from module3.pipeline.module5_pipeline import (
    Module5Pipeline,
    PaperWeightedSmoothL1Loss,
    compute_detailed_metrics,
    set_reproducible_seed,
)


def _make_synthetic_window_graph(
    target_dose: float = 0.0,
    include_hist_bolus: bool = True,
    leak_current_bolus: bool = False,
    seed_offset: int = 0,
) -> Data:
    """Create a minimal valid 24-step clinical PyG graph for fast deterministic tests."""
    torch.manual_seed(42 + seed_offset)
    feats: List[List[float]] = []
    ntypes: List[int] = []
    edges_src: List[int] = []
    edges_dst: List[int] = []
    edges_attr: List[int] = []

    # Node 0: PATIENT, Node 1: TIME_WINDOW
    for nt in (NodeType.PATIENT, NodeType.TIME_WINDOW):
        row = [0.0] * 15
        row[1] = 0.0
        row[2 + int(nt)] = 1.0
        feats.append(row)
        ntypes.append(int(nt))
    edges_src.append(0)
    edges_dst.append(1)
    edges_attr.append(int(EdgeType.HAS_TIME_WINDOW))

    prev_cgm_idx = None
    for step in range(24):
        tau = (step - 23) / 23.0  # [-1.0, ..., 0.0]
        row = [0.0] * 15
        row[0] = float(torch.randn(1).item() * 0.5)
        row[1] = float(tau)
        row[2 + int(NodeType.GLUCOSE_OBSERVATION)] = 1.0
        idx = len(feats)
        feats.append(row)
        ntypes.append(int(NodeType.GLUCOSE_OBSERVATION))

        edges_src.extend([1, 0, idx])
        edges_dst.extend([idx, idx, 1])
        edges_attr.extend([
            int(EdgeType.HAS_OBSERVATION),
            int(EdgeType.HAS_PATIENT_OBSERVATION),
            int(EdgeType.OCCURS_IN_TIME_WINDOW),
        ])
        if prev_cgm_idx is not None:
            edges_src.append(prev_cgm_idx)
            edges_dst.append(idx)
            edges_attr.append(int(EdgeType.SEQUENTIAL_TEMPORAL))
        prev_cgm_idx = idx

        # Historical bolus strictly < t (e.g. step 10)
        if include_hist_bolus and step == 10:
            brow = [0.0] * 15
            brow[0] = 2.0
            brow[1] = float(tau)
            brow[2 + int(NodeType.BOLUS_INSULIN)] = 1.0
            b_idx = len(feats)
            feats.append(brow)
            ntypes.append(int(NodeType.BOLUS_INSULIN))
            edges_src.extend([idx, b_idx])
            edges_dst.extend([b_idx, idx])
            edges_attr.extend([int(EdgeType.CONTEMPORANEOUS), int(EdgeType.CONTEMPORANEOUS)])

        # Deliberate leakage node for negative testing
        if leak_current_bolus and step == 23:
            lrow = [0.0] * 15
            lrow[0] = 5.0
            lrow[1] = 0.0
            lrow[2 + int(NodeType.BOLUS_INSULIN)] = 1.0
            l_idx = len(feats)
            feats.append(lrow)
            ntypes.append(int(NodeType.BOLUS_INSULIN))
            edges_src.append(1)
            edges_dst.append(l_idx)
            edges_attr.append(int(EdgeType.HAS_OBSERVATION))

    return Data(
        x=torch.tensor(feats, dtype=torch.float32),
        edge_index=torch.tensor([edges_src, edges_dst], dtype=torch.long),
        edge_attr=torch.tensor(edges_attr, dtype=torch.long),
        node_types=torch.tensor(ntypes, dtype=torch.long),
        y=torch.tensor([float(target_dose)], dtype=torch.float32),
        patient_id="559",
    )


class TestModule5PipelineAndModels(unittest.TestCase):
    """Comprehensive verification of all six Module 5 models, losses, leakage, and checkpoints."""

    @classmethod
    def setUpClass(cls):
        cls.batch = Batch.from_data_list([
            _make_synthetic_window_graph(target_dose=0.0, seed_offset=0),
            _make_synthetic_window_graph(target_dose=4.5, seed_offset=1),
            _make_synthetic_window_graph(target_dose=0.0, seed_offset=2),
            _make_synthetic_window_graph(target_dose=2.2, seed_offset=3),
        ])

    def test_01_all_six_architectures_and_exact_param_counts(self):
        expected = {
            "lstm": 36417,
            "gru": 28097,
            "bilstm": 71745,
            "gcn_lstm": 42881,
            "gcn_gru": 34561,
            "gcn_bilstm": 78209,
        }
        for mtype, exp_params in expected.items():
            model = build_module5_model(Module5ModelConfig(model_type=mtype, seed=42))
            self.assertEqual(model.count_parameters(), exp_params, f"Param count mismatch for {mtype}")
            pred = model(self.batch)
            self.assertEqual(tuple(pred.shape), (4,))
            self.assertTrue(torch.isfinite(pred).all())
            self.assertTrue((pred >= 0.0).all(), f"Softplus output must be non-negative for {mtype}")

    def test_02_gcn_gradient_flow_and_weight_updates(self):
        for mtype in ("gcn_lstm", "gcn_gru", "gcn_bilstm"):
            set_reproducible_seed(42)
            model = build_module5_model(Module5ModelConfig(model_type=mtype, seed=42))
            self.assertIsInstance(model, GraphTemporalFusionModel)
            w_before = model.gcn_encoder.conv1.lin.weight.detach().clone()

            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            loss_fn = PaperWeightedSmoothL1Loss(pos_weight=5.0, beta=1.0)
            model.train()
            opt.zero_grad()
            pred = model(self.batch)
            loss = loss_fn(pred, self.batch.y.view(-1))
            loss.backward()

            # Verify non-zero finite gradients on all GCN parameters
            for name, p in model.gcn_encoder.named_parameters():
                self.assertIsNotNone(p.grad, f"{mtype}: missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"{mtype}: non-finite grad on {name}")
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"{mtype}: zero grad on {name}")

            opt.step()
            delta = float((model.gcn_encoder.conv1.lin.weight.detach() - w_before).norm().item())
            self.assertGreater(delta, 0.0, f"{mtype}: GCN conv1 weights did not update")

    def test_03_recurrent_and_step_embedding_sequence_dimensions(self):
        model = build_module5_model(Module5ModelConfig(model_type="gcn_gru", seed=42))
        model.eval()
        with torch.no_grad():
            inter = model.forward_with_intermediates(self.batch)
        self.assertEqual(tuple(inter["graph_embedding"].shape), (4, 64))
        self.assertEqual(tuple(inter["step_embeddings"].shape), (4, 24, 64))
        self.assertEqual(tuple(inter["rnn_input"].shape), (4, 24, 64))
        self.assertEqual(tuple(inter["fused_head_vec"].shape), (4, 128))

        bi_model = build_module5_model(Module5ModelConfig(model_type="gcn_bilstm", seed=42))
        bi_model.eval()
        with torch.no_grad():
            bi_inter = bi_model.forward_with_intermediates(self.batch)
        self.assertEqual(tuple(bi_inter["fused_head_vec"].shape), (4, 192))

    def test_04_paper_152d_and_corrected_144d_tabular_fusion_modes(self):
        # Verify explicit [x_tab || z_t] path supports both paper 88+64=152d and corrected 80+64=144d
        for tab_dim, exp_fused in [(88, 152), (80, 144)]:
            cfg = Module5ModelConfig(model_type="gcn_gru", tabular_dim=tab_dim, seed=42)
            model = build_module5_model(cfg)
            x_tab = torch.randn(4, 24, tab_dim)
            model.eval()
            with torch.no_grad():
                out = model.forward_with_intermediates(self.batch, x_tabular=x_tab)
            self.assertEqual(tuple(out["rnn_input"].shape), (4, 24, exp_fused))
            self.assertEqual(tuple(out["y_pred"].shape), (4,))
            self.assertTrue((out["y_pred"] >= 0.0).all())

        # Mismatched tabular dimension must raise ValueError cleanly
        bad_model = build_module5_model(Module5ModelConfig(model_type="gcn_gru", tabular_dim=88))
        with self.assertRaises(ValueError):
            bad_model(self.batch, x_tabular=torch.randn(4, 24, 80))

    def test_05_weighted_smooth_l1_loss_math_and_validation(self):
        loss_fn = PaperWeightedSmoothL1Loss(pos_weight=5.0, beta=1.0)
        pred = torch.tensor([1.0, 2.0])
        target = torch.tensor([0.0, 4.0])  # sample 0: diff=1 -> smooth_l1=0.5*w=1=0.5; sample 1: diff=2 -> 1.5*w=5=7.5 -> mean=4.0
        val = float(loss_fn(pred, target).item())
        self.assertAlmostEqual(val, 4.0, places=5)

        unw = PaperWeightedSmoothL1Loss(pos_weight=1.0, beta=1.0)
        self.assertAlmostEqual(float(unw(pred, target).item()), 1.0, places=5)

        with self.assertRaises(ValueError):
            PaperWeightedSmoothL1Loss(pos_weight=0.0)

    def test_06_zero_only_and_active_only_batch_stability(self):
        zero_batch = Batch.from_data_list([_make_synthetic_window_graph(0.0, seed_offset=i) for i in range(4)])
        active_batch = Batch.from_data_list([_make_synthetic_window_graph(3.5 + i, seed_offset=i) for i in range(4)])
        loss_fn = PaperWeightedSmoothL1Loss(pos_weight=5.0, beta=1.0)

        for b in (zero_batch, active_batch):
            model = build_module5_model(Module5ModelConfig(model_type="gcn_lstm", seed=42))
            model.train()
            pred = model(b)
            loss = loss_fn(pred, b.y.view(-1))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_07_leakage_assertion_and_target_isolation_invariance(self):
        clean = _make_synthetic_window_graph(target_dose=6.0, include_hist_bolus=True, leak_current_bolus=False)
        Module5Pipeline.assert_batch_zero_leakage(Batch.from_data_list([clean]))

        leaked = _make_synthetic_window_graph(target_dose=6.0, leak_current_bolus=True)
        with self.assertRaises(RuntimeError):
            Module5Pipeline.assert_batch_zero_leakage(Batch.from_data_list([leaked]))

        model = build_module5_model(Module5ModelConfig(model_type="gcn_gru", seed=42))
        model.eval()
        b1 = Batch.from_data_list([_make_synthetic_window_graph(target_dose=0.0)])
        b2 = Batch.from_data_list([_make_synthetic_window_graph(target_dose=18.0)])
        with torch.no_grad():
            p1 = model(b1)
            p2 = model(b2)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

    def test_08_reproducibility_deterministic_init_and_forward(self):
        set_reproducible_seed(123)
        m1 = build_module5_model(Module5ModelConfig(model_type="gcn_gru", seed=123))
        set_reproducible_seed(123)
        m2 = build_module5_model(Module5ModelConfig(model_type="gcn_gru", seed=123))
        m1.eval()
        m2.eval()
        with torch.no_grad():
            o1 = m1(self.batch)
            o2 = m2(self.batch)
        self.assertTrue(torch.equal(o1, o2))

    def test_09_checkpoint_loading_across_all_nine_saved_models(self):
        ckpt_dir = os.path.join(BASE_DIR, "data", "module5_corrected", "checkpoints")
        cfg_dir = os.path.join(BASE_DIR, "data", "module5_corrected", "models")
        if not os.path.isdir(ckpt_dir):
            self.skipTest("Module 5 checkpoints directory not present.")

        cfg_files = sorted(f for f in os.listdir(cfg_dir) if f.endswith("_config.json"))
        self.assertEqual(len(cfg_files), 9)
        valid_fields = set(Module5ModelConfig.__dataclass_fields__.keys())

        for cf in cfg_files:
            stem = cf.replace("_config.json", "")
            with open(os.path.join(cfg_dir, cf), "r", encoding="utf-8") as f:
                cfg_payload = json.load(f)
            raw_mc = cfg_payload["model_config"]
            mc = Module5ModelConfig(**{k: v for k, v in raw_mc.items() if k in valid_fields})
            self.assertEqual(mc.tabular_dim, 0)
            model = build_module5_model(mc)
            sd = torch.load(os.path.join(ckpt_dir, f"{stem}_best.pt"), map_location="cpu", weights_only=False)
            model.load_state_dict(sd)
            model.eval()
            self.assertEqual(model.count_parameters(), cfg_payload["parameters"])
            with torch.no_grad():
                pred = model(self.batch)
            self.assertEqual(tuple(pred.shape), (4,))
            self.assertTrue((pred >= 0.0).all())

    def test_10_regression_metrics_calculation_exactness(self):
        y_true = np.array([0.0, 0.0, 4.0, 2.0])
        y_pred = np.array([0.0, 0.2, 3.0, 2.0])
        pids = ["559", "559", "563", "563"]
        m = compute_detailed_metrics(y_true, y_pred, patient_ids=pids, event_threshold=0.1)
        self.assertAlmostEqual(m["mae"], (0.0 + 0.2 + 1.0 + 0.0) / 4.0, places=5)
        self.assertAlmostEqual(m["active_bolus_mae"], (1.0 + 0.0) / 2.0, places=5)
        self.assertAlmostEqual(m["zero_bolus_mae"], (0.0 + 0.2) / 2.0, places=5)
        # @0.1U: pred positive=[F, T, T, T], true=[F, F, T, T] -> TP=2, FP=1, FN=0 -> P=2/3, R=1.0
        self.assertAlmostEqual(m["detection_threshold_0_1U"]["precision"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(m["detection_threshold_0_1U"]["recall"], 1.0, places=5)
        # @0.5U: pred >=0.5=[F, F, T, T] -> P=1.0, R=1.0, F1=1.0
        self.assertAlmostEqual(m["detection_threshold_0_5U"]["f1"], 1.0, places=5)
        self.assertIn("559", m["per_patient"])
        self.assertIn("cohort_2018", m)
        self.assertEqual(m["cohort_2018"]["samples"], 4)

    def test_11_saved_artifacts_and_split_chronology_integrity(self):
        results_dir = os.path.join(BASE_DIR, "data", "module5_corrected", "results")
        comp = pd.read_csv(os.path.join(results_dir, "model_comparison_table.csv"))
        self.assertEqual(set(comp["model_name"]), {"LSTM", "GRU", "BILSTM", "GCN_LSTM", "GCN_GRU", "GCN_BILSTM"})

        with open(os.path.join(results_dir, "weighted_vs_unweighted_ablation.json"), "r", encoding="utf-8") as f:
            ab = json.load(f)
        self.assertIn("gru", ab)
        self.assertIn("gcn_gru", ab)

        with open(os.path.join(results_dir, "unseen_patient_experiment.json"), "r", encoding="utf-8") as f:
            unseen = json.load(f)
        self.assertEqual(unseen["held_out_test_patients"], ["591", "596"])
        self.assertLess(unseen["metrics"]["r2"], 0.0)

        # Verify manifest split timestamps remain chronologically ordered per patient
        manifest_path = os.path.join(BASE_DIR, "data", "module3_corrected", "manifests", "graph_manifest.csv")
        if os.path.exists(manifest_path):
            df_m = pd.read_csv(manifest_path, dtype={"patient_id": str})
            df_m["ts"] = pd.to_datetime(df_m["prediction_timestamp"])
            for pid, grp in df_m.groupby("patient_id"):
                tr = grp[grp["split_label"] == "train"]["ts"]
                va = grp[grp["split_label"] == "val"]["ts"]
                te = grp[grp["split_label"] == "test"]["ts"]
                if not tr.empty and not va.empty:
                    self.assertLess(tr.max(), va.min(), f"Train-Val chronological overlap on patient {pid}")
                if not va.empty and not te.empty:
                    self.assertLess(va.max(), te.min(), f"Val-Test chronological overlap on patient {pid}")


if __name__ == "__main__":
    unittest.main()

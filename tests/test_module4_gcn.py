"""
Comprehensive Test Suite for Phase 4 (Module 4):
2-Layer GCN Message Passing, 64-D Embedding Generation & Module 5 Integration Interface.

Covers all 16 validation criteria in Phase 4 Section 8.
"""

import os
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from module3.data.embedding_interface import (
    Module4EmbeddingDataset,
    Module4GraphFusionInterface,
    create_embedding_dataloader,
)
from module3.data.graph_dataset import load_pyg_split
from module3.models.gcn_encoder import GCNEncoder, GCNEncoderConfig


def _make_dummy_pyg_graph(
    num_nodes: int = 26,
    patient_id: str = "559",
    window_id: str = "p559_dummy",
    timestamp: str = "2022-01-18 19:10:00",
    target: float = 2.5,
) -> Data:
    """Create a valid 15-d Module 3-compatible PyG graph with 2 anchors and N-2 temporal nodes."""
    torch.manual_seed(num_nodes)
    x = torch.zeros((num_nodes, 15), dtype=torch.float32)
    node_types = torch.zeros((num_nodes,), dtype=torch.long)

    # Anchor 0: PATIENT, Anchor 1: TIME_WINDOW
    node_types[0] = 0
    x[0, 2] = 1.0
    node_types[1] = 1
    x[1, 1] = 0.0
    x[1, 0] = 1.0
    x[1, 3] = 1.0

    # Temporal nodes across steps 0..23
    edges_src = [0]
    edges_dst = [1]
    edges_type = [0]
    for i in range(2, num_nodes):
        step = (i - 2) % 24
        x[i, 0] = 0.1 * ((i % 7) - 3)
        x[i, 1] = (step - 23) / 23.0
        nt = 2 if i % 2 == 0 else 4
        node_types[i] = nt
        x[i, 2 + nt] = 1.0
        edges_src.extend([0, 1, i])
        edges_dst.extend([i, i, 1])
        edges_type.extend([4, 1, 5])
        if i > 2:
            edges_src.append(i - 1)
            edges_dst.append(i)
            edges_type.append(2)

    d = Data(
        x=x,
        edge_index=torch.tensor([edges_src, edges_dst], dtype=torch.long),
        edge_attr=torch.tensor(edges_type, dtype=torch.long),
        y=torch.tensor([target], dtype=torch.float32),
    )
    d.node_types = node_types
    d.num_nodes = num_nodes
    d.patient_id = patient_id
    d.window_id = window_id
    d.timestamp = timestamp
    d.split_label = "test"
    return d


class TestModule4GCNEncoder(unittest.TestCase):
    """Test suite verifying all 16 Module 4 GCN and embedding requirements."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = GCNEncoderConfig(seed=42)
        cls.encoder = GCNEncoder(cls.cfg)
        cls.emb_dir = os.path.join("data", "module4_corrected", "embeddings")
        cls.ckpt_path = os.path.join("data", "module4_corrected", "models", "gcn_encoder_init.pt")
        cls.emb_manifest_csv = os.path.join("data", "module4_corrected", "manifests", "embedding_manifest.csv")
        cls.m3_manifest_csv = os.path.join("data", "module3_corrected", "manifests", "graph_manifest.csv")

    def test_01_gcn_encoder_initialization(self):
        enc = GCNEncoder(GCNEncoderConfig(seed=42))
        self.assertEqual(enc.in_channels, 15)
        self.assertEqual(enc.hidden_dim, 64)
        self.assertEqual(enc.out_dim, 64)
        self.assertEqual(enc.config.num_layers, 2)
        self.assertEqual(enc.embedding_regime, "randomly_initialized_untrained")
        self.assertFalse(enc.supports_edge_attr)
        self.assertGreater(enc.count_parameters(), 5000)

    def test_02_input_feature_dimensions(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        bad_g = _make_dummy_pyg_graph(num_nodes=12)
        bad_g.x = torch.zeros((12, 10), dtype=torch.float32)
        with self.assertRaises(ValueError):
            enc(bad_g)

    def test_03_message_passing_execution(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g_with_edges = _make_dummy_pyg_graph(num_nodes=26)
        g_no_edges = g_with_edges.clone()
        g_no_edges.edge_index = torch.zeros((2, 0), dtype=torch.long)

        with torch.no_grad():
            h_edges = enc.encode_nodes(g_with_edges.x, g_with_edges.edge_index)
            h_isolated = enc.encode_nodes(g_no_edges.x, g_no_edges.edge_index)
        self.assertFalse(torch.allclose(h_edges, h_isolated))

    def test_04_64d_node_embeddings(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g = _make_dummy_pyg_graph(num_nodes=35)
        with torch.no_grad():
            out = enc.encode_batch(g)
        self.assertEqual(out["node_embeddings"].shape, (35, 64))

    def test_05_64d_graph_embeddings(self):
        g1 = _make_dummy_pyg_graph(num_nodes=28)
        g2 = _make_dummy_pyg_graph(num_nodes=42)
        batch = next(iter(DataLoader([g1, g2], batch_size=2, shuffle=False)))

        enc_mean = GCNEncoder(GCNEncoderConfig(pooling="mean", seed=42))
        enc_anchor = GCNEncoder(GCNEncoderConfig(pooling="anchor_mean", seed=42))
        enc_mean.eval()
        enc_anchor.eval()
        with torch.no_grad():
            z_mean = enc_mean(batch)
            z_anchor = enc_anchor(batch)
        self.assertEqual(z_mean.shape, (2, 64))
        self.assertEqual(z_anchor.shape, (2, 64))

    def test_06_variable_sized_graph_support(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g_small = _make_dummy_pyg_graph(num_nodes=44)
        g_large = _make_dummy_pyg_graph(num_nodes=187)
        batch = next(iter(DataLoader([g_small, g_large], batch_size=2, shuffle=False)))
        with torch.no_grad():
            out = enc.encode_batch(batch)
        self.assertEqual(out["node_embeddings"].shape, (44 + 187, 64))
        self.assertEqual(out["graph_embedding"].shape, (2, 64))

    def test_07_batched_graph_support(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        graphs = [_make_dummy_pyg_graph(num_nodes=20 + i) for i in range(8)]
        batch = next(iter(DataLoader(graphs, batch_size=8, shuffle=False)))
        with torch.no_grad():
            z = enc(batch)
        self.assertEqual(z.shape, (8, 64))

    def test_08_gradient_propagation(self):
        enc = GCNEncoder(GCNEncoderConfig(seed=42))
        enc.train()
        graphs = [_make_dummy_pyg_graph(num_nodes=24 + i, target=float(i + 1)) for i in range(4)]
        batch = next(iter(DataLoader(graphs, batch_size=4, shuffle=False)))

        z = enc(batch)
        loss = (z ** 2).mean()
        loss.backward()

        for name, param in enc.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient on {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad on {name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"Zero grad on {name}")

    def test_09_finite_tensor_outputs(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g_bad = _make_dummy_pyg_graph(num_nodes=16)
        g_bad.x[3, 0] = float("nan")
        with self.assertRaises(ValueError):
            enc(g_bad)

        g_good = _make_dummy_pyg_graph(num_nodes=16)
        with torch.no_grad():
            out = enc.encode_batch(g_good)
        self.assertTrue(torch.isfinite(out["graph_embedding"]).all())
        self.assertTrue(torch.isfinite(out["step_embeddings"]).all())

    def test_10_edge_index_validity(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g_oob = _make_dummy_pyg_graph(num_nodes=15)
        g_oob.edge_index[1, 0] = 99
        with self.assertRaises(ValueError):
            enc(g_oob)

        g_neg = _make_dummy_pyg_graph(num_nodes=15)
        g_neg.edge_index[0, 0] = -1
        with self.assertRaises(ValueError):
            enc(g_neg)

    def test_11_target_label_isolation(self):
        enc = GCNEncoder(self.cfg)
        enc.eval()
        g_zero = _make_dummy_pyg_graph(num_nodes=30, target=0.0)
        g_high = _make_dummy_pyg_graph(num_nodes=30, target=18.5)
        with torch.no_grad():
            z_zero = enc(g_zero)
            z_high = enc(g_high)
        self.assertTrue(torch.equal(z_zero, z_high))

    def test_12_patient_and_graph_metadata_preservation(self):
        if not os.path.exists(self.emb_manifest_csv):
            self.skipTest("Module 4 embedding manifest not generated yet.")
        emb_df = pd.read_csv(self.emb_manifest_csv)
        m3_df = pd.read_csv(self.m3_manifest_csv)
        self.assertEqual(len(emb_df), len(m3_df))
        self.assertTrue((emb_df["graph_id"].astype(str) == m3_df["graph_id"].astype(str)).all())
        self.assertTrue((emb_df["patient_id"].astype(str) == m3_df["patient_id"].astype(str)).all())
        self.assertTrue((emb_df["split_label"].astype(str) == m3_df["split_label"].astype(str)).all())
        self.assertTrue(np.allclose(emb_df["target_dose"].to_numpy(), m3_df["target_dose"].to_numpy()))

    def test_13_train_val_test_split_integrity(self):
        if not os.path.exists(os.path.join(self.emb_dir, "test_embeddings.pt")):
            self.skipTest("Module 4 embeddings not generated yet.")
        counts = {}
        for split in ("train", "val", "test"):
            ds = Module4EmbeddingDataset(self.emb_dir, split=split)
            counts[split] = len(ds)
            self.assertEqual(ds.embeddings.shape, (len(ds), 64))
            self.assertTrue(torch.isfinite(ds.embeddings).all())
        self.assertEqual(counts, {"train": 37325, "val": 6562, "test": 10288})

        emb_df = pd.read_csv(self.emb_manifest_csv)
        emb_df["ts"] = pd.to_datetime(emb_df["prediction_timestamp"])
        for pid, grp in emb_df.groupby("patient_id"):
            tr = grp[grp["split_label"] == "train"]["ts"]
            va = grp[grp["split_label"] == "val"]["ts"]
            te = grp[grp["split_label"] == "test"]["ts"]
            self.assertLess(tr.max(), va.min(), f"Patient {pid} train/val overlap")
            self.assertLess(va.max(), te.min(), f"Patient {pid} val/test overlap")

    def test_14_embedding_serialization_and_reload(self):
        if not os.path.exists(self.ckpt_path):
            self.skipTest("Module 4 checkpoint not generated yet.")
        reloaded = GCNEncoder.from_checkpoint(self.ckpt_path)
        reloaded.eval()
        g = _make_dummy_pyg_graph(num_nodes=24)
        self.encoder.eval()
        with torch.no_grad():
            z1 = self.encoder(g)
            z2 = reloaded(g)
        self.assertTrue(torch.allclose(z1, z2, atol=1e-6))

        test_graphs = load_pyg_split(os.path.join("data", "module3_corrected", "pyg"), "val")[:8]
        ds = Module4EmbeddingDataset(self.emb_dir, split="val")
        batch = next(iter(DataLoader(test_graphs, batch_size=8, shuffle=False)))
        with torch.no_grad():
            z_live = reloaded(batch)
        self.assertTrue(torch.allclose(z_live, ds.embeddings[:8], atol=1e-5))
        self.assertEqual(batch.window_id, ds.window_ids[:8])

    def test_15_deterministic_inference(self):
        enc = GCNEncoder(GCNEncoderConfig(seed=42))
        enc.eval()
        g = _make_dummy_pyg_graph(num_nodes=50)
        with torch.no_grad():
            z_a = enc(g)
            z_b = enc(g)
        self.assertTrue(torch.equal(z_a, z_b))

    def test_16_module5_interface_compatibility(self):
        # 1. Precomputed frozen embedding DataLoader path
        if os.path.exists(os.path.join(self.emb_dir, "val_embeddings.pt")):
            dl = create_embedding_dataloader(self.emb_dir, split="val", batch_size=16, shuffle=False)
            emb_b, anc_b, y_b, _ = next(iter(dl))
            self.assertEqual(emb_b.shape, (16, 64))
            self.assertEqual(anc_b.shape, (16, 64))
            self.assertEqual(y_b.shape, (16,))

        # 2. End-to-end Module4GraphFusionInterface path feeding a Module 5 GRU core
        iface = Module4GraphFusionInterface(GCNEncoder(GCNEncoderConfig(seed=42)))
        iface.set_fine_tune(True)
        self.assertEqual(iface.encoder.embedding_regime, "fine_tuned")

        graphs = [_make_dummy_pyg_graph(num_nodes=30 + i, target=float(i)) for i in range(4)]
        batch = next(iter(DataLoader(graphs, batch_size=4, shuffle=False)))
        enc_out = iface.encode_pyg_batch(batch)
        self.assertEqual(enc_out["graph_embedding"].shape, (4, 64))
        self.assertEqual(enc_out["step_embeddings"].shape, (4, 24, 64))
        self.assertEqual(enc_out["y"].shape, (4,))

        # Verify downstream GRU + MLP regression head trains end-to-end through Module 4
        gru = nn.GRU(input_size=64, hidden_size=32, batch_first=True)
        head = nn.Linear(32 + 64, 1)
        out_seq, _ = gru(enc_out["step_embeddings"])
        preds = head(torch.cat([out_seq[:, -1, :], enc_out["graph_embedding"]], dim=-1)).squeeze(-1)
        loss = ((preds - enc_out["y"]) ** 2).mean()
        loss.backward()
        self.assertGreater(float(iface.encoder.conv1.lin.weight.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

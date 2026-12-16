"""
Module 4 Embedding Generation & Validation Pipeline.

Loads Module 3 corrected PyG datasets (`data/module3_corrected/pyg/{train,val,test}.pt`)
and `graph_manifest.csv`, runs deterministic 2-layer `GCNEncoder` message passing and
global mean pooling (`[B, 64]`), verifies strict manifest ordering, target-label
isolation, finite outputs, and zero leakage, and persists all outputs cleanly under
`data/module4_corrected/`.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from module3.data.graph_dataset import load_pyg_split
from module3.models.gcn_encoder import GCNEncoder, GCNEncoderConfig


class EmbeddingPipeline:
    """
    Executes Module 4 GCN embedding extraction and validation across train/val/test.
    """

    def __init__(
        self,
        encoder_config: Optional[GCNEncoderConfig] = None,
        batch_size: int = 128,
    ):
        self.config = encoder_config or GCNEncoderConfig()
        self.batch_size = int(batch_size)
        self.encoder = GCNEncoder(self.config)

    def run(
        self,
        pyg_dir: str = os.path.join("data", "module3_corrected", "pyg"),
        graph_manifest_csv: str = os.path.join("data", "module3_corrected", "manifests", "graph_manifest.csv"),
        output_dir: str = os.path.join("data", "module4_corrected"),
        splits: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        splits = splits or ["train", "val", "test"]

        models_dir = os.path.join(output_dir, "models")
        emb_dir = os.path.join(output_dir, "embeddings")
        manifests_dir = os.path.join(output_dir, "manifests")
        val_dir = os.path.join(output_dir, "validation")
        reports_dir = os.path.join(output_dir, "reports")
        for d in (models_dir, emb_dir, manifests_dir, val_dir, reports_dir):
            os.makedirs(d, exist_ok=True)

        # Save initial/deterministic Module 4 encoder checkpoint & config
        ckpt_path = os.path.join(models_dir, "gcn_encoder_init.pt")
        self.encoder.save_checkpoint(
            ckpt_path,
            extra_metadata={
                "note": (
                    "Deterministic initial Module 4 GCNEncoder weights (seed=42). "
                    "Paper defines no standalone graph-only objective; weights are meant "
                    "for joint end-to-end training or frozen feature extraction in Module 5."
                ),
            },
        )
        self.encoder.eval()

        # Load Module 3 manifest for 1-to-1 identity verification
        m3_manifest = pd.read_csv(graph_manifest_csv) if os.path.exists(graph_manifest_csv) else None

        manifest_rows: List[Dict[str, Any]] = []
        split_stats: Dict[str, Any] = {}
        all_finite = True
        all_64d = True
        manifest_aligned = True
        zero_leakage_perturbation_ok = True
        deterministic_ok = True

        for split in splits:
            print(f"[Module 4] Encoding split '{split}' from {pyg_dir} ...", flush=True)
            data_list = load_pyg_split(pyg_dir, split)
            loader = DataLoader(data_list, batch_size=self.batch_size, shuffle=False, num_workers=0)

            emb_chunks: List[torch.Tensor] = []
            anchor_chunks: List[torch.Tensor] = []
            y_chunks: List[torch.Tensor] = []
            window_ids: List[str] = []
            patient_ids: List[str] = []
            timestamps: List[str] = []
            split_labels: List[str] = []

            # Run deterministic leakage & repeatability spot checks on first batch of first split
            first_batch_checked = False
            with torch.no_grad():
                for batch in loader:
                    out = self.encoder.encode_batch(batch, return_step_embeddings=False)
                    g_emb = out["graph_embedding"].cpu()
                    a_emb = out["anchor_embedding"].cpu()

                    if not torch.isfinite(g_emb).all() or not torch.isfinite(a_emb).all():
                        all_finite = False
                    if g_emb.shape[1] != 64 or a_emb.shape[1] != 64:
                        all_64d = False

                    if not first_batch_checked:
                        first_batch_checked = True
                        out_repeat = self.encoder.encode_batch(batch, return_step_embeddings=False)
                        if not torch.equal(g_emb, out_repeat["graph_embedding"].cpu()):
                            deterministic_ok = False

                        perturbed = batch.clone()
                        perturbed.y = torch.full_like(batch.y, 12.5)
                        out_pert = self.encoder.encode_batch(perturbed, return_step_embeddings=False)
                        if not torch.equal(g_emb, out_pert["graph_embedding"].cpu()):
                            zero_leakage_perturbation_ok = False

                    emb_chunks.append(g_emb)
                    anchor_chunks.append(a_emb)
                    y_chunks.append(batch.y.view(-1).float().cpu())
                    window_ids.extend([str(w) for w in batch.window_id])
                    patient_ids.extend([str(p) for p in batch.patient_id])
                    timestamps.extend([str(ts) for ts in batch.timestamp])
                    split_labels.extend([str(s) for s in batch.split_label])

            emb_tensor = torch.cat(emb_chunks, dim=0)
            anchor_tensor = torch.cat(anchor_chunks, dim=0)
            y_tensor = torch.cat(y_chunks, dim=0)

            # Check 1-to-1 manifest alignment against Module 3
            if m3_manifest is not None:
                m3_sp = m3_manifest[m3_manifest["split_label"] == split].reset_index(drop=True)
                if len(m3_sp) != len(window_ids) or list(m3_sp["graph_id"].astype(str)) != window_ids:
                    manifest_aligned = False

            out_pt = os.path.join(emb_dir, f"{split}_embeddings.pt")
            rel_emb_file = os.path.relpath(out_pt, output_dir).replace("\\", "/")
            torch.save(
                {
                    "embeddings": emb_tensor,
                    "anchor_embeddings": anchor_tensor,
                    "y": y_tensor,
                    "window_id": window_ids,
                    "patient_id": patient_ids,
                    "timestamp": timestamps,
                    "split_label": split_labels,
                    "embedding_regime": self.encoder.embedding_regime,
                    "encoder_config": asdict(self.config),
                    "checkpoint_path": ckpt_path,
                },
                out_pt,
            )

            norms = torch.linalg.vector_norm(emb_tensor, dim=1).numpy()
            means = emb_tensor.mean(dim=1).numpy()
            stds = emb_tensor.std(dim=1).numpy()
            y_np = y_tensor.numpy()

            for i in range(len(window_ids)):
                manifest_rows.append({
                    "graph_id": window_ids[i],
                    "patient_id": patient_ids[i],
                    "prediction_timestamp": timestamps[i],
                    "split_label": split,
                    "embedding_dim": int(emb_tensor.shape[1]),
                    "embedding_regime": self.encoder.embedding_regime,
                    "l2_norm": round(float(norms[i]), 6),
                    "mean_val": round(float(means[i]), 6),
                    "std_val": round(float(stds[i]), 6),
                    "target_dose": round(float(y_np[i]), 4),
                    "embedding_file": rel_emb_file,
                    "embedding_index": i,
                })

            split_stats[split] = {
                "count": int(emb_tensor.shape[0]),
                "embedding_shape": list(emb_tensor.shape),
                "anchor_embedding_shape": list(anchor_tensor.shape),
                "embedding_regime": self.encoder.embedding_regime,
                "l2_norm_mean": round(float(np.mean(norms)), 4),
                "l2_norm_std": round(float(np.std(norms)), 4),
                "global_mean": round(float(emb_tensor.mean().item()), 6),
                "global_std": round(float(emb_tensor.std().item()), 6),
                "active_targets": int((y_np > 0.0).sum()),
                "file_path": out_pt,
            }
            print(
                f"  [OK] {split.upper()}: shape={tuple(emb_tensor.shape)} | "
                f"L2 mean={split_stats[split]['l2_norm_mean']:.4f} | -> {out_pt}",
                flush=True,
            )

        # Save embedding manifest CSV & JSON
        emb_manifest_csv = os.path.join(manifests_dir, "embedding_manifest.csv")
        if manifest_rows:
            with open(emb_manifest_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
                writer.writeheader()
                writer.writerows(manifest_rows)

        emb_manifest_json = os.path.join(manifests_dir, "embedding_manifest.json")
        with open(emb_manifest_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_embeddings": len(manifest_rows),
                    "embedding_dim": 64,
                    "embedding_regime": self.encoder.embedding_regime,
                    "checkpoint_path": ckpt_path,
                    "splits": {sp: d["count"] for sp, d in split_stats.items()},
                    "records": manifest_rows,
                },
                f,
            )

        overall_ok = all([all_finite, all_64d, manifest_aligned, zero_leakage_perturbation_ok, deterministic_ok])
        val_report = {
            "status": "PASS" if overall_ok else "FAIL",
            "total_embeddings": len(manifest_rows),
            "embedding_dim": 64,
            "embedding_regime": self.encoder.embedding_regime,
            "supports_edge_attr": self.encoder.supports_edge_attr,
            "checks": {
                "all_finite_tensors": all_finite,
                "exact_64_dim": all_64d,
                "manifest_1_to_1_aligned_with_module3": manifest_aligned,
                "target_label_perturbation_invariant": zero_leakage_perturbation_ok,
                "deterministic_eval_inference": deterministic_ok,
            },
        }
        val_path = os.path.join(val_dir, "embedding_validation.json")
        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(val_report, f, indent=2)

        stats = {
            "status": val_report["status"],
            "encoder_config": asdict(self.config),
            "total_parameters": self.encoder.count_parameters(),
            "checkpoint_path": ckpt_path,
            "supports_edge_attr": self.encoder.supports_edge_attr,
            "total_embeddings": len(manifest_rows),
            "splits": split_stats,
            "validation": val_report["checks"],
            "manifest_csv": emb_manifest_csv,
            "manifest_json": emb_manifest_json,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        stats_path = os.path.join(reports_dir, "module4_generation_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        return stats

"""
Module 5 Training, Evaluation, Leakage Auditing & Reporting Engine.

Consumes strictly corrected Module 3 PyG datasets (`data/module3_corrected/pyg/`)
and Module 4 GCNEncoder (`data/module4_corrected/models/gcn_encoder_init.pt`),
trains and evaluates all 6 architectures (LSTM, GRU, BiLSTM, GCN+LSTM, GCN+GRU,
GCN+BiLSTM), verifies end-to-end GCN gradient updates and zero target leakage,
performs weighted vs. unweighted loss ablation and an isolated unseen-patient
generalization check, and saves all artifacts under `data/module5_corrected/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from module2.ontology.schema_types import NodeType
from module3.data.graph_dataset import load_pyg_split
from module3.models.fusion_models import (
    GraphTemporalFusionModel,
    Module5ModelConfig,
    build_module5_model,
)

COHORT_2018_PIDS = {"559", "563", "570", "575", "588", "591"}
COHORT_2020_PIDS = {"540", "544", "552", "567", "584", "596"}


def set_reproducible_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PaperWeightedSmoothL1Loss(nn.Module):
    """
    Exact Paper Eq. (8)-(9) Weighted Smooth L1 Loss:
        L(y, y_hat) = (1 / B) * sum_i w_i * SmoothL1_beta(y_i - y_hat_i)
        where beta = 1.0, and w_i = pos_weight (default 5.0) if y_i > 0.0 else 1.0.
    """

    def __init__(self, pos_weight: float = 5.0, beta: float = 1.0):
        super().__init__()
        if pos_weight <= 0.0:
            raise ValueError(f"pos_weight must be positive; got {pos_weight}")
        self.pos_weight = float(pos_weight)
        self.beta = float(beta)
        self.base_loss = nn.SmoothL1Loss(beta=self.beta, reduction="none")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raw = self.base_loss(pred, target)
        weights = torch.where(
            target > 0.0,
            torch.full_like(target, self.pos_weight),
            torch.ones_like(target),
        )
        return (raw * weights).mean()


@dataclass
class Module5TrainConfig:
    batch_size: int = 64
    epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_factor: float = 0.5
    lr_patience: int = 2
    early_stopping_patience: int = 4
    pos_weight: float = 5.0
    beta: float = 1.0
    sampler_pos_weight: float = 1.0
    clip_grad_norm: float = 1.0
    seed: int = 42
    device: str = "cpu"


def compute_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patient_ids: Optional[List[str]] = None,
    event_threshold: float = 0.1,
) -> Dict[str, Any]:
    """Compute overall, subgroup, detection, quantile, and per-patient metrics in physical Units."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    n = len(yt)
    if n == 0:
        return {}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-12 else 0.0
    pearson_r = (
        float(np.corrcoef(yt, yp)[0, 1])
        if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12)
        else 0.0
    )

    active_mask = yt > 0.0
    zero_mask = ~active_mask

    active_mae = float(mean_absolute_error(yt[active_mask], yp[active_mask])) if np.any(active_mask) else 0.0
    active_rmse = float(np.sqrt(mean_squared_error(yt[active_mask], yp[active_mask]))) if np.any(active_mask) else 0.0
    zero_mae = float(mean_absolute_error(yt[zero_mask], yp[zero_mask])) if np.any(zero_mask) else 0.0
    zero_rmse = float(np.sqrt(mean_squared_error(yt[zero_mask], yp[zero_mask]))) if np.any(zero_mask) else 0.0

    yt_bin = (yt > 0.0).astype(int)
    yp_bin_01 = (yp >= event_threshold).astype(int)
    yp_bin_05 = (yp >= 0.5).astype(int)

    def _dist_stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        }

    residuals = yt - yp

    metrics: Dict[str, Any] = {
        "units": "Insulin Units (U)",
        "total_samples": int(n),
        "active_samples": int(np.sum(active_mask)),
        "zero_samples": int(np.sum(zero_mask)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "active_bolus_mae": active_mae,
        "active_bolus_rmse": active_rmse,
        "zero_bolus_mae": zero_mae,
        "zero_bolus_rmse": zero_rmse,
        "detection_threshold_0_1U": {
            "precision": float(precision_score(yt_bin, yp_bin_01, zero_division=0)),
            "recall": float(recall_score(yt_bin, yp_bin_01, zero_division=0)),
            "f1": float(f1_score(yt_bin, yp_bin_01, zero_division=0)),
        },
        "detection_threshold_0_5U": {
            "precision": float(precision_score(yt_bin, yp_bin_05, zero_division=0)),
            "recall": float(recall_score(yt_bin, yp_bin_05, zero_division=0)),
            "f1": float(f1_score(yt_bin, yp_bin_05, zero_division=0)),
        },
        "target_distribution": _dist_stats(yt),
        "prediction_distribution": _dist_stats(yp),
        "residual_distribution": _dist_stats(residuals),
        "mean_actual_active_dose": float(np.mean(yt[active_mask])) if np.any(active_mask) else 0.0,
        "mean_predicted_active_dose": float(np.mean(yp[active_mask])) if np.any(active_mask) else 0.0,
    }

    if patient_ids is not None and len(patient_ids) == n:
        pid_arr = np.asarray(patient_ids)
        per_patient: Dict[str, Dict[str, Any]] = {}
        for pid in sorted(set(patient_ids)):
            pm = pid_arr == pid
            pa = pm & active_mask
            per_patient[str(pid)] = {
                "cohort": "2018" if str(pid) in COHORT_2018_PIDS else "2020",
                "samples": int(np.sum(pm)),
                "active_samples": int(np.sum(pa)),
                "mae": float(mean_absolute_error(yt[pm], yp[pm])),
                "rmse": float(np.sqrt(mean_squared_error(yt[pm], yp[pm]))),
                "active_mae": float(mean_absolute_error(yt[pa], yp[pa])) if np.any(pa) else 0.0,
                "active_rmse": float(np.sqrt(mean_squared_error(yt[pa], yp[pa]))) if np.any(pa) else 0.0,
            }
        metrics["per_patient"] = per_patient

        for cname, cset in [("2018", COHORT_2018_PIDS), ("2020", COHORT_2020_PIDS)]:
            cm = np.isin(pid_arr, list(cset))
            ca = cm & active_mask
            if np.any(cm):
                metrics[f"cohort_{cname}"] = {
                    "samples": int(np.sum(cm)),
                    "active_samples": int(np.sum(ca)),
                    "mae": float(mean_absolute_error(yt[cm], yp[cm])),
                    "rmse": float(np.sqrt(mean_squared_error(yt[cm], yp[cm]))),
                    "active_mae": float(mean_absolute_error(yt[ca], yp[ca])) if np.any(ca) else 0.0,
                }

    return metrics


class Module5Pipeline:
    """Orchestrates end-to-end training, evaluation, ablation, and reporting for Module 5."""

    ALL_MODELS = ["lstm", "gru", "bilstm", "gcn_lstm", "gcn_gru", "gcn_bilstm"]

    def __init__(
        self,
        pyg_dir: str = os.path.join("data", "module3_corrected", "pyg"),
        gcn_init_ckpt: str = os.path.join("data", "module4_corrected", "models", "gcn_encoder_init.pt"),
        output_dir: str = os.path.join("data", "module5_corrected"),
        train_config: Optional[Module5TrainConfig] = None,
    ):
        self.pyg_dir = pyg_dir
        self.gcn_init_ckpt = gcn_init_ckpt
        self.output_dir = output_dir
        self.train_config = train_config or Module5TrainConfig()
        if self.train_config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.train_config.device if torch.cuda.is_available() else "cpu")

        for sub in ("models", "checkpoints", "training_history", "results", "plots", "reports", "validation"):
            os.makedirs(os.path.join(self.output_dir, sub), exist_ok=True)

    @staticmethod
    def assert_batch_zero_leakage(batch) -> None:
        if hasattr(batch, "node_types") and hasattr(batch, "x"):
            delta_tau = batch.x[:, 1]
            at_pred = torch.isclose(delta_tau, torch.tensor(0.0, device=delta_tau.device), atol=1e-4)
            is_bolus = batch.node_types == int(NodeType.BOLUS_INSULIN)
            leaked = at_pred & is_bolus
            if leaked.any():
                raise RuntimeError(f"FATAL LEAKAGE: {int(leaked.sum().item())} Bolus nodes at delta_tau=0.0!")

    @staticmethod
    def _make_train_loader(
        data_list: List[Data],
        batch_size: int,
        sampler_pos_weight: float,
        seed: int,
    ) -> DataLoader:
        gen = torch.Generator().manual_seed(seed)
        if sampler_pos_weight > 1.0 and len(data_list) > 0:
            weights = torch.tensor(
                [sampler_pos_weight if float(g.y.item()) > 0.0 else 1.0 for g in data_list],
                dtype=torch.float32,
            )
            sampler = torch.utils.data.WeightedRandomSampler(
                weights=weights,
                num_samples=len(data_list),
                replacement=True,
                generator=gen,
            )
            return DataLoader(data_list, batch_size=batch_size, sampler=sampler, num_workers=0)
        return DataLoader(data_list, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)

    def _train_and_eval_one(
        self,
        model_type: str,
        train_list: List[Data],
        val_list: List[Data],
        test_list: List[Data],
        train_cfg: Module5TrainConfig,
        run_tag: Optional[str] = None,
        save_artifacts: bool = True,
    ) -> Dict[str, Any]:
        tag = run_tag or model_type
        set_reproducible_seed(train_cfg.seed)

        model_cfg = Module5ModelConfig(model_type=model_type, seed=train_cfg.seed)
        init_ckpt = self.gcn_init_ckpt if ("gcn" in model_type and os.path.exists(self.gcn_init_ckpt)) else None
        model = build_module5_model(model_cfg, gcn_checkpoint_path=init_ckpt).to(self.device)

        is_gcn_model = isinstance(model, GraphTemporalFusionModel)
        init_gcn_conv1 = (
            model.gcn_encoder.conv1.lin.weight.detach().clone()
            if is_gcn_model
            else None
        )

        loss_fn = PaperWeightedSmoothL1Loss(pos_weight=train_cfg.pos_weight, beta=train_cfg.beta)
        optimizer = AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=train_cfg.lr_factor, patience=train_cfg.lr_patience
        )

        train_loader = self._make_train_loader(
            train_list, train_cfg.batch_size, train_cfg.sampler_pos_weight, train_cfg.seed
        )
        val_loader = DataLoader(val_list, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_list, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0)

        ckpt_path = os.path.join(self.output_dir, "checkpoints", f"{tag}_best.pt")
        best_val_loss = float("inf")
        best_val_metrics: Dict[str, Any] = {}
        patience_cnt = 0
        gcn_grad_verified = not is_gcn_model
        gcn_param_delta = 0.0

        history: Dict[str, List[Any]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
            "val_rmse": [],
            "val_r2": [],
            "val_active_mae": [],
            "val_pearson_r": [],
            "lr": [],
            "epoch_seconds": [],
        }

        print(f"\n[Module 5] Training {tag.upper()} | params={model.count_parameters():,} | device={self.device}", flush=True)
        for epoch in range(1, train_cfg.epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss_sum = 0.0
            tr_n = 0

            for step_i, batch in enumerate(train_loader):
                batch = batch.to(self.device)
                self.assert_batch_zero_leakage(batch)
                optimizer.zero_grad()

                preds = model(batch)
                y_true = batch.y.view(-1).float().to(self.device)
                loss = loss_fn(preds, y_true)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {tag} epoch {epoch} step {step_i}")

                loss.backward()
                if is_gcn_model and epoch == 1 and step_i == 0:
                    g1 = model.gcn_encoder.conv1.lin.weight.grad
                    g2 = model.gcn_encoder.conv2.lin.weight.grad
                    if g1 is None or g2 is None or float(g1.abs().sum()) == 0.0 or float(g2.abs().sum()) == 0.0:
                        raise RuntimeError(f"GCN encoder failed to receive non-zero gradients in {tag}!")
                    gcn_grad_verified = True

                if train_cfg.clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.clip_grad_norm)
                optimizer.step()

                tr_loss_sum += float(loss.item()) * len(y_true)
                tr_n += len(y_true)

            train_loss = tr_loss_sum / max(1, tr_n)
            val_loss, val_metrics, _, _, _, _, _ = self._evaluate_loader(model, val_loader, loss_fn)
            scheduler.step(val_loss)
            dt = round(time.time() - t0, 2)
            cur_lr = float(optimizer.param_groups[0]["lr"])

            history["epoch"].append(epoch)
            history["train_loss"].append(round(train_loss, 6))
            history["val_loss"].append(round(val_loss, 6))
            history["val_mae"].append(round(val_metrics["mae"], 5))
            history["val_rmse"].append(round(val_metrics["rmse"], 5))
            history["val_r2"].append(round(val_metrics["r2"], 5))
            history["val_active_mae"].append(round(val_metrics["active_bolus_mae"], 5))
            history["val_pearson_r"].append(round(val_metrics["pearson_r"], 5))
            history["lr"].append(cur_lr)
            history["epoch_seconds"].append(dt)

            print(
                f"  Ep {epoch:02d}/{train_cfg.epochs:02d} ({dt:.2f}s) | "
                f"tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_MAE={val_metrics['mae']:.3f}U | val_actMAE={val_metrics['active_bolus_mae']:.3f}U | "
                f"val_r={val_metrics['pearson_r']:+.3f} | lr={cur_lr:.6f}",
                flush=True,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_metrics = val_metrics
                patience_cnt = 0
                if save_artifacts:
                    model.save_checkpoint(ckpt_path)
            else:
                patience_cnt += 1
                if patience_cnt >= train_cfg.early_stopping_patience:
                    print(f"  -> Early stopping at epoch {epoch} (patience={train_cfg.early_stopping_patience})", flush=True)
                    break

        if save_artifacts and os.path.exists(ckpt_path):
            model.load_checkpoint(ckpt_path, map_location=str(self.device))

        if is_gcn_model and init_gcn_conv1 is not None:
            gcn_param_delta = float(
                torch.linalg.norm(model.gcn_encoder.conv1.lin.weight.detach() - init_gcn_conv1).item()
            )

        test_loss, test_metrics, yt_np, yp_np, wids, pids, tss = self._evaluate_loader(
            model, test_loader, loss_fn
        )

        if save_artifacts:
            hist_path = os.path.join(self.output_dir, "training_history", f"{tag}_history.json")
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": tag,
                        "model_type": model_type,
                        "parameters": model.count_parameters(),
                        "train_config": asdict(train_cfg),
                        "model_config": asdict(model_cfg),
                        "best_val_loss": float(best_val_loss),
                        "best_val_metrics": best_val_metrics,
                        "epochs_executed": len(history["epoch"]),
                        "gcn_grad_verified": gcn_grad_verified,
                        "gcn_conv1_weight_delta": round(gcn_param_delta, 6),
                        "history": history,
                    },
                    f,
                    indent=2,
                )

            pred_df = pd.DataFrame({
                "graph_id": wids,
                "patient_id": pids,
                "cohort": ["2018" if str(p) in COHORT_2018_PIDS else "2020" for p in pids],
                "prediction_timestamp": tss,
                "actual_bolus_dose": yt_np,
                "predicted_bolus_dose": yp_np,
                "residual": yt_np - yp_np,
                "abs_error": np.abs(yt_np - yp_np),
                "is_active_bolus": (yt_np > 0.0).astype(int),
            })
            pred_csv = os.path.join(self.output_dir, "results", f"{tag}_test_predictions.csv")
            pred_df.to_csv(pred_csv, index=False)

            metrics_json = os.path.join(self.output_dir, "results", f"{tag}_test_metrics.json")
            with open(metrics_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": tag,
                        "model_type": model_type,
                        "evaluation_protocol": "temporal_holdout_12_patients",
                        "parameters": model.count_parameters(),
                        "checkpoint_path": ckpt_path,
                        "test_loss": float(test_loss),
                        "best_val_loss": float(best_val_loss),
                        "gcn_grad_verified": gcn_grad_verified,
                        "gcn_conv1_weight_delta": round(gcn_param_delta, 6),
                        "metrics": test_metrics,
                        "predictions_csv": pred_csv,
                    },
                    f,
                    indent=2,
                )

            cfg_out = os.path.join(self.output_dir, "models", f"{tag}_config.json")
            with open(cfg_out, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": tag,
                        "model_config": asdict(model_cfg),
                        "train_config": asdict(train_cfg),
                        "parameters": model.count_parameters(),
                    },
                    f,
                    indent=2,
                )

        print(
            f"  [TEST {tag.upper()}] MAE={test_metrics['mae']:.3f}U | RMSE={test_metrics['rmse']:.3f}U | "
            f"R2={test_metrics['r2']:+.3f} | r={test_metrics['pearson_r']:+.3f} | "
            f"ActMAE={test_metrics['active_bolus_mae']:.3f}U | gcn_delta={gcn_param_delta:.4f}",
            flush=True,
        )
        return {
            "model_name": tag,
            "model_type": model_type,
            "parameters": model.count_parameters(),
            "checkpoint_path": ckpt_path if save_artifacts else None,
            "best_val_loss": float(best_val_loss),
            "best_val_metrics": best_val_metrics,
            "test_loss": float(test_loss),
            "test_metrics": test_metrics,
            "epochs_executed": len(history["epoch"]),
            "gcn_grad_verified": gcn_grad_verified,
            "gcn_conv1_weight_delta": round(gcn_param_delta, 6),
            "history": history,
        }

    def _evaluate_loader(
        self,
        model: nn.Module,
        loader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, List[str], List[str], List[str]]:
        model.eval()
        loss_sum = 0.0
        n_total = 0
        preds_all: List[np.ndarray] = []
        trues_all: List[np.ndarray] = []
        wids_all: List[str] = []
        pids_all: List[str] = []
        tss_all: List[str] = []

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                self.assert_batch_zero_leakage(batch)
                preds = model(batch)
                if not torch.isfinite(preds).all() or (preds < 0.0).any():
                    raise RuntimeError("Evaluation produced non-finite or negative bolus predictions!")
                y_true = batch.y.view(-1).float().to(self.device)
                loss = loss_fn(preds, y_true)
                loss_sum += float(loss.item()) * len(y_true)
                n_total += len(y_true)
                preds_all.append(preds.cpu().numpy())
                trues_all.append(y_true.cpu().numpy())
                if hasattr(batch, "window_id"):
                    wids_all.extend([str(w) for w in batch.window_id])
                if hasattr(batch, "patient_id"):
                    pids_all.extend([str(p) for p in batch.patient_id])
                if hasattr(batch, "timestamp"):
                    tss_all.extend([str(t) for t in batch.timestamp])

        yt_np = np.concatenate(trues_all) if trues_all else np.array([])
        yp_np = np.concatenate(preds_all) if preds_all else np.array([])
        metrics = compute_detailed_metrics(yt_np, yp_np, patient_ids=pids_all if pids_all else None)
        return loss_sum / max(1, n_total), metrics, yt_np, yp_np, wids_all, pids_all, tss_all

    def run_smoke_test(self, epochs: int = 2, max_train: int = 512, max_val: int = 256, max_test: int = 256) -> Dict[str, Any]:
        """Fast end-to-end smoke test on subsets of train/val/test before full training."""
        train_list = load_pyg_split(self.pyg_dir, "train")[:max_train]
        val_list = load_pyg_split(self.pyg_dir, "val")[:max_val]
        test_list = load_pyg_split(self.pyg_dir, "test")[:max_test]

        cfg = Module5TrainConfig(**asdict(self.train_config))
        cfg.epochs = epochs
        cfg.early_stopping_patience = epochs + 1

        results = {}
        for mtype in self.ALL_MODELS:
            results[mtype] = self._train_and_eval_one(
                mtype, train_list, val_list, test_list, cfg,
                run_tag=f"smoke_{mtype}", save_artifacts=False,
            )
        return {"status": "PASS", "models": {k: {"val_loss": v["best_val_loss"], "gcn_delta": v["gcn_conv1_weight_delta"]} for k, v in results.items()}}

    def run_full_experiment(
        self,
        run_unweighted_ablation: bool = True,
        run_unseen_patient_exp: bool = True,
    ) -> Dict[str, Any]:
        """Execute full 6-model temporal-holdout benchmark + weighted/unweighted ablation + unseen-patient check."""
        t0 = time.time()
        print("\n=== Loading Corrected Module 3 PyG Splits ===", flush=True)
        train_list = load_pyg_split(self.pyg_dir, "train")
        val_list = load_pyg_split(self.pyg_dir, "val")
        test_list = load_pyg_split(self.pyg_dir, "test")

        for _, g_list in [("train", train_list), ("val", val_list), ("test", test_list)]:
            for g in g_list[:100]:
                self.assert_batch_zero_leakage(g)

        benchmark_results: List[Dict[str, Any]] = []
        for mtype in self.ALL_MODELS:
            res = self._train_and_eval_one(
                mtype, train_list, val_list, test_list, self.train_config, save_artifacts=True
            )
            benchmark_results.append(res)

        comp_rows = []
        for r in benchmark_results:
            m = r["test_metrics"]
            comp_rows.append({
                "model_name": r["model_name"].upper(),
                "parameters": r["parameters"],
                "epochs_executed": r["epochs_executed"],
                "best_val_loss": round(r["best_val_loss"], 5),
                "test_loss": round(r["test_loss"], 5),
                "mae_U": round(m["mae"], 4),
                "rmse_U": round(m["rmse"], 4),
                "r2": round(m["r2"], 4),
                "pearson_r": round(m["pearson_r"], 4),
                "active_mae_U": round(m["active_bolus_mae"], 4),
                "active_rmse_U": round(m["active_bolus_rmse"], 4),
                "zero_mae_U": round(m["zero_bolus_mae"], 4),
                "f1_at_0_1U": round(m["detection_threshold_0_1U"]["f1"], 4),
                "precision_at_0_1U": round(m["detection_threshold_0_1U"]["precision"], 4),
                "recall_at_0_1U": round(m["detection_threshold_0_1U"]["recall"], 4),
                "gcn_conv1_delta": r["gcn_conv1_weight_delta"],
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_csv = os.path.join(self.output_dir, "results", "model_comparison_table.csv")
        comp_df.to_csv(comp_csv, index=False)

        with open(os.path.join(self.output_dir, "results", "model_comparison_summary.json"), "w", encoding="utf-8") as f:
            json.dump(comp_rows, f, indent=2)

        ablation_summary: Dict[str, Any] = {}
        if run_unweighted_ablation:
            print("\n=== Running Weighted vs. Unweighted Regression Ablation (GRU & GCN+GRU) ===", flush=True)
            unw_cfg = Module5TrainConfig(**asdict(self.train_config))
            unw_cfg.pos_weight = 1.0
            unw_cfg.sampler_pos_weight = 1.0
            for mtype in ("gru", "gcn_gru"):
                unw_res = self._train_and_eval_one(
                    mtype, train_list, val_list, test_list, unw_cfg,
                    run_tag=f"{mtype}_unweighted", save_artifacts=True,
                )
                w_res = next(r for r in benchmark_results if r["model_name"] == mtype)
                ablation_summary[mtype] = {
                    "weighted": {
                        "mae": w_res["test_metrics"]["mae"],
                        "rmse": w_res["test_metrics"]["rmse"],
                        "r2": w_res["test_metrics"]["r2"],
                        "pearson_r": w_res["test_metrics"]["pearson_r"],
                        "active_mae": w_res["test_metrics"]["active_bolus_mae"],
                        "mean_pred_active": w_res["test_metrics"]["mean_predicted_active_dose"],
                    },
                    "unweighted": {
                        "mae": unw_res["test_metrics"]["mae"],
                        "rmse": unw_res["test_metrics"]["rmse"],
                        "r2": unw_res["test_metrics"]["r2"],
                        "pearson_r": unw_res["test_metrics"]["pearson_r"],
                        "active_mae": unw_res["test_metrics"]["active_bolus_mae"],
                        "mean_pred_active": unw_res["test_metrics"]["mean_predicted_active_dose"],
                    },
                }
            with open(os.path.join(self.output_dir, "results", "weighted_vs_unweighted_ablation.json"), "w", encoding="utf-8") as f:
                json.dump(ablation_summary, f, indent=2)

        unseen_summary: Dict[str, Any] = {}
        if run_unseen_patient_exp:
            print("\n=== Running Separate Unseen-Patient Experiment (Holdout PIDs 591 & 596) ===", flush=True)
            held_pids = {"591", "596"}
            tr_seen = [g for g in train_list if str(g.patient_id) not in held_pids]
            va_seen = [g for g in val_list if str(g.patient_id) not in held_pids]
            te_unseen = [g for g in test_list if str(g.patient_id) in held_pids]
            unseen_res = self._train_and_eval_one(
                "gcn_gru", tr_seen, va_seen, te_unseen, self.train_config,
                run_tag="gcn_gru_unseen_p591_p596", save_artifacts=True,
            )
            unseen_summary = {
                "experiment_type": "separate_leave_two_patients_out_unseen_generalization",
                "held_out_test_patients": sorted(held_pids),
                "train_patients_count": 10,
                "train_graphs": len(tr_seen),
                "val_graphs": len(va_seen),
                "unseen_test_graphs": len(te_unseen),
                "metrics": unseen_res["test_metrics"],
            }
            with open(os.path.join(self.output_dir, "results", "unseen_patient_experiment.json"), "w", encoding="utf-8") as f:
                json.dump(unseen_summary, f, indent=2)

        val_audit = {
            "status": "PASS",
            "evaluation_protocol": "chronological_within_patient_temporal_holdout",
            "unseen_patient_generalization_claimed_on_primary": False,
            "all_gcn_encoders_received_gradients": all(
                r["gcn_grad_verified"] and r["gcn_conv1_weight_delta"] > 0.0
                for r in benchmark_results if "gcn" in r["model_name"]
            ),
            "gcn_weight_deltas": {
                r["model_name"]: r["gcn_conv1_weight_delta"]
                for r in benchmark_results if "gcn" in r["model_name"]
            },
            "splits": {"train": len(train_list), "val": len(val_list), "test": len(test_list)},
        }
        with open(os.path.join(self.output_dir, "validation", "leakage_and_stability_audit.json"), "w", encoding="utf-8") as f:
            json.dump(val_audit, f, indent=2)

        self._generate_plots(benchmark_results)

        summary = {
            "status": "PASS",
            "elapsed_seconds": round(time.time() - t0, 2),
            "comparison": comp_rows,
            "ablation": ablation_summary,
            "unseen_patient_experiment": unseen_summary,
            "validation": val_audit,
        }
        with open(os.path.join(self.output_dir, "reports", "module5_execution_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary

    def _generate_plots(self, benchmark_results: List[Dict[str, Any]]) -> None:
        plots_dir = os.path.join(self.output_dir, "plots")

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, r in zip(axes.flat, benchmark_results):
            h = r["history"]
            ax.plot(h["epoch"], h["train_loss"], label="Train Loss", marker="o", markersize=3)
            ax.plot(h["epoch"], h["val_loss"], label="Val Loss", marker="s", markersize=3)
            ax.set_title(r["model_name"].upper())
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Weighted Smooth L1")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Module 5 Training vs. Validation Loss Curves", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "training_curves.png"), dpi=150)
        plt.close(fig)

        names = [r["model_name"].upper() for r in benchmark_results]
        maes = [r["test_metrics"]["mae"] for r in benchmark_results]
        rmses = [r["test_metrics"]["rmse"] for r in benchmark_results]
        act_maes = [r["test_metrics"]["active_bolus_mae"] for r in benchmark_results]

        x = np.arange(len(names))
        w = 0.26
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x - w, maes, w, label="Overall MAE (U)")
        ax.bar(x, rmses, w, label="Overall RMSE (U)")
        ax.bar(x + w, act_maes, w, label="Active-Bolus MAE (U)")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Insulin Units (U)")
        ax.set_title("Module 5 Test Performance Comparison (Chronological Temporal Holdout)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, "model_comparison_mae_rmse.png"), dpi=150)
        plt.close(fig)

        best_gcn = min(
            [r for r in benchmark_results if "gcn" in r["model_name"]],
            key=lambda r: r["test_metrics"]["mae"],
        )
        pred_csv = os.path.join(self.output_dir, "results", f"{best_gcn['model_name']}_test_predictions.csv")
        if os.path.exists(pred_csv):
            df_p = pd.read_csv(pred_csv)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
            ax1.hist(df_p["residual"], bins=50, edgecolor="black", alpha=0.75)
            ax1.axvline(0.0, color="red", linestyle="--")
            ax1.set_title(f"{best_gcn['model_name'].upper()} Test Residuals (Actual - Pred)")
            ax1.set_xlabel("Residual (Units)")
            ax1.set_ylabel("Count")

            pp = best_gcn["test_metrics"].get("per_patient", {})
            pids = sorted(pp.keys())
            p_maes = [pp[p]["mae"] for p in pids]
            ax2.bar(pids, p_maes, color="teal", alpha=0.8)
            ax2.set_title(f"{best_gcn['model_name'].upper()} Per-Patient Test MAE (U)")
            ax2.set_xlabel("Patient ID")
            ax2.set_ylabel("MAE (U)")
            ax2.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, "residual_and_per_patient.png"), dpi=150)
            plt.close(fig)

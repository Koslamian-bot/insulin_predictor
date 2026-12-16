"""
Module 3 Corrected Pipeline Orchestrator:
NetworkX Clinical Knowledge Graph Construction -> Validation -> PyTorch Geometric Conversion.

Reads corrected Module 1 splits (`data/module1_corrected/processed/`) and writes all
versioned artifacts strictly under `data/module3_corrected/`, preserving baseline
`data/graphs/*.pt`, `data/models/*.pt`, and `data/results/*`.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import pickle
import time
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from module2.graph.nx_knowledge_graph import (
    CorrectedGraphValidator,
    CorrectedNetworkXGraphBuilder,
    CorrectedPyGConverter,
    CorrectedWindowSlicer,
)
from module2.ontology.ontology_parser import OntologyParser
from module2.ontology.schema_types import EdgeType, NodeType

logger = logging.getLogger(__name__)


def _sanitize_graph_for_graphml(G: nx.DiGraph) -> nx.DiGraph:
    """Return a copy of G with GraphML-compatible primitive attribute types (no None/bool lists)."""
    G_out = nx.DiGraph()
    for k, v in G.graph.items():
        if v is not None:
            G_out.graph[k] = str(v) if isinstance(v, (bool, list, dict)) else v
    for nid, attrs in G.nodes(data=True):
        clean_attrs = {k: ("" if v is None else v) for k, v in attrs.items()}
        G_out.add_node(nid, **clean_attrs)
    for u, v, edata in G.edges(data=True):
        clean_e = {k: ("" if val is None else val) for k, val in edata.items()}
        G_out.add_edge(u, v, **clean_e)
    return G_out


class CorrectedGraphPipeline:
    """
    End-to-end Module 3 orchestrator producing validated NetworkX graphs, PyG `.pt`
    datasets (`train.pt`, `val.pt`, `test.pt`), manifests, and validation logs under
    `data/module3_corrected/`.
    """

    def __init__(
        self,
        ontology_path: str = "diabetes_insulin_ontology.owl",
        scaler_params_path: str = os.path.join("data", "module1_corrected", "scalers", "scaler_params.json"),
        window_minutes: int = 120,
        step_minutes: int = 5,
        stride_minutes: int = 15,
        max_cgm_missing_steps: int = 6,
        include_all_bolus: bool = False,
    ):
        self.ontology_path = ontology_path
        self.scaler_params_path = scaler_params_path
        self.window_minutes = int(window_minutes)
        self.step_minutes = int(step_minutes)
        self.stride_minutes = int(stride_minutes)
        self.max_cgm_missing_steps = int(max_cgm_missing_steps)
        self.include_all_bolus = bool(include_all_bolus)

        self.ontology_parser = OntologyParser(ontology_path=ontology_path)
        self.slicer = CorrectedWindowSlicer(
            window_minutes=self.window_minutes,
            step_minutes=self.step_minutes,
            stride_minutes=self.stride_minutes,
            max_cgm_missing_steps=self.max_cgm_missing_steps,
            include_all_bolus=self.include_all_bolus,
        )
        self.builder = CorrectedNetworkXGraphBuilder(scaler_params_path=self.scaler_params_path)
        self.validator = CorrectedGraphValidator(
            expected_feature_dim=self.builder.feature_dim,
            expected_num_steps=self.slicer.window_steps,
        )

    @staticmethod
    def _save_nx_archive(nx_graphs: List[nx.DiGraph], archive_path: str) -> None:
        os.makedirs(os.path.dirname(archive_path), exist_ok=True)
        if archive_path.endswith(".pkl"):
            with open(archive_path, "wb") as f:
                pickle.dump(nx_graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            payload = [nx.node_link_data(G, edges="links") for G in nx_graphs]
            with gzip.open(archive_path, "wt", encoding="utf-8", compresslevel=1) as f:
                json.dump(payload, f)

    @staticmethod
    def load_nx_archive(archive_path: str) -> List[nx.DiGraph]:
        if archive_path.endswith(".pkl"):
            with open(archive_path, "rb") as f:
                return pickle.load(f)
        with gzip.open(archive_path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return [nx.node_link_graph(item, directed=True, multigraph=False, edges="links") for item in payload]

    def run_pilot(
        self,
        processed_dir: str = os.path.join("data", "module1_corrected", "processed"),
        output_dir: str = os.path.join("data", "module3_corrected"),
        patient_id: str = "559",
        split: str = "test",
        max_windows: int = 50,
    ) -> Dict[str, Any]:
        """
        Execute a small single-patient pilot (`patient_id`, `max_windows` windows) plus ensure
        an active-bolus + historical-bolus window is captured for manual inspection.
        """
        t0 = time.time()
        nx_samples_dir = os.path.join(output_dir, "networkx", "samples")
        val_dir = os.path.join(output_dir, "validation")
        os.makedirs(nx_samples_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        csv_path = os.path.join(processed_dir, f"canonical_{split}.csv")
        df = pd.read_csv(csv_path)
        df_p = df[df["patient_id"].astype(str) == str(patient_id)].reset_index(drop=True)

        pilot_nx: List[nx.DiGraph] = []
        pilot_pyg: List[Data] = []
        rejected = 0
        all_issues: List[Dict[str, Any]] = []
        sample_active_graph: Optional[nx.DiGraph] = None
        sample_hist_graph: Optional[nx.DiGraph] = None

        for w_slice in self.slicer.slice_dataframe(df_p, drop_invalid_cgm=True):
            G = self.builder.build_nx_graph(w_slice)
            pyg_data = CorrectedPyGConverter.to_pyg_data(G)
            ok, issues = self.validator.validate(G, pyg_data)
            if ok:
                if len(pilot_nx) < max_windows:
                    pilot_nx.append(G)
                    pilot_pyg.append(pyg_data)
                if sample_active_graph is None and G.graph.get("has_active_target"):
                    sample_active_graph = G
                if sample_hist_graph is None and G.graph.get("historical_bolus_count", 0) > 0:
                    sample_hist_graph = G
            else:
                rejected += 1
                all_issues.append({"window_id": w_slice.window_id, "issues": issues})

            if len(pilot_nx) >= max_windows and sample_active_graph is not None and sample_hist_graph is not None:
                break

        # Save pilot NetworkX archive & PyG batch
        pilot_nx_path = os.path.join(nx_samples_dir, f"pilot_{split}_patient_{patient_id}.json.gz")
        self._save_nx_archive(pilot_nx, pilot_nx_path)
        pilot_pyg_path = os.path.join(nx_samples_dir, f"pilot_{split}_patient_{patient_id}_pyg.pt")
        torch.save(pilot_pyg, pilot_pyg_path)

        exported_samples: Dict[str, Any] = {}
        for label, sg in [("active_target", sample_active_graph), ("historical_bolus", sample_hist_graph)]:
            if sg is not None:
                gml_path = os.path.join(nx_samples_dir, f"pilot_sample_{label}_p{patient_id}.graphml")
                json_path = os.path.join(nx_samples_dir, f"pilot_sample_{label}_p{patient_id}.json")
                nx.write_graphml(_sanitize_graph_for_graphml(sg), gml_path)
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(nx.node_link_data(sg, edges="links"), f, indent=2)
                exported_samples[label] = {
                    "window_id": sg.graph["window_id"],
                    "prediction_time": sg.graph["prediction_time"],
                    "nodes": sg.number_of_nodes(),
                    "edges": sg.number_of_edges(),
                    "target_dose": sg.graph["target_dose"],
                    "historical_bolus_count": sg.graph["historical_bolus_count"],
                    "graphml_path": gml_path,
                    "json_path": json_path,
                }

        node_counts = [g.number_of_nodes() for g in pilot_nx]
        edge_counts = [g.number_of_edges() for g in pilot_nx]

        # Test reload integrity
        reloaded_nx = self.load_nx_archive(pilot_nx_path)
        reloaded_pyg = torch.load(pilot_pyg_path, weights_only=False)
        reload_ok = (len(reloaded_nx) == len(pilot_nx)) and (len(reloaded_pyg) == len(pilot_pyg))

        pilot_report = {
            "status": "PASS" if (len(pilot_nx) > 0 and rejected == 0 and reload_ok) else "FAIL",
            "patient_id": str(patient_id),
            "split": split,
            "windows_validated": len(pilot_nx),
            "rejected_windows": rejected,
            "reload_verified": reload_ok,
            "node_stats": {
                "min": int(min(node_counts)) if node_counts else 0,
                "mean": float(np.mean(node_counts)) if node_counts else 0.0,
                "max": int(max(node_counts)) if node_counts else 0,
            },
            "edge_stats": {
                "min": int(min(edge_counts)) if edge_counts else 0,
                "mean": float(np.mean(edge_counts)) if edge_counts else 0.0,
                "max": int(max(edge_counts)) if edge_counts else 0,
            },
            "exported_samples": exported_samples,
            "issues": all_issues,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        pilot_val_path = os.path.join(val_dir, "pilot_validation.json")
        with open(pilot_val_path, "w", encoding="utf-8") as f:
            json.dump(pilot_report, f, indent=2)

        return pilot_report

    def run_full(
        self,
        processed_dir: str = os.path.join("data", "module1_corrected", "processed"),
        output_dir: str = os.path.join("data", "module3_corrected"),
        splits: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate validated NetworkX archives, PyG `.pt` splits (`train`, `val`, `test`),
        complete graph manifest, and statistics under `data/module3_corrected/`.
        """
        t0 = time.time()
        splits = splits or ["train", "val", "test"]

        nx_dir = os.path.join(output_dir, "networkx")
        pyg_dir = os.path.join(output_dir, "pyg")
        manifests_dir = os.path.join(output_dir, "manifests")
        val_dir = os.path.join(output_dir, "validation")
        reports_dir = os.path.join(output_dir, "reports")
        for d in (nx_dir, pyg_dir, manifests_dir, val_dir, reports_dir):
            os.makedirs(d, exist_ok=True)

        schema = self.ontology_parser.parse()

        manifest_rows: List[Dict[str, Any]] = []
        split_stats: Dict[str, Any] = {}
        patient_split_stats: Dict[str, Dict[str, Any]] = {}
        total_rejected = 0
        validation_failures: List[Dict[str, Any]] = []

        # Track edge/node breakdowns accurately
        global_edge_type_totals: Dict[str, int] = {et.name: 0 for et in EdgeType}
        global_node_type_totals: Dict[str, int] = {nt.name: 0 for nt in NodeType}

        for split in splits:
            csv_path = os.path.join(processed_dir, f"canonical_{split}.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"Missing corrected Module 1 split: {csv_path}")

            print(f"[Module 3] Processing split '{split}' from {csv_path} ...", flush=True)
            df = pd.read_csv(csv_path)

            pyg_list: List[Data] = []
            split_node_counts: List[int] = []
            split_edge_counts: List[int] = []
            split_targets: List[float] = []
            split_hist_bolus_graphs = 0
            split_rejected = 0
            split_edge_totals: Dict[str, int] = {et.name: 0 for et in EdgeType}
            split_node_totals: Dict[str, int] = {nt.name: 0 for nt in NodeType}
            patient_split_stats[split] = {}

            pyg_out_path = os.path.join(pyg_dir, f"{split}.pt")
            pyg_rel_path = os.path.relpath(pyg_out_path, output_dir).replace("\\", "/")

            for pid, df_p in df.groupby("patient_id", sort=False):
                pid_str = str(pid)
                p_nx_graphs: List[nx.DiGraph] = []
                p_node_counts: List[int] = []
                p_edge_counts: List[int] = []
                p_active_targets = 0
                p_hist_bolus = 0

                nx_archive_path = os.path.join(nx_dir, f"{split}_patient_{pid_str}_nx.pkl")
                nx_rel_path = os.path.relpath(nx_archive_path, output_dir).replace("\\", "/")

                for spec in self.slicer.iter_window_specs(df_p, drop_invalid_cgm=True):
                    G = self.builder.build_nx_graph_from_records(**spec)
                    pyg_data = CorrectedPyGConverter.to_pyg_data(G)
                    ok, issues = self.validator.validate(G, pyg_data)
                    if not ok:
                        split_rejected += 1
                        total_rejected += 1
                        if len(validation_failures) < 50:
                            validation_failures.append({"split": split, "window_id": spec["window_id"], "issues": issues})
                        continue

                    pyg_idx = len(pyg_list)
                    p_nx_graphs.append(G)
                    pyg_list.append(pyg_data)

                    n_nodes = G.number_of_nodes()
                    n_edges = G.number_of_edges()
                    target_val = float(pyg_data.y.item())
                    hist_cnt = int(G.graph.get("historical_bolus_count", 0))

                    split_node_counts.append(n_nodes)
                    split_edge_counts.append(n_edges)
                    split_targets.append(target_val)
                    p_node_counts.append(n_nodes)
                    p_edge_counts.append(n_edges)
                    if target_val > 0.0:
                        p_active_targets += 1
                    if hist_cnt > 0:
                        split_hist_bolus_graphs += 1
                        p_hist_bolus += 1

                    present_nt_names = sorted({attrs["node_type_name"] for _, attrs in G.nodes(data=True)})
                    for _, attrs in G.nodes(data=True):
                        nt_name = attrs["node_type_name"]
                        split_node_totals[nt_name] = split_node_totals.get(nt_name, 0) + 1
                        global_node_type_totals[nt_name] = global_node_type_totals.get(nt_name, 0) + 1
                    for _, _, edata in G.edges(data=True):
                        et_name = edata["edge_type_name"]
                        split_edge_totals[et_name] = split_edge_totals.get(et_name, 0) + 1
                        global_edge_type_totals[et_name] = global_edge_type_totals.get(et_name, 0) + 1

                    manifest_rows.append({
                        "graph_id": spec["window_id"],
                        "patient_id": pid_str,
                        "prediction_timestamp": spec["prediction_time_str"],
                        "split_label": split,
                        "num_nodes": n_nodes,
                        "num_edges": n_edges,
                        "feature_dim": self.builder.feature_dim,
                        "target_dose": round(target_val, 4),
                        "has_active_target": int(target_val > 0.0),
                        "historical_bolus_count": hist_cnt,
                        "sleep_steps_count": int(G.graph.get("sleep_steps_count", 0)),
                        "exercise_steps_count": int(G.graph.get("exercise_steps_count", 0)),
                        "node_types_present": "|".join(present_nt_names),
                        "nx_archive_file": nx_rel_path,
                        "pyg_file": pyg_rel_path,
                        "pyg_index": pyg_idx,
                    })

                self._save_nx_archive(p_nx_graphs, nx_archive_path)
                patient_split_stats[split][pid_str] = {
                    "graphs": len(p_nx_graphs),
                    "active_targets": p_active_targets,
                    "hist_bolus_graphs": p_hist_bolus,
                    "min_nodes": int(min(p_node_counts)) if p_node_counts else 0,
                    "mean_nodes": round(float(np.mean(p_node_counts)), 2) if p_node_counts else 0.0,
                    "max_nodes": int(max(p_node_counts)) if p_node_counts else 0,
                    "min_edges": int(min(p_edge_counts)) if p_edge_counts else 0,
                    "mean_edges": round(float(np.mean(p_edge_counts)), 2) if p_edge_counts else 0.0,
                    "max_edges": int(max(p_edge_counts)) if p_edge_counts else 0,
                }

            torch.save(pyg_list, pyg_out_path)
            active_cnt = sum(1 for y in split_targets if y > 0.0)
            split_stats[split] = {
                "total_graphs": len(pyg_list),
                "rejected_windows": split_rejected,
                "active_bolus_targets": active_cnt,
                "active_bolus_percentage": round(active_cnt / max(1, len(pyg_list)) * 100.0, 2),
                "graphs_with_historical_bolus": split_hist_bolus_graphs,
                "min_nodes": int(min(split_node_counts)) if split_node_counts else 0,
                "mean_nodes": round(float(np.mean(split_node_counts)), 2) if split_node_counts else 0.0,
                "max_nodes": int(max(split_node_counts)) if split_node_counts else 0,
                "min_edges": int(min(split_edge_counts)) if split_edge_counts else 0,
                "mean_edges": round(float(np.mean(split_edge_counts)), 2) if split_edge_counts else 0.0,
                "max_edges": int(max(split_edge_counts)) if split_edge_counts else 0,
                "node_totals_by_type": split_node_totals,
                "edge_totals_by_type": split_edge_totals,
                "pyg_file": pyg_out_path,
            }
            print(
                f"  [OK] {split.upper()}: {len(pyg_list):,} graphs | "
                f"nodes min/mean/max={split_stats[split]['min_nodes']}/{split_stats[split]['mean_nodes']}/{split_stats[split]['max_nodes']} | "
                f"edges min/mean/max={split_stats[split]['min_edges']}/{split_stats[split]['mean_edges']}/{split_stats[split]['max_edges']} | "
                f"active={active_cnt:,} ({split_stats[split]['active_bolus_percentage']:.2f}%)",
                flush=True,
            )

        # Save CSV & JSON Manifests
        manifest_csv_path = os.path.join(manifests_dir, "graph_manifest.csv")
        if manifest_rows:
            fieldnames = list(manifest_rows[0].keys())
            with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(manifest_rows)

        manifest_json_path = os.path.join(manifests_dir, "graph_manifest.json")
        manifest_meta = {
            "total_graphs": len(manifest_rows),
            "feature_dim": self.builder.feature_dim,
            "window_minutes": self.window_minutes,
            "step_minutes": self.step_minutes,
            "stride_minutes": self.stride_minutes,
            "include_all_bolus": self.include_all_bolus,
            "splits": {sp: d["total_graphs"] for sp, d in split_stats.items()},
            "graphs": manifest_rows,
        }
        with open(manifest_json_path, "w", encoding="utf-8") as f:
            json.dump(manifest_meta, f)

        # Global Node/Edge Summaries & Validation Report
        all_n = [r["num_nodes"] for r in manifest_rows]
        all_e = [r["num_edges"] for r in manifest_rows]
        summary = {
            "status": "PASS" if total_rejected == 0 and len(manifest_rows) > 0 else "WARN",
            "ontology_uri": schema.ontology_uri,
            "ontology_classes": len(schema.classes),
            "config": {
                "window_minutes": self.window_minutes,
                "step_minutes": self.step_minutes,
                "window_steps": self.slicer.window_steps,
                "stride_minutes": self.stride_minutes,
                "max_cgm_missing_steps": self.max_cgm_missing_steps,
                "include_all_bolus": self.include_all_bolus,
                "feature_dim": self.builder.feature_dim,
            },
            "overall": {
                "total_graphs": len(manifest_rows),
                "total_rejected_windows": total_rejected,
                "min_nodes": int(min(all_n)) if all_n else 0,
                "mean_nodes": round(float(np.mean(all_n)), 2) if all_n else 0.0,
                "max_nodes": int(max(all_n)) if all_n else 0,
                "min_edges": int(min(all_e)) if all_e else 0,
                "mean_edges": round(float(np.mean(all_e)), 2) if all_e else 0.0,
                "max_edges": int(max(all_e)) if all_e else 0,
                "node_totals_by_type": global_node_type_totals,
                "edge_totals_by_type": global_edge_type_totals,
            },
            "splits": split_stats,
            "per_patient": patient_split_stats,
            "manifest_csv": manifest_csv_path,
            "manifest_json": manifest_json_path,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        stats_path = os.path.join(reports_dir, "module3_generation_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        val_summary = {
            "status": "PASS" if total_rejected == 0 and len(manifest_rows) > 0 else "FAIL",
            "total_graphs_validated": len(manifest_rows),
            "rejected_windows": total_rejected,
            "zero_leakage_verified": total_rejected == 0,
            "sample_failures": validation_failures,
        }
        val_summary_path = os.path.join(val_dir, "validation_summary.json")
        with open(val_summary_path, "w", encoding="utf-8") as f:
            json.dump(val_summary, f, indent=2)

        return summary

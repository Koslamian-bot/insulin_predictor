"""
Preserved Legacy Views (Pre-Correction Archive: data/processed, data/graphs, data/models).

Maintained untouched in behavior so evaluators can toggle between the Legacy Baseline
Archive and the Validated Six-Module Corrected Pipeline (Modules 1-6).
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from demo.components.cards import render_kpi_card, render_leakage_badge
from demo.components.graph_visualizer import (
    audit_target_isolation,
    parse_pyg_to_network,
    render_vis_network_html,
)
from demo.components.timeline_chart import render_patient_timeline
from demo.data_loader import (
    get_dataset_metadata,
    get_raw_to_canonical_example,
    load_canonical_df,
    load_graph_split,
    load_quality_report,
)
from module2.ontology.schema_types import NODE_TYPE_TO_OWL_CLASS, NodeType


def render_legacy_page2() -> None:
    meta = get_dataset_metadata()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Patients", "12", "OhioT1DM Cohort", "#2563eb")
    with k2:
        render_kpi_card("Training Steps", f"{meta.get('train', {}).get('row_count', 130104):,}", "canonical_train.csv", "#10b981")
    with k3:
        render_kpi_card("Validation Steps", f"{meta.get('val', {}).get('row_count', 22951):,}", "canonical_val.csv", "#f59e0b")
    with k4:
        render_kpi_card("Test Steps", f"{meta.get('test', {}).get('row_count', 35925):,}", "canonical_test.csv", "#8b5cf6")

    tabs = st.tabs(["Patient Timeline Explorer", "Raw -> Canonical Transformation", "Feature Engineering", "Dataset Quality Report"])

    with tabs[0]:
        st.markdown("#### Multi-Modal Patient Physiological Timeline")
        split_sel = st.selectbox("Select Split to Explore", ["train", "val", "test"], index=0, key="leg_p2_split")
        df_split = load_canonical_df(split_sel, max_rows=1500)
        if not df_split.empty and "patient_id" in df_split.columns:
            available_patients = sorted(df_split["patient_id"].astype(str).unique())
            p_sel = st.selectbox("Select Patient ID", available_patients, index=0, key="leg_p2_pid")
            df_patient = df_split[df_split["patient_id"].astype(str) == str(p_sel)]
            min_ts = df_patient["timestamp"].min()
            max_ts = df_patient["timestamp"].max()
            start_val, end_val = st.slider(
                "Select Time Window Range",
                min_value=min_ts.to_pydatetime(),
                max_value=max_ts.to_pydatetime(),
                value=(min_ts.to_pydatetime(), min_ts.to_pydatetime() + pd.Timedelta(hours=24)),
                format="YYYY-MM-DD HH:mm",
                key="leg_p2_slider",
            )
            df_filtered = df_patient[(df_patient["timestamp"] >= start_val) & (df_patient["timestamp"] <= end_val)]
            show_hr = st.checkbox("Show Wearable Signals (Heart Rate)", value=False, key="leg_p2_hr")
            st.plotly_chart(render_patient_timeline(df_filtered, p_sel, show_wearables=show_hr), use_container_width=True)
        else:
            st.warning("No canonical data loaded for split.")

    with tabs[1]:
        st.markdown("#### Concrete Data Transformation Pipeline")
        ex = get_raw_to_canonical_example()
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**1. Raw Ingested XML Events**")
            st.code(f"{ex['raw_xml_glucose']}\n{ex['raw_xml_meal']}\n{ex['raw_xml_bolus']}", language="xml")
        with c2:
            st.markdown("**2. Canonical Ingestion Schema**")
            st.json(ex["canonical_events"])
        with c3:
            st.markdown("**3. Synchronized 5-min Grid Row**")
            st.json(ex["synchronized_5min_row"])

    with tabs[2]:
        df_feat_sample = load_canonical_df("train", max_rows=300)
        if not df_feat_sample.empty:
            cols_to_show = [c for c in ["timestamp", "cgm_glucose", "cgm_roc_15m", "iob_bilinear_decay", "target_current_bolus_dose"] if c in df_feat_sample.columns]
            st.dataframe(df_feat_sample[cols_to_show].head(10), use_container_width=True)

    with tabs[3]:
        st.markdown(load_quality_report())


def render_legacy_page3() -> None:
    split_choice = st.selectbox("Select Legacy Graph Split", ["train", "val", "test"], index=0, key="leg_p3_split")
    graph_list = load_graph_split(split_choice)
    if not graph_list:
        st.warning(f"No graph files found at `data/graphs/{split_choice}.pt`.")
        return

    total_graphs = len(graph_list)
    st.write(f"Loaded **{total_graphs}** legacy PyG graphs from `data/graphs/{split_choice}.pt`.")
    bolus_indices = [i for i, g in enumerate(graph_list) if float(g.y.item()) > 0]
    use_bolus_filter = st.checkbox("Jump to active bolus targets", value=bool(bolus_indices), key="leg_p3_bf")
    if use_bolus_filter and bolus_indices:
        selected_idx = st.selectbox(
            "Select Bolus Graph Index",
            bolus_indices,
            format_func=lambda idx: f"Graph #{idx} (Target: {graph_list[idx].y.item():.2f} U, Patient: {graph_list[idx].patient_id})",
            key="leg_p3_idx_sel",
        )
    else:
        selected_idx = st.slider("Select Graph Index", min_value=0, max_value=total_graphs - 1, value=0, key="leg_p3_slider")

    pyg_data = graph_list[selected_idx]
    audit_res = audit_target_isolation(pyg_data)
    render_leakage_badge(audit_res["is_leak_free"], audit_res["target_dose"], audit_res["bolus_nodes_at_zero_count"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Total Nodes |V|", str(pyg_data.num_nodes), "Typed entities in window", "#2563eb")
    with m2:
        render_kpi_card("Total Edges |E|", str(pyg_data.edge_index.shape[1]), "Sparse sequential links", "#10b981")
    with m3:
        render_kpi_card("Feature Matrix X", f"{list(pyg_data.x.shape)}", "15-dim feature vectors", "#8b5cf6")
    with m4:
        render_kpi_card("Target y", f"{audit_res['target_dose']:.2f} Units", "Bolus dose at time t", "#ef4444")

    g_tab1, g_tab2, g_tab3 = st.tabs(["Interactive Knowledge Graph", "120-Minute Window Anatomy", "Node Feature Inspector"])
    with g_tab1:
        nodes, edges = parse_pyg_to_network(pyg_data)
        components.html(render_vis_network_html(nodes, edges, height=580), height=600, scrolling=False)
    with g_tab2:
        st.write(f"**Window ID:** `{getattr(pyg_data, 'window_id', 'N/A')}` | **Patient:** `{getattr(pyg_data, 'patient_id', 'N/A')}` | **Timestamp:** `{getattr(pyg_data, 'timestamp', 'N/A')}`")
        if audit_res["historical_boluses"]:
            st.json(audit_res["historical_boluses"])
    with g_tab3:
        x_np = pyg_data.x.cpu().numpy()
        nt_np = pyg_data.node_types.cpu().numpy() if hasattr(pyg_data, "node_types") else np.zeros((pyg_data.num_nodes,))
        node_rows = [
            {
                "Node Index": i,
                "Ontology Class": NODE_TYPE_TO_OWL_CLASS.get(NodeType(int(nt_np[i])), NodeType(int(nt_np[i])).name),
                "Measured Value": float(x_np[i, 0]),
                "Relative Time (delta_tau)": float(x_np[i, 1]),
            }
            for i in range(pyg_data.num_nodes)
        ]
        st.dataframe(pd.DataFrame(node_rows), use_container_width=True)


def render_legacy_page6(base_dir: str) -> None:
    models_dir = os.path.join(base_dir, "data", "models")
    available_models = ["gcn_gru", "gcn_lstm", "gcn_bilstm", "lstm", "gru", "bilstm"]
    trained_models = [m for m in available_models if os.path.exists(os.path.join(models_dir, f"{m}_best.pt"))]

    if not trained_models:
        st.warning("No legacy checkpoints found in `data/models/`.")
        return

    @st.cache_resource
    def _get_legacy_model(m_name: str, ckpt_path: str):
        from module3.config import ModelConfig
        from module3.models import build_model
        cfg = ModelConfig(model_type=m_name)
        model = build_model(cfg)
        model.load_checkpoint(ckpt_path)
        model.eval()
        return model

    split_display = st.radio(
        "Select Legacy Partition:",
        [
            "Testing Split (5,623 Graphs)",
            "Validation Split (3,620 Graphs)",
            "Training Split (20,415 Graphs)",
        ],
        index=0,
        horizontal=True,
        key="leg_p6_split_radio",
    )
    split_map = {
        "Testing Split (5,623 Graphs)": "test",
        "Validation Split (3,620 Graphs)": "val",
        "Training Split (20,415 Graphs)": "train",
    }
    selected_split = split_map[split_display]
    graphs = load_graph_split(selected_split)
    if not graphs:
        st.error(f"No legacy graph files found for `{selected_split}` in `data/graphs/`.")
        return

    target_values = [float(g.y.item()) for g in graphs]
    active_bolus_indices = [i for i, v in enumerate(target_values) if v > 0.0]
    patient_ids = sorted(list({str(getattr(g, "patient_id", "Unknown")) for g in graphs}))

    c1, c2, c3 = st.columns(3)
    with c1:
        patient_filter = st.selectbox("Filter by Patient ID:", ["All Patients"] + patient_ids, index=0, key="leg_p6_pid")
    with c2:
        event_filter = st.selectbox(
            "Filter by Event Type:",
            ["Active Meal Bolus Events Only (> 0 Units)", "Zero-Dose Quiescent Windows (0 Units)", "All Windows"],
            index=0 if active_bolus_indices else 2,
            key="leg_p6_evt",
        )
    with c3:
        m_sel = st.selectbox("Legacy Model:", trained_models, index=0, key="leg_p6_msel")

    matching_indices = [
        i for i, g in enumerate(graphs)
        if (patient_filter == "All Patients" or str(getattr(g, "patient_id", "Unknown")) == patient_filter)
        and not (event_filter.startswith("Active") and target_values[i] <= 0)
        and not (event_filter.startswith("Zero") and target_values[i] > 0)
    ] or list(range(min(10, len(graphs))))

    selected_idx = st.selectbox(
        f"Choose Window ({len(matching_indices):,} matching)",
        matching_indices,
        format_func=lambda i: f"Sample #{i:05d} | Patient: {getattr(graphs[i], 'patient_id', 'Unknown')} | Actual: {graphs[i].y.item():.2f} U",
        key="leg_p6_idx",
    )
    pyg_sample = graphs[selected_idx]
    actual_y = float(pyg_sample.y.item())

    import torch
    from module3.data.graph_dataset import create_dataloader, extract_temporal_sequence_from_batch

    batch = next(iter(create_dataloader([pyg_sample], batch_size=1, shuffle=False)))
    primary_model = _get_legacy_model(m_sel, os.path.join(models_dir, f"{m_sel}_best.pt"))
    with torch.no_grad():
        if "gcn" in m_sel:
            pred_y = float(primary_model(batch).item())
        else:
            x_seq, _ = extract_temporal_sequence_from_batch(batch)
            pred_y = float(primary_model(x_seq).item())

    p1, p2, p3 = st.columns(3)
    with p1:
        render_kpi_card("Actual Bolus (y)", f"{actual_y:.2f} Units", "Ground truth", "#10b981")
    with p2:
        render_kpi_card("Predicted Bolus (ŷ)", f"{pred_y:.2f} Units", f"Legacy {m_sel.upper()}", "#2563eb")
    with p3:
        render_kpi_card("Absolute Error", f"{abs(actual_y - pred_y):.2f} Units", "|Actual - Predicted|", "#f59e0b")

    report_path = os.path.join(base_dir, "data", "reports", "module3_experiment_report.md")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            st.markdown(f.read())

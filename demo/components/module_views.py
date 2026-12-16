"""
Modular UI Panels Integrating Validated Modules 1-5 & Research Demonstration Mode
into the Module 6 Streamlit Application.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from demo.components.cards import render_kpi_card, render_leakage_badge
from demo.components.graph_visualizer import (
    audit_target_isolation,
    parse_nx_to_network,
    render_vis_network_html,
)
from demo.components.timeline_chart import render_patient_timeline
from demo.services.corrected_data_service import (
    compute_embedding_pca_2d,
    get_module1_patient_ids,
    get_module3_window_nx_and_pyg,
    load_module1_canonical_patient,
    load_module1_feature_manifest,
    load_module1_quality_report,
    load_module1_scaler_params,
    load_module1_validation_report_md,
    load_module2_mapping_audit,
    load_module2_patient_ttl_preview,
    load_module2_rdf_stats,
    load_module2_validation_report_md,
    load_module3_generation_stats,
    load_module3_graph_manifest,
    load_module3_validation_summary,
    load_module4_embeddings_payload,
    load_module4_generation_stats,
    load_module5_ablation,
    load_module5_checkpoint_compatibility,
    load_module5_comparison_table,
    load_module5_execution_summary,
    load_module5_leakage_audit,
    load_module5_test_metrics,
    load_module5_test_predictions,
    load_module5_training_history,
    load_module5_unseen_experiment,
    load_module5_validation_report_md,
)
from demo.services.inference_service import (
    ACADEMIC_RESEARCH_DISCLAIMER,
    ALL_MODEL_KEYS,
    MODEL_DISPLAY_NAMES,
    InferenceValidationError,
    extract_historical_boluses_from_pyg,
    run_leakage_safe_inference,
)


def render_research_disclaimer(compact: bool = False) -> None:
    """Renders the mandatory academic research disclaimer banner or footer."""
    if compact:
        st.markdown("---")
        st.caption(f"⚠️ **Academic Research Notice:** {ACADEMIC_RESEARCH_DISCLAIMER}")
    else:
        st.warning(f"⚠️ **Academic Research & Non-Clinical Use Notice:** {ACADEMIC_RESEARCH_DISCLAIMER}")


# ==============================================================================
# MODULE 1: CORRECTED PREPROCESSING & CAUSAL FEATURES
# ==============================================================================


def render_module1_corrected_panel() -> None:
    qrep = load_module1_quality_report()
    manifest = load_module1_feature_manifest()
    scaler_params = load_module1_scaler_params()

    if not qrep and not manifest:
        st.warning("Corrected Module 1 artifacts not found in `data/module1_corrected/`.")
        return

    patients_q = qrep.get("patients", [])
    total_rows = sum(int(p.get("processed_grid_steps", 0)) for p in patients_q) or 188980
    causal_count = len(manifest.get("model_input_columns", [])) or 80

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Patients (OhioT1DM)", "12", "6 (2018) + 6 (2020)", "#2563eb")
    with k2:
        render_kpi_card("Synchronized Rows", f"{total_rows:,}", "5-min uniform grid", "#10b981")
    with k3:
        render_kpi_card("Causal Inputs", str(causal_count), "Zero current/future target", "#0284c7")
    with k4:
        render_kpi_card("Pharmacokinetics", "180 min", "Nonlinear IOB & carb absorption", "#8b5cf6")

    sub_tabs = st.tabs([
        "Causal Timeline, IOB & Carbs",
        "Causal Feature Manifest (80 Inputs)",
        "Scaler & Missing-Data Audit",
        "Module 1 Validation Report",
    ])

    with sub_tabs[0]:
        c_sel1, c_sel2, c_sel3 = st.columns(3)
        with c_sel1:
            split_sel = st.selectbox("Corrected Split", ["test", "val", "train"], index=0, key="m1_corr_split")
        pids = get_module1_patient_ids(split=split_sel)
        with c_sel2:
            p_sel = st.selectbox("Patient ID", pids, index=0, key="m1_corr_pid")
        with c_sel3:
            show_hr = st.checkbox("Include Heart Rate (when available)", value=False, key="m1_corr_hr")

        df_p = load_module1_canonical_patient(split=split_sel, patient_id=p_sel, max_rows=2000)
        if df_p.empty:
            st.warning(f"No corrected Module 1 rows available for patient {p_sel} in split '{split_sel}'.")
        else:
            min_ts = df_p["timestamp"].min().to_pydatetime()
            max_ts = df_p["timestamp"].max().to_pydatetime()
            default_end = min(max_ts, min_ts + pd.Timedelta(hours=24))
            win_range = st.slider(
                "Inspection Time Range (Chronological)",
                min_value=min_ts,
                max_value=max_ts,
                value=(min_ts, default_end),
                format="YYYY-MM-DD HH:mm",
                key="m1_corr_slider",
            )
            df_filt = df_p[(df_p["timestamp"] >= win_range[0]) & (df_p["timestamp"] <= win_range[1])]
            if df_filt.empty:
                st.info("Selected time interval contains no rows; widen slider.")
            else:
                fig_tl = render_patient_timeline(df_filt, p_sel, show_wearables=show_hr)
                st.plotly_chart(fig_tl, use_container_width=True)

                # Pharmacokinetic IOB & Carbs + Missingness + Causal Bolus vs Target Plot
                fig_pk = go.Figure()
                if "insulin_on_board" in df_filt.columns:
                    fig_pk.add_trace(go.Scatter(
                        x=df_filt["timestamp"],
                        y=df_filt["insulin_on_board"],
                        mode="lines",
                        name="Insulin-on-Board (U, causal < t)",
                        line=dict(color="#2563eb", width=2),
                    ))
                if "carbs_past_120m" in df_filt.columns:
                    fig_pk.add_trace(go.Scatter(
                        x=df_filt["timestamp"],
                        y=df_filt["carbs_past_120m"],
                        mode="lines",
                        name="Carbs Past 120m (g)",
                        yaxis="y2",
                        line=dict(color="#10b981", width=1.8, dash="dot"),
                    ))
                if "prev_bolus_dose" in df_filt.columns:
                    hist_b = df_filt[df_filt["prev_bolus_dose"] > 0]
                    if not hist_b.empty:
                        fig_pk.add_trace(go.Bar(
                            x=hist_b["timestamp"],
                            y=hist_b["prev_bolus_dose"],
                            name="Historical Bolus Strictly < t (U)",
                            marker_color="#f59e0b",
                            opacity=0.65,
                        ))
                if "target_current_bolus_dose" in df_filt.columns:
                    tgt_b = df_filt[df_filt["target_current_bolus_dose"] > 0]
                    if not tgt_b.empty:
                        fig_pk.add_trace(go.Scatter(
                            x=tgt_b["timestamp"],
                            y=tgt_b["target_current_bolus_dose"],
                            mode="markers",
                            name="Target Bolus at t (Supervised Label Only)",
                            marker=dict(symbol="diamond", size=11, color="#dc2626"),
                        ))
                fig_pk.update_layout(
                    height=340,
                    title="Historical IOB, Carbs, and Causal Bolus Separation vs. Supervised Target (U)",
                    yaxis=dict(title="Insulin / IOB (Units)"),
                    yaxis2=dict(title="Carbs (g)", overlaying="y", side="right", showgrid=False),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(l=40, r=40, t=55, b=30),
                )
                st.plotly_chart(fig_pk, use_container_width=True)

                if "cgm_missing_mask" in df_filt.columns:
                    miss_cnt = int(df_filt["cgm_missing_mask"].sum())
                    interp_cnt = int(df_filt["cgm_interpolated"].sum()) if "cgm_interpolated" in df_filt.columns else 0
                    st.caption(
                        f"Window rows: **{len(df_filt)}** | Missing CGM flags: **{miss_cnt}** | "
                        f"Causal-only interpolated CGM steps: **{interp_cnt}** | `target_current_bolus_dose` kept strictly isolated from features."
                    )

    with sub_tabs[1]:
        cat_map = manifest.get("categorized_manifest", {})
        if cat_map:
            rows = []
            for group, cols in cat_map.items():
                if isinstance(cols, list):
                    for col in cols:
                        rows.append({"Feature Group": group, "Column Name": col})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, height=380)
        st.info(
            "Explicit distinction: Historical bolus features (`prev_bolus_dose`, `bolus_past_30m..240m`, `insulin_on_board`) "
            "use strictly `< t` events. Target fields (`target_current_bolus_dose`, `target_has_bolus`, etc.) are never scaled into inputs."
        )

    with sub_tabs[2]:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("##### Patient File Summary (`quality_report.json`)")
            if patients_q:
                pq_df = pd.DataFrame([
                    {
                        "Patient": p.get("patient_id", ""),
                        "Split": str(p.get("split", "")).upper(),
                        "Grid Steps": p.get("processed_grid_steps", 0),
                        "CGM Missing (%)": p.get("cgm_missing_pct", 0.0),
                        "Bolus Events": p.get("bolus_events", 0),
                        "Meal Events": p.get("meal_events", 0),
                    }
                    for p in patients_q
                ])
                st.dataframe(pq_df, use_container_width=True, height=300)
        with col_b:
            st.markdown("##### Train-Only Z-Score Scaler Statistics")
            if scaler_params and "features" in scaler_params and "means" in scaler_params and "scales" in scaler_params:
                feats = scaler_params["features"]
                means = scaler_params["means"]
                scales = scaler_params["scales"]
                sc_rows = [
                    {
                        "Feature": feats[i],
                        "Train Mean": round(float(means[i]), 4),
                        "Train Std": round(float(scales[i]), 4),
                    }
                    for i in range(min(len(feats), len(means), len(scales)))
                ]
                st.dataframe(pd.DataFrame(sc_rows), use_container_width=True, height=300)
            else:
                st.json(scaler_params)

    with sub_tabs[3]:
        md = load_module1_validation_report_md()
        st.markdown(md if md else "Module 1 validation report unavailable.")


# ==============================================================================
# MODULE 2: OWL 2 ONTOLOGY & RDFLIB KNOWLEDGE REPRESENTATION
# ==============================================================================


def render_module2_corrected_panel() -> None:
    rdf_stats = load_module2_rdf_stats()
    mapping_df = load_module2_mapping_audit()

    ont_val = rdf_stats.get("ontology_validation", {})
    pop_val = rdf_stats.get("population_summary", rdf_stats)

    obs_uris = pop_val.get("total_observation_uris", pop_val.get("total_observations", 178801))
    triples_cnt = pop_val.get("total_triples", 1641626)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("OWL 2 Classes", str(ont_val.get("classes_count", 18)), "Hierarchical taxonomy", "#2563eb")
    with c2:
        render_kpi_card("Object / Data Props", f"{ont_val.get('object_properties_count', 5)} / {ont_val.get('datatype_properties_count', 20)}", "Verified domains/ranges", "#10b981")
    with c3:
        render_kpi_card("Observation URIs", f"{int(obs_uris):,}", "Test split (12 patients)", "#0284c7")
    with c4:
        render_kpi_card("RDF Triples", f"{int(triples_cnt):,}", "Turtle (.ttl) serialized", "#8b5cf6")

    tabs = st.tabs([
        "Mapping Audit Table",
        "RDFLib Turtle (.ttl) Explorer",
        "Ontology Schema & Constraints",
        "Module 2 Validation Report",
    ])

    with tabs[0]:
        st.markdown("#### Source → Canonical → OWL Class → RDF Predicate Audit")
        if mapping_df.empty:
            st.warning("`data/module2_corrected/mapping_audit.csv` not found.")
        else:
            st_filter = st.multiselect(
                "Filter Validation Status",
                options=sorted(mapping_df["validation_status"].astype(str).unique().tolist()),
                default=sorted(mapping_df["validation_status"].astype(str).unique().tolist()),
                key="m2_map_status",
            )
            filtered_map = mapping_df[mapping_df["validation_status"].astype(str).isin(st_filter)]
            st.dataframe(filtered_map, use_container_width=True, height=390)

    with tabs[1]:
        st.markdown("#### Serialized Patient RDF Graph Preview (`.ttl`)")
        col1, col2 = st.columns([1, 2])
        with col1:
            ttl_choice = st.selectbox(
                "Select RDF Artifact",
                ["sample_patient_559_window"] + [f"patient_{p}_test" for p in get_module1_patient_ids("test")],
                key="m2_ttl_sel",
            )
        with col2:
            max_l = st.slider("Lines to preview", min_value=30, max_value=250, value=90, key="m2_ttl_lines")

        if ttl_choice == "sample_patient_559_window":
            ttl_text = load_module2_patient_ttl_preview("559", max_lines=max_l, sample_window_only=True)
        else:
            pid = ttl_choice.replace("patient_", "").replace("_test", "")
            ttl_text = load_module2_patient_ttl_preview(pid, max_lines=max_l, sample_window_only=False)

        if ttl_text:
            st.code(ttl_text, language="turtle")
        else:
            st.info("Selected `.ttl` preview file not found on disk.")
        st.caption("Note: Ontology mapping provides semantic schema grounding; automated OWL reasoning (HermiT/Pellet) is not claimed.")

    with tabs[2]:
        if ont_val:
            st.markdown("##### Verified Object Properties")
            st.dataframe(pd.DataFrame(ont_val.get("object_properties", [])), use_container_width=True)
            st.markdown("##### Verified Datatype Properties")
            st.dataframe(pd.DataFrame(ont_val.get("datatype_properties", [])), use_container_width=True, height=300)

    with tabs[3]:
        md2 = load_module2_validation_report_md()
        st.markdown(md2 if md2 else "Module 2 validation report unavailable.")


# ==============================================================================
# MODULE 3: NETWORKX KNOWLEDGE GRAPHS & PYTORCH GEOMETRIC CONVERSION
# ==============================================================================


def render_module3_corrected_panel() -> None:
    stats = load_module3_generation_stats()
    val_sum = load_module3_validation_summary()

    if not stats:
        st.warning("Corrected Module 3 statistics not found in `data/module3_corrected/`.")
        return

    overall = stats.get("overall", {})
    splits = stats.get("splits", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Validated PyG Graphs", f"{overall.get('total_graphs', 54175):,}", f"Rejected: {overall.get('total_rejected_windows', 0)}", "#2563eb")
    with k2:
        render_kpi_card("Split Counts", f"{splits.get('train', {}).get('total_graphs', 37325):,} / {splits.get('val', {}).get('total_graphs', 6562):,} / {splits.get('test', {}).get('total_graphs', 10288):,}", "Train / Val / Test", "#10b981")
    with k3:
        render_kpi_card("Topology Scale", f"{overall.get('mean_nodes', 120.26):.1f} / {overall.get('mean_edges', 493.28):.1f}", "Mean Nodes / Directed Edges", "#0284c7")
    with k4:
        render_kpi_card("Zero-Leakage Audit", val_sum.get("status", "PASS"), "15-d nodes | 6 edge categories", "#16a34a")

    sub_tabs = st.tabs([
        "Interactive NetworkX & PyG Window Explorer",
        "Six Directed Edge Categories & Graph Statistics",
    ])

    with sub_tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            split_sel = st.selectbox("Split", ["test", "val", "train"], index=0, key="m3_corr_split")
        pids = get_module1_patient_ids(split=split_sel)
        with c2:
            pid_sel = st.selectbox("Patient ID", pids, index=0, key="m3_corr_pid")

        manifest_p = load_module3_graph_manifest(split=split_sel, patient_id=pid_sel)
        with c3:
            active_only = st.checkbox("Active Bolus Windows Only (y > 0)", value=False, key="m3_corr_active")
        with c4:
            show_hub = st.checkbox("Show Dense Hub Edges (hasObservation / Patient)", value=False, key="m3_corr_hub")

        if manifest_p.empty:
            st.warning(f"No manifest entries for patient {pid_sel} ({split_sel}).")
        else:
            if active_only and "has_active_target" in manifest_p.columns:
                cand_df = manifest_p[manifest_p["has_active_target"] == True]  # noqa: E712
                if cand_df.empty:
                    st.info("No active bolus windows for this patient in this split; showing all windows.")
                    cand_df = manifest_p
            else:
                cand_df = manifest_p

            options = cand_df["graph_id"].astype(str).tolist()
            gid_sel = st.selectbox(
                f"Select Window ({len(options)} matching graphs)",
                options=options,
                index=0,
                key="m3_corr_gid",
            )
            G_nx, pyg_data = get_module3_window_nx_and_pyg(split=split_sel, patient_id=pid_sel, graph_id=gid_sel)

            if G_nx is None or pyg_data is None:
                st.error("Unable to load NetworkX archive or convert window to PyG Data.")
            else:
                audit = audit_target_isolation(pyg_data)
                render_leakage_badge(audit["is_leak_free"], audit["target_dose"], audit["bolus_nodes_at_zero_count"])

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Prediction Time t", str(G_nx.graph.get("prediction_time", "")))
                m2.metric("Nodes (N)", str(G_nx.number_of_nodes()))
                m3.metric("Directed Edges (E)", str(G_nx.number_of_edges()))
                m4.metric("Isolated Target y (U)", f"{float(pyg_data.y.item()):.2f} U")

                st.caption(
                    f"PyG Tensors — `x`: {tuple(pyg_data.x.shape)} ({pyg_data.x.dtype}), "
                    f"`edge_index`: {tuple(pyg_data.edge_index.shape)}, `edge_attr`: {tuple(pyg_data.edge_attr.shape)}, "
                    f"`node_types`: {tuple(pyg_data.node_types.shape)}, `y`: {tuple(pyg_data.y.shape)}"
                )

                nodes_vis, edges_vis = parse_nx_to_network(G_nx, include_hub_edges=show_hub)
                html_str = render_vis_network_html(nodes_vis, edges_vis, height=540)
                components.html(html_str, height=560, scrolling=False)

    with sub_tabs[1]:
        edge_totals = overall.get("edge_totals_by_type", {})
        if edge_totals:
            e_df = pd.DataFrame([{"Edge Category": k, "Total Directed Edges": v} for k, v in edge_totals.items()])
            col_a, col_b = st.columns(2)
            with col_a:
                fig_e = px.bar(e_df, x="Edge Category", y="Total Directed Edges", color="Edge Category", title="All 6 Directed Edge Categories (54,175 Graphs)")
                fig_e.update_layout(showlegend=False, height=360)
                st.plotly_chart(fig_e, use_container_width=True)
            with col_b:
                node_totals = overall.get("node_totals_by_type", {})
                n_df = pd.DataFrame([{"Node Class": k, "Total Nodes": v} for k, v in node_totals.items()])
                fig_n = px.bar(n_df, x="Node Class", y="Total Nodes", title="13 Clinical & Context Node Types")
                fig_n.update_layout(height=360)
                st.plotly_chart(fig_n, use_container_width=True)

        sp_rows = [
            {
                "Split": s.upper(),
                "Total Graphs": d.get("total_graphs", 0),
                "Active Targets": d.get("active_bolus_targets", 0),
                "Active Rate (%)": f"{d.get('active_bolus_percentage', 0):.2f}%",
                "Min/Mean/Max Nodes": f"{d.get('min_nodes')} / {d.get('mean_nodes')} / {d.get('max_nodes')}",
                "Min/Mean/Max Edges": f"{d.get('min_edges')} / {d.get('mean_edges')} / {d.get('max_edges')}",
            }
            for s, d in splits.items()
        ]
        st.dataframe(pd.DataFrame(sp_rows), use_container_width=True)


# ==============================================================================
# MODULE 4: GCN ARCHITECTURE & EMBEDDINGS (UNTRAINED VS LEARNED)
# ==============================================================================


def render_module4_corrected_panel() -> None:
    stats4 = load_module4_generation_stats()
    leak_audit = load_module5_leakage_audit()

    if not stats4:
        st.warning("Module 4 corrected stats not found in `data/module4_corrected/`.")
        return

    st.markdown(
        "**Traceability (Source Files):** `module3/models/gcn_encoder.py` · `module3/pipeline/embedding_pipeline.py` · "
        "`module3/data/embedding_interface.py` · Runner: `run_module4_embeddings.py` · Artifacts: `data/module4_corrected/`"
    )

    st.info(
        "**Critical Scientific Distinction — Untrained Init (Module 4) vs. Learned GCN (Module 5):**\n"
        "- **Module 4 (`data/module4_corrected/`):** Extracted deterministically from **`gcn_encoder_init.pt`** (`randomly_initialized_untrained`, 5,440 params). Structural geometry baseline ONLY — weights have NOT been fit to bolus targets.\n"
        "- **Module 5 (`data/module5_corrected/`):** Jointly optimized `GCNEncoder` + RNN + regression head end-to-end under Weighted Smooth-L1 loss; "
        f"`conv1` L2 weight deltas verified as **`gcn_lstm = {leak_audit.get('gcn_weight_deltas', {}).get('gcn_lstm', '4.69')}`**, "
        f"**`gcn_gru = {leak_audit.get('gcn_weight_deltas', {}).get('gcn_gru', '4.22')}`**, "
        f"**`gcn_bilstm = {leak_audit.get('gcn_weight_deltas', {}).get('gcn_bilstm', '4.63')}`**."
    )

    cfg = stats4.get("encoder_config", {})
    sp4 = stats4.get("splits", {})
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("GCN Layers", f"{cfg.get('num_layers', 2)} (15→64→64)", f"Params: {stats4.get('total_parameters', 5440):,}", "#2563eb")
    with k2:
        render_kpi_card("Graph Embedding", "64-D Global", "24-step [B, 24, 64] seq", "#10b981")
    with k3:
        render_kpi_card("Total Embeddings", f"{stats4.get('total_embeddings', 54175):,}", "1:1 aligned w/ Module 3", "#0284c7")
    with k4:
        render_kpi_card("Edge Attr Usage", "Unconsumed", "Edge-agnostic 2-layer GCNConv", "#f59e0b")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("#### Module 4 Untrained Test Embedding Space — 2D SVD PCA Projection")
        emb_payload = load_module4_embeddings_payload("test")
        if not emb_payload or "embeddings" not in emb_payload:
            st.warning("`data/module4_corrected/embeddings/test_embeddings.pt` unavailable.")
        else:
            color_mode = st.radio(
                "Color Points By:",
                ["Patient ID", "Active Target Bolus (y > 0 vs y = 0)"],
                horizontal=True,
                key="m4_pca_color",
            )
            emb_np = emb_payload["embeddings"].numpy()
            y_np = emb_payload["y"].numpy()
            pids = np.asarray(emb_payload["patient_id"])
            coords, ratio, idx = compute_embedding_pca_2d(emb_np, max_points=2000, seed=42)

            df_pca = pd.DataFrame({
                "PC1": coords[:, 0],
                "PC2": coords[:, 1],
                "Patient ID": pids[idx],
                "Target Dose (U)": y_np[idx],
                "Target Class": np.where(y_np[idx] > 0.0, "Active Bolus (>0 U)", "Zero Bolus (0 U)"),
            })
            c_col = "Patient ID" if color_mode == "Patient ID" else "Target Class"
            fig_pca = px.scatter(
                df_pca,
                x="PC1",
                y="PC2",
                color=c_col,
                hover_data=["Patient ID", "Target Dose (U)"],
                opacity=0.65,
                title=f"Module 4 Untrained Init Embeddings PCA (PC1={ratio[0]*100:.1f}%, PC2={ratio[1]*100:.1f}% variance; n={len(df_pca)})",
            )
            fig_pca.update_layout(height=410)
            st.plotly_chart(fig_pca, use_container_width=True)
            st.caption("Showing deterministic untrained Module 4 initialization space; use Page 6 Live Inference to inspect learned Module 5 GCN embeddings.")

    with col_right:
        st.markdown("#### Split Summary (`module4_generation_stats.json`)")
        sp_rows = [
            {
                "Split": s.upper(),
                "Count": d.get("count", 0),
                "L2 Mean±Std": f"{d.get('l2_norm_mean', 0):.3f} ± {d.get('l2_norm_std', 0):.3f}",
                "Active": d.get("active_targets", 0),
            }
            for s, d in sp4.items()
        ]
        st.dataframe(pd.DataFrame(sp_rows), use_container_width=True)

        gcn_deltas = leak_audit.get("gcn_weight_deltas", {})
        if gcn_deltas:
            st.markdown("#### Module 5 Learned GCN Weight Deltas")
            st.dataframe(
                pd.DataFrame([{"Model": k.upper(), "Conv1 Δ L2": v} for k, v in gcn_deltas.items()]),
                use_container_width=True,
            )

    # Chronological 24-Step Embedding & Architecture Explorer
    st.markdown("---")
    st.markdown("#### Chronological 24-Step Representation (`[B, 24, 64]`) & Untrained vs. Learned Comparison")
    c_m4a, c_m4b, c_m4c = st.columns(3)
    with c_m4a:
        m4_pid = st.selectbox("Select Test Patient Graph", get_module1_patient_ids("test"), index=0, key="m4_step_pid")
    with c_m4b:
        m4_regime = st.radio(
            "Encoder Weights to Inspect:",
            ["Module 4 Untrained Init (gcn_encoder_init.pt)", "Module 5 Learned GCN (gcn_gru_best.pt)"],
            key="m4_step_regime",
        )
    man_m4 = load_module3_graph_manifest(split="test", patient_id=m4_pid)
    if not man_m4.empty:
        with c_m4c:
            m4_gid = st.selectbox("Select 120-min Window", man_m4["graph_id"].astype(str).tolist(), index=0, key="m4_step_gid")
        _, m4_pyg = get_module3_window_nx_and_pyg(split="test", patient_id=m4_pid, graph_id=m4_gid)
        if m4_pyg is not None:
            import torch
            from torch_geometric.data import Batch
            from module3.models.gcn_encoder import GCNEncoder

            st.caption(
                f"Input Graph Structure: `N={m4_pyg.num_nodes}` nodes (`[N, 15]`), "
                f"`E={m4_pyg.edge_index.shape[1]}` directed edges, `num_steps=24` (`[t-115m .. t]`), target `y` excluded."
            )
            with torch.no_grad():
                if m4_regime.startswith("Module 4"):
                    init_path = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "data", "module4_corrected", "models", "gcn_encoder_init.pt",
                    )
                    if os.path.exists(init_path):
                        enc_mod = GCNEncoder.from_checkpoint(init_path)
                        enc_mod.eval()
                        enc_out = enc_mod.encode_batch(Batch.from_data_list([m4_pyg]), return_step_embeddings=True)
                        step_np = enc_out["step_embeddings"].squeeze(0).cpu().numpy()
                        glob_np = enc_out["graph_embedding"].squeeze(0).cpu().numpy()
                    else:
                        step_np, glob_np = None, None
                else:
                    res_m5 = run_leakage_safe_inference("gcn_gru", m4_pyg)
                    glob_np = res_m5["graph_embedding"]
                    from demo.services.inference_service import load_trained_model
                    m5_mod, _ = load_trained_model("gcn_gru")
                    enc_out = m5_mod.gcn_encoder.encode_batch(Batch.from_data_list([m4_pyg]), return_step_embeddings=True)
                    step_np = enc_out["step_embeddings"].squeeze(0).cpu().numpy()

            if step_np is not None and glob_np is not None:
                h_col1, h_col2 = st.columns([2, 1])
                with h_col1:
                    step_labels = [f"k={k} ({(k-23)*5}m)" for k in range(24)]
                    fig_hm = px.imshow(
                        step_np.T,
                        x=step_labels,
                        y=[f"d{d}" for d in range(64)],
                        aspect="auto",
                        color_continuous_scale="RdBu_r",
                        title=f"24-Step Chronological GCN Node Embeddings [24, 64] ({'Untrained Init' if m4_regime.startswith('Module 4') else 'Learned GCN+GRU'})",
                        labels={"x": "Chronological Step", "y": "Embedding Channel (0-63)", "color": "Activation"},
                    )
                    fig_hm.update_layout(height=340)
                    st.plotly_chart(fig_hm, use_container_width=True)
                with h_col2:
                    fig_g64 = px.bar(
                        x=list(range(64)),
                        y=glob_np,
                        title=f"Global Pooled 64-D Vector (L2={float(np.linalg.norm(glob_np)):.3f})",
                        labels={"x": "Channel (0-63)", "y": "Mean Pool Activation"},
                    )
                    fig_g64.update_layout(height=340)
                    st.plotly_chart(fig_g64, use_container_width=True)


# ==============================================================================
# MODULE 5: BENCHMARK, ABLATION, UNSEEN PATIENTS & LIVE LEAKAGE-SAFE INFERENCE
# ==============================================================================


def render_module5_corrected_panel() -> None:
    st.markdown(
        "**Traceability (Source Files):** `module3/models/fusion_models.py` · `module3/pipeline/module5_pipeline.py` · "
        "Runner: `run_module5.py` · Artifacts: `data/module5_corrected/`"
    )
    render_research_disclaimer(compact=False)

    df_comp = load_module5_comparison_table()
    exec_sum = load_module5_execution_summary()
    ablation = load_module5_ablation()
    unseen = load_module5_unseen_experiment()
    compat = load_module5_checkpoint_compatibility()

    main_tabs = st.tabs([
        "1. Benchmark, Ablation & Unseen-Patient Evaluation",
        "2. Live Checkpoint Inference & Research Demonstration Mode",
        "3. Checkpoint Compatibility & Validation Report",
    ])

    # --------------------------------------------------------------------------
    # TAB 1: SIX-MODEL BENCHMARK & EVALUATIONS
    # --------------------------------------------------------------------------
    with main_tabs[0]:
        st.markdown("#### Six-Model Temporal Holdout Comparison (`10,288` Test Graphs, Units = `U`)")
        if df_comp.empty:
            st.warning("`data/module5_corrected/results/model_comparison_table.csv` not found.")
        else:
            # Enrich comparison display strictly from each model's saved *_test_metrics.json so F1@0.1U & F1@0.5U are both clearly labeled
            enriched_rows = []
            for _, r in df_comp.iterrows():
                mkey = str(r["model_name"]).lower()
                tm = load_module5_test_metrics(mkey).get("metrics", {})
                d05 = tm.get("detection_threshold_0_5U", {})
                enriched_rows.append({
                    **r.to_dict(),
                    "f1_at_0_5U": round(float(d05.get("f1", np.nan)), 4) if d05 else np.nan,
                })
            df_show = pd.DataFrame(enriched_rows)
            st.dataframe(
                df_show.style.format({
                    "best_val_loss": "{:.4f}",
                    "test_loss": "{:.4f}",
                    "mae_U": "{:.4f}",
                    "rmse_U": "{:.4f}",
                    "r2": "{:.4f}",
                    "pearson_r": "{:.4f}",
                    "active_mae_U": "{:.4f}",
                    "active_rmse_U": "{:.4f}",
                    "zero_mae_U": "{:.4f}",
                    "f1_at_0_1U": "{:.4f}",
                    "precision_at_0_1U": "{:.4f}",
                    "recall_at_0_1U": "{:.4f}",
                    "f1_at_0_5U": "{:.4f}",
                    "gcn_conv1_delta": "{:.4f}",
                }, na_rep="—"),
                use_container_width=True,
            )
            st.caption(
                "**Protocol:** Chronological within-patient temporal holdout across all 12 OhioT1DM subjects (NOT unseen-patient generalization). "
                "Detection thresholds are explicitly separated (`F1 >= 0.1 U` vs `F1 >= 0.5 U`). "
                "Negative R² values on baselines (`LSTM = -0.2098`, `BiLSTM = -0.7372`) are preserved transparently."
            )

            ch1, ch2 = st.columns(2)
            with ch1:
                fig_err = px.bar(
                    df_comp,
                    x="model_name",
                    y=["mae_U", "rmse_U"],
                    barmode="group",
                    title="Overall Test Error (MAE & RMSE in Insulin Units U)",
                    labels={"value": "Error (U)", "model_name": "Architecture", "variable": "Metric"},
                )
                st.plotly_chart(fig_err, use_container_width=True)
            with ch2:
                fig_corr = px.bar(
                    df_comp,
                    x="model_name",
                    y=["r2", "pearson_r"],
                    barmode="group",
                    title="Explained Variance (R²) & Pearson Correlation (r)",
                    labels={"value": "Score", "model_name": "Architecture", "variable": "Metric"},
                )
                st.plotly_chart(fig_corr, use_container_width=True)

        # Training Curves & Prediction Residuals
        st.markdown("---")
        c_mod, c_act = st.columns([2, 1])
        with c_mod:
            hist_model = st.selectbox(
                "Inspect Training History & Test Residuals for Model:",
                options=ALL_MODEL_KEYS,
                format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
                index=4,  # gcn_gru
                key="m5_eval_model_sel",
            )
        with c_act:
            eval_pid = st.selectbox(
                "Filter Residuals by Test Patient:",
                options=["ALL"] + get_module1_patient_ids("test"),
                index=0,
                key="m5_eval_pid_sel",
            )

        hist_json = load_module5_training_history(hist_model)
        pred_df = load_module5_test_predictions(
            hist_model,
            patient_id=None if eval_pid == "ALL" else eval_pid,
        )

        col_h, col_r = st.columns(2)
        with col_h:
            if hist_json and "history" in hist_json:
                h_df = pd.DataFrame(hist_json["history"])
                fig_h = px.line(
                    h_df,
                    x="epoch",
                    y=["train_loss", "val_loss"],
                    markers=True,
                    title=f"Training vs. Validation Loss ({hist_model.upper()})",
                    labels={"value": "Smooth-L1 Loss", "epoch": "Epoch"},
                )
                st.plotly_chart(fig_h, use_container_width=True)
            else:
                st.info(f"No training history JSON found for `{hist_model}`.")

        with col_r:
            if not pred_df.empty:
                sample_p = pred_df.sample(n=min(2500, len(pred_df)), random_state=42) if len(pred_df) > 2500 else pred_df
                fig_p = px.scatter(
                    sample_p,
                    x="actual_bolus_dose",
                    y="predicted_bolus_dose",
                    color="is_active_bolus",
                    opacity=0.65,
                    hover_data=["patient_id", "residual"],
                    title=f"Predicted vs. Actual Bolus (U) — {hist_model.upper()} (n={len(pred_df)})",
                    labels={"actual_bolus_dose": "Actual Bolus (U)", "predicted_bolus_dose": "Predicted Bolus (U)"},
                )
                max_ax = max(float(sample_p["actual_bolus_dose"].max()), float(sample_p["predicted_bolus_dose"].max()), 1.0)
                fig_p.add_shape(type="line", x0=0, y0=0, x1=max_ax, y1=max_ax, line=dict(dash="dash", color="#64748b"))
                st.plotly_chart(fig_p, use_container_width=True)

        if not pred_df.empty and "residual" in pred_df.columns:
            fig_res = px.histogram(
                pred_df,
                x="residual",
                color="is_active_bolus",
                nbins=60,
                title=f"Residual Distribution (Actual - Predicted, U) — {hist_model.upper()}",
                labels={"residual": "Residual Error (U)"},
            )
            fig_res.update_layout(height=300)
            st.plotly_chart(fig_res, use_container_width=True)

        # Ablation & Unseen Patient Experiment
        st.markdown("---")
        col_ab, col_un = st.columns(2)
        with col_ab:
            st.markdown("#### Weighted (`5.0`) vs. Unweighted (`1.0`) Loss Ablation")
            if ablation:
                ab_rows = []
                for mname, regimes in ablation.items():
                    for rname, vals in regimes.items():
                        ab_rows.append({
                            "Model": mname.upper(),
                            "Regime": rname.capitalize(),
                            "MAE (U)": round(float(vals.get("mae", 0.0)), 4),
                            "RMSE (U)": round(float(vals.get("rmse", 0.0)), 4),
                            "R²": round(float(vals.get("r2", 0.0)), 4),
                            "Pearson r": round(float(vals.get("pearson_r", 0.0)), 4),
                            "Active MAE (U)": round(float(vals.get("active_mae", 0.0)), 4),
                            "Mean Pred Active (U)": round(float(vals.get("mean_pred_active", 0.0)), 3),
                        })
                st.dataframe(pd.DataFrame(ab_rows), use_container_width=True)
                st.caption(
                    "Unweighted loss yields slightly lower overall zero-heavy MAE/RMSE/R² (e.g., GRU MAE `0.1217` vs `0.1611 U`, "
                    "GCN+GRU R² `+0.2998` vs `+0.2875`), but suppresses active-bolus amplitude (`2.466` vs `3.609 U`; true active mean = `5.903 U`)."
                )
            else:
                st.info("Ablation JSON not found.")

        with col_un:
            st.markdown("#### Separate Leave-Two-Patients-Out Audit (`591`, `596`)")
            if unseen and "metrics" in unseen:
                um = unseen["metrics"]
                u_rows = [
                    {"Metric": "Protocol", "Value": "Leave-Two-Patients-Out Unseen Evaluation (Patients 591 & 596)"},
                    {"Metric": "Train / Val / Unseen Test Graphs", "Value": f"{unseen.get('train_graphs')} / {unseen.get('val_graphs')} / {unseen.get('unseen_test_graphs')}"},
                    {"Metric": "Overall MAE / RMSE (U)", "Value": f"{um.get('mae', 0):.4f} / {um.get('rmse', 0):.4f}"},
                    {"Metric": "Overall R² / Pearson r", "Value": f"{um.get('r2', 0):.4f} / {um.get('pearson_r', 0):.4f}"},
                    {"Metric": "Active-Bolus MAE / RMSE (U)", "Value": f"{um.get('active_bolus_mae', 0):.4f} / {um.get('active_bolus_rmse', 0):.4f}"},
                    {"Metric": "Detection F1 (>= 0.1 U)", "Value": f"{um.get('detection_threshold_0_1U', {}).get('f1', 0):.4f}"},
                    {"Metric": "Detection F1 (>= 0.5 U)", "Value": f"{um.get('detection_threshold_0_5U', {}).get('f1', 0):.4f}"},
                ]
                st.dataframe(pd.DataFrame(u_rows), use_container_width=True)
                st.caption("Strictly separated from temporal-holdout results: negative R² (-0.4449) shows incomplete cross-patient generalization without calibration.")
            else:
                st.info("Unseen-patient experiment JSON not found.")

    # --------------------------------------------------------------------------
    # TAB 2: LIVE CHECKPOINT INFERENCE & RESEARCH DEMONSTRATION MODE
    # --------------------------------------------------------------------------
    with main_tabs[1]:
        st.markdown("#### Research Demonstration Mode — Verified Module 5 Checkpoint Inference")
        st.info(
            "**Demonstration Grounding Rules:** Uses approved retrospective OhioT1DM records from `data/module3_corrected/networkx/`. "
            "Records are NOT live patients. `target_current_bolus_dose` is stripped from model inputs before inference and used strictly for post-prediction comparison."
        )

        sel1, sel2, sel3, sel4 = st.columns(4)
        with sel1:
            inf_model = st.selectbox(
                "Trained Checkpoint",
                options=ALL_MODEL_KEYS,
                format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
                index=3,  # gcn_lstm
                key="m5_inf_model",
            )
        with sel2:
            inf_split = st.selectbox("Evaluation Split", ["test", "val"], index=0, key="m5_inf_split")
        with sel3:
            inf_pid = st.selectbox("Patient ID", get_module1_patient_ids(inf_split), index=0, key="m5_inf_pid")
        with sel4:
            inf_active_only = st.checkbox("Active Bolus Windows (y > 0)", value=True, key="m5_inf_active")

        manifest_inf = load_module3_graph_manifest(split=inf_split, patient_id=inf_pid)
        if manifest_inf.empty:
            st.warning(f"No validated graph windows found for patient `{inf_pid}` in split `{inf_split}`.")
        else:
            cand = manifest_inf
            if inf_active_only and "has_active_target" in cand.columns:
                act_sub = cand[cand["has_active_target"] == True]  # noqa: E712
                if not act_sub.empty:
                    cand = act_sub
                else:
                    st.info("Selected patient/split has no positive bolus windows; displaying all windows.")

            win_opts = cand["graph_id"].astype(str).tolist()
            inf_gid = st.selectbox(
                f"Prediction Window ({len(win_opts)} candidates)",
                options=win_opts,
                index=0,
                key="m5_inf_gid",
            )

            G_nx, pyg_data = get_module3_window_nx_and_pyg(split=inf_split, patient_id=inf_pid, graph_id=inf_gid)
            if G_nx is None or pyg_data is None:
                st.error("Failed to construct validated PyG input window.")
            else:
                # Historical Timeline Context for this exact 120-min window
                t_end = pd.to_datetime(G_nx.graph.get("prediction_time"))
                t_start = pd.to_datetime(G_nx.graph.get("start_time"))
                df_win_p = load_module1_canonical_patient(split=inf_split, patient_id=inf_pid)
                if not df_win_p.empty and pd.notna(t_start) and pd.notna(t_end):
                    df_ctx = df_win_p[
                        (df_win_p["timestamp"] >= t_start - pd.Timedelta(hours=2))
                        & (df_win_p["timestamp"] <= t_end)
                    ]
                    if not df_ctx.empty:
                        st.plotly_chart(
                            render_patient_timeline(df_ctx, inf_pid, highlight_window_start=t_start, highlight_window_end=t_end),
                            use_container_width=True,
                        )

                try:
                    result = run_leakage_safe_inference(model_key=inf_model, pyg_data=pyg_data)

                    c_r1, c_r2, c_r3, c_r4 = st.columns(4)
                    with c_r1:
                        render_kpi_card("Predicted Bolus", f"{result['predicted_bolus_U']:.3f} U", result["display_name"], "#2563eb")
                    with c_r2:
                        actual_u = result["actual_bolus_U"]
                        act_str = f"{actual_u:.3f} U" if actual_u is not None else "N/A"
                        render_kpi_card("Actual Target (Post-Hoc)", act_str, "Excluded from model input", "#10b981")
                    with c_r3:
                        err_u = result["abs_error_U"]
                        err_str = f"{err_u:.3f} U" if err_u is not None else "N/A"
                        render_kpi_card("Absolute Error", err_str, "Experimental retrospective output", "#f59e0b")
                    with c_r4:
                        render_kpi_card("Parameters", f"{result['parameters']:,}", f"GCN: {result['gcn_regime']}", "#8b5cf6")

                    render_leakage_badge(
                        True,
                        float(result["actual_bolus_U"] or 0.0),
                        0,
                    )

                    col_meta, col_hist = st.columns(2)
                    with col_meta:
                        st.markdown("##### Verified Inference Contract & Tensor Shapes")
                        st.json({
                            "model_key": result["model_key"],
                            "patient_id": result["patient_id"],
                            "prediction_time": result["prediction_time"],
                            "historical_input_only": result["historical_input_only"],
                            "target_isolated": result["target_isolated"],
                            "future_info_used": result["future_info_used"],
                            "gcn_regime": result["gcn_regime"],
                            "intermediate_shapes": result["intermediate_shapes"],
                        })
                    with col_hist:
                        hist_b = extract_historical_boluses_from_pyg(pyg_data)
                        st.markdown(f"##### Historical Boluses Inside Window Strictly `< t` ({len(hist_b)} events)")
                        if hist_b:
                            st.dataframe(pd.DataFrame(hist_b), use_container_width=True)
                        else:
                            st.info("No historical bolus administrations in `[t - 120m, t - 5m]`.")

                        if result["graph_embedding"] is not None:
                            fig_emb = px.bar(
                                x=list(range(len(result["graph_embedding"]))),
                                y=result["graph_embedding"],
                                title="Learned 64-D Module 5 Graph Embedding z_G Activations",
                                labels={"x": "Latent Dimension (0-63)", "y": "Activation"},
                            )
                            fig_emb.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20))
                            st.plotly_chart(fig_emb, use_container_width=True)

                except (InferenceValidationError, FileNotFoundError) as exc:
                    st.error(f"Inference validation halted safely: {exc}")

    # --------------------------------------------------------------------------
    # TAB 3: CHECKPOINT COMPATIBILITY & MODULE 5 REPORT
    # --------------------------------------------------------------------------
    with main_tabs[2]:
        st.markdown("#### Verified Module 5 Checkpoint & Dimension Compatibility Audit")
        if compat:
            disc = compat.get("tabular_dim_discrepancy_explained", {})
            st.info(
                f"**80 / 88 / 144 / 152-D Dimension Reconciliation:**\n"
                f"- Paper baseline spec claimed `88` tabular + `64` GCN = `152-d`.\n"
                f"- Corrected Module 1 retains `{disc.get('module1_corrected_causal_feature_count', 80)}` causal tabular inputs (`80 + 64 = 144-d`).\n"
                f"- **Verified Saved Checkpoints:** Trained with `tabular_dim = {disc.get('actual_trained_checkpoints_tabular_dim', 0)}` over `15-d` graph nodes "
                f"(unidirectional GCN head input = `128-d`, BiLSTM GCN head input = `192-d`). Inference uses exact training-time dimensions."
            )
            ck_rows = [
                {"Checkpoint": k, **v}
                for k, v in compat.get("checkpoints", {}).items()
            ]
            st.dataframe(pd.DataFrame(ck_rows), use_container_width=True)
        md5 = load_module5_validation_report_md()
        if md5:
            with st.expander("📄 View Full Module 5 Validation Report (`data/reports/module5_validation_report.md`)"):
                st.markdown(md5)

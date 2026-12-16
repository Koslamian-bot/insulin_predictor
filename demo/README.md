# `demo/` Package — Logical Research Module 6 (Streamlit Dashboard)

Implements the 9-view Streamlit application (`demo/app.py`, launched via `python run_demo.py`):

- **Navigation Views:**
  1. `1. Project Overview` — Six-module methodology & source traceability
  2. `2. Module 1: Preprocessing & Timeline` — Causal timelines, 180-min IOB/carbs, missingness & scalers (`data/module1_corrected/`)
  3. `3. Module 2: Knowledge Graph & Zero-Leakage` — NetworkX & PyG graphs across 6 directed edge categories (`data/module3_corrected/`)
  4. `4. Ontology Explorer` — OWL 2 class hierarchy, mapping audit & `.ttl` RDF triple viewer (`data/module2_corrected/`)
  5. `5. Integrity & Verification` — Automated zero-leakage & split integrity audits across Modules 1–5
  6. `6. Module 3: Deep Learning Prediction & Benchmark` — Legacy `data/models/` explorer + quick link to Modules 4 & 5
  7. `7. HUPA Cross-Dataset Demonstration` — Isolated cross-dataset PoC on `HUPA0001P`
  8. `8. Module 4: GCN Graph Embeddings` — 24-step `[24, 64]` heatmaps, 64-D PCA projection & Init vs. Learned GCN comparison (`data/module4_corrected/`)
  9. `9. Module 5: Graph-Temporal Fusion & Evaluation` — 6-model temporal holdout benchmark, weighted vs. unweighted ablation, Leave-Two-Patients-Out (`591`, `596`), residuals, & Research Demonstration Mode live inference (`data/module5_corrected/`)

- **Modular Subpackages:**
  - `demo/services/corrected_data_service.py` — Cached readers & NumPy SVD PCA
  - `demo/services/inference_service.py` — Leakage-safe checkpoint loading & inference
  - `demo/components/` — `module_views.py`, `legacy_views.py`, `graph_visualizer.py`, `timeline_chart.py`, `cards.py`
  - `demo/data_loader.py` — Preserved legacy compatibility API (`tests/test_demo_module.py`)

# Prediction Of Drug Dosage Of Diabetic Patients Based On Ontology Mapping And Deep Learning Models

> **Academic Research & Non-Clinical Use Notice:** This application and pipeline are developed strictly for academic research and retrospective insulin bolus dosage prediction. Model outputs are experimental research predictions and must **not** be used for clinical treatment decisions or insulin dosing.

---

## 1. Research Objective

This project implements and evaluates a six-module **ontology-grounded graph-temporal deep learning pipeline** to forecast rapid-acting insulin bolus dosage (`target_current_bolus_dose`, in Insulin Units `U`) from heterogeneous continuous glucose monitoring (CGM), insulin pump, carbohydrate intake, and wearable sensor trajectories while strictly enforcing temporal causality and zero target leakage.

---

## 2. Six-Module Methodology & File Traceability

Due to legacy Python packaging (`module1/`, `module2/`, `module3/`, `demo/`), the six logical research modules map cleanly to packages, runners, and versioned corrected artifact directories as follows:

| Logical Module | Research Role | Actual Source Locations | CLI Runner | Validated Artifacts |
|---|---|---|---|---|
| **Module 1** | Raw Ingestion, 5-min Grid, 180-min IOB/Carbs & Leakage-Safe Split/Scaling | `module1/adapters/`, `module1/preprocessing/`, `module1/pipeline/preprocessing_pipeline.py` | `python run_pipeline.py` | `data/module1_corrected/` |
| **Module 2** | OWL 2 Ontology Construction & RDFLib Knowledge Population | `diabetes_insulin_ontology.owl`, `module2/ontology/`, `module2/mapping/mapper.py`, `module2/pipeline/rdf_pipeline.py` | `python run_module2_rdf.py` | `data/module2_corrected/` |
| **Module 3** | NetworkX Directed Knowledge Graph Construction & PyG Conversion | `module2/graph/nx_knowledge_graph.py`, `module2/pipeline/corrected_graph_pipeline.py`, `module3/data/graph_dataset.py` | `python run_module3_graphs.py` | `data/module3_corrected/` |
| **Module 4** | 2-Layer GCN Message Passing & 64-D Graph Embeddings | `module3/models/gcn_encoder.py`, `module3/pipeline/embedding_pipeline.py`, `module3/data/embedding_interface.py` | `python run_module4_embeddings.py` | `data/module4_corrected/` |
| **Module 5** | Graph-Temporal Fusion, 6-Model Benchmark, Loss Ablation & LOPO Eval | `module3/models/fusion_models.py`, `module3/pipeline/module5_pipeline.py` | `python run_module5.py` | `data/module5_corrected/` |
| **Module 6** | Interactive Streamlit Research Dashboard & HUPA-UCM PoC | `demo/app.py`, `demo/services/`, `demo/components/`, `demo/data_loader.py` | `python run_demo.py` | `data/module6_corrected/` |

---

## 3. Repository Directory Structure

```text
Insulin prediction/
├── diabetes_insulin_ontology.owl    # OWL 2 ontology (18 classes, 5 object props, 20 datatype props)
├── OhioT1DM/                        # Primary OhioT1DM XML cohort (2018 & 2020: 12 patients)
├── HUPA-UCM Diabetes Dataset/       # Secondary Spanish T1DM cohort (demonstration PoC only)
├── module1/                         # Logical Module 1 + OhioT1DM / HUPA adapters
├── module2/                         # Logical Modules 2 & 3 (OWL 2, RDFLib, NetworkX, PyG)
├── module3/                         # Logical Modules 4 & 5 + legacy Module 3 benchmark package
├── demo/                            # Logical Module 6 (Streamlit dashboard, services, UI components)
├── tests/                           # Automated unit, scientific leakage, regression & UI tests
├── data/
│   ├── module1_corrected/           # 188,980 causal 5-min rows (80 causal input cols)
│   ├── module2_corrected/           # 12 test-patient Turtle .ttl files (1,641,626 RDF triples)
│   ├── module3_corrected/           # 54,175 NX/PyG graphs (train=37,325 / val=6,562 / test=10,288)
│   ├── module4_corrected/           # Untrained init GCN checkpoint + 54,175 64-D init embeddings
│   ├── module5_corrected/           # 9 trained checkpoints, configs, histories, predictions, plots
│   ├── module6_corrected/           # Pre-integration backup, checkpoint compatibility, UI summary
│   └── reports/                     # Validation & traceability reports
├── notebooks/                       # Colab exploration notebooks
└── run_*.py                         # Top-level module execution scripts
```

---

## 4. Datasets Used

1. **OhioT1DM (Primary Training & Evaluation Cohort):**
   - **Location:** `OhioT1DM/` (`2018` IDs: `559, 563, 570, 575, 588, 591`; `2020` IDs: `540, 544, 552, 567, 584, 596`; 24 XML files across train/test).
   - **Corrected Module 1 Grid:** `188,980` 5-minute rows (`130,095` train / `22,951` val / `35,925` test; `80` causal inputs, strictly excluding prediction-time `target_current_bolus_dose`).
   - **Corrected Module 3 Graphs:** `54,175` 120-minute windows (`37,325` train / `6,562` val / `10,288` test; stride 15 min, 24 steps, 15-d node features, 6 directed edge categories).
2. **HUPA-UCM (Cross-Dataset Demonstration PoC Only):**
   - **Location:** `HUPA-UCM Diabetes Dataset/` and `module1/adapters/hupa_demo_adapter.py`.
   - Used strictly on Subject `HUPA0001P` in Dashboard Page 7 as an architectural demonstration, not formal statistical validation.

---

## 5. Model Architectures & Checkpoints

Six primary architectures (`data/module5_corrected/checkpoints/` + `models/*_config.json`), plus 3 ablation/unseen variants:

| Model Key | Architecture | Params | GCN Regime | Checkpoint File |
|---|---|---:|---|---|
| `lstm` (B1) | `Linear(15->64) -> LSTM(64) -> MLP(64->32->1) + Softplus` | 36,417 | No GCN | `data/module5_corrected/checkpoints/lstm_best.pt` |
| `gru` (B2) | `Linear(15->64) -> GRU(64) -> MLP(64->32->1) + Softplus` | 28,097 | No GCN | `data/module5_corrected/checkpoints/gru_best.pt` |
| `bilstm` (B3) | `Linear(15->64) -> BiLSTM(64x2) -> MLP(128->32->1) + Softplus` | 71,745 | No GCN | `data/module5_corrected/checkpoints/bilstm_best.pt` |
| `gcn_lstm` (P1) | `GCNEncoder(15->64->64) -> LSTM(64) -> [h_T \|\| z_G] (128->32->1)` | 42,881 | End-to-End Trained | `data/module5_corrected/checkpoints/gcn_lstm_best.pt` |
| `gcn_gru` (P2) | `GCNEncoder(15->64->64) -> GRU(64) -> [h_T \|\| z_G] (128->32->1)` | 34,561 | End-to-End Trained | `data/module5_corrected/checkpoints/gcn_gru_best.pt` |
| `gcn_bilstm` (P3) | `GCNEncoder(15->64->64) -> BiLSTM(64x2) -> [h_T \|\| z_G] (192->32->1)` | 78,209 | End-to-End Trained | `data/module5_corrected/checkpoints/gcn_bilstm_best.pt` |

*(Dimension note: The base paper specifies concatenating 88 tabular features with 64-d graph embeddings (`152-d`), and corrected Module 1 retains 80 causal inputs (`144-d`). All 9 saved Module 5 checkpoints were trained with `tabular_dim = 0` directly on `[B, 24, 15]` graph tensors and fused head dimensions `[64, 128, 192]`. `GraphTemporalFusionModel` supports `tabular_dim=80` or `88` explicitly when tabular inputs are provided.)*

---

## 6. Execution Commands & Streamlit Startup

Use the project's Python 3.13 virtual environment (`.\insulin\Scripts\python.exe`):

```powershell
# Module 1: Causal Preprocessing -> data/module1_corrected/
.\insulin\Scripts\python.exe run_pipeline.py --output data\module1_corrected

# Module 2: OWL 2 Verification & RDFLib Triples -> data/module2_corrected/
.\insulin\Scripts\python.exe run_module2_rdf.py

# Module 3: NetworkX Knowledge Graphs & PyG Conversion -> data/module3_corrected/
.\insulin\Scripts\python.exe run_module3_graphs.py

# Module 4: 2-Layer GCN Encoder & 64-D Init Embeddings -> data/module4_corrected/
.\insulin\Scripts\python.exe run_module4_embeddings.py

# Module 5: 6-Model End-to-End Training, Ablation & Unseen-Patient Eval -> data/module5_corrected/
.\insulin\Scripts\python.exe run_module5.py --full --epochs 10

# Module 6: Launch Integrated 9-Page Streamlit Dashboard
.\insulin\Scripts\python.exe run_demo.py --no-browser --port 8501
```

---

## 7. Testing Instructions

Run individual module suites or the complete test suite:

```powershell
.\insulin\Scripts\python.exe -u -m unittest tests.test_module1_scientific -v
.\insulin\Scripts\python.exe -u -m unittest tests.test_module2_rdf -v
.\insulin\Scripts\python.exe -u -m unittest tests.test_module3_corrected_graphs -v
.\insulin\Scripts\python.exe -u -m unittest tests.test_module4_gcn -v
.\insulin\Scripts\python.exe -u -m unittest tests.test_module5 -v
.\insulin\Scripts\python.exe -u -m unittest tests.test_module6_dashboard -v
.\insulin\Scripts\python.exe -u -m unittest discover tests -v
```

---

## 8. Verified Research Limitations

1. **Temporal Holdout vs. Unseen Patients:** The primary 12-patient split partitions chronological windows (`R² = +0.3076` for `GCN_LSTM`), whereas Leave-Two-Patients-Out evaluation (`591`, `596`) yields `R² = -0.4449` (`Active MAE = 2.1373 U`), showing subject shift without calibration.
2. **Sparse Zero-Bolus Distribution:** `~98.07%` of 120-minute windows (`10,089 / 10,288` in test split) have zero bolus dose (`0.0 U`), causing recurrent baselines (`LSTM`, `BiLSTM`) to exhibit negative overall `R²` (`-0.2098`, `-0.7372`).
3. **Isotropic GCNConv Layers:** Standard 2-layer `GCNConv` layers do not consume the 6 categorical `edge_attr` edge types during message passing; relational edge typing (R-GCN/HAN) remains future work.
4. **Schema Grounding vs. OWL Reasoning:** The OWL 2 ontology serves strictly as semantic schema grounding; HermiT/Pellet automated reasoning is not invoked at inference time.

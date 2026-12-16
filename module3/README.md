# `module3/` Package — Logical Research Modules 4 & 5 (Plus Legacy Baseline Archive)

Due to the project's original 3-package structure, **Logical Modules 4 and 5** live cleanly inside `module3/`:

- **Logical Module 4 (2-Layer GCN Encoder & 64-D Graph Embeddings):**
  - `models/gcn_encoder.py` (`GCNEncoder`, `GCNEncoderConfig` — 15 -> 64 -> 64 GCNConv with global mean pooling & 24-step chronological pooling)
  - `pipeline/embedding_pipeline.py` (`EmbeddingPipeline`)
  - `data/embedding_interface.py` (`Module4EmbeddingDataset`, `Module4GraphFusionInterface`)
  - Runner: `python run_module4_embeddings.py` -> outputs `data/module4_corrected/`
- **Logical Module 5 (Graph-Temporal Fusion, Weighted Loss, Training & Evaluation):**
  - `models/fusion_models.py` (`RecurrentSequenceBaseline`, `GraphTemporalFusionModel`, `build_module5_model`)
  - `pipeline/module5_pipeline.py` (`Module5Pipeline`, `PaperWeightedSmoothL1Loss`, `compute_detailed_metrics`)
  - Runner: `python run_module5.py` -> outputs `data/module5_corrected/`
- **Legacy Baseline Deep Learning Engine (Preserved):**
  - `models/baselines.py`, `models/gcn_temporal.py`, `training/`, `evaluation/`, `pipeline/experiment_runner.py`, `run_module3.py` -> reads/writes `data/graphs/`, `data/models/`, `data/results/`.

"""
CLI Entry Point for Phase 4 (Module 4):
GCN Message Passing & 64-D Graph Embedding Generation (`data/module4_corrected/`).

Usage:
    python run_module4_embeddings.py
"""

import argparse
import os
import sys

from module3.models.gcn_encoder import GCNEncoderConfig
from module3.pipeline.embedding_pipeline import EmbeddingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 4: 2-Layer GCN Encoder & 64-D Embedding Pipeline"
    )
    parser.add_argument(
        "--pyg-dir",
        type=str,
        default=os.path.join("data", "module3_corrected", "pyg"),
        help="Input directory with Module 3 corrected PyG .pt splits",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=os.path.join("data", "module3_corrected", "manifests", "graph_manifest.csv"),
        help="Path to Module 3 graph_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("data", "module4_corrected"),
        help="Isolated output directory for Module 4 artifacts",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Inference batch size for embedding generation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    args = parser.parse_args()

    cfg = GCNEncoderConfig(seed=args.seed)
    pipeline = EmbeddingPipeline(encoder_config=cfg, batch_size=args.batch_size)
    stats = pipeline.run(
        pyg_dir=args.pyg_dir,
        graph_manifest_csv=args.manifest,
        output_dir=args.output_dir,
    )
    print(
        f"\n[MODULE 4 COMPLETE] Status={stats['status']} | "
        f"Total Embeddings={stats['total_embeddings']:,} | "
        f"Params={stats['total_parameters']:,} | "
        f"Elapsed={stats['elapsed_seconds']}s"
    )
    if stats["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()

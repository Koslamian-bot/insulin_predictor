"""
CLI Entry Point for Phase 5 (Module 5):
Graph-Temporal Fusion, Training, Ablation & Evaluation (`data/module5_corrected/`).

Usage:
    python run_module5.py --smoke-test
    python run_module5.py --full
"""

import argparse
import json
import sys

from module3.pipeline.module5_pipeline import Module5Pipeline, Module5TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 5: Graph-Temporal Bolus Prediction Training & Evaluation"
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 2-epoch subset smoke test")
    parser.add_argument("--full", action="store_true", help="Run full 6-model benchmark + ablation + unseen-patient check")
    parser.add_argument("--epochs", type=int, default=12, help="Max epochs per model")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--pos-weight", type=float, default=5.0, help="Active-bolus loss weight (paper Eq. 8: 5.0)")
    parser.add_argument(
        "--sampler-pos-weight",
        type=float,
        default=1.0,
        help="WeightedRandomSampler factor (>1.0 oversamples active boluses during training only)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip weighted vs unweighted ablation")
    parser.add_argument("--skip-unseen", action="store_true", help="Skip leave-two-patients-out check")
    args = parser.parse_args()

    cfg = Module5TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        pos_weight=args.pos_weight,
        sampler_pos_weight=args.sampler_pos_weight,
        seed=args.seed,
    )
    pipeline = Module5Pipeline(train_config=cfg)

    if args.smoke_test or not args.full:
        print("=== Running Module 5 Smoke Test across all 6 architectures ===")
        res = pipeline.run_smoke_test(epochs=2)
        print(json.dumps(res, indent=2))
        if not args.full:
            return

    print("\n=== Running Module 5 Full Benchmark & Evaluations ===")
    summary = pipeline.run_full_experiment(
        run_unweighted_ablation=not args.skip_ablation,
        run_unseen_patient_exp=not args.skip_unseen,
    )
    print(f"\n[MODULE 5 COMPLETE] Status={summary['status']} | Elapsed={summary['elapsed_seconds']}s")
    if summary["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()

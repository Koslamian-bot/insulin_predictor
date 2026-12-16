"""
CLI Entry Point for Phase 3 (Module 3):
Corrected NetworkX Knowledge Graph Construction & PyTorch Geometric Conversion.

Usage:
    python run_module3_graphs.py --pilot
    python run_module3_graphs.py --full
"""

import argparse
import json
import os
import sys

from module2.pipeline.corrected_graph_pipeline import CorrectedGraphPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 3: Corrected NetworkX & PyG Knowledge Graph Pipeline"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run single-patient pilot validation (patient 559, 50 windows)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full dataset generation across train, val, and test splits",
    )
    parser.add_argument(
        "--patient-id",
        type=str,
        default="559",
        help="Patient ID for pilot mode",
    )
    parser.add_argument(
        "--pilot-windows",
        type=int,
        default=50,
        help="Max windows for pilot mode",
    )
    parser.add_argument(
        "--stride-minutes",
        type=int,
        default=15,
        help="Sliding window stride in minutes (default: 15, matching methodology)",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=os.path.join("data", "module1_corrected", "processed"),
        help="Input directory with corrected Module 1 splits",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join("data", "module3_corrected"),
        help="Isolated output directory for Module 3 artifacts",
    )
    args = parser.parse_args()

    pipeline = CorrectedGraphPipeline(
        stride_minutes=args.stride_minutes,
        include_all_bolus=False,
    )

    if args.pilot or not args.full:
        print("=== Running Module 3 Single-Patient Pilot ===")
        pilot_res = pipeline.run_pilot(
            processed_dir=args.processed_dir,
            output_dir=args.output_dir,
            patient_id=args.patient_id,
            max_windows=args.pilot_windows,
        )
        print(json.dumps(pilot_res, indent=2))
        if pilot_res["status"] != "PASS":
            sys.exit(1)

    if args.full:
        print("\n=== Running Module 3 Full Dataset Generation (train / val / test) ===")
        full_res = pipeline.run_full(
            processed_dir=args.processed_dir,
            output_dir=args.output_dir,
        )
        print(
            f"\n[MODULE 3 COMPLETE] Status={full_res['status']} | "
            f"Total Graphs={full_res['overall']['total_graphs']:,} | "
            f"Elapsed={full_res['elapsed_seconds']}s"
        )
        if full_res["status"] != "PASS":
            sys.exit(1)


if __name__ == "__main__":
    main()

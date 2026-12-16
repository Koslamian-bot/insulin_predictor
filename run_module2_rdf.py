#!/usr/bin/env python3
"""
CLI Runner for Phase 2 (Module 2): OWL 2 Ontology Validation & RDFLib Population.

Consumes corrected Module 1 outputs from data/module1_corrected/
and writes versioned RDF / ontology / mapping outputs to data/module2_corrected/.
Preserves existing data/graphs/*.pt, checkpoints, and benchmark results untouched.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from module2.pipeline.rdf_pipeline import RDFKnowledgePipeline


def main():
    parser = argparse.ArgumentParser(
        description="Module 2: OWL 2 Ontology Verification & RDFLib Triple Population"
    )
    parser.add_argument(
        "--ontology",
        type=str,
        default="diabetes_insulin_ontology.owl",
        help="Path to OWL 2 ontology file",
    )
    parser.add_argument(
        "--module1-dir",
        type=str,
        default="data/module1_corrected",
        help="Directory containing corrected Module 1 outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/module2_corrected",
        help="Versioned output directory for Module 2 RDF & audit artifacts",
    )
    parser.add_argument(
        "--max-rows-per-patient",
        type=int,
        default=None,
        help="Optional cap on rows per patient (useful for fast smoke tests)",
    )
    args = parser.parse_args()

    pipeline = RDFKnowledgePipeline(
        ontology_path=args.ontology,
        module1_dir=args.module1_dir,
        output_dir=args.output_dir,
    )
    res = pipeline.run(max_rows_per_patient=args.max_rows_per_patient)

    pop = res["patient_population_summary"]
    print(f"\n[MODULE 2 COMPLETE] Elapsed: {res['elapsed_seconds']}s")
    print(f"  Ontology Status:   {res['ontology_validation']['status']}")
    print(f"  Patients Populated:{pop['patients_count']}")
    print(f"  Total Observations:{pop['total_observations']:,}")
    print(f"  Total RDF Triples: {pop['total_triples']:,}")
    print(f"  Sample Window TTL: {res['sample_window']['turtle_path']}")


if __name__ == "__main__":
    main()

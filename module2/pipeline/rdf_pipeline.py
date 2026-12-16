"""
Module 2 Ontology & RDFLib Knowledge Representation Pipeline.

Executes independently of Module 3 / PyG training:
1. Structural OWL 2 validation (diabetes_insulin_ontology.owl)
2. Variable-to-ontology mapping completeness audit across Module 1 corrected splits
3. RDFLib knowledge graph population (Patient -> TimeWindow & Patient -> Observation -> TimeWindow)
4. Turtle (.ttl) serialization, reload verification, and population statistics
"""

import json
import os
import time
from typing import Any, Dict, List, Optional
import pandas as pd
import rdflib
from rdflib.namespace import RDF

from module2.ontology.ontology_validator import OntologyValidator
from module2.mapping.mapper import ClinicalObservationMapper, DBO
from module2.graph.window_slicer import WindowSlicer


class RDFKnowledgePipeline:
    """
    End-to-end Module 2 OWL 2 validation and RDFLib knowledge graph population pipeline.
    """

    def __init__(
        self,
        ontology_path: str = "diabetes_insulin_ontology.owl",
        module1_dir: str = "data/module1_corrected",
        output_dir: str = "data/module2_corrected",
    ):
        self.ontology_path = ontology_path
        self.module1_dir = module1_dir
        self.output_dir = output_dir
        self.scaler_params_path = os.path.join(module1_dir, "scalers", "scaler_params.json")
        self.manifest_path = os.path.join(module1_dir, "reports", "feature_manifest.json")

        self.validator = OntologyValidator(ontology_path=ontology_path)
        self.mapper = ClinicalObservationMapper(
            ontology_path=ontology_path,
            scaler_params_path=self.scaler_params_path,
            manifest_path=self.manifest_path,
        )

    def run(self, max_rows_per_patient: Optional[int] = None) -> Dict[str, Any]:
        """
        Validate ontology, audit Module 1 corrected mappings, populate RDFLib graphs,
        serialize Turtle (.ttl) artifacts, verify reload, and save statistics/logs.
        """
        t0 = time.time()
        rdf_dir = os.path.join(self.output_dir, "rdf")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(rdf_dir, exist_ok=True)

        logs: List[Dict[str, Any]] = []

        # 1. OWL 2 Ontology Structural Validation
        ont_res = self.validator.validate()
        ont_md, ont_json = self.validator.save_reports(self.output_dir)
        logs.append({
            "step": "ontology_validation",
            "status": ont_res["status"],
            "classes_count": ont_res["classes_count"],
            "object_properties_count": ont_res["object_properties_count"],
            "datatype_properties_count": ont_res["datatype_properties_count"],
            "report_md": ont_md,
        })

        # 2. Load Module 1 Corrected Test Split & Audit 100% of Columns
        test_csv = os.path.join(self.module1_dir, "processed", "canonical_test.csv")
        if not os.path.exists(test_csv):
            raise FileNotFoundError(f"Module 1 corrected test CSV not found: {test_csv}")
        df_test = pd.read_csv(test_csv, low_memory=False)
        df_test["timestamp"] = pd.to_datetime(df_test["timestamp"])

        audit_records = self.mapper.audit_mapping(df_test)
        audit_csv, audit_json = self.mapper.save_mapping_audit(audit_records, self.output_dir)
        unexpected = [r.canonical_feature for r in audit_records if r.validation_status == "UNMAPPED_UNEXPECTED"]
        logs.append({
            "step": "mapping_audit",
            "status": "PASS" if len(unexpected) == 0 else "FAIL",
            "total_columns_audited": len(df_test.columns),
            "audit_records": len(audit_records),
            "unexpected_unmapped": unexpected,
            "audit_csv": audit_csv,
        })

        # 3. Sample Active-Bolus TimeWindow Knowledge Graph (PID 559)
        # Prefer a window containing both a target bolus at t AND a prior historical bolus (< t)
        slicer = WindowSlicer(window_minutes=120, step_minutes=5, stride_minutes=5, include_all_bolus=True)
        df_559 = df_test[df_test["patient_id"].astype(str) == "559"].copy()
        sample_slice = None
        fallback_active = None
        for ws in slicer.slice_dataframe(df_559, drop_invalid_cgm=False):
            if ws.target_dose > 0.0:
                if fallback_active is None:
                    fallback_active = ws
                prior_boluses = int((ws.data.iloc[:-1]["target_has_bolus"] == 1).sum())
                if prior_boluses > 0:
                    sample_slice = ws
                    break
        if sample_slice is None:
            sample_slice = fallback_active or next(slicer.slice_dataframe(df_559, drop_invalid_cgm=False))

        g_sample, sample_stats = self.mapper.populate_window_slice(
            sample_slice, include_ontology_schema=True
        )
        sample_ttl_path = os.path.join(rdf_dir, "sample_patient_559_window.ttl")
        g_sample.serialize(destination=sample_ttl_path, format="turtle")

        # Reload check + strict zero-leakage verification on reloaded Turtle graph
        g_sample_reloaded = rdflib.Graph()
        g_sample_reloaded.parse(sample_ttl_path, format="turtle")
        pred_iso = pd.to_datetime(sample_slice.prediction_time).isoformat()
        leaked_bolus = [
            str(obs)
            for obs in g_sample_reloaded.subjects(RDF.type, DBO.BolusInsulinAdministration)
            if str(g_sample_reloaded.value(obs, DBO.timestamp)) == pred_iso
        ]
        sample_stats["reloaded_triples"] = len(g_sample_reloaded)
        sample_stats["leaked_target_bolus_uris"] = leaked_bolus
        sample_stats["turtle_path"] = sample_ttl_path
        logs.append({
            "step": "sample_window_rdf",
            "status": "PASS" if (len(g_sample_reloaded) == len(g_sample) and len(leaked_bolus) == 0) else "FAIL",
            "window_id": sample_slice.window_id,
            "triples": len(g_sample),
            "reloaded_triples": len(g_sample_reloaded),
            "leaked_target_bolus_count": len(leaked_bolus),
        })

        # 4. Per-Patient RDF Graph Population (Test Split Across All 12 Patients)
        per_patient_stats: Dict[str, Any] = {}
        all_patient_uris = set()
        all_obs_uris = set()
        agg_class_counts: Dict[str, int] = {}
        total_triples_patients = 0
        total_observations_patients = 0

        for pid, df_p in df_test.groupby("patient_id", sort=True):
            pid_str = str(pid)
            df_sub = df_p.sort_values("timestamp")
            if max_rows_per_patient is not None:
                df_sub = df_sub.iloc[:max_rows_per_patient]

            # Set cutoff to max timestamp of patient slice so final instant target bolus is never leaked
            cutoff_ts = df_sub["timestamp"].max()
            g_p, p_stats = self.mapper.populate_dataframe(
                df_sub,
                window_id=f"p{pid_str}_test_timeline",
                prediction_cutoff_ts=cutoff_ts,
                include_ontology_schema=False,
                add_temporal_precedence=True,
            )
            ttl_p = os.path.join(rdf_dir, f"patient_{pid_str}_test.ttl")
            g_p.serialize(destination=ttl_p, format="turtle")

            p_uri = str(self.mapper.patient_uri(pid_str))
            all_patient_uris.add(p_uri)
            obs_subjects = set(str(s) for s in g_p.subjects(DBO.canonicalFeature, None))
            all_obs_uris.update(obs_subjects)

            total_triples_patients += p_stats["total_triples"]
            total_observations_patients += p_stats["observations"]
            for cls_name, cnt in p_stats["counts_by_class"].items():
                agg_class_counts[cls_name] = agg_class_counts.get(cls_name, 0) + cnt

            p_stats["rows_processed"] = len(df_sub)
            p_stats["turtle_path"] = ttl_p
            per_patient_stats[pid_str] = p_stats

        unique_patient_uris_ok = len(all_patient_uris) == len(per_patient_stats)
        unique_obs_uris_ok = len(all_obs_uris) == total_observations_patients
        logs.append({
            "step": "patient_rdf_population",
            "status": "PASS" if (unique_patient_uris_ok and unique_obs_uris_ok) else "FAIL",
            "patients_populated": len(per_patient_stats),
            "unique_patient_uris": len(all_patient_uris),
            "total_observations": total_observations_patients,
            "unique_observation_uris": len(all_obs_uris),
            "total_triples": total_triples_patients,
        })

        elapsed_sec = round(time.time() - t0, 2)
        summary = {
            "ontology_validation": ont_res,
            "mapping_audit_summary": {
                "total_columns_audited": len(df_test.columns),
                "audit_records": len(audit_records),
                "unexpected_unmapped": unexpected,
            },
            "sample_window": sample_stats,
            "patient_population_summary": {
                "patients_count": len(per_patient_stats),
                "unique_patient_uris": len(all_patient_uris),
                "unique_observation_uris": len(all_obs_uris),
                "total_observations": total_observations_patients,
                "total_triples": total_triples_patients,
                "counts_by_class": agg_class_counts,
                "per_patient": per_patient_stats,
            },
            "elapsed_seconds": elapsed_sec,
        }

        stats_path = os.path.join(self.output_dir, "rdf_population_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        log_path = os.path.join(self.output_dir, "validation_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump({"overall_status": "PASS" if all(l["status"] == "PASS" for l in logs) else "FAIL", "steps": logs}, f, indent=2)

        return summary

"""
Clinical Observation Mapper & RDFLib Triple Populator (Module 2).

Translates Module 1 corrected canonical DataFrames (and TimeWindowSlice objects)
into OWL 2 / RDF triples stored in an RDFLib Graph, while preserving:
- Stable, globally unique Patient, TimeWindow, and Observation URIs
- Real physical values and standardized units (xsd:float, xsd:dateTime, xsd:string)
- Semantic links: Patient -> TimeWindow, Patient -> Observation -> TimeWindow,
  TimeWindow -> Observation, and sparse chronological temporallyPrecedes chains
- Strict zero target leakage: current target bolus at t_pred never enters RDF
- Non-fabrication of unavailable modalities (respects has_* and *_missing_mask)
- Full column-level mapping audit with zero silent discards
"""

from dataclasses import dataclass, asdict
from datetime import datetime
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import rdflib
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import OWL, RDF, RDFS, XSD

from module2.ontology.ontology_parser import OntologyParser, OntologySchema
from module2.ontology.schema_types import (
    CLINICAL_MODALITY_SPECS,
    DEFAULT_ONTOLOGY_URI,
)

DBO = Namespace(DEFAULT_ONTOLOGY_URI)
DBI = Namespace("http://example.org/diabetes-ontology/instance/")


@dataclass
class MappingAuditRecord:
    source_feature: str
    canonical_feature: str
    ontology_class: str
    rdf_predicate: str
    unit: str
    transformation: str
    availability: str
    non_null_count: int
    active_event_count: int
    validation_status: str


def _sanitize_uri_token(val: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val).strip())


class ClinicalObservationMapper:
    """
    Maps corrected Module 1 tabular records into RDFLib RDF triples grounded in
    diabetes_insulin_ontology.owl and audits 100% of DataFrame columns.
    """

    def __init__(
        self,
        ontology_path: str = "diabetes_insulin_ontology.owl",
        scaler_params_path: Optional[str] = None,
        manifest_path: Optional[str] = None,
    ):
        self.ontology_path = ontology_path
        self.parser = OntologyParser(ontology_path)
        self.schema: OntologySchema = self.parser.parse()
        self.inverse_scaler: Dict[str, Tuple[float, float]] = {}
        self.manifest: Dict[str, Any] = {}

        if scaler_params_path and os.path.exists(scaler_params_path):
            with open(scaler_params_path, "r", encoding="utf-8") as f:
                sp = json.load(f)
            for feat, mean_v, scale_v in zip(
                sp.get("features", []), sp.get("means", []), sp.get("scales", [])
            ):
                self.inverse_scaler[feat] = (float(mean_v), float(scale_v))

        if manifest_path and os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                self.manifest = json.load(f)

    # ------------------------------------------------------------------
    # Stable URI Builders
    # ------------------------------------------------------------------
    @staticmethod
    def patient_uri(patient_id: Any) -> rdflib.URIRef:
        return DBI[f"patient/{_sanitize_uri_token(patient_id)}"]

    @staticmethod
    def window_uri(window_id: Any) -> rdflib.URIRef:
        return DBI[f"window/{_sanitize_uri_token(window_id)}"]

    @staticmethod
    def observation_uri(
        patient_id: Any,
        split_label: Any,
        ts: pd.Timestamp,
        owl_class: str,
        canonical_feature: str,
    ) -> rdflib.URIRef:
        ts_tok = pd.to_datetime(ts).strftime("%Y%m%dT%H%M%S")
        return DBI[
            f"obs/{_sanitize_uri_token(patient_id)}/"
            f"{_sanitize_uri_token(split_label)}/{ts_tok}/"
            f"{_sanitize_uri_token(owl_class)}/{_sanitize_uri_token(canonical_feature)}"
        ]

    @staticmethod
    def init_rdf_graph(ontology_path: Optional[str] = None) -> Graph:
        """Create a new RDFLib Graph bound with standard ontology prefixes."""
        g = Graph()
        g.bind("dbo", DBO)
        g.bind("dbi", DBI)
        g.bind("owl", OWL)
        g.bind("rdf", RDF)
        g.bind("rdfs", RDFS)
        g.bind("xsd", XSD)
        if ontology_path and os.path.exists(ontology_path):
            g.parse(ontology_path, format="xml")
        return g

    # ------------------------------------------------------------------
    # Physical Value Extraction (Never uses scaled > 0 as presence test)
    # ------------------------------------------------------------------
    def _extract_observation_value(
        self, row: Dict[str, Any], spec: Dict[str, Any]
    ) -> Optional[float]:
        feat = spec["canonical_feature"]
        raw_col = spec["raw_reference_col"]
        pres_col = spec["presence_flag_col"]
        miss_col = spec["missing_mask_col"]
        avail_col = spec["availability_flag_col"]

        # 1. Explicit cohort/patient modality availability check
        if avail_col is not None and avail_col in row:
            v = row[avail_col]
            if v is None or pd.isna(v) or int(v) != 1:
                return None

        # 2. Explicit missingness mask check
        if miss_col is not None and miss_col in row:
            v = row[miss_col]
            if v is None or pd.isna(v) or int(v) != 0:
                return None

        # 3. Explicit binary event presence flag check
        if pres_col is not None:
            if pres_col not in row:
                return None
            v = row[pres_col]
            if v is None or pd.isna(v) or int(v) != 1:
                return None

        # Binary behavioral flags (sleep_flag / exercise_flag)
        if feat in ("sleep_flag", "exercise_flag"):
            return 1.0

        # 4. Read exact raw value if preserved; otherwise inverse-scale via scaler_params.json
        if raw_col is not None and raw_col in row and pd.notna(row[raw_col]):
            val = float(row[raw_col])
        elif feat in row and pd.notna(row[feat]):
            val = float(row[feat])
            if feat in self.inverse_scaler:
                mean_v, scale_v = self.inverse_scaler[feat]
                val = val * scale_v + mean_v
        else:
            return None

        if np.isnan(val):
            return None
        return float(val)

    # ------------------------------------------------------------------
    # RDFLib Population: Window & Patient Timeline
    # ------------------------------------------------------------------
    def populate_dataframe(
        self,
        df: pd.DataFrame,
        graph: Optional[Graph] = None,
        window_id: Optional[str] = None,
        prediction_cutoff_ts: Optional[pd.Timestamp] = None,
        include_ontology_schema: bool = False,
        add_temporal_precedence: bool = True,
    ) -> Tuple[Graph, Dict[str, Any]]:
        """
        Populate RDFLib triples from a Module 1 DataFrame.

        Args:
            df: Chronologically ordered DataFrame for one patient/window.
            graph: Optional existing RDFLib Graph to append to.
            window_id: Optional TimeWindow identifier; when supplied, creates a TimeWindow
                       individual and links Patient -> Observation -> TimeWindow and
                       TimeWindow -> hasObservation -> Observation.
            prediction_cutoff_ts: Prediction timestamp t. Any observation at > t is excluded,
                                  and BolusInsulinAdministration at >= t is strictly excluded.
            include_ontology_schema: Whether to embed TBox axioms from .owl into graph.
            add_temporal_precedence: Whether to link consecutive same-modality observations
                                     via dbo:temporallyPrecedes.
        """
        g = graph if graph is not None else self.init_rdf_graph(
            self.ontology_path if include_ontology_schema else None
        )
        if df.empty:
            return g, {
                "total_triples": len(g),
                "patients": 0,
                "windows": 0,
                "observations": 0,
                "excluded_target_boluses": 0,
                "counts_by_class": {},
            }

        df_sorted = df.copy()
        df_sorted["_ts_dt"] = pd.to_datetime(df_sorted["timestamp"])
        df_sorted.sort_values("_ts_dt", inplace=True)

        cutoff_dt = pd.to_datetime(prediction_cutoff_ts) if prediction_cutoff_ts is not None else None

        seen_patients: Set[rdflib.URIRef] = set()
        seen_obs: Set[rdflib.URIRef] = set()
        counts_by_class: Dict[str, int] = {}
        excluded_target_boluses = 0
        last_obs_per_stream: Dict[Tuple[str, str], rdflib.URIRef] = {}

        win_uri: Optional[rdflib.URIRef] = None
        if window_id is not None:
            win_uri = self.window_uri(window_id)
            start_ts = df_sorted["_ts_dt"].min()
            end_ts = cutoff_dt if cutoff_dt is not None else df_sorted["_ts_dt"].max()
            g.add((win_uri, RDF.type, DBO.TimeWindow))
            g.add((win_uri, DBO.windowId, Literal(str(window_id), datatype=XSD.string)))
            g.add((win_uri, DBO.windowStart, Literal(start_ts.isoformat(), datatype=XSD.dateTime)))
            g.add((win_uri, DBO.windowEnd, Literal(end_ts.isoformat(), datatype=XSD.dateTime)))

        max_ts_dt = df_sorted["_ts_dt"].max()
        for row in df_sorted.to_dict("records"):
            ts_dt: pd.Timestamp = row["_ts_dt"]
            if cutoff_dt is not None and ts_dt > cutoff_dt:
                continue

            pid = str(row.get("patient_id", "unknown"))
            split_lbl = str(row.get("split_label", "unknown"))
            p_uri = self.patient_uri(pid)
            if p_uri not in seen_patients:
                seen_patients.add(p_uri)
                g.add((p_uri, RDF.type, DBO.Patient))
                g.add((p_uri, DBO.patientId, Literal(pid, datatype=XSD.string)))
                if win_uri is not None:
                    g.add((p_uri, DBO.hasTimeWindow, win_uri))

            ts_literal = Literal(ts_dt.isoformat(), datatype=XSD.dateTime)

            for spec in CLINICAL_MODALITY_SPECS:
                feat = spec["canonical_feature"]
                owl_cls = spec["owl_class"]

                # Strict zero target leakage: NEVER add BolusInsulinAdministration at/after cutoff_dt
                if feat == "historical_bolus_dose":
                    t_flag = row.get("target_has_bolus", 0)
                    has_b = 0 if (t_flag is None or pd.isna(t_flag)) else int(t_flag)
                    if cutoff_dt is not None and ts_dt >= cutoff_dt:
                        if has_b == 1:
                            excluded_target_boluses += 1
                        continue
                    if cutoff_dt is None and ts_dt == max_ts_dt:
                        # Even without explicit cutoff, isolate the final timestamp target
                        if has_b == 1:
                            excluded_target_boluses += 1
                        continue

                val = self._extract_observation_value(row, spec)
                if val is None:
                    continue

                o_uri = self.observation_uri(pid, split_lbl, ts_dt, owl_cls, feat)
                if o_uri in seen_obs:
                    continue
                seen_obs.add(o_uri)

                g.add((o_uri, RDF.type, DBO[owl_cls]))
                g.add((p_uri, DBO.hasPatientObservation, o_uri))
                if win_uri is not None:
                    g.add((o_uri, DBO.occursInTimeWindow, win_uri))
                    g.add((win_uri, DBO.hasObservation, o_uri))

                g.add((o_uri, DBO.timestamp, ts_literal))
                g.add((o_uri, DBO[spec["value_predicate"]], Literal(float(val), datatype=XSD.float)))
                g.add((o_uri, DBO.hasUnit, Literal(spec["unit"], datatype=XSD.string)))
                g.add((o_uri, DBO.canonicalFeature, Literal(feat, datatype=XSD.string)))

                for ex_pred, ex_val in spec.get("extra_literals", {}).items():
                    g.add((o_uri, DBO[ex_pred], Literal(ex_val, datatype=XSD.string)))

                counts_by_class[owl_cls] = counts_by_class.get(owl_cls, 0) + 1

                if add_temporal_precedence:
                    stream_key = (pid, feat)
                    prev_uri = last_obs_per_stream.get(stream_key)
                    if prev_uri is not None:
                        g.add((prev_uri, DBO.temporallyPrecedes, o_uri))
                    last_obs_per_stream[stream_key] = o_uri

        stats = {
            "total_triples": len(g),
            "patients": len(seen_patients),
            "windows": 1 if win_uri is not None else 0,
            "observations": len(seen_obs),
            "excluded_target_boluses": excluded_target_boluses,
            "counts_by_class": counts_by_class,
        }
        return g, stats

    def populate_window_slice(
        self,
        window_slice: Any,
        include_ontology_schema: bool = False,
    ) -> Tuple[Graph, Dict[str, Any]]:
        """Populate an RDFLib Graph from a Module 2 TimeWindowSlice with strict target isolation."""
        g, stats = self.populate_dataframe(
            df=window_slice.data,
            window_id=window_slice.window_id,
            prediction_cutoff_ts=window_slice.prediction_time,
            include_ontology_schema=include_ontology_schema,
            add_temporal_precedence=True,
        )
        stats["supervised_target_dose"] = float(window_slice.target_dose)
        stats["prediction_time"] = str(window_slice.prediction_time)
        stats["window_id"] = str(window_slice.window_id)
        return g, stats

    # ------------------------------------------------------------------
    # Mapping Completeness & Traceability Audit (All DataFrame Columns)
    # ------------------------------------------------------------------
    def audit_mapping(self, df: pd.DataFrame) -> List[MappingAuditRecord]:
        """
        Audit every column in a corrected Module 1 DataFrame, ensuring zero silent discards.
        """
        records: List[MappingAuditRecord] = []
        accounted_cols: Set[str] = set()

        # 1. Directly mapped clinical modalities
        for spec in CLINICAL_MODALITY_SPECS:
            feat = spec["canonical_feature"]
            src_col = spec["raw_reference_col"] or feat
            accounted_cols.add(feat)
            if spec["raw_reference_col"]:
                accounted_cols.add(spec["raw_reference_col"])
            if feat == "historical_bolus_dose":
                # Uses target_* strictly at t_obs < t_pred
                non_null = int(df["target_current_bolus_dose"].notna().sum()) if "target_current_bolus_dose" in df.columns else 0
                active_cnt = int((df.get("target_has_bolus", pd.Series(dtype=int)) == 1).sum())
                avail = "HISTORICAL_ONLY (t < t_pred)" if active_cnt > 0 else "UNAVAILABLE"
                status = "MAPPED_CAUSAL_HISTORICAL"
            else:
                present = src_col in df.columns or feat in df.columns
                col_to_count = src_col if src_col in df.columns else feat
                non_null = int(df[col_to_count].notna().sum()) if present else 0
                if spec["presence_flag_col"] and spec["presence_flag_col"] in df.columns:
                    active_cnt = int((df[spec["presence_flag_col"]] == 1).sum())
                elif spec["missing_mask_col"] and spec["missing_mask_col"] in df.columns:
                    active_cnt = int(((df[spec["missing_mask_col"]] == 0) & df[col_to_count].notna()).sum())
                else:
                    active_cnt = non_null
                avail = "AVAILABLE" if active_cnt > 0 else "UNAVAILABLE"
                status = "MAPPED" if self.schema.is_valid_class(spec["owl_class"]) else "INVALID_OWL_CLASS"

            records.append(MappingAuditRecord(
                source_feature=src_col,
                canonical_feature=feat,
                ontology_class=spec["owl_class"],
                rdf_predicate=f"dbo:{spec['value_predicate']}",
                unit=spec["unit"],
                transformation=spec["transformation"],
                availability=avail,
                non_null_count=non_null,
                active_event_count=active_cnt,
                validation_status=status,
            ))

        # 2. Identity & Metadata anchors
        meta_specs = {
            "patient_id": ("Patient", "dbo:patientId", "string", "Direct patient URI & identifier"),
            "timestamp": ("Observation", "dbo:timestamp", "xsd:dateTime", "Chronological grid timestamp"),
            "dataset_source": ("(Context Metadata)", "-", "string", "Provenance metadata (OhioT1DM)"),
            "cohort": ("(Context Metadata)", "-", "string", "Cohort metadata (2018 vs 2020)"),
            "split_label": ("(Context Metadata)", "-", "string", "Chronological partition label (train/val/test)"),
        }
        for col, (cls_name, pred, unit, trans) in meta_specs.items():
            if col in df.columns:
                accounted_cols.add(col)
                records.append(MappingAuditRecord(
                    source_feature=col,
                    canonical_feature=col,
                    ontology_class=cls_name,
                    rdf_predicate=pred,
                    unit=unit,
                    transformation=trans,
                    availability="AVAILABLE",
                    non_null_count=int(df[col].notna().sum()),
                    active_event_count=len(df),
                    validation_status="MAPPED_METADATA",
                ))

        # 3. Supervised Targets (Explicitly excluded from input RDF)
        for col in sorted(c for c in df.columns if c.startswith("target_")):
            accounted_cols.add(col)
            records.append(MappingAuditRecord(
                source_feature=col,
                canonical_feature=col,
                ontology_class="(Supervised Target Only)",
                rdf_predicate="EXCLUDED_FROM_INPUT_RDF",
                unit="U" if "dose" in col or "bolus" in col or "insulin" in col else "flag",
                transformation="Strictly isolated from input RDF triples to prevent target leakage",
                availability="TARGET_ONLY",
                non_null_count=int(df[col].notna().sum()),
                active_event_count=int((df[col] > 0).sum()) if pd.api.types.is_numeric_dtype(df[col]) else 0,
                validation_status="EXCLUDED_TARGET_ISOLATED",
            ))

        # 4. Control Flags, Missingness Masks, Raw References & Sanitized Lag-1 Companions
        for col in df.columns:
            if col in accounted_cols:
                continue
            if (
                col.endswith("_raw")
                or col.startswith("has_")
                or col.endswith("_missing_mask")
                or col in (
                    "cgm_interpolated",
                    "bolus_dose",
                    "bolus_type",
                    "meal_type",
                    "effective_basal_rate",
                    "basal_step_units",
                    "total_insulin_step",
                    "prev_bolus_dose",
                    "prev_has_bolus_event",
                    "prev_total_insulin_step",
                )
            ):
                accounted_cols.add(col)
                records.append(MappingAuditRecord(
                    source_feature=col,
                    canonical_feature=col,
                    ontology_class="(Control / Guard / Reference)",
                    rdf_predicate="MAPPING_GUARD_OR_REFERENCE",
                    unit="flag_or_raw",
                    transformation="Controls RDF node instantiation, physical recovery, or lag-1 bolus safety",
                    availability="AVAILABLE" if df[col].notna().any() else "UNAVAILABLE",
                    non_null_count=int(df[col].notna().sum()),
                    active_event_count=int(df[col].notna().sum()),
                    validation_status="CONTROL_GUARD_ACCOUNTED",
                ))

        # 5. Unmapped Derived Temporal / Contextual Features (Explicitly reported, never silently dropped)
        derived_known = set()
        if self.manifest and "categorized_manifest" in self.manifest:
            cm = self.manifest["categorized_manifest"]
            for grp in [
                "derived_glucose_features",
                "derived_nutrition_features",
                "derived_insulin_features",
                "derived_temporal_features",
                "derived_wearable_features",
                "presence_and_missingness_flags",
            ]:
                derived_known.update(cm.get(grp, []))

        for col in df.columns:
            if col in accounted_cols:
                continue
            accounted_cols.add(col)
            if col in derived_known or col in ("work_flag", "hypo_event_flag", "is_hypo", "is_target_range", "is_hyper", "is_weekend"):
                status = "UNMAPPED_DERIVED_OR_CONTEXTUAL"
                reason = "Module 1 derived temporal/contextual feature (retained for tabular/fused models; no OWL observation class)"
            else:
                status = "UNMAPPED_UNEXPECTED"
                reason = "Column present in DataFrame without explicit ontology mapping rule"
            records.append(MappingAuditRecord(
                source_feature=col,
                canonical_feature=col,
                ontology_class="(Unmapped)",
                rdf_predicate="NONE",
                unit="-",
                transformation=reason,
                availability="AVAILABLE" if df[col].notna().any() else "UNAVAILABLE",
                non_null_count=int(df[col].notna().sum()),
                active_event_count=int(df[col].notna().sum()),
                validation_status=status,
            ))

        return records

    @staticmethod
    def save_mapping_audit(records: List[MappingAuditRecord], output_dir: str) -> Tuple[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        rows = [asdict(r) for r in records]
        df_audit = pd.DataFrame(rows)
        csv_path = os.path.join(output_dir, "mapping_audit.csv")
        json_path = os.path.join(output_dir, "mapping_audit.json")
        df_audit.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        return csv_path, json_path

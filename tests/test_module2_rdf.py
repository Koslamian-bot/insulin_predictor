"""
Dedicated Test Suite for Phase 2 (Module 2: OWL 2 Ontology & RDFLib Knowledge Representation).

Covers all 14 validation scenarios:
1. OWL ontology loading
2. Class and property verification (domains, ranges, hierarchy)
3. RDF triple generation
4. Patient URI uniqueness
5. Observation URI uniqueness
6. Correct numerical values and units (xsd:float, hasUnit)
7. Timestamp preservation (xsd:dateTime)
8. Missing-modality handling (zero fabrication)
9. Current target bolus exclusion
10. Historical bolus mapping
11. Correct Patient -> Observation -> TimeWindow relationships
12. Module 1 corrected dataset compatibility (flags, raw refs, inverse scaling)
13. RDF graph serialization and reload (Turtle round-trip)
14. Mapping completeness audit (zero silent discards)
"""

from datetime import datetime, timedelta
import os
import tempfile
import unittest
import numpy as np
import pandas as pd
import rdflib
from rdflib.namespace import RDF, XSD

from module2.ontology.ontology_parser import OntologyParser
from module2.ontology.ontology_validator import OntologyValidator
from module2.ontology.schema_types import ONTOLOGY_CLASSES, ONTOLOGY_PROPERTIES
from module2.mapping.mapper import ClinicalObservationMapper, DBO


def _make_corrected_df(
    patient_id: str = "559",
    include_hr: bool = True,
    target_bolus_at_t: float = 5.5,
) -> pd.DataFrame:
    t0 = pd.Timestamp("2026-01-01 10:00:00")
    rows = []
    # 4 steps: t0 (historical), t0+5m (historical meal + bolus), t0+10m, t0+15m (prediction time t)
    for k in range(4):
        ts = t0 + pd.Timedelta(minutes=5 * k)
        is_hist_event = (k == 1)
        is_pred = (k == 3)
        rows.append({
            "timestamp": ts,
            "patient_id": patient_id,
            "dataset_source": "OhioT1DM",
            "cohort": "2018" if include_hr else "2020",
            "split_label": "test",
            # Scaled values (deliberately negative for meal/steps to catch scaled > 0 bugs!)
            "cgm_glucose": -0.5 + 0.1 * k,
            "cgm_glucose_raw": 125.0 + 5.0 * k,
            "cgm_missing_mask": 1 if k == 2 else 0,  # step 2 CGM missing!
            "fingerstick_glucose": (130.0 - 150.0) / 50.0 if k == 0 else np.nan,
            "meal_carbs": -0.05 if is_hist_event else -0.09,  # negative even for 1g meal!
            "meal_carbs_raw": 1.0 if is_hist_event else 0.0,
            "has_meal_event": 1 if is_hist_event else 0,
            "basal_rate": 0.0,
            "basal_rate_raw": np.nan if k == 0 else 0.85,
            "basal_missing_mask": 1 if k == 0 else 0,
            "temp_basal_rate": 1.2 if k == 1 else np.nan,
            "temp_basal_rate_raw": 1.2 if k == 1 else np.nan,
            "has_temp_basal_event": 1 if k == 1 else 0,
            "heart_rate": (76.0 - 80.0) / 15.0 if include_hr else np.nan,
            "has_heart_rate": 1 if include_hr else 0,
            "heart_rate_missing_mask": 0 if include_hr else 1,
            "skin_temperature": (91.0 - 89.0) / 2.0 if include_hr else np.nan,
            "has_skin_temperature": 1 if include_hr else 0,
            "skin_temperature_missing_mask": 0 if include_hr else 1,
            "air_temperature": np.nan,
            "has_air_temperature": 0,
            "air_temperature_missing_mask": 1,
            "gsr": np.nan,
            "has_gsr": 0,
            "gsr_missing_mask": 1,
            "acceleration": np.nan if include_hr else 0.5,
            "has_acceleration": 0 if include_hr else 1,
            "acceleration_missing_mask": 1 if include_hr else 0,
            "steps": -0.1,
            "steps_raw": 12.0 if k == 1 else 0.0,
            "has_steps": 1 if include_hr else 0,
            "has_steps_event": 1 if (include_hr and k == 1) else 0,
            "sleep_flag": 1 if k == 0 else 0,
            "exercise_flag": 1 if k == 1 else 0,
            "target_current_bolus_dose": 3.25 if is_hist_event else (target_bolus_at_t if is_pred else 0.0),
            "target_has_bolus": 1 if (is_hist_event or (is_pred and target_bolus_at_t > 0)) else 0,
        })
    return pd.DataFrame(rows)


class TestModule2RDFRepresentation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ontology_path = "diabetes_insulin_ontology.owl"
        cls.validator = OntologyValidator(cls.ontology_path)
        cls.mapper = ClinicalObservationMapper(ontology_path=cls.ontology_path)
        cls.mapper.inverse_scaler = {
            "fingerstick_glucose": (150.0, 50.0),
            "heart_rate": (80.0, 15.0),
            "skin_temperature": (89.0, 2.0),
            "acceleration": (1.0, 2.0),
        }

    def test_01_owl_ontology_loading(self):
        schema = OntologyParser(self.ontology_path).parse()
        self.assertGreaterEqual(len(schema.classes), 18)
        self.assertTrue(ONTOLOGY_CLASSES.issubset(schema.classes))
        all_props = set(schema.object_properties) | set(schema.datatype_properties)
        self.assertTrue(ONTOLOGY_PROPERTIES.issubset(all_props))

    def test_02_class_and_property_verification(self):
        res = self.validator.validate()
        self.assertEqual(res["status"], "PASS", f"Ontology issues: {res['issues']}")
        self.assertEqual(res["issues"], [])
        self.assertFalse(res["automated_dl_reasoner_executed"])
        op_names = {p["property"] for p in res["object_properties"]}
        self.assertTrue({"hasTimeWindow", "hasObservation", "hasPatientObservation", "occursInTimeWindow", "temporallyPrecedes"}.issubset(op_names))
        dp_names = {p["property"] for p in res["datatype_properties"]}
        self.assertIn("hasUnit", dp_names)
        self.assertIn("tempBasalRate", dp_names)

    def test_03_rdf_triple_generation(self):
        df = _make_corrected_df()
        g, stats = self.mapper.populate_dataframe(
            df, window_id="w_test_1", prediction_cutoff_ts=df["timestamp"].max()
        )
        self.assertGreater(len(g), 0)
        self.assertEqual(stats["total_triples"], len(g))
        self.assertGreater(stats["observations"], 0)

    def test_04_patient_uri_uniqueness(self):
        df1 = _make_corrected_df(patient_id="559")
        df2 = _make_corrected_df(patient_id="563")
        g, _ = self.mapper.populate_dataframe(df1, window_id="w_559", prediction_cutoff_ts=df1["timestamp"].max())
        g, _ = self.mapper.populate_dataframe(df2, graph=g, window_id="w_563", prediction_cutoff_ts=df2["timestamp"].max())
        patients = list(g.subjects(RDF.type, DBO.Patient))
        self.assertEqual(len(patients), 2)
        self.assertNotEqual(str(patients[0]), str(patients[1]))

    def test_05_observation_uri_uniqueness(self):
        df = _make_corrected_df()
        g, stats = self.mapper.populate_dataframe(
            df, window_id="w_uniq", prediction_cutoff_ts=df["timestamp"].max()
        )
        obs_uris = list(g.subjects(DBO.canonicalFeature, None))
        self.assertEqual(len(obs_uris), len(set(obs_uris)))
        self.assertEqual(len(obs_uris), stats["observations"])

    def test_06_numerical_values_and_units(self):
        df = _make_corrected_df()
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_val", prediction_cutoff_ts=df["timestamp"].max()
        )
        # Check GlucoseObservation (CGM step 0 = 125.0 mg/dL, Fingerstick step 0 = 130.0 mg/dL)
        glucose_vals = sorted(
            (str(g.value(o, DBO.glucoseSourceType)), float(g.value(o, DBO.glucoseValue)), str(g.value(o, DBO.hasUnit)))
            for o in g.subjects(RDF.type, DBO.GlucoseObservation)
        )
        self.assertIn(("CGM", 125.0, "mg/dL"), glucose_vals)
        self.assertIn(("Fingerstick", 130.0, "mg/dL"), glucose_vals)

        # Check inverse-scaled HeartRateObservation = 76.0 BPM
        hr_nodes = list(g.subjects(RDF.type, DBO.HeartRateObservation))
        self.assertEqual(len(hr_nodes), 4)
        self.assertAlmostEqual(float(g.value(hr_nodes[0], DBO.heartRateValue)), 76.0, places=4)
        self.assertEqual(str(g.value(hr_nodes[0], DBO.hasUnit)), "BPM")

        # Check TempBasalInsulinAdministration uses tempBasalRate = 1.2 U/hr
        tb_nodes = list(g.subjects(RDF.type, DBO.TempBasalInsulinAdministration))
        self.assertEqual(len(tb_nodes), 1)
        self.assertAlmostEqual(float(g.value(tb_nodes[0], DBO.tempBasalRate)), 1.2, places=4)
        self.assertEqual(str(g.value(tb_nodes[0], DBO.hasUnit)), "U/hr")

    def test_07_timestamp_preservation(self):
        df = _make_corrected_df()
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_ts", prediction_cutoff_ts=df["timestamp"].max()
        )
        for obs in g.subjects(DBO.canonicalFeature, None):
            ts_lit = g.value(obs, DBO.timestamp)
            self.assertIsNotNone(ts_lit)
            self.assertEqual(ts_lit.datatype, XSD.dateTime)

    def test_08_missing_modality_handling_no_fabrication(self):
        df = _make_corrected_df(include_hr=True)
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_miss", prediction_cutoff_ts=df["timestamp"].max()
        )
        # Air temp, GSR, Accel unavailable -> 0 nodes
        self.assertEqual(len(list(g.subjects(RDF.type, DBO.AirTemperatureObservation))), 0)
        self.assertEqual(len(list(g.subjects(RDF.type, DBO.GalvanicSkinResponseObservation))), 0)
        self.assertEqual(len(list(g.subjects(RDF.type, DBO.AccelerationObservation))), 0)
        # CGM missing at step 2 -> only 3 CGM nodes + 1 Fingerstick = 4 GlucoseObservation
        cgm_nodes = [
            o for o in g.subjects(RDF.type, DBO.GlucoseObservation)
            if str(g.value(o, DBO.glucoseSourceType)) == "CGM"
        ]
        self.assertEqual(len(cgm_nodes), 3)
        # Basal missing at step 0 -> only 3 BasalInsulinAdministration nodes
        self.assertEqual(len(list(g.subjects(RDF.type, DBO.BasalInsulinAdministration))), 3)

    def test_09_current_target_bolus_exclusion(self):
        df_0 = _make_corrected_df(target_bolus_at_t=0.0)
        df_9 = _make_corrected_df(target_bolus_at_t=9.5)
        t_pred = df_9["timestamp"].max()

        g0, s0 = self.mapper.populate_dataframe(df_0, window_id="w_b0", prediction_cutoff_ts=t_pred)
        g9, s9 = self.mapper.populate_dataframe(df_9, window_id="w_b9", prediction_cutoff_ts=t_pred)

        # Target bolus at t_pred excluded; exact same triple count and zero bolus at t_pred
        self.assertEqual(len(g0), len(g9))
        self.assertEqual(s9["excluded_target_boluses"], 1)
        bolus_ts = [str(g9.value(o, DBO.timestamp)) for o in g9.subjects(RDF.type, DBO.BolusInsulinAdministration)]
        self.assertNotIn(t_pred.isoformat(), bolus_ts)

    def test_10_historical_bolus_mapping(self):
        df = _make_corrected_df(target_bolus_at_t=5.5)
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_hb", prediction_cutoff_ts=df["timestamp"].max()
        )
        boluses = list(g.subjects(RDF.type, DBO.BolusInsulinAdministration))
        self.assertEqual(len(boluses), 1)
        self.assertAlmostEqual(float(g.value(boluses[0], DBO.insulinDose)), 3.25, places=4)
        self.assertEqual(str(g.value(boluses[0], DBO.hasUnit)), "U")
        self.assertEqual(str(g.value(boluses[0], DBO.timestamp)), "2026-01-01T10:05:00")

    def test_11_patient_observation_timewindow_relationships(self):
        df = _make_corrected_df()
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_rel", prediction_cutoff_ts=df["timestamp"].max()
        )
        p_uri = self.mapper.patient_uri("559")
        w_uri = self.mapper.window_uri("w_rel")

        self.assertIn((p_uri, DBO.hasTimeWindow, w_uri), g)
        obs_list = list(g.subjects(DBO.canonicalFeature, None))
        self.assertGreater(len(obs_list), 0)
        for obs in obs_list:
            self.assertIn((p_uri, DBO.hasPatientObservation, obs), g)
            self.assertIn((obs, DBO.occursInTimeWindow, w_uri), g)
            self.assertIn((w_uri, DBO.hasObservation, obs), g)
        # Sequential temporallyPrecedes edges exist (e.g., CGM)
        self.assertGreater(len(list(g.triples((None, DBO.temporallyPrecedes, None)))), 0)

    def test_12_module1_corrected_dataset_compatibility(self):
        """Ensure small meal/steps with negative z-scores still map via explicit binary flags."""
        df = _make_corrected_df(include_hr=True)
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_compat", prediction_cutoff_ts=df["timestamp"].max()
        )
        # meal_carbs z-score is -0.05 (< 0!), yet has_meal_event==1 must instantiate 1.0g MealObservation
        meals = list(g.subjects(RDF.type, DBO.MealObservation))
        self.assertEqual(len(meals), 1)
        self.assertAlmostEqual(float(g.value(meals[0], DBO.carbohydrateAmount)), 1.0, places=4)

        steps = list(g.subjects(RDF.type, DBO.StepObservation))
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(float(g.value(steps[0], DBO.stepCount)), 12.0, places=4)

        # Also test against real Module 1 corrected CSV slice if available on disk
        m1_test = os.path.join("data", "module1_corrected", "processed", "canonical_test.csv")
        if os.path.exists(m1_test):
            real_mapper = ClinicalObservationMapper(
                ontology_path=self.ontology_path,
                scaler_params_path=os.path.join("data", "module1_corrected", "scalers", "scaler_params.json"),
                manifest_path=os.path.join("data", "module1_corrected", "reports", "feature_manifest.json"),
            )
            df_real = pd.read_csv(m1_test, nrows=50, low_memory=False)
            g_r, stats_r = real_mapper.populate_dataframe(
                df_real, window_id="real_559_head", prediction_cutoff_ts=pd.to_datetime(df_real["timestamp"]).max()
            )
            self.assertGreater(stats_r["observations"], 100)

    def test_13_rdf_serialization_and_reload(self):
        df = _make_corrected_df()
        g, _ = self.mapper.populate_dataframe(
            df, window_id="w_ser", prediction_cutoff_ts=df["timestamp"].max(), include_ontology_schema=True
        )
        with tempfile.TemporaryDirectory() as tmpd:
            ttl_path = os.path.join(tmpd, "test_graph.ttl")
            g.serialize(destination=ttl_path, format="turtle")
            g2 = rdflib.Graph()
            g2.parse(ttl_path, format="turtle")
            self.assertEqual(len(g), len(g2))

    def test_14_mapping_completeness_audit(self):
        m1_test = os.path.join("data", "module1_corrected", "processed", "canonical_test.csv")
        if os.path.exists(m1_test):
            real_mapper = ClinicalObservationMapper(
                ontology_path=self.ontology_path,
                scaler_params_path=os.path.join("data", "module1_corrected", "scalers", "scaler_params.json"),
                manifest_path=os.path.join("data", "module1_corrected", "reports", "feature_manifest.json"),
            )
            df_real = pd.read_csv(m1_test, nrows=200, low_memory=False)
            records = real_mapper.audit_mapping(df_real)
            unexpected = [r for r in records if r.validation_status == "UNMAPPED_UNEXPECTED"]
            self.assertEqual(unexpected, [], f"Silent/unaccounted columns found: {unexpected}")
            mapped = [r for r in records if r.validation_status.startswith("MAPPED")]
            self.assertGreaterEqual(len(mapped), 14)


if __name__ == "__main__":
    unittest.main()

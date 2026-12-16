"""
Scientific Validation & Causality Test Suite for Corrected Module 1.

Covers all 10 validation criteria:
1. Current bolus exclusion from all input features (perturbation invariance at t).
2. Historical IOB calculations (180-min DIA, strictly t_k < t, linear & Eq. 3 exponential).
3. Historical carbohydrate calculations (strictly t_k < t, no future meal leakage).
4. Strict chronological ordering across rows and splits.
5. No future CGM interpolation leakage across gaps.
6. Missing-value handling (causal LOCF cap, no fabricated 0s for unavailable wearables, no basal bfill).
7. Unit normalization correctness.
8. Train-only scaler fitting without NaN-to-zero bias.
9. Feature scaling compatibility with Module 2 graph construction (presence flags & raw refs preserved).
10. Target separation from model input features.
"""

from datetime import datetime, timedelta
import os
import unittest
import numpy as np
import pandas as pd

from module1.schema.canonical_schema import (
    CanonicalEvent,
    CanonicalPatientRecord,
    ModalityType,
    PatientMetadata,
)
from module1.preprocessing.cleaner import DataCleaner
from module1.preprocessing.unit_normalizer import UnitNormalizer
from module1.preprocessing.timestamp_sync import TimestampSynchronizer
from module1.preprocessing.missing_data import MissingDataHandler
from module1.preprocessing.feature_engineering import FeatureEngineer
from module1.preprocessing.target_builder import TargetBuilder
from module1.preprocessing.splitter_scaler import DatasetSplitter, LeakageSafeScaler


def _build_synthetic_record(
    bolus_at_target: float = 0.0,
    meal_at_target: float = 0.0,
    post_gap_cgm: float = 300.0,
    include_gap: bool = False,
    include_hr: bool = True,
) -> CanonicalPatientRecord:
    meta = PatientMetadata(
        patient_id="test_p1",
        dataset_source="Synthetic",
        cohort="2018",
        split_label="train",
    )
    rec = CanonicalPatientRecord(metadata=meta)
    t0 = datetime(2026, 1, 1, 8, 0, 0)

    # 36 steps = 3 hours (08:00 to 10:55), target step index = 24 (10:00)
    for i in range(36):
        ts = t0 + timedelta(minutes=5 * i)
        if include_gap and i in (21, 22):
            continue
        if include_gap and i >= 23:
            cgm_val = post_gap_cgm
        else:
            cgm_val = 110.0 + 1.5 * i
        rec.add_event(CanonicalEvent(ts, ModalityType.CGM_GLUCOSE, float(cgm_val)))
        if include_hr:
            rec.add_event(CanonicalEvent(ts, ModalityType.HEART_RATE, 72.0 + (i % 5)))

    # Basal begins at step 4 (08:20) to verify no backward-fill before 08:20
    rec.add_event(CanonicalEvent(t0 + timedelta(minutes=20), ModalityType.BASAL_RATE, 0.9))

    # Historical meal and bolus at step 12 (09:00, 60 min before t=10:00)
    rec.add_event(CanonicalEvent(t0 + timedelta(minutes=60), ModalityType.MEAL_CARBS, 40.0))
    rec.add_event(CanonicalEvent(t0 + timedelta(minutes=60), ModalityType.BOLUS_DOSE, 4.0, attributes={"type": "normal"}))

    # Prediction instant t = step 24 (10:00)
    t_pred = t0 + timedelta(minutes=120)
    if bolus_at_target > 0.0:
        rec.add_event(CanonicalEvent(t_pred, ModalityType.BOLUS_DOSE, bolus_at_target, attributes={"type": "normal"}))
    if meal_at_target > 0.0:
        rec.add_event(CanonicalEvent(t_pred, ModalityType.MEAL_CARBS, meal_at_target))

    # Future meal and bolus at step 30 (10:30, strictly after t=10:00)
    t_future = t0 + timedelta(minutes=150)
    rec.add_event(CanonicalEvent(t_future, ModalityType.MEAL_CARBS, 75.0))
    rec.add_event(CanonicalEvent(t_future, ModalityType.BOLUS_DOSE, 7.5, attributes={"type": "normal"}))
    return rec


def _run_patient_engine(rec: CanonicalPatientRecord, iob_tau_a_mins=None) -> pd.DataFrame:
    cleaned, _ = DataCleaner().clean(rec)
    norm, _ = UnitNormalizer().normalize(cleaned)
    synced = TimestampSynchronizer(grid_step_minutes=5).synchronize(norm)
    imputed = MissingDataHandler(max_cgm_interp_steps=3, max_sensor_interp_steps=3).process(synced)
    feat = FeatureEngineer(grid_step_minutes=5, dia_hours=3.0, iob_tau_a_mins=iob_tau_a_mins).compute_features(imputed)
    targets = TargetBuilder(grid_step_minutes=5, forward_horizons_mins=[30, 60]).build_targets(feat)
    return FeatureEngineer.sanitize_current_bolus_inputs(targets)


class TestModule1ScientificValidation(unittest.TestCase):

    def test_01_current_bolus_excluded_from_all_input_features(self):
        """Perturbing target bolus at t from 0 U to 12.5 U must not alter ANY input feature at t."""
        df_zero = _run_patient_engine(_build_synthetic_record(bolus_at_target=0.0))
        df_high = _run_patient_engine(_build_synthetic_record(bolus_at_target=12.5))

        t_pred = pd.Timestamp("2026-01-01 10:00:00")
        r0 = df_zero[df_zero["timestamp"] == t_pred].iloc[0]
        r1 = df_high[df_high["timestamp"] == t_pred].iloc[0]

        # Targets must reflect the change
        self.assertEqual(r0["target_current_bolus_dose"], 0.0)
        self.assertEqual(r1["target_current_bolus_dose"], 12.5)
        self.assertEqual(r0["target_has_bolus"], 0)
        self.assertEqual(r1["target_has_bolus"], 1)

        # Every single model input column + sanitized bolus/total columns at t must be bit-for-bit identical
        input_cols = FeatureEngineer.get_model_input_columns(df_zero)
        for col in input_cols + ["bolus_dose", "has_bolus_event", "total_insulin_step", "bolus_type"]:
            v0, v1 = r0[col], r1[col]
            if pd.isna(v0) and pd.isna(v1):
                continue
            self.assertEqual(v0, v1, f"LEAKAGE DETECTED in column '{col}' at prediction instant t!")

    def test_02_historical_iob_180min_and_formula(self):
        """Verify 180-min DIA, strict t_k < t, and both linear and paper Eq. 3 exponential formulas."""
        t0 = datetime(2026, 1, 1, 8, 0, 0)
        rec = CanonicalPatientRecord(PatientMetadata("p_iob", "Synthetic"))
        for i in range(45):
            rec.add_event(CanonicalEvent(t0 + timedelta(minutes=5 * i), ModalityType.CGM_GLUCOSE, 120.0))
        rec.add_event(CanonicalEvent(t0 + timedelta(minutes=30), ModalityType.BOLUS_DOSE, 6.0))

        # A. Causal 180-min linear decay (tau_a=None)
        df_lin = _run_patient_engine(rec, iob_tau_a_mins=None)
        self.assertAlmostEqual(df_lin.loc[6, "insulin_on_board"], 0.0)  # At bolus instant t (step 6): 0
        self.assertAlmostEqual(df_lin.loc[7, "insulin_on_board"], 6.0 * (1.0 - 5.0 / 180.0), places=6)
        self.assertAlmostEqual(df_lin.loc[24, "insulin_on_board"], 6.0 * (1.0 - 90.0 / 180.0), places=6)
        # At 180 min elapsed (step 6 + 36 = 42): must be 0.0
        self.assertAlmostEqual(df_lin.loc[42, "insulin_on_board"], 0.0, places=6)

        # B. Paper Eq. 3 exponential decay when tau_a is explicitly supplied (e.g., 60 min)
        df_exp = _run_patient_engine(rec, iob_tau_a_mins=60.0)
        self.assertAlmostEqual(df_exp.loc[6, "insulin_on_board"], 0.0)
        expected_30m = 6.0 * (1.0 - 30.0 / 180.0) * np.exp(-30.0 / 60.0)
        self.assertAlmostEqual(df_exp.loc[12, "insulin_on_board"], expected_30m, places=6)
        self.assertAlmostEqual(df_exp.loc[42, "insulin_on_board"], 0.0, places=6)

    def test_03_historical_carbohydrate_causality(self):
        """Verify carbs_past_* and time_since_last_meal_mins use ONLY historical meals < t."""
        df_no_meal = _run_patient_engine(_build_synthetic_record(meal_at_target=0.0))
        df_meal_at_t = _run_patient_engine(_build_synthetic_record(meal_at_target=65.0))

        t_pred = pd.Timestamp("2026-01-01 10:00:00")
        row0 = df_no_meal[df_no_meal["timestamp"] == t_pred].iloc[0]
        row1 = df_meal_at_t[df_meal_at_t["timestamp"] == t_pred].iloc[0]

        # At t=10:00, only the 09:00 (40g) meal is historical; 10:00 (65g) and 10:30 (75g) must NOT appear
        for col in ["carbs_past_30m", "carbs_past_60m", "carbs_past_120m", "carbs_past_240m", "time_since_last_meal_mins"]:
            self.assertEqual(row0[col], row1[col], f"Current/future meal leaked into '{col}' at t!")
        self.assertEqual(row1["carbs_past_30m"], 0.0)
        self.assertEqual(row1["carbs_past_60m"], 40.0)  # 09:00 is step 12; [t-60m, t-5m] = steps 12..23
        self.assertEqual(row1["carbs_past_120m"], 40.0)
        self.assertEqual(row1["time_since_last_meal_mins"], 60.0)

        # At t+5m (10:05), the 10:00 meal (65g) IS now historical
        row_after = df_meal_at_t[df_meal_at_t["timestamp"] == pd.Timestamp("2026-01-01 10:05:00")].iloc[0]
        self.assertEqual(row_after["carbs_past_30m"], 65.0)
        self.assertEqual(row_after["time_since_last_meal_mins"], 5.0)

    def test_04_strict_chronological_ordering_and_split_boundaries(self):
        """Verify monotonic timestamps within patients and zero train/val/test timestamp overlap."""
        df = _run_patient_engine(_build_synthetic_record())
        ts = pd.to_datetime(df["timestamp"])
        self.assertTrue(ts.is_monotonic_increasing)
        self.assertTrue(ts.is_unique)

        tr, va, te = DatasetSplitter.chronological_split(df, val_fraction=0.15, test_fraction=0.15)
        self.assertLess(pd.to_datetime(tr["timestamp"]).max(), pd.to_datetime(va["timestamp"]).min())
        self.assertLess(pd.to_datetime(va["timestamp"]).max(), pd.to_datetime(te["timestamp"]).min())

    def test_05_no_future_cgm_interpolation_leakage(self):
        """Changing CGM readings AFTER a 2-step gap must NOT alter imputed CGM inside the gap."""
        df_low = _run_patient_engine(_build_synthetic_record(include_gap=True, post_gap_cgm=90.0))
        df_high = _run_patient_engine(_build_synthetic_record(include_gap=True, post_gap_cgm=350.0))

        # Gap is at steps 21 (09:45) and 22 (09:50); post-gap starts at step 23 (09:55)
        for step_idx in (21, 22):
            self.assertEqual(df_low.loc[step_idx, "cgm_glucose"], df_high.loc[step_idx, "cgm_glucose"])
            self.assertEqual(df_low.loc[step_idx, "glucose_mean_30m"], df_high.loc[step_idx, "glucose_mean_30m"])
            self.assertEqual(df_low.loc[step_idx, "cgm_missing_mask"], 1)
            self.assertEqual(df_low.loc[step_idx, "cgm_interpolated"], 1)
        # Value carried forward must equal step 20 (110 + 1.5*20 = 140.0), untouched by post-gap 350.0
        self.assertAlmostEqual(df_high.loc[21, "cgm_glucose"], 140.0)
        self.assertAlmostEqual(df_high.loc[22, "cgm_glucose"], 140.0)

    def test_06_missing_value_handling_no_fabrication_or_basal_bfill(self):
        """Verify unavailable wearables stay NaN (not 0.0), long CGM gaps stay NaN, and no basal bfill."""
        # 1. Unavailable HR stays NaN with mask=1 and has_heart_rate=0
        df_no_hr = _run_patient_engine(_build_synthetic_record(include_hr=False))
        self.assertEqual(df_no_hr["has_heart_rate"].iloc[0], 0)
        self.assertTrue((df_no_hr["heart_rate_missing_mask"] == 1).all())
        self.assertTrue(df_no_hr["heart_rate"].isna().all())
        self.assertTrue(df_no_hr["hr_mean_30m"].isna().all())

        # 2. Leading steps before first basal record (step 4 = 08:20) must NOT be backfilled
        self.assertTrue(df_no_hr.loc[0:3, "basal_rate"].isna().all())
        self.assertTrue(df_no_hr.loc[0:3, "effective_basal_rate"].isna().all())
        self.assertTrue((df_no_hr.loc[0:3, "basal_missing_mask"] == 1).all())
        self.assertAlmostEqual(df_no_hr.loc[4, "effective_basal_rate"], 0.9)
        self.assertEqual(df_no_hr.loc[4, "basal_missing_mask"], 0)

        # 3. Long CGM gap (> 3 steps = 15 min) must remain NaN past step 3
        rec_long_gap = CanonicalPatientRecord(PatientMetadata("p_gap", "Synthetic"))
        t0 = datetime(2026, 1, 1, 8, 0, 0)
        for i in range(15):
            if 3 <= i <= 8:
                continue  # 6-step (30 min) gap
            rec_long_gap.add_event(CanonicalEvent(t0 + timedelta(minutes=5 * i), ModalityType.CGM_GLUCOSE, 120.0))
        df_lg = _run_patient_engine(rec_long_gap)
        self.assertTrue(df_lg.loc[3:5, "cgm_glucose"].notna().all())   # First 3 missing steps causally filled
        self.assertTrue(df_lg.loc[6:8, "cgm_glucose"].isna().all())      # Steps 4..6 of gap remain NaN

    def test_07_unit_normalization_correctness(self):
        """Verify mmol/L -> mg/dL and degF <-> degC unit conversions."""
        rec = CanonicalPatientRecord(PatientMetadata("p_unit", "Synthetic"))
        t0 = datetime(2026, 1, 1, 8, 0, 0)
        rec.add_event(CanonicalEvent(t0, ModalityType.CGM_GLUCOSE, 10.0))
        rec.add_event(CanonicalEvent(t0, ModalityType.SKIN_TEMPERATURE, 37.0))

        norm_rec, log = UnitNormalizer(target_temperature_unit="degF").normalize(
            rec, source_glucose_unit="mmol/L", source_temperature_unit="degC"
        )
        self.assertAlmostEqual(norm_rec.events[0].value, 180.182, places=3)
        self.assertAlmostEqual(norm_rec.events[1].value, 98.6, places=2)
        self.assertEqual(len(log.entries), 2)

    def test_08_train_only_scaler_fitting_without_nan_zero_bias(self):
        """Verify scaler fits only on train and ignores NaNs without filling them with 0.0."""
        df_tr = pd.DataFrame({
            "cgm_glucose": [100.0, 120.0, 140.0, np.nan, np.nan],
            "heart_rate": [np.nan, np.nan, np.nan, np.nan, np.nan],
        })
        df_te = pd.DataFrame({
            "cgm_glucose": [999.0, np.nan],
            "heart_rate": [80.0, np.nan],
        })
        scaler = LeakageSafeScaler("standard")
        tr_s = scaler.fit_transform(df_tr, ["cgm_glucose", "heart_rate"])
        te_s = scaler.transform(df_te)

        # True mean of [100, 120, 140] is 120.0 (NOT biased to 72.0 by NaN->0!)
        self.assertAlmostEqual(scaler.params["means"][0], 120.0, places=6)
        self.assertTrue(np.isnan(tr_s["cgm_glucose"].iloc[3]))
        self.assertTrue(np.isnan(te_s["cgm_glucose"].iloc[1]))
        # Test outlier 999.0 never altered train mean
        self.assertAlmostEqual(scaler.params["means"][0], 120.0, places=6)
        # All-NaN column falls back safely to mean=0, scale=1
        self.assertEqual(scaler.params["means"][1], 0.0)
        self.assertEqual(scaler.params["scales"][1], 1.0)

    def test_09_scaling_compatibility_preserves_presence_and_raw_refs(self):
        """Small positive meals (1g) become negative after z-scoring; binary flags & raw refs must preserve them."""
        t0 = datetime(2026, 1, 1, 8, 0, 0)
        rec = CanonicalPatientRecord(PatientMetadata("p_sc", "Synthetic"))
        for i in range(10):
            ts = t0 + timedelta(minutes=5 * i)
            rec.add_event(CanonicalEvent(ts, ModalityType.CGM_GLUCOSE, 120.0))
        rec.add_event(CanonicalEvent(t0 + timedelta(minutes=10), ModalityType.MEAL_CARBS, 1.0))
        rec.add_event(CanonicalEvent(t0 + timedelta(minutes=25), ModalityType.MEAL_CARBS, 100.0))

        df = _run_patient_engine(rec)
        df["meal_carbs_raw"] = df["meal_carbs"]
        scaler = LeakageSafeScaler("standard")
        df_scaled = scaler.fit_transform(df, FeatureEngineer.get_scalable_feature_columns(df))

        # Row 2 has 1g meal: train mean of [0*8, 1, 100] = 10.1g, so z-scored meal_carbs < 0!
        self.assertLess(df_scaled.loc[2, "meal_carbs"], 0.0)
        # Separate presence flag & raw reference column MUST still preserve the event
        self.assertEqual(df_scaled.loc[2, "has_meal_event"], 1)
        self.assertEqual(df_scaled.loc[2, "meal_carbs_raw"], 1.0)
        self.assertEqual(df_scaled.loc[0, "has_meal_event"], 0)

    def test_10_target_separation_from_model_inputs(self):
        """Ensure target_* and current-step bolus columns are strictly excluded from model inputs."""
        df = _run_patient_engine(_build_synthetic_record(bolus_at_target=5.0))
        input_cols = FeatureEngineer.get_model_input_columns(df)
        scale_cols = FeatureEngineer.get_scalable_feature_columns(df)

        for target_col in [
            "target_current_bolus_dose",
            "target_has_bolus",
            "target_next_step_total_insulin",
            "target_future_bolus_30m",
            "target_future_bolus_60m",
        ]:
            self.assertIn(target_col, df.columns)
            self.assertNotIn(target_col, input_cols)
            self.assertNotIn(target_col, scale_cols)

        # Unsanitized current-bolus columns must not appear in get_model_input_columns
        self.assertNotIn("bolus_dose", input_cols)
        self.assertNotIn("has_bolus_event", input_cols)
        self.assertNotIn("total_insulin_step", input_cols)
        self.assertNotIn("bolus_type", input_cols)


if __name__ == "__main__":
    unittest.main()

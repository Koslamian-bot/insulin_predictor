"""
Dataset-Agnostic Causal Feature Engineering Engine.

Extracts model-ready features from synchronized multi-modal diabetes time series.
Guarantees strictly backward-looking (causal) calculations to prevent data leakage.
"""

from typing import Dict, Any, List, Optional
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Computes causal rolling, rate-of-change, pharmacokinetic IOB, and circadian features.
    Guarantees strictly backward-looking (t_k < t) calculations for all bolus and meal history.
    """

    def __init__(
        self,
        grid_step_minutes: int = 5,
        dia_hours: float = 3.0,
        iob_tau_a_mins: Optional[float] = None,
    ):
        """
        Args:
            grid_step_minutes: Time step of the grid in minutes (default 5).
            dia_hours: Duration of Insulin Action (DIA) in hours (default 3.0 hrs = 180 min per paper).
            iob_tau_a_mins: Optional peak action time tau_a (minutes) for paper Eq. 3 exponential decay
                            (1 - dt/tau_d) * exp(-dt/tau_a). Left None by default because tau_a is not
                            numerically specified in the paper; falls back to 180-min causal linear decay.
        """
        self.step_mins = grid_step_minutes
        self.dia_mins = dia_hours * 60.0
        self.iob_tau_a_mins = iob_tau_a_mins
        if self.iob_tau_a_mins is None:
            logger.info(
                "IOB configured with causal linear decay (DIA=%.1f min). Paper Eq. 3 peak time tau_a is unspecified.",
                self.dia_mins,
            )

    def compute_features(self, df_synced: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all derived features on the synchronized DataFrame.
        All bolus- and meal-derived historical features use strictly t_k < t.
        """
        if df_synced.empty:
            return df_synced.copy()

        df = df_synced.copy()

        # Ensure sorted by timestamp
        if "timestamp" in df.columns:
            df.sort_values("timestamp", inplace=True)
            df.reset_index(drop=True, inplace=True)

        # -------------------------------------------------------------
        # 1. Glucose Dynamics & Rolling Statistics (Causal)
        # -------------------------------------------------------------
        df["glucose_roc_5min"] = df["cgm_glucose"].diff(1)
        df["glucose_roc_15min"] = df["cgm_glucose"].diff(3)
        df["glucose_accel"] = df["glucose_roc_5min"].diff(1)

        # Trailing rolling windows [t - W + 5m, t]
        for window_mins, steps in [(30, 6), (60, 12), (120, 24)]:
            df[f"glucose_mean_{window_mins}m"] = df["cgm_glucose"].rolling(window=steps, min_periods=1).mean()
            std_s = df["cgm_glucose"].rolling(window=steps, min_periods=2).std()
            # Only set std=0.0 on single valid points, preserve NaN during prolonged CGM outages
            df[f"glucose_std_{window_mins}m"] = std_s.where(df["cgm_glucose"].isna(), std_s.fillna(0.0))
            df[f"glucose_min_{window_mins}m"] = df["cgm_glucose"].rolling(window=steps, min_periods=1).min()
            df[f"glucose_max_{window_mins}m"] = df["cgm_glucose"].rolling(window=steps, min_periods=1).max()

        df["glucose_range_60m"] = df["glucose_max_60m"] - df["glucose_min_60m"]
        df["glucose_ewma_30m"] = df["cgm_glucose"].ewm(span=6, adjust=False).mean()

        # Clinical Glycemic Range Indicators
        df["is_hypo"] = (df["cgm_glucose"] < 70.0).astype(int)
        df["is_target_range"] = ((df["cgm_glucose"] >= 70.0) & (df["cgm_glucose"] <= 180.0)).astype(int)
        df["is_hyper"] = (df["cgm_glucose"] > 180.0).astype(int)

        # -------------------------------------------------------------
        # 2. Meal & Carbohydrate Dynamics (Strictly Historical t_k < t)
        # -------------------------------------------------------------
        hist_carbs = df["meal_carbs"].fillna(0.0).shift(1, fill_value=0.0)
        for window_mins, steps in [(30, 6), (60, 12), (120, 24), (240, 48)]:
            df[f"carbs_past_{window_mins}m"] = hist_carbs.rolling(window=steps, min_periods=1).sum()

        # Time elapsed since last historical meal strictly before t (minutes, capped at 720m / 12 hrs)
        time_since_meal = []
        last_meal_time = None
        for ts, carbs in zip(pd.to_datetime(df["timestamp"]), df["meal_carbs"].fillna(0.0)):
            if last_meal_time is None:
                time_since_meal.append(720.0)
            else:
                elapsed = (ts - last_meal_time).total_seconds() / 60.0
                time_since_meal.append(min(elapsed, 720.0))
            if carbs > 0.0:
                last_meal_time = ts
        df["time_since_last_meal_mins"] = time_since_meal

        # -------------------------------------------------------------
        # 3. Insulin Dynamics & IOB (Strictly Historical t_k < t)
        # -------------------------------------------------------------
        hist_bolus = df["bolus_dose"].fillna(0.0).shift(1, fill_value=0.0)
        df["prev_bolus_dose"] = hist_bolus
        df["prev_has_bolus_event"] = (hist_bolus > 0.0).astype(int)
        df["prev_total_insulin_step"] = df["total_insulin_step"].fillna(0.0).shift(1, fill_value=0.0)

        for window_mins, steps in [(30, 6), (60, 12), (120, 24), (240, 48)]:
            df[f"bolus_past_{window_mins}m"] = hist_bolus.rolling(window=steps, min_periods=1).sum()

        # Time elapsed since last bolus strictly before t (minutes, capped at 720m)
        time_since_bolus = []
        last_bolus_time = None
        for ts, bolus in zip(pd.to_datetime(df["timestamp"]), df["bolus_dose"].fillna(0.0)):
            if last_bolus_time is None:
                time_since_bolus.append(720.0)
            else:
                elapsed = (ts - last_bolus_time).total_seconds() / 60.0
                time_since_bolus.append(min(elapsed, 720.0))
            if bolus > 0.0:
                last_bolus_time = ts
        df["time_since_last_bolus_mins"] = time_since_bolus

        # Pharmacokinetic IOB Calculation (Strictly k >= 1 => t_k < t)
        # Paper Eq. 3: max(0, 1 - dt/tau_d) * exp(-dt/tau_a) when tau_a is specified;
        # causal linear decay max(0, 1 - dt/tau_d) otherwise (tau_d = 180 min).
        iob_series = np.zeros(len(df), dtype=float)
        dia_steps = int(np.ceil(self.dia_mins / self.step_mins))
        bolus_values = df["bolus_dose"].fillna(0.0).values

        for idx in range(len(df)):
            if bolus_values[idx] > 0.0:
                dose = float(bolus_values[idx])
                for k in range(1, dia_steps):
                    target_idx = idx + k
                    if target_idx < len(df):
                        elapsed_mins = k * self.step_mins
                        linear_term = max(0.0, 1.0 - (elapsed_mins / self.dia_mins))
                        if self.iob_tau_a_mins is not None and self.iob_tau_a_mins > 0.0:
                            decay_fraction = linear_term * float(np.exp(-elapsed_mins / self.iob_tau_a_mins))
                        else:
                            decay_fraction = linear_term
                        iob_series[target_idx] += dose * decay_fraction

        df["insulin_on_board"] = iob_series

        # -------------------------------------------------------------
        # 4. Circadian & Temporal Cyclics
        # -------------------------------------------------------------
        if "timestamp" in df.columns:
            ts_series = pd.to_datetime(df["timestamp"])
            hours = ts_series.dt.hour + ts_series.dt.minute / 60.0
            weekdays = ts_series.dt.weekday

            df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
            df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
            df["day_of_week_sin"] = np.sin(2 * np.pi * weekdays / 7.0)
            df["day_of_week_cos"] = np.cos(2 * np.pi * weekdays / 7.0)
            df["is_weekend"] = (weekdays >= 5).astype(int)

        # -------------------------------------------------------------
        # 5. Wearables Rolling Statistics (Only when modality present; never fabricate 0)
        # -------------------------------------------------------------
        def _has_mod(flag_col: str, val_col: str) -> bool:
            if flag_col in df.columns:
                return bool(df[flag_col].iloc[0] == 1)
            return val_col in df.columns and bool(df[val_col].notna().any())

        if "heart_rate" in df.columns:
            if _has_mod("has_heart_rate", "heart_rate"):
                df["hr_mean_30m"] = df["heart_rate"].rolling(window=6, min_periods=1).mean()
                hr_std = df["heart_rate"].rolling(window=6, min_periods=2).std()
                df["hr_std_30m"] = hr_std.where(df["heart_rate"].isna(), hr_std.fillna(0.0))
            else:
                df["hr_mean_30m"] = np.nan
                df["hr_std_30m"] = np.nan

        if "gsr" in df.columns:
            if _has_mod("has_gsr", "gsr"):
                df["gsr_mean_30m"] = df["gsr"].rolling(window=6, min_periods=1).mean()
                df["gsr_roc_15m"] = df["gsr"].diff(3)
            else:
                df["gsr_mean_30m"] = np.nan
                df["gsr_roc_15m"] = np.nan

        if "skin_temperature" in df.columns:
            if _has_mod("has_skin_temperature", "skin_temperature"):
                df["skin_temp_mean_30m"] = df["skin_temperature"].rolling(window=6, min_periods=1).mean()
            else:
                df["skin_temp_mean_30m"] = np.nan

        if "steps" in df.columns:
            if _has_mod("has_steps", "steps"):
                df["steps_past_60m"] = df["steps"].rolling(window=12, min_periods=1).sum()
            else:
                df["steps_past_60m"] = np.nan

        if "acceleration" in df.columns:
            if _has_mod("has_acceleration", "acceleration"):
                df["accel_mean_30m"] = df["acceleration"].rolling(window=6, min_periods=1).mean()
            else:
                df["accel_mean_30m"] = np.nan

        return df

    @staticmethod
    def sanitize_current_bolus_inputs(df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure NO non-target column in the DataFrame reflects the target bolus at time t.
        Replaces step-aligned current-bolus columns (bolus_dose, has_bolus_event,
        total_insulin_step, bolus_type) with their strictly historical (t - 5m) values.
        Preserves target_* columns untouched.
        """
        df_out = df.copy()
        if "prev_bolus_dose" in df_out.columns:
            df_out["bolus_dose"] = df_out["prev_bolus_dose"]
        elif "bolus_dose" in df_out.columns:
            df_out["bolus_dose"] = df_out["bolus_dose"].fillna(0.0).shift(1, fill_value=0.0)

        if "prev_has_bolus_event" in df_out.columns:
            df_out["has_bolus_event"] = df_out["prev_has_bolus_event"]
        elif "has_bolus_event" in df_out.columns:
            df_out["has_bolus_event"] = df_out["has_bolus_event"].fillna(0).shift(1, fill_value=0).astype(int)

        if "prev_total_insulin_step" in df_out.columns:
            df_out["total_insulin_step"] = df_out["prev_total_insulin_step"]
        elif "total_insulin_step" in df_out.columns:
            df_out["total_insulin_step"] = df_out["total_insulin_step"].fillna(0.0).shift(1, fill_value=0.0)

        if "bolus_type" in df_out.columns:
            df_out["bolus_type"] = df_out["bolus_type"].shift(1)

        return df_out

    @staticmethod
    def get_feature_manifest() -> Dict[str, List[str]]:
        """Return categorized manifest of all raw, presence, derived, target, and metadata columns."""
        return {
            "metadata_fields": ["patient_id", "dataset_source", "cohort", "split_label", "timestamp"],
            "target_fields": [
                "target_current_bolus_dose", "target_has_bolus",
                "target_next_step_total_insulin", "target_future_bolus_30m", "target_future_bolus_60m",
            ],
            "raw_measurements": [
                "cgm_glucose", "fingerstick_glucose", "meal_carbs",
                "basal_rate", "temp_basal_rate", "effective_basal_rate", "basal_step_units",
                "heart_rate", "skin_temperature", "air_temperature", "gsr", "steps", "acceleration",
            ],
            "presence_and_missingness_flags": [
                "cgm_missing_mask", "cgm_interpolated", "basal_missing_mask",
                "has_heart_rate", "has_skin_temperature", "has_air_temperature", "has_gsr", "has_acceleration", "has_steps",
                "heart_rate_missing_mask", "skin_temperature_missing_mask", "air_temperature_missing_mask",
                "gsr_missing_mask", "acceleration_missing_mask",
                "has_meal_event", "has_steps_event", "has_temp_basal_event", "prev_has_bolus_event",
                "sleep_flag", "exercise_flag", "work_flag", "hypo_event_flag",
                "is_hypo", "is_target_range", "is_hyper", "is_weekend",
            ],
            "derived_glucose_features": [
                "glucose_roc_5min", "glucose_roc_15min", "glucose_accel",
                "glucose_mean_30m", "glucose_std_30m", "glucose_min_30m", "glucose_max_30m",
                "glucose_mean_60m", "glucose_std_60m", "glucose_min_60m", "glucose_max_60m",
                "glucose_mean_120m", "glucose_std_120m", "glucose_min_120m", "glucose_max_120m",
                "glucose_range_60m", "glucose_ewma_30m",
            ],
            "derived_nutrition_features": [
                "carbs_past_30m", "carbs_past_60m", "carbs_past_120m", "carbs_past_240m",
                "time_since_last_meal_mins",
            ],
            "derived_insulin_features": [
                "prev_bolus_dose", "prev_total_insulin_step",
                "bolus_past_30m", "bolus_past_60m", "bolus_past_120m", "bolus_past_240m",
                "time_since_last_bolus_mins", "insulin_on_board",
            ],
            "derived_temporal_features": [
                "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
            ],
            "derived_wearable_features": [
                "hr_mean_30m", "hr_std_30m", "gsr_mean_30m", "gsr_roc_15m",
                "skin_temp_mean_30m", "steps_past_60m", "accel_mean_30m",
            ],
        }

    @classmethod
    def get_scalable_feature_columns(cls, df: pd.DataFrame) -> List[str]:
        """Return continuous numerical input features eligible for train-only scaling."""
        m = cls.get_feature_manifest()
        candidates = (
            m["raw_measurements"]
            + m["derived_glucose_features"]
            + m["derived_nutrition_features"]
            + m["derived_insulin_features"]
            + m["derived_wearable_features"]
        )
        # Also include sanitized lag-1 aliases if present
        for col in ["bolus_dose", "total_insulin_step"]:
            if col in df.columns and col not in candidates:
                candidates.append(col)
        return [
            col for col in candidates
            if col in df.columns
            and not col.startswith("target_")
            and not col.endswith("_raw")
            and not col.endswith("_flag")
            and not col.endswith("_mask")
            and not col.startswith("has_")
            and not col.startswith("prev_has_")
            and not col.startswith("is_")
        ]

    @classmethod
    def get_model_input_columns(cls, df: pd.DataFrame) -> List[str]:
        """Return all valid leak-free numeric model input columns (continuous + flags + cyclics)."""
        m = cls.get_feature_manifest()
        ordered = (
            m["raw_measurements"]
            + m["derived_glucose_features"]
            + m["derived_nutrition_features"]
            + m["derived_insulin_features"]
            + m["derived_temporal_features"]
            + m["derived_wearable_features"]
            + m["presence_and_missingness_flags"]
        )
        return [
            col for col in ordered
            if col in df.columns
            and not col.startswith("target_")
            and not col.endswith("_raw")
        ]

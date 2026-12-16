"""
Dataset-Agnostic Missing Data Handler.

Implements principled, medically valid missing-data policies:
- Distinguishes discrete absence (0 events) vs continuous sensor dropouts (NaN).
- Restricts linear interpolation to short physiological gaps (<= 15-30 min).
- Generates explicit binary masks (cgm_missing_mask, cgm_interpolated, modality availability flags).
- Prevents forward-filling across hours.
"""

from typing import Dict, Any, Optional
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class MissingDataHandler:
    """
    Handles missingness in synchronized multi-modal diabetes time-series data.
    """

    def __init__(self, max_cgm_interp_steps: int = 3, max_sensor_interp_steps: int = 3):
        """
        Args:
            max_cgm_interp_steps: Maximum consecutive missing steps to linearly interpolate
                                  (e.g., 3 steps * 5 min = 15 minutes max gap).
            max_sensor_interp_steps: Maximum consecutive missing steps for wearable sensors.
        """
        self.max_cgm_interp_steps = max_cgm_interp_steps
        self.max_sensor_interp_steps = max_sensor_interp_steps

    def process(self, df_grid: pd.DataFrame) -> pd.DataFrame:
        """
        Apply missingness masks, short-gap interpolation, and modality indicators.
        """
        if df_grid.empty:
            return df_grid.copy()

        df = df_grid.copy()

        # 1. CGM Missingness Mask and Strictly Causal Short-Gap Forward-Fill (LOCF)
        # NOTE: Linear interpolation across gaps uses future endpoints; causal LOCF uses past only.
        df["cgm_missing_mask"] = df["cgm_glucose"].isna().astype(int)

        if self.max_cgm_interp_steps > 0:
            filled_cgm = df["cgm_glucose"].ffill(limit=self.max_cgm_interp_steps)
        else:
            filled_cgm = df["cgm_glucose"]

        # Identify rows that were causally forward-filled
        df["cgm_interpolated"] = ((df["cgm_missing_mask"] == 1) & filled_cgm.notna()).astype(int)

        # Assign filled values (gaps > max_cgm_interp_steps or leading NaNs remain NaN)
        df["cgm_glucose"] = filled_cgm

        # 2. Modality Availability Indicators
        df["has_heart_rate"] = int(df["heart_rate"].notna().sum() > 0)
        df["has_skin_temperature"] = int(df["skin_temperature"].notna().sum() > 0)
        df["has_air_temperature"] = int(df["air_temperature"].notna().sum() > 0)
        df["has_gsr"] = int(df["gsr"].notna().sum() > 0)
        df["has_acceleration"] = int(df["acceleration"].notna().sum() > 0)
        df["has_steps"] = int(df["steps"].fillna(0.0).sum() > 0) if "steps" in df.columns else 0

        # 3. Continuous Wearable Sensors Short-Gap Causal Fill (Only if modality is present)
        for col, avail_flag in [
            ("heart_rate", "has_heart_rate"),
            ("skin_temperature", "has_skin_temperature"),
            ("air_temperature", "has_air_temperature"),
            ("gsr", "has_gsr"),
            ("acceleration", "has_acceleration"),
        ]:
            if df[avail_flag].iloc[0] == 1:
                df[f"{col}_missing_mask"] = df[col].isna().astype(int)
                if self.max_sensor_interp_steps > 0:
                    df[col] = df[col].ffill(limit=self.max_sensor_interp_steps)
            else:
                # Modality unavailable for this cohort/patient: preserve NaN and mark mask=1 (never fabricate 0.0)
                df[f"{col}_missing_mask"] = 1
                df[col] = np.nan

        # 4. Discrete Events & Basal Rate (Causal ffill only; never bfill from future)
        df["bolus_dose"] = df["bolus_dose"].fillna(0.0)
        df["meal_carbs"] = df["meal_carbs"].fillna(0.0)
        df["steps"] = df["steps"].fillna(0.0)
        df["effective_basal_rate"] = df["effective_basal_rate"].ffill()
        df["basal_missing_mask"] = df["effective_basal_rate"].isna().astype(int)
        df["basal_step_units"] = df["basal_step_units"].ffill()
        df["total_insulin_step"] = df["bolus_dose"] + df["basal_step_units"].fillna(0.0)

        # State flags (0 or 1)
        for flag in [
            "sleep_flag",
            "exercise_flag",
            "work_flag",
            "hypo_event_flag",
            "has_bolus_event",
            "has_meal_event",
            "has_steps_event",
            "has_temp_basal_event",
            "basal_missing_mask",
        ]:
            if flag in df.columns:
                df[flag] = df[flag].fillna(0).astype(int)

        return df

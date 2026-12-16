"""
Type definitions, enums, and constants for ontology schema mapping.
"""

from enum import IntEnum, unique
from typing import Dict, List, Set, Tuple, Any

# Ontology Namespace
DEFAULT_ONTOLOGY_URI = "http://example.org/diabetes-ontology#"


@unique
class NodeType(IntEnum):
    """
    Unique integer indices for each ontology node category.
    Used to generate one-hot node type encodings in feature matrix X.
    """
    PATIENT = 0
    TIME_WINDOW = 1
    GLUCOSE_OBSERVATION = 2
    MEAL_OBSERVATION = 3
    BASAL_INSULIN = 4
    TEMP_BASAL_INSULIN = 5
    BOLUS_INSULIN = 6  # Historical boluses strictly before prediction time t
    HEART_RATE_OBSERVATION = 7
    SKIN_TEMP_OBSERVATION = 8
    AIR_TEMP_OBSERVATION = 9
    GSR_OBSERVATION = 10
    ACCELERATION_OBSERVATION = 11
    STEP_OBSERVATION = 12


TOTAL_NODE_TYPES: int = len(NodeType)  # 13 node types -> 13-dim one-hot vector


@unique
class EdgeType(IntEnum):
    """
    Unique integer indices for edge categories in heterogeneous/typed message passing.
    """
    HAS_TIME_WINDOW = 0          # Patient -> TimeWindow (dbo:hasTimeWindow)
    HAS_OBSERVATION = 1          # TimeWindow -> Observation (dbo:hasObservation)
    SEQUENTIAL_TEMPORAL = 2      # Modality_(t_i) -> Modality_(t_i+1) (dbo:temporallyPrecedes)
    CONTEMPORANEOUS = 3          # Clinically grounded cross-modal dependency at step k
    HAS_PATIENT_OBSERVATION = 4  # Patient -> Observation (dbo:hasPatientObservation)
    OCCURS_IN_TIME_WINDOW = 5    # Observation -> TimeWindow (dbo:occursInTimeWindow)


EDGE_TYPE_TO_OWL_PROPERTY: Dict[EdgeType, str] = {
    EdgeType.HAS_TIME_WINDOW: "hasTimeWindow",
    EdgeType.HAS_OBSERVATION: "hasObservation",
    EdgeType.SEQUENTIAL_TEMPORAL: "temporallyPrecedes",
    EdgeType.CONTEMPORANEOUS: "coOccursWith",
    EdgeType.HAS_PATIENT_OBSERVATION: "hasPatientObservation",
    EdgeType.OCCURS_IN_TIME_WINDOW: "occursInTimeWindow",
}


# Mapping from Module 1 grid column names to corresponding NodeType
COLUMN_TO_NODE_TYPE: Dict[str, NodeType] = {
    "cgm_glucose": NodeType.GLUCOSE_OBSERVATION,
    "fingerstick_glucose": NodeType.GLUCOSE_OBSERVATION,
    "meal_carbs": NodeType.MEAL_OBSERVATION,
    "basal_rate": NodeType.BASAL_INSULIN,
    "temp_basal_rate": NodeType.TEMP_BASAL_INSULIN,
    "bolus_dose": NodeType.BOLUS_INSULIN,
    "heart_rate": NodeType.HEART_RATE_OBSERVATION,
    "skin_temperature": NodeType.SKIN_TEMP_OBSERVATION,
    "air_temperature": NodeType.AIR_TEMP_OBSERVATION,
    "gsr": NodeType.GSR_OBSERVATION,
    "acceleration": NodeType.ACCELERATION_OBSERVATION,
    "steps": NodeType.STEP_OBSERVATION,
}

# Mapping from NodeType to the exact OWL class name in diabetes_insulin_ontology.owl
NODE_TYPE_TO_OWL_CLASS: Dict[NodeType, str] = {
    NodeType.PATIENT: "Patient",
    NodeType.TIME_WINDOW: "TimeWindow",
    NodeType.GLUCOSE_OBSERVATION: "GlucoseObservation",
    NodeType.MEAL_OBSERVATION: "MealObservation",
    NodeType.BASAL_INSULIN: "BasalInsulinAdministration",
    NodeType.TEMP_BASAL_INSULIN: "TempBasalInsulinAdministration",
    NodeType.BOLUS_INSULIN: "BolusInsulinAdministration",
    NodeType.HEART_RATE_OBSERVATION: "HeartRateObservation",
    NodeType.SKIN_TEMP_OBSERVATION: "SkinTemperatureObservation",
    NodeType.AIR_TEMP_OBSERVATION: "AirTemperatureObservation",
    NodeType.GSR_OBSERVATION: "GalvanicSkinResponseObservation",
    NodeType.ACCELERATION_OBSERVATION: "AccelerationObservation",
    NodeType.STEP_OBSERVATION: "StepObservation",
}

# Expected OWL Classes in the ontology
ONTOLOGY_CLASSES: Set[str] = {
    "Patient",
    "TimeWindow",
    "Observation",
    "VitalSignObservation",
    "GlucoseObservation",
    "MealObservation",
    "SleepObservation",
    "ExerciseObservation",
    "HeartRateObservation",
    "SkinTemperatureObservation",
    "AirTemperatureObservation",
    "GalvanicSkinResponseObservation",
    "AccelerationObservation",
    "StepObservation",
    "InsulinAdministration",
    "BasalInsulinAdministration",
    "TempBasalInsulinAdministration",
    "BolusInsulinAdministration",
}

# Expected Properties in the ontology
ONTOLOGY_PROPERTIES: Set[str] = {
    "hasTimeWindow",
    "hasObservation",
    "hasPatientObservation",
    "occursInTimeWindow",
    "temporallyPrecedes",
    "patientId",
    "timestamp",
    "windowId",
    "windowStart",
    "windowEnd",
    "glucoseValue",
    "glucoseSourceType",
    "carbohydrateAmount",
    "heartRateValue",
    "skinTemperatureValue",
    "airTemperatureValue",
    "skinConductanceValue",
    "accelerationValue",
    "stepCount",
    "basalRate",
    "tempBasalRate",
    "insulinDose",
    "hasUnit",
    "activityStateValue",
    "canonicalFeature",
}


# Formal Mapping Specifications from Corrected Module 1 Canonical Columns to OWL 2 Concepts
CLINICAL_MODALITY_SPECS: List[Dict[str, Any]] = [
    {
        "canonical_feature": "cgm_glucose",
        "raw_reference_col": "cgm_glucose_raw",
        "presence_flag_col": None,
        "missing_mask_col": "cgm_missing_mask",
        "availability_flag_col": None,
        "owl_class": "GlucoseObservation",
        "value_predicate": "glucoseValue",
        "extra_literals": {"glucoseSourceType": "CGM"},
        "unit": "mg/dL",
        "transformation": "5-min causal grid (_ceil_to_grid) + causal LOCF <=15m; raw mg/dL via cgm_glucose_raw",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "fingerstick_glucose",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "GlucoseObservation",
        "value_predicate": "glucoseValue",
        "extra_literals": {"glucoseSourceType": "Fingerstick"},
        "unit": "mg/dL",
        "transformation": "Inverse z-score from scaler_params.json when non-NaN",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "meal_carbs",
        "raw_reference_col": "meal_carbs_raw",
        "presence_flag_col": "has_meal_event",
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "MealObservation",
        "value_predicate": "carbohydrateAmount",
        "extra_literals": {},
        "unit": "g",
        "transformation": "Triggered strictly by has_meal_event==1; raw grams via meal_carbs_raw",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "basal_rate",
        "raw_reference_col": "basal_rate_raw",
        "presence_flag_col": None,
        "missing_mask_col": "basal_missing_mask",
        "availability_flag_col": None,
        "owl_class": "BasalInsulinAdministration",
        "value_predicate": "basalRate",
        "extra_literals": {},
        "unit": "U/hr",
        "transformation": "Causal ffill only (no bfill); triggered when basal_missing_mask==0 & notna; raw U/hr via basal_rate_raw",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "temp_basal_rate",
        "raw_reference_col": "temp_basal_rate_raw",
        "presence_flag_col": "has_temp_basal_event",
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "TempBasalInsulinAdministration",
        "value_predicate": "tempBasalRate",
        "extra_literals": {},
        "unit": "U/hr",
        "transformation": "Triggered strictly by has_temp_basal_event==1; raw U/hr via temp_basal_rate_raw",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "historical_bolus_dose",
        "raw_reference_col": "target_current_bolus_dose",
        "presence_flag_col": "target_has_bolus",
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "BolusInsulinAdministration",
        "value_predicate": "insulinDose",
        "extra_literals": {},
        "unit": "U",
        "transformation": "Strictly historical boluses at t_obs < t_pred (target at t_pred excluded); raw Units",
        "temporal_rule": "t_obs < t_pred (STRICT)",
    },
    {
        "canonical_feature": "heart_rate",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": "heart_rate_missing_mask",
        "availability_flag_col": "has_heart_rate",
        "owl_class": "HeartRateObservation",
        "value_predicate": "heartRateValue",
        "extra_literals": {},
        "unit": "BPM",
        "transformation": "Triggered when has_heart_rate==1 & heart_rate_missing_mask==0; inverse z-score via scaler_params.json",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "skin_temperature",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": "skin_temperature_missing_mask",
        "availability_flag_col": "has_skin_temperature",
        "owl_class": "SkinTemperatureObservation",
        "value_predicate": "skinTemperatureValue",
        "extra_literals": {},
        "unit": "degF",
        "transformation": "Triggered when has_skin_temperature==1 & missing_mask==0; inverse z-score via scaler_params.json",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "air_temperature",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": "air_temperature_missing_mask",
        "availability_flag_col": "has_air_temperature",
        "owl_class": "AirTemperatureObservation",
        "value_predicate": "airTemperatureValue",
        "extra_literals": {},
        "unit": "degF",
        "transformation": "Triggered when has_air_temperature==1 & missing_mask==0; inverse z-score via scaler_params.json",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "gsr",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": "gsr_missing_mask",
        "availability_flag_col": "has_gsr",
        "owl_class": "GalvanicSkinResponseObservation",
        "value_predicate": "skinConductanceValue",
        "extra_literals": {},
        "unit": "Siemens",
        "transformation": "Triggered when has_gsr==1 & gsr_missing_mask==0; inverse z-score via scaler_params.json",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "acceleration",
        "raw_reference_col": None,
        "presence_flag_col": None,
        "missing_mask_col": "acceleration_missing_mask",
        "availability_flag_col": "has_acceleration",
        "owl_class": "AccelerationObservation",
        "value_predicate": "accelerationValue",
        "extra_literals": {},
        "unit": "g",
        "transformation": "Triggered when has_acceleration==1 & acceleration_missing_mask==0; inverse z-score via scaler_params.json",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "steps",
        "raw_reference_col": "steps_raw",
        "presence_flag_col": "has_steps_event",
        "missing_mask_col": None,
        "availability_flag_col": "has_steps",
        "owl_class": "StepObservation",
        "value_predicate": "stepCount",
        "extra_literals": {},
        "unit": "steps",
        "transformation": "Triggered when has_steps==1 & has_steps_event==1; raw count via steps_raw",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "sleep_flag",
        "raw_reference_col": None,
        "presence_flag_col": "sleep_flag",
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "SleepObservation",
        "value_predicate": "activityStateValue",
        "extra_literals": {},
        "unit": "state_flag",
        "transformation": "Triggered when sleep_flag==1; binary active sleep interval state",
        "temporal_rule": "t_obs <= t_pred",
    },
    {
        "canonical_feature": "exercise_flag",
        "raw_reference_col": None,
        "presence_flag_col": "exercise_flag",
        "missing_mask_col": None,
        "availability_flag_col": None,
        "owl_class": "ExerciseObservation",
        "value_predicate": "activityStateValue",
        "extra_literals": {},
        "unit": "state_flag",
        "transformation": "Triggered when exercise_flag==1; binary active exercise interval state",
        "temporal_rule": "t_obs <= t_pred",
    },
]

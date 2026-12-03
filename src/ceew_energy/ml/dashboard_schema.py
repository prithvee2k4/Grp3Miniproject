"""Shared dashboard feature definitions and survey-profile validation."""

import math
import pandas as pd

from ceew_energy.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
DATA_PATH = ROOT / "output" / "analysis_ready_data.csv"
OUTPUT_DIR = ROOT / "output" / "ml_preprocessed"
BILL_TARGET = "avg_monthly_elec_bill"
CONSUMPTION_TARGET = "q610_b_billed_units"
MISSING_FLAG = "avg_monthly_elec_bill_was_missing"

NUMERIC_FEATURES = [
    "respondent_age",
    "household_size",
    "monthly_expenditure",
    "q302_grid_hrs_no",
    "q467_fridge_no",
    "q410_ceiling_fan_no",
    "q412_fan_1_hrs",
    "q412_fan_2_hrs",
    "q412_fan_3_hrs",
    "q460_tv_no",
    "q464_tv_most_hrs",
    "q405_c_led_bulb_no",
    "owns_house",
    "bedrooms",
    "q416_table_fan_no",
    "q418_table_fan_1_hrs",
    "q422_air_coolers_no",
    "q424_air_coolers_1_hrs",
    "q481_water_pump_hrs",
]
CATEGORICAL_FEATURES = [
    "state",
    "q301_grid_yn",
    "q312_grid_elec_meter_yn",
    "q466_fridge_yn",
    "q409_ceiling_fan_yn",
    "q459_tv_yn",
    "q415_table_fan_yn",
    "q421_air_coolers_yn",
    "q472_wash_mach_yn",
    "q477_water_pump_yn",
    "q427_ac_yn",
    "q501_png_use_yn",
    "q502_lpg_use_yn",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
NOT_APPLICABLE_COUNTS = {
    "q467_fridge_no": "q466_fridge_yn",
    "q410_ceiling_fan_no": "q409_ceiling_fan_yn",
    "q412_fan_1_hrs": "q409_ceiling_fan_yn",
    "q412_fan_2_hrs": "q409_ceiling_fan_yn",
    "q412_fan_3_hrs": "q409_ceiling_fan_yn",
    "q460_tv_no": "q459_tv_yn",
    "q464_tv_most_hrs": "q459_tv_yn",
    "q416_table_fan_no": "q415_table_fan_yn",
    "q418_table_fan_1_hrs": "q415_table_fan_yn",
    "q422_air_coolers_no": "q421_air_coolers_yn",
    "q424_air_coolers_1_hrs": "q421_air_coolers_yn",
    "q481_water_pump_hrs": "q477_water_pump_yn",
}
USAGE_HOUR_FEATURES = [
    "q412_fan_1_hrs",
    "q412_fan_2_hrs",
    "q412_fan_3_hrs",
    "q418_table_fan_1_hrs",
    "q424_air_coolers_1_hrs",
    "q464_tv_most_hrs",
    "q481_water_pump_hrs",
]
CLUSTER_NUMERIC_FEATURES = [
    "q302_grid_hrs_no",
    "q467_fridge_no",
    "q410_ceiling_fan_no",
    "q412_fan_1_hrs",
    "q412_fan_2_hrs",
    "q412_fan_3_hrs",
    "q460_tv_no",
    "q464_tv_most_hrs",
    "q405_c_led_bulb_no",
    "q416_table_fan_no",
    "q418_table_fan_1_hrs",
    "q422_air_coolers_no",
    "q424_air_coolers_1_hrs",
    "q481_water_pump_hrs",
]
CLUSTER_CATEGORICAL_FEATURES = [
    "q301_grid_yn",
    "q466_fridge_yn",
    "q409_ceiling_fan_yn",
    "q459_tv_yn",
    "q415_table_fan_yn",
    "q421_air_coolers_yn",
    "q477_water_pump_yn",
    "q427_ac_yn",
]
CLUSTER_FEATURES = CLUSTER_NUMERIC_FEATURES + CLUSTER_CATEGORICAL_FEATURES


def fill_not_applicable_counts(features: pd.DataFrame) -> pd.DataFrame:
    """Set appliance values to zero when survey responses say the item is absent."""
    completed = features.copy()
    for count_column, ownership_column in NOT_APPLICABLE_COUNTS.items():
        if count_column not in completed or ownership_column not in completed:
            continue
        ownership = pd.to_numeric(completed[ownership_column], errors="coerce")
        completed.loc[ownership.eq(0), count_column] = 0
    return completed


def observed_bill_mask(data: pd.DataFrame) -> pd.Series:
    if MISSING_FLAG not in data:
        raise KeyError(f"Required column is missing: {MISSING_FLAG}")
    flag = data[MISSING_FLAG].astype("string").str.strip().str.lower()
    return flag.eq("false").fillna(False)


def nonnegative_bill_estimate(value: float) -> float:
    """Return a finite bill estimate, floored at zero."""
    estimate = float(value)
    if not math.isfinite(estimate):
        raise ValueError("Bill estimate must be a finite number.")
    return max(0.0, estimate)


def validate_profile(profile: pd.DataFrame) -> list[str]:
    """Reject inconsistent and implausible dashboard profiles."""
    if profile.empty:
        return []
    row = profile.iloc[0]
    issues = []
    if int(row["q301_grid_yn"]) == 0:
        if float(row["q302_grid_hrs_no"]) > 0:
            issues.append("Grid hours cannot be positive when the household is not grid-connected.")
        if int(row["q312_grid_elec_meter_yn"]) == 1:
            issues.append("A household cannot have a grid meter when it is not grid-connected.")
    if int(row["q466_fridge_yn"]) == 0 and float(row["q467_fridge_no"]) > 0:
        issues.append("Refrigerator count must be zero when no refrigerator is owned.")
    if int(row["q466_fridge_yn"]) == 1 and float(row["q467_fridge_no"]) == 0:
        issues.append("A refrigerator owner must report at least one refrigerator.")
    for label, ownership, count in (
        ("Ceiling fan", "q409_ceiling_fan_yn", "q410_ceiling_fan_no"),
        ("Television", "q459_tv_yn", "q460_tv_no"),
        ("Table fan", "q415_table_fan_yn", "q416_table_fan_no"),
        ("Air cooler", "q421_air_coolers_yn", "q422_air_coolers_no"),
    ):
        if int(row[ownership]) == 0 and float(row[count]) > 0:
            issues.append(f"{label} count must be zero when none is owned.")
        if int(row[ownership]) == 1 and float(row[count]) < 1:
            issues.append(f"Report at least one {label.lower()} when ownership is checked.")
    if int(row["q477_water_pump_yn"]) == 0 and float(row["q481_water_pump_hrs"]) > 0:
        issues.append("Water-pump hours must be zero when no pump is owned.")
    if float(row["household_size"]) < 1:
        issues.append("Household size must be at least one.")
    if float(row["monthly_expenditure"]) < 0:
        issues.append("Monthly household expenditure cannot be negative.")
    if float(row["bedrooms"]) < 0:
        issues.append("Bedroom count cannot be negative.")
    for column in USAGE_HOUR_FEATURES:
        hours = float(row[column])
        if not 0 <= hours <= 24:
            issues.append(f"{column} must be between zero and 24 hours per day.")
    return issues

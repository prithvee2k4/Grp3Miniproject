"""Reusable feature transformations for household energy models."""

from __future__ import annotations

import math

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ceew_energy.ml.dashboard_schema import USAGE_HOUR_FEATURES


ESTIMATED_DAILY_KWH = "estimated_daily_kwh"
NOMINAL_POWER_WATTS = {
    "q412_fan_1_hrs": 75,
    "q412_fan_2_hrs": 75,
    "q412_fan_3_hrs": 75,
    "q418_table_fan_1_hrs": 50,
    "q424_air_coolers_1_hrs": 200,
    "q464_tv_most_hrs": 100,
    "q481_water_pump_hrs": 750,
}
APPLIANCE_LOAD_COLUMNS = {
    "Ceiling Fans": (
        "q412_fan_1_hrs",
        "q412_fan_2_hrs",
        "q412_fan_3_hrs",
    ),
    "Table Fan": ("q418_table_fan_1_hrs",),
    "Air Cooler": ("q424_air_coolers_1_hrs",),
    "Water Pump": ("q481_water_pump_hrs",),
    "TV": ("q464_tv_most_hrs",),
}


def estimate_appliance_load_breakdown(
    profile: pd.DataFrame,
) -> dict[str, float | None]:
    """Estimate per-appliance daily load; fridge use-hours are not in the survey."""
    if profile.empty:
        raise ValueError("A household profile is required for the load breakdown.")

    required = {
        column
        for columns in APPLIANCE_LOAD_COLUMNS.values()
        for column in columns
    } | {"q467_fridge_no"}
    missing = sorted(required - set(profile.columns))
    if missing:
        raise KeyError(f"Required appliance profile columns are missing: {missing}")

    row = profile.iloc[0]
    breakdown = {}
    for appliance, columns in APPLIANCE_LOAD_COLUMNS.items():
        watt_hours = 0.0
        for column in columns:
            hours = pd.to_numeric(
                pd.Series([row[column]]), errors="coerce"
            ).iloc[0]
            if pd.isna(hours) or not math.isfinite(float(hours)):
                raise ValueError(f"{column} must contain finite usage hours.")
            if not 0 <= hours <= 24:
                raise ValueError(f"{column} must be between zero and 24 hours.")
            watt_hours += float(hours) * NOMINAL_POWER_WATTS[column]
        breakdown[appliance] = watt_hours / 1000

    fridge_count = pd.to_numeric(
        pd.Series([row["q467_fridge_no"]]), errors="coerce"
    ).iloc[0]
    if pd.isna(fridge_count) or not math.isfinite(float(fridge_count)):
        raise ValueError("q467_fridge_no must contain a finite refrigerator count.")
    if fridge_count < 0:
        raise ValueError("q467_fridge_no must be nonnegative.")
    breakdown["Fridge"] = None if fridge_count > 0 else 0.0
    return breakdown


class ApplianceLoadFeatureEngineer(BaseEstimator, TransformerMixin):
    """Estimate daily kWh from reported device-hours and nominal wattages."""

    def fit(self, features: pd.DataFrame, target: pd.Series | None = None):
        self.hour_medians_ = features[USAGE_HOUR_FEATURES].median().fillna(0.0)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        enhanced = features.copy()
        usage_hours = enhanced[USAGE_HOUR_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(self.hour_medians_)
        watts = pd.Series(NOMINAL_POWER_WATTS)
        enhanced[ESTIMATED_DAILY_KWH] = usage_hours.mul(watts).sum(axis=1) / 1000
        return enhanced

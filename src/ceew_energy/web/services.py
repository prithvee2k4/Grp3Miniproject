"""Data loading and analysis services for the Flask dashboard."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import date
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ceew_energy.ml.dashboard_features import estimate_appliance_load_breakdown
from ceew_energy.ml.dashboard_models import (
    estimate_profile_daily_kwh,
    generate_usage_recommendations,
)
from ceew_energy.ml.dashboard_schema import (
    BILL_TARGET,
    CONSUMPTION_TARGET,
    FEATURES,
    NUMERIC_FEATURES,
    OUTPUT_DIR,
    DATA_PATH,
    fill_not_applicable_counts,
    nonnegative_bill_estimate,
    observed_bill_mask,
    validate_profile,
)
from ceew_energy.web.meter_reading import calculate_meter_estimate


METRICS_PATH = OUTPUT_DIR / "dashboard_model_metrics.json"
PROFILE_DEFAULTS: dict[str, Any] = {
    "household_size": 4,
    "monthly_expenditure": 20000,
    "grid_hours": 20,
    "grid_connected": True,
    "has_meter": True,
    "fan_count": 3,
    "fan_hours": 6,
    "cooler_count": 1,
    "cooler_hours": 1,
    "age": 40,
    "owns_house": True,
    "bedrooms": 2,
    "fridge_count": 1,
    "tv_count": 1,
    "television_hours": 5,
    "led_count": 4,
    "table_fan_count": 0,
    "table_fan_hours": 5,
    "has_ac": False,
    "has_washing_machine": False,
    "has_water_pump": False,
    "water_pump_hours": 0,
    "uses_png": False,
    "uses_lpg": True,
}
INTEGER_FIELDS: dict[str, tuple[str, int, int]] = {
    "household_size": ("Members", 1, 30),
    "monthly_expenditure": ("Monthly expenditure", 0, 500000),
    "grid_hours": ("Grid supply hours", 0, 24),
    "fan_count": ("Ceiling fans", 0, 10),
    "fan_hours": ("Ceiling fan use hours", 0, 24),
    "cooler_count": ("Air coolers", 0, 10),
    "cooler_hours": ("Air cooler use hours", 0, 24),
    "age": ("Respondent age", 18, 100),
    "bedrooms": ("Bedrooms", 0, 20),
    "fridge_count": ("Refrigerators", 0, 10),
    "tv_count": ("Televisions", 0, 10),
    "television_hours": ("Television use hours", 0, 24),
    "led_count": ("LED bulbs", 0, 100),
    "table_fan_count": ("Table fans", 0, 20),
    "table_fan_hours": ("Table fan use hours", 0, 24),
    "water_pump_hours": ("Water pump use hours", 0, 24),
}
BOOLEAN_FIELDS = (
    "grid_connected",
    "has_meter",
    "owns_house",
    "has_ac",
    "has_washing_machine",
    "has_water_pump",
    "uses_png",
    "uses_lpg",
)


@lru_cache(maxsize=1)
def load_dashboard_resources() -> tuple[
    pd.DataFrame, dict[str, Any], Any, Any
]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Analysis-ready data not found: {DATA_PATH}")
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Model metrics not found: {METRICS_PATH}. "
            "Run `python -m ceew_energy.ml.dashboard_models` first."
        )

    bill_path = OUTPUT_DIR / "dashboard_bill_model.pkl"
    cluster_path = OUTPUT_DIR / "dashboard_household_cluster.pkl"
    for artifact_path in (bill_path, cluster_path):
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {artifact_path}. "
                "Run `python -m ceew_energy.ml.dashboard_models` first."
            )

    data = pd.read_csv(DATA_PATH, low_memory=False)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    bill_model = joblib.load(bill_path)
    cluster_model = joblib.load(cluster_path)
    return data, metrics, bill_model, cluster_model


def default_profile_values(state: str) -> dict[str, Any]:
    return {"state": state, **PROFILE_DEFAULTS}


def display_profile_values(
    form: Mapping[str, Any],
    default_state: str,
) -> dict[str, Any]:
    values = default_profile_values(default_state)
    if "state" in form:
        values["state"] = form.get("state", default_state)
    for field in INTEGER_FIELDS:
        if field in form:
            values[field] = form.get(field)
    for field in BOOLEAN_FIELDS:
        values[field] = _is_checked(form.get(field, False))
    return values


def _parse_integer(
    form: Mapping[str, Any],
    values: dict[str, Any],
    field: str,
    label: str,
    minimum: int,
    maximum: int,
) -> None:
    raw_value = form.get(field, values[field])
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a whole number.") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    values[field] = value


def _is_checked(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"on", "1", "true", "yes"}


def build_household_profile(
    form: Mapping[str, Any],
    states: Sequence[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    if not states:
        raise ValueError("No survey states are available for the dashboard.")
    default_state = "Andhra Pradesh" if "Andhra Pradesh" in states else states[0]
    values = default_profile_values(default_state)
    selected_state = str(form.get("state", default_state))
    if selected_state not in states:
        raise ValueError("Choose a state from the available survey states.")
    values["state"] = selected_state

    for field, (label, minimum, maximum) in INTEGER_FIELDS.items():
        _parse_integer(form, values, field, label, minimum, maximum)
    for field in BOOLEAN_FIELDS:
        values[field] = _is_checked(form.get(field, False))

    if not values["grid_connected"]:
        values["grid_hours"] = 0
    if not values["has_water_pump"]:
        values["water_pump_hours"] = 0

    refrigerator_count = values["fridge_count"]
    profile_values = {
        "state": values["state"],
        "respondent_age": values["age"],
        "household_size": values["household_size"],
        "monthly_expenditure": values["monthly_expenditure"],
        "q302_grid_hrs_no": values["grid_hours"],
        "q467_fridge_no": refrigerator_count,
        "q410_ceiling_fan_no": values["fan_count"],
        "q412_fan_1_hrs": values["fan_hours"] if values["fan_count"] >= 1 else 0,
        "q412_fan_2_hrs": values["fan_hours"] if values["fan_count"] >= 2 else 0,
        "q412_fan_3_hrs": values["fan_hours"] if values["fan_count"] >= 3 else 0,
        "q460_tv_no": values["tv_count"],
        "q464_tv_most_hrs": (
            values["television_hours"] if values["tv_count"] > 0 else 0
        ),
        "q405_c_led_bulb_no": values["led_count"],
        "owns_house": int(values["owns_house"]),
        "bedrooms": values["bedrooms"],
        "q416_table_fan_no": values["table_fan_count"],
        "q418_table_fan_1_hrs": (
            values["table_fan_hours"] if values["table_fan_count"] > 0 else 0
        ),
        "q422_air_coolers_no": values["cooler_count"],
        "q424_air_coolers_1_hrs": (
            values["cooler_hours"] if values["cooler_count"] > 0 else 0
        ),
        "q481_water_pump_hrs": values["water_pump_hours"],
        "q301_grid_yn": int(values["grid_connected"]),
        "q312_grid_elec_meter_yn": int(
            values["has_meter"] and values["grid_connected"]
        ),
        "q466_fridge_yn": int(refrigerator_count > 0),
        "q409_ceiling_fan_yn": int(values["fan_count"] > 0),
        "q459_tv_yn": int(values["tv_count"] > 0),
        "q415_table_fan_yn": int(values["table_fan_count"] > 0),
        "q421_air_coolers_yn": int(values["cooler_count"] > 0),
        "q472_wash_mach_yn": int(values["has_washing_machine"]),
        "q477_water_pump_yn": int(values["has_water_pump"]),
        "q427_ac_yn": int(values["has_ac"]),
        "q501_png_use_yn": int(values["uses_png"]),
        "q502_lpg_use_yn": int(values["uses_lpg"]),
    }
    profile = pd.DataFrame([profile_values], columns=FEATURES)
    return values, profile


def assess_profile_confidence(
    profile: pd.DataFrame,
    data: pd.DataFrame,
) -> tuple[str, list[str], int]:
    issues = validate_profile(profile)
    row = profile.iloc[0]
    state = str(row["state"])
    peers = data.loc[
        data["state"].astype("string").eq(state) & observed_bill_mask(data)
    ].copy()
    peers = fill_not_applicable_counts(peers)

    warnings = []
    outside_ranges = 0
    if len(peers) < 20:
        warnings.append(
            f"Only {len(peers)} observed bill records are available for {state}."
        )

    for column in NUMERIC_FEATURES:
        if column not in peers.columns:
            continue
        values = pd.to_numeric(peers[column], errors="coerce").dropna()
        if len(values) < 5:
            continue
        low, high = values.quantile([0.01, 0.99])
        value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        if value < low or value > high:
            outside_ranges += 1
            warnings.append(
                f"{column} is outside the state sample's 1st–99th percentile range."
            )

    if issues:
        confidence = "Rejected"
    elif outside_ranges >= 3 or len(peers) < 20:
        confidence = "Low"
    elif outside_ranges == 0 and len(peers) >= 100:
        confidence = "High"
    else:
        confidence = "Medium"
    return confidence, issues + warnings, len(peers)


def _bar_items(series: pd.Series) -> list[dict[str, Any]]:
    entries = [
        (str(label), float(value))
        for label, value in series.items()
        if pd.notna(value) and math.isfinite(float(value))
    ]
    maximum = max((value for _, value in entries), default=0.0)
    return [
        {
            "label": label,
            "value": value,
            "width": max(4.0, value / maximum * 100) if maximum > 0 else 0.0,
        }
        for label, value in entries
    ]


def estimate_household(
    profile: pd.DataFrame,
    data: pd.DataFrame,
    metrics: dict[str, Any],
    bill_model: Any,
    cluster_model: Any,
) -> dict[str, Any]:
    confidence, profile_flags, state_peer_count = assess_profile_confidence(
        profile, data
    )
    result: dict[str, Any] = {
        "confidence": confidence,
        "profile_flags": profile_flags,
        "state_peer_count": state_peer_count,
        "blocked": confidence == "Rejected",
    }
    if result["blocked"]:
        return result

    bill_estimate = nonnegative_bill_estimate(
        float(bill_model.predict(profile)[0])
    )
    radius = metrics["models"][BILL_TARGET]["uncertainty"]["state_90pct_radius"]
    lower = max(0.0, bill_estimate - radius)
    upper = bill_estimate + radius
    marker_pct = float(
        np.clip(
            (bill_estimate - lower) / max(upper - lower, 1.0) * 100,
            4.0,
            96.0,
        )
    )

    row = profile.iloc[0]
    state = str(row["state"])
    expenditure = float(row["monthly_expenditure"])
    state_peers = data.loc[
        data["state"].astype("string").eq(state) & observed_bill_mask(data)
    ]
    state_expenditures = pd.to_numeric(
        state_peers["monthly_expenditure"], errors="coerce"
    )
    state_bills = pd.to_numeric(state_peers[BILL_TARGET], errors="coerce")
    state_shares = (
        state_bills / state_expenditures.where(state_expenditures.gt(0))
    ).replace([np.inf, -np.inf], np.nan).dropna() * 100
    median_share = state_shares.median()

    cluster_id = str(int(cluster_model.predict(profile)[0]))
    cluster = metrics["household_clusters"]["profiles"].get(cluster_id)
    if cluster is None:
        raise RuntimeError(f"No summary is available for household cluster {cluster_id}.")
    median_bill = cluster["median_observed_bill"]
    if median_bill is not None and median_bill > 0:
        difference = ((bill_estimate / median_bill) - 1) * 100
        difference_label = f"{difference:+.0f}% vs peer median (₹{median_bill:,.0f})"
    else:
        difference_label = "Peer median is not available"

    appliance_loads = estimate_appliance_load_breakdown(profile)
    maximum_load = max(
        (value for value in appliance_loads.values() if value is not None),
        default=0.0,
    )
    load_rows = [
        {
            "label": label,
            "value": value,
            "width": (
                max(4.0, value / maximum_load * 100)
                if value is not None and maximum_load > 0
                else 0.0
            ),
        }
        for label, value in appliance_loads.items()
    ]

    result.update(
        {
            "bill_estimate": bill_estimate,
            "lower_bill": lower,
            "upper_bill": upper,
            "marker_pct": marker_pct,
            "estimated_load": estimate_profile_daily_kwh(profile),
            "cluster_id": cluster_id,
            "cluster_label": cluster["label"].replace(
                "estimated-use", "appliance-use"
            ),
            "cluster_households": cluster["observed_bill_households"],
            "difference_label": difference_label,
            "peer_high": median_bill is not None and bill_estimate > median_bill,
            "burden_share": bill_estimate / expenditure * 100 if expenditure > 0 else None,
            "state_median_share": (
                float(median_share) if pd.notna(median_share) else None
            ),
            "appliance_loads": load_rows,
            "recommendations": generate_usage_recommendations(bill_model, profile),
        }
    )
    return result


def compare_households(
    data: pd.DataFrame,
    selected_state: str,
    selected_size: str,
) -> dict[str, Any]:
    states = sorted(data["state"].dropna().astype(str).unique())
    if selected_state not in states:
        raise ValueError("Choose a state from the available survey states.")
    if selected_size not in {"Any", "1–3", "4–6", "7+"}:
        raise ValueError("Choose a valid household-size group.")

    peers = data.loc[
        data["state"].astype("string").eq(selected_state)
        & observed_bill_mask(data)
    ].copy()
    if selected_size != "Any":
        lower, upper = {
            "1–3": (1, 3),
            "4–6": (4, 6),
            "7+": (7, np.inf),
        }[selected_size]
        peers = peers.loc[peers["household_size"].between(lower, upper)]
    if peers.empty:
        return {"empty": True, "state": selected_state, "size": selected_size}

    q25, median, q75 = peers[BILL_TARGET].quantile([0.25, 0.5, 0.75])
    bill_groups = peers.groupby("bill_group", observed=True)[BILL_TARGET].median()
    grid_hours = pd.to_numeric(peers["q302_grid_hrs_no"], errors="coerce")
    grid_bands = pd.cut(
        grid_hours,
        bins=[0, 12, 18, 24.01],
        labels=["<12 hrs", "12–18 hrs", "18–24 hrs"],
        right=False,
    )
    grid_bills = (
        peers.assign(_grid_availability=grid_bands)
        .dropna(subset=["_grid_availability"])
        .groupby("_grid_availability", observed=True)[BILL_TARGET]
        .median()
    )
    return {
        "empty": False,
        "state": selected_state,
        "size": selected_size,
        "households": int(len(peers)),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "bill_groups": _bar_items(bill_groups),
        "grid_bills": _bar_items(grid_bills),
    }


def build_analysis_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    bill_model_metrics = metrics["models"][BILL_TARGET]
    consumption_metrics = metrics["models"][CONSUMPTION_TARGET]
    bill_validation = bill_model_metrics["cross_validation"]
    consumption_validation = consumption_metrics["cross_validation"]
    bill_rows = [
        ("Shuffled five-fold", bill_validation["random_5fold"]),
        ("State-held-out five-fold", bill_validation["state_held_out_5fold"]),
    ]
    if "district_held_out_5fold" in bill_validation:
        bill_rows.append(
            ("District-held-out five-fold", bill_validation["district_held_out_5fold"])
        )
    weighted_results = bill_validation["state_held_out_5fold"].get("survey_weighted")
    if weighted_results:
        bill_rows.append(("Survey-weighted state-held-out", weighted_results))

    consumption_rows = [
        ("Shuffled five-fold", consumption_validation["random_5fold"]),
        ("State-held-out five-fold", consumption_validation["state_held_out_5fold"]),
    ]
    coverage = sorted(
        (
            {"state": state, **summary}
            for state, summary in metrics["consumption_pilot"][
                "coverage_by_state"
            ].items()
        ),
        key=lambda item: item["coverage"],
    )
    importance = sorted(
        bill_model_metrics["global_permutation_importance"],
        key=lambda item: item["mean_r2_decrease"],
        reverse=True,
    )[:10]
    max_importance = max(
        (float(item["mean_r2_decrease"]) for item in importance),
        default=0.0,
    )
    importance_rows = [
        {
            "feature": item["feature"],
            "value": float(item["mean_r2_decrease"]),
            "width": (
                max(4.0, float(item["mean_r2_decrease"]) / max_importance * 100)
                if max_importance > 0
                else 0.0
            ),
        }
        for item in importance
    ]
    clusters = sorted(
        metrics["household_clusters"]["profiles"].values(),
        key=lambda item: item["label"],
    )
    return {
        "selected_candidate": bill_model_metrics["model_candidate_comparison"][
            "selected"
        ],
        "bill_validation": bill_rows,
        "consumption_validation": consumption_rows,
        "coverage": coverage,
        "consumption_warning": metrics["consumption_pilot"]["warning"],
        "importance": importance_rows,
        "survey_weight_note": metrics["survey_weight_note"],
        "clusters": clusters,
        "cluster_households": sum(item["households"] for item in clusters),
    }


def calculate_meter_from_form(form: Mapping[str, Any]) -> dict[str, Any]:
    try:
        previous_date = date.fromisoformat(str(form.get("previous_date", "")))
        current_date = date.fromisoformat(str(form.get("current_date", "")))
    except ValueError as error:
        raise ValueError("Enter valid dates for both meter readings.") from error

    try:
        previous_reading = float(form.get("previous_reading", ""))
        current_reading = float(form.get("current_reading", ""))
        tariff = float(form.get("tariff", ""))
    except (TypeError, ValueError) as error:
        raise ValueError("Enter valid numeric readings and an energy rate.") from error

    estimate = calculate_meter_estimate(
        previous_reading_kwh=previous_reading,
        current_reading_kwh=current_reading,
        previous_reading_date=previous_date,
        current_reading_date=current_date,
        tariff_rupees_per_kwh=tariff,
    )
    return {
        "usage_kwh": estimate.usage_kwh,
        "elapsed_days": estimate.elapsed_days,
        "energy_charge": estimate.energy_charge,
        "average_daily_kwh": estimate.average_daily_kwh,
        "projected_30_day_kwh": estimate.projected_30_day_kwh,
        "projected_30_day_energy_charge": (
            estimate.projected_30_day_energy_charge
        ),
    }

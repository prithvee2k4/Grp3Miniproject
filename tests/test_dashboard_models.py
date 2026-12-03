import numpy as np
import pandas as pd
import pytest

from ceew_energy.ml.dashboard_features import estimate_appliance_load_breakdown
from ceew_energy.ml.dashboard_models import (
    ApplianceLoadFeatureEngineer,
    BILL_TARGET,
    CONSUMPTION_TARGET,
    FEATURES,
    USAGE_HOUR_FEATURES,
    estimate_profile_daily_kwh,
    generate_usage_recommendations,
    observed_bill_mask,
    prepare_training_data,
    prepare_cluster_features,
    validate_profile,
)


def sample_data() -> pd.DataFrame:
    data = {column: [1, 2, 3] for column in FEATURES}
    data.update(
        {
            "state": ["A", "A", "B"],
            BILL_TARGET: [100.0, 200.0, 300.0],
            CONSUMPTION_TARGET: [10.0, np.nan, 30.0],
            "avg_monthly_elec_bill_was_missing": [False, True, False],
            "q610_c_billed_amount": [100.0, 200.0, 300.0],
            "q315_a_bill_mar_jun": [100.0, 200.0, 300.0],
        }
    )
    return pd.DataFrame(data)


def test_bill_training_data_excludes_missing_target_rows_and_bill_leaks():
    features, target, groups = prepare_training_data(sample_data(), BILL_TARGET)

    assert target.tolist() == [100.0, 300.0]
    assert groups.tolist() == ["A", "B"]
    assert set(features.columns) == set(FEATURES)
    assert "q610_c_billed_amount" not in features
    assert "q315_a_bill_mar_jun" not in features


def test_consumption_training_data_uses_only_observed_billed_units():
    features, target, groups = prepare_training_data(
        sample_data(), CONSUMPTION_TARGET
    )

    assert target.tolist() == [10.0, 30.0]
    assert groups.tolist() == ["A", "B"]
    assert set(features.columns) == set(FEATURES)


def test_training_data_rejects_unknown_target():
    with pytest.raises(ValueError, match="Unsupported dashboard target"):
        prepare_training_data(sample_data(), "unknown_target")


def test_district_is_not_a_prediction_feature():
    assert "district" not in FEATURES


def test_bill_comparisons_can_identify_originally_observed_rows():
    observed = observed_bill_mask(sample_data())

    assert observed.tolist() == [True, False, True]


def test_profile_validation_rejects_grid_meter_inconsistency():
    profile = sample_data().loc[:0, FEATURES].copy()
    profile["q301_grid_yn"] = 0
    profile["q302_grid_hrs_no"] = 5
    profile["q312_grid_elec_meter_yn"] = 1
    profile["q466_fridge_yn"] = 0
    profile["q467_fridge_no"] = 2

    issues = validate_profile(profile)

    assert any("grid hours" in issue.lower() for issue in issues)
    assert any("meter" in issue for issue in issues)
    assert any("Refrigerator count" in issue for issue in issues)


def test_not_applicable_appliance_counts_are_zeroed():
    data = sample_data()
    data.loc[2, "q466_fridge_yn"] = 0
    data.loc[2, "q467_fridge_no"] = np.nan
    data.loc[2, "q409_ceiling_fan_yn"] = 0
    data.loc[2, "q410_ceiling_fan_no"] = np.nan
    data.loc[2, "q459_tv_yn"] = 0
    data.loc[2, "q460_tv_no"] = np.nan
    data.loc[2, "q415_table_fan_yn"] = 0
    data.loc[2, "q416_table_fan_no"] = np.nan
    data.loc[2, "q421_air_coolers_yn"] = 0
    data.loc[2, "q422_air_coolers_no"] = np.nan
    data.loc[2, "q477_water_pump_yn"] = 0
    data.loc[2, "q481_water_pump_hrs"] = np.nan

    features, _, _ = prepare_training_data(data, BILL_TARGET)

    for column in (
        "q467_fridge_no",
        "q410_ceiling_fan_no",
        "q460_tv_no",
        "q416_table_fan_no",
        "q422_air_coolers_no",
        "q481_water_pump_hrs",
        "q412_fan_1_hrs",
        "q412_fan_2_hrs",
        "q412_fan_3_hrs",
        "q418_table_fan_1_hrs",
        "q424_air_coolers_1_hrs",
        "q464_tv_most_hrs",
    ):
        assert features.loc[2, column] == 0


def test_nominal_load_feature_uses_reported_hours_and_wattage_assumptions():
    features = sample_data().loc[[0], FEATURES].copy()
    features.loc[:, USAGE_HOUR_FEATURES] = 0
    features.loc[0, "q412_fan_1_hrs"] = 2
    features.loc[0, "q481_water_pump_hrs"] = 1

    engineer = ApplianceLoadFeatureEngineer().fit(features)
    estimated = engineer.transform(features)

    assert estimated.loc[0, "estimated_daily_kwh"] == pytest.approx(0.9)


def test_appliance_breakdown_sums_to_load_proxy_and_marks_fridge_unknown():
    profile = sample_data().loc[[0], FEATURES].copy()

    breakdown = estimate_appliance_load_breakdown(profile)
    estimated_load = estimate_profile_daily_kwh(profile)

    assert sum(value for value in breakdown.values() if value is not None) == pytest.approx(
        estimated_load
    )
    assert breakdown["Fridge"] is None

    profile.loc[:, "q467_fridge_no"] = 0
    assert estimate_appliance_load_breakdown(profile)["Fridge"] == 0


def test_appliance_breakdown_rejects_out_of_range_usage_hours():
    profile = sample_data().loc[[0], FEATURES].copy()
    profile.loc[:, "q481_water_pump_hrs"] = 25

    with pytest.raises(ValueError, match="between zero and 24 hours"):
        estimate_appliance_load_breakdown(profile)


def test_cluster_features_exclude_target_and_location():
    data = sample_data()
    data["district"] = ["D1", "D1", "D2"]

    features = prepare_cluster_features(data)

    assert BILL_TARGET not in features
    assert "district" not in features
    assert "state" not in features


def test_usage_scenarios_rank_only_modelled_bill_reductions():
    class UsageSensitiveModel:
        def predict(self, features):
            weights = {
                "q412_fan_1_hrs": 1,
                "q412_fan_2_hrs": 2,
                "q412_fan_3_hrs": 3,
                "q418_table_fan_1_hrs": 4,
                "q424_air_coolers_1_hrs": 9,
                "q464_tv_most_hrs": 8,
                "q481_water_pump_hrs": 10,
            }
            return np.array(
                [
                    100
                    + sum(
                        features.iloc[0][column] * weight
                        for column, weight in weights.items()
                    )
                ]
            )

    profile = sample_data().loc[[0], FEATURES].copy()
    recommendations = generate_usage_recommendations(
        UsageSensitiveModel(), profile
    )

    assert [item["appliance"] for item in recommendations] == [
        "Water pump",
        "Air cooler",
        "Most-used television",
    ]
    assert recommendations[0]["from_hours"] == 1
    assert recommendations[0]["to_hours"] == 0.5

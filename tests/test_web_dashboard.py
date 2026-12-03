import numpy as np
import pandas as pd
import pytest

from ceew_energy.ml.dashboard_schema import (
    BILL_TARGET,
    CONSUMPTION_TARGET,
    FEATURES,
    MISSING_FLAG,
)
from ceew_energy.web import create_app
from ceew_energy.web import routes
from ceew_energy.web.services import (
    build_household_profile,
    default_profile_values,
)


class ConstantBillModel:
    def predict(self, features):
        return np.full(len(features), 1200.0)


class ConstantClusterModel:
    def predict(self, features):
        return np.zeros(len(features), dtype=int)


def _sample_data():
    rows = []
    for index, grid_hours in enumerate((8, 16, 20)):
        row = dict.fromkeys(FEATURES, 0)
        row.update(
            {
                "state": "Andhra Pradesh",
                "respondent_age": 40,
                "household_size": 4,
                "monthly_expenditure": 20000,
                "q302_grid_hrs_no": grid_hours,
                "q301_grid_yn": 1,
                "q312_grid_elec_meter_yn": 1,
                "q467_fridge_no": 1,
                "q466_fridge_yn": 1,
                "q410_ceiling_fan_no": 3,
                "q409_ceiling_fan_yn": 1,
                "q412_fan_1_hrs": 6,
                "q412_fan_2_hrs": 6,
                "q412_fan_3_hrs": 6,
                "q460_tv_no": 1,
                "q459_tv_yn": 1,
                "q464_tv_most_hrs": 5,
                BILL_TARGET: 900 + index * 100,
                MISSING_FLAG: "false",
                "bill_group": "High (700-1499)",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _sample_metrics():
    scores = {"R2": 0.5, "MAE": 100.0, "RMSE": 200.0}
    return {
        "models": {
            BILL_TARGET: {
                "uncertainty": {"state_90pct_radius": 400.0},
                "model_candidate_comparison": {"selected": "test model"},
                "cross_validation": {
                    "random_5fold": scores,
                    "state_held_out_5fold": scores,
                },
                "global_permutation_importance": [
                    {"feature": "monthly_expenditure", "mean_r2_decrease": 0.2}
                ],
            },
            CONSUMPTION_TARGET: {
                "cross_validation": {
                    "random_5fold": scores,
                    "state_held_out_5fold": scores,
                }
            },
        },
        "consumption_pilot": {
            "coverage_by_state": {"Andhra Pradesh": {"coverage": 0.5}},
            "warning": "Coverage is incomplete.",
        },
        "household_clusters": {
            "profiles": {
                "0": {
                    "label": "Low estimated-use",
                    "households": 3,
                    "observed_bill_households": 3,
                    "median_observed_bill": 1000.0,
                    "median_estimated_daily_kwh": 1.2,
                }
            }
        },
        "survey_weight_note": "Survey weights are not used in this comparison.",
    }


@pytest.fixture
def client(monkeypatch):
    resources = (
        _sample_data(),
        _sample_metrics(),
        ConstantBillModel(),
        ConstantClusterModel(),
    )
    monkeypatch.setattr(routes, "load_dashboard_resources", lambda: resources)
    app = create_app({"TESTING": True})
    return app.test_client()


def test_dashboard_renders_estimate_and_survey_analysis(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"Estimated monthly bill" in response.data
    assert b"Electricity accounts for about" in response.data
    assert b"Median bill by grid availability" in response.data
    assert b"How estimates work" in response.data


def test_zero_refrigerators_means_no_refrigerator():
    values = default_profile_values("Andhra Pradesh")
    values["fridge_count"] = 0

    _, profile = build_household_profile(
        values,
        ["Andhra Pradesh"],
    )

    assert profile.iloc[0]["q467_fridge_no"] == 0
    assert profile.iloc[0]["q466_fridge_yn"] == 0


def test_invalid_profile_input_is_reported_without_an_estimate(client):
    response = client.post("/", data={"action": "estimate", "household_size": "0"})

    assert response.status_code == 200
    assert b"Members must be between 1 and 30" in response.data
    assert b"Estimated monthly bill" not in response.data


def test_meter_calculator_renders_calculated_usage(client):
    response = client.post(
        "/",
        data={
            "action": "meter",
            "previous_date": "2026-01-01",
            "current_date": "2026-01-26",
            "previous_reading": "1500",
            "current_reading": "1625",
            "tariff": "8.5",
        },
    )

    assert response.status_code == 200
    assert b"125.00 kWh" in response.data
    assert b"1,062.50" in response.data


def test_meter_calculator_is_independent_of_household_profile(client):
    response = client.post(
        "/",
        data={
            "action": "meter",
            "household_size": "0",
            "previous_date": "2026-01-01",
            "current_date": "2026-01-26",
            "previous_reading": "1500",
            "current_reading": "1625",
            "tariff": "8.5",
        },
    )

    assert response.status_code == 200
    assert b"Members must be between 1 and 30" in response.data
    assert b"125.00 kWh" in response.data


def test_health_route_returns_json_status(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json == {"status": "ok"}

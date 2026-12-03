"""Train the lightweight models used by the interactive dashboard."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ceew_energy.ml.dashboard_features import (
    ApplianceLoadFeatureEngineer,
    ESTIMATED_DAILY_KWH,
    NOMINAL_POWER_WATTS,
)
from ceew_energy.ml.dashboard_schema import (
    BILL_TARGET,
    CATEGORICAL_FEATURES,
    CLUSTER_CATEGORICAL_FEATURES,
    CLUSTER_FEATURES,
    CLUSTER_NUMERIC_FEATURES,
    CONSUMPTION_TARGET,
    DATA_PATH,
    FEATURES,
    MISSING_FLAG,
    NUMERIC_FEATURES,
    NOT_APPLICABLE_COUNTS as NOT_APPLICABLE_COUNTS,
    OUTPUT_DIR,
    ROOT as ROOT,
    USAGE_HOUR_FEATURES,
    fill_not_applicable_counts,
    nonnegative_bill_estimate,
    observed_bill_mask,
    validate_profile as validate_profile,
)

__all__ = ["NOT_APPLICABLE_COUNTS", "ROOT", "validate_profile"]

RANDOM_STATE = 42
FOLDS = 5
BASE_NUMERIC_FEATURES = [
    column for column in NUMERIC_FEATURES if column not in USAGE_HOUR_FEATURES
]


def _fit_model(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
    weights: pd.Series | None,
) -> None:
    if weights is None:
        model.fit(features, target)
        return
    model.fit(features, target, model__sample_weight=weights)


def get_survey_weights(data: pd.DataFrame) -> pd.Series | None:
    """Return a positive, finite survey-weight candidate when available."""
    for column in ("sw_state", "sw_dist"):
        if column not in data.columns:
            continue
        weights = pd.to_numeric(data[column], errors="coerce")
        if (
            weights.notna().all()
            and np.isfinite(weights).all()
            and weights.gt(0).all()
        ):
            return weights
    return None


def prepare_training_data(
    data: pd.DataFrame, target_name: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return user-available features, observed target values, and state groups."""
    if target_name == BILL_TARGET:
        required_columns = set(FEATURES) | {target_name, MISSING_FLAG, "state"}
    elif target_name != CONSUMPTION_TARGET:
        raise ValueError(f"Unsupported dashboard target: {target_name}")
    else:
        required_columns = set(FEATURES) | {target_name, "state"}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise KeyError(f"Required columns are missing: {missing_columns}")

    target_values = pd.to_numeric(data[target_name], errors="coerce")
    observed = target_values.notna() & np.isfinite(target_values)
    if target_name == BILL_TARGET:
        observed &= observed_bill_mask(data)

    features = data.loc[observed, FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features = fill_not_applicable_counts(features)
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype(object)
        features[column] = values.where(pd.notna(values), np.nan)

    target = target_values.loc[observed].astype(float)
    groups = (
        data.loc[observed, "state"]
        .astype("string")
        .fillna("__missing_state__")
        .astype(str)
    )
    return features, target, groups


def make_model_pipeline(include_usage_features: bool = True) -> Pipeline:
    numeric = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_features = (
        NUMERIC_FEATURES + [ESTIMATED_DAILY_KWH]
        if include_usage_features
        else BASE_NUMERIC_FEATURES
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0,
    )
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=8.0,
        random_state=RANDOM_STATE,
    )
    steps = []
    if include_usage_features:
        steps.append(("energy_features", ApplianceLoadFeatureEngineer()))
    steps.extend([("preprocessor", preprocessor), ("model", model)])
    return Pipeline(steps)


def make_cluster_pipeline() -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric,
                CLUSTER_NUMERIC_FEATURES + [ESTIMATED_DAILY_KWH],
            ),
            ("categorical", categorical, CLUSTER_CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            ("energy_features", ApplianceLoadFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("scaler", StandardScaler()),
            ("clusterer", KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE)),
        ]
    )


def prepare_cluster_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build target-free survey features for exploratory household clustering."""
    missing = sorted(set(CLUSTER_FEATURES) - set(data.columns))
    if missing:
        raise KeyError(f"Required clustering columns are missing: {missing}")
    features = data.loc[:, CLUSTER_FEATURES].copy()
    for column in CLUSTER_NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    features = fill_not_applicable_counts(features)
    for column in CLUSTER_CATEGORICAL_FEATURES:
        values = features[column].astype(object)
        features[column] = values.where(pd.notna(values), np.nan)
    return features


def train_household_clusters(data: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    """Fit target-free K-Means profiles and summarize observed cluster bills."""
    features = prepare_cluster_features(data)
    if len(features) < 4:
        raise ValueError("At least four households are required for four clusters.")
    model = make_cluster_pipeline()
    model.fit(features)
    cluster_ids = model.predict(features)
    estimated_load = model.named_steps["energy_features"].transform(features)[
        ESTIMATED_DAILY_KWH
    ]
    cluster_data = pd.DataFrame(
        {
            "cluster_id": cluster_ids,
            "estimated_daily_kwh": estimated_load.to_numpy(),
            "bill": pd.to_numeric(data[BILL_TARGET], errors="coerce").to_numpy(),
        },
        index=data.index,
    )
    if MISSING_FLAG in data:
        cluster_data.loc[~observed_bill_mask(data), "bill"] = np.nan
    cluster_order = (
        cluster_data.groupby("cluster_id")["estimated_daily_kwh"]
        .median()
        .sort_values()
        .index.tolist()
    )
    rank_labels = {
        cluster_id: label
        for cluster_id, label in zip(
            cluster_order,
            (
                "Lower estimated-use profile",
                "Moderate estimated-use profile",
                "Higher estimated-use profile",
                "Highest estimated-use profile",
            ),
        )
    }
    profiles = {}
    for cluster_id, group in cluster_data.groupby("cluster_id"):
        bills = group["bill"].dropna()
        profiles[str(int(cluster_id))] = {
            "label": rank_labels[cluster_id],
            "households": int(len(group)),
            "observed_bill_households": int(len(bills)),
            "median_observed_bill": float(bills.median()) if len(bills) else None,
            "median_estimated_daily_kwh": float(
                group["estimated_daily_kwh"].median()
            ),
        }
    joblib.dump(model, OUTPUT_DIR / "dashboard_household_cluster.pkl")
    return model, profiles


def generate_usage_recommendations(
    bill_model: Any, profile: pd.DataFrame
) -> list[dict[str, float | str]]:
    """Rank one-at-a-time usage scenarios by modeled bill change, not causal savings."""
    scenarios = (
        ("q412_fan_1_hrs", "Ceiling fan 1"),
        ("q412_fan_2_hrs", "Ceiling fan 2"),
        ("q412_fan_3_hrs", "Ceiling fan 3"),
        ("q418_table_fan_1_hrs", "Table fan"),
        ("q424_air_coolers_1_hrs", "Air cooler"),
        ("q464_tv_most_hrs", "Most-used television"),
        ("q481_water_pump_hrs", "Water pump"),
    )
    baseline = nonnegative_bill_estimate(float(bill_model.predict(profile)[0]))
    recommendations = []
    for column, label in scenarios:
        current_hours = float(profile.iloc[0][column])
        if current_hours <= 0:
            continue
        scenario = profile.copy()
        scenario[column] = pd.to_numeric(scenario[column], errors="coerce").astype(
            float
        )
        reduced_hours = current_hours / 2
        scenario.loc[scenario.index[0], column] = reduced_hours
        scenario_estimate = nonnegative_bill_estimate(
            float(bill_model.predict(scenario)[0])
        )
        modeled_change = baseline - scenario_estimate
        if modeled_change > 0:
            recommendations.append(
                {
                    "appliance": label,
                    "from_hours": current_hours,
                    "to_hours": reduced_hours,
                    "modeled_monthly_difference": modeled_change,
                }
            )
    return sorted(
        recommendations,
        key=lambda item: float(item["modeled_monthly_difference"]),
        reverse=True,
    )[:3]


def estimate_profile_daily_kwh(profile: pd.DataFrame) -> float:
    """Return a nominal-wattage daily-load estimate for a profile."""
    engineer = ApplianceLoadFeatureEngineer().fit(profile)
    return float(engineer.transform(profile)[ESTIMATED_DAILY_KWH].iloc[0])


def evaluate_model(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    district_groups: pd.Series | None = None,
    weights: pd.Series | None = None,
    log_target: bool = False,
    include_usage_features: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate profile models with random and state-held-out out-of-fold predictions."""
    if groups.nunique() < FOLDS:
        raise ValueError(
            f"Need at least {FOLDS} states for grouped validation; found {groups.nunique()}."
        )

    splitters: dict[str, Any] = {
        "random_5fold": KFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "state_held_out_5fold": GroupKFold(n_splits=FOLDS),
    }
    if district_groups is not None and district_groups.nunique() >= FOLDS:
        splitters["district_held_out_5fold"] = GroupKFold(n_splits=FOLDS)
    model_weights = (
        weights.reindex(features.index).fillna(0.0).clip(lower=0.0)
        if weights is not None
        else None
    )
    if model_weights is not None and model_weights.mean() > 0:
        model_weights = model_weights / model_weights.mean()
    if log_target and target.le(-1).any():
        raise ValueError("Log-transformed targets must be greater than -1.")
    results: dict[str, dict[str, Any]] = {}
    for name, splitter in splitters.items():
        predictions = np.full(len(target), np.nan)
        if name.endswith("held_out_5fold"):
            active_groups = (
                district_groups
                if name.startswith("district")
                else groups
            )
            splits = splitter.split(
                features, target, groups=active_groups
            )
        else:
            splits = splitter.split(features, target)
        for train_indices, validation_indices in splits:
            model = make_model_pipeline(include_usage_features)
            if log_target:
                model = TransformedTargetRegressor(
                    regressor=model, func=np.log1p, inverse_func=np.expm1
                )
            _fit_model(
                model,
                features.iloc[train_indices],
                target.iloc[train_indices],
                model_weights.iloc[train_indices] if model_weights is not None else None,
            )
            predictions[validation_indices] = model.predict(
                features.iloc[validation_indices]
            )
        if not np.isfinite(predictions).all():
            raise RuntimeError(f"Validation left predictions missing for {name}.")
        scores: dict[str, Any] = {
            "MAE": float(mean_absolute_error(target, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(target, predictions))),
            "R2": float(r2_score(target, predictions)),
        }
        if model_weights is not None:
            scores["survey_weighted"] = {
                "MAE": float(
                    mean_absolute_error(
                        target, predictions, sample_weight=model_weights
                    )
                ),
                "RMSE": float(
                    np.sqrt(
                        mean_squared_error(
                            target, predictions, sample_weight=model_weights
                        )
                    )
                ),
                "R2": float(
                    r2_score(target, predictions, sample_weight=model_weights)
                ),
            }
        results[name] = scores
    return results


def evaluate_grouped_permutation_importance(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    weights: pd.Series | None = None,
    log_target: bool = False,
    include_usage_features: bool = True,
) -> list[dict[str, float | str]]:
    """Estimate global, non-causal feature importance on held-out states."""
    splitter = GroupKFold(n_splits=FOLDS)
    fold_importances = []
    model_weights = (
        weights.reindex(features.index).fillna(0.0).clip(lower=0.0)
        if weights is not None
        else None
    )
    if model_weights is not None and model_weights.mean() > 0:
        model_weights = model_weights / model_weights.mean()
    for train_indices, validation_indices in splitter.split(
        features, target, groups=groups
    ):
        model = make_model_pipeline(include_usage_features)
        if log_target:
            model = TransformedTargetRegressor(
                regressor=model, func=np.log1p, inverse_func=np.expm1
            )
        _fit_model(
            model,
            features.iloc[train_indices],
            target.iloc[train_indices],
            model_weights.iloc[train_indices] if model_weights is not None else None,
        )
        result = permutation_importance(
            model,
            features.iloc[validation_indices],
            target.iloc[validation_indices],
            scoring="r2",
            n_repeats=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        fold_importances.append(result.importances_mean)

    mean_importance = np.mean(fold_importances, axis=0)
    return [
        {"feature": str(feature), "mean_r2_decrease": float(importance)}
        for feature, importance in sorted(
            zip(features.columns, mean_importance),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def calculate_uncertainty_intervals(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    weights: pd.Series | None,
    log_target: bool = False,
    include_usage_features: bool = True,
) -> dict[str, float]:
    """Calculate 90% absolute residual radii from held-out folds."""
    radii = {}
    splitters = {
        "random": KFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "state": GroupKFold(n_splits=FOLDS),
    }
    model_weights = (
        weights.reindex(features.index).fillna(0.0).clip(lower=0.0)
        if weights is not None
        else None
    )
    if model_weights is not None and model_weights.mean() > 0:
        model_weights = model_weights / model_weights.mean()
    for name, splitter in splitters.items():
        residuals = []
        residual_weights = []
        splits = (
            splitter.split(features, target, groups=groups)
            if name == "state"
            else splitter.split(features, target)
        )
        for train_indices, validation_indices in splits:
            model = make_model_pipeline(include_usage_features)
            if log_target:
                model = TransformedTargetRegressor(
                    regressor=model, func=np.log1p, inverse_func=np.expm1
                )
            _fit_model(
                model,
                features.iloc[train_indices],
                target.iloc[train_indices],
                model_weights.iloc[train_indices] if model_weights is not None else None,
            )
            predictions = model.predict(features.iloc[validation_indices])
            residuals.extend(
                np.abs(
                    target.iloc[validation_indices].to_numpy() - predictions
                ).tolist()
            )
            if model_weights is not None:
                residual_weights.extend(
                    model_weights.iloc[validation_indices].tolist()
                )
        if residual_weights:
            ordered = np.argsort(residuals)
            sorted_residuals = np.asarray(residuals)[ordered]
            sorted_weights = np.asarray(residual_weights)[ordered]
            cumulative_weight = np.cumsum(sorted_weights) / sorted_weights.sum()
            radius = np.interp(0.90, cumulative_weight, sorted_residuals)
        else:
            radius = np.quantile(residuals, 0.90)
        radii[f"{name}_90pct_radius"] = float(radius)
    return radii


def train_dashboard_models(data: pd.DataFrame | None = None) -> dict[str, Any]:
    """Evaluate and persist the bill model and the explicitly experimental units model."""
    if data is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Required modelling data was not found: {DATA_PATH}")
        data = pd.read_csv(DATA_PATH, low_memory=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_results: dict[str, Any] = {}
    _, cluster_profiles = train_household_clusters(data)
    bill_weights = get_survey_weights(data)
    for target_name in (BILL_TARGET, CONSUMPTION_TARGET):
        features, target, groups = prepare_training_data(data, target_name)
        district_groups = None
        if target_name == BILL_TARGET and "district" in data.columns:
            district_groups = (
                data.loc[features.index, "state"].fillna("__missing_state__").astype(str)
                + "|"
                + data.loc[features.index, "district"]
                .fillna("__missing_district__")
                .astype(str)
            )
        survey_weights = (
            bill_weights.reindex(features.index)
            if target_name == BILL_TARGET and bill_weights is not None
            else None
        )
        if survey_weights is not None:
            survey_weights = survey_weights / survey_weights.mean()
        selected_log_target = False
        selected_usage_features = True
        candidate_comparison = None
        if target_name == BILL_TARGET:
            candidate_results = {
                "existing_features_raw": evaluate_model(
                    features,
                    target,
                    groups,
                    district_groups=district_groups,
                    weights=survey_weights,
                    include_usage_features=False,
                ),
                "reported_usage_and_load_raw": evaluate_model(
                    features,
                    target,
                    groups,
                    district_groups=district_groups,
                    weights=survey_weights,
                ),
                "reported_usage_and_load_log1p": evaluate_model(
                    features,
                    target,
                    groups,
                    district_groups=district_groups,
                    weights=survey_weights,
                    log_target=True,
                ),
            }
            selected_candidate = min(
                candidate_results,
                key=lambda candidate: candidate_results[candidate][
                    "state_held_out_5fold"
                ]["MAE"],
            )
            metrics = candidate_results[selected_candidate]
            selected_usage_features = selected_candidate != "existing_features_raw"
            selected_log_target = (
                selected_candidate == "reported_usage_and_load_log1p"
            )
            candidate_comparison = {
                "selected": selected_candidate,
                "selection_metric": "state_held_out_5fold MAE",
                "candidates": candidate_results,
            }
        else:
            metrics = evaluate_model(
                features,
                target,
                groups,
                district_groups=district_groups,
                weights=survey_weights,
            )
        model_results[target_name] = {
            "training_rows": int(len(target)),
            "features": FEATURES if selected_usage_features else BASE_NUMERIC_FEATURES
            + CATEGORICAL_FEATURES,
            "cross_validation": metrics,
        }
        if target_name == BILL_TARGET:
            model_results[target_name]["model_candidate_comparison"] = (
                candidate_comparison
            )
            model_results[target_name]["objective"] = (
                "HistGradientBoostingRegressor with absolute-error loss; "
                "the point prediction targets a conditional median."
            )
            model_results[target_name]["global_permutation_importance"] = (
                evaluate_grouped_permutation_importance(
                    features,
                    target,
                    groups,
                    survey_weights,
                    selected_log_target,
                    selected_usage_features,
                )
            )
            model_results[target_name]["uncertainty"] = calculate_uncertainty_intervals(
                features,
                target,
                groups,
                survey_weights,
                selected_log_target,
                selected_usage_features,
            )
            model_results[target_name]["survey_weight_column"] = (
                "sw_state"
                if bill_weights is not None and "sw_state" in data.columns
                else (
                    "sw_dist"
                    if bill_weights is not None and "sw_dist" in data.columns
                    else None
                )
            )
            final_model = make_model_pipeline(selected_usage_features)
            if selected_log_target:
                final_model = TransformedTargetRegressor(
                    regressor=final_model, func=np.log1p, inverse_func=np.expm1
                )
            _fit_model(
                final_model,
                features,
                target,
                survey_weights,
            )
            artifact_name = "dashboard_bill_model.pkl"
            joblib.dump(final_model, OUTPUT_DIR / artifact_name)
            model_results[target_name]["artifact"] = artifact_name

    observed_units = pd.to_numeric(data[CONSUMPTION_TARGET], errors="coerce").notna()
    coverage_data = pd.DataFrame(
        {"state": data["state"], "_units_observed": observed_units}
    )
    state_rows = coverage_data.groupby("state", dropna=False, observed=True)
    coverage_by_state = {}
    for state, state_frame in state_rows:
        state_name = "__missing_state__" if pd.isna(state) else str(state)
        coverage_by_state[state_name] = {
            "households": int(len(state_frame)),
            "units_observed": int(state_frame["_units_observed"].sum()),
            "coverage": float(state_frame["_units_observed"].mean()),
        }

    report = {
        "target_scope": {
            "bill": "Average monthly electricity bill in rupees.",
            "consumption": (
                "q610_b_billed_units: units recorded on an observed electricity bill; "
                "the codebook must confirm the unit and billing-period interpretation."
            ),
        },
        "consumption_pilot": {
            "status": "exploratory_only",
            "prediction_enabled": False,
            "observed_rows": int(observed_units.sum()),
            "total_rows": int(len(data)),
            "coverage": float(observed_units.mean()),
            "coverage_by_state": coverage_by_state,
            "warning": (
                "Billed-unit observations are sparse and highly uneven across states. "
                "State-held-out validation is required before enabling predictions; do not "
                "interpret the target as monthly kWh without verifying the survey codebook."
            ),
        },
        "models": model_results,
        "household_clusters": {
            "algorithm": "KMeans (four clusters)",
            "artifact": "dashboard_household_cluster.pkl",
            "features": CLUSTER_FEATURES,
            "profiles": cluster_profiles,
            "nominal_power_watts": NOMINAL_POWER_WATTS,
            "interpretation": (
                "Exploratory survey profiles based on reported appliance ownership "
                "and usage. Names are ranked by estimated daily kWh using nominal "
                "wattage assumptions; they are not validated demographic segments."
            ),
        },
        "survey_weight_note": (
            "The model uses mean-normalized sw_state when present and reports weighted "
            "and unweighted metrics. Confirm the official codebook's weight definition "
            "before making population-representative claims."
        ),
        "validation": (
            "Five-fold shuffled, state-held-out, and district-held-out cross-validation; "
            "preprocessing is fitted within each fold. The absolute-error HistGradientBoosting "
            "candidate was selected after pilot comparison. These cross-validation results "
            "are model-selection evidence, not an untouched external test."
        ),
    }
    metrics_path = OUTPUT_DIR / "dashboard_model_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = train_dashboard_models()
    for target_name, model_info in result["models"].items():
        print(f"\n{target_name}: {model_info['training_rows']} training rows")
        for scheme, scores in model_info["cross_validation"].items():
            print(f"  {scheme}: {scores}")
    print(
        "\nConsumption pilot coverage: "
        f"{result['consumption_pilot']['observed_rows']}/"
        f"{result['consumption_pilot']['total_rows']} "
        f"({result['consumption_pilot']['coverage']:.1%})"
    )

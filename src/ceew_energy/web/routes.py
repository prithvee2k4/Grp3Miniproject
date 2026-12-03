"""HTTP routes for the household energy dashboard."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from flask import Blueprint, jsonify, render_template, request

from ceew_energy.web.services import (
    build_analysis_summary,
    build_household_profile,
    calculate_meter_from_form,
    compare_households,
    default_profile_values,
    display_profile_values,
    estimate_household,
    load_dashboard_resources,
)


dashboard = Blueprint("dashboard", __name__)


@dashboard.get("/health")
def health() -> tuple[Any, int]:
    return jsonify(status="ok"), 200


@dashboard.route("/", methods=["GET", "POST"])
def index():
    data, metrics, bill_model, cluster_model = load_dashboard_resources()
    states = sorted(data["state"].dropna().astype(str).unique())
    if not states:
        raise RuntimeError("No survey states are available for the dashboard.")
    default_state = "Andhra Pradesh" if "Andhra Pradesh" in states else states[0]
    profile_form = default_profile_values(default_state)
    if request.method == "POST":
        profile_form = display_profile_values(request.form, default_state)

    action = request.form.get("action", "estimate") if request.method == "POST" else ""
    active_section = {
        "compare": "comparisons",
        "meter": "meter",
        "methodology": "analysis",
    }.get(action, "overview")

    profile_errors: list[str] = []
    estimate: dict[str, Any] | None = None
    try:
        normalized_values, profile = build_household_profile(
            profile_form if request.method == "GET" else request.form,
            states,
        )
        profile_form = normalized_values
        estimate = estimate_household(
            profile,
            data,
            metrics,
            bill_model,
            cluster_model,
        )
    except ValueError as error:
        profile_errors.append(str(error))

    comparison_state = (
        request.form.get("compare_state", default_state)
        if request.method == "POST"
        else default_state
    )
    comparison_size = (
        request.form.get("compare_size", "Any")
        if request.method == "POST"
        else "Any"
    )
    comparison: dict[str, Any] | None = None
    comparison_error = ""
    try:
        comparison = compare_households(
            data,
            comparison_state,
            comparison_size,
        )
    except ValueError as error:
        comparison_error = str(error)

    today = date.today()
    meter_form = {
        "previous_date": (today - timedelta(days=30)).isoformat(),
        "current_date": today.isoformat(),
        "previous_reading": "0.00",
        "current_reading": "0.00",
        "tariff": "8.00",
    }
    if request.method == "POST":
        for field in meter_form:
            meter_form[field] = request.form.get(field, meter_form[field])

    meter_result: dict[str, Any] | None = None
    meter_error = ""
    if request.method == "POST" and action == "meter":
        try:
            meter_result = calculate_meter_from_form(request.form)
        except ValueError as error:
            meter_error = str(error)

    return render_template(
        "dashboard.html",
        data=data,
        states=states,
        profile=profile_form,
        estimate=estimate,
        profile_errors=profile_errors,
        comparison=comparison,
        comparison_state=comparison_state,
        comparison_size=comparison_size,
        comparison_error=comparison_error,
        meter_form=meter_form,
        meter_result=meter_result,
        meter_error=meter_error,
        analysis=build_analysis_summary(metrics),
        active_section=active_section,
    )

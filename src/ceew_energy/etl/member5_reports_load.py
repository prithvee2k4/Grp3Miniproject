
"""Member 5 - Reports and load.

Generate summary reports and save the analysis-ready dataset.
"""

import sqlite3
import pandas as pd

from ceew_energy.etl import config, log


IMPLEMENTED = True


def weighted_mean(values, weights=None):
    """Calculate a weighted mean, falling back safely to an unweighted mean."""
    values = pd.to_numeric(values, errors="coerce")
    if weights is None:
        return round(float(values.mean()), 2) if values.notna().any() else None
    weights = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    valid = values.notna() & weights.gt(0)
    if not valid.any():
        return None
    return round(
        float((values[valid] * weights[valid]).sum() / weights[valid].sum()),
        2,
    )


def generate_reports(df):
    """Generate all required report DataFrames."""

    print("[Member 5] Generating reports...")

    reports = {}
    weight_column = next(
        (
            column
            for column in ("survey_weight", "sw_state", "sw_dist")
            if column in df.columns
        ),
        None,
    )
    weights = df[weight_column].fillna(1.0) if weight_column else None

    # 1. Complete cleaned dataset
    reports["cleaned_data.csv"] = df.copy()

    # 2. Summary statistics for numeric columns
    numeric_df = df.select_dtypes(include="number")

    reports["summary_statistics.csv"] = (
        numeric_df.describe()
        .T
        .reset_index()
        .rename(columns={"index": "column"})
        .round(2)
    )

    # 3. State-wise report
    state_rows = []
    for state, frame in df.groupby("state", observed=True):
        frame_weights = weights.loc[frame.index] if weights is not None else None
        state_rows.append(
            {
                "state": state,
                "households": int(frame["hhid"].count()),
                "effective_weighted_households": (
                    round(float(frame_weights.sum()), 2)
                    if frame_weights is not None
                    else int(frame["hhid"].count())
                ),
                "avg_monthly_expenditure": weighted_mean(
                    frame["monthly_expenditure"], frame_weights
                ),
                "avg_monthly_elec_bill": weighted_mean(
                    frame["avg_monthly_elec_bill"], frame_weights
                ),
                "house_ownership_rate": weighted_mean(
                    frame["owns_house"], frame_weights
                ),
            }
        )
    state_report = pd.DataFrame(state_rows)

    state_report["house_ownership_rate"] *= 100

    reports["state_wise_report.csv"] = (
        state_report.sort_values(
            "avg_monthly_elec_bill",
            ascending=False
        ).round(2)
    )

    # 4. Districts with the highest average electricity bills
    district_rows = []
    for (state, district), frame in df.groupby(
        ["state", "district"], observed=True
    ):
        frame_weights = weights.loc[frame.index] if weights is not None else None
        district_rows.append(
            {
                "state": state,
                "district": district,
                "households": int(frame["hhid"].count()),
                "avg_monthly_elec_bill": weighted_mean(
                    frame["avg_monthly_elec_bill"], frame_weights
                ),
            }
        )
    district_report = pd.DataFrame(district_rows)
    district_report = district_report.sort_values(
        "avg_monthly_elec_bill",
        ascending=False,
        na_position="last",
    )

    reports["top10_districts_by_elec_bill.csv"] = (
        district_report.head(10).reset_index(drop=True).round(2)
    )

    # 5. Districts with the lowest average electricity bills
    reports["bottom10_districts_by_elec_bill.csv"] = (
        district_report.sort_values(
            "avg_monthly_elec_bill",
            ascending=True
        ).head(10).reset_index(drop=True).round(2)
    )

    # 6. Income category report
    reports["income_category_report.csv"] = (
        df.groupby("income_category", dropna=False, observed=True)
        .agg(
            households=("hhid", "count"),
            avg_monthly_expenditure=("monthly_expenditure", "mean"),
            avg_monthly_elec_bill=("avg_monthly_elec_bill", "mean")
        )
        .reset_index()
        .round(2)
    )

    # 7. Household size report
    reports["household_size_report.csv"] = (
        df.groupby("household_size_group", dropna=False, observed=True)
        .agg(
            households=("hhid", "count"),
            avg_household_size=("household_size", "mean"),
            avg_monthly_elec_bill=("avg_monthly_elec_bill", "mean"),
            avg_monthly_expenditure=("monthly_expenditure", "mean")
        )
        .reset_index()
        .round(2)
    )

    # 8. Monthly interview report
    monthly_df = df.copy()

    monthly_df["interview_month"] = (
        pd.to_datetime(monthly_df["interview_date"])
        .dt.to_period("M")
        .astype("string")
    )

    reports["monthly_interview_report.csv"] = (
        monthly_df.groupby("interview_month", dropna=False)
        .agg(
            interviews=("hhid", "count"),
            avg_monthly_elec_bill=("avg_monthly_elec_bill", "mean")
        )
        .reset_index()
        .round(2)
    )

    # 9. Remaining missing values report
    missing_report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(2)
    })

    reports["remaining_missing_values_report.csv"] = (
        missing_report[
            missing_report["missing_count"] > 0
        ]
        .sort_values("missing_count", ascending=False)
        .reset_index(drop=True)
    )

    log.step(
        f"[Member 5] Generated {len(reports)} reports"
    )

    return reports


def save_reports(reports, df):
    """Save reports, final dataset and pipeline log."""

    # Ensure output directories exist
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save all report CSV files
    for filename, report_df in reports.items():
        file_path = config.REPORTS_DIR / filename
        report_df.to_csv(file_path, index=False)
        log.step(f"[Member 5] Saved report: {file_path}")

    final_csv = config.OUTPUT_DIR / "analysis_ready_data.csv"
    df.to_csv(final_csv, index=False)
    log.step(f"[Member 5] Saved analysis-ready dataset: {final_csv}")

    # Save the analysis-ready dataset in compressed CSV format
    final_file = config.OUTPUT_DIR / "analysis_ready_data.csv.gz"

    df.to_csv(
        final_file,
        index=False,
        compression="gzip"
    )

    database_file = config.OUTPUT_DIR / "ceew_energy.db"
    export_to_sqlite(df, reports, database_file)
    log.step(f"[Member 5] Saved SQLite database: {database_file}")

    log.step(
        f"[Member 5] Saved analysis-ready dataset: {final_file}"
    )

    # Save pipeline execution log
    log_file = config.OUTPUT_DIR / "pipeline_log.txt"

    log_file.write_text(
        "\n".join(log.RUN_LOG) + "\n",
        encoding="utf-8"
    )

    print(f"[Member 5] Pipeline log saved: {log_file}")
    print("[Member 5] All reports and output files saved successfully.")


def export_to_sqlite(df, reports, database_file):
    """Export the clean household table and report tables to SQLite."""
    with sqlite3.connect(database_file) as connection:
        df.to_sql("households", connection, if_exists="replace", index=False)
        for filename, report in reports.items():
            table_name = filename.removesuffix(".csv")
            report.to_sql(table_name, connection, if_exists="replace", index=False)

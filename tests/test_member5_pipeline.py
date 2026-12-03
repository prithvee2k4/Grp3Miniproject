import pytest
import pandas as pd

from ceew_energy import pipeline
from ceew_energy.etl import config
from ceew_energy.etl import member5_reports_load as m5

if not m5.IMPLEMENTED:
    pytest.skip("Member 5 not merged yet", allow_module_level=True)


@pytest.fixture(scope="module")
def clean():
    return pipeline.transform(pipeline.extract())


def test_at_least_three_reports(clean):
    reports = m5.generate_reports(clean)
    assert len(reports) >= 3
    assert "state_wise_report.csv" in reports


def test_top10_has_ten_rows(clean):
    assert len(m5.generate_reports(clean)["top10_districts_by_elec_bill.csv"]) == 10


def test_full_pipeline_writes_files(clean):
    pipeline.run_etl_pipeline()
    assert (config.REPORTS_DIR / "state_wise_report.csv").exists()
    assert (config.OUTPUT_DIR / "pipeline_log.txt").exists()
    assert (config.OUTPUT_DIR / "ceew_energy.db").exists()


def test_weighted_mean_handles_missing_and_zero_weights():
    values = pd.Series([100.0, 200.0, None])
    weights = pd.Series([1.0, 3.0, 10.0])

    assert m5.weighted_mean(values, weights) == 175.0
    assert m5.weighted_mean(values, pd.Series([0.0, 0.0, 0.0])) is None

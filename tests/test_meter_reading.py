from datetime import date

import pytest

from ceew_energy.web.meter_reading import (
    calculate_meter_estimate,
    calculate_meter_usage,
    calculate_slab_energy_charge,
)


def test_meter_usage_calculates_projected_usage_without_a_flat_rate():
    usage = calculate_meter_usage(
        previous_reading_kwh=1500,
        current_reading_kwh=1625,
        previous_reading_date=date(2026, 1, 1),
        current_reading_date=date(2026, 1, 26),
    )

    assert usage.usage_kwh == 125
    assert usage.elapsed_days == 25
    assert usage.average_daily_kwh == 5
    assert usage.projected_30_day_kwh == 150


def test_slab_energy_charge_progressively_applies_each_block_rate():
    charge = calculate_slab_energy_charge(
        250,
        ((100, 3), (200, 5), (None, 8)),
    )

    assert charge == 1200


def test_slab_energy_charge_can_apply_one_rate_to_the_whole_block():
    charge = calculate_slab_energy_charge(
        250,
        ((100, 3), (200, 5), (None, 8)),
        progressive=False,
    )

    assert charge == 2000


def test_slab_energy_charge_rejects_missing_coverage():
    with pytest.raises(ValueError, match="do not cover"):
        calculate_slab_energy_charge(250, ((100, 3), (200, 5)))


def test_meter_estimate_calculates_period_usage_and_flat_rate_charge():
    estimate = calculate_meter_estimate(
        previous_reading_kwh=1500,
        current_reading_kwh=1625,
        previous_reading_date=date(2026, 1, 1),
        current_reading_date=date(2026, 1, 26),
        tariff_rupees_per_kwh=8.5,
    )

    assert estimate.usage_kwh == 125
    assert estimate.elapsed_days == 25
    assert estimate.energy_charge == 1062.5
    assert estimate.average_daily_kwh == 5
    assert estimate.projected_30_day_kwh == 150
    assert estimate.projected_30_day_energy_charge == 1275


def test_meter_estimate_rejects_non_increasing_dates():
    with pytest.raises(ValueError, match="date must be after"):
        calculate_meter_estimate(
            100,
            120,
            date(2026, 1, 1),
            date(2026, 1, 1),
            8,
        )


def test_meter_estimate_rejects_decreasing_reading():
    with pytest.raises(ValueError, match="cannot be lower"):
        calculate_meter_estimate(
            120,
            100,
            date(2026, 1, 1),
            date(2026, 1, 2),
            8,
        )


@pytest.mark.parametrize(
    ("previous", "current", "tariff", "message"),
    [
        (-1, 10, 8, "cannot be negative"),
        (1, 10, -8, "Tariff cannot be negative"),
        (1, float("nan"), 8, "finite number"),
    ],
)
def test_meter_estimate_rejects_invalid_numeric_inputs(
    previous, current, tariff, message
):
    with pytest.raises(ValueError, match=message):
        calculate_meter_estimate(
            previous,
            current,
            date(2026, 1, 1),
            date(2026, 1, 2),
            tariff,
        )

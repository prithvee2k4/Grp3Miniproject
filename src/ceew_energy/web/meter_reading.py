"""Calculations for user-entered electricity meter readings."""

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence


@dataclass(frozen=True)
class MeterUsage:
    usage_kwh: float
    elapsed_days: int
    average_daily_kwh: float
    projected_30_day_kwh: float


@dataclass(frozen=True)
class MeterEstimate(MeterUsage):
    energy_charge: float
    projected_30_day_energy_charge: float


def calculate_slab_energy_charge(
    consumption_kwh: float,
    slabs: Sequence[tuple[float | None, float]],
    *,
    progressive: bool = True,
) -> float:
    """Calculate energy charges for progressive or single-rate consumption slabs."""
    if not math.isfinite(consumption_kwh) or consumption_kwh < 0:
        raise ValueError("Consumption must be a finite, nonnegative number.")
    if not slabs:
        raise ValueError("At least one tariff slab is required.")

    previous_limit = 0.0
    for index, (upper_limit, rate) in enumerate(slabs):
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("Slab rates must be finite and nonnegative.")
        if upper_limit is None:
            if index != len(slabs) - 1:
                raise ValueError("Only the final tariff slab may be unbounded.")
        else:
            if not math.isfinite(upper_limit) or upper_limit <= previous_limit:
                raise ValueError("Tariff slab limits must be strictly increasing.")
            previous_limit = upper_limit

    if slabs[-1][0] is not None and consumption_kwh > slabs[-1][0]:
        raise ValueError("Tariff slabs do not cover the entered consumption.")

    if not progressive:
        for upper_limit, rate in slabs:
            if upper_limit is None or consumption_kwh <= upper_limit:
                return consumption_kwh * rate

    charge = 0.0
    previous_limit = 0.0
    for upper_limit, rate in slabs:
        if upper_limit is None:
            return charge + max(0.0, consumption_kwh - previous_limit) * rate
        slab_units = max(0.0, min(consumption_kwh, upper_limit) - previous_limit)
        charge += slab_units * rate
        previous_limit = upper_limit
        if consumption_kwh <= upper_limit:
            break
    return charge


def calculate_meter_usage(
    previous_reading_kwh: float,
    current_reading_kwh: float,
    previous_reading_date: date,
    current_reading_date: date,
) -> MeterUsage:
    """Calculate actual and 30-day projected usage from two readings."""
    values = {
        "Previous reading": previous_reading_kwh,
        "Current reading": current_reading_kwh,
    }
    for label, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")

    if previous_reading_kwh < 0 or current_reading_kwh < 0:
        raise ValueError("Meter readings cannot be negative.")

    elapsed_days = (current_reading_date - previous_reading_date).days
    if elapsed_days <= 0:
        raise ValueError("The current reading date must be after the previous date.")

    usage_kwh = current_reading_kwh - previous_reading_kwh
    if usage_kwh < 0:
        raise ValueError(
            "The current reading cannot be lower than the previous reading. "
            "Check the entries or account for a meter reset separately."
        )

    average_daily_kwh = usage_kwh / elapsed_days
    return MeterUsage(
        usage_kwh=usage_kwh,
        elapsed_days=elapsed_days,
        average_daily_kwh=average_daily_kwh,
        projected_30_day_kwh=average_daily_kwh * 30,
    )


def calculate_meter_estimate(
    previous_reading_kwh: float,
    current_reading_kwh: float,
    previous_reading_date: date,
    current_reading_date: date,
    tariff_rupees_per_kwh: float,
) -> MeterEstimate:
    """Calculate usage and a flat-rate energy charge from two meter readings."""
    if not math.isfinite(tariff_rupees_per_kwh):
        raise ValueError("Tariff must be a finite number.")
    if tariff_rupees_per_kwh < 0:
        raise ValueError("Tariff cannot be negative.")

    usage = calculate_meter_usage(
        previous_reading_kwh=previous_reading_kwh,
        current_reading_kwh=current_reading_kwh,
        previous_reading_date=previous_reading_date,
        current_reading_date=current_reading_date,
    )
    return MeterEstimate(
        usage_kwh=usage.usage_kwh,
        elapsed_days=usage.elapsed_days,
        energy_charge=usage.usage_kwh * tariff_rupees_per_kwh,
        average_daily_kwh=usage.average_daily_kwh,
        projected_30_day_kwh=usage.projected_30_day_kwh,
        projected_30_day_energy_charge=(
            usage.projected_30_day_kwh * tariff_rupees_per_kwh
        ),
    )

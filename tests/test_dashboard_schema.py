import math

import pytest

from ceew_energy.ml.dashboard_schema import nonnegative_bill_estimate


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (125.5, 125.5),
        (0.0, 0.0),
        (-49.45, 0.0),
    ],
)
def test_nonnegative_bill_estimate_floors_at_zero(value, expected):
    assert nonnegative_bill_estimate(value) == expected


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonnegative_bill_estimate_rejects_non_finite_predictions(value):
    with pytest.raises(ValueError, match="finite number"):
        nonnegative_bill_estimate(value)

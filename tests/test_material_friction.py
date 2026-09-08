"""Tests for material-range expansion used by the MuJoCo screen."""

from __future__ import annotations

import pytest

from sim2sim.material_friction import MaterialRange, pair_candidates


def test_requested_pmma_rubber_range_expands_to_expected_candidates() -> None:
    candidates = {
        row.name: row.coefficient
        for row in pair_candidates(
            MaterialRange("PMMA", 0.40, 0.50),
            MaterialRange("rubber", 0.80, 0.94),
        )
    }
    assert candidates == pytest.approx(
        {
            "multiply_low": 0.32,
            "multiply_mid": 0.3915,
            "multiply_high": 0.47,
            "average_low": 0.60,
            "average_mid": 0.66,
            "average_high": 0.72,
            "rubber_dominant_low": 0.80,
            "rubber_dominant_mid": 0.87,
            "rubber_dominant_high": 0.94,
        }
    )


def test_invalid_material_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid PMMA"):
        pair_candidates(
            MaterialRange("PMMA", 0.50, 0.40),
            MaterialRange("rubber", 0.80, 0.94),
        )

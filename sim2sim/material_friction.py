"""Auditable rubber/PMMA hand-cup friction screening helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialRange:
    """Inclusive low/high coefficient range supplied for one material."""

    name: str
    low: float
    high: float

    def validate(self) -> None:
        if not 0.0 < self.low <= self.high:
            raise ValueError(f"invalid {self.name} friction range")

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.low + self.high)


@dataclass(frozen=True)
class PairCandidate:
    """One explicit hand-cup coefficient and its combination assumption."""

    rule: str
    level: str
    coefficient: float
    pmma: float
    rubber: float

    @property
    def name(self) -> str:
        return f"{self.rule}_{self.level}"


def pair_candidates(
    pmma: MaterialRange, rubber: MaterialRange
) -> tuple[PairCandidate, ...]:
    """Expand two ranges into low/mid/high values under three assumptions.

    These are sensitivity-test assumptions, not a claim that two separately
    reported material coefficients determine a unique interface coefficient.
    """

    pmma.validate()
    rubber.validate()
    levels = (
        ("low", pmma.low, rubber.low),
        ("mid", pmma.midpoint, rubber.midpoint),
        ("high", pmma.high, rubber.high),
    )
    output: list[PairCandidate] = []
    for level, pmma_value, rubber_value in levels:
        output.extend(
            (
                PairCandidate(
                    "multiply",
                    level,
                    pmma_value * rubber_value,
                    pmma_value,
                    rubber_value,
                ),
                PairCandidate(
                    "average",
                    level,
                    0.5 * (pmma_value + rubber_value),
                    pmma_value,
                    rubber_value,
                ),
                PairCandidate(
                    "rubber_dominant",
                    level,
                    rubber_value,
                    pmma_value,
                    rubber_value,
                ),
            )
        )
    return tuple(output)


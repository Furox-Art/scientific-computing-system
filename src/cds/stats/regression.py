"""Simple linear regression via least squares."""

from __future__ import annotations

from dataclasses import dataclass

from cds.stats.descriptive import mean


@dataclass
class RegressionResult:
    """Fitted linear-regression parameters and goodness-of-fit."""

    slope: float
    intercept: float
    r_squared: float

    def predict(self, x: float) -> float:
        """Predict the response y for a given x using the fitted line."""
        return self.slope * x + self.intercept


def linear_regression(x: list[float], y: list[float]) -> RegressionResult:
    """Fit y = slope*x + intercept by ordinary least squares.

    Returns:
        RegressionResult with slope, intercept, and R^2.

    Raises:
        ValueError: if `x` and `y` have different lengths, fewer than 2 points,
            or all x values are identical (zero variance).
    """
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("need matching lists with at least 2 points")
    mx = mean(x)
    my = mean(y)

    dx = [xi - mx for xi in x]
    dy = [yi - my for yi in y]
    sx = max((abs(v) for v in dx), default=0.0)
    sy = max((abs(v) for v in dy), default=0.0)
    if sx == 0.0:
        raise ValueError("all x values are identical")
    num = sum((a / sx) * (b / sy) for a, b in zip(dx, dy)) if sy > 0 else 0.0
    den = sum((a / sx) ** 2 for a in dx)

    slope = (num / den) * (sy / sx) if sy > 0 else 0.0
    intercept = my - slope * mx

    # r-squared (scaled by sy: raw squares overflow at extreme scales)
    ss_res = (
        sum(((yi - (slope * xi + intercept)) / sy) ** 2 for xi, yi in zip(x, y)) if sy > 0 else 0.0
    )
    ss_tot = sum((v / sy) ** 2 for v in dy) if sy > 0 else 0.0
    r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return RegressionResult(slope=slope, intercept=intercept, r_squared=r_sq)

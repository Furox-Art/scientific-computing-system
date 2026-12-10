"""Simple CSV loader — no pandas dependency."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from cds.core._numeric import finite_number


@dataclass
class DataTable:
    """In-memory tabular data: a header row plus a list of string rows."""

    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        """Number of data rows (excluding the header)."""
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        """Number of columns (i.e. number of header entries)."""
        return len(self.headers)

    def column(self, name: str) -> list[str]:
        """Return all values in the column identified by `name`."""
        idx = self.headers.index(name)
        return [row[idx] for row in self.rows]

    def column_as_float(self, name: str) -> list[float]:
        """Return a column as floats; raises ValueError if a cell is non-numeric or non-finite."""
        return [finite_number(float(v), "column value") for v in self.column(name)]

    def head(self, n: int = 5) -> list[list[str]]:
        """Return the first `n` rows (default 5) for quick inspection."""
        return self.rows[:n]

    def describe(self) -> dict[str, dict[str, float]]:
        """Quick summary stats for numeric columns."""
        from cds.stats.descriptive import mean, median, stdev

        if any(len(row) != len(self.headers) for row in self.rows):
            raise ValueError("ragged table: row lengths do not match headers")

        result: dict[str, dict[str, float]] = {}
        for h in self.headers:
            try:
                vals = self.column_as_float(h)
                result[h] = {
                    "count": len(vals),
                    "mean": mean(vals),
                    "std": stdev(vals),
                    "min": min(vals),
                    "median": median(vals),
                    "max": max(vals),
                }
            except (ValueError, TypeError):
                # Non-numeric column — skip aggregation, keep prior result.
                pass
        return result


def load_csv(path: str | Path) -> DataTable:
    """Load a CSV file into a DataTable.

    The first row is treated as headers; remaining rows are stored as strings.
    Raises FileNotFoundError if `path` does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no such file: {p}")
    with open(p, newline="") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError(f"CSV file is empty (no header row): {p}") from None
        rows = list(reader)
    for line_number, row in enumerate(rows, start=2):
        if len(row) != len(headers):
            raise ValueError(
                f"ragged CSV row {line_number}: has {len(row)} fields, expected {len(headers)}"
            )
    return DataTable(headers=headers, rows=rows)

"""Bank holiday distance / proximity features.

Adds `days_to_next_bank_holiday`, `days_since_last_bank_holiday`, and two
weekday-adjacency flags (`is_friday_before_bank_holiday`,
`is_tuesday_after_bank_holiday`) that tend to move betting volume on their own.

The bank-holiday date set is injected into the constructor (rather than
fetched inside `transform`) so the transformer stays I/O-free and test-friendly.
Use `UKHolidaysClient.get_holidays_in_range(...)` to build the set at pipeline
construction time.
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd

from volume_forecast.features.base import BaseTransformer

# Sentinel used when no bank holiday exists on the appropriate side of the
# row's date within the input frame. Large enough that tree splits treat it
# as "far away" without blowing the scale.
_FAR_AWAY_DAYS = 365


def _next_bh(target: date, sorted_dates: list[date]) -> int:
    for d in sorted_dates:
        if d >= target:
            return (d - target).days
    return _FAR_AWAY_DAYS


def _since_bh(target: date, sorted_dates: list[date]) -> int:
    last = None
    for d in sorted_dates:
        if d <= target:
            last = d
        else:
            break
    return (target - last).days if last is not None else _FAR_AWAY_DAYS


class BankHolidayDistanceFeatures(BaseTransformer):
    """Proximity features derived from a pre-fetched bank-holiday set."""

    FEATURE_NAMES = [
        "days_to_next_bank_holiday",
        "days_since_last_bank_holiday",
        "is_friday_before_bank_holiday",
        "is_tuesday_after_bank_holiday",
    ]

    def __init__(
        self,
        bank_holidays: set[date] | None = None,
        date_column: str = "date",
    ) -> None:
        """Initialize.

        Args:
            bank_holidays: Pre-fetched set of UK bank-holiday dates. If None,
                the transformer emits the feature columns but populates them
                with the sentinel value — useful when holidays data is missing.
            date_column: Name of the date column.
        """
        super().__init__()
        self.bank_holidays: set[date] = set(bank_holidays or set())
        self.date_column = date_column
        self._feature_names: list[str] = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dates = pd.to_datetime(df[self.date_column]).dt.date
        sorted_bh = sorted(self.bank_holidays)

        days_to_next = dates.map(lambda d: _next_bh(d, sorted_bh)).astype(int)
        days_since_last = dates.map(
            lambda d: _since_bh(d, sorted_bh)
        ).astype(int)
        df["days_to_next_bank_holiday"] = days_to_next.values
        df["days_since_last_bank_holiday"] = days_since_last.values

        df["is_friday_before_bank_holiday"] = dates.map(
            lambda d: int(
                d.weekday() == 4 and (d + timedelta(days=3)) in self.bank_holidays
            )
        ).values
        df["is_tuesday_after_bank_holiday"] = dates.map(
            lambda d: int(
                d.weekday() == 1 and (d - timedelta(days=1)) in self.bank_holidays
            )
        ).values

        self._feature_names = list(self.FEATURE_NAMES)
        return df

    def get_feature_names(self) -> list[str]:
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        return {
            "bank_holidays_count": len(self.bank_holidays),
            "date_column": self.date_column,
        }

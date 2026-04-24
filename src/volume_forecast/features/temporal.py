"""Temporal feature engineering."""

import calendar
from datetime import date, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from volume_forecast.config.constants import (
    FOOTBALL_SEASON_MONTHS,
    SCHOOL_HOLIDAY_RANGES,
)
from volume_forecast.features.base import BaseTransformer

_LONDON = ZoneInfo("Europe/London")


def _in_school_holiday(d: date) -> bool:
    ranges = SCHOOL_HOLIDAY_RANGES.get(d.year)
    if not ranges:
        return False
    return any(start <= d <= end for start, end in ranges)


def _last_sunday_of_month(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    # weekday(): Monday=0, Sunday=6
    return d - timedelta(days=(d.weekday() - 6) % 7)


def _is_dst_transition_week(d: date) -> bool:
    """True when the ISO week contains the last Sunday of March or October."""
    this_iso = d.isocalendar()
    for month in (3, 10):
        t = _last_sunday_of_month(d.year, month)
        t_iso = t.isocalendar()
        if (this_iso[0], this_iso[1]) == (t_iso[0], t_iso[1]):
            return True
    return False


def _is_bst(d: date) -> bool:
    """True if a Europe/London local noon on `d` is in British Summer Time."""
    # Noon avoids the ambiguous hour around DST transitions.
    dt = pd.Timestamp(d.year, d.month, d.day, 12).tz_localize(_LONDON)
    return dt.utcoffset().total_seconds() != 0


class TemporalFeatures(BaseTransformer):
    """Extract temporal features from date column."""

    def __init__(
        self,
        date_column: str = "date",
        cyclical: bool = True,
        include_payday: bool = True,
        include_extras: bool = True,
    ) -> None:
        """Initialize temporal features transformer.

        Args:
            date_column: Name of date column.
            cyclical: Whether to add cyclical sin/cos features.
            include_payday: Whether to add payday proximity feature.
            include_extras: Whether to add extended temporal features
                (week_of_month, quarter, BST, school holidays, football season,
                 day-of-year cyclical).
        """
        super().__init__()
        self.date_column = date_column
        self.cyclical = cyclical
        self.include_payday = include_payday
        self.include_extras = include_extras
        self._feature_names: list[str] = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame by adding temporal features.

        Args:
            df: Input DataFrame with date column.

        Returns:
            DataFrame with added temporal features.
        """
        df = df.copy()
        dates = pd.to_datetime(df[self.date_column])

        # Basic temporal features
        df["day_of_week"] = dates.dt.dayofweek
        df["day_of_month"] = dates.dt.day
        df["month"] = dates.dt.month
        df["week_of_year"] = dates.dt.isocalendar().week.astype(int)
        df["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
        df["is_month_start"] = dates.dt.is_month_start.astype(int)
        df["is_month_end"] = dates.dt.is_month_end.astype(int)

        self._feature_names = [
            "day_of_week",
            "day_of_month",
            "month",
            "week_of_year",
            "is_weekend",
            "is_month_start",
            "is_month_end",
        ]

        # Payday proximity (15th and last day of month)
        if self.include_payday:
            days_to_15 = 15 - df["day_of_month"]
            days_to_end = dates.dt.daysinmonth - df["day_of_month"]
            df["days_to_payday"] = np.minimum(
                np.abs(days_to_15), np.abs(days_to_end)
            )
            self._feature_names.append("days_to_payday")

        # Cyclical features
        if self.cyclical:
            df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
            df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
            df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
            df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
            df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

            self._feature_names.extend([
                "day_of_week_sin",
                "day_of_week_cos",
                "month_sin",
                "month_cos",
                "week_sin",
                "week_cos",
            ])

        if self.include_extras:
            # Week-of-month (1..5): ceil(day_of_month / 7).
            df["week_of_month"] = ((df["day_of_month"] - 1) // 7 + 1).astype(int)
            df["quarter"] = dates.dt.quarter.astype(int)
            df["is_quarter_end"] = dates.dt.is_quarter_end.astype(int)
            df["is_year_end"] = dates.dt.is_year_end.astype(int)
            df["is_football_season_active"] = df["month"].isin(
                FOOTBALL_SEASON_MONTHS
            ).astype(int)
            # BST and DST transition week — uses `date` objects from the
            # underlying series so the Timestamp localisation is unambiguous.
            date_vals = dates.dt.date
            df["is_bst"] = date_vals.apply(_is_bst).astype(int)
            df["is_dst_transition_week"] = date_vals.apply(
                _is_dst_transition_week
            ).astype(int)
            df["is_school_holiday"] = date_vals.apply(
                _in_school_holiday
            ).astype(int)
            # Day-of-year cyclical
            day_of_year = dates.dt.dayofyear
            df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
            df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

            self._feature_names.extend([
                "week_of_month",
                "quarter",
                "is_quarter_end",
                "is_year_end",
                "is_football_season_active",
                "is_bst",
                "is_dst_transition_week",
                "is_school_holiday",
                "day_of_year_sin",
                "day_of_year_cos",
            ])

        return df

    def get_feature_names(self) -> list[str]:
        """Get names of features created."""
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        """Get transformer parameters."""
        return {
            "date_column": self.date_column,
            "cyclical": self.cyclical,
            "include_payday": self.include_payday,
            "include_extras": self.include_extras,
        }

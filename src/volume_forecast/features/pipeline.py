"""Feature engineering pipeline."""

from datetime import date
from pathlib import Path
from typing import Any, Self

import pandas as pd

from volume_forecast.config.constants import (
    LAG_DAYS,
    ROLLING_EWMA_HALFLIVES,
    ROLLING_STATS,
    ROLLING_WINDOWS,
    SAME_DOW_ROLLING_LOOKBACK,
)
from volume_forecast.features.bank_holiday_distance import (
    BankHolidayDistanceFeatures,
)
from volume_forecast.features.base import BaseTransformer
from volume_forecast.features.events import EventFeatures
from volume_forecast.features.interactions import InteractionFeatures
from volume_forecast.features.lags import LagFeatures
from volume_forecast.features.named_events import NamedEventFeatures
from volume_forecast.features.rolling import RollingFeatures
from volume_forecast.features.temporal import TemporalFeatures
from volume_forecast.features.weather import WeatherFeatures


def _fetch_bank_holidays(
    cache_dir: Path | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> set[date]:
    """Best-effort fetch of UK bank-holiday dates; returns empty on failure."""
    try:
        from volume_forecast.external_data.holidays import UKHolidaysClient

        client = UKHolidaysClient(cache_dir=cache_dir)
        holidays = client.get_holidays_in_range(start.date(), end.date())
        return {h["date"] for h in holidays}
    except Exception:
        return set()


class FeaturePipeline(BaseTransformer):
    """Pipeline combining all feature transformers.

    Transformer order:
        Temporal -> BankHolidayDistance -> Events -> NamedEvents -> Lags
        -> Rolling -> Weather -> Interactions

    Interactions run last so they can reference any already-engineered column.
    """

    def __init__(
        self,
        date_column: str = "date",
        target_columns: list[str] | None = None,
        lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        rolling_stats: list[str] | None = None,
        rolling_ewma_halflives: list[int] | None = None,
        same_dow_lookback: int = SAME_DOW_ROLLING_LOOKBACK,
        cyclical: bool = True,
        include_events: bool = False,
        include_football: bool = True,
        include_weather: bool = False,
        include_named_events: bool = False,
        include_interactions: bool = False,
        include_bank_holiday_distance: bool = False,
        include_temporal_extras: bool = True,
        events_cache_dir: Path | None = None,
    ) -> None:
        """Initialize the feature pipeline.

        Args:
            date_column: Name of date column.
            target_columns: Columns to create lag/rolling features for.
            lags: Lag periods to create (defaults to `constants.LAG_DAYS`).
            rolling_windows: Rolling window sizes.
            rolling_stats: Rolling statistics to compute.
            rolling_ewma_halflives: Half-lives for EWMA features.
            same_dow_lookback: Same-weekday rolling lookback (0 to disable).
            cyclical: Whether to add cyclical temporal features.
            include_events: Whether to add generic event-type flags.
            include_football: Whether to include football API matches.
            include_weather: Whether to add weather features.
            include_named_events: Whether to add headline-event flags + decay.
            include_interactions: Whether to add crossed features.
            include_bank_holiday_distance: Whether to add days-to/from bank
                holiday features.
            include_temporal_extras: Whether to add week_of_month, BST,
                school-holiday etc.
            events_cache_dir: Cache directory for external API responses.
        """
        super().__init__()
        self.date_column = date_column
        self.target_columns = target_columns or ["daily_logins", "daily_deposits"]
        self.lags = lags or list(LAG_DAYS)
        self.rolling_windows = rolling_windows or list(ROLLING_WINDOWS)
        self.rolling_stats = rolling_stats or list(ROLLING_STATS)
        self.rolling_ewma_halflives = (
            rolling_ewma_halflives
            if rolling_ewma_halflives is not None
            else list(ROLLING_EWMA_HALFLIVES)
        )
        self.same_dow_lookback = same_dow_lookback
        self.cyclical = cyclical
        self.include_events = include_events
        self.include_football = include_football
        self.include_weather = include_weather
        self.include_named_events = include_named_events
        self.include_interactions = include_interactions
        self.include_bank_holiday_distance = include_bank_holiday_distance
        self.include_temporal_extras = include_temporal_extras
        self.events_cache_dir = events_cache_dir

        # Initialize transformers
        self._temporal = TemporalFeatures(
            date_column=date_column,
            cyclical=cyclical,
            include_extras=include_temporal_extras,
        )
        self._lags = LagFeatures(
            columns=self.target_columns,
            lags=self.lags,
            date_column=date_column,
        )
        self._rolling = RollingFeatures(
            columns=self.target_columns,
            windows=self.rolling_windows,
            stats=self.rolling_stats,
            ewma_halflives=self.rolling_ewma_halflives,
            same_dow_lookback=self.same_dow_lookback,
            date_column=date_column,
        )
        self._events: EventFeatures | None = None
        if include_events:
            self._events = EventFeatures(
                date_column=date_column,
                include_football=include_football,
                cache_dir=events_cache_dir,
            )
        self._named_events: NamedEventFeatures | None = None
        if include_named_events:
            self._named_events = NamedEventFeatures(
                date_column=date_column,
                include_football=include_football,
                cache_dir=events_cache_dir,
            )
        self._weather: WeatherFeatures | None = None
        if include_weather:
            self._weather = WeatherFeatures(
                date_column=date_column,
                cache_dir=events_cache_dir,
            )
        self._bh_distance: BankHolidayDistanceFeatures | None = None
        # Transformer is instantiated lazily in `transform` so we can fetch
        # the relevant date range once we know the input frame.
        self._interactions: InteractionFeatures | None = None
        if include_interactions:
            self._interactions = InteractionFeatures(date_column=date_column)
        self._all_feature_names: list[str] = []

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> Self:
        self._temporal.fit(df)
        self._lags.fit(df)
        self._rolling.fit(df)
        if self._events is not None:
            self._events.fit(df)
        if self._named_events is not None:
            self._named_events.fit(df)
        if self._weather is not None:
            self._weather.fit(df)
        if self._interactions is not None:
            self._interactions.fit(df)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df = self._temporal.transform(df)

        if self.include_bank_holiday_distance:
            dates = pd.to_datetime(df[self.date_column])
            bh_set = _fetch_bank_holidays(
                self.events_cache_dir, dates.min(), dates.max()
            )
            self._bh_distance = BankHolidayDistanceFeatures(
                bank_holidays=bh_set, date_column=self.date_column,
            )
            df = self._bh_distance.transform(df)

        if self._events is not None:
            df = self._events.transform(df)
        if self._named_events is not None:
            df = self._named_events.transform(df)

        df = self._lags.transform(df)
        df = self._rolling.transform(df)

        if self._weather is not None:
            df = self._weather.transform(df)

        if self._interactions is not None:
            df = self._interactions.transform(df)

        # Collect feature names
        self._all_feature_names = list(self._temporal.get_feature_names())
        if self._bh_distance is not None:
            self._all_feature_names.extend(self._bh_distance.get_feature_names())
        if self._events is not None:
            self._all_feature_names.extend(self._events.get_feature_names())
        if self._named_events is not None:
            self._all_feature_names.extend(self._named_events.get_feature_names())
        self._all_feature_names.extend(self._lags.get_feature_names())
        self._all_feature_names.extend(self._rolling.get_feature_names())
        if self._weather is not None:
            self._all_feature_names.extend(self._weather.get_feature_names())
        if self._interactions is not None:
            self._all_feature_names.extend(self._interactions.get_feature_names())

        return df

    def get_feature_names(self) -> list[str]:
        return self._all_feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        return {
            "date_column": self.date_column,
            "target_columns": self.target_columns,
            "lags": self.lags,
            "rolling_windows": self.rolling_windows,
            "rolling_stats": self.rolling_stats,
            "rolling_ewma_halflives": self.rolling_ewma_halflives,
            "same_dow_lookback": self.same_dow_lookback,
            "cyclical": self.cyclical,
            "include_events": self.include_events,
            "include_football": self.include_football,
            "include_weather": self.include_weather,
            "include_named_events": self.include_named_events,
            "include_interactions": self.include_interactions,
            "include_bank_holiday_distance": self.include_bank_holiday_distance,
            "include_temporal_extras": self.include_temporal_extras,
            "events_cache_dir": self.events_cache_dir,
        }

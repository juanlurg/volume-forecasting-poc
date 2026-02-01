"""Weather-based features."""

import math
from datetime import date
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

from volume_forecast.config.constants import (
    COLD_TEMPERATURE_C,
    HOT_TEMPERATURE_C,
    RAINFALL_THRESHOLD_MM,
    UK_AVG_DAILY_RAINFALL_MM,
    UK_SUMMER_TEMP_C,
    UK_WINTER_TEMP_C,
)
from volume_forecast.features.base import BaseTransformer


class WeatherFeatures(BaseTransformer):
    """Transformer that adds weather-based features.

    When real weather data columns (temperature, rainfall_mm) are present
    in the DataFrame, uses those directly. Otherwise generates synthetic
    UK-realistic weather patterns.
    """

    def __init__(
        self,
        date_column: str = "date",
        cache_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.date_column = date_column
        self.cache_dir = cache_dir or Path("data/external")
        self._feature_names: list[str] = []

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> Self:
        self._is_fitted = True
        return self

    def _generate_synthetic_weather(self, dates: pd.Series) -> pd.DataFrame:
        """Generate realistic UK weather patterns for given dates."""
        rng = np.random.default_rng(42)
        n = len(dates)

        # Day of year for seasonal curve
        doy = dates.dt.dayofyear.values

        # Temperature: sinusoidal seasonal curve + noise
        # Peak around day 200 (mid-July), trough around day 15 (mid-Jan)
        temp_mean = (UK_WINTER_TEMP_C + UK_SUMMER_TEMP_C) / 2
        temp_amplitude = (UK_SUMMER_TEMP_C - UK_WINTER_TEMP_C) / 2
        temperature = (
            temp_mean
            + temp_amplitude * np.sin(2 * math.pi * (doy - 100) / 365)
            + rng.normal(0, 2.5, n)
        )

        # Rainfall: higher in winter, random dry/wet spells
        # Base rate varies seasonally (higher in winter)
        seasonal_rain = (
            UK_AVG_DAILY_RAINFALL_MM
            + 1.5 * np.cos(2 * math.pi * (doy - 15) / 365)
        )
        # Exponential distribution for rainfall amounts on wet days
        rain_chance = rng.random(n)
        is_wet = rain_chance < 0.45  # ~45% of days have rain in UK
        rainfall_mm = np.where(
            is_wet,
            rng.exponential(seasonal_rain, n),
            0.0,
        )
        rainfall_mm = np.round(rainfall_mm, 1)

        return pd.DataFrame({
            "temperature": np.round(temperature, 1),
            "rainfall_mm": rainfall_mm,
        })

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dates = pd.to_datetime(df[self.date_column])

        # Use existing columns or generate synthetic
        if "temperature" not in df.columns or "rainfall_mm" not in df.columns:
            synthetic = self._generate_synthetic_weather(dates)
            if "temperature" not in df.columns:
                df["temperature"] = synthetic["temperature"].values
            if "rainfall_mm" not in df.columns:
                df["rainfall_mm"] = synthetic["rainfall_mm"].values

        # Derived binary features
        df["is_rainy_day"] = (df["rainfall_mm"] > RAINFALL_THRESHOLD_MM).astype(int)
        df["is_cold_day"] = (df["temperature"] < COLD_TEMPERATURE_C).astype(int)
        df["is_hot_day"] = (df["temperature"] > HOT_TEMPERATURE_C).astype(int)

        self._feature_names = [
            "temperature",
            "rainfall_mm",
            "is_rainy_day",
            "is_cold_day",
            "is_hot_day",
        ]

        return df

    def get_feature_names(self) -> list[str]:
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        return {
            "date_column": self.date_column,
        }

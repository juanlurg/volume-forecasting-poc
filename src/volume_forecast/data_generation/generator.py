"""Main volume data generator."""

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.config.constants import (
    BASE_DAILY_ACTIVE_USERS,
    BASE_DAILY_AD_SPEND_GBP,
    BASE_DAILY_DEPOSITS,
    BASE_DAILY_DEPOSIT_VOLUME_GBP,
    BASE_DAILY_LOGINS,
    BASE_DAILY_PROMO_CREDITS,
    BASE_DAILY_REGISTRATIONS,
    COL_ACTIVE_USERS,
    COL_AD_SPEND,
    COL_DATE,
    COL_DEPOSIT_VOLUME,
    COL_DEPOSITS,
    COL_LOGINS,
    COL_PROMO_CREDITS,
    COL_REGISTRATIONS,
    DAY_OF_WEEK_MULTIPLIERS,
    EVENT_VOLUME_MULTIPLIERS,
    MONTHLY_MULTIPLIERS,
    UK_AVG_DAILY_RAINFALL_MM,
    UK_SUMMER_TEMP_C,
    UK_WINTER_TEMP_C,
)
from volume_forecast.data_generation.base import BaseGenerator
from volume_forecast.external_data.aggregator import EventAggregator


class VolumeGenerator(BaseGenerator):
    """Generator for synthetic login and deposit volumes."""

    def __init__(
        self,
        seed: int = 42,
        base_logins: int = BASE_DAILY_LOGINS,
        base_deposits: int = BASE_DAILY_DEPOSITS,
        base_deposit_volume: int = BASE_DAILY_DEPOSIT_VOLUME_GBP,
        noise_level: float = 0.1,
    ) -> None:
        """Initialize the volume generator.

        Args:
            seed: Random seed.
            base_logins: Base daily login count.
            base_deposits: Base daily deposit count.
            base_deposit_volume: Base daily deposit volume in GBP.
            noise_level: Noise level as fraction of base values.
        """
        super().__init__(seed=seed)
        self.base_logins = base_logins
        self.base_deposits = base_deposits
        self.base_deposit_volume = base_deposit_volume
        self.noise_level = noise_level
        self._event_aggregator: EventAggregator | None = None

    @property
    def event_aggregator(self) -> EventAggregator:
        """Lazy-loaded event aggregator."""
        if self._event_aggregator is None:
            self._event_aggregator = EventAggregator()
        return self._event_aggregator

    def _get_day_multiplier(self, d: date) -> float:
        """Get day-of-week volume multiplier."""
        return DAY_OF_WEEK_MULTIPLIERS.get(d.weekday(), 1.0)

    def _get_month_multiplier(self, d: date) -> float:
        """Get monthly seasonality multiplier."""
        return MONTHLY_MULTIPLIERS.get(d.month, 1.0)

    def _get_event_multiplier(self, d: date, events_cache: dict) -> float:
        """Get event-based volume multiplier."""
        if d not in events_cache:
            return 1.0

        max_multiplier = 1.0
        for event in events_cache[d]:
            importance = event.get("importance", "low")
            multiplier = EVENT_VOLUME_MULTIPLIERS.get(importance, 1.0)
            max_multiplier = max(max_multiplier, multiplier)
        return max_multiplier

    def _build_events_cache(
        self, start_date: date, end_date: date
    ) -> dict[date, list[dict]]:
        """Pre-fetch and cache events for date range."""
        cache: dict[date, list[dict]] = {}
        try:
            events = self.event_aggregator.get_events(
                start_date, end_date, include_football=False
            )
            for event in events:
                event_date = event["date"]
                if event_date not in cache:
                    cache[event_date] = []
                cache[event_date].append(event)
        except Exception:
            pass  # Return empty cache on failure
        return cache

    def _generate_weather(self, dates: list[date], n_days: int) -> tuple[np.ndarray, np.ndarray]:
        """Generate synthetic UK weather data.

        Returns:
            Tuple of (temperature, rainfall_mm) arrays.
        """
        doy = np.array([d.timetuple().tm_yday for d in dates])
        temp_mean = (UK_WINTER_TEMP_C + UK_SUMMER_TEMP_C) / 2
        temp_amplitude = (UK_SUMMER_TEMP_C - UK_WINTER_TEMP_C) / 2
        temperature = (
            temp_mean
            + temp_amplitude * np.sin(2 * np.pi * (doy - 100) / 365)
            + self.rng.normal(0, 2.5, n_days)
        )

        seasonal_rain = (
            UK_AVG_DAILY_RAINFALL_MM
            + 1.5 * np.cos(2 * np.pi * (doy - 15) / 365)
        )
        is_wet = self.rng.random(n_days) < 0.45
        rainfall_mm = np.where(
            is_wet,
            self.rng.exponential(seasonal_rain),
            0.0,
        )
        return np.round(temperature, 1), np.round(rainfall_mm, 1)

    def _generate_ad_spend(
        self, n_days: int, day_multipliers: np.ndarray, event_multipliers: np.ndarray
    ) -> np.ndarray:
        """Generate daily ad spend with campaign spikes."""
        base = BASE_DAILY_AD_SPEND_GBP * day_multipliers
        # Random campaign spikes: 2-3x bursts lasting 3-7 days
        campaigns = np.ones(n_days)
        i = 0
        while i < n_days:
            if self.rng.random() < 0.03:  # ~3% chance of campaign start
                duration = self.rng.integers(3, 8)
                intensity = self.rng.uniform(2.0, 3.0)
                end = min(i + duration, n_days)
                campaigns[i:end] = intensity
                i = end
            else:
                i += 1
        ad_spend = base * campaigns * (0.8 + 0.4 * (event_multipliers - 1) + 1) / 1
        # Simpler: events boost ad spend
        ad_spend = base * campaigns + BASE_DAILY_AD_SPEND_GBP * 0.3 * (event_multipliers - 1)
        ad_spend += self.rng.normal(0, 300, n_days)
        return np.maximum(ad_spend, 500).astype(int)

    def _generate_promo_credits(
        self, n_days: int, logins: np.ndarray
    ) -> np.ndarray:
        """Generate daily promo credits: steady + reactive spikes on low-volume days."""
        base = np.full(n_days, BASE_DAILY_PROMO_CREDITS, dtype=float)
        # Reactive: boost promos when logins are below average
        login_ratio = logins / self.base_logins
        reactive = np.where(login_ratio < 0.9, 1.3, 1.0)
        # Planned campaign bursts
        campaigns = np.ones(n_days)
        i = 0
        while i < n_days:
            if self.rng.random() < 0.02:
                duration = self.rng.integers(2, 6)
                end = min(i + duration, n_days)
                campaigns[i:end] = self.rng.uniform(1.5, 2.5)
                i = end
            else:
                i += 1
        promo = base * reactive * campaigns + self.rng.normal(0, 100, n_days)
        return np.maximum(promo, 50).astype(int)

    def generate(
        self,
        start_date: date,
        end_date: date,
        include_events: bool = True,
    ) -> pd.DataFrame:
        """Generate synthetic volume data.

        Args:
            start_date: Start date for generation.
            end_date: End date for generation.
            include_events: Whether to include event effects.

        Returns:
            DataFrame with daily volumes.
        """
        dates = self.generate_date_range(start_date, end_date)
        n_days = len(dates)

        # Pre-cache events
        events_cache = {}
        if include_events:
            events_cache = self._build_events_cache(start_date, end_date)

        # Calculate multipliers for each day
        day_multipliers = np.array([self._get_day_multiplier(d) for d in dates])
        month_multipliers = np.array([self._get_month_multiplier(d) for d in dates])
        event_multipliers = np.array([
            self._get_event_multiplier(d, events_cache) for d in dates
        ])

        # Generate weather
        temperature, rainfall_mm = self._generate_weather(dates, n_days)

        # Weather multipliers on volume
        weather_mult = np.ones(n_days)
        weather_mult = np.where(rainfall_mm > 2.0, weather_mult * 1.05, weather_mult)
        weather_mult = np.where(
            (temperature > 25.0) & (np.array([d.month for d in dates]) >= 6),
            weather_mult * 0.95,
            weather_mult,
        )

        # Combined multiplier
        combined = day_multipliers * month_multipliers * event_multipliers * weather_mult

        # Generate base volumes with combined multipliers
        logins = self.base_logins * combined
        deposits = self.base_deposits * combined
        deposit_volume = self.base_deposit_volume * combined

        # Add correlated noise
        noise_logins = self.rng.normal(0, self.noise_level * self.base_logins, n_days)
        noise_deposits = self.rng.normal(0, self.noise_level * self.base_deposits, n_days)
        noise_volume = self.rng.normal(
            0, self.noise_level * self.base_deposit_volume, n_days
        )

        logins = np.maximum(logins + noise_logins, 100)  # Minimum floor
        deposits = np.maximum(deposits + noise_deposits, 10)
        deposit_volume = np.maximum(deposit_volume + noise_volume, 1000)

        # Apply login-deposit correlation (~70% correlation)
        deposit_adjustment = 0.7 * (logins / self.base_logins - 1)
        deposits = deposits * (1 + deposit_adjustment * 0.3)

        # Generate ad spend
        ad_spend = self._generate_ad_spend(n_days, day_multipliers, event_multipliers)

        # Generate registrations: correlated with ad spend (r~0.5) + seasonal
        reg_base = BASE_DAILY_REGISTRATIONS * combined / (day_multipliers * month_multipliers * event_multipliers * weather_mult) * month_multipliers * day_multipliers
        ad_effect = 0.5 * (ad_spend / BASE_DAILY_AD_SPEND_GBP - 1)
        # Lag ad spend effect by 1 day
        ad_effect_lagged = np.roll(ad_effect, 1)
        ad_effect_lagged[0] = 0
        registrations = reg_base * (1 + 0.3 * ad_effect_lagged)
        registrations += self.rng.normal(0, 50, n_days)
        registrations = np.maximum(registrations, 20).astype(int)

        # Generate promo credits
        promo_credits = self._generate_promo_credits(n_days, logins)

        # Promo credits affect next-day deposits
        promo_effect = np.roll(promo_credits / BASE_DAILY_PROMO_CREDITS - 1, 1)
        promo_effect[0] = 0
        deposits = deposits * (1 + 0.1 * promo_effect)

        # Ad spend affects next-day logins with lag
        ad_login_effect = np.roll(ad_spend / BASE_DAILY_AD_SPEND_GBP - 1, 1)
        ad_login_effect[0] = 0
        logins = logins * (1 + 0.05 * ad_login_effect)

        # Generate active users: highly correlated with logins (r~0.9)
        active_users = (
            BASE_DAILY_ACTIVE_USERS
            * (logins / self.base_logins) * 0.9
            + BASE_DAILY_ACTIVE_USERS * 0.1
            + self.rng.normal(0, 1000, n_days)
        )
        active_users = np.maximum(active_users, 1000).astype(int)

        # Create DataFrame
        df = pd.DataFrame({
            COL_DATE: dates,
            COL_LOGINS: logins.astype(int),
            COL_DEPOSITS: deposits.astype(int),
            COL_DEPOSIT_VOLUME: deposit_volume.astype(int),
            COL_AD_SPEND: ad_spend,
            COL_PROMO_CREDITS: promo_credits,
            COL_REGISTRATIONS: registrations,
            COL_ACTIVE_USERS: active_users,
            "temperature": temperature,
            "rainfall_mm": rainfall_mm,
        })

        return df

    def save(
        self,
        df: pd.DataFrame,
        output_path: Path,
        include_metadata: bool = True,
    ) -> None:
        """Save generated data to CSV with optional metadata.

        Args:
            df: DataFrame to save.
            output_path: Output file path.
            include_metadata: Whether to save metadata JSON.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save CSV
        df.to_csv(output_path, index=False)

        # Save metadata
        if include_metadata:
            import json

            metadata = self.get_metadata()
            metadata.update({
                "start_date": df[COL_DATE].min().isoformat()
                if hasattr(df[COL_DATE].min(), "isoformat")
                else str(df[COL_DATE].min()),
                "end_date": df[COL_DATE].max().isoformat()
                if hasattr(df[COL_DATE].max(), "isoformat")
                else str(df[COL_DATE].max()),
                "n_rows": len(df),
                "base_logins": self.base_logins,
                "base_deposits": self.base_deposits,
                "noise_level": self.noise_level,
            })
            metadata_path = output_path.with_suffix(".meta.json")
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2, default=str)

    def get_metadata(self) -> dict[str, Any]:
        """Get generator metadata."""
        metadata = super().get_metadata()
        metadata.update({
            "base_logins": self.base_logins,
            "base_deposits": self.base_deposits,
            "base_deposit_volume": self.base_deposit_volume,
            "noise_level": self.noise_level,
        })
        return metadata

"""Interaction / crossed features.

Runs LAST in the pipeline so it can reference any already-engineered column
(temporal, events, lags, weather). Silently skips individual interactions
whose source columns are missing — keeps the pipeline robust when callers
disable upstream transformers.
"""

from typing import Any

import pandas as pd

from volume_forecast.features.base import BaseTransformer


class InteractionFeatures(BaseTransformer):
    """Adds hand-crafted interactions between already-engineered columns."""

    def __init__(self, date_column: str = "date") -> None:
        super().__init__()
        self.date_column = date_column
        self._feature_names: list[str] = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        emitted: list[str] = []

        def _emit(name: str, series: pd.Series) -> None:
            df[name] = series
            emitted.append(name)

        has = lambda *cols: all(c in df.columns for c in cols)  # noqa: E731

        if has("event_importance", "day_of_week"):
            _emit(
                "is_major_event_x_saturday",
                ((df["event_importance"] >= 3) & (df["day_of_week"] == 5)).astype(int),
            )
        if has("is_football_match", "is_weekend"):
            _emit(
                "is_football_x_weekend",
                (df["is_football_match"] & df["is_weekend"]).astype(int),
            )
        if has("is_bank_holiday", "day_of_week"):
            _emit(
                "is_bank_holiday_x_friday",
                (df["is_bank_holiday"] & (df["day_of_week"] == 4)).astype(int),
            )
        if has("event_importance", "is_weekend"):
            _emit(
                "event_importance_x_is_weekend",
                df["event_importance"] * df["is_weekend"],
            )
        if has("event_importance", "day_of_week_sin"):
            _emit(
                "event_importance_x_dow_sin",
                df["event_importance"] * df["day_of_week_sin"],
            )
        if has("is_rainy_day", "is_weekend"):
            _emit(
                "rainy_weekend",
                (df["is_rainy_day"].astype(int) & df["is_weekend"]).astype(int),
            )
        if has("daily_ad_spend_lag_1", "event_importance"):
            _emit(
                "ad_spend_lag_1_x_is_event_day",
                df["daily_ad_spend_lag_1"] * (df["event_importance"] > 0).astype(int),
            )
        if has("daily_promo_credits_lag_1", "is_weekend"):
            _emit(
                "promo_credits_lag_1_x_is_weekend",
                df["daily_promo_credits_lag_1"] * df["is_weekend"],
            )
        if has("days_to_payday", "is_weekend"):
            _emit(
                "is_payday_x_weekend",
                ((df["days_to_payday"] == 0) & (df["is_weekend"] == 1)).astype(int),
            )
        if has("is_grand_national", "is_weekend"):
            _emit(
                "grand_national_x_weekend",
                (df["is_grand_national"] & df["is_weekend"]).astype(int),
            )
        if has("is_cheltenham_day", "is_bst"):
            # Cheltenham is always in March — pre-BST. Kept for completeness.
            _emit(
                "cheltenham_x_bst",
                (df["is_cheltenham_day"] & df["is_bst"]).astype(int),
            )

        self._feature_names = emitted
        return df

    def get_feature_names(self) -> list[str]:
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        return {"date_column": self.date_column}

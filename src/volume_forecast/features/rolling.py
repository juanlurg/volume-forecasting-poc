"""Rolling window feature engineering.

All rolling/EWMA computations are performed on a series shifted by one day so
the current row's value is never included in its own rolling statistic. This
prevents target leakage when the rolling columns are used as features for the
same row.
"""

from typing import Any

import numpy as np
import pandas as pd

from volume_forecast.features.base import BaseTransformer

# Small epsilon used in coefficient-of-variation to avoid divide-by-zero.
_CV_EPSILON = 1e-6


def _rolling_slope(window: np.ndarray) -> float:
    """OLS slope of values against 0..n-1 — used via rolling.apply."""
    n = window.size
    if n < 2:
        return np.nan
    x = np.arange(n, dtype=float)
    # Avoid polyfit overhead for the hot path.
    x_mean = x.mean()
    y_mean = window.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (window - y_mean)).sum() / denom)


class RollingFeatures(BaseTransformer):
    """Create rolling window statistics features (leakage-safe)."""

    SUPPORTED_STATS = {"mean", "std", "median", "min", "max", "sum", "cv", "slope"}

    def __init__(
        self,
        columns: list[str],
        windows: list[int] | None = None,
        stats: list[str] | None = None,
        ewma_halflives: list[int] | None = None,
        same_dow_lookback: int | None = None,
        date_column: str = "date",
    ) -> None:
        """Initialize rolling features transformer.

        Args:
            columns: Columns to create rolling features for.
            windows: Window sizes (default: [7, 14, 30]).
            stats: Statistics to compute (default: ["mean", "std"]).
                   Supported: mean, std, median, min, max, sum, cv, slope.
            ewma_halflives: Half-lives (days) for EWMA features. None or []
                            disables EWMA columns.
            same_dow_lookback: Number of prior same-weekday observations to
                               average (e.g. 4 = mean of last 4 Saturdays).
                               None/0 disables same-DoW features.
            date_column: Name of the date column (required for same-DoW).
        """
        super().__init__()
        self.columns = columns
        self.windows = windows or [7, 14, 30]
        self.stats = stats or ["mean", "std"]
        self.ewma_halflives = ewma_halflives or []
        self.same_dow_lookback = same_dow_lookback or 0
        self.date_column = date_column
        self._feature_names: list[str] = []

        unknown = set(self.stats) - self.SUPPORTED_STATS
        if unknown:
            raise ValueError(
                f"Unsupported rolling stats: {sorted(unknown)}. "
                f"Supported: {sorted(self.SUPPORTED_STATS)}"
            )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame by adding rolling features.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with added rolling features.
        """
        df = df.copy()
        self._feature_names = []

        for col in self.columns:
            if col not in df.columns:
                continue

            # Shift by 1 BEFORE rolling so the current row never sees itself.
            shifted = df[col].shift(1)

            for window in self.windows:
                min_periods = max(2, window // 2)
                rolling = shifted.rolling(window=window, min_periods=min_periods)

                for stat in self.stats:
                    feature_name = f"{col}_rolling_{stat}_{window}"

                    if stat == "mean":
                        df[feature_name] = rolling.mean()
                    elif stat == "std":
                        df[feature_name] = rolling.std()
                    elif stat == "median":
                        df[feature_name] = rolling.median()
                    elif stat == "min":
                        df[feature_name] = rolling.min()
                    elif stat == "max":
                        df[feature_name] = rolling.max()
                    elif stat == "sum":
                        df[feature_name] = rolling.sum()
                    elif stat == "cv":
                        mean = rolling.mean()
                        df[feature_name] = rolling.std() / (mean.abs() + _CV_EPSILON)
                    elif stat == "slope":
                        df[feature_name] = rolling.apply(_rolling_slope, raw=True)

                    self._feature_names.append(feature_name)

            for halflife in self.ewma_halflives:
                feature_name = f"{col}_ewma_hl{halflife}"
                df[feature_name] = shifted.ewm(
                    halflife=halflife, min_periods=halflife
                ).mean()
                self._feature_names.append(feature_name)

            if self.same_dow_lookback and self.date_column in df.columns:
                dow = pd.to_datetime(df[self.date_column]).dt.dayofweek
                # Group the RAW series by weekday, then within each group
                # shift(1) to exclude today's value and roll over the previous
                # N same-weekday observations. Shifting within the group is
                # what makes the stat leakage-safe here.
                grouped = df[col].groupby(dow)
                same_dow_mean = grouped.transform(
                    lambda s: s.shift(1).rolling(
                        self.same_dow_lookback, min_periods=2
                    ).mean()
                )
                same_dow_std = grouped.transform(
                    lambda s: s.shift(1).rolling(
                        self.same_dow_lookback, min_periods=2
                    ).std()
                )
                mean_name = f"{col}_same_dow_mean_last_{self.same_dow_lookback}"
                std_name = f"{col}_same_dow_std_last_{self.same_dow_lookback}"
                df[mean_name] = same_dow_mean
                df[std_name] = same_dow_std
                self._feature_names.extend([mean_name, std_name])

        return df

    def get_feature_names(self) -> list[str]:
        """Get names of features created."""
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        """Get transformer parameters."""
        return {
            "columns": self.columns,
            "windows": self.windows,
            "stats": self.stats,
            "ewma_halflives": self.ewma_halflives,
            "same_dow_lookback": self.same_dow_lookback,
            "date_column": self.date_column,
        }

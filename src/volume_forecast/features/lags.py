"""Lag feature engineering.

All lags are backward-looking by construction (positive shifts only), so no
future information leaks into a row's features.
"""

import logging
from typing import Any

import pandas as pd

from volume_forecast.features.base import BaseTransformer

_LOG = logging.getLogger(__name__)
_RATIO_EPSILON = 1e-6


class LagFeatures(BaseTransformer):
    """Create lag features from specified columns.

    Also emits:
      - `{col}_lag_diff_{k}` = value - value.shift(k)
      - `{col}_lag_ratio_{k}` = value / (value.shift(k) + eps)

    The DataFrame is sorted by `date_column` inside `transform` to protect
    against unsorted inputs, since lag semantics rely on monotonic dates.
    """

    def __init__(
        self,
        columns: list[str],
        lags: list[int] | None = None,
        diff_lags: list[int] | None = None,
        ratio_lags: list[int] | None = None,
        date_column: str = "date",
    ) -> None:
        """Initialize lag features transformer.

        Args:
            columns: Columns to create lags for.
            lags: Lag periods (default: [1, 2, 3, 7, 14, 21, 28, 364]).
            diff_lags: k values for `col - col.shift(k)` (default: [7, 28]).
            ratio_lags: k values for `col / col.shift(k)` (default: [7]).
            date_column: Column used to validate / enforce sort order.
        """
        super().__init__()
        self.columns = columns
        self.lags = lags or [1, 2, 3, 7, 14, 21, 28, 364]
        self.diff_lags = diff_lags if diff_lags is not None else [7, 28]
        self.ratio_lags = ratio_lags if ratio_lags is not None else [7]
        self.date_column = date_column
        self._feature_names: list[str] = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame by adding lag features.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with added lag features, sorted by date.
        """
        df = df.copy()
        if self.date_column in df.columns:
            df = df.sort_values(self.date_column).reset_index(drop=True)
        self._feature_names = []

        n_rows = len(df)

        for col in self.columns:
            if col not in df.columns:
                continue
            series = df[col]

            for lag in self.lags:
                if lag >= n_rows:
                    _LOG.warning(
                        "Skipping lag_%d for %s: series length %d <= lag",
                        lag, col, n_rows,
                    )
                    continue
                feature_name = f"{col}_lag_{lag}"
                df[feature_name] = series.shift(lag)
                self._feature_names.append(feature_name)

            for k in self.diff_lags:
                if k >= n_rows:
                    continue
                feature_name = f"{col}_lag_diff_{k}"
                df[feature_name] = series - series.shift(k)
                self._feature_names.append(feature_name)

            for k in self.ratio_lags:
                if k >= n_rows:
                    continue
                feature_name = f"{col}_lag_ratio_{k}"
                df[feature_name] = series / (series.shift(k) + _RATIO_EPSILON)
                self._feature_names.append(feature_name)

        return df

    def get_feature_names(self) -> list[str]:
        """Get names of features created."""
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        """Get transformer parameters."""
        return {
            "columns": self.columns,
            "lags": self.lags,
            "diff_lags": self.diff_lags,
            "ratio_lags": self.ratio_lags,
            "date_column": self.date_column,
        }

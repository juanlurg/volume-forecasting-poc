"""Tests for feature engineering module."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest


class TestBaseTransformer:
    """Test suite for base transformer."""

    def test_fit_returns_self(self) -> None:
        """fit() should return self for chaining."""
        from volume_forecast.features.base import BaseTransformer

        class DummyTransformer(BaseTransformer):
            def transform(self, df: pd.DataFrame) -> pd.DataFrame:
                return df

        transformer = DummyTransformer()
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = transformer.fit(df)

        assert result is transformer

    def test_fit_transform_chains(self) -> None:
        """fit_transform() should work correctly."""
        from volume_forecast.features.base import BaseTransformer

        class AddOneTransformer(BaseTransformer):
            def transform(self, df: pd.DataFrame) -> pd.DataFrame:
                return df.assign(b=df["a"] + 1)

        transformer = AddOneTransformer()
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = transformer.fit_transform(df)

        assert "b" in result.columns
        assert list(result["b"]) == [2, 3, 4]


class TestTemporalFeatures:
    """Test suite for temporal features."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Create sample DataFrame with dates."""
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "value": range(30),
        })

    def test_adds_day_of_week(self, sample_df: pd.DataFrame) -> None:
        """Should add day_of_week feature."""
        from volume_forecast.features.temporal import TemporalFeatures

        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "day_of_week" in result.columns
        assert result["day_of_week"].iloc[0] == 0  # Monday

    def test_adds_is_weekend(self, sample_df: pd.DataFrame) -> None:
        """Should add is_weekend feature."""
        from volume_forecast.features.temporal import TemporalFeatures

        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "is_weekend" in result.columns
        # Jan 6, 2024 is Saturday
        saturday_idx = 5  # 6th day (0-indexed)
        assert result["is_weekend"].iloc[saturday_idx] == 1

    def test_adds_cyclical_features(self, sample_df: pd.DataFrame) -> None:
        """Should add sin/cos cyclical features."""
        from volume_forecast.features.temporal import TemporalFeatures

        transformer = TemporalFeatures(date_column="date", cyclical=True)
        result = transformer.fit_transform(sample_df)

        assert "day_of_week_sin" in result.columns
        assert "day_of_week_cos" in result.columns
        assert "month_sin" in result.columns
        assert "month_cos" in result.columns


class TestLagFeatures:
    """Test suite for lag features."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Create sample DataFrame."""
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "daily_logins": range(100, 130),
        })

    def test_creates_lag_columns(self, sample_df: pd.DataFrame) -> None:
        """Should create lag columns."""
        from volume_forecast.features.lags import LagFeatures

        transformer = LagFeatures(columns=["daily_logins"], lags=[1, 7])
        result = transformer.fit_transform(sample_df)

        assert "daily_logins_lag_1" in result.columns
        assert "daily_logins_lag_7" in result.columns

    def test_lag_values_correct(self, sample_df: pd.DataFrame) -> None:
        """Lag values should be shifted correctly."""
        from volume_forecast.features.lags import LagFeatures

        transformer = LagFeatures(columns=["daily_logins"], lags=[1])
        result = transformer.fit_transform(sample_df)

        # Row 1's lag_1 should equal row 0's value
        assert result["daily_logins_lag_1"].iloc[1] == sample_df["daily_logins"].iloc[0]

    def test_handles_missing_at_start(self, sample_df: pd.DataFrame) -> None:
        """Should handle missing values at series start."""
        from volume_forecast.features.lags import LagFeatures

        transformer = LagFeatures(columns=["daily_logins"], lags=[7])
        result = transformer.fit_transform(sample_df)

        # First 7 values should be NaN
        assert result["daily_logins_lag_7"].iloc[:7].isna().all()
        assert result["daily_logins_lag_7"].iloc[7:].notna().all()


class TestRollingFeatures:
    """Test suite for rolling features."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Create sample DataFrame."""
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "daily_logins": [100] * 30,  # Constant for easy verification
        })

    def test_creates_rolling_mean(self, sample_df: pd.DataFrame) -> None:
        """Should create rolling mean columns."""
        from volume_forecast.features.rolling import RollingFeatures

        transformer = RollingFeatures(columns=["daily_logins"], windows=[7])
        result = transformer.fit_transform(sample_df)

        assert "daily_logins_rolling_mean_7" in result.columns

    def test_rolling_mean_value(self, sample_df: pd.DataFrame) -> None:
        """Rolling mean should be correct."""
        from volume_forecast.features.rolling import RollingFeatures

        transformer = RollingFeatures(columns=["daily_logins"], windows=[7])
        result = transformer.fit_transform(sample_df)

        # For constant values, rolling mean should equal the value
        assert result["daily_logins_rolling_mean_7"].iloc[7] == 100.0

    def test_creates_rolling_std(self, sample_df: pd.DataFrame) -> None:
        """Should create rolling std columns."""
        from volume_forecast.features.rolling import RollingFeatures

        transformer = RollingFeatures(
            columns=["daily_logins"], windows=[7], stats=["mean", "std"]
        )
        result = transformer.fit_transform(sample_df)

        assert "daily_logins_rolling_std_7" in result.columns


class TestEventFeatures:
    """Test suite for event features."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Create sample DataFrame with dates spanning known events."""
        # Include dates around Christmas 2024 (UK bank holidays available from 2024)
        return pd.DataFrame({
            "date": pd.date_range("2024-12-23", periods=10, freq="D"),
            "value": range(10),
        })

    def test_adds_is_bank_holiday(self, sample_df: pd.DataFrame) -> None:
        """Should add is_bank_holiday feature."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "is_bank_holiday" in result.columns
        # Dec 25 (Christmas 2024) should be a holiday
        christmas_idx = 2  # 2024-12-25
        assert result["is_bank_holiday"].iloc[christmas_idx] == 1

    def test_adds_event_type_flags(self, sample_df: pd.DataFrame) -> None:
        """Should add event type flag columns."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        expected_cols = [
            "is_bank_holiday",
            "is_racing_event",
            "is_tennis_event",
            "is_boxing_event",
            "is_football_match",
        ]
        for col in expected_cols:
            assert col in result.columns

    def test_adds_event_importance(self, sample_df: pd.DataFrame) -> None:
        """Should add event_importance numeric column."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "event_importance" in result.columns
        # Christmas 2024 should have major importance (4)
        christmas_idx = 2
        assert result["event_importance"].iloc[christmas_idx] == 4

    def test_adds_event_count(self, sample_df: pd.DataFrame) -> None:
        """Should add event_count column."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "event_count" in result.columns

    def test_get_feature_names(self, sample_df: pd.DataFrame) -> None:
        """Should return list of generated feature names."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        transformer.fit_transform(sample_df)
        names = transformer.get_feature_names()

        assert len(names) == 22  # 7 original + 15 lead/lag indicators
        assert "is_bank_holiday" in names
        assert "event_importance" in names

    def test_lead_indicators_any_event(self, sample_df: pd.DataFrame) -> None:
        """Should add lead indicators for upcoming events."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        # Dec 25 is Christmas, so Dec 24 should have any_event_tomorrow=1
        dec_24_idx = 1  # 2024-12-24
        assert result["any_event_tomorrow"].iloc[dec_24_idx] == 1

        # Dec 23 should have any_event_in_2_days=1 (Christmas is 2 days away)
        dec_23_idx = 0  # 2024-12-23
        assert result["any_event_in_2_days"].iloc[dec_23_idx] == 1

    def test_lead_indicators_bank_holiday(self, sample_df: pd.DataFrame) -> None:
        """Should add bank holiday specific lead indicators."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        # Dec 24 should have bank_holiday_tomorrow=1 (Christmas)
        dec_24_idx = 1
        assert result["bank_holiday_tomorrow"].iloc[dec_24_idx] == 1

    def test_lag_indicators_any_event(self, sample_df: pd.DataFrame) -> None:
        """Should add lag indicators for past events."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        # Dec 26 should have any_event_yesterday=1 (Christmas was yesterday)
        dec_26_idx = 3  # 2024-12-26
        assert result["any_event_yesterday"].iloc[dec_26_idx] == 1

    def test_lag_indicators_bank_holiday(self, sample_df: pd.DataFrame) -> None:
        """Should add bank holiday specific lag indicators."""
        from volume_forecast.features.events import EventFeatures

        transformer = EventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        # Dec 26 should have bank_holiday_yesterday=1 (Christmas)
        dec_26_idx = 3
        assert result["bank_holiday_yesterday"].iloc[dec_26_idx] == 1


class TestFeaturePipeline:
    """Test suite for feature pipeline."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        """Create sample DataFrame."""
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "daily_logins": range(1000, 1060),
            "daily_deposits": range(100, 160),
        })

    def test_pipeline_chains_transformers(self, sample_df: pd.DataFrame) -> None:
        """Pipeline should chain multiple transformers."""
        from volume_forecast.features.pipeline import FeaturePipeline

        pipeline = FeaturePipeline(
            date_column="date",
            target_columns=["daily_logins"],
            lags=[1, 7],
            rolling_windows=[7],
        )
        result = pipeline.fit_transform(sample_df)

        # Should have temporal, lag, and rolling features
        assert "day_of_week" in result.columns
        assert "daily_logins_lag_1" in result.columns
        assert "daily_logins_rolling_mean_7" in result.columns

    def test_get_all_feature_names(self, sample_df: pd.DataFrame) -> None:
        """Should return all generated feature names."""
        from volume_forecast.features.pipeline import FeaturePipeline

        pipeline = FeaturePipeline(
            date_column="date",
            target_columns=["daily_logins"],
        )
        result = pipeline.fit_transform(sample_df)
        feature_names = pipeline.get_feature_names()

        assert len(feature_names) > 0
        for name in feature_names:
            assert name in result.columns

    def test_pipeline_includes_events(self, sample_df: pd.DataFrame) -> None:
        """Pipeline should include event features when enabled."""
        from volume_forecast.features.pipeline import FeaturePipeline

        pipeline = FeaturePipeline(
            date_column="date",
            target_columns=["daily_logins"],
            include_events=True,
        )
        result = pipeline.fit_transform(sample_df)

        assert "is_bank_holiday" in result.columns
        assert "event_importance" in result.columns

    def test_pipeline_with_registrations(self) -> None:
        """Pipeline should create features for registrations when included."""
        from volume_forecast.features.pipeline import FeaturePipeline

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "daily_logins": range(1000, 1060),
            "daily_deposits": range(100, 160),
            "daily_registrations": range(50, 110),
        })

        pipeline = FeaturePipeline(
            date_column="date",
            target_columns=["daily_logins", "daily_deposits", "daily_registrations"],
            lags=[1, 7, 14, 30],
            rolling_windows=[7, 14, 30],
        )
        result = pipeline.fit_transform(df)

        # Should have registration lag features
        assert "daily_registrations_lag_1" in result.columns
        assert "daily_registrations_lag_7" in result.columns
        assert "daily_registrations_lag_14" in result.columns
        assert "daily_registrations_lag_30" in result.columns

        # Should have registration rolling features
        assert "daily_registrations_rolling_mean_7" in result.columns
        assert "daily_registrations_rolling_mean_14" in result.columns
        assert "daily_registrations_rolling_mean_30" in result.columns
        assert "daily_registrations_rolling_std_7" in result.columns

        # Verify lag values are correct
        assert result["daily_registrations_lag_1"].iloc[1] == df["daily_registrations"].iloc[0]


class TestWeatherFeatures:
    """Test suite for weather features."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "value": range(60),
        })

    @pytest.fixture
    def df_with_weather(self) -> pd.DataFrame:
        return pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "temperature": [3.0] * 10 + [15.0] * 10 + [27.0] * 10,
            "rainfall_mm": [0.0] * 10 + [5.0] * 10 + [1.0] * 10,
        })

    def test_generates_synthetic_weather(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.weather import WeatherFeatures

        transformer = WeatherFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        assert "temperature" in result.columns
        assert "rainfall_mm" in result.columns
        assert "is_rainy_day" in result.columns
        assert "is_cold_day" in result.columns
        assert "is_hot_day" in result.columns

    def test_uses_existing_weather_columns(self, df_with_weather: pd.DataFrame) -> None:
        from volume_forecast.features.weather import WeatherFeatures

        transformer = WeatherFeatures(date_column="date")
        result = transformer.fit_transform(df_with_weather)

        # Should use the provided values, not generate synthetic
        assert result["temperature"].iloc[0] == 3.0
        assert result["rainfall_mm"].iloc[15] == 5.0

    def test_binary_features_correct(self, df_with_weather: pd.DataFrame) -> None:
        from volume_forecast.features.weather import WeatherFeatures

        transformer = WeatherFeatures(date_column="date")
        result = transformer.fit_transform(df_with_weather)

        # Cold days (temp < 5C): first 10 rows
        assert result["is_cold_day"].iloc[0] == 1
        assert result["is_cold_day"].iloc[15] == 0

        # Hot days (temp > 25C): last 10 rows
        assert result["is_hot_day"].iloc[25] == 1
        assert result["is_hot_day"].iloc[0] == 0

        # Rainy days (rainfall > 2mm): middle 10 rows
        assert result["is_rainy_day"].iloc[15] == 1
        assert result["is_rainy_day"].iloc[0] == 0

    def test_get_feature_names(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.weather import WeatherFeatures

        transformer = WeatherFeatures(date_column="date")
        transformer.fit_transform(sample_df)
        names = transformer.get_feature_names()

        assert len(names) == 5
        assert "temperature" in names
        assert "is_rainy_day" in names

    def test_pipeline_with_weather(self) -> None:
        from volume_forecast.features.pipeline import FeaturePipeline

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "daily_logins": range(1000, 1060),
            "daily_deposits": range(100, 160),
        })

        pipeline = FeaturePipeline(
            date_column="date",
            target_columns=["daily_logins"],
            include_weather=True,
        )
        result = pipeline.fit_transform(df)

        assert "temperature" in result.columns
        assert "is_rainy_day" in result.columns
        assert "is_cold_day" in result.columns
        feature_names = pipeline.get_feature_names()
        assert "temperature" in feature_names


class TestRollingLeakageRegression:
    """Regression: the rolling window must not include the current row."""

    def test_rolling_mean_excludes_current_row(self) -> None:
        from volume_forecast.features.rolling import RollingFeatures

        values = [10.0] * 30
        spike_idx = 20
        values[spike_idx] = 1000.0
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "daily_logins": values,
        })
        transformer = RollingFeatures(
            columns=["daily_logins"], windows=[7], stats=["mean"]
        )
        result = transformer.fit_transform(df)

        # The spike is at index 20. Its rolling_mean_7 must see indices 13..19
        # only — all 10.0 — giving a mean of 10.0, NOT ~151 (which would be
        # the leaky value including the spike itself).
        assert result["daily_logins_rolling_mean_7"].iloc[spike_idx] == 10.0

    def test_rolling_mean_nan_at_start(self) -> None:
        from volume_forecast.features.rolling import RollingFeatures

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "daily_logins": [100.0] * 30,
        })
        transformer = RollingFeatures(
            columns=["daily_logins"], windows=[7], stats=["mean"]
        )
        result = transformer.fit_transform(df)

        # Row 0 has no prior values to roll over — must be NaN.
        assert pd.isna(result["daily_logins_rolling_mean_7"].iloc[0])

    def test_ewma_leakage_safe(self) -> None:
        from volume_forecast.features.rolling import RollingFeatures

        values = [10.0] * 20 + [1000.0] * 10
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "daily_logins": values,
        })
        transformer = RollingFeatures(
            columns=["daily_logins"],
            windows=[7],
            stats=["mean"],
            ewma_halflives=[7],
        )
        result = transformer.fit_transform(df)

        # At index 20 — where the spike starts — the EWMA only sees prior
        # (all 10.0) values, so it must equal 10.0.
        assert abs(result["daily_logins_ewma_hl7"].iloc[20] - 10.0) < 1e-9

    def test_same_dow_rolling(self) -> None:
        from volume_forecast.features.rolling import RollingFeatures

        # 8 Saturdays in the series, value = 50 + day index so each Saturday
        # has a different value. same_dow_mean_last_4 for the 8th Saturday
        # should be the mean of Saturdays 4..7 (the previous four).
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=60, freq="D"),
            "daily_logins": [float(i) for i in range(60)],
        })
        transformer = RollingFeatures(
            columns=["daily_logins"],
            windows=[7],
            stats=["mean"],
            same_dow_lookback=4,
        )
        result = transformer.fit_transform(df)

        col = "daily_logins_same_dow_mean_last_4"
        assert col in result.columns
        # 2024-01-06 was a Saturday (first Saturday).
        saturdays = df[df["date"].dt.dayofweek == 5].index.tolist()
        # Check the last Saturday row: mean of prior 4 Saturdays (not itself).
        last_sat = saturdays[-1]
        prior_four = saturdays[-5:-1]
        expected = df["daily_logins"].iloc[prior_four].mean()
        assert abs(result[col].iloc[last_sat] - expected) < 1e-9


class TestLagFeaturesExtended:
    """New lag behaviours: sort guard, diff, ratio, skip-if-too-short."""

    def test_sorts_unsorted_input(self) -> None:
        from volume_forecast.features.lags import LagFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(
                ["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-04"]
            ),
            "daily_logins": [300, 100, 200, 400],
        })
        transformer = LagFeatures(columns=["daily_logins"], lags=[1])
        result = transformer.fit_transform(df)

        # After sort, dates are increasing and lag_1 at row 1 must equal the
        # value from row 0 (which is the value for 2024-01-01).
        assert list(result["date"].dt.day) == [1, 2, 3, 4]
        assert result["daily_logins_lag_1"].iloc[1] == 100

    def test_diff_and_ratio_features(self) -> None:
        from volume_forecast.features.lags import LagFeatures

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20, freq="D"),
            "daily_logins": [float(i + 1) for i in range(20)],
        })
        transformer = LagFeatures(
            columns=["daily_logins"],
            lags=[1],
            diff_lags=[7],
            ratio_lags=[7],
        )
        result = transformer.fit_transform(df)

        assert "daily_logins_lag_diff_7" in result.columns
        assert "daily_logins_lag_ratio_7" in result.columns
        # diff_7 at index 10: value(10) - value(3) = 11 - 4 = 7.
        assert result["daily_logins_lag_diff_7"].iloc[10] == 7.0
        # ratio_7 at index 10: 11 / (4 + eps) ≈ 2.75.
        assert abs(result["daily_logins_lag_ratio_7"].iloc[10] - 11 / 4) < 1e-3

    def test_skips_lag_longer_than_series(self, caplog) -> None:
        from volume_forecast.features.lags import LagFeatures

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "daily_logins": range(10),
        })
        transformer = LagFeatures(columns=["daily_logins"], lags=[1, 364])
        result = transformer.fit_transform(df)

        assert "daily_logins_lag_1" in result.columns
        assert "daily_logins_lag_364" not in result.columns


class TestTemporalExtras:
    """New temporal features: BST, school holiday, football season, etc."""

    def test_is_bst_summer(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        df = pd.DataFrame({"date": pd.to_datetime(["2024-06-15"])})
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        assert result["is_bst"].iloc[0] == 1

    def test_is_bst_winter(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        df = pd.DataFrame({"date": pd.to_datetime(["2024-01-15"])})
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        assert result["is_bst"].iloc[0] == 0

    def test_dst_transition_week(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        # Last Sunday of March 2024 is 2024-03-31 → transition week Mon-Sun.
        df = pd.DataFrame({"date": pd.to_datetime(["2024-03-31", "2024-04-08"])})
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        assert result["is_dst_transition_week"].iloc[0] == 1
        assert result["is_dst_transition_week"].iloc[1] == 0

    def test_school_holiday(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-08-01", "2024-09-15"])
        })
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        # Aug 1 is summer school holidays.
        assert result["is_school_holiday"].iloc[0] == 1
        # Sep 15 is term time.
        assert result["is_school_holiday"].iloc[1] == 0

    def test_football_season_active(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-09-15", "2024-07-15"])
        })
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        assert result["is_football_season_active"].iloc[0] == 1
        assert result["is_football_season_active"].iloc[1] == 0

    def test_week_of_month_and_quarter(self) -> None:
        from volume_forecast.features.temporal import TemporalFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-04-30"])
        })
        transformer = TemporalFeatures(date_column="date")
        result = transformer.fit_transform(df)

        assert result["week_of_month"].iloc[0] == 1
        assert result["week_of_month"].iloc[1] == 2
        assert result["quarter"].iloc[0] == 1
        assert result["quarter"].iloc[2] == 2


class TestNamedEventFeatures:
    """Named UK betting fixture flags + distance + festival day-of-N."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        # A window that spans Cheltenham (2024-03-12..15) and Grand National
        # (2024-04-13).
        return pd.DataFrame({
            "date": pd.date_range("2024-03-01", "2024-04-30", freq="D"),
            "daily_logins": range(61),
        })

    def test_grand_national_flag(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        result = NamedEventFeatures(date_column="date").fit_transform(sample_df)
        gn_row = result[result["date"] == "2024-04-13"].iloc[0]

        assert gn_row["is_grand_national"] == 1
        assert gn_row["is_aintree_festival"] == 1
        assert gn_row["days_to_grand_national"] == 0
        assert abs(gn_row["exp_decay_to_grand_national"] - 1.0) < 1e-9

    def test_cheltenham_gold_cup_day(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        result = NamedEventFeatures(date_column="date").fit_transform(sample_df)
        gc_row = result[result["date"] == "2024-03-15"].iloc[0]

        assert gc_row["is_cheltenham_gold_cup"] == 1
        assert gc_row["is_cheltenham_day"] == 1
        assert gc_row["cheltenham_day_of_festival"] == 4
        assert gc_row["days_to_cheltenham"] == 0

    def test_days_to_grand_national_countdown(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        result = NamedEventFeatures(date_column="date").fit_transform(sample_df)
        pre_row = result[result["date"] == "2024-04-10"].iloc[0]

        assert pre_row["is_grand_national"] == 0
        assert pre_row["days_to_grand_national"] == 3

    def test_aintree_day_of_festival(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        result = NamedEventFeatures(date_column="date").fit_transform(sample_df)
        # Aintree 2024: Thu 11 = day 1, Fri 12 = day 2, Sat 13 (GN) = day 3.
        day1 = result[result["date"] == "2024-04-11"].iloc[0]
        day2 = result[result["date"] == "2024-04-12"].iloc[0]
        day3 = result[result["date"] == "2024-04-13"].iloc[0]

        assert day1["aintree_day_of_festival"] == 1
        assert day2["aintree_day_of_festival"] == 2
        assert day3["aintree_day_of_festival"] == 3

    def test_outside_window_zero_flags(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        result = NamedEventFeatures(date_column="date").fit_transform(sample_df)
        quiet_row = result[result["date"] == "2024-03-20"].iloc[0]

        assert quiet_row["is_grand_national"] == 0
        assert quiet_row["is_cheltenham_gold_cup"] == 0
        assert quiet_row["cheltenham_day_of_festival"] == 0

    def test_distance_features_present(self, sample_df: pd.DataFrame) -> None:
        from volume_forecast.features.named_events import NamedEventFeatures

        transformer = NamedEventFeatures(date_column="date")
        result = transformer.fit_transform(sample_df)

        for col in [
            "days_to_next_major_event",
            "days_since_last_major_event",
            "exp_decay_to_next_major",
            "exp_decay_to_cheltenham",
        ]:
            assert col in result.columns


class TestBankHolidayDistanceFeatures:
    """Pre-fetched bank-holiday proximity features."""

    def test_days_to_and_since(self) -> None:
        from volume_forecast.features.bank_holiday_distance import (
            BankHolidayDistanceFeatures,
        )

        df = pd.DataFrame({
            "date": pd.to_datetime(
                ["2024-12-23", "2024-12-24", "2024-12-25", "2024-12-27"]
            )
        })
        bh = {date(2024, 12, 25), date(2024, 12, 26)}
        transformer = BankHolidayDistanceFeatures(
            bank_holidays=bh, date_column="date"
        )
        result = transformer.fit_transform(df)

        assert result["days_to_next_bank_holiday"].iloc[0] == 2
        assert result["days_to_next_bank_holiday"].iloc[2] == 0
        assert result["days_since_last_bank_holiday"].iloc[3] == 1

    def test_friday_before_bank_holiday(self) -> None:
        from volume_forecast.features.bank_holiday_distance import (
            BankHolidayDistanceFeatures,
        )

        # 2024-05-03 is a Friday. 2024-05-06 (Monday) is Early May bank holiday.
        df = pd.DataFrame({"date": pd.to_datetime(["2024-05-03", "2024-05-02"])})
        bh = {date(2024, 5, 6)}
        transformer = BankHolidayDistanceFeatures(
            bank_holidays=bh, date_column="date"
        )
        result = transformer.fit_transform(df)

        assert result["is_friday_before_bank_holiday"].iloc[0] == 1
        assert result["is_friday_before_bank_holiday"].iloc[1] == 0


class TestInteractionFeatures:
    """Crossed features referencing already-engineered columns."""

    def test_major_event_x_saturday(self) -> None:
        from volume_forecast.features.interactions import InteractionFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-04-13", "2024-04-10"]),
            "event_importance": [4, 2],
            "day_of_week": [5, 2],
        })
        result = InteractionFeatures().fit_transform(df)

        assert result["is_major_event_x_saturday"].iloc[0] == 1
        assert result["is_major_event_x_saturday"].iloc[1] == 0

    def test_skips_when_source_missing(self) -> None:
        from volume_forecast.features.interactions import InteractionFeatures

        df = pd.DataFrame({
            "date": pd.to_datetime(["2024-04-13"]),
            "day_of_week": [5],
        })
        transformer = InteractionFeatures()
        result = transformer.fit_transform(df)

        # event_importance missing → major_event_x_saturday should be skipped.
        assert "is_major_event_x_saturday" not in result.columns
        # Still produces a valid (possibly empty) feature-name list.
        assert isinstance(transformer.get_feature_names(), list)


# NOTE: The static event calendar covers 2023-2025. When extending beyond
# 2025, add new entries to the dated dicts in
# `src/volume_forecast/external_data/static_events.py` (GRAND_NATIONAL_DATES,
# CHELTENHAM_FESTIVAL_DATES, AINTREE_FESTIVAL_DATES, ROYAL_ASCOT_DATES,
# EPSOM_DERBY_DATES, FA_CUP_FINAL_DATES, etc.).

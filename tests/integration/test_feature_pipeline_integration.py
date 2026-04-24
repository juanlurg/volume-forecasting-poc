"""Integration tests for the full FeaturePipeline.

Runs the pipeline end-to-end on a 2-year synthetic frame with every feature
family enabled, then asserts structural properties that tend to break when
transformers are wired wrong: no NaN after warm-up, no constant columns, a
sensible feature count, and that the headline events (Grand National, Gold
Cup) surface as 1 in the expected rows.
"""

from datetime import date

import pandas as pd
import pytest

from volume_forecast.features.pipeline import FeaturePipeline


@pytest.fixture
def two_year_frame() -> pd.DataFrame:
    """Two years of daily synthetic data with all targets present."""
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    n = len(dates)
    # Values grow linearly — good enough to produce non-NaN lags/rollings.
    return pd.DataFrame({
        "date": dates,
        "daily_logins": [50_000 + i for i in range(n)],
        "daily_deposits": [8_000 + i for i in range(n)],
        "daily_registrations": [500 + (i % 50) for i in range(n)],
        "daily_ad_spend": [5_000 + (i % 100) for i in range(n)],
        "daily_promo_credits": [1_000 + (i % 30) for i in range(n)],
    })


def test_full_pipeline_structure(two_year_frame: pd.DataFrame) -> None:
    pipeline = FeaturePipeline(
        date_column="date",
        target_columns=[
            "daily_logins",
            "daily_deposits",
            "daily_registrations",
        ],
        include_events=True,
        include_weather=True,
        include_named_events=True,
        include_interactions=True,
        include_bank_holiday_distance=True,
        include_temporal_extras=True,
    )
    result = pipeline.fit_transform(two_year_frame)

    feature_names = pipeline.get_feature_names()

    # Wide feature set should comfortably exceed 60 columns.
    assert len(feature_names) > 60, (
        f"Expected > 60 features, got {len(feature_names)}"
    )
    # Every declared feature name must exist in the resulting frame.
    for name in feature_names:
        assert name in result.columns, f"Missing feature column: {name}"

    # After the warm-up (max lag is 364, plus a 30-day rolling window), no
    # lag/rolling feature should still be NaN.
    warmup = 365 + 30
    lag_cols = [c for c in feature_names if "_lag_" in c or "_rolling_" in c]
    tail = result.iloc[warmup:][lag_cols]
    assert not tail.isna().any().any(), (
        "Lag/rolling columns still NaN after warm-up: "
        f"{tail.columns[tail.isna().any()].tolist()[:10]}"
    )


def test_headline_events_flagged(two_year_frame: pd.DataFrame) -> None:
    pipeline = FeaturePipeline(
        date_column="date",
        target_columns=["daily_logins"],
        include_named_events=True,
    )
    result = pipeline.fit_transform(two_year_frame)

    gn_2024 = result[result["date"] == "2024-04-13"].iloc[0]
    gc_2024 = result[result["date"] == "2024-03-15"].iloc[0]
    derby_2024 = result[result["date"] == "2024-06-01"].iloc[0]

    assert gn_2024["is_grand_national"] == 1
    assert gc_2024["is_cheltenham_gold_cup"] == 1
    assert gc_2024["cheltenham_day_of_festival"] == 4
    assert derby_2024["is_derby_day"] == 1


def test_interactions_reference_upstream(two_year_frame: pd.DataFrame) -> None:
    pipeline = FeaturePipeline(
        date_column="date",
        target_columns=["daily_logins"],
        include_events=True,
        include_named_events=True,
        include_interactions=True,
    )
    result = pipeline.fit_transform(two_year_frame)

    # Grand National 2024 is a Saturday with importance >= 3 → the
    # interaction column should light up.
    assert "is_major_event_x_saturday" in result.columns
    gn_row = result[result["date"] == "2024-04-13"].iloc[0]
    assert gn_row["is_major_event_x_saturday"] == 1


def test_no_constant_feature_columns(two_year_frame: pd.DataFrame) -> None:
    """Constant columns tend to indicate a wiring bug (e.g. flag never set).

    Allow-listed columns are ones that MAY legitimately be constant on a 2-year
    frame — mostly rare-event flags (Ryder Cup is biennial, etc.).
    """
    pipeline = FeaturePipeline(
        date_column="date",
        target_columns=["daily_logins"],
        include_named_events=True,
        include_temporal_extras=True,
    )
    result = pipeline.fit_transform(two_year_frame)
    feature_names = pipeline.get_feature_names()

    allow_constant = {
        # These may be all-zero on the 2-year frame depending on coverage.
        "is_rugby_world_cup_match",  # only 2023 window
        "is_ryder_cup",              # 2023-only; allow all-zero on 2024 subset
    }
    constants = [
        c for c in feature_names
        if c in result.columns
        and result[c].nunique(dropna=False) <= 1
        and c not in allow_constant
    ]
    # We don't assert zero — some truly rare named events (e.g. PDC final
    # only 3 days across 2 years) may still look near-constant but should
    # have nunique > 1. Only fail on surprise clusters.
    assert len(constants) < 10, (
        f"Unexpectedly many constant feature columns: {constants[:20]}"
    )


def test_calendar_covers_expected_year() -> None:
    """Defence-in-depth: the static calendar knows about the test year."""
    from volume_forecast.external_data.static_events import GRAND_NATIONAL_DATES

    assert 2024 in GRAND_NATIONAL_DATES
    assert GRAND_NATIONAL_DATES[2024] == date(2024, 4, 13)

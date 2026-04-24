"""Project constants for volume forecasting."""

from datetime import date
from typing import Final

# Random seed for reproducibility
RANDOM_SEED: Final[int] = 42

# Date range for synthetic data generation (2 years)
DATA_START_DATE: Final[str] = "2023-01-01"
DATA_END_DATE: Final[str] = "2024-12-31"

# Forecast horizon
FORECAST_HORIZON_DAYS: Final[int] = 7

# Day-of-week volume multipliers (Monday=0, Sunday=6)
# Based on research: Saturday peak, Monday dip
DAY_OF_WEEK_MULTIPLIERS: Final[dict[int, float]] = {
    0: 0.85,   # Monday
    1: 0.80,   # Tuesday
    2: 0.85,   # Wednesday
    3: 0.90,   # Thursday
    4: 1.00,   # Friday
    5: 1.30,   # Saturday (peak)
    6: 1.10,   # Sunday
}

# Event importance levels and their volume multipliers
EVENT_IMPORTANCE: Final[dict[str, int]] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "major": 4,
}

EVENT_VOLUME_MULTIPLIERS: Final[dict[str, float]] = {
    "low": 1.2,
    "medium": 1.5,
    "high": 2.0,
    "major": 3.0,
}

# Customer segments with their characteristics
# Based on research: 70% casual, 20% regular, 7% heavy, 3% VIP
CUSTOMER_SEGMENTS: Final[dict[str, dict]] = {
    "casual": {
        "percentage": 70,
        "monthly_deposits": (1, 2),
        "avg_deposit_gbp": (10, 20),
        "monthly_logins": (5, 10),
    },
    "regular": {
        "percentage": 20,
        "monthly_deposits": (4, 8),
        "avg_deposit_gbp": (30, 50),
        "monthly_logins": (15, 30),
    },
    "heavy": {
        "percentage": 7,
        "monthly_deposits": (12, 20),
        "avg_deposit_gbp": (100, 200),
        "monthly_logins": (50, 80),
    },
    "vip": {
        "percentage": 3,
        "monthly_deposits": (20, 30),
        "avg_deposit_gbp": (500, 1000),
        "monthly_logins": (100, 150),
    },
}

# Base daily volumes (will be scaled by multipliers)
BASE_DAILY_LOGINS: Final[int] = 50000
BASE_DAILY_DEPOSITS: Final[int] = 8000
BASE_DAILY_DEPOSIT_VOLUME_GBP: Final[int] = 250000
BASE_DAILY_AD_SPEND_GBP: Final[int] = 5000
BASE_DAILY_PROMO_CREDITS: Final[int] = 1000
BASE_DAILY_REGISTRATIONS: Final[int] = 500
BASE_DAILY_ACTIVE_USERS: Final[int] = 25000

# Seasonal multipliers (month 1-12)
MONTHLY_MULTIPLIERS: Final[dict[int, float]] = {
    1: 1.05,   # January - post-Christmas betting
    2: 0.95,   # February - quiet month
    3: 1.15,   # March - Cheltenham
    4: 1.10,   # April - Grand National
    5: 1.00,   # May - end of season
    6: 0.85,   # June - summer lull (unless tournament)
    7: 0.80,   # July - summer lull (unless tournament)
    8: 1.00,   # August - season start
    9: 1.05,   # September
    10: 1.05,  # October
    11: 1.05,  # November
    12: 1.15,  # December - Christmas period
}

# Column names
COL_DATE: Final[str] = "date"
COL_LOGINS: Final[str] = "daily_logins"
COL_DEPOSITS: Final[str] = "daily_deposits"
COL_DEPOSIT_VOLUME: Final[str] = "daily_deposit_volume_gbp"
COL_REGISTRATIONS: Final[str] = "daily_registrations"
COL_AD_SPEND: Final[str] = "daily_ad_spend"
COL_PROMO_CREDITS: Final[str] = "daily_promo_credits"
COL_ACTIVE_USERS: Final[str] = "daily_active_users"

# Weather-related constants
RAINFALL_THRESHOLD_MM: Final[float] = 2.0
COLD_TEMPERATURE_C: Final[float] = 5.0
HOT_TEMPERATURE_C: Final[float] = 25.0
UK_AVG_DAILY_RAINFALL_MM: Final[float] = 2.0
UK_WINTER_TEMP_C: Final[float] = 5.0
UK_SUMMER_TEMP_C: Final[float] = 20.0

# Feature engineering defaults
# 364 gives same-weekday-last-year; 28 gives a monthly lunar cycle.
LAG_DAYS: Final[list[int]] = [1, 2, 3, 7, 14, 21, 28, 364]
LAG_DIFF_DAYS: Final[list[int]] = [7, 28]
LAG_RATIO_DAYS: Final[list[int]] = [7]
ROLLING_WINDOWS: Final[list[int]] = [7, 14, 30]
ROLLING_STATS: Final[list[str]] = ["mean", "std", "median", "min", "max"]
ROLLING_EWMA_HALFLIVES: Final[list[int]] = [3, 7, 14]
SAME_DOW_ROLLING_LOOKBACK: Final[int] = 4

# Events whose individual importance exceeds a typical "major" — used by
# NamedEventFeatures to compute distance/decay to the nearest headline event.
MAJOR_NAMED_EVENTS: Final[set[str]] = {
    "Grand National",
    "Cheltenham Festival Gold Cup",
    "Royal Ascot Gold Cup",
    "King George VI Chase",
    "Epsom Derby",
    "FA Cup Final",
    "EFL Cup Final",
    "Champions League Final",
    "Wimbledon Final",
    "The Open Golf - Final Round",
    "Ryder Cup - Day 3",
    "British Grand Prix",
    "PDC World Darts Final",
}

# England & Wales school holidays (approximate, England pattern).
# Ranges are inclusive of both endpoints.
SCHOOL_HOLIDAY_RANGES: Final[dict[int, list[tuple[date, date]]]] = {
    2023: [
        (date(2023, 1, 1), date(2023, 1, 2)),     # Christmas tail
        (date(2023, 2, 13), date(2023, 2, 17)),   # Feb half-term
        (date(2023, 4, 3), date(2023, 4, 14)),    # Easter
        (date(2023, 5, 29), date(2023, 6, 2)),    # May half-term
        (date(2023, 7, 25), date(2023, 9, 1)),    # Summer
        (date(2023, 10, 23), date(2023, 10, 27)), # Oct half-term
        (date(2023, 12, 20), date(2023, 12, 31)), # Christmas
    ],
    2024: [
        (date(2024, 1, 1), date(2024, 1, 5)),
        (date(2024, 2, 12), date(2024, 2, 16)),
        (date(2024, 3, 25), date(2024, 4, 5)),    # Easter (moved earlier)
        (date(2024, 5, 27), date(2024, 5, 31)),
        (date(2024, 7, 22), date(2024, 9, 2)),
        (date(2024, 10, 28), date(2024, 11, 1)),
        (date(2024, 12, 20), date(2024, 12, 31)),
    ],
    2025: [
        (date(2025, 1, 1), date(2025, 1, 3)),
        (date(2025, 2, 17), date(2025, 2, 21)),
        (date(2025, 4, 7), date(2025, 4, 21)),
        (date(2025, 5, 26), date(2025, 5, 30)),
        (date(2025, 7, 21), date(2025, 9, 1)),
        (date(2025, 10, 27), date(2025, 10, 31)),
        (date(2025, 12, 22), date(2025, 12, 31)),
    ],
}

# Month range when the English football season is active (Premier League,
# Championship, FA Cup etc.). Used as an `is_football_season_active` flag.
FOOTBALL_SEASON_MONTHS: Final[set[int]] = {8, 9, 10, 11, 12, 1, 2, 3, 4, 5}

# Decay kernel half-life (days) for exp_decay_* event-proximity features.
EVENT_DECAY_HALFLIFE_DAYS: Final[float] = 3.0

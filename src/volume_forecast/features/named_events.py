"""Named UK sporting-event features.

Adds one binary column per headline UK betting fixture (Grand National, Gold
Cup, Derby, FA Cup final, Champions League final, British GP, PDC darts final,
etc.) plus distance and exponential-decay features so the model can learn the
build-up and hangover around each event.

Why this exists: the generic `EventFeatures` transformer collapses every
racing day into `is_racing_event`, which makes Cheltenham Day 1 and Grand
National indistinguishable to the model. Headline events drive spikes an order
of magnitude larger than their siblings and deserve dedicated columns.
"""

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from volume_forecast.config.constants import (
    EVENT_DECAY_HALFLIFE_DAYS,
    MAJOR_NAMED_EVENTS,
)
from volume_forecast.external_data import EventAggregator
from volume_forecast.external_data.static_events import (
    AINTREE_FESTIVAL_DATES,
    BRITISH_GP_DATES,
    CHAMPIONS_LEAGUE_FINAL_DATES,
    CHELTENHAM_FESTIVAL_DATES,
    EFL_CUP_FINAL_DATES,
    EPSOM_DERBY_DATES,
    FA_CUP_FINAL_DATES,
    GRAND_NATIONAL_DATES,
    GUINEAS_WEEKEND_DATES,
    KING_GEORGE_DATES,
    PDC_DARTS_FINAL_DATES,
    ROYAL_ASCOT_DATES,
    RYDER_CUP_DATES,
    SIX_NATIONS_DATES,
    ST_LEGER_DATES,
    THE_OPEN_DATES,
    WIMBLEDON_DATES,
)
from volume_forecast.features.base import BaseTransformer

# How far either side of the training frame we look when computing distance
# features. A full year covers the worst case (days_to_grand_national on the
# day after this year's Grand National looks ~360 days ahead).
_DISTANCE_WINDOW_DAYS = 400


def _build_name_to_dates(
    years: range,
) -> dict[str, set[date]]:
    """Index: canonical event name -> set of dates when it happened."""
    name_to_dates: dict[str, set[date]] = {}

    def add(name: str, d: date | None) -> None:
        if d is None:
            return
        name_to_dates.setdefault(name, set()).add(d)

    for year in years:
        if year in GRAND_NATIONAL_DATES:
            add("Grand National", GRAND_NATIONAL_DATES[year])
        if year in CHELTENHAM_FESTIVAL_DATES:
            d1, d2, d3, gc = CHELTENHAM_FESTIVAL_DATES[year]
            add("Cheltenham Festival Day 1", d1)
            add("Cheltenham Festival Day 2", d2)
            add("Cheltenham Festival Day 3", d3)
            add("Cheltenham Festival Gold Cup", gc)
        if year in ROYAL_ASCOT_DATES:
            r1, r2, gc, r4, r5 = ROYAL_ASCOT_DATES[year]
            add("Royal Ascot Day 1", r1)
            add("Royal Ascot Day 2", r2)
            add("Royal Ascot Gold Cup", gc)
            add("Royal Ascot Day 4", r4)
            add("Royal Ascot Day 5", r5)
        if year in KING_GEORGE_DATES:
            add("King George VI Chase", KING_GEORGE_DATES[year])
        if year in AINTREE_FESTIVAL_DATES:
            thu, fri, _sat = AINTREE_FESTIVAL_DATES[year]
            add("Aintree Festival Day 1", thu)
            add("Aintree Festival Day 2", fri)
        if year in EPSOM_DERBY_DATES:
            add("Epsom Derby", EPSOM_DERBY_DATES[year])
        if year in GUINEAS_WEEKEND_DATES:
            sat, sun = GUINEAS_WEEKEND_DATES[year]
            add("2000 Guineas", sat)
            add("1000 Guineas", sun)
        if year in ST_LEGER_DATES:
            add("St Leger", ST_LEGER_DATES[year])
        if year in FA_CUP_FINAL_DATES:
            add("FA Cup Final", FA_CUP_FINAL_DATES[year])
        if year in EFL_CUP_FINAL_DATES:
            add("EFL Cup Final", EFL_CUP_FINAL_DATES[year])
        if year in CHAMPIONS_LEAGUE_FINAL_DATES:
            add("Champions League Final",
                CHAMPIONS_LEAGUE_FINAL_DATES[year])
        if year in WIMBLEDON_DATES:
            _start, final = WIMBLEDON_DATES[year]
            add("Wimbledon Final", final)
        if year in THE_OPEN_DATES:
            _thu, sun = THE_OPEN_DATES[year]
            add("The Open Golf - Final Round", sun)
        if year in RYDER_CUP_DATES:
            d1, d2, d3 = RYDER_CUP_DATES[year]
            add("Ryder Cup - Day 1", d1)
            add("Ryder Cup - Day 2", d2)
            add("Ryder Cup - Day 3", d3)
        if year in BRITISH_GP_DATES:
            add("British Grand Prix", BRITISH_GP_DATES[year])
        if year in PDC_DARTS_FINAL_DATES:
            add("PDC World Darts Final", PDC_DARTS_FINAL_DATES[year])
        for d in SIX_NATIONS_DATES.get(year, []):
            name_to_dates.setdefault("Six Nations matchday", set()).add(d)
    return name_to_dates


def _days_to_next(
    target: date, sorted_dates: list[date]
) -> int | None:
    """Return days to the next occurrence on/after target; None if none found."""
    for d in sorted_dates:
        if d >= target:
            return (d - target).days
    return None


def _days_since_last(
    target: date, sorted_dates: list[date]
) -> int | None:
    """Return days since the most recent occurrence on/before target."""
    last = None
    for d in sorted_dates:
        if d <= target:
            last = d
        else:
            break
    return (target - last).days if last is not None else None


class NamedEventFeatures(BaseTransformer):
    """Adds one column per headline UK betting fixture + decay features.

    Columns emitted (all default 0 when absent):
      Racing named flags:
        is_grand_national, is_cheltenham_gold_cup, is_cheltenham_day,
        is_cheltenham_day1, is_cheltenham_day2, is_cheltenham_day3,
        is_royal_ascot_day, is_gold_cup_ascot, is_king_george_chase,
        is_derby_day, is_guineas_weekend, is_st_leger, is_aintree_festival

      Football named flags:
        is_fa_cup_final, is_efl_cup_final, is_champions_league_final,
        is_england_men_match

      Rugby named flags:
        is_six_nations_match, is_rugby_world_cup_match

      Other sports:
        is_wimbledon_final, is_the_open_golf, is_ryder_cup, is_british_gp,
        is_pdc_darts_final, is_ppv_boxing

      Festival day-of-N (0 when outside the festival):
        cheltenham_day_of_festival (1..4; 4 == Gold Cup Day),
        royal_ascot_day_of_festival (1..5; 3 == Gold Cup),
        aintree_day_of_festival (1..3; 3 == Grand National)

      Distance / decay:
        days_to_next_major_event, days_since_last_major_event,
        exp_decay_to_next_major, exp_decay_since_last_major,
        days_to_grand_national, days_since_grand_national,
        exp_decay_to_grand_national,
        days_to_cheltenham, days_since_cheltenham,
        exp_decay_to_cheltenham
    """

    FLAG_COLUMNS = [
        "is_grand_national",
        "is_cheltenham_gold_cup",
        "is_cheltenham_day",
        "is_cheltenham_day1",
        "is_cheltenham_day2",
        "is_cheltenham_day3",
        "is_royal_ascot_day",
        "is_gold_cup_ascot",
        "is_king_george_chase",
        "is_derby_day",
        "is_guineas_weekend",
        "is_st_leger",
        "is_aintree_festival",
        "is_fa_cup_final",
        "is_efl_cup_final",
        "is_champions_league_final",
        "is_england_men_match",
        "is_six_nations_match",
        "is_rugby_world_cup_match",
        "is_wimbledon_final",
        "is_the_open_golf",
        "is_ryder_cup",
        "is_british_gp",
        "is_pdc_darts_final",
        "is_ppv_boxing",
    ]

    DAY_OF_FESTIVAL_COLUMNS = [
        "cheltenham_day_of_festival",
        "royal_ascot_day_of_festival",
        "aintree_day_of_festival",
    ]

    DISTANCE_COLUMNS = [
        "days_to_next_major_event",
        "days_since_last_major_event",
        "exp_decay_to_next_major",
        "exp_decay_since_last_major",
        "days_to_grand_national",
        "days_since_grand_national",
        "exp_decay_to_grand_national",
        "days_to_cheltenham",
        "days_since_cheltenham",
        "exp_decay_to_cheltenham",
    ]

    def __init__(
        self,
        date_column: str = "date",
        include_football: bool = True,
        cache_dir: Path | None = None,
        decay_halflife_days: float = EVENT_DECAY_HALFLIFE_DAYS,
    ) -> None:
        """Initialize the named-events transformer.

        Args:
            date_column: Name of the date column.
            include_football: Whether to include Premier League matches (from
                the football API) when checking `is_england_men_match` etc.
            cache_dir: Directory for caching API responses.
            decay_halflife_days: Half-life (days) for `exp_decay_*` features.
        """
        super().__init__()
        self.date_column = date_column
        self.include_football = include_football
        self.cache_dir = cache_dir or Path("data/external")
        self.decay_halflife_days = decay_halflife_days
        self._feature_names: list[str] = []

        load_dotenv()
        self._football_api_key = os.getenv("FOOTBALL_API_KEY", "")

    def fit(self, df: pd.DataFrame, y: pd.Series | None = None) -> Self:
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        dates = pd.to_datetime(df[self.date_column]).dt.date
        min_d, max_d = dates.min(), dates.max()
        search_start = min_d - timedelta(days=_DISTANCE_WINDOW_DAYS)
        search_end = max_d + timedelta(days=_DISTANCE_WINDOW_DAYS)
        years = range(search_start.year, search_end.year + 1)

        # ------------------------------------------------------------------
        # Build name -> {dates} index across the extended search window so
        # distance features are correct for rows near the edge of the frame.
        # ------------------------------------------------------------------
        name_to_dates = _build_name_to_dates(years)

        # England men fixtures (tournament matches only): pull via the
        # aggregator so we reuse the static calendar and don't duplicate data.
        aggregator = EventAggregator(
            cache_dir=self.cache_dir,
            football_api_key=(
                self._football_api_key if self.include_football else ""
            ),
        )
        all_events = aggregator.get_events(
            start_date=search_start,
            end_date=search_end,
            include_football=self.include_football,
        )
        england_men_dates: set[date] = set()
        rwc_dates: set[date] = set()
        ppv_boxing_dates: set[date] = set()
        six_nations_dates: set[date] = set()
        for ev in all_events:
            name = ev.get("name", "")
            if ev.get("event_type") == "football" and name.startswith("England vs "):
                england_men_dates.add(ev["date"])
            if "Rugby World Cup" in name:
                rwc_dates.add(ev["date"])
            if ev.get("event_type") == "boxing" and ev.get("importance") == "major":
                ppv_boxing_dates.add(ev["date"])
            if ev.get("event_type") == "rugby" and "Six Nations" in name:
                six_nations_dates.add(ev["date"])

        # ------------------------------------------------------------------
        # Named binary flags — initialise to 0 then set per-date.
        # ------------------------------------------------------------------
        for col in self.FLAG_COLUMNS + self.DAY_OF_FESTIVAL_COLUMNS:
            df[col] = 0

        def _flag(col: str, dates_set: set[date]) -> None:
            if not dates_set:
                return
            df[col] = dates.isin(dates_set).astype(int).values

        _flag("is_grand_national", name_to_dates.get("Grand National", set()))
        _flag("is_cheltenham_gold_cup",
              name_to_dates.get("Cheltenham Festival Gold Cup", set()))
        cheltenham_all = (
            name_to_dates.get("Cheltenham Festival Day 1", set())
            | name_to_dates.get("Cheltenham Festival Day 2", set())
            | name_to_dates.get("Cheltenham Festival Day 3", set())
            | name_to_dates.get("Cheltenham Festival Gold Cup", set())
        )
        _flag("is_cheltenham_day", cheltenham_all)
        _flag("is_cheltenham_day1",
              name_to_dates.get("Cheltenham Festival Day 1", set()))
        _flag("is_cheltenham_day2",
              name_to_dates.get("Cheltenham Festival Day 2", set()))
        _flag("is_cheltenham_day3",
              name_to_dates.get("Cheltenham Festival Day 3", set()))

        royal_ascot_all = (
            name_to_dates.get("Royal Ascot Day 1", set())
            | name_to_dates.get("Royal Ascot Day 2", set())
            | name_to_dates.get("Royal Ascot Gold Cup", set())
            | name_to_dates.get("Royal Ascot Day 4", set())
            | name_to_dates.get("Royal Ascot Day 5", set())
        )
        _flag("is_royal_ascot_day", royal_ascot_all)
        _flag("is_gold_cup_ascot",
              name_to_dates.get("Royal Ascot Gold Cup", set()))
        _flag("is_king_george_chase",
              name_to_dates.get("King George VI Chase", set()))
        _flag("is_derby_day", name_to_dates.get("Epsom Derby", set()))
        guineas_dates = (
            name_to_dates.get("2000 Guineas", set())
            | name_to_dates.get("1000 Guineas", set())
        )
        _flag("is_guineas_weekend", guineas_dates)
        _flag("is_st_leger", name_to_dates.get("St Leger", set()))
        aintree_all = (
            name_to_dates.get("Aintree Festival Day 1", set())
            | name_to_dates.get("Aintree Festival Day 2", set())
            | name_to_dates.get("Grand National", set())
        )
        _flag("is_aintree_festival", aintree_all)

        _flag("is_fa_cup_final", name_to_dates.get("FA Cup Final", set()))
        _flag("is_efl_cup_final", name_to_dates.get("EFL Cup Final", set()))
        _flag("is_champions_league_final",
              name_to_dates.get("Champions League Final", set()))
        _flag("is_england_men_match", england_men_dates)
        _flag("is_six_nations_match", six_nations_dates)
        _flag("is_rugby_world_cup_match", rwc_dates)

        _flag("is_wimbledon_final",
              name_to_dates.get("Wimbledon Final", set()))
        _flag("is_the_open_golf",
              name_to_dates.get("The Open Golf - Final Round", set()))
        ryder_cup_all = (
            name_to_dates.get("Ryder Cup - Day 1", set())
            | name_to_dates.get("Ryder Cup - Day 2", set())
            | name_to_dates.get("Ryder Cup - Day 3", set())
        )
        _flag("is_ryder_cup", ryder_cup_all)
        _flag("is_british_gp", name_to_dates.get("British Grand Prix", set()))
        _flag("is_pdc_darts_final",
              name_to_dates.get("PDC World Darts Final", set()))
        _flag("is_ppv_boxing", ppv_boxing_dates)

        # ------------------------------------------------------------------
        # Festival day-of-N — 0 when outside, 1..N inside.
        # ------------------------------------------------------------------
        cheltenham_day_of = self._day_of_festival_map(
            {year: CHELTENHAM_FESTIVAL_DATES[year]
             for year in years if year in CHELTENHAM_FESTIVAL_DATES}
        )
        royal_ascot_day_of = self._day_of_festival_map(
            {year: ROYAL_ASCOT_DATES[year]
             for year in years if year in ROYAL_ASCOT_DATES}
        )
        aintree_day_of = self._day_of_festival_map(
            {year: AINTREE_FESTIVAL_DATES[year]
             for year in years if year in AINTREE_FESTIVAL_DATES}
        )
        df["cheltenham_day_of_festival"] = dates.map(
            lambda d: cheltenham_day_of.get(d, 0)
        ).astype(int).values
        df["royal_ascot_day_of_festival"] = dates.map(
            lambda d: royal_ascot_day_of.get(d, 0)
        ).astype(int).values
        df["aintree_day_of_festival"] = dates.map(
            lambda d: aintree_day_of.get(d, 0)
        ).astype(int).values

        # ------------------------------------------------------------------
        # Distance / decay features.
        # ------------------------------------------------------------------
        major_dates: set[date] = set()
        for ev in all_events:
            if (
                ev.get("importance") == "major"
                or ev.get("name") in MAJOR_NAMED_EVENTS
            ):
                major_dates.add(ev["date"])
        major_sorted = sorted(major_dates)
        gn_sorted = sorted(name_to_dates.get("Grand National", set()))
        cheltenham_sorted = sorted(cheltenham_all)

        df["days_to_next_major_event"] = dates.map(
            lambda d: _days_to_next(d, major_sorted)
        ).astype(float).values
        df["days_since_last_major_event"] = dates.map(
            lambda d: _days_since_last(d, major_sorted)
        ).astype(float).values
        df["days_to_grand_national"] = dates.map(
            lambda d: _days_to_next(d, gn_sorted)
        ).astype(float).values
        df["days_since_grand_national"] = dates.map(
            lambda d: _days_since_last(d, gn_sorted)
        ).astype(float).values
        df["days_to_cheltenham"] = dates.map(
            lambda d: _days_to_next(d, cheltenham_sorted)
        ).astype(float).values
        df["days_since_cheltenham"] = dates.map(
            lambda d: _days_since_last(d, cheltenham_sorted)
        ).astype(float).values

        halflife = self.decay_halflife_days
        df["exp_decay_to_next_major"] = _decay(
            df["days_to_next_major_event"], halflife
        )
        df["exp_decay_since_last_major"] = _decay(
            df["days_since_last_major_event"], halflife
        )
        df["exp_decay_to_grand_national"] = _decay(
            df["days_to_grand_national"], halflife
        )
        df["exp_decay_to_cheltenham"] = _decay(
            df["days_to_cheltenham"], halflife
        )

        self._feature_names = (
            self.FLAG_COLUMNS
            + self.DAY_OF_FESTIVAL_COLUMNS
            + self.DISTANCE_COLUMNS
        )
        return df

    @staticmethod
    def _day_of_festival_map(
        festival_by_year: dict[int, tuple[date, ...]],
    ) -> dict[date, int]:
        """Flatten (year -> (d1, d2, ...)) into {date: 1-based index}."""
        out: dict[date, int] = {}
        for days in festival_by_year.values():
            for idx, d in enumerate(days, start=1):
                out[d] = idx
        return out

    def get_feature_names(self) -> list[str]:
        return self._feature_names.copy()

    def get_params(self) -> dict[str, Any]:
        return {
            "date_column": self.date_column,
            "include_football": self.include_football,
            "decay_halflife_days": self.decay_halflife_days,
        }


def _decay(days: pd.Series, halflife: float) -> pd.Series:
    """Exponential decay kernel. NaN (no event in window) -> 0.0."""
    filled = days.fillna(np.inf).astype(float)
    return np.exp(-np.log(2.0) * filled.abs() / halflife).astype(float)

"""Static event calendars for racing, tennis, boxing, and other UK sports.

Contains exact dates for major sporting events for 2023, 2024, and 2025.
Sources:
- Cheltenham Festival: https://www.cheltenhamfestival.org.uk/
- Grand National / Aintree: https://en.wikipedia.org/wiki/Grand_National
- Royal Ascot: https://www.ascot.com/
- Epsom Derby, Guineas, St Leger: BHA / Wikipedia
- Tennis Grand Slams: ATP Tour, Wikipedia
- Boxing: Sky Sports, Wikipedia
- Football finals (FA Cup, EFL Cup, Champions League): Wikipedia
- Rugby (Six Nations, Autumn Internationals): Wikipedia
- Golf (The Open, Ryder Cup): Wikipedia
- F1 (British GP): Wikipedia
- Darts (PDC World Championship): PDC / Wikipedia
- England men football fixtures (Euro 2024): UEFA

TODO(2026): Update dated dicts when 2026 fixtures are confirmed. The
`test_static_events_year_coverage` test fails loudly once `date.today()`
passes the last covered year.
"""

from datetime import date
from typing import Any


# =============================================================================
# HORSE RACING EVENTS - Exact dates by year
# =============================================================================

CHELTENHAM_FESTIVAL_DATES: dict[int, tuple[date, date, date, date]] = {
    # (Day 1, Day 2, Day 3, Gold Cup Day)
    2023: (date(2023, 3, 14), date(2023, 3, 15), date(2023, 3, 16), date(2023, 3, 17)),
    2024: (date(2024, 3, 12), date(2024, 3, 13), date(2024, 3, 14), date(2024, 3, 15)),
    2025: (date(2025, 3, 11), date(2025, 3, 12), date(2025, 3, 13), date(2025, 3, 14)),
}

GRAND_NATIONAL_DATES: dict[int, date] = {
    2023: date(2023, 4, 15),  # Saturday
    2024: date(2024, 4, 13),  # Saturday
    2025: date(2025, 4, 5),   # Saturday
}

ROYAL_ASCOT_DATES: dict[int, tuple[date, date, date, date, date]] = {
    # (Day 1, Day 2, Gold Cup Day, Day 4, Day 5)
    2023: (
        date(2023, 6, 20), date(2023, 6, 21), date(2023, 6, 22),
        date(2023, 6, 23), date(2023, 6, 24)
    ),
    2024: (
        date(2024, 6, 18), date(2024, 6, 19), date(2024, 6, 20),
        date(2024, 6, 21), date(2024, 6, 22)
    ),
    2025: (
        date(2025, 6, 17), date(2025, 6, 18), date(2025, 6, 19),
        date(2025, 6, 20), date(2025, 6, 21)
    ),
}

# King George VI Chase is always on Boxing Day (December 26)
KING_GEORGE_DATES: dict[int, date] = {
    2023: date(2023, 12, 26),
    2024: date(2024, 12, 26),
    2025: date(2025, 12, 26),
}

# Aintree Festival: 3-day meeting ending with the Grand National on Saturday.
# Values are (Thursday, Friday, Saturday-Grand-National).
AINTREE_FESTIVAL_DATES: dict[int, tuple[date, date, date]] = {
    2023: (date(2023, 4, 13), date(2023, 4, 14), date(2023, 4, 15)),
    2024: (date(2024, 4, 11), date(2024, 4, 12), date(2024, 4, 13)),
    2025: (date(2025, 4, 3), date(2025, 4, 4), date(2025, 4, 5)),
}

# Epsom Derby — always the first Saturday of June.
EPSOM_DERBY_DATES: dict[int, date] = {
    2023: date(2023, 6, 3),
    2024: date(2024, 6, 1),
    2025: date(2025, 6, 7),
}

# Guineas weekend at Newmarket — (2000 Guineas Sat, 1000 Guineas Sun).
GUINEAS_WEEKEND_DATES: dict[int, tuple[date, date]] = {
    2023: (date(2023, 5, 6), date(2023, 5, 7)),
    2024: (date(2024, 5, 4), date(2024, 5, 5)),
    2025: (date(2025, 5, 3), date(2025, 5, 4)),
}

# St Leger — mid-September Saturday at Doncaster.
ST_LEGER_DATES: dict[int, date] = {
    2023: date(2023, 9, 16),
    2024: date(2024, 9, 14),
    2025: date(2025, 9, 13),
}

# =============================================================================
# TENNIS GRAND SLAM EVENTS - Exact dates by year
# =============================================================================

AUSTRALIAN_OPEN_DATES: dict[int, tuple[date, date]] = {
    # (Start date, Final date)
    2023: (date(2023, 1, 16), date(2023, 1, 29)),
    2024: (date(2024, 1, 14), date(2024, 1, 28)),
    2025: (date(2025, 1, 12), date(2025, 1, 26)),
}

FRENCH_OPEN_DATES: dict[int, tuple[date, date]] = {
    # (Start date, Final date)
    2023: (date(2023, 5, 28), date(2023, 6, 11)),
    2024: (date(2024, 5, 26), date(2024, 6, 9)),
    2025: (date(2025, 5, 25), date(2025, 6, 8)),
}

WIMBLEDON_DATES: dict[int, tuple[date, date]] = {
    # (Start date, Final date)
    2023: (date(2023, 7, 3), date(2023, 7, 16)),
    2024: (date(2024, 7, 1), date(2024, 7, 14)),
    2025: (date(2025, 6, 30), date(2025, 7, 13)),
}

US_OPEN_DATES: dict[int, tuple[date, date]] = {
    # (Start date, Final date)
    2023: (date(2023, 8, 28), date(2023, 9, 10)),
    2024: (date(2024, 8, 26), date(2024, 9, 8)),
    2025: (date(2025, 8, 24), date(2025, 9, 7)),
}

# =============================================================================
# MAJOR BOXING EVENTS - Exact dates by year (UK-relevant heavyweight fights)
# =============================================================================

BOXING_EVENTS: dict[int, list[tuple[date, str, str]]] = {
    # (date, name, importance)
    2023: [
        (date(2023, 4, 1), "Anthony Joshua vs Jermaine Franklin", "high"),
        (date(2023, 8, 12), "Anthony Joshua vs Robert Helenius", "high"),
        (date(2023, 8, 26), "Usyk vs Dubois", "major"),
        (date(2023, 10, 28), "Tyson Fury vs Francis Ngannou", "major"),
        (date(2023, 12, 23), "Anthony Joshua vs Otto Wallin", "high"),
    ],
    2024: [
        (date(2024, 3, 8), "Anthony Joshua vs Francis Ngannou", "major"),
        (date(2024, 5, 18), "Fury vs Usyk I - Undisputed", "major"),
        (date(2024, 9, 21), "Anthony Joshua vs Daniel Dubois", "major"),
        (date(2024, 12, 21), "Fury vs Usyk II - Rematch", "major"),
    ],
    2025: [
        (date(2025, 2, 22), "Chris Eubank Jr vs Conor Benn", "high"),
        (date(2025, 7, 19), "Usyk vs Dubois 2 - Wembley", "major"),
    ],
}


# =============================================================================
# FOOTBALL — Cup finals (Premier League matchdays come from the live API)
# =============================================================================

FA_CUP_FINAL_DATES: dict[int, date] = {
    2023: date(2023, 6, 3),
    2024: date(2024, 5, 25),
    2025: date(2025, 5, 17),
}

EFL_CUP_FINAL_DATES: dict[int, date] = {
    2023: date(2023, 2, 26),
    2024: date(2024, 2, 25),
    2025: date(2025, 3, 16),
}

CHAMPIONS_LEAGUE_FINAL_DATES: dict[int, date] = {
    2023: date(2023, 6, 10),
    2024: date(2024, 6, 1),
    2025: date(2025, 5, 31),
}

# England men senior fixtures — headline tournament matches only.
# Euro 2024 group + knockout run (England reached the final).
ENGLAND_MEN_FIXTURES: dict[int, list[tuple[date, str]]] = {
    2023: [],
    2024: [
        (date(2024, 6, 16), "England vs Serbia (Euro 2024 GS)"),
        (date(2024, 6, 20), "England vs Denmark (Euro 2024 GS)"),
        (date(2024, 6, 25), "England vs Slovenia (Euro 2024 GS)"),
        (date(2024, 6, 30), "England vs Slovakia (Euro 2024 R16)"),
        (date(2024, 7, 6), "England vs Switzerland (Euro 2024 QF)"),
        (date(2024, 7, 10), "England vs Netherlands (Euro 2024 SF)"),
        (date(2024, 7, 14), "England vs Spain (Euro 2024 Final)"),
    ],
    2025: [],
}

# =============================================================================
# RUGBY — Six Nations (Feb–Mar) & Autumn Internationals (Nov).
# Only dates when England play are flagged; dates when Scotland/Wales/Ireland
# play still generate a generic Six Nations matchday event.
# =============================================================================

SIX_NATIONS_DATES: dict[int, list[date]] = {
    2023: [
        date(2023, 2, 4), date(2023, 2, 5),
        date(2023, 2, 11), date(2023, 2, 12),
        date(2023, 2, 25), date(2023, 2, 26),
        date(2023, 3, 11), date(2023, 3, 12),
        date(2023, 3, 18), date(2023, 3, 19),
    ],
    2024: [
        date(2024, 2, 2), date(2024, 2, 3), date(2024, 2, 4),
        date(2024, 2, 10), date(2024, 2, 11),
        date(2024, 2, 24), date(2024, 2, 25),
        date(2024, 3, 9), date(2024, 3, 10),
        date(2024, 3, 16),
    ],
    2025: [
        date(2025, 1, 31), date(2025, 2, 1), date(2025, 2, 2),
        date(2025, 2, 8), date(2025, 2, 9),
        date(2025, 2, 22), date(2025, 2, 23),
        date(2025, 3, 8), date(2025, 3, 9),
        date(2025, 3, 15),
    ],
}

AUTUMN_INTERNATIONALS_DATES: dict[int, list[date]] = {
    2023: [
        # Rugby World Cup 2023 (Sep–Oct) and Autumn friendlies tail
        date(2023, 11, 4), date(2023, 11, 11), date(2023, 11, 18),
    ],
    2024: [
        date(2024, 11, 2), date(2024, 11, 9),
        date(2024, 11, 16), date(2024, 11, 23),
    ],
    2025: [
        date(2025, 11, 1), date(2025, 11, 8),
        date(2025, 11, 15), date(2025, 11, 22),
    ],
}

# Rugby World Cup 2023 — England matches.
RUGBY_WORLD_CUP_ENGLAND_DATES: dict[int, list[date]] = {
    2023: [
        date(2023, 9, 9),    # England vs Argentina (pool)
        date(2023, 9, 17),   # England vs Japan
        date(2023, 10, 7),   # England vs Samoa
        date(2023, 10, 15),  # England vs Fiji (QF)
        date(2023, 10, 21),  # England vs South Africa (SF)
    ],
    2024: [],
    2025: [],
}

# =============================================================================
# GOLF — The Open (final round Sunday) and Ryder Cup.
# =============================================================================

# (Round 1 Thu, Round 4/Final Sun). Importance peaks on the final round.
THE_OPEN_DATES: dict[int, tuple[date, date]] = {
    2023: (date(2023, 7, 20), date(2023, 7, 23)),
    2024: (date(2024, 7, 18), date(2024, 7, 21)),
    2025: (date(2025, 7, 17), date(2025, 7, 20)),
}

# Ryder Cup — biennial, three days. 2023 Rome; next is 2025 NY but listed only
# when in the covered window.
RYDER_CUP_DATES: dict[int, tuple[date, date, date]] = {
    2023: (date(2023, 9, 29), date(2023, 9, 30), date(2023, 10, 1)),
}

# =============================================================================
# F1 — British Grand Prix (Silverstone, race-day Sunday).
# =============================================================================

BRITISH_GP_DATES: dict[int, date] = {
    2023: date(2023, 7, 9),
    2024: date(2024, 7, 7),
    2025: date(2025, 7, 6),
}

# =============================================================================
# DARTS — PDC World Championship final (early January, big UK betting event).
# =============================================================================

PDC_DARTS_FINAL_DATES: dict[int, date] = {
    2023: date(2023, 1, 3),
    2024: date(2024, 1, 3),
    2025: date(2025, 1, 3),
}


class StaticEventsCalendar:
    """Calendar of major sporting events with exact dates for 2023-2025.

    These events have been researched and verified with exact dates.
    """

    def __init__(self) -> None:
        """Initialize the calendar."""
        self._racing_events: dict[int, list[dict[str, Any]]] = {}
        self._tennis_events: dict[int, list[dict[str, Any]]] = {}
        self._boxing_events: dict[int, list[dict[str, Any]]] = {}

    def _generate_racing_events(self, year: int) -> list[dict[str, Any]]:
        """Generate racing events for a year.

        Uses exact dates for 2023-2025, falls back to approximations for other years.
        """
        events = []

        # Cheltenham Festival
        if year in CHELTENHAM_FESTIVAL_DATES:
            days = CHELTENHAM_FESTIVAL_DATES[year]
            events.extend([
                {"date": days[0], "name": "Cheltenham Festival Day 1",
                 "event_type": "racing", "importance": "high"},
                {"date": days[1], "name": "Cheltenham Festival Day 2",
                 "event_type": "racing", "importance": "high"},
                {"date": days[2], "name": "Cheltenham Festival Day 3",
                 "event_type": "racing", "importance": "high"},
                {"date": days[3], "name": "Cheltenham Festival Gold Cup",
                 "event_type": "racing", "importance": "major"},
            ])
        else:
            # Fallback: typically mid-March, Tuesday-Friday
            events.extend([
                {"date": date(year, 3, 12), "name": "Cheltenham Festival Day 1",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 3, 13), "name": "Cheltenham Festival Day 2",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 3, 14), "name": "Cheltenham Festival Day 3",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 3, 15), "name": "Cheltenham Festival Gold Cup",
                 "event_type": "racing", "importance": "major"},
            ])

        # Grand National
        if year in GRAND_NATIONAL_DATES:
            events.append({
                "date": GRAND_NATIONAL_DATES[year],
                "name": "Grand National",
                "event_type": "racing",
                "importance": "major",
            })
        else:
            # Fallback: first or second Saturday in April
            events.append({
                "date": date(year, 4, 6),
                "name": "Grand National",
                "event_type": "racing",
                "importance": "major",
            })

        # Royal Ascot
        if year in ROYAL_ASCOT_DATES:
            days = ROYAL_ASCOT_DATES[year]
            events.extend([
                {"date": days[0], "name": "Royal Ascot Day 1",
                 "event_type": "racing", "importance": "high"},
                {"date": days[1], "name": "Royal Ascot Day 2",
                 "event_type": "racing", "importance": "high"},
                {"date": days[2], "name": "Royal Ascot Gold Cup",
                 "event_type": "racing", "importance": "major"},
                {"date": days[3], "name": "Royal Ascot Day 4",
                 "event_type": "racing", "importance": "high"},
                {"date": days[4], "name": "Royal Ascot Day 5",
                 "event_type": "racing", "importance": "high"},
            ])
        else:
            # Fallback: typically third week of June, Tuesday-Saturday
            events.extend([
                {"date": date(year, 6, 18), "name": "Royal Ascot Day 1",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 6, 19), "name": "Royal Ascot Day 2",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 6, 20), "name": "Royal Ascot Gold Cup",
                 "event_type": "racing", "importance": "major"},
                {"date": date(year, 6, 21), "name": "Royal Ascot Day 4",
                 "event_type": "racing", "importance": "high"},
                {"date": date(year, 6, 22), "name": "Royal Ascot Day 5",
                 "event_type": "racing", "importance": "high"},
            ])

        # King George VI Chase - always Boxing Day
        events.append({
            "date": date(year, 12, 26),
            "name": "King George VI Chase",
            "event_type": "racing",
            "importance": "high",
        })

        # Aintree Festival — Day 1/2 (Thu/Fri) in addition to Grand National.
        if year in AINTREE_FESTIVAL_DATES:
            thu, fri, _sat = AINTREE_FESTIVAL_DATES[year]
            events.extend([
                {"date": thu, "name": "Aintree Festival Day 1",
                 "event_type": "racing", "importance": "high"},
                {"date": fri, "name": "Aintree Festival Day 2",
                 "event_type": "racing", "importance": "high"},
            ])

        # Epsom Derby — first Saturday of June.
        if year in EPSOM_DERBY_DATES:
            events.append({
                "date": EPSOM_DERBY_DATES[year],
                "name": "Epsom Derby",
                "event_type": "racing",
                "importance": "major",
            })

        # Guineas weekend at Newmarket.
        if year in GUINEAS_WEEKEND_DATES:
            sat, sun = GUINEAS_WEEKEND_DATES[year]
            events.extend([
                {"date": sat, "name": "2000 Guineas",
                 "event_type": "racing", "importance": "high"},
                {"date": sun, "name": "1000 Guineas",
                 "event_type": "racing", "importance": "high"},
            ])

        # St Leger — mid-September.
        if year in ST_LEGER_DATES:
            events.append({
                "date": ST_LEGER_DATES[year],
                "name": "St Leger",
                "event_type": "racing",
                "importance": "high",
            })

        return events

    def _generate_tennis_events(self, year: int) -> list[dict[str, Any]]:
        """Generate tennis Grand Slam events for a year.

        Uses exact dates for 2023-2025, falls back to approximations for other years.
        """
        events = []

        # Australian Open
        if year in AUSTRALIAN_OPEN_DATES:
            start, final = AUSTRALIAN_OPEN_DATES[year]
        else:
            start, final = date(year, 1, 15), date(year, 1, 28)
        events.extend([
            {"date": start, "name": "Australian Open Start",
             "event_type": "tennis", "importance": "medium"},
            {"date": final, "name": "Australian Open Final",
             "event_type": "tennis", "importance": "high"},
        ])

        # French Open
        if year in FRENCH_OPEN_DATES:
            start, final = FRENCH_OPEN_DATES[year]
        else:
            start, final = date(year, 5, 26), date(year, 6, 9)
        events.extend([
            {"date": start, "name": "French Open Start",
             "event_type": "tennis", "importance": "medium"},
            {"date": final, "name": "French Open Final",
             "event_type": "tennis", "importance": "high"},
        ])

        # Wimbledon
        if year in WIMBLEDON_DATES:
            start, final = WIMBLEDON_DATES[year]
        else:
            start, final = date(year, 7, 1), date(year, 7, 14)
        events.extend([
            {"date": start, "name": "Wimbledon Start",
             "event_type": "tennis", "importance": "high"},
            {"date": final, "name": "Wimbledon Final",
             "event_type": "tennis", "importance": "major"},
        ])

        # US Open
        if year in US_OPEN_DATES:
            start, final = US_OPEN_DATES[year]
        else:
            start, final = date(year, 8, 26), date(year, 9, 8)
        events.extend([
            {"date": start, "name": "US Open Start",
             "event_type": "tennis", "importance": "medium"},
            {"date": final, "name": "US Open Final",
             "event_type": "tennis", "importance": "high"},
        ])

        return events

    def _generate_boxing_events(self, year: int) -> list[dict[str, Any]]:
        """Generate major boxing events for a year.

        Uses exact dates for 2023-2025 (UK-relevant heavyweight fights).
        Falls back to placeholder dates for other years.
        """
        if year in BOXING_EVENTS:
            return [
                {
                    "date": event_date,
                    "name": name,
                    "event_type": "boxing",
                    "importance": importance,
                }
                for event_date, name, importance in BOXING_EVENTS[year]
            ]
        else:
            # Fallback: placeholder seasonal events
            return [
                {"date": date(year, 3, 9), "name": "Major Boxing Event (Spring)",
                 "event_type": "boxing", "importance": "high"},
                {"date": date(year, 6, 1), "name": "Major Boxing Event (Summer)",
                 "event_type": "boxing", "importance": "high"},
                {"date": date(year, 9, 21), "name": "Major Boxing Event (Autumn)",
                 "event_type": "boxing", "importance": "high"},
                {"date": date(year, 12, 21), "name": "Major Boxing Event (Winter)",
                 "event_type": "boxing", "importance": "high"},
            ]

    def _generate_football_major_events(
        self, year: int
    ) -> list[dict[str, Any]]:
        """Cup finals (FA Cup, EFL Cup, Champions League)."""
        events: list[dict[str, Any]] = []
        if year in FA_CUP_FINAL_DATES:
            events.append({
                "date": FA_CUP_FINAL_DATES[year],
                "name": "FA Cup Final",
                "event_type": "football",
                "importance": "major",
            })
        if year in EFL_CUP_FINAL_DATES:
            events.append({
                "date": EFL_CUP_FINAL_DATES[year],
                "name": "EFL Cup Final",
                "event_type": "football",
                "importance": "high",
            })
        if year in CHAMPIONS_LEAGUE_FINAL_DATES:
            events.append({
                "date": CHAMPIONS_LEAGUE_FINAL_DATES[year],
                "name": "Champions League Final",
                "event_type": "football",
                "importance": "major",
            })
        for match_date, name in ENGLAND_MEN_FIXTURES.get(year, []):
            # Knockout stages flagged as major; group stage as high.
            is_knockout = any(
                tag in name for tag in ("R16", "QF", "SF", "Final")
            )
            events.append({
                "date": match_date,
                "name": name,
                "event_type": "football",
                "importance": "major" if is_knockout else "high",
            })
        return events

    def _generate_rugby_events(self, year: int) -> list[dict[str, Any]]:
        """Six Nations, Autumn Internationals, Rugby World Cup (England)."""
        events: list[dict[str, Any]] = []
        for match_date in SIX_NATIONS_DATES.get(year, []):
            events.append({
                "date": match_date,
                "name": "Six Nations matchday",
                "event_type": "rugby",
                "importance": "high",
            })
        for match_date in AUTUMN_INTERNATIONALS_DATES.get(year, []):
            events.append({
                "date": match_date,
                "name": "Autumn Internationals matchday",
                "event_type": "rugby",
                "importance": "medium",
            })
        for match_date in RUGBY_WORLD_CUP_ENGLAND_DATES.get(year, []):
            events.append({
                "date": match_date,
                "name": "Rugby World Cup - England match",
                "event_type": "rugby",
                "importance": "major",
            })
        return events

    def _generate_golf_events(self, year: int) -> list[dict[str, Any]]:
        """The Open Championship + Ryder Cup (when scheduled)."""
        events: list[dict[str, Any]] = []
        if year in THE_OPEN_DATES:
            thu, sun = THE_OPEN_DATES[year]
            events.extend([
                {"date": thu, "name": "The Open Golf - Round 1",
                 "event_type": "golf", "importance": "medium"},
                {"date": sun, "name": "The Open Golf - Final Round",
                 "event_type": "golf", "importance": "major"},
            ])
        if year in RYDER_CUP_DATES:
            d1, d2, d3 = RYDER_CUP_DATES[year]
            events.extend([
                {"date": d1, "name": "Ryder Cup - Day 1",
                 "event_type": "golf", "importance": "high"},
                {"date": d2, "name": "Ryder Cup - Day 2",
                 "event_type": "golf", "importance": "high"},
                {"date": d3, "name": "Ryder Cup - Day 3",
                 "event_type": "golf", "importance": "major"},
            ])
        return events

    def _generate_motorsport_events(
        self, year: int
    ) -> list[dict[str, Any]]:
        """British Grand Prix (race-day Sunday)."""
        if year in BRITISH_GP_DATES:
            return [{
                "date": BRITISH_GP_DATES[year],
                "name": "British Grand Prix",
                "event_type": "motorsport",
                "importance": "high",
            }]
        return []

    def _generate_darts_events(self, year: int) -> list[dict[str, Any]]:
        """PDC World Darts Championship final (major UK betting event)."""
        if year in PDC_DARTS_FINAL_DATES:
            return [{
                "date": PDC_DARTS_FINAL_DATES[year],
                "name": "PDC World Darts Final",
                "event_type": "darts",
                "importance": "major",
            }]
        return []

    def get_racing_events(self, year: int) -> list[dict[str, Any]]:
        """Get horse racing events for a year.

        Args:
            year: Year to get events for.

        Returns:
            List of racing events.
        """
        if year not in self._racing_events:
            self._racing_events[year] = self._generate_racing_events(year)
        return self._racing_events[year]

    def get_tennis_events(self, year: int) -> list[dict[str, Any]]:
        """Get tennis events for a year.

        Args:
            year: Year to get events for.

        Returns:
            List of tennis events.
        """
        if year not in self._tennis_events:
            self._tennis_events[year] = self._generate_tennis_events(year)
        return self._tennis_events[year]

    def get_boxing_events(self, year: int) -> list[dict[str, Any]]:
        """Get boxing/UFC events for a year.

        Args:
            year: Year to get events for.

        Returns:
            List of boxing events.
        """
        if year not in self._boxing_events:
            self._boxing_events[year] = self._generate_boxing_events(year)
        return self._boxing_events[year]

    def get_football_major_events(self, year: int) -> list[dict[str, Any]]:
        """Cup finals and England men headline matches."""
        return self._generate_football_major_events(year)

    def get_rugby_events(self, year: int) -> list[dict[str, Any]]:
        """Six Nations, Autumn Internationals, Rugby World Cup."""
        return self._generate_rugby_events(year)

    def get_golf_events(self, year: int) -> list[dict[str, Any]]:
        """The Open + Ryder Cup when scheduled."""
        return self._generate_golf_events(year)

    def get_motorsport_events(self, year: int) -> list[dict[str, Any]]:
        """British Grand Prix."""
        return self._generate_motorsport_events(year)

    def get_darts_events(self, year: int) -> list[dict[str, Any]]:
        """PDC World Darts final."""
        return self._generate_darts_events(year)

    def get_all_events(self, year: int) -> list[dict[str, Any]]:
        """Get all static events for a year.

        Args:
            year: Year to get events for.

        Returns:
            List of all events sorted by date.
        """
        events = (
            self.get_racing_events(year)
            + self.get_tennis_events(year)
            + self.get_boxing_events(year)
            + self.get_football_major_events(year)
            + self.get_rugby_events(year)
            + self.get_golf_events(year)
            + self.get_motorsport_events(year)
            + self.get_darts_events(year)
        )
        return sorted(events, key=lambda x: x["date"])

    def get_events_in_range(
        self, start_date: date, end_date: date
    ) -> list[dict[str, Any]]:
        """Get all events in a date range.

        Args:
            start_date: Start of range.
            end_date: End of range.

        Returns:
            List of events in range.
        """
        events = []
        for year in range(start_date.year, end_date.year + 1):
            for event in self.get_all_events(year):
                if start_date <= event["date"] <= end_date:
                    events.append(event)
        return sorted(events, key=lambda x: x["date"])

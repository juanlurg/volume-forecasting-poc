"""Event aggregator combining all event sources."""

from datetime import date
from pathlib import Path
from typing import Any

from volume_forecast.external_data.football import FootballClient
from volume_forecast.external_data.holidays import UKHolidaysClient
from volume_forecast.external_data.static_events import StaticEventsCalendar


class EventAggregator:
    """Aggregates events from all sources into a unified calendar."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        football_api_key: str = "",
    ) -> None:
        """Initialize the aggregator.

        Args:
            cache_dir: Cache directory for API responses.
            football_api_key: API key for football-data.org.
        """
        self.cache_dir = cache_dir or Path("data/external")
        self.holidays_client = UKHolidaysClient(cache_dir=self.cache_dir)
        self.football_client = FootballClient(
            api_key=football_api_key, cache_dir=self.cache_dir
        )
        self.static_calendar = StaticEventsCalendar()

    def get_events(
        self,
        start_date: date,
        end_date: date,
        include_holidays: bool = True,
        include_football: bool = True,
        include_racing: bool = True,
        include_tennis: bool = True,
        include_boxing: bool = True,
        include_rugby: bool = True,
        include_golf: bool = True,
        include_motorsport: bool = True,
        include_darts: bool = True,
    ) -> list[dict[str, Any]]:
        """Get all events in a date range.

        Args:
            start_date: Start of range.
            end_date: End of range.
            include_holidays: Include UK bank holidays.
            include_football: Include football matches (API + cup finals).
            include_racing: Include horse racing events.
            include_tennis: Include tennis Grand Slams.
            include_boxing: Include boxing/UFC events.
            include_rugby: Include rugby (Six Nations, Autumn Ints, RWC).
            include_golf: Include golf (The Open, Ryder Cup).
            include_motorsport: Include motorsport (British GP).
            include_darts: Include darts (PDC World Final).

        Returns:
            List of events sorted by date.
        """
        events: list[dict[str, Any]] = []

        # UK Bank Holidays
        if include_holidays:
            try:
                holidays = self.holidays_client.get_holidays_in_range(
                    start_date, end_date
                )
                events.extend(holidays)
            except Exception:
                pass  # Continue without holidays if fetch fails

        # Football matches
        if include_football:
            try:
                pl_matches = self.football_client.get_premier_league_matches(
                    start_date, end_date
                )
                events.extend(pl_matches)
            except Exception:
                pass  # Continue without football if fetch fails

        # Static events — now covers racing, tennis, boxing, football finals,
        # rugby, golf, motorsport, darts. Filter by type flags.
        type_to_flag = {
            "racing": include_racing,
            "tennis": include_tennis,
            "boxing": include_boxing,
            "football": include_football,
            "rugby": include_rugby,
            "golf": include_golf,
            "motorsport": include_motorsport,
            "darts": include_darts,
        }
        static_events = self.static_calendar.get_events_in_range(
            start_date, end_date
        )
        for event in static_events:
            if type_to_flag.get(event["event_type"], False):
                events.append(event)

        # Sort by date and deduplicate
        events = sorted(events, key=lambda x: (x["date"], x["name"]))
        return events

    def get_events_for_date(self, target_date: date) -> list[dict[str, Any]]:
        """Get all events for a specific date.

        Args:
            target_date: Date to get events for.

        Returns:
            List of events on that date.
        """
        return self.get_events(target_date, target_date)

    def has_major_event(self, target_date: date) -> bool:
        """Check if a date has a major event.

        Args:
            target_date: Date to check.

        Returns:
            True if there's a major event.
        """
        events = self.get_events_for_date(target_date)
        return any(e.get("importance") == "major" for e in events)

    def get_max_importance(self, target_date: date) -> str:
        """Get the maximum event importance for a date.

        Args:
            target_date: Date to check.

        Returns:
            Maximum importance level or "none".
        """
        events = self.get_events_for_date(target_date)
        if not events:
            return "none"

        importance_order = ["low", "medium", "high", "major"]
        max_importance = "low"
        for event in events:
            imp = event.get("importance", "low")
            if importance_order.index(imp) > importance_order.index(max_importance):
                max_importance = imp
        return max_importance

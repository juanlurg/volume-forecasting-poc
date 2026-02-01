"""Tests for external data module."""

from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


class TestBaseAPIClient:
    """Test suite for base API client."""

    def test_cache_path_created(self, tmp_path: Path) -> None:
        """Cache directory should be created if it doesn't exist."""
        from volume_forecast.external_data.base import BaseAPIClient

        cache_dir = tmp_path / "cache"
        client = BaseAPIClient(cache_dir=cache_dir)
        assert cache_dir.exists()

    def test_get_cached_returns_none_when_no_cache(self, tmp_path: Path) -> None:
        """get_cached should return None when no cache exists."""
        from volume_forecast.external_data.base import BaseAPIClient

        client = BaseAPIClient(cache_dir=tmp_path)
        result = client.get_cached("nonexistent_key")
        assert result is None

    def test_save_and_get_cached(self, tmp_path: Path) -> None:
        """Should be able to save and retrieve cached data."""
        from volume_forecast.external_data.base import BaseAPIClient

        client = BaseAPIClient(cache_dir=tmp_path)
        test_data = {"key": "value", "numbers": [1, 2, 3]}

        client.save_to_cache("test_key", test_data)
        result = client.get_cached("test_key")

        assert result == test_data


class TestUKHolidaysClient:
    """Test suite for UK holidays client."""

    def test_parse_holiday_response(self) -> None:
        """Should parse UK government API response correctly."""
        from volume_forecast.external_data.holidays import UKHolidaysClient

        mock_response = {
            "england-and-wales": {
                "events": [
                    {"title": "New Year's Day", "date": "2024-01-01"},
                    {"title": "Good Friday", "date": "2024-03-29"},
                ]
            }
        }

        client = UKHolidaysClient()
        holidays = client._parse_response(mock_response)

        assert len(holidays) == 2
        assert holidays[0]["date"] == date(2024, 1, 1)
        assert holidays[0]["name"] == "New Year's Day"
        assert holidays[0]["event_type"] == "holiday"

    def test_is_holiday(self) -> None:
        """Should correctly identify holiday dates."""
        from volume_forecast.external_data.holidays import UKHolidaysClient

        client = UKHolidaysClient()
        # Mock the holidays data
        client._holidays = [
            {"date": date(2024, 1, 1), "name": "New Year's Day"},
            {"date": date(2024, 12, 25), "name": "Christmas Day"},
        ]

        assert client.is_holiday(date(2024, 1, 1)) is True
        assert client.is_holiday(date(2024, 6, 15)) is False


class TestFootballClient:
    """Test suite for football events client."""

    def test_determine_importance_champions_league_final(self) -> None:
        """Champions League final should be major importance."""
        from volume_forecast.external_data.football import FootballClient

        client = FootballClient()
        importance = client._determine_importance(
            competition="UEFA Champions League",
            stage="FINAL",
            home_team="Real Madrid",
            away_team="Liverpool",
        )
        assert importance == "major"

    def test_determine_importance_premier_league_regular(self) -> None:
        """Regular PL match should be medium importance."""
        from volume_forecast.external_data.football import FootballClient

        client = FootballClient()
        importance = client._determine_importance(
            competition="Premier League",
            stage="REGULAR_SEASON",
            home_team="Bournemouth",
            away_team="Brentford",
        )
        assert importance == "medium"

    def test_determine_importance_big_six_match(self) -> None:
        """Big six match should be high importance."""
        from volume_forecast.external_data.football import FootballClient

        client = FootballClient()
        importance = client._determine_importance(
            competition="Premier League",
            stage="REGULAR_SEASON",
            home_team="Manchester United",
            away_team="Liverpool",
        )
        assert importance == "high"


class TestStaticEventsCalendar:
    """Test suite for static events calendar."""

    def test_get_racing_events_2024(self) -> None:
        """Should return major racing events for 2024."""
        from volume_forecast.external_data.static_events import StaticEventsCalendar

        calendar = StaticEventsCalendar()
        events = calendar.get_racing_events(2024)

        # Should have Cheltenham, Grand National, Royal Ascot
        event_names = [e["name"] for e in events]
        assert any("Cheltenham" in name for name in event_names)
        assert any("Grand National" in name for name in event_names)
        assert any("Ascot" in name for name in event_names)

    def test_get_tennis_events(self) -> None:
        """Should return 4 Grand Slam events (with start and final dates)."""
        from volume_forecast.external_data.static_events import StaticEventsCalendar

        calendar = StaticEventsCalendar()
        events = calendar.get_tennis_events(2024)

        assert len(events) == 8  # 4 Grand Slams with start and final
        event_names = [e["name"] for e in events]
        assert any("Wimbledon" in name for name in event_names)

    def test_get_all_events_in_range(self) -> None:
        """Should return all events in a date range."""
        from volume_forecast.external_data.static_events import StaticEventsCalendar

        calendar = StaticEventsCalendar()
        events = calendar.get_events_in_range(
            date(2024, 3, 1),
            date(2024, 3, 31),
        )

        # March should have Cheltenham
        assert any("Cheltenham" in e["name"] for e in events)


class TestEventAggregator:
    """Test suite for event aggregator."""

    def test_aggregates_all_event_types(self, tmp_path: Path) -> None:
        """Should aggregate events from all sources."""
        from volume_forecast.external_data.aggregator import EventAggregator

        aggregator = EventAggregator(cache_dir=tmp_path)
        events = aggregator.get_events(
            start_date=date(2024, 3, 1),
            end_date=date(2024, 3, 31),
            include_football=False,  # Skip API call in test
        )

        # Should have racing (Cheltenham) and holiday events
        event_types = {e["event_type"] for e in events}
        assert "racing" in event_types or "holiday" in event_types

    def test_events_sorted_by_date(self, tmp_path: Path) -> None:
        """Events should be sorted by date."""
        from volume_forecast.external_data.aggregator import EventAggregator

        aggregator = EventAggregator(cache_dir=tmp_path)
        events = aggregator.get_events(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
            include_football=False,
        )

        dates = [e["date"] for e in events]
        assert dates == sorted(dates)


class TestWeatherClient:
    """Test suite for weather client."""

    def test_init_creates_cache_dir(self, tmp_path: Path) -> None:
        from volume_forecast.external_data.weather import WeatherClient

        cache_dir = tmp_path / "weather_cache"
        client = WeatherClient(cache_dir=cache_dir)
        assert cache_dir.exists()

    def test_fetch_weather_uses_cache(self, tmp_path: Path) -> None:
        from volume_forecast.external_data.weather import WeatherClient

        client = WeatherClient(cache_dir=tmp_path)
        # Pre-populate cache
        cache_key = "weather_2024-01-01_2024-01-07"
        records = [
            {"date": "2024-01-01", "temperature": 5.0, "rainfall_mm": 1.2},
            {"date": "2024-01-02", "temperature": 6.0, "rainfall_mm": 0.0},
        ]
        client.save_to_cache(cache_key, {"records": records})

        result = client.fetch_weather(date(2024, 1, 1), date(2024, 1, 7))
        assert len(result) == 2
        assert result[0]["temperature"] == 5.0

"""Weather data client using Open-Meteo API."""

from datetime import date
from pathlib import Path

from volume_forecast.external_data.base import BaseAPIClient


class WeatherClient(BaseAPIClient):
    """Client for fetching historical weather data from Open-Meteo API.

    Uses the free Open-Meteo archive API (no key needed) to fetch
    daily temperature and precipitation data for London.
    """

    BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
    LONDON_LAT = 51.5
    LONDON_LON = -0.12

    def __init__(
        self,
        cache_dir: Path | None = None,
        cache_ttl_hours: int = 168,  # 1 week for historical data
    ) -> None:
        super().__init__(cache_dir=cache_dir, cache_ttl_hours=cache_ttl_hours)

    def fetch_weather(
        self, start_date: date, end_date: date
    ) -> list[dict]:
        """Fetch daily weather data for London.

        Args:
            start_date: Start date.
            end_date: End date.

        Returns:
            List of dicts with keys: date, temperature, rainfall_mm.
        """
        cache_key = f"weather_{start_date.isoformat()}_{end_date.isoformat()}"
        cached = self.get_cached(cache_key)
        if cached is not None:
            return cached["records"]

        params = {
            "latitude": self.LONDON_LAT,
            "longitude": self.LONDON_LON,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": "temperature_2m_max,precipitation_sum",
            "timezone": "Europe/London",
        }

        data = self.fetch(self.BASE_URL, params=params)
        daily = data.get("daily", {})

        dates = daily.get("time", [])
        temps = daily.get("temperature_2m_max", [])
        precip = daily.get("precipitation_sum", [])

        records = []
        for i, d in enumerate(dates):
            records.append({
                "date": d,
                "temperature": temps[i] if i < len(temps) else None,
                "rainfall_mm": precip[i] if i < len(precip) else None,
            })

        self.save_to_cache(cache_key, {"records": records})
        return records

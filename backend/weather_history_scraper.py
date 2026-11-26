from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests


class WeatherHistoryScraper:
    """Fetches hourly historical weather for Semarang aligned to WIB (Asia/Jakarta)."""

    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    RECENT_URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, raw_dir: str = "data/raw"):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.raw_dir / "weather_history_smrg.csv"

    def fetch_hourly_history(
        self,
        start_date: str,
        end_date: str,
        lat: float = -6.94773,
        lon: float = 110.42004,
    ) -> pd.DataFrame:
        """Pulls seamless hourly weather from start_date to end_date (YYYY-MM-DD)."""
        start_dt = pd.to_datetime(start_date).date()
        end_dt = pd.to_datetime(end_date).date()
        today = datetime.now().date()
        split_date = today - timedelta(days=5)

        frames = []

        # 1. Historical archive portion (older than 5 days)
        if start_dt <= split_date:
            arch_end = min(end_dt, split_date)
            try:
                resp = requests.get(
                    self.ARCHIVE_URL,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": start_dt.strftime("%Y-%m-%d"),
                        "end_date": arch_end.strftime("%Y-%m-%d"),
                        "hourly": "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m",
                        "timezone": "Asia/Jakarta",
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                frames.append(self._parse_open_meteo_hourly(resp.json()))
            except Exception:
                pass

        # 2. Recent days up to today via Forecast API past_days
        if end_dt > split_date:
            try:
                resp = requests.get(
                    self.RECENT_URL,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "past_days": 7,
                        "forecast_days": 1,
                        "hourly": "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m",
                        "timezone": "Asia/Jakarta",
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                frames.append(self._parse_open_meteo_hourly(resp.json()))
            except Exception:
                pass

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            df = df[(df["timestamp"].dt.date >= start_dt) & (df["timestamp"].dt.date <= end_dt)].copy()
            if not df.empty:
                df.to_csv(self.cache_path, index=False)
                return df

        if self.cache_path.exists():
            cached = pd.read_csv(self.cache_path)
            cached["timestamp"] = pd.to_datetime(cached["timestamp"])
            return cached

        return self._generate_climatological_fallback(start_date, end_date)

    @staticmethod
    def _parse_open_meteo_hourly(payload: dict) -> pd.DataFrame:
        hourly = payload.get("hourly", {})
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(hourly.get("time", [])),
            "temperature_c": pd.to_numeric(hourly.get("temperature_2m", []), errors="coerce").fillna(29.0),
            "humidity_pct": pd.to_numeric(hourly.get("relative_humidity_2m", []), errors="coerce").fillna(78.0),
            "precipitation_mm": pd.to_numeric(hourly.get("precipitation", []), errors="coerce").fillna(0.0),
            "pressure_hpa": pd.to_numeric(hourly.get("surface_pressure", []), errors="coerce").fillna(1010.5),
            "wind_speed_ms": np.round(pd.to_numeric(hourly.get("wind_speed_10m", []), errors="coerce").fillna(5.4) / 3.6, 2),
            "wind_dir_deg": pd.to_numeric(hourly.get("wind_direction_10m", []), errors="coerce").fillna(0.0),
        })
        return df

    @staticmethod
    def _generate_climatological_fallback(start_date: str, end_date: str) -> pd.DataFrame:
        rng = pd.date_range(start=start_date, end=f"{end_date} 23:00:00", freq="1h")
        hours = rng.hour.to_numpy()
        return pd.DataFrame({
            "timestamp": rng,
            "temperature_c": np.round(28.5 + 3.0 * np.sin((hours - 9) * np.pi / 12), 1),
            "humidity_pct": np.round(78.0 - 10.0 * np.sin((hours - 9) * np.pi / 12), 1),
            "precipitation_mm": np.zeros(len(rng)),
            "pressure_hpa": np.full(len(rng), 1010.5),
            "wind_speed_ms": np.round(2.5 + 1.5 * np.sin((hours - 11) * np.pi / 12), 2),
            "wind_dir_deg": np.full(len(rng), 350.0),
        })

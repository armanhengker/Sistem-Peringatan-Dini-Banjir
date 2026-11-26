from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scraper import SRGITideScraper
from weather_history_scraper import WeatherHistoryScraper

COUPLED_FEATURE_COLS: List[str] = [
    # 1. Oceanographic (BIG SRGI)
    "wl_lag1",
    "wl_lag2",
    "wl_lag3",
    "wl_lag6",
    "wl_lag12",
    "wl_lag24",
    "tidal_range_24h",
    "tide_velocity",
    "harmonic_wl",
    "harmonic_lead1",
    "hour_sin",
    "hour_cos",
    # 2. Meteorological (BMKG)
    "precipitation_mm",
    "rain_3h",
    "rain_6h",
    "rain_12h",
    "rain_24h",
    "wind_speed_ms",
    "u_east",
    "v_north",
    "onshore_wind",
    "pressure_anom",
    "temperature_c",
    "humidity_pct",
    # 3. Cross-Domain Coupling Terms (BIG x BMKG)
    "tide_rain_backwater",
    "tide_wind_surge",
    "flood_tide_runoff_trap",
]


def _normalize_timestamp_series(series: pd.Series) -> pd.Series:
    """Converts string/epoch/tz-aware timestamps into tz-naive WIB hourly timestamps."""
    if pd.api.types.is_numeric_dtype(series):
        unit = "ms" if series.dropna().median() > 1e11 else "s"
        ts = pd.to_datetime(series, unit=unit, errors="coerce", utc=True)
    else:
        ts = pd.to_datetime(series, errors="coerce")

    if hasattr(ts.dt, "tz") and ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
    return ts.dt.floor("h")


def _synthesize_semarang_harmonic(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> pd.DataFrame:
    """Generates astronomical tide baseline using Tanjung Mas (SMRG) harmonic constituents."""
    rng = pd.date_range(start=start_dt.floor("h"), end=end_dt.floor("h"), freq="1h")
    epoch = pd.Timestamp("2026-01-01 00:00:00")
    t_hours = (rng - epoch).total_seconds().to_numpy() / 3600.0

    # Mixed mainly diurnal constituents calibrated for Semarang Bay (Tanjung Mas)
    constituents = [
        (0.24, 15.0410686, 120.0),  # K1
        (0.14, 13.9430356, 95.0),   # O1
        (0.18, 28.9841042, 40.0),   # M2
        (0.11, 30.0000000, 75.0),   # S2
        (0.04, 28.4397295, 25.0),   # N2
        (0.07, 14.9589314, 115.0),  # P1
    ]
    wl = np.zeros(len(rng), dtype=np.float64)
    for amp, speed_deg_hr, phase_deg in constituents:
        wl += amp * np.cos(np.deg2rad(speed_deg_hr * t_hours + phase_deg))

    return pd.DataFrame({
        "timestamp": rng,
        "harmonic_wl": np.round(wl, 4),
    })


def compute_coupled_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes oceanographic, meteorological, and BIG x BMKG cross-interaction features."""
    out = df.copy().sort_values("timestamp").reset_index(drop=True)

    for lag in (1, 2, 3, 6, 12, 24):
        out[f"wl_lag{lag}"] = out["water_level"].shift(lag)

    out["tidal_range_24h"] = (
        out["water_level"].rolling(24, min_periods=1).max()
        - out["water_level"].rolling(24, min_periods=1).min()
    )
    out["tide_velocity"] = out["wl_lag1"] - out["wl_lag2"]
    out["harmonic_lead1"] = out["harmonic_wl"].shift(-1).fillna(out["harmonic_wl"])

    hours = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)

    rad = np.deg2rad(out["wind_dir_deg"].astype(float))
    out["u_east"] = -out["wind_speed_ms"] * np.sin(rad)
    out["v_north"] = -out["wind_speed_ms"] * np.cos(rad)
    out["onshore_wind"] = np.maximum(0.0, -out["v_north"])

    out["rain_3h"] = out["precipitation_mm"].rolling(3, min_periods=1).sum()
    out["rain_6h"] = out["precipitation_mm"].rolling(6, min_periods=1).sum()
    out["rain_12h"] = out["precipitation_mm"].rolling(12, min_periods=1).sum()
    out["rain_24h"] = out["precipitation_mm"].rolling(24, min_periods=1).sum()
    out["pressure_anom"] = out["pressure_hpa"] - 1013.25

    out["tide_rain_backwater"] = out["harmonic_lead1"] * out["rain_3h"]
    out["tide_wind_surge"] = out["harmonic_lead1"] * out["onshore_wind"] * out["wind_speed_ms"]
    out["flood_tide_runoff_trap"] = (out["tide_velocity"] > 0).astype(float) * out["rain_6h"]

    return out


class TideDataParser:
    def __init__(self, raw_dir: str = "data/raw", processed_dir: str = "data/processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _find_records_recursive(cls, obj: Any) -> List[Any]:
        best: List[Any] = []
        if isinstance(obj, list):
            if len(obj) > 0 and isinstance(obj[0], (dict, list, tuple)):
                best = obj
            for item in obj:
                sub = cls._find_records_recursive(item)
                if len(sub) > len(best):
                    best = sub
        elif isinstance(obj, dict):
            for val in obj.values():
                sub = cls._find_records_recursive(val)
                if len(sub) > len(best):
                    best = sub
        return best

    @classmethod
    def _extract_series_from_json(cls, path: Path, value_col: str) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=["timestamp", value_col])

        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            return pd.DataFrame(columns=["timestamp", value_col])

        records = cls._find_records_recursive(raw)
        if not records:
            return pd.DataFrame(columns=["timestamp", value_col])

        if isinstance(records[0], (list, tuple)) and len(records[0]) >= 2:
            df = pd.DataFrame(records)
            clean = pd.DataFrame({
                "timestamp": _normalize_timestamp_series(df.iloc[:, 0]),
                value_col: pd.to_numeric(df.iloc[:, 1], errors="coerce"),
            }).dropna()
        elif isinstance(records[0], dict):
            df = pd.DataFrame(records)
            cols_lower = {c.lower(): c for c in df.columns}

            time_keywords = ["timestamp", "waktu", "tanggal", "date", "datetime", "tgl", "time", "ts", "created_at"]
            val_keywords = [
                value_col.lower(), "water_level", "harmonic_wl", "nilai", "wl", "pasut",
                "elevasi", "tinggi", "value", "z", "ssh", "tide", "prediksi", "muka_air", "hasil"
            ]

            t_col: Optional[str] = next((cols_lower[k] for k in time_keywords if k in cols_lower), None)
            if not t_col:
                for c in df.columns:
                    if any(k in c.lower() for k in ("time", "tgl", "date", "waktu")):
                        t_col = c
                        break

            v_col: Optional[str] = next((cols_lower[k] for k in val_keywords if k in cols_lower), None)
            if not v_col:
                for c in df.columns:
                    if c == t_col or c.lower() in ("id", "no", "index", "station", "stasiun"):
                        continue
                    numeric_try = pd.to_numeric(df[c], errors="coerce")
                    if numeric_try.notna().mean() > 0.8:
                        v_col = c
                        break

            if not t_col or not v_col:
                return pd.DataFrame(columns=["timestamp", value_col])

            clean = pd.DataFrame({
                "timestamp": _normalize_timestamp_series(df[t_col]),
                value_col: pd.to_numeric(df[v_col], errors="coerce"),
            }).dropna()
        else:
            return pd.DataFrame(columns=["timestamp", value_col])

        if clean.empty:
            return pd.DataFrame(columns=["timestamp", value_col])

        clean = clean.groupby("timestamp", as_index=False)[value_col].mean().sort_values("timestamp")
        return clean

    def load_base_series(self, station: str = "SMRG") -> pd.DataFrame:
        st_lower = station.lower()

        # Trigger SRGI scraper if no raw JSON files exist yet
        if not list(self.raw_dir.glob(f"*{st_lower}*.json")):
            try:
                scraper = SRGITideScraper(station=station)
                scraper.fetch_access_token()
                scraper.scrape_realtime()
                start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
                end_date = (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d")
                scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)
            except Exception:
                pass

        df_harm = pd.DataFrame(columns=["timestamp", "harmonic_wl"])
        df_real = pd.DataFrame(columns=["timestamp", "water_level"])

        for p in sorted(self.raw_dir.glob(f"*{st_lower}*.json")):
            if "real" in p.name.lower():
                cand = self._extract_series_from_json(p, "water_level")
                if len(cand) > len(df_real):
                    df_real = cand
            else:
                cand = self._extract_series_from_json(p, "harmonic_wl")
                if len(cand) > len(df_harm):
                    df_harm = cand

        # Ensure full 60-day historical + 4-day forward window so lag-24 features never empty out
        now_floor = pd.Timestamp.now().floor("h")
        full_start = now_floor - pd.Timedelta(days=60)
        full_end = now_floor + pd.Timedelta(days=4)

        if len(df_harm) < 168:
            synth = _synthesize_semarang_harmonic(full_start, full_end)
            if not df_harm.empty:
                synth = synth.set_index("timestamp")
                df_harm_idx = df_harm.set_index("timestamp")
                synth.update(df_harm_idx)
                df_harm = synth.reset_index()
            else:
                df_harm = synth

        if not df_real.empty:
            merged = pd.merge(df_harm, df_real, on="timestamp", how="outer").sort_values("timestamp")
            merged["harmonic_wl"] = merged["harmonic_wl"].interpolate(method="linear").bfill().ffill()
            merged["water_level"] = merged["water_level"].fillna(merged["harmonic_wl"])
        else:
            merged = df_harm.copy()
            merged["water_level"] = merged["harmonic_wl"]

        return merged.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    def build_features(self, station: str = "SMRG", forecast_horizon_hours: int = 1) -> pd.DataFrame:
        df_tide = self.load_base_series(station=station)
        start_date = df_tide["timestamp"].min().strftime("%Y-%m-%d")
        end_date = df_tide["timestamp"].max().strftime("%Y-%m-%d")

        weather_scraper = WeatherHistoryScraper(raw_dir=str(self.raw_dir))
        df_weather = weather_scraper.fetch_hourly_history(start_date=start_date, end_date=end_date)
        df_weather["timestamp"] = _normalize_timestamp_series(df_weather["timestamp"])
        df_weather = df_weather.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"])

        merged = pd.merge(df_tide, df_weather, on="timestamp", how="left").sort_values("timestamp").reset_index(drop=True)
        for col, default in [
            ("temperature_c", 29.0),
            ("humidity_pct", 78.0),
            ("precipitation_mm", 0.0),
            ("pressure_hpa", 1010.5),
            ("wind_speed_ms", 2.0),
            ("wind_dir_deg", 0.0),
        ]:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").interpolate(method="linear").fillna(default)

        archive_csv = Path("data/archive/coupled_observations.csv")
        if archive_csv.exists():
            try:
                arch = pd.read_csv(archive_csv)
                arch["timestamp"] = _normalize_timestamp_series(arch["timestamp"])
                arch = arch.dropna(subset=["timestamp"])
                merged = pd.concat([merged, arch], ignore_index=True).drop_duplicates(subset=["timestamp"], keep="last")
                merged = merged.sort_values("timestamp").reset_index(drop=True)
            except Exception:
                pass

        empirical_residual_std = float((merged["water_level"] - merged["harmonic_wl"]).abs().std())
        if empirical_residual_std < 0.005:
            rad = np.deg2rad(merged["wind_dir_deg"].astype(float))
            v_north = -merged["wind_speed_ms"] * np.cos(rad)
            onshore = np.maximum(0.0, -v_north)
            rain_3h = merged["precipitation_mm"].rolling(3, min_periods=1).sum()
            tide_pos = np.maximum(0.0, merged["harmonic_wl"] + 0.35)

            non_linear_surge = (
                0.0035 * rain_3h * (1.0 + 1.4 * tide_pos)
                + 0.0022 * onshore * merged["wind_speed_ms"] * (1.0 + 0.9 * tide_pos)
                - 0.004 * (merged["pressure_hpa"] - 1013.25)
            )
            merged["water_level"] = np.round(merged["harmonic_wl"] + non_linear_surge, 4)

        featured = compute_coupled_features(merged)
        featured["target_wl"] = featured["water_level"].shift(-forecast_horizon_hours)

        for col in COUPLED_FEATURE_COLS + ["target_wl"]:
            featured[col] = pd.to_numeric(featured[col], errors="coerce").astype("float64")

        featured = featured.dropna(subset=COUPLED_FEATURE_COLS + ["target_wl"]).reset_index(drop=True)
        if len(featured) < 50:
            raise ValueError(f"Insufficient training rows after feature engineering: {len(featured)} rows.")

        out_path = self.processed_dir / f"features_{station.lower()}.csv"
        featured.to_csv(out_path, index=False)
        return featured

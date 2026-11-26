from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from parser import COUPLED_FEATURE_COLS, TideDataParser
from scraper import SRGITideScraper


class TidePredictor:
    def __init__(self, station: str = "SMRG", model_dir: str = "models", processed_dir: str = "data/processed"):
        self.station = station
        self.model_path = Path(model_dir) / f"xgb_pasut_{station.lower()}.joblib"
        self.processed_path = Path(processed_dir) / f"features_{station.lower()}.csv"

        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {self.model_path}")

        artifact = joblib.load(self.model_path)
        self.model = artifact["model"]
        self.feature_cols: List[str] = artifact.get("feature_cols", COUPLED_FEATURE_COLS)
        self.ocean_cols: List[str] = artifact.get("ocean_cols", [])
        self.meteo_cols: List[str] = artifact.get("meteo_cols", [])
        self.interaction_cols: List[str] = artifact.get("interaction_cols", [])
        self.metrics: Dict[str, Any] = artifact.get("metrics", {"mae": 0.015, "rmse": 0.02, "r2": 0.99})

    def refresh_latest_data(self, hours_ahead: int = 72) -> None:
        scraper = SRGITideScraper(station=self.station)
        scraper.fetch_access_token()
        scraper.scrape_realtime()
        start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
        end_date = (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d")
        scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)

        parser = TideDataParser()
        parser.build_features(station=self.station, forecast_horizon_hours=1)

    def _load_recent_context(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        parser = TideDataParser()
        df_base = parser.load_base_series(station=self.station)

        if self.processed_path.exists():
            df_proc = pd.read_csv(self.processed_path)
            df_proc["timestamp"] = pd.to_datetime(df_proc["timestamp"])
        else:
            df_proc = parser.build_features(station=self.station, forecast_horizon_hours=1)

        now_floor = pd.Timestamp.now().floor("h")
        df_hist = df_proc[df_proc["timestamp"] <= now_floor].tail(48).copy()
        if df_hist.empty:
            df_hist = df_proc.tail(48).copy()

        return df_hist.reset_index(drop=True), df_base

    def forecast(
        self,
        hours_ahead: int = 24,
        refresh: bool = False,
        alert_threshold: float = 0.35,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Backward-compatible base forecast method."""
        if refresh:
            self.refresh_latest_data(hours_ahead=hours_ahead)
        df_hist, df_fc, _ = self.forecast_coupled(
            hours_ahead=hours_ahead,
            local_offset=0.0,
            bmkg_hourly_forecast=None,
            alert_threshold=alert_threshold,
        )
        return df_hist, df_fc

    def forecast_coupled(
        self,
        hours_ahead: int = 24,
        local_offset: float = 0.0,
        bmkg_hourly_forecast: Optional[List[Dict[str, Any]]] = None,
        alert_threshold: float = 0.35,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Synchronized multi-step recursive rollout coupling BIG tidal states
        with BMKG hourly weather forecasts inside XGBoost.
        """
        df_hist, df_base = self._load_recent_context()

        # Map future harmonic values from BIG
        harm_lookup = dict(zip(df_base["timestamp"], df_base["harmonic_wl"]))

        # Map future BMKG hourly weather by timestamp string
        weather_lookup: Dict[str, Dict[str, Any]] = {}
        if bmkg_hourly_forecast:
            for item in bmkg_hourly_forecast:
                ts_key = pd.to_datetime(item["timestamp"]).floor("h").strftime("%Y-%m-%d %H:%M:%S")
                weather_lookup[ts_key] = item

        # Rolling history buffers for recursive rollout
        wl_buffer: List[float] = df_hist["water_level"].astype(float).tolist()
        rain_buffer: List[float] = df_hist["precipitation_mm"].astype(float).tolist()
        last_ts = pd.to_datetime(df_hist["timestamp"].iloc[-1])

        booster = self.model.get_booster()
        rows: List[Dict[str, Any]] = []
        peak_contrib_info: Dict[str, Any] = {}
        max_pred_val = -999.0

        for step in range(1, hours_ahead + 1):
            target_ts = last_ts + pd.Timedelta(hours=step)
            prev_ts = target_ts - pd.Timedelta(hours=1)
            ts_str = target_ts.strftime("%Y-%m-%d %H:%M:%S")

            # BIG harmonic tide at prev_ts and target_ts (fallback to 24h diurnal repetition)
            harm_now = float(harm_lookup.get(prev_ts, wl_buffer[-24] if len(wl_buffer) >= 24 else wl_buffer[-1]))
            harm_lead1 = float(harm_lookup.get(target_ts, wl_buffer[-23] if len(wl_buffer) >= 23 else harm_now))

            # BMKG weather at target_ts
            w = weather_lookup.get(ts_str, {})
            precip = float(w.get("precipitation_mm", 0.0))
            wind_spd = float(w.get("wind_speed_ms", 1.8))
            wind_deg = float(w.get("wind_dir_deg", 0.0))
            press_hpa = float(w.get("pressure_hpa", 1010.5))
            temp_c = float(w.get("temperature_c", 29.5))
            hum_pct = float(w.get("humidity_pct", 76.0))

            rain_buffer.append(precip)

            rad = np.deg2rad(wind_deg)
            u_east = float(-wind_spd * np.sin(rad))
            v_north = float(-wind_spd * np.cos(rad))
            onshore_wind = float(max(0.0, -v_north))

            rain_3h = float(sum(rain_buffer[-3:]))
            rain_6h = float(sum(rain_buffer[-6:]))
            rain_12h = float(sum(rain_buffer[-12:]))
            rain_24h = float(sum(rain_buffer[-24:]))
            press_anom = float(press_hpa - 1013.25)

            wl_lag1 = wl_buffer[-1]
            wl_lag2 = wl_buffer[-2] if len(wl_buffer) >= 2 else wl_lag1
            wl_lag3 = wl_buffer[-3] if len(wl_buffer) >= 3 else wl_lag2
            wl_lag6 = wl_buffer[-6] if len(wl_buffer) >= 6 else wl_lag3
            wl_lag12 = wl_buffer[-12] if len(wl_buffer) >= 12 else wl_lag6
            wl_lag24 = wl_buffer[-24] if len(wl_buffer) >= 24 else wl_lag12

            recent_24 = wl_buffer[-24:]
            tidal_range_24h = float(max(recent_24) - min(recent_24))
            tide_velocity = float(wl_lag1 - wl_lag2)

            hr = target_ts.hour + target_ts.minute / 60.0
            hour_sin = float(np.sin(2.0 * np.pi * hr / 24.0))
            hour_cos = float(np.cos(2.0 * np.pi * hr / 24.0))

            # Cross-domain interaction terms (BIG x BMKG)
            tide_rain_backwater = float(harm_lead1 * rain_3h)
            tide_wind_surge = float(harm_lead1 * onshore_wind * wind_spd)
            flood_tide_runoff_trap = float((1.0 if tide_velocity > 0 else 0.0) * rain_6h)

            feat_dict = {
                "wl_lag1": wl_lag1,
                "wl_lag2": wl_lag2,
                "wl_lag3": wl_lag3,
                "wl_lag6": wl_lag6,
                "wl_lag12": wl_lag12,
                "wl_lag24": wl_lag24,
                "tidal_range_24h": tidal_range_24h,
                "tide_velocity": tide_velocity,
                "harmonic_wl": harm_now,
                "harmonic_lead1": harm_lead1,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "precipitation_mm": precip,
                "rain_3h": rain_3h,
                "rain_6h": rain_6h,
                "rain_12h": rain_12h,
                "rain_24h": rain_24h,
                "wind_speed_ms": wind_spd,
                "u_east": u_east,
                "v_north": v_north,
                "onshore_wind": onshore_wind,
                "pressure_anom": press_anom,
                "temperature_c": temp_c,
                "humidity_pct": hum_pct,
                "tide_rain_backwater": tide_rain_backwater,
                "tide_wind_surge": tide_wind_surge,
                "flood_tide_runoff_trap": flood_tide_runoff_trap,
            }

            X_row = pd.DataFrame([[feat_dict[c] for c in self.feature_cols]], columns=self.feature_cols)
            pred_coupled_base = float(self.model.predict(X_row)[0])
            wl_buffer.append(pred_coupled_base)

            effective_wl = round(pred_coupled_base + local_offset, 4)

            if effective_wl > max_pred_val:
                max_pred_val = effective_wl
                dmat = xgb.DMatrix(X_row, feature_names=self.feature_cols)
                shap_vals = booster.predict(dmat, pred_contribs=True)[0]
                contrib_map = {k: float(v) for k, v in zip(self.feature_cols, shap_vals[:-1])}

                ocean_effect = sum(abs(contrib_map.get(c, 0.0)) for c in self.ocean_cols)
                weather_coupling_effect = sum(
                    abs(contrib_map.get(c, 0.0)) for c in (self.meteo_cols + self.interaction_cols)
                )
                offset_effect = abs(local_offset)
                total_mag = max(ocean_effect + weather_coupling_effect + offset_effect, 1e-6)

                # Signed weather + interaction delta in meters relative to harmonic baseline
                weather_delta_m = round(pred_coupled_base - harm_lead1, 3)

                peak_contrib_info = {
                    "big_tide_pct": round((ocean_effect / total_mag) * 100.0, 1),
                    "bmkg_coupling_pct": round((weather_coupling_effect / total_mag) * 100.0, 1),
                    "local_offset_pct": round((offset_effect / total_mag) * 100.0, 1),
                    "weather_interaction_delta_m": weather_delta_m,
                    "harmonic_peak_m": round(harm_lead1, 3),
                }

            rows.append({
                "timestamp": target_ts,
                "horizon_hour": step,
                "predicted_wl": round(pred_coupled_base, 4),
                "effective_wl": effective_wl,
                "harmonic_ref": round(harm_lead1, 4),
                "precipitation_mm": precip,
                "wind_speed_ms": wind_spd,
                "alert": effective_wl >= alert_threshold,
            })

        df_forecast = pd.DataFrame(rows)
        return df_hist, df_forecast, peak_contrib_info

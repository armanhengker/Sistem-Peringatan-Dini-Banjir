"""Walk-forward backtest: MAE/RMSE per horizon h=1..5 (Build gate T5).

Replicates TidePredictor.forecast_coupled rollout math on historical
features_smrg.csv rows. Two weather scenarios per origin:
  A) perfect  : actual weather/harmonic at target hour (upper bound — isolates
                model rollout error from forecast error).
  B) persist  : weather carried from origin hour (lower bound — no forecast skill).
Buffers (wl lags, rain sums) evolve from the model's own predictions, exactly
like production. Origins: every 12th row of the last 240 feature rows.

Usage: python backtest_horizons.py
Writes: data/backtest_horizons.json + prints MAE/RMSE table.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
FEATURES = BASE / "data" / "processed" / "features_smrg.csv"
OUT = BASE / "data" / "backtest_horizons.json"
H_MAX = 5


def _row_features(ts: pd.Timestamp, wl_buf: list, rain_buf: list,
                  harm_now: float, harm_lead1: float, w: dict,
                  feature_cols: list) -> list:
    precip = float(w.get("precipitation_mm", 0.0))
    wind_spd = float(w.get("wind_speed_ms", 1.8))
    wind_deg = float(w.get("wind_dir_deg", 0.0))
    press = float(w.get("pressure_hpa", 1010.5))
    temp_c = float(w.get("temperature_c", 29.5))
    hum_pct = float(w.get("humidity_pct", 76.0))
    rain_buf.append(precip)
    rad = np.deg2rad(wind_deg)
    u_east = float(-wind_spd * np.sin(rad))
    v_north = float(-wind_spd * np.cos(rad))
    onshore = float(max(0.0, -v_north))
    feat = {
        "wl_lag1": wl_buf[-1],
        "wl_lag2": wl_buf[-2] if len(wl_buf) >= 2 else wl_buf[-1],
        "wl_lag3": wl_buf[-3] if len(wl_buf) >= 3 else wl_buf[-1],
        "wl_lag6": wl_buf[-6] if len(wl_buf) >= 6 else wl_buf[-1],
        "wl_lag12": wl_buf[-12] if len(wl_buf) >= 12 else wl_buf[-1],
        "wl_lag24": wl_buf[-24] if len(wl_buf) >= 24 else wl_buf[-1],
        "tidal_range_24h": float(max(wl_buf[-24:]) - min(wl_buf[-24:])),
        "tide_velocity": float(wl_buf[-1] - (wl_buf[-2] if len(wl_buf) >= 2 else wl_buf[-1])),
        "harmonic_wl": harm_now,
        "harmonic_lead1": harm_lead1,
        "hour_sin": float(np.sin(2.0 * np.pi * (ts.hour + ts.minute / 60.0) / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * (ts.hour + ts.minute / 60.0) / 24.0)),
        "precipitation_mm": precip,
        "rain_3h": float(sum(rain_buf[-3:])),
        "rain_6h": float(sum(rain_buf[-6:])),
        "rain_12h": float(sum(rain_buf[-12:])),
        "rain_24h": float(sum(rain_buf[-24:])),
        "wind_speed_ms": wind_spd,
        "u_east": u_east,
        "v_north": v_north,
        "onshore_wind": onshore,
        "pressure_anom": float(press - 1013.25),
        "temperature_c": temp_c,
        "humidity_pct": hum_pct,
        "tide_rain_backwater": float(harm_lead1 * sum(rain_buf[-3:])),
        "tide_wind_surge": float(harm_lead1 * onshore * wind_spd),
        "flood_tide_runoff_trap": float((1.0 if (wl_buf[-1] - (wl_buf[-2] if len(wl_buf) >= 2 else wl_buf[-1])) > 0 else 0.0) * sum(rain_buf[-6:])),
    }
    return [feat[c] for c in feature_cols]


def main() -> None:
    art = joblib.load(BASE / "models" / "xgb_pasut_smrg.joblib")
    model = art["model"]
    feature_cols = art["feature_cols"]

    df = pd.read_csv(FEATURES)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    tail = df.tail(240 + 24).reset_index(drop=True)  # 24-row warmup + 240h test bed
    # Ground truth only: rows past the features build time are forward-
    # synthesized (harmonic + formula), not measurements. Exclude them.
    build_ts = tail["timestamp"].max() - pd.Timedelta(days=4)
    last_real = tail[tail["timestamp"] <= build_ts]["timestamp"].max()

    errs_a: dict = {h: [] for h in range(1, H_MAX + 1)}
    errs_b: dict = {h: [] for h in range(1, H_MAX + 1)}
    origins = 0
    for oi in range(24, len(tail) - H_MAX, 12):
        if tail.iloc[oi + H_MAX - 1]["timestamp"] > last_real:
            continue
        origins += 1
        hist = tail.iloc[oi - 24:oi]
        wl_a = hist["water_level"].astype(float).tolist()
        rain_a = hist["precipitation_mm"].astype(float).tolist()
        wl_b = list(wl_a)
        rain_b = list(rain_a)
        w0 = tail.iloc[oi - 1]
        persist = {c: w0[c] for c in ("precipitation_mm", "wind_speed_ms", "wind_dir_deg",
                                      "pressure_hpa", "temperature_c", "humidity_pct")}
        for h in range(1, H_MAX + 1):
            row = tail.iloc[oi + h - 1]
            ts = row["timestamp"]
            harm_lookup = dict(zip(tail["timestamp"], tail["harmonic_wl"]))
            harm_lead1 = float(harm_lookup.get(ts, wl_a[-1]))
            harm_now = float(harm_lookup.get(ts - pd.Timedelta(hours=1), wl_a[-1]))
            actual = float(row["water_level"])

            w_act = {c: row[c] for c in persist}
            xa = _row_features(ts, wl_a, rain_a, harm_now, harm_lead1, w_act, feature_cols)
            pa = float(model.predict(pd.DataFrame([xa], columns=feature_cols))[0])
            wl_a.append(pa)
            errs_a[h].append(abs(pa - actual))

            xb = _row_features(ts, wl_b, rain_b, harm_now, harm_lead1, persist, feature_cols)
            pb = float(model.predict(pd.DataFrame([xb], columns=feature_cols))[0])
            wl_b.append(pb)
            errs_b[h].append(abs(pb - actual))

    def stats(errs: dict) -> dict:
        return {str(h): {"mae_m": round(float(np.mean(v)), 4),
                        "rmse_m": round(float(np.sqrt(np.mean(np.square(v)))), 4),
                        "n": len(v)} for h, v in errs.items()}

    out = {"origins": origins,
           "window": f"{tail.iloc[24]['timestamp']}..{tail.iloc[-1]['timestamp']}",
           "perfect_weather": stats(errs_a),
           "persist_weather": stats(errs_b),
           "note": "perfect=actual weather at target (upper bound); persist=origin weather carried (lower bound)"}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"origins={origins}  window={out['window']}")
    print(f"{'h':>2} {'perfect MAE(m)':>14} {'perfect RMSE':>12} | {'persist MAE':>11} {'persist RMSE':>12}")
    for h in range(1, H_MAX + 1):
        a, b = out["perfect_weather"][str(h)], out["persist_weather"][str(h)]
        print(f"{h:>2} {a['mae_m']:>14} {a['rmse_m']:>12} | {b['mae_m']:>11} {b['rmse_m']:>12}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()

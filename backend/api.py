from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from bmkg_scraper import BMKGWeatherScraper, is_no_data_entry
from kecamatan import (
    evaluate_kecamatan_status,
    load_kecamatan_data,
    reset_kecamatan_calibration,
    update_kecamatan_calibration,
)
from parser import TideDataParser
from predict import TidePredictor
from scraper import SRGITideScraper
from train import TideModelTrainer

LIVE_REVALIDATE_INTERVAL_SECONDS = 900  # Background live revalidation (BIG + BMKG), user-facing copy stays "Live"

SYNC_STATE: Dict[str, Any] = {
    "last_sync_wib": "Live",
    "last_sync_iso": None,
    "big_status": "Menghubungkan...",
    "bmkg_status": "Menghubungkan...",
    "is_syncing": False,
}

POSKO_EVAKUASI: Dict[str, Dict[str, Any]] = {
    "Semarang Utara": {"posko": "Kantor Kec. Semarang Utara / Balai Kel. Tanjung Mas", "jarak": "350 m", "kontak": "112 / (024) 3544560"},
    "Genuk": {"posko": "Kantor Kec. Genuk (Jl. Raya Kaligawe)", "jarak": "450 m", "kontak": "112 / (024) 6581920"},
    "Tugu": {"posko": "Kantor Kec. Tugu (Jl. Walisongo)", "jarak": "500 m", "kontak": "112 / (024) 8660214"},
    "Semarang Barat": {"posko": "Kantor Kec. Semarang Barat (Jl. Ronggolawe)", "jarak": "400 m", "kontak": "112 / (024) 7605121"},
    "Semarang Timur": {"posko": "Kantor Kec. Semarang Timur (Jl. Pattimura)", "jarak": "300 m", "kontak": "112 / (024) 3541822"},
    "Gayamsari": {"posko": "Kantor Kec. Gayamsari (Jl. Slamet Riyadi)", "jarak": "450 m", "kontak": "112 / (024) 6714123"},
    "Semarang Tengah": {"posko": "Balaikota Semarang / Kantor Kec. Semarang Tengah", "jarak": "350 m", "kontak": "112 / (024) 3513366"},
    "Pedurungan": {"posko": "Kantor Kec. Pedurungan (Jl. Brigjen Sudiarto)", "jarak": "500 m", "kontak": "112 / (024) 6710023"},
}


def _to_native(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native(v) for v in obj]
    return obj


def _get_tide_source(max_age_min: int = 180) -> Dict[str, Any]:
    """Observed-first tide provenance for honest UI badges.

    Reads the SRGI realtime snapshot written by SRGITideScraper.scrape_realtime.
    Returns wl_kind="observed" only when the snapshot exists, holds records,
    and is fresh; otherwise wl_kind="harmonic" (synthetic/astronomical fallback).
    Never raises — UI must always render.
    """
    try:
        raw_path = Path("data/raw/realtime_smrg.json")
        if not raw_path.exists():
            return {"wl_kind": "harmonic", "wl_age_min": None, "wl_fetched_at": None}
        import json as _json

        wrapped = _json.loads(raw_path.read_text(encoding="utf-8"))
        fetched_at = wrapped.get("fetched_at")
        payload = wrapped.get("payload", [])
        has_records = SRGITideScraper._has_records(payload)
        age_min = None
        try:
            age_min = max(0, int((datetime.now() - datetime.fromisoformat(str(fetched_at))) // timedelta(minutes=1)))
        except Exception:
            age_min = None
        if has_records and age_min is not None and age_min <= max_age_min:
            return {"wl_kind": "observed", "wl_age_min": age_min, "wl_fetched_at": fetched_at}
        return {"wl_kind": "harmonic", "wl_age_min": age_min, "wl_fetched_at": fetched_at}
    except Exception:
        return {"wl_kind": "harmonic", "wl_age_min": None, "wl_fetched_at": None}


def ensure_model_ready() -> None:
    model_file = Path("models/xgb_pasut_smrg.joblib")
    needs_train = not model_file.exists()

    if not needs_train:
        try:
            import joblib
            art = joblib.load(model_file)
            if "tide_rain_backwater" not in art.get("feature_cols", []):
                needs_train = True
        except Exception:
            needs_train = True

    if needs_train:
        scraper = SRGITideScraper(station="SMRG")
        scraper.fetch_access_token()
        scraper.scrape_realtime()
        start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
        end_date = (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d")
        scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)

        parser = TideDataParser()
        parser.build_features(station="SMRG", forecast_horizon_hours=1)

        trainer = TideModelTrainer()
        trainer.train(station="SMRG", test_ratio=0.2)


def sync_all_sources_sync(hours_ahead: int = 72) -> None:
    """Background live revalidation for tide + weather caches."""
    if SYNC_STATE["is_syncing"]:
        return
    SYNC_STATE["is_syncing"] = True
    try:
        predictor = TidePredictor(station="SMRG")
        try:
            predictor.refresh_latest_data(hours_ahead=hours_ahead)
            SYNC_STATE["big_status"] = "Live (SRGI BIG)"
        except Exception as exc:
            SYNC_STATE["big_status"] = f"Cache Lokal ({exc})"

        bmkg = BMKGWeatherScraper()
        try:
            bmkg_wrapped = bmkg.scrape_all_semarang()
            SYNC_STATE["bmkg_status"] = "Live (API BMKG)"
        except Exception as exc:
            bmkg_wrapped = bmkg.load_cached_or_fetch()
            SYNC_STATE["bmkg_status"] = f"Cache Lokal ({exc})"

        try:
            df_hist, _ = predictor.forecast(hours_ahead=6, refresh=False)
            last_wl = float(df_hist["water_level"].iloc[-1])
            last_harm = float(df_hist["harmonic_wl"].iloc[-1]) if "harmonic_wl" in df_hist.columns else last_wl
            bmkg.log_coupled_snapshot(last_wl, last_harm, bmkg_wrapped.get("data", {}))
        except Exception:
            pass

        now = datetime.now()
        SYNC_STATE["last_sync_wib"] = now.strftime("%d %b %Y, %H:%M:%S WIB")
        SYNC_STATE["last_sync_iso"] = now.isoformat()
    finally:
        SYNC_STATE["is_syncing"] = False


async def periodic_realtime_worker() -> None:
    """Background live revalidation loop (silent, keeps caches warm)."""
    while True:
        await asyncio.to_thread(sync_all_sources_sync, 72)
        await asyncio.sleep(LIVE_REVALIDATE_INTERVAL_SECONDS)


async def periodic_version_worker() -> None:
    """Change-gated refresh: cheap 1-adm4 version check, bulk only on change.

    BMKG publishes ~2 runs/day, so blind bulk polling mostly re-fetches the
    same analysis_date. This loop fetches ONE adm4 and triggers the expensive
    177-adm4 refresh only when the model run actually changed, plus a
    scheduled catch-up after the usual release times (~08:30/20:30 WIB).
    """
    from datetime import datetime as _dt
    from semarang_wilayah import DEFAULT_ADM4 as _DEFAULT_ADM4
    from bmkg_scraper import BMKGWeatherScraper as _Scraper
    checked_dates: set = set()
    while True:
        try:
            probe = _Scraper()
            entry = probe.fetch_single_realtime(adm4=_DEFAULT_ADM4)
            today_key = _dt.now().strftime("%Y-%m-%d")
            hm = _dt.now().strftime("%H:%M")
            if entry and entry.get("analysis_date"):
                run = str(entry["analysis_date"])
                bundle = probe.load_cached_or_fetch()
                kel = (bundle.get("kelurahan_data") or {}).get(_DEFAULT_ADM4, {})
                if kel.get("analysis_date") != run:
                    print(f"[SYNC] new BMKG run {run} detected, bulk refresh")
                    probe.scrape_all_kelurahan()
                    checked_dates.add(today_key + ("am" if hm < "12:00" else "pm"))
                    continue
            # Scheduled backup: once per half-day, shortly after the usual
            # BMKG release times — only if no fresh bulk happened yet.
            slot = "am" if hm < "12:00" else "pm"
            due = (slot == "am" and hm >= "08:35") or (slot == "pm" and hm >= "20:35")
            if due and (today_key + slot) not in checked_dates:
                checked_dates.add(today_key + slot)
                try:
                    from datetime import datetime as _dt2, timezone as _tz2, timedelta as _td2
                    _wib = _tz2(_td2(hours=7))
                    _upd = (probe.load_cached_or_fetch().get("updated_at") or "")
                    _age_h = (999.0 if not _upd else
                              max(0.0, ((_dt2.now(_wib) - _dt2.fromisoformat(_upd)).total_seconds() / 3600.0)))
                except Exception:
                    _age_h = 999.0
                if _age_h < 6:
                    print(f"[SYNC] scheduled {slot} skipped (bulk {_age_h:.1f}h old)")
                else:
                    print(f"[SYNC] scheduled {slot} bulk refresh")
                    probe.scrape_all_kelurahan()
        except Exception as exc:
            print(f"[WARN] version check gagal: {exc}")
        await asyncio.sleep(600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_model_ready()
    task = asyncio.create_task(periodic_realtime_worker())
    version_task = asyncio.create_task(periodic_version_worker())
    yield
    task.cancel()
    version_task.cancel()


app = FastAPI(title="Sira Coupled XGBoost API (BIG x BMKG)", version="3.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def map_sira_tier(effective_wl: float, waspada: float, siaga: float) -> Dict[str, Any]:
    awas_threshold = round(siaga + 0.12, 3)
    base_status = evaluate_kecamatan_status(effective_wl, waspada=waspada, siaga=siaga)

    if effective_wl >= awas_threshold:
        return {
            "level": 4,
            "label": "Awas",
            "siaga_code": "Siaga 1",
            "description": "Interaksi pasang tinggi BIG & cuaca BMKG melewati ambang kritis. Segera evakuasi ke posko aman.",
        }
    if base_status == "Siaga Rob" or effective_wl >= siaga:
        return {
            "level": 3,
            "label": "Siaga",
            "siaga_code": "Siaga 2",
            "description": "Genangan rob berpotensi meluas di kawasan rendah. Amankan barang dan pantau jalur evakuasi.",
        }
    if base_status == "Waspada" or effective_wl >= waspada:
        return {
            "level": 2,
            "label": "Waspada",
            "siaga_code": "Siaga 3",
            "description": "Peningkatan muka air mulai mendekati bibir saluran pesisir. Tetap waspada.",
        }
    return {
        "level": 1,
        "label": "Aman",
        "siaga_code": "Siaga 4",
        "description": "Tidak ada potensi banjir rob signifikan. Nikmati harimu dengan tenang!",
    }


class ActionRequest(BaseModel):
    days_back: int = 60
    hours_ahead: int = 24


class CalibrationUpdateRequest(BaseModel):
    kecamatan: str
    offset_m: float
    ambang_waspada: float
    ambang_siaga: float


class CalibrationResetRequest(BaseModel):
    kecamatan: Optional[str] = None


@app.get("/api/kecamatan")
def get_all_kecamatan(hours: int = Query(5, ge=1, le=5)) -> Dict[str, Any]:
    ensure_model_ready()
    kec_list = load_kecamatan_data()
    bmkg_cache = BMKGWeatherScraper().load_cached_or_fetch().get("data", {})
    predictor = TidePredictor(station="SMRG")

    enriched = []
    max_city_peak = -999.0

    for item in kec_list:
        kec_name = item["kecamatan"]
        weather = bmkg_cache.get(kec_name, {})
        hourly_fc = weather.get("hourly_forecast", [])

        _, df_fc, _ = predictor.forecast_coupled(
            hours_ahead=hours,
            local_offset=float(item["offset_m"]),
            bmkg_hourly_forecast=hourly_fc,
            alert_threshold=float(item["ambang_siaga"]),
        )

        peak_idx = df_fc["effective_wl"].idxmax()
        eff_peak = round(float(df_fc.loc[peak_idx, "effective_wl"]), 3)
        peak_time = df_fc.loc[peak_idx, "timestamp"].strftime("%d %b %Y %H:%M WIB")
        max_city_peak = max(max_city_peak, eff_peak)

        tier = map_sira_tier(eff_peak, float(item["ambang_waspada"]), float(item["ambang_siaga"]))
        posko_info = POSKO_EVAKUASI.get(
            kec_name,
            {"posko": f"Kantor Kecamatan {kec_name}", "jarak": "600 m", "kontak": "112 (BPBD Kota Semarang)"},
        )
        enriched.append({
            **item,
            "peak_effective_wl": eff_peak,
            "peak_time": peak_time,
            "sira_status": tier,
            "weather": {k: v for k, v in weather.items() if k != "hourly_forecast"},
        "hourly_weather": weather.get("hourly_forecast", []),
            "evakuasi": posko_info,
        })

    return _to_native({
        "sync_status": SYNC_STATE,
        "updated_at": SYNC_STATE["last_sync_wib"],
        "sensor": {"code": "SMRG", "name": "Tanjung Mas, Semarang", "lat": -6.94773, "lon": 110.42004},
        "peak_base_wl": round(max_city_peak, 3),
        "kecamatan": enriched,
    })


def _legacy_predict(
    kecamatan: str = Query("Semarang Utara"),
    hours: int = Query(5, ge=1, le=5),
    offset: Optional[float] = Query(None),
    waspada: Optional[float] = Query(None),
    siaga: Optional[float] = Query(None),
) -> Dict[str, Any]:
    ensure_model_ready()
    kec_list = load_kecamatan_data()
    matched = next((k for k in kec_list if k["kecamatan"].lower() == kecamatan.lower()), None)
    if not matched:
        raise HTTPException(status_code=404, detail=f"Kecamatan '{kecamatan}' tidak ditemukan.")

    bmkg_cache = BMKGWeatherScraper().load_cached_or_fetch().get("data", {})
    weather = bmkg_cache.get(matched["kecamatan"], {
        "temperature_c": 31.0,
        "humidity_pct": 70.0,
        "rainfall_mm": 0.0,
        "wind_speed_kmh": 7.2,
        "wind_speed_ms": 2.0,
        "wind_dir_code": "NE",
        "wind_dir": "Timur Laut",
        "wind_arrow": "↙",
        "weather_code": 1,
        "weather_desc": "Cerah Berawan",
        "observed_time_wib": "-",
        "hourly_forecast": [],
    })

    local_offset = float(offset) if offset is not None else float(matched["offset_m"])
    ambang_waspada = float(waspada) if waspada is not None else float(matched["ambang_waspada"])
    ambang_siaga = float(siaga) if siaga is not None else float(matched["ambang_siaga"])

    predictor = TidePredictor(station="SMRG")
    df_hist, df_fc, attribution = predictor.forecast_coupled(
        hours_ahead=hours,
        local_offset=local_offset,
        bmkg_hourly_forecast=weather.get("hourly_forecast", []),
        alert_threshold=ambang_siaga,
    )

    hist_tail = df_hist.tail(36).copy()
    history_series = [
        {
            "timestamp": row["timestamp"].strftime("%H:%M"),
            "full_time": row["timestamp"].strftime("%d %b %H:%M WIB"),
            "effective_wl": round(float(row["water_level"]) + local_offset, 3),
            "base_wl": round(float(row["water_level"]), 3),
        }
        for _, row in hist_tail.iterrows()
    ]

    forecast_series = []
    for _, row in df_fc.iterrows():
        eff = round(float(row["effective_wl"]), 3)
        tier = map_sira_tier(eff, ambang_waspada, ambang_siaga)
        forecast_series.append({
            "timestamp": row["timestamp"].strftime("%H:%M"),
            "full_time": row["timestamp"].strftime("%d %b %H:%M WIB"),
            "horizon_hour": int(row["horizon_hour"]),
            "base_wl": round(float(row["predicted_wl"]), 3),
            "effective_wl": eff,
            "harmonic_ref": round(float(row["harmonic_ref"]) + local_offset, 3),
            "precipitation_mm": float(row["precipitation_mm"]),
            "wind_speed_ms": float(row["wind_speed_ms"]),
            "status_label": tier["label"],
            "status_level": tier["level"],
        })

    current_eff = history_series[-1]["effective_wl"]
    next_eff = forecast_series[0]["effective_wl"]
    delta_wl = round(next_eff - current_eff, 3)
    trend = "Pasang Naik" if delta_wl > 0.005 else ("Surut Turun" if delta_wl < -0.005 else "Stabil")

    peak_item = max(forecast_series, key=lambda x: x["effective_wl"])
    min_item = min(forecast_series, key=lambda x: x["effective_wl"])
    current_tier = map_sira_tier(peak_item["effective_wl"], ambang_waspada, ambang_siaga)

    posko_info = POSKO_EVAKUASI.get(
        matched["kecamatan"],
        {"posko": f"Kantor Kecamatan {matched['kecamatan']}", "jarak": "600 m", "kontak": "112 (BPBD Kota Semarang)"},
    )

    return _to_native({
        "sync_status": SYNC_STATE,
        "updated_at": SYNC_STATE["last_sync_wib"],
        "kecamatan": matched["kecamatan"],
        "zona": matched["zona"],
        "keterangan": matched["keterangan"],
        "lat": matched["lat"],
        "lon": matched["lon"],
        "weather": {k: v for k, v in weather.items() if k != "hourly_forecast"},
        "calibration": {
            "offset_m": local_offset,
            "ambang_waspada": ambang_waspada,
            "ambang_siaga": ambang_siaga,
            "ambang_awas": round(ambang_siaga + 0.12, 3),
        },
        "attribution": attribution,
        "summary": {
            "current_effective_wl": current_eff,
            "next_hour_wl": next_eff,
            "delta_wl": delta_wl,
            "trend": trend,
            "peak_wl": peak_item["effective_wl"],
            "peak_time": peak_item["full_time"],
            "min_wl": min_item["effective_wl"],
            "min_time": min_item["full_time"],
            "tidal_range": round(peak_item["effective_wl"] - min_item["effective_wl"], 3),
        },
        "sira_status": current_tier,
        "evakuasi": posko_info,
        "model_metrics": {
            "mae_cm": round(float(predictor.metrics.get("mae", 0.0)) * 100, 2),
            "rmse_cm": round(float(predictor.metrics.get("rmse", 0.0)) * 100, 2),
            "r2": round(float(predictor.metrics.get("r2", 0.0)), 4),
            "ablation": predictor.metrics.get("ablation", {}),
        },
        "history": history_series,
        "forecast": forecast_series,
    })


@app.post("/api/kecamatan/calibrate")
def save_kecamatan_calibration_endpoint(req: CalibrationUpdateRequest) -> Dict[str, Any]:
    if req.ambang_siaga <= req.ambang_waspada:
        raise HTTPException(status_code=400, detail="Ambang Siaga harus lebih tinggi daripada Ambang Waspada.")
    try:
        updated = update_kecamatan_calibration(
            kecamatan=req.kecamatan,
            offset_m=req.offset_m,
            ambang_waspada=req.ambang_waspada,
            ambang_siaga=req.ambang_siaga,
        )
        return {"status": "ok", "message": f"Kalibrasi {updated['kecamatan']} tersimpan permanen.", "data": updated}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/kecamatan/reset-calibration")
def reset_kecamatan_calibration_endpoint(req: CalibrationResetRequest) -> Dict[str, Any]:
    try:
        reset_kecamatan_calibration(kecamatan=req.kecamatan)
        target_label = req.kecamatan if req.kecamatan else "seluruh kecamatan"
        return {"status": "ok", "message": f"Kalibrasi {target_label} dikembalikan ke nilai standar."}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/refresh")
def refresh_all_now(req: ActionRequest) -> Dict[str, Any]:
    sync_all_sources_sync(hours_ahead=max(req.hours_ahead, 72))
    return {"status": "ok", "message": "Data live diperbarui.", "sync_status": SYNC_STATE}


@app.post("/api/retrain")
def retrain_xgboost_model(req: ActionRequest) -> Dict[str, Any]:
    scraper = SRGITideScraper(station="SMRG")
    scraper.fetch_access_token()
    scraper.scrape_realtime()

    start_date = (datetime.now() - timedelta(days=req.days_back)).strftime("%Y-%m-%d")
    end_date = (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d")
    scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)

    parser = TideDataParser()
    parser.build_features(station="SMRG", forecast_horizon_hours=1)

    trainer = TideModelTrainer()
    metrics = trainer.train(station="SMRG", test_ratio=0.2)
    return _to_native({"status": "ok", "message": "Model Coupled BIG x BMKG berhasil dilatih ulang.", "metrics": metrics})


import asyncio as _asyncio
import inspect as _inspect
import traceback as _traceback
from typing import Optional as _Opt
from fastapi import Request as _Request
from fastapi.responses import JSONResponse as _JSONResponse
from bmkg_scraper import BMKGWeatherScraper as _BMKGObserver
from semarang_wilayah import (
    ALL_KELURAHAN_LIST as _ALL_KEL,
    DEFAULT_ADM4 as _DEFAULT_ADM4,
    resolve_kelurahan_record as _resolve_kel,
)

_bmkg_observer = _BMKGObserver()


@app.exception_handler(Exception)
async def _cors_safe_exception_handler(request: _Request, exc: Exception):
    _traceback.print_exc()
    return _JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        },
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "kelurahan_total": len(_ALL_KEL)}


def _invoke_endpoint_fn(fn, **overrides):
    sig = _inspect.signature(fn)
    call_kwargs = {}
    for name, param in sig.parameters.items():
        if name in overrides:
            call_kwargs[name] = overrides[name]
        elif param.default is not _inspect.Parameter.empty:
            default_val = param.default
            call_kwargs[name] = getattr(default_val, "default", default_val)
    res = fn(**call_kwargs)
    if _inspect.isawaitable(res):
        try:
            loop = _asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            return {}
        return _asyncio.run(res)
    return res


def _build_sira_status(status_label: str) -> dict:
    mapping = {
        "Aman": {"level": 1, "label": "Aman", "color": "emerald", "badge": "Siaga 4"},
        "Waspada": {"level": 2, "label": "Waspada", "color": "amber", "badge": "Siaga 3"},
        "Siaga": {"level": 3, "label": "Siaga", "color": "orange", "badge": "Siaga 2"},
        "Awas": {"level": 4, "label": "Awas", "color": "red", "badge": "Siaga 1"},
    }
    return mapping.get(status_label, mapping["Aman"])


def _status_from_thresholds(peak_m: float, waspada: float, siaga: float) -> str:
    if peak_m >= siaga + 0.15:
        return "Awas"
    if peak_m >= siaga:
        return "Siaga"
    if peak_m >= waspada:
        return "Waspada"
    return "Aman"


def _local_kelurahan_offset(zona: str, rain_mm: float, wind_ms: float) -> float:
    zona_bias = 0.03 if zona == "Pesisir" else (0.01 if zona == "Dataran Rendah" else -0.02)
    rain_boost = min(max(rain_mm, 0.0) * 0.008, 0.14)
    wind_boost = min(max(wind_ms - 3.0, 0.0) * 0.004, 0.05) if zona == "Pesisir" else 0.0
    return round(zona_bias + rain_boost + wind_boost, 4)


@app.get("/api/kelurahan")
def get_all_kelurahan(kecamatan: _Opt[str] = None, hours: int = 5):
    hours = max(1, min(5, hours or 5))
    from datetime import datetime, timezone, timedelta
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib)

    bundle = _bmkg_observer.load_cached_or_fetch()
    kel_weather_map = bundle.get("kelurahan_data", {})

    base_pred = {}
    if "_legacy_predict" in globals():
        try:
            base_pred = _invoke_endpoint_fn(_legacy_predict, kecamatan="Semarang Utara", hours=hours, offset=None) or {}
        except Exception as e:
            print(f"[WARN] _legacy_predict fallback di /api/kelurahan: {e}")

    base_peak = float(
        base_pred.get("peak_effective_m")
        or base_pred.get("effective_peak_m")
        or 0.44
    )
    base_peak_time = base_pred.get("peak_time") or now_wib.strftime("%d %b %H:%M WIB")

    # Target-hour series from the SAME base rollout (no extra model cost):
    # step h-1 of an h-step rollout IS the hour-h value. Per-kelurahan value
    # = base series + local offset (same construction as the peak).
    base_series = []
    try:
        _bf = base_pred.get("forecast") or []
        if isinstance(_bf, list) and len(_bf) >= hours:
            base_series = _bf
    except Exception:
        base_series = []

    sensor_info = None
    if "get_kecamatan_summary" in globals():
        try:
            legacy_kec = _invoke_endpoint_fn(get_kecamatan_summary, hours=hours)
            if isinstance(legacy_kec, dict):
                sensor_info = legacy_kec.get("sensor")
        except Exception as e:
            print(f"[WARN] get_kecamatan_summary fallback: {e}")

    items = []
    for rec in _ALL_KEL:
        if kecamatan and rec["kecamatan"].lower() != kecamatan.strip().lower():
            continue

        adm4 = rec["adm4"]
        w_entry = kel_weather_map.get(adm4) or _bmkg_observer._build_fallback_entry(adm4)
        rain_mm = float(w_entry.get("rainfall_mm", 0.0) or 0.0)
        wind_ms = float(w_entry.get("wind_speed_ms", 0.0) or 0.0)

        offset = _local_kelurahan_offset(rec["zona"], rain_mm, wind_ms)
        peak_eff = round(base_peak + offset, 3)
        status = _status_from_thresholds(peak_eff, rec["waspada"], rec["siaga"])

        # Value AT the selected target hour (last rollout step). Falls back
        # to the peak when the base series is unavailable.
        target_eff = peak_eff
        target_time = base_peak_time
        try:
            if base_series:
                _trow = base_series[hours - 1]
                target_eff = round(float(_trow.get("effective_wl", peak_eff)) + offset, 3)
                target_time = _trow.get("full_time") or base_peak_time
        except Exception:
            pass
        target_status = _status_from_thresholds(target_eff, rec["waspada"], rec["siaga"])

        items.append({
            "adm4": adm4,
            "kelurahan": rec["kelurahan"],
            "kecamatan": rec["kecamatan"],
            "zona": rec["zona"],
            "elevasi_mdpl": rec["elevasi_mdpl"],
            "lat": rec["lat"],
            "lon": rec["lon"],
            "is_approx_location": rec.get("is_approx_location", False),
            "no_data": is_no_data_entry(w_entry),
            "waspada": rec["waspada"],
            "siaga": rec["siaga"],
            "peak_effective_m": peak_eff,
            "effective_peak_m": peak_eff,
            "peak_time": base_peak_time,
            "status": status,
            "sira_status": _build_sira_status(status),
            "target_effective_m": target_eff,
            "target_time": target_time,
            "target_status": target_status,
            "target_sira_status": _build_sira_status(target_status),
            "target_horizon_hour": hours,
            "deskripsi": rec["deskripsi"],
            "weather": {
                "temperature_c": w_entry.get("temperature_c", 29.0),
                "humidity_pct": w_entry.get("humidity_pct", 75),
                "rainfall_mm": rain_mm,
                "wind_speed_kmh": w_entry.get("wind_speed_kmh", 7.0),
                "wind_speed_ms": wind_ms,
                "wind_dir": w_entry.get("wind_dir", "Barat Laut"),
                "wind_arrow": w_entry.get("wind_arrow", "↘"),
                "weather_code": w_entry.get("weather_code", 3),
                "weather_desc": w_entry.get("weather_desc", "Berawan"),
                "no_data": is_no_data_entry(w_entry),
            },
        })

    return {
        "updated_at": bundle.get("updated_at") or now_wib.isoformat(),
        "total": len(items),
        "sensor": sensor_info,
        "items": items,
    }


@app.get("/api/predict")
def get_kelurahan_prediction(
    adm4: _Opt[str] = None,
    kelurahan: _Opt[str] = None,
    kecamatan: _Opt[str] = None,
    hours: int = 5,
):
    hours = max(1, min(5, hours or 5))
    from datetime import datetime, timezone, timedelta
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib)

    rec = _resolve_kel(adm4=adm4, kelurahan=kelurahan, kecamatan=kecamatan)
    code = rec["adm4"]

    import time as _time
    bundle = _bmkg_observer.load_cached_or_fetch()
    w_entry = bundle.get("kelurahan_data", {}).get(code)
    # Same vintage as /api/weather/realtime: refresh this adm4 when stale so
    # hero, timeline, and coupled model never disagree. Bulk list stays cached
    # (expensive), but the requested kelurahan is always fresh.
    if not w_entry or (_time.time() - float(w_entry.get("fetched_at_ts", 0))) > 180:
        try:
            fresh = _bmkg_observer.fetch_single_realtime(adm4=code)
            if fresh:
                w_entry = fresh
        except Exception as e:
            print(f"[WARN] predict realtime refresh gagal {code}: {e}")
    if not w_entry or not w_entry.get("hourly_forecast"):
        w_entry = w_entry or _bmkg_observer._build_fallback_entry(code)
    rain_mm = float(w_entry.get("rainfall_mm", 0.0) or 0.0)
    wind_ms = float(w_entry.get("wind_speed_ms", 0.0) or 0.0)
    offset = _local_kelurahan_offset(rec["zona"], rain_mm, wind_ms)

    base = {}
    if "_legacy_predict" in globals():
        try:
            base = _invoke_endpoint_fn(_legacy_predict, kecamatan=rec["kecamatan"], hours=hours, offset=None) or {}
        except Exception as e:
            print(f"[WARN] _legacy_predict fallback di /api/predict: {e}")

    pred = dict(base) if isinstance(base, dict) else {}
    pred["adm4"] = code
    pred["kelurahan"] = rec["kelurahan"]
    pred["kecamatan"] = rec["kecamatan"]
    pred["zona"] = rec["zona"]
    pred["waspada"] = rec["waspada"]
    pred["siaga"] = rec["siaga"]
    pred["deskripsi"] = rec["deskripsi"]

    series = pred.get("series") or pred.get("timeline") or pred.get("forecast")
    if isinstance(series, list):
        adjusted_series = []
        for pt in series:
            if isinstance(pt, dict):
                item = dict(pt)
                for key in ("effective_m", "predicted_m", "water_level_m", "elevation_m", "total_m",
                             "effective_wl", "base_wl", "predicted_wl", "harmonic_ref"):
                    if isinstance(item.get(key), (int, float)):
                        item[key] = round(float(item[key]) + offset, 3)
                adjusted_series.append(item)
            else:
                adjusted_series.append(pt)
        if "series" in pred:
            pred["series"] = adjusted_series
        if "timeline" in pred:
            pred["timeline"] = adjusted_series
        if "forecast" in pred:
            pred["forecast"] = adjusted_series

    raw_peak = float(pred.get("peak_effective_m") or pred.get("effective_peak_m") or 0.45)
    new_peak = round(raw_peak + offset, 3)
    pred["peak_effective_m"] = new_peak
    pred["effective_peak_m"] = new_peak
    pred["peak_time"] = pred.get("peak_time") or now_wib.strftime("%d %b %H:%M WIB")
    pred["status"] = _status_from_thresholds(new_peak, rec["waspada"], rec["siaga"])
    pred["sira_status"] = _build_sira_status(pred["status"])
    _desc_map = {
        "Aman": "Tidak ada potensi banjir rob signifikan. Nikmati harimu dengan tenang!",
        "Waspada": "Peningkatan muka air mulai mendekati bibir saluran pesisir. Tetap waspada.",
        "Siaga": "Genangan rob berpotensi meluas di kawasan rendah. Amankan barang dan pantau jalur evakuasi.",
        "Awas": "Interaksi pasang tinggi & cuaca BMKG melewati ambang kritis. Segera evakuasi ke posko aman.",
    }
    pred["sira_status"]["description"] = _desc_map.get(pred["status"], "")
    pred["sira_status"]["siaga_code"] = {"Aman": "Siaga 4", "Waspada": "Siaga 3", "Siaga": "Siaga 2", "Awas": "Siaga 1"}.get(pred["status"], "Siaga 4")

    weather_payload = {
        "temperature_c": w_entry.get("temperature_c", 29.0),
        "humidity_pct": w_entry.get("humidity_pct", 75),
        "rainfall_mm": rain_mm,
        "wind_speed_kmh": w_entry.get("wind_speed_kmh", 7.0),
        "wind_speed_ms": wind_ms,
        "wind_dir_code": w_entry.get("wind_dir_code", "SE"),
        "wind_dir": w_entry.get("wind_dir", "Barat Laut"),
        "wind_arrow": w_entry.get("wind_arrow", "↘"),
        "weather_code": w_entry.get("weather_code", 3),
        "weather_desc": w_entry.get("weather_desc", "Berawan"),
        "observed_time_wib": w_entry.get("observed_time_wib", "-"),
        "no_data": is_no_data_entry(w_entry),
    }
    if isinstance(pred.get("weather"), dict):
        pred["weather"].update(weather_payload)
    else:
        pred["weather"] = weather_payload

    # Alias hourly BMKG agar frontend lama/baru tetap jalan.
    # Use the SAME fresh w_entry as above, not the stale bulk bundle.
    # Never serve placeholder flat series as if it were a forecast.
    try:
        _hr = w_entry.get("hourly_forecast") or []
        if _hr and not is_no_data_entry(w_entry):
            pred["hourly_weather"] = _hr
            pred["hourly_forecast"] = _hr
        else:
            pred.pop("hourly_weather", None)
            pred.pop("hourly_forecast", None)
    except Exception:
        pass

    pred["tide_source"] = _get_tide_source()

    return pred


@app.get("/api/weather/realtime")
def get_realtime_weather(
    adm4: _Opt[str] = None,
    kelurahan: _Opt[str] = None,
    kecamatan: _Opt[str] = None,
    force: bool = False,
):
    import time
    from datetime import datetime, timezone, timedelta
    wib = timezone(timedelta(hours=7))
    now_wib = datetime.now(wib)

    rec = _resolve_kel(adm4=adm4, kelurahan=kelurahan, kecamatan=kecamatan)
    code = rec["adm4"]

    bundle = _bmkg_observer.load_cached_or_fetch()
    cached_entry = bundle.get("kelurahan_data", {}).get(code)
    is_stale = not cached_entry or (time.time() - float(cached_entry.get("fetched_at_ts", 0))) > 180

    entry = None
    fetch_failed = False
    if force or is_stale:
        try:
            entry = _bmkg_observer.fetch_single_realtime(adm4=code)
        except Exception as e:
            print(f"[WARN] realtime refresh gagal {code}: {e}")
            entry = None
        if not entry:
            fetch_failed = True
    if not entry:
        entry = cached_entry
    if not entry or not entry.get("hourly_forecast"):
        try:
            entry = _bmkg_observer.fetch_single_realtime(adm4=code) or _bmkg_observer._build_fallback_entry(code)
        except Exception:
            entry = _bmkg_observer._build_fallback_entry(code)

    served_from_cache = bool(fetch_failed and entry is cached_entry)
    cache_age_min = None
    try:
        cache_age_min = max(0, int((time.time() - float(entry.get("fetched_at_ts", 0))) // 60))
    except Exception:
        pass

    raw_hourly = entry.get("hourly_forecast", [])

    def _parse_wib(ts: str):
        try:
            return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=wib)
        except Exception:
            return None

    # Timeline includes the slot containing now (floor hour) so the hero is
    # always a member of the timeline — same as bmkg.go.id's SAAT INI card,
    # which mirrors its first visible per-hour cell.
    current_hour_wib = now_wib.replace(minute=0, second=0, microsecond=0)
    served = [s for s in raw_hourly if (_parse_wib(s.get("timestamp", "")) or current_hour_wib) >= current_hour_wib]
    if not served:
        served = raw_hourly

    # Hero = slot containing now (floor hour) when available, else first
    # upcoming. At 17:06 hero is the 17:00 slot, at 17:55 hero is the 18:00
    # slot — never a fixed +1h offset.
    hero = None
    hero_kind = "next_slot"
    for s in served:
        dt = _parse_wib(s.get("timestamp", ""))
        if dt is not None and dt <= now_wib:
            hero = s
    if hero is None and served:
        hero = served[0]
    if hero is not None:
        # SAAT INI when the hero slot is the nearest available to now
        # (current hour, or next slot within ~90 min because BMKG drops the
        # elapsed hour quickly). Far-future heroes on stale caches stay
        # labelled as Prakiraan so screenshots an hour apart explain themselves.
        try:
            hero_dt = _parse_wib(hero.get("timestamp", ""))
            if hero_dt is not None:
                delta_min = (hero_dt - now_wib).total_seconds() / 60.0
                if -60.0 <= delta_min <= 90.0:
                    hero_kind = "current_slot"
        except Exception:
            pass

    cur_weather = {k: v for k, v in entry.items() if k != "hourly_forecast"}
    cur_weather["served_from_cache"] = served_from_cache
    cur_weather["fetch_failed"] = fetch_failed
    cur_weather["cache_age_min"] = cache_age_min
    cur_weather["no_data"] = is_no_data_entry(entry)
    cur_weather["hero_kind"] = hero_kind
    cur_weather["hero_slot_timestamp"] = hero.get("timestamp") if hero else None
    if is_no_data_entry(entry):
        # No real BMKG data at all: never present placeholder numbers as a
        # forecast. The UI shows an honest empty state instead.
        cur_weather["current_label"] = "Data BMKG tidak tersedia"
        cur_weather["observed_time_wib"] = "-"
        served = []
    elif hero is not None and not cur_weather.get("is_current_live"):
        # Hero must equal a served timeline slot (same vintage,
        # same request). Otherwise the hero shows one hour while the timeline
        # starts at the next hour with different temp/humidity/weather.
        for hk in ("temperature_c", "humidity_pct", "rainfall_mm",
                   "wind_speed_kmh", "wind_speed_ms", "wind_dir_code",
                   "wind_dir", "wind_arrow", "weather_code", "weather_desc",
                   "image"):
            if hk in hero:
                cur_weather[hk] = hero[hk]
        if hero_kind == "current_slot":
            cur_weather["current_label"] = f"SAAT INI • slot {hero.get('hour_label', '')}"
        else:
            cur_weather["current_label"] = f"Prakiraan {hero.get('hour_label', '')} terdekat"
        cur_weather["observed_time_wib"] = f"{now_wib.strftime('%d %b %Y %H.%M')} WIB (slot {hero.get('date_label', '')} {hero.get('hour_label', '')} WIB)".strip()
    else:
        cur_weather["observed_time_wib"] = f"{now_wib.strftime('%d %b %Y %H.%M')} WIB"

    return {
        "adm4": code,
        "kelurahan": rec["kelurahan"],
        "kecamatan": rec["kecamatan"],
        "zona": rec["zona"],
        "updated_at": now_wib.isoformat(),
        "source": f"BMKG Real-Time Observer (adm4: {code})",
        "bmkg_source": entry.get("bmkg_source", "-"),
        "bmkg_lokasi": entry.get("bmkg_lokasi", {}),
        "bmkg_adm4_mismatch": entry.get("bmkg_adm4_mismatch", False),
        "is_interpolated": entry.get("is_interpolated", False),
        "is_current_live": entry.get("is_current_live", False),
        "current_label": entry.get("current_label", "SAAT INI"),
        "slot_count": len(raw_hourly),
        "slot_intervals_min": entry.get("slot_intervals_min", []),
        "fetched_at_ts": entry.get("fetched_at_ts"),
        "analysis_date": entry.get("analysis_date"),
        "served_from_cache": served_from_cache,
        "fetch_failed": fetch_failed,
        "cache_age_min": cache_age_min,
        "no_data": is_no_data_entry(entry),
        "hero_kind": hero_kind,
        "hero_slot_timestamp": hero.get("timestamp") if hero else None,
        "tide_source": _get_tide_source(),
        "current_weather": cur_weather,
        "hourly_weather": served,
    }


@app.get("/v1/models", include_in_schema=False)
def _v1_models_hint():
    # This is a tide/weather API, not an LLM endpoint. Some local tooling
    # probes /v1/models on this port; answer explicitly instead of a bare 404.
    from fastapi.responses import JSONResponse as _JR
    return _JR(
        status_code=404,
        content={
            "detail": "Sira API has no /v1/models. This is the Sira tide x BMKG backend (see /health and /api/*). Point your LLM client at its own port.",
        },
    )


@app.post("/api/sync")
def sync_all_sources():
    bundle = _bmkg_observer.scrape_all_kelurahan()
    return {
        "status": "ok",
        "message": "Data live diperbarui.",
        "updated_at": bundle.get("updated_at"),
        "kelurahan_count": len(bundle.get("kelurahan_data", {})),
    }

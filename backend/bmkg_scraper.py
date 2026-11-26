from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import urllib3

from semarang_wilayah import (
    ALL_KELURAHAN_LIST,
    DEFAULT_ADM4,
    KELURAHAN_BY_ADM4,
    resolve_kelurahan_record,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

WIB = timezone(timedelta(hours=7))

# Bump this whenever the on-disk cache format changes. Old caches (repeat-fill
# per-1-jam, or coarse public-only 3-hourly from wrong portal params) are
# rejected so mixed-format data can't be served after deploy.
CACHE_SCHEMA_VERSION = 3
CACHE_SOURCE_MODE_NATIVE = "bmkg_realtime_adm4_native"

WIND_DIR_MAP: Dict[str, Tuple[str, str]] = {
    "N": ("Utara", "↓"),
    "NNE": ("Utara Timur Laut", "↙"),
    "NE": ("Timur Laut", "↙"),
    "ENE": ("Timur Timur Laut", "↙"),
    "E": ("Timur", "←"),
    "ESE": ("Timur Tenggara", "↖"),
    "SE": ("Tenggara", "↖"),
    "SSE": ("Selatan Tenggara", "↖"),
    "S": ("Selatan", "↑"),
    "SSW": ("Selatan Barat Daya", "↗"),
    "SW": ("Barat Daya", "↗"),
    "WSW": ("Barat Barat Daya", "↗"),
    "W": ("Barat", "→"),
    "WNW": ("Barat Barat Laut", "↘"),
    "NW": ("Barat Laut", "↘"),
    "NNW": ("Utara Barat Laut", "↘"),
    "VARIABLE": ("Berubah-ubah", "↻"),
}

BULAN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def _format_tanggal_id(dt: datetime) -> str:
    return f"{dt.day:02d} {BULAN_ID[dt.month - 1]} {dt.year}"


def _translate_wind(wd_raw: str) -> Tuple[str, str]:
    code = (wd_raw or "NE").strip().upper()
    return WIND_DIR_MAP.get(code, (code, "↙"))


def is_no_data_entry(entry: Any) -> bool:
    """True when a kelurahan weather entry carries no real BMKG data.

    Covers new placeholder entries (no_data=True), legacy pre-flag
    placeholders identifiable by source_mode, and empty/missing payloads.
    """
    if not isinstance(entry, dict):
        return True
    if entry.get("no_data") is True:
        return True
    if entry.get("source_mode") == "fallback_cache":
        return True
    return not entry.get("hourly_forecast")


def _http_get_json(url: str, params: Dict[str, str], session: Optional[requests.Session] = None) -> Optional[Dict[str, Any]]:
    client = session or requests
    try:
        resp = client.get(url, params=params, timeout=8, verify=False)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass

    query = "&".join(f"{k}={v}" for k, v in params.items())
    full_url = f"{url}?{query}" if query else url
    try:
        proc = subprocess.run(
            [
                "curl", "-sS", "-L", "--max-time", "12",
                "-H", "Accept: application/json",
                "-H", "Referer: https://www.bmkg.go.id/",
                "-H", "User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
                full_url,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
            return json.loads(proc.stdout)
    except Exception:
        pass
    return None


class BMKGWeatherScraper:
    PORTAL_URL = "https://cuaca.bmkg.go.id/api/df/v1/forecast/adm"
    PUBLIC_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"

    def __init__(self, cache_path: Optional[str] = None) -> None:
        base_backend = Path(__file__).resolve().parent
        self.cache_path = Path(cache_path) if cache_path else (base_backend / "data" / "bmkg_semarang_cache.json")
        self.log_path = base_backend / "data" / "coupled_observation_log.csv"
        self._cache_lock = threading.Lock()
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
            "Accept": "application/json",
            "Referer": "https://www.bmkg.go.id/",
        })

    def _write_cache_atomically(self, payload: Dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.cache_path.stem + "_", suffix=".tmp",
            dir=str(self.cache_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_name, self.cache_path)
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
            except Exception:
                pass

    def _read_cache_unlocked(self) -> Dict[str, Any]:
        if not self.cache_path.exists():
            return {"kelurahan_data": {}}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {"kelurahan_data": {}}

    def _query_bmkg_adm4(self, adm4: str) -> Tuple[Optional[Dict[str, Any]], str]:
        # Portal cuaca.bmkg.go.id expects FULL hierarchical codes, e.g.
        # adm1=33, adm2=33.74, adm3=33.74.10, adm4=33.74.10.1005.
        # Sending split parts (74 / 10) returns 404 -> silent fallback to the
        # coarse 3-hourly public API, which is why schedules looked sparse.
        parts = adm4.split(".")
        if len(parts) == 4:
            portal_params = {
                "adm1": parts[0],
                "adm2": f"{parts[0]}.{parts[1]}",
                "adm3": f"{parts[0]}.{parts[1]}.{parts[2]}",
                "adm4": adm4,
            }
            payload = _http_get_json(self.PORTAL_URL, portal_params, self.session)
            if payload and payload.get("data"):
                return payload, "portal"
        return _http_get_json(self.PUBLIC_URL, {"adm4": adm4}, self.session), "public"

    def _parse_slot_item(self, item: Dict[str, Any], dt_wib: datetime) -> Dict[str, Any]:
        ws_kmh = round(float(item.get("ws", 0.0) or 0.0), 1)
        wd_code = str(item.get("wd") or "NE").upper()
        wd_id, wd_arrow = _translate_wind(wd_code)
        rain_mm = float(item.get("tp", 0.0) or 0.0)
        # Keep BMKG's own icon so the frontend can render pixel-identical
        # imagery (moon variants at night). Fallback rendering stays local.
        img = item.get("image") or None
        return {
            "dt": dt_wib,
            "timestamp": dt_wib.strftime("%Y-%m-%d %H:%M:%S"),
            "local_datetime": dt_wib.strftime("%Y-%m-%d %H:%M:%S"),
            "date_label": _format_tanggal_id(dt_wib),
            "hour_label": dt_wib.strftime("%H.%M"),
            "temperature_c": round(float(item.get("t", 30.0) or 30.0), 1),
            "humidity_pct": round(float(item.get("hu", 70.0) or 70.0)),
            "wind_speed_kmh": ws_kmh,
            "wind_speed_ms": round(ws_kmh / 3.6, 2),
            "wind_dir_code": wd_code,
            "wind_dir": wd_id,
            "wind_arrow": wd_arrow,
            "weather_code": int(item.get("weather", 0) or 0),
            "weather_desc": str(item.get("weather_desc") or "Cerah"),
            "image": img,
            # BMKG model run that produced this slot. Surfacing it lets the
            # UI prove vintage instead of guessing why desc differs from site.
            "analysis_date": item.get("analysis_date"),
            "rainfall_mm": round(rain_mm, 2),
            "precipitation_mm": round(rain_mm, 2),
        }

    def _parse_bmkg_slots(self, payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        data_list = payload.get("data", [])
        if not data_list:
            return [], None

        first_entry = data_list[0]
        cuaca_groups = first_entry.get("cuaca", [])
        raw_slots: List[Dict[str, Any]] = []

        for group in cuaca_groups:
            if not isinstance(group, list):
                continue
            for item in group:
                dt_str = item.get("local_datetime") or item.get("datetime")
                if not dt_str:
                    continue
                try:
                    # BMKG may return "2026-11-21 02:00:00" or ISO
                    # "2026-11-21T02:00:00Z" / "+07:00". Normalize first.
                    s = str(dt_str).strip().replace("T", " ")
                    # Strip trailing timezone tokens: "Z", "+07:00", " +0700"
                    if s.endswith("Z"):
                        s = s[:-1]
                    # Remove "+07:00" / "+0700" suffix if present
                    if len(s) > 19 and (s[19] == "+" or (s[19] == " " and "+" in s)):
                        s = s[:19]
                    s = s.strip()[:19]
                    dt_wib = datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=WIB)
                except ValueError:
                    continue
                raw_slots.append(self._parse_slot_item(item, dt_wib))

        raw_slots.sort(key=lambda x: x["dt"])

        # Dedupe by timestamp: portal/public payloads sometimes repeat slots
        # across cuaca groups. Duplicates would look like skipped hours.
        seen: set = set()
        deduped: List[Dict[str, Any]] = []
        for s in raw_slots:
            if s["timestamp"] in seen:
                continue
            seen.add(s["timestamp"])
            deduped.append(s)
        raw_slots = deduped

        current_raw = first_entry.get("current") or first_entry.get("nowcast") or payload.get("current")
        parsed_current = None
        if isinstance(current_raw, dict) and ("t" in current_raw or "weather_desc" in current_raw):
            parsed_current = self._parse_slot_item(current_raw, datetime.now(WIB))

        return raw_slots, parsed_current

    def _expand_hourly_official(self, slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Exact BMKG native mode: no fabrication, no repeat-fill.
        # Return native BMKG time steps as-is, stripped of internal `dt`.
        native: List[Dict[str, Any]] = []
        for cur in slots:
            item = {k: v for k, v in cur.items() if k != "dt"}
            item["is_interpolated"] = False
            native.append(item)
        return native

    def _fetch_exact_adm4(self, adm4: str) -> Optional[Dict[str, Any]]:
        meta = KELURAHAN_BY_ADM4.get(adm4, KELURAHAN_BY_ADM4[DEFAULT_ADM4])
        payload, bmkg_source = self._query_bmkg_adm4(meta["adm4"])
        if not payload:
            return None

        slots, parsed_current = self._parse_bmkg_slots(payload)
        if not slots:
            return None

        # Verify BMKG echoes back the requested adm4. If BMKG ever normalizes
        # an unknown/new code to the nearest area, flag it instead of
        # silently mislabeling another village's weather as ours.
        bmkg_lokasi: Dict[str, Any] = {}
        bmkg_adm4_mismatch = False
        try:
            _dl = (payload.get("data") or [{}])[0].get("lokasi", {}) or {}
            bmkg_lokasi = {
                "adm4": _dl.get("adm4"),
                "desa": _dl.get("desa"),
                "kecamatan": _dl.get("kecamatan"),
            }
            if bmkg_lokasi.get("adm4") and bmkg_lokasi["adm4"] != meta["adm4"]:
                bmkg_adm4_mismatch = True
                print(f"[WARN] BMKG adm4 echo mismatch: requested {meta['adm4']} got {bmkg_lokasi['adm4']}")
        except Exception:
            pass

        # Exact native BMKG steps (no hourly repeat-fill).
        hourly = self._expand_hourly_official(slots)
        now_wib = datetime.now(WIB)
        next_hour_wib = now_wib.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

        upcoming_here = [
            s for s in hourly
            if datetime.strptime(s["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=WIB) >= next_hour_wib
        ]
        hero_slot = upcoming_here[0] if upcoming_here else hourly[0]
        # Prefer live BMKG current/nowcast when the API provides it.
        # Otherwise the hero MUST be the same slot the timeline starts with
        # (first upcoming) so hero and timeline can never disagree with each
        # other or with bmkg.go.id's first column. Never claim "SAAT INI"
        # for a forecast slot.
        is_current_live = parsed_current is not None
        saat_ini_src = parsed_current if parsed_current else hero_slot
        current_label = "SAAT INI" if is_current_live else f"Prakiraan {hero_slot['hour_label']} terdekat"
        if is_current_live:
            observed_wib = f"{_format_tanggal_id(now_wib)} {now_wib.strftime('%H.%M')} WIB"
        else:
            observed_wib = f"{hero_slot['date_label']} {hero_slot['hour_label']} WIB"

        # Interval transparency: e.g. [60, 60, ..., 180] minutes. Frontend can
        # render "per 1 jam, lalu per 3 jam (jadwal asli BMKG)" from this.
        intervals_min: List[int] = []
        for i in range(1, min(len(hourly), 25)):
            try:
                a = datetime.strptime(hourly[i - 1]["timestamp"], "%Y-%m-%d %H:%M:%S")
                b = datetime.strptime(hourly[i]["timestamp"], "%Y-%m-%d %H:%M:%S")
                intervals_min.append(int((b - a).total_seconds() // 60))
            except Exception:
                break

        return {
            "adm4": meta["adm4"],
            "kelurahan": meta["kelurahan"],
            "kecamatan": meta["kecamatan"],
            "zona": meta["zona"],
            "fetched_at_ts": time.time(),
            "is_realtime_bmkg": True,
            "is_interpolated": False,
            "no_data": False,
            "is_current_live": is_current_live,
            "current_label": current_label,
            "bmkg_source": bmkg_source,
            "bmkg_lokasi": bmkg_lokasi,
            "bmkg_adm4_mismatch": bmkg_adm4_mismatch,
            "analysis_date": saat_ini_src.get("analysis_date"),
            "slot_count": len(hourly),
            "slot_intervals_min": intervals_min,
            "source_mode": "bmkg_realtime_adm4_native",
            "temperature_c": saat_ini_src["temperature_c"],
            "humidity_pct": saat_ini_src["humidity_pct"],
            "rainfall_mm": saat_ini_src["rainfall_mm"],
            "wind_speed_kmh": saat_ini_src["wind_speed_kmh"],
            "wind_speed_ms": saat_ini_src["wind_speed_ms"],
            "wind_dir_code": saat_ini_src["wind_dir_code"],
            "wind_dir": saat_ini_src["wind_dir"],
            "wind_arrow": saat_ini_src["wind_arrow"],
            "weather_code": saat_ini_src["weather_code"],
            "weather_desc": saat_ini_src["weather_desc"],
            "image": saat_ini_src.get("image"),
            "observed_time_wib": observed_wib,
            # Store the FULL native schedule in cache. Filtering to upcoming
            # happens per-request in /api/weather/realtime so the cache never
            # shrinks over time.
            "hourly_forecast": hourly[:96],
        }

    def fetch_single_realtime(self, adm4: Optional[str] = None, kelurahan: Optional[str] = None) -> Optional[Dict[str, Any]]:
        rec = resolve_kelurahan_record(adm4=adm4, kelurahan=kelurahan)
        code = rec["adm4"]
        fetched = self._fetch_exact_adm4(code)
        if not fetched:
            # One retry: transient throttle/timeout should not immediately
            # degrade into a placeholder entry.
            time.sleep(1.5)
            try:
                fetched = self._fetch_exact_adm4(code)
            except Exception:
                fetched = None
        if fetched:
            with self._cache_lock:
                cached = self._read_cache_unlocked()
                cached.setdefault("kelurahan_data", {})[code] = fetched
                cached["updated_at"] = datetime.now(WIB).isoformat()
                cached["source"] = "BMKG Real-Time Observer (177 Kelurahan adm4)"
                cached["cache_schema_version"] = CACHE_SCHEMA_VERSION
                self._write_cache_atomically(cached)
        return fetched

    def _build_fallback_entry(self, adm4: str = DEFAULT_ADM4) -> Dict[str, Any]:
        meta = KELURAHAN_BY_ADM4.get(adm4, KELURAHAN_BY_ADM4[DEFAULT_ADM4])
        now_wib = datetime.now(WIB).replace(minute=0, second=0, microsecond=0)
        hourly = []
        for h in range(48):
            dt_h = now_wib + timedelta(hours=h)
            hourly.append({
                "timestamp": dt_h.strftime("%Y-%m-%d %H:%M:%S"),
                "local_datetime": dt_h.strftime("%Y-%m-%d %H:%M:%S"),
                "date_label": _format_tanggal_id(dt_h),
                "hour_label": dt_h.strftime("%H.%M"),
                "temperature_c": 29.0,
                "humidity_pct": 75,
                "wind_speed_kmh": 7.0,
                "wind_speed_ms": 1.94,
                "wind_dir_code": "NW",
                "wind_dir": "Barat Laut",
                "wind_arrow": "↘",
                "weather_code": 3,
                "weather_desc": "Berawan",
                "rainfall_mm": 0.0,
                "precipitation_mm": 0.0,
                "is_interpolated": False,
            })
        cur = hourly[0]
        return {
            "adm4": meta["adm4"],
            "kelurahan": meta["kelurahan"],
            "kecamatan": meta["kecamatan"],
            "zona": meta["zona"],
            "fetched_at_ts": time.time(),
            "is_realtime_bmkg": False,
            "is_interpolated": False,
            # Honest placeholder: flat values exist only for type stability.
            # Display layers must check no_data and show "tidak tersedia"
            # instead of these numbers.
            "no_data": True,
            "is_current_live": False,
            "current_label": f"Prakiraan {cur['hour_label']} terdekat",
            "bmkg_source": "fallback",
            "analysis_date": None,
            "slot_count": len(hourly),
            "slot_intervals_min": [60] * (len(hourly) - 1),
            "source_mode": "fallback_cache",
            "temperature_c": cur["temperature_c"],
            "humidity_pct": cur["humidity_pct"],
            "rainfall_mm": cur["rainfall_mm"],
            "wind_speed_kmh": cur["wind_speed_kmh"],
            "wind_speed_ms": cur["wind_speed_ms"],
            "wind_dir_code": cur["wind_dir_code"],
            "wind_dir": cur["wind_dir"],
            "wind_arrow": cur["wind_arrow"],
            "weather_code": cur["weather_code"],
            "weather_desc": cur["weather_desc"],
            "image": None,
            "observed_time_wib": f"{cur['date_label']} {cur['hour_label']} WIB",
            "hourly_forecast": hourly,
        }

    def scrape_all_kelurahan(self) -> Dict[str, Any]:
        with self._cache_lock:
            existing = self._read_cache_unlocked()
            existing_kel: Dict[str, Any] = existing.get("kelurahan_data", {})
            # Drop old-format entries (repeat-fill per-1-jam) so they can't mix
            # with native schedules after deploy.
            if existing.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
                existing_kel = {}

        kel_results: Dict[str, Any] = {}
        live_count = 0
        pending_codes: list = []

        # Dibatasi 4 worker + jeda agar tidak kena throttle 403 dari API BMKG.
        with ThreadPoolExecutor(max_workers=4) as pool:
            future_map = {pool.submit(self._fetch_exact_adm4, rec["adm4"]): rec["adm4"] for rec in ALL_KELURAHAN_LIST}
            for fut in as_completed(future_map):
                adm4 = future_map[fut]
                try:
                    fetched = fut.result()
                except Exception:
                    fetched = None
                time.sleep(0.4)
                if fetched:
                    kel_results[adm4] = fetched
                    live_count += 1
                elif adm4 in existing_kel and existing_kel[adm4].get("hourly_forecast"):
                    # Serve last-known-good (even if stale/old-format) instead
                    # of fabricating flat dummy numbers. Age is visible via
                    # fetched_at_ts; display layers flag source_mode.
                    kel_results[adm4] = existing_kel[adm4]
                else:
                    pending_codes.append(adm4)

        # Second chance, sequential with backoff, only for codes with nothing
        # usable. Throttle usually clears after a short wait.
        for adm4 in pending_codes:
            if adm4 in kel_results:
                continue
            time.sleep(1.5)
            try:
                fetched = self._fetch_exact_adm4(adm4)
            except Exception:
                fetched = None
            if fetched:
                kel_results[adm4] = fetched
                live_count += 1
            elif adm4 in existing_kel and existing_kel[adm4].get("hourly_forecast"):
                kel_results[adm4] = existing_kel[adm4]
            else:
                # Cold start with no cache at all: honest placeholder, flagged
                # no_data so the UI shows "tidak tersedia", never fake weather.
                kel_results[adm4] = self._build_fallback_entry(adm4)

        print(f"[BMKG] Live refresh 177 kelurahan selesai: {live_count}/{len(ALL_KELURAHAN_LIST)} adm4 live real-time")
        wrapped = {
            "updated_at": datetime.now(WIB).isoformat(),
            "source": "BMKG Real-Time Observer (177 Kelurahan adm4)",
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "kelurahan_data": kel_results,
        }
        with self._cache_lock:
            self._write_cache_atomically(wrapped)
        return wrapped

    def scrape_all_semarang(self) -> Dict[str, Any]:
        return self.scrape_all_kelurahan()

    def load_cached_or_fetch(self) -> Dict[str, Any]:
        if self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                kel_data = cached.get("kelurahan_data", {})
                if len(kel_data) >= 170 and cached.get("cache_schema_version") == CACHE_SCHEMA_VERSION:
                    return cached
            except Exception:
                pass
        return self.scrape_all_kelurahan()

    def log_coupled_snapshot(self, water_level: float, harmonic_wl: float, bmkg_data: Dict[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.log_path.exists()
        kel_map = bmkg_data.get("kelurahan_data", bmkg_data)
        ref_kel = kel_map.get(DEFAULT_ADM4, {})
        with open(self.log_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("timestamp,water_level,harmonic_wl,rainfall_mm,wind_speed_ms,temperature_c,humidity_pct\n")
            f.write(
                f"{datetime.now(WIB).isoformat()},{water_level:.4f},{harmonic_wl:.4f},"
                f"{ref_kel.get('rainfall_mm', 0.0)},{ref_kel.get('wind_speed_ms', 0.0)},"
                f"{ref_kel.get('temperature_c', 30.0)},{ref_kel.get('humidity_pct', 75.0)}\n"
            )


if __name__ == "__main__":
    s = BMKGWeatherScraper()
    s.scrape_all_kelurahan()

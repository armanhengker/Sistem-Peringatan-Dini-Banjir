from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import requests


FALLBACK_STATIONS: list[dict[str, Any]] = [
    {"code": "SMRG", "name": "Tanjung Mas, Semarang", "region": "Jawa", "lat": -6.94773, "lon": 110.42004},
    {"code": "CLCP", "name": "Cilacap", "region": "Jawa", "lat": -7.74500, "lon": 109.01500},
    {"code": "TPJK", "name": "Tanjung Priok, Jakarta", "region": "Jawa", "lat": -6.10500, "lon": 106.88500},
    {"code": "CRBN", "name": "Cirebon", "region": "Jawa", "lat": -6.71500, "lon": 108.57300},
    {"code": "PRBL", "name": "Probolinggo", "region": "Jawa", "lat": -7.72800, "lon": 113.21500},
    {"code": "BNTG", "name": "Benoa, Bali", "region": "Bali & Nusa Tenggara", "lat": -8.74500, "lon": 115.21200},
    {"code": "BLWN", "name": "Belawan, Medan", "region": "Sumatera", "lat": 3.78500, "lon": 98.69000},
    {"code": "PDNG", "name": "Teluk Bayur, Padang", "region": "Sumatera", "lat": -1.00000, "lon": 100.36500},
    {"code": "PNTK", "name": "Pontianak", "region": "Kalimantan", "lat": -0.02000, "lon": 109.33000},
    {"code": "BPN", "name": "Balikpapan", "region": "Kalimantan", "lat": -1.27000, "lon": 116.81000},
    {"code": "MKSR", "name": "Makassar", "region": "Sulawesi", "lat": -5.11500, "lon": 119.40500},
    {"code": "BITG", "name": "Bitung", "region": "Sulawesi", "lat": 1.44000, "lon": 125.19000},
    {"code": "AMBN", "name": "Ambon", "region": "Maluku & Papua", "lat": -3.69500, "lon": 128.17500},
    {"code": "JYPR", "name": "Jayapura", "region": "Maluku & Papua", "lat": -2.53500, "lon": 140.71500},
]


def infer_region_from_coords(lat: float, lon: float) -> str:
    """Mengelompokkan wilayah Indonesia berdasarkan koordinat geografis."""
    if lon < 105.5 and lat > -6.0:
        return "Sumatera"
    if 105.0 <= lon <= 114.6 and -8.9 <= lat <= -5.5:
        return "Jawa"
    if 114.6 < lon <= 127.5 and lat <= -7.2:
        return "Bali & Nusa Tenggara"
    if 108.5 <= lon <= 119.0 and -4.5 <= lat <= 4.5:
        return "Kalimantan"
    if 118.5 < lon <= 125.8 and -6.0 <= lat <= 2.0:
        return "Sulawesi"
    return "Maluku & Papua"


class StationRegistry:
    BASE_URL = "https://srgi.big.go.id"

    def __init__(self, cache_path: str = "data/raw/stations_list.json"):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def fetch_from_srgi(self) -> list[dict[str, Any]]:
        """Mengekstrak daftar stasiun aktif & koordinat langsung dari halaman SRGI BIG."""
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(f"{self.BASE_URL}/tides/smrg", headers=headers, timeout=15)
        resp.raise_for_status()
        raw_html = resp.text

        stations: list[dict[str, Any]] = []
        match = re.search(r'pasut_stasiuns_unique\s*=\s*["\'](\[.*?\])["\']', raw_html, flags=re.DOTALL)
        if match:
            decoded = html.unescape(match.group(1))
            items = json.loads(decoded)
            for item in items:
                if not isinstance(item, dict):
                    continue
                code = str(
                    item.get("kode_stasiun")
                    or item.get("kode")
                    or item.get("code")
                    or item.get("stasiun")
                    or ""
                ).strip().upper()
                if not code:
                    continue

                name = str(
                    item.get("nama_stasiun")
                    or item.get("nama")
                    or item.get("name")
                    or item.get("lokasi")
                    or code
                ).strip()

                try:
                    lat = float(item.get("latitude") or item.get("lat") or 0.0)
                    lon = float(item.get("longitude") or item.get("lon") or item.get("lng") or 0.0)
                except (TypeError, ValueError):
                    lat, lon = 0.0, 0.0

                prov = str(item.get("provinsi") or item.get("province") or "").strip()
                region = prov if prov else (infer_region_from_coords(lat, lon) if lat != 0.0 else "Lainnya")

                stations.append({
                    "code": code,
                    "name": name,
                    "region": region,
                    "lat": lat,
                    "lon": lon,
                })

        if stations:
            # Hilangkan duplikasi kode stasiun
            unique_map = {s["code"]: s for s in stations}
            cleaned = sorted(unique_map.values(), key=lambda x: (x["region"], x["name"]))
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(cleaned, f, ensure_ascii=False, indent=2)
            return cleaned

        return FALLBACK_STATIONS

    def get_stations(self, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Memuat daftar stasiun dari cache lokal atau menyinkronkan ulang dari SRGI."""
        if not force_refresh and self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    return data
            except Exception:
                pass

        try:
            return self.fetch_from_srgi()
        except Exception:
            return FALLBACK_STATIONS

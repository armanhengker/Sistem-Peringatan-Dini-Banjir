from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

CONFIG_PATH = Path("data/kecamatan_config.json")

DEFAULT_KECAMATAN_SEMARANG: List[Dict[str, Any]] = [
    {"kecamatan": "Semarang Utara", "zona": "Pesisir", "lat": -6.9535, "lon": 110.4185, "offset_m": 0.14, "ambang_waspada": 0.32, "ambang_siaga": 0.45, "keterangan": "Kawasan pelabuhan Tanjung Mas & Bandarharjo, rawan rob dan penurunan muka tanah."},
    {"kecamatan": "Genuk", "zona": "Pesisir", "lat": -6.9582, "lon": 110.4765, "offset_m": 0.16, "ambang_waspada": 0.30, "ambang_siaga": 0.42, "keterangan": "Kawasan industri Terboyo & Kaligawe, elevasi rendah dengan laju subsidence tinggi."},
    {"kecamatan": "Tugu", "zona": "Pesisir", "lat": -6.9735, "lon": 110.3442, "offset_m": 0.11, "ambang_waspada": 0.34, "ambang_siaga": 0.48, "keterangan": "Pesisir barat Semarang (Mangkang–Tugurejo), dipengaruhi pasang surut dan muara sungai."},
    {"kecamatan": "Semarang Barat", "zona": "Pesisir", "lat": -6.9768, "lon": 110.3885, "offset_m": 0.10, "ambang_waspada": 0.35, "ambang_siaga": 0.48, "keterangan": "Kawasan PRPP, Tawangsari, dan hilir Banjir Kanal Barat."},
    {"kecamatan": "Semarang Timur", "zona": "Dataran Rendah", "lat": -6.9785, "lon": 110.4368, "offset_m": 0.09, "ambang_waspada": 0.36, "ambang_siaga": 0.50, "keterangan": "Kawasan Kemijen & Rejomulyo, rentan backwater drainase saat pasang tinggi."},
    {"kecamatan": "Gayamsari", "zona": "Dataran Rendah", "lat": -6.9942, "lon": 110.4475, "offset_m": 0.07, "ambang_waspada": 0.38, "ambang_siaga": 0.52, "keterangan": "Dilintasi Banjir Kanal Timur, terdampak kenaikan muka air muara."},
    {"kecamatan": "Semarang Tengah", "zona": "Dataran Rendah", "lat": -6.9845, "lon": 110.4182, "offset_m": 0.06, "ambang_waspada": 0.40, "ambang_siaga": 0.54, "keterangan": "Pusat kota & Kota Lama, sistem polder aktif menahan intrusi pasang."},
    {"kecamatan": "Pedurungan", "zona": "Dataran Rendah", "lat": -7.0055, "lon": 110.4712, "offset_m": 0.04, "ambang_waspada": 0.42, "ambang_siaga": 0.58, "keterangan": "Dataran rendah timur kota, dipengaruhi kapasitas saluran drainase sekunder."},
    {"kecamatan": "Semarang Selatan", "zona": "Transisi", "lat": -7.0012, "lon": 110.4158, "offset_m": 0.02, "ambang_waspada": 0.46, "ambang_siaga": 0.62, "keterangan": "Zona peralihan dataran rendah ke perbukitan tengah."},
    {"kecamatan": "Candisari", "zona": "Perbukitan", "lat": -7.0185, "lon": 110.4235, "offset_m": -0.05, "ambang_waspada": 0.55, "ambang_siaga": 0.72, "keterangan": "Topografi perbukitan, aman dari genangan rob langsung."},
    {"kecamatan": "Gajahmungkur", "zona": "Perbukitan", "lat": -7.0152, "lon": 110.4045, "offset_m": -0.04, "ambang_waspada": 0.54, "ambang_siaga": 0.70, "keterangan": "Kawasan perbukitan barat daya, berperan sebagai daerah tangkapan air."},
    {"kecamatan": "Ngaliyan", "zona": "Transisi", "lat": -7.0015, "lon": 110.3485, "offset_m": 0.01, "ambang_waspada": 0.48, "ambang_siaga": 0.65, "keterangan": "Wilayah barat, sebagian area hilir berbatasan dengan Kecamatan Tugu."},
    {"kecamatan": "Tembalang", "zona": "Perbukitan", "lat": -7.0558, "lon": 110.4435, "offset_m": -0.08, "ambang_waspada": 0.60, "ambang_siaga": 0.80, "keterangan": "Dataran tinggi tenggara, limpasan hujan mengalir ke hilir pesisir."},
    {"kecamatan": "Banyumanik", "zona": "Perbukitan", "lat": -7.0685, "lon": 110.4155, "offset_m": -0.10, "ambang_waspada": 0.62, "ambang_siaga": 0.82, "keterangan": "Kawasan selatan dataran tinggi, tidak terdampak pasang surut laut."},
    {"kecamatan": "Gunungpati", "zona": "Perbukitan", "lat": -7.0942, "lon": 110.3885, "offset_m": -0.12, "ambang_waspada": 0.65, "ambang_siaga": 0.85, "keterangan": "Kawasan hulu selatan Kota Semarang."},
    {"kecamatan": "Mijen", "zona": "Perbukitan", "lat": -7.0625, "lon": 110.3245, "offset_m": -0.09, "ambang_waspada": 0.60, "ambang_siaga": 0.80, "keterangan": "Dataran tinggi barat daya Kota Semarang."},
]


def _save_kecamatan_data(items: List[Dict[str, Any]]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def load_kecamatan_data() -> List[Dict[str, Any]]:
    if not CONFIG_PATH.exists():
        defaults = deepcopy(DEFAULT_KECAMATAN_SEMARANG)
        _save_kecamatan_data(defaults)
        return defaults

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and len(data) > 0:
            return data
    except Exception:
        pass

    defaults = deepcopy(DEFAULT_KECAMATAN_SEMARANG)
    _save_kecamatan_data(defaults)
    return defaults


def update_kecamatan_calibration(
    kecamatan: str,
    offset_m: float,
    ambang_waspada: float,
    ambang_siaga: float,
) -> Dict[str, Any]:
    items = load_kecamatan_data()
    updated_item: Optional[Dict[str, Any]] = None
    for item in items:
        if item["kecamatan"].lower() == kecamatan.lower():
            item["offset_m"] = round(float(offset_m), 3)
            item["ambang_waspada"] = round(float(ambang_waspada), 3)
            item["ambang_siaga"] = round(float(ambang_siaga), 3)
            updated_item = item
            break

    if not updated_item:
        raise ValueError(f"Kecamatan '{kecamatan}' tidak ditemukan.")

    _save_kecamatan_data(items)
    return updated_item


def reset_kecamatan_calibration(kecamatan: Optional[str] = None) -> List[Dict[str, Any]]:
    defaults = deepcopy(DEFAULT_KECAMATAN_SEMARANG)
    if not kecamatan:
        _save_kecamatan_data(defaults)
        return defaults

    items = load_kecamatan_data()
    default_map = {d["kecamatan"].lower(): d for d in defaults}
    target_key = kecamatan.lower()
    if target_key not in default_map:
        raise ValueError(f"Kecamatan '{kecamatan}' tidak ditemukan.")

    for i, item in enumerate(items):
        if item["kecamatan"].lower() == target_key:
            items[i] = deepcopy(default_map[target_key])
            break

    _save_kecamatan_data(items)
    return items


def evaluate_kecamatan_status(effective_wl: float, waspada: float, siaga: float) -> str:
    if effective_wl >= siaga:
        return "Siaga Rob"
    if effective_wl >= waspada:
        return "Waspada"
    return "Aman"

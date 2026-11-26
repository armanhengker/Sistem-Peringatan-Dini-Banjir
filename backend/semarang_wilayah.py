from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_ADM4 = "33.74.02.1001"  # Kel. Bandarharjo, Kec. Semarang Utara

RAW_SEMARANG_HIERARCHY: List[Dict[str, Any]] = [
    {
        "kecamatan": "Semarang Tengah",
        "code": "33.74.01",
        "lat": -6.9825,
        "lon": 110.4225,
        "zona": "Dataran Rendah",
        "elevasi_mdpl": 3.2,
        "waspada": 0.55,
        "siaga": 0.75,
        "deskripsi": "Pusat kota & kawasan Simpang Lima, dipengaruhi drainase Kali Semarang dan saluran kota.",
        "kelurahan": [
            ("33.74.01.1001", "Miroto"),
            ("33.74.01.1002", "Brumbungan"),
            ("33.74.01.1003", "Jagalan"),
            ("33.74.01.1004", "Kranggan"),
            ("33.74.01.1005", "Gabahan"),
            ("33.74.01.1006", "Kembangsari"),
            ("33.74.01.1007", "Sekayu"),
            ("33.74.01.1008", "Pandansari"),
            ("33.74.01.1009", "Bangunharjo"),
            ("33.74.01.1010", "Kauman"),
            ("33.74.01.1011", "Purwodinatan"),
            ("33.74.01.1012", "Karangkidul"),
            ("33.74.01.1013", "Pekunden"),
            ("33.74.01.1014", "Pendrikan Kidul"),
            ("33.74.01.1015", "Pendrikan Lor"),
        ],
    },
    {
        "kecamatan": "Semarang Utara",
        "code": "33.74.02",
        "lat": -6.9565,
        "lon": 110.4220,
        "zona": "Pesisir",
        "elevasi_mdpl": 1.1,
        "waspada": 0.45,
        "siaga": 0.65,
        "deskripsi": "Kawasan pelabuhan Tanjung Mas & Bandarharjo, rawan rob dan penurunan muka tanah.",
        "kelurahan": [
            ("33.74.02.1001", "Bandarharjo"),
            ("33.74.02.1002", "Bulu Lor"),
            ("33.74.02.1003", "Plombokan"),
            ("33.74.02.1004", "Purwosari"),
            ("33.74.02.1005", "Kuningan"),
            ("33.74.02.1006", "Panggung Lor"),
            ("33.74.02.1007", "Panggung Kidul"),
            ("33.74.02.1009", "Dadapsari"),
            ("33.74.02.1008", "Tanjung Mas"),
        ],
    },
    {
        "kecamatan": "Semarang Timur",
        "code": "33.74.03",
        "lat": -6.9760,
        "lon": 110.4385,
        "zona": "Dataran Rendah",
        "elevasi_mdpl": 2.4,
        "waspada": 0.50,
        "siaga": 0.70,
        "deskripsi": "Koridor Kota Lama, Stasiun Tawang, dan aliran Banjir Kanal Timur bagian hilir.",
        "kelurahan": [
            ("33.74.03.1001", "Kemijen"),
            ("33.74.03.1002", "Rejomulyo"),
            ("33.74.03.1003", "Mlatibaru"),
            ("33.74.03.1005", "Mlatiharjo"),
            ("33.74.03.1004", "Kebonagung"),
            ("33.74.03.1006", "Bugangan"),
            ("33.74.03.1007", "Sarirejo"),
            ("33.74.03.1008", "Rejosari"),
            ("33.74.03.1009", "Karangturi"),
            ("33.74.03.1010", "Karangtempel"),
        ],
    },
    {
        "kecamatan": "Gayamsari",
        "code": "33.74.04",
        "lat": -6.9885,
        "lon": 110.4480,
        "zona": "Dataran Rendah",
        "elevasi_mdpl": 2.8,
        "waspada": 0.52,
        "siaga": 0.72,
        "deskripsi": "Cekungan Kaligawe dan bantaran Banjir Kanal Timur dengan potensi genangan lokal.",
        "kelurahan": [
            ("33.74.04.1001", "Tambakrejo"),
            ("33.74.04.1002", "Kaligawe"),
            ("33.74.04.1003", "Sawahbesar"),
            ("33.74.04.1004", "Sambirejo"),
            ("33.74.04.1005", "Siwalan"),
            ("33.74.04.1006", "Pandean Lamper"),
            ("33.74.04.1007", "Gayamsari"),
        ],
    },
    {
        "kecamatan": "Genuk",
        "code": "33.74.05",
        "lat": -6.9605,
        "lon": 110.4765,
        "zona": "Pesisir",
        "elevasi_mdpl": 1.3,
        "waspada": 0.45,
        "siaga": 0.65,
        "deskripsi": "Pesisir timur Semarang & kawasan industri Terboyo–Trimulyo yang sensitif pasang laut.",
        "kelurahan": [
            ("33.74.05.1008", "Penggaron Lor"),
            ("33.74.05.1009", "Muktiharjo Lor"),
            ("33.74.05.1006", "Gebangsari"),
            ("33.74.05.1004", "Genuksari"),
            ("33.74.05.1005", "Banjardowo"),
            ("33.74.05.1003", "Karangroto"),
            ("33.74.05.1002", "Kudu"),
            ("33.74.05.1001", "Sembungharjo"),
            ("33.74.05.1011", "Bangetayu Wetan"),
            ("33.74.05.1010", "Bangetayu Kulon"),
            ("33.74.05.1007", "Trimulyo"),
            ("33.74.05.1013", "Terboyo Wetan"),
            ("33.74.05.1012", "Terboyo Kulon"),
        ],
    },
    {
        "kecamatan": "Pedurungan",
        "code": "33.74.06",
        "lat": -7.0035,
        "lon": 110.4720,
        "zona": "Dataran Rendah",
        "elevasi_mdpl": 5.5,
        "waspada": 0.60,
        "siaga": 0.80,
        "deskripsi": "Kawasan permukiman padat Tlogosari & Pedurungan di hilir Sungai Babon.",
        "kelurahan": [
            ("33.74.06.1001", "Penggaron Kidul"),
            ("33.74.06.1002", "Tlogomulyo"),
            ("33.74.06.1003", "Tlogosari Wetan"),
            ("33.74.06.1004", "Tlogosari Kulon"),
            ("33.74.06.1005", "Muktiharjo Kidul"),
            ("33.74.06.1006", "Plamongan Sari"),
            ("33.74.06.1007", "Gemah"),
            ("33.74.06.1008", "Pedurungan Kidul"),
            ("33.74.06.1009", "Pedurungan Lor"),
            ("33.74.06.1010", "Pedurungan Tengah"),
            ("33.74.06.1011", "Palebon"),
            ("33.74.06.1012", "Kalicari"),
        ],
    },
    {
        "kecamatan": "Semarang Selatan",
        "code": "33.74.07",
        "lat": -6.9990,
        "lon": 110.4255,
        "zona": "Transisi",
        "elevasi_mdpl": 12.0,
        "waspada": 0.65,
        "siaga": 0.85,
        "deskripsi": "Zona transisi antara pusat kota datar dengan kaki perbukitan Candi–Gajahmungkur.",
        "kelurahan": [
            ("33.74.07.1002", "Bulustalan"),
            ("33.74.07.1003", "Barusari"),
            ("33.74.07.1001", "Randusari"),
            ("33.74.07.1004", "Mugassari"),
            ("33.74.07.1005", "Pleburan"),
            ("33.74.07.1006", "Wonodri"),
            ("33.74.07.1007", "Peterongan"),
            ("33.74.07.1009", "Lamper Kidul"),
            ("33.74.07.1008", "Lamper Lor"),
            ("33.74.07.1010", "Lamper Tengah"),
        ],
    },
    {
        "kecamatan": "Candisari",
        "code": "33.74.08",
        "lat": -7.0185,
        "lon": 110.4275,
        "zona": "Perbukitan",
        "elevasi_mdpl": 68.0,
        "waspada": 0.75,
        "siaga": 0.95,
        "deskripsi": "Wilayah perbukitan tengah dengan limpasan air hujan cepat menuju dataran rendah.",
        "kelurahan": [
            ("33.74.08.1001", "Candi"),
            ("33.74.08.1005", "Karanganyar Gunung"),
            ("33.74.08.1002", "Jatingaleh"),
            ("33.74.08.1003", "Kaliwiru"),
            ("33.74.08.1007", "Wonotingal"),
            ("33.74.08.1006", "Tegalsari"),
            ("33.74.08.1004", "Jomblang"),
        ],
    },
    {
        "kecamatan": "Gajahmungkur",
        "code": "33.74.09",
        "lat": -7.0110,
        "lon": 110.4055,
        "zona": "Perbukitan",
        "elevasi_mdpl": 54.0,
        "waspada": 0.72,
        "siaga": 0.92,
        "deskripsi": "Perbukitan barat daya & koridor Sungai Garang / Banjir Kanal Barat.",
        "kelurahan": [
            ("33.74.09.1004", "Sampangan"),
            ("33.74.09.1002", "Bendan Duwur"),
            ("33.74.09.1003", "Bendan Ngisor"),
            ("33.74.09.1001", "Karangrejo"),
            ("33.74.09.1005", "Gajahmungkur"),
            ("33.74.09.1006", "Lempongsari"),
            ("33.74.09.1007", "Petompon"),
            ("33.74.09.1008", "Bendungan"),
        ],
    },
    {
        "kecamatan": "Tembalang",
        "code": "33.74.10",
        "lat": -7.0535,
        "lon": 110.4565,
        "zona": "Perbukitan",
        "elevasi_mdpl": 145.0,
        "waspada": 0.78,
        "siaga": 0.98,
        "deskripsi": "Dataran tinggi tenggara & hulu DAS Banjir Kanal Timur serta Sungai Babon.",
        "kelurahan": [
            ("33.74.10.1001", "Meteseh"),
            ("33.74.10.1002", "Rowosari"),
            ("33.74.10.1005", "Kramas"),
            ("33.74.10.1006", "Tembalang"),
            ("33.74.10.1004", "Bulusan"),
            ("33.74.10.1003", "Mangunharjo"),
            ("33.74.10.1012", "Sambiroto"),
            ("33.74.10.1007", "Jangli"),
            ("33.74.10.1008", "Tandang"),
            ("33.74.10.1009", "Kedungmundu"),
            ("33.74.10.1010", "Sendangguwo"),
            ("33.74.10.1011", "Sendangmulyo"),
        ],
    },
    {
        "kecamatan": "Banyumanik",
        "code": "33.74.11",
        "lat": -7.0665,
        "lon": 110.4225,
        "zona": "Perbukitan",
        "elevasi_mdpl": 195.0,
        "waspada": 0.80,
        "siaga": 1.00,
        "deskripsi": "Kawasan perbukitan selatan dengan curah hujan orografis tinggi.",
        "kelurahan": [
            ("33.74.11.1001", "Pudakpayung"),
            ("33.74.11.1002", "Gedawang"),
            ("33.74.11.1003", "Jabungan"),
            ("33.74.11.1010", "Padangsari"),
            ("33.74.11.1005", "Banyumanik"),
            ("33.74.11.1007", "Srondol Wetan"),
            ("33.74.11.1004", "Pedalangan"),
            ("33.74.11.1011", "Sumurboto"),
            ("33.74.11.1006", "Srondol Kulon"),
            ("33.74.11.1009", "Tinjomoyo"),
            ("33.74.11.1008", "Ngesrep"),
        ],
    },
    {
        "kecamatan": "Gunungpati",
        "code": "33.74.12",
        "lat": -7.0930,
        "lon": 110.3820,
        "zona": "Perbukitan",
        "elevasi_mdpl": 265.0,
        "waspada": 0.82,
        "siaga": 1.02,
        "deskripsi": "Zona hulu DAS Garang & Waduk Jatibarang, penyuplai debit limpasan hujan ke hilir.",
        "kelurahan": [
            ("33.74.12.1004", "Gunungpati"),
            ("33.74.12.1003", "Plalangan"),
            ("33.74.12.1014", "Sumurrejo"),
            ("33.74.12.1001", "Pakintelan"),
            ("33.74.12.1002", "Mangunsari"),
            ("33.74.12.1007", "Ngijo"),
            ("33.74.12.1008", "Patemon"),
            ("33.74.12.1009", "Sekaran"),
            ("33.74.12.1010", "Sukorejo"),
            ("33.74.12.1011", "Sadeng"),
            ("33.74.12.1016", "Kandri"),
            ("33.74.12.1012", "Cepoko"),
            ("33.74.12.1013", "Jatirejo"),
            ("33.74.12.1005", "Nongkosawit"),
            ("33.74.12.1006", "Pongangan"),
            ("33.74.12.1015", "Kalisegoro"),
        ],
    },
    {
        "kecamatan": "Semarang Barat",
        "code": "33.74.13",
        "lat": -6.9765,
        "lon": 110.3885,
        "zona": "Pesisir",
        "elevasi_mdpl": 2.1,
        "waspada": 0.48,
        "siaga": 0.68,
        "deskripsi": "Kawasan Bandara Ahmad Yani, Marina, dan muara Banjir Kanal Barat.",
        "kelurahan": [
            ("33.74.13.1016", "Kembangarum"),
            ("33.74.13.1002", "Manyaran"),
            ("33.74.13.1001", "Ngemplak Simongan"),
            ("33.74.13.1008", "Bongsari"),
            ("33.74.13.1009", "Bojongsalaman"),
            ("33.74.13.1011", "Cabean"),
            ("33.74.13.1010", "Salaman Mloyo"),
            ("33.74.13.1007", "Gisikdrono"),
            ("33.74.13.1006", "Kalibanteng Kidul"),
            ("33.74.13.1005", "Kalibanteng Kulon"),
            ("33.74.13.1003", "Krapyak"),
            ("33.74.13.1004", "Tambakharjo"),
            ("33.74.13.1014", "Tawangsari"),
            ("33.74.13.1015", "Tawangmas"),
            ("33.74.13.1012", "Karangayu"),
            ("33.74.13.1013", "Krobokan"),
        ],
    },
    {
        "kecamatan": "Mijen",
        "code": "33.74.14",
        "lat": -7.0645,
        "lon": 110.3210,
        "zona": "Perbukitan",
        "elevasi_mdpl": 215.0,
        "waspada": 0.80,
        "siaga": 1.00,
        "deskripsi": "Perbukitan barat & daerah tangkapan hujan hulu Sungai Kreo dan Beringin.",
        "kelurahan": [
            ("33.74.14.1001", "Cangkiran"),
            ("33.74.14.1002", "Bubakan"),
            ("33.74.14.1003", "Karangmalang"),
            ("33.74.14.1004", "Polaman"),
            ("33.74.14.1005", "Purwosari"),
            ("33.74.14.1006", "Tambangan"),
            ("33.74.14.1007", "Wonolopo"),
            ("33.74.14.1008", "Mijen"),
            ("33.74.14.1009", "Jatibarang"),
            ("33.74.14.1010", "Kedungpane"),
            ("33.74.14.1011", "Ngadirgo"),
            ("33.74.14.1012", "Wonoplumbon"),
            ("33.74.14.1014", "Pesantren"),
            ("33.74.14.1013", "Jatisari"),
        ],
    },
    {
        "kecamatan": "Ngaliyan",
        "code": "33.74.15",
        "lat": -7.0045,
        "lon": 110.3465,
        "zona": "Transisi",
        "elevasi_mdpl": 65.0,
        "waspada": 0.68,
        "siaga": 0.88,
        "deskripsi": "Lereng barat daya yang bermuara ke kawasan pesisir Tugu & Kalibanteng.",
        "kelurahan": [
            ("33.74.15.1002", "Podorejo"),
            ("33.74.15.1010", "Wates"),
            ("33.74.15.1003", "Bringin"),
            ("33.74.15.1001", "Gondoriyo"),
            ("33.74.15.1007", "Ngaliyan"),
            ("33.74.15.1006", "Bambankerep"),
            ("33.74.15.1005", "Kalipancur"),
            ("33.74.15.1004", "Purwoyoso"),
            ("33.74.15.1008", "Tambakaji"),
            ("33.74.15.1009", "Wonosari"),
        ],
    },
    {
        "kecamatan": "Tugu",
        "code": "33.74.16",
        "lat": -6.9685,
        "lon": 110.3320,
        "zona": "Pesisir",
        "elevasi_mdpl": 1.6,
        "waspada": 0.46,
        "siaga": 0.66,
        "deskripsi": "Pesisir barat Semarang, muara Sungai Beringin & kawasan tambak Mangkang–Tugurejo.",
        "kelurahan": [
            ("33.74.16.1001", "Jrakah"),
            ("33.74.16.1002", "Tugurejo"),
            ("33.74.16.1003", "Karanganyar"),
            ("33.74.16.1004", "Randugarut"),
            ("33.74.16.1005", "Mangkang Wetan"),
            ("33.74.16.1007", "Mangunharjo"),
            ("33.74.16.1006", "Mangkang Kulon"),
        ],
    },
]

COASTAL_LOWLAND_OVERRIDES: Dict[str, Tuple[str, float, float, float]] = {
    "33.74.02.1001": ("Pesisir", 0.8, 0.42, 0.62),    # Bandarharjo
    "33.74.02.1008": ("Pesisir", 0.7, 0.40, 0.60),    # Tanjung Mas
    "33.74.02.1005": ("Pesisir", 1.0, 0.44, 0.64),    # Kuningan
    "33.74.03.1001": ("Pesisir", 1.2, 0.45, 0.65),    # Kemijen
    "33.74.04.1001": ("Pesisir", 1.3, 0.46, 0.66),    # Tambakrejo
    "33.74.04.1002": ("Dataran Rendah", 1.8, 0.48, 0.68),    # Kaligawe
    "33.74.05.1007": ("Pesisir", 0.9, 0.42, 0.62),    # Trimulyo
    "33.74.05.1013": ("Pesisir", 0.9, 0.42, 0.62),    # Terboyo Wetan
    "33.74.05.1012": ("Pesisir", 0.9, 0.42, 0.62),    # Terboyo Kulon
    "33.74.13.1004": ("Pesisir", 1.1, 0.44, 0.64),    # Tambakharjo
    "33.74.13.1014": ("Pesisir", 1.2, 0.45, 0.65),    # Tawangsari
    "33.74.13.1015": ("Pesisir", 1.2, 0.45, 0.65),    # Tawangmas
    "33.74.16.1002": ("Pesisir", 1.2, 0.45, 0.65),    # Tugurejo
    "33.74.16.1005": ("Pesisir", 1.3, 0.46, 0.66),    # Mangkang Wetan
    "33.74.16.1006": ("Pesisir", 1.3, 0.46, 0.66),    # Mangkang Kulon
}


def build_wilayah_catalog() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, List[str]]]:
    all_kelurahan: List[Dict[str, Any]] = []
    by_adm4: Dict[str, Dict[str, Any]] = {}
    kec_to_adm4: Dict[str, List[str]] = {}
    golden_angle = 2.399963229728653

    for kec_obj in RAW_SEMARANG_HIERARCHY:
        kec_name = kec_obj["kecamatan"]
        base_lat = kec_obj["lat"]
        base_lon = kec_obj["lon"]
        kel_pairs = kec_obj["kelurahan"]
        total_k = len(kel_pairs)
        kec_to_adm4[kec_name] = []

        for idx, (adm4, kel_name) in enumerate(kel_pairs):
            if idx == 0:
                lat, lon = base_lat, base_lon
            else:
                radius = 0.0042 + 0.0085 * math.sqrt(idx / max(total_k, 1))
                theta = idx * golden_angle
                lat = round(base_lat + radius * math.sin(theta) * 0.85, 5)
                lon = round(base_lon + radius * math.cos(theta), 5)

            if adm4 in COASTAL_LOWLAND_OVERRIDES:
                zona, elev, waspada, siaga = COASTAL_LOWLAND_OVERRIDES[adm4]
            else:
                zona = kec_obj["zona"]
                elev = round(kec_obj["elevasi_mdpl"] + (idx % 4) * 1.5, 1)
                waspada = kec_obj["waspada"]
                siaga = kec_obj["siaga"]

            record = {
                "adm4": adm4,
                "kelurahan": kel_name,
                "kecamatan": kec_name,
                "kecamatan_code": kec_obj["code"],
                "lat": lat,
                "lon": lon,
                # Only the first kelurahan per kecamatan uses the real
                # kecamatan center; the rest are synthetic spiral positions.
                # Frontend shows this honestly instead of implying precision.
                "is_approx_location": idx != 0,
                "zona": zona,
                "elevasi_mdpl": elev,
                "waspada": waspada,
                "siaga": siaga,
                "deskripsi": f"Kel. {kel_name}, Kec. {kec_name} — {kec_obj['deskripsi']}",
            }
            all_kelurahan.append(record)
            by_adm4[adm4] = record
            kec_to_adm4[kec_name].append(adm4)

    return all_kelurahan, by_adm4, kec_to_adm4


ALL_KELURAHAN_LIST, KELURAHAN_BY_ADM4, KECAMATAN_ADM4_MAP = build_wilayah_catalog()


def resolve_kelurahan_record(
    adm4: Optional[str] = None,
    kelurahan: Optional[str] = None,
    kecamatan: Optional[str] = None,
) -> Dict[str, Any]:
    if adm4:
        code = adm4.strip()
        if code in KELURAHAN_BY_ADM4:
            return KELURAHAN_BY_ADM4[code]

    kel_clean = (kelurahan or "").strip().lower()
    if kel_clean.startswith("kel. "):
        kel_clean = kel_clean[5:].strip()
    kec_clean = (kecamatan or "").strip().lower()

    if kel_clean and kec_clean:
        for item in ALL_KELURAHAN_LIST:
            if item["kelurahan"].lower() == kel_clean and item["kecamatan"].lower() == kec_clean:
                return item

    if kel_clean:
        matches = [item for item in ALL_KELURAHAN_LIST if item["kelurahan"].lower() == kel_clean]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            # Ambiguous: e.g. "Purwosari" exists in Semarang Utara AND Mijen,
            # "Mangunharjo" in Tembalang AND Tugu. Never silently pick the
            # first one — require kecamatan context, else fail safe.
            print(f"[WARN] ambiguous kelurahan '{kelurahan}' tanpa kecamatan: {[(m['adm4'], m['kecamatan']) for m in matches]}")
            return KELURAHAN_BY_ADM4[DEFAULT_ADM4]

    if kec_clean:
        for item in ALL_KELURAHAN_LIST:
            if item["kecamatan"].lower() == kec_clean:
                return item

    return KELURAHAN_BY_ADM4[DEFAULT_ADM4]

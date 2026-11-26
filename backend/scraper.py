import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

import requests


class SRGITideScraper:
    BASE_URL = "https://srgi.big.go.id"

    def __init__(self, station: str = "SMRG", raw_dir: str = "data/raw"):
        self.station = station.upper()
        self.station_lower = station.lower()
        self.page_url = f"{self.BASE_URL}/tides/{self.station_lower}"
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/130.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
        })
        self.page_html = ""
        self.csrf_token: Optional[str] = None
        self.access_token: Optional[str] = None

    def init_session(self) -> None:
        """Membuka halaman stasiun untuk mendapatkan cookie sesi & CSRF token."""
        resp = self.session.get(self.page_url, timeout=15, verify=False)
        resp.raise_for_status()
        self.page_html = resp.text

        match = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', self.page_html)
        if match:
            self.csrf_token = match.group(1)
        elif "XSRF-TOKEN" in self.session.cookies:
            self.csrf_token = unquote(self.session.cookies["XSRF-TOKEN"])

        self.session.headers.update({
            "Referer": self.page_url,
            "Origin": self.BASE_URL,
            "X-Requested-With": "XMLHttpRequest",
        })
        if self.csrf_token:
            self.session.headers["X-CSRF-TOKEN"] = self.csrf_token
        if "XSRF-TOKEN" in self.session.cookies:
            self.session.headers["X-XSRF-TOKEN"] = unquote(self.session.cookies["XSRF-TOKEN"])

    def fetch_access_token(self) -> Optional[str]:
        """Mengambil access token sementara untuk request data pasut."""
        if not self.csrf_token:
            self.init_session()

        for url in [
            f"{self.BASE_URL}/tides/access-token",
            f"{self.BASE_URL}/api/tides/access-token",
        ]:
            for method in ("POST", "GET"):
                try:
                    resp = self.session.request(method, url, timeout=10, verify=False)
                    if resp.ok:
                        data = resp.json()
                        token = (
                            data.get("token") or data.get("access_token")
                            if isinstance(data, dict)
                            else (data if isinstance(data, str) else None)
                        )
                        if token:
                            self.access_token = token
                            self.session.headers.update({
                                "Authorization": f"Bearer {token}",
                                "X-Access-Token": token,
                            })
                            print(f"[SCRAPER] Access token didapat via {method} {url}")
                            return token
                except Exception:
                    continue

        print("[SCRAPER] Lanjut memakai cookie sesi & CSRF token.")
        return None

    @staticmethod
    def _has_records(payload: Any) -> bool:
        if isinstance(payload, list):
            return len(payload) > 0
        if isinstance(payload, dict):
            for key in ("data", "series", "results", "records", "items", "pasut"):
                if key in payload and isinstance(payload[key], list) and len(payload[key]) > 0:
                    return True
            return any(isinstance(v, (list, dict)) and len(v) > 0 for v in payload.values())
        return False

    def _save_json(self, filename: str, source_url: str, payload: object) -> Path:
        output_path = self.raw_dir / filename
        wrapped = {
            "station": self.station,
            "fetched_at": datetime.now().isoformat(),
            "source_url": source_url,
            "payload": payload,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(wrapped, f, ensure_ascii=False, indent=2)
        return output_path

    def scrape_realtime(self) -> Path:
        """Mencoba endpoint observasi water level real-time yang berisi data aktif."""
        if not self.csrf_token:
            self.fetch_access_token()

        endpoints = [
            f"{self.BASE_URL}/tides-data-realtime?stasiun={self.station}",
            f"{self.BASE_URL}/tides_data/pasut_{self.station}",
        ]

        for url in endpoints:
            try:
                resp = self.session.get(url, timeout=15, verify=False)
                if resp.ok:
                    payload = resp.json()
                    if self._has_records(payload):
                        saved_path = self._save_json(
                            filename=f"realtime_{self.station_lower}.json",
                            source_url=url,
                            payload=payload,
                        )
                        print(f"[SCRAPER] Data real-time tersimpan: {saved_path}")
                        return saved_path
            except Exception:
                continue

        saved_path = self._save_json(
            filename=f"realtime_{self.station_lower}.json",
            source_url=endpoints[0],
            payload=[],
        )
        print(f"[SCRAPER] Feed observasi real-time {self.station} sedang kosong di server BIG; lanjut menggunakan data harmonik.")
        return saved_path

    def scrape_harmonic(
        self,
        start_date: str,
        end_date: str,
        timezone: str = "WIB",
        datum: str = "MSL",
        interval_minutes: int = 60,
    ) -> Path:
        """Mengambil data prediksi harmonik dalam potongan maks. 30 hari per request."""
        if not self.csrf_token:
            self.fetch_access_token()

        dt_start = datetime.strptime(start_date, "%Y-%m-%d")
        dt_end = datetime.strptime(end_date, "%Y-%m-%d")

        merged_records = []
        last_url = ""
        curr_start = dt_start

        while curr_start <= dt_end:
            curr_end = min(curr_start + timedelta(days=29), dt_end)
            params = {
                "station": self.station_lower,
                "start_date": curr_start.strftime("%Y-%m-%d"),
                "end_date": curr_end.strftime("%Y-%m-%d"),
                "timezone": timezone,
                "datum": datum,
                "source": "harmonic",
                "interval_minutes": interval_minutes,
            }

            json_url = f"{self.BASE_URL}/tides_data/prediksi/query"
            resp = self.session.get(json_url, params=params, timeout=20)
            if not resp.ok:
                raise RuntimeError(
                    f"Gagal mengambil data harmonik ({params['start_date']} s.d. {params['end_date']}) "
                    f"HTTP {resp.status_code}: {resp.text[:200]}"
                )

            last_url = resp.url
            data = resp.json()
            if isinstance(data, list):
                merged_records.extend(data)
            elif isinstance(data, dict):
                extracted = None
                for key in ("data", "series", "results", "records", "items"):
                    if key in data and isinstance(data[key], list):
                        extracted = data[key]
                        break
                if extracted is not None:
                    merged_records.extend(extracted)
                else:
                    merged_records.append(data)

            curr_start = curr_end + timedelta(days=1)

        saved_path = self._save_json(
            filename=f"harmonic_{self.station_lower}.json",
            source_url=last_url,
            payload={"data": merged_records},
        )
        print(f"[SCRAPER] Data prediksi harmonik tersimpan: {saved_path} ({len(merged_records)} titik)")
        return saved_path

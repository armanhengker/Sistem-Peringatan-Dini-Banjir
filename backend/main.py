import argparse
from datetime import datetime, timedelta

from parser import TideDataParser
from scraper import SRGITideScraper
from train import TideModelTrainer


def run_pipeline(station: str, days_back: int, days_ahead: int, horizon: int) -> None:
    print(f"=== MEMULAI PIPELINE PASANG SURUT ({station.upper()}) ===\n")

    # Tahap 1: Scraping
    scraper = SRGITideScraper(station=station)
    scraper.fetch_access_token()

    try:
        scraper.scrape_realtime()
    except Exception as exc:
        print(f"[PERINGATAN] Endpoint real-time tidak tersedia: {exc}")

    start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_date = (datetime.now() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    scraper.scrape_harmonic(start_date=start_date, end_date=end_date, interval_minutes=60)

    # Tahap 2: Parsing & Feature Engineering
    print()
    parser = TideDataParser()
    parser.build_features(station=station, forecast_horizon_hours=horizon)

    # Tahap 3: Training Model
    print()
    trainer = TideModelTrainer()
    trainer.train(station=station, test_ratio=0.2)


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="End-to-End Pipeline Pasut SRGI BIG")
    arg_parser.add_argument("--station", type=str, default="SMRG", help="Kode stasiun pasut (default: SMRG)")
    arg_parser.add_argument("--days-back", type=int, default=60, help="Jumlah hari historis yang ditarik")
    arg_parser.add_argument("--days-ahead", type=int, default=3, help="Jumlah hari prediksi harmonik ke depan")
    arg_parser.add_argument("--horizon", type=int, default=1, help="Target prediksi N jam ke depan")

    args = arg_parser.parse_args()
    run_pipeline(
        station=args.station,
        days_back=args.days_back,
        days_ahead=args.days_ahead,
        horizon=args.horizon,
    )
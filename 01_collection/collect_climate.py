"""
ARIF-Net -- Collector data iklim dari Open-Meteo API.

Mengambil data cuaca harian untuk 18 kabupaten pemasok:
  - temperature_2m_mean/max/min
  - precipitation_sum
  - relative_humidity_2m_mean
  - wind_speed_10m_max
  - et0_fao_evapotranspiration (evapotranspirasi)
  - sunshine_duration

Periode: period.start sampai batas data fase aktif (ARIFNET_PHASE), diambil per (lokasi, tahun) agar
kegagalan jaringan hanya mengulang satu potongan. Potongan tahun berjalan yang diambil sebelum tahun itu selesai
diambil ulang bila batas data bergeser (fase prospektif).
API: Open-Meteo Historical Weather (gratis, tanpa API key; configs/climate.json)

Contoh:
  python -m 01_collection.collect_climate [--location brebes] [--start 2019-01-01]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date

from arifnet_core import settings
from arifnet_core.io import atomic_write_bytes

from .utils import (
    DATA_RAW,
    LOGS,
    HTTPClient,
    append_csv,
    load_json,
    load_locations,
    now_utc,
    read_csv_rows,
    save_json,
    setup_logging,
    sha256_bytes,
)

RAW = DATA_RAW / "climate"
MANIFEST = RAW / "manifest.csv"
REPORTS = RAW / "reports"
CLIMATE_CFG = load_json(settings.CONFIG / "climate.json")

MANIFEST_FIELDS = [
    "location_id", "kabupaten", "lat", "lon", "start_date", "end_date",
    "http_status", "n_days", "raw_file", "raw_sha256", "check", "error",
    "collected_at_utc",
]

WEATHER_VARS = CLIMATE_CFG["daily_variables"]
OPENMETEO_URL = CLIMATE_CFG["archive_url"]


def fetch_location(http: HTTPClient, loc: dict, start: date, end: date,
                   log: logging.Logger) -> dict:
    """Fetch data cuaca untuk satu lokasi dari Open-Meteo."""
    params = {
        "latitude": loc["lat"],
        "longitude": loc["lon"],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(WEATHER_VARS),
        "timezone": CLIMATE_CFG["timezone"],
    }
    r = http.get(OPENMETEO_URL, params=params, label=loc["location_id"])
    row = {
        "location_id": loc["location_id"],
        "kabupaten": loc["kabupaten"],
        "lat": loc["lat"], "lon": loc["lon"],
        "start_date": str(start), "end_date": str(end),
        "collected_at_utc": now_utc(),
    }
    if r is None:
        row.update({"http_status": "EXC", "check": "FAIL", "error": "retries habis"})
        return row

    f = atomic_write_bytes(RAW / f"{loc['location_id']}_{start:%Y%m%d}_{end:%Y%m%d}.json", r.content)
    row["raw_file"] = f.relative_to(settings.ROOT).as_posix()
    row["raw_sha256"] = sha256_bytes(r.content)
    row["http_status"] = r.status_code

    if r.status_code != 200:
        row.update({"check": "FAIL", "error": f"HTTP {r.status_code}"})
        return row

    try:
        data = r.json()
        daily = data.get("daily", {})
        times = daily.get("time", [])
        row["n_days"] = len(times)
        # Cek completeness
        missing = [v for v in WEATHER_VARS if v not in daily]
        if missing:
            row.update({"check": "WARN", "error": f"variabel hilang: {missing}"})
        else:
            row["check"] = "OK"
    except Exception as exc:
        row.update({"check": "FAIL", "error": str(exc)[:300]})

    return row


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    return [(max(start, date(y, 1, 1)), min(end, date(y, 12, 31))) for y in range(start.year, end.year + 1)]


def done_chunks() -> set[tuple[str, str, str]]:
    return {(r["location_id"], r["start_date"], r["end_date"])
            for r in read_csv_rows(MANIFEST, required=("location_id", "start_date", "end_date"))
            if r["check"] in ("OK", "WARN")}


def expected_chunks(locations: list[dict]) -> list[tuple[dict, date, date]]:
    return [(loc, s, e) for loc in locations for s, e in year_chunks(settings.period_start(), settings.data_end())]


def main() -> int:
    ap = argparse.ArgumentParser(description="Collector iklim ARIF-Net (Open-Meteo).")
    ap.add_argument("--location", default=None, help="location_id tunggal (default: semua)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--verify", action="store_true", help="Cek kelengkapan saja (tanpa request)")
    args = ap.parse_args()

    setup_logging("climate", LOGS)
    locations = load_locations()["locations"]
    if args.location:
        locations = [loc for loc in locations if loc["location_id"] == args.location]

    done = set() if args.redo else done_chunks()
    todo = [(loc, s, e) for loc, s, e in expected_chunks(locations)
            if (loc["location_id"], str(s), str(e)) not in done]
    if args.verify:
        if todo:
            logging.error("Iklim belum lengkap: %d potongan, mis. %s", len(todo),
                          [(lc["location_id"], str(s)) for lc, s, _ in todo[:5]])
            return 1
        logging.info("Iklim lengkap sampai %s.", settings.data_end())
        return 0
    logging.info("Potongan iklim: %d total, %d sisa", len(expected_chunks(locations)), len(todo))

    http = HTTPClient(delay=0.5, retries=3, timeout=60)
    n_ok = n_err = 0
    for loc, s, e in todo:
        row = fetch_location(http, loc, s, e, logging.getLogger(loc["location_id"]))
        append_csv(MANIFEST, MANIFEST_FIELDS, row)
        if row["check"] in ("OK", "WARN"):
            n_ok += 1
            logging.info("%-15s %s OK | %s hari", loc["location_id"], s.year, row.get("n_days", "?"))
        else:
            n_err += 1
            logging.error("%-15s %s FAIL | %s", loc["location_id"], s.year, row.get("error", ""))
        time.sleep(0.3)

    save_json(REPORTS / "collect_climate.json", {
        "step": "collect_climate", "ok": n_ok, "error": n_err,
        "period": [str(settings.period_start()), str(settings.data_end())],
        "finished_at_utc": now_utc(),
    })
    logging.info("SELESAI: OK=%d ERROR=%d", n_ok, n_err)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

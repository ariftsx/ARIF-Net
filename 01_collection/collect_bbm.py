"""
ARIF-Net — Collector harga BBM dari sumber publik.

Membangun harga BBM harian (Pertalite, Solar, Pertamax) dari riwayat harga resmi per tanggal berlaku
yang dikurasi di configs/bbm_history.json (harga harian = harga berlaku terakhir).

Output: data/raw/bbm/bbm_prices.csv

Contoh:
  python -m 01_collection.collect_bbm
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

from arifnet_core import settings
from arifnet_core.io import write_csv_rows

from .utils import DATA_RAW, LOGS, load_json, now_utc, save_json, setup_logging

RAW = DATA_RAW / "bbm"
REPORTS = RAW / "reports"

def load_history() -> list[tuple]:
    """Riwayat harga dari configs/bbm_history.json → [(tanggal_berlaku, pertalite, solar, pertamax), ...]."""
    return [tuple(r) for r in load_json(settings.CONFIG / "bbm_history.json")["rows"]]


def build_daily_bbm(start: date, end: date) -> list[dict]:
    """Expand harga BBM ke daily berdasarkan tanggal berlaku."""
    from .utils import daterange

    # Sort history
    history = sorted(load_history(), key=lambda x: x[0])
    rows = []
    for d in daterange(start, end):
        # Cari harga berlaku untuk tanggal ini
        price = history[0]
        for h in history:
            if date.fromisoformat(h[0]) <= d:
                price = h
            else:
                break
        rows.append({
            "date": d.isoformat(),
            "pertalite_rp": price[1],
            "solar_rp": price[2],
            "pertamax_rp": price[3],
            "effective_date": price[0],
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Collector BBM ARIF-Net.")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    setup_logging("bbm", LOGS)
    start = date.fromisoformat(args.start) if args.start else settings.period_start()
    end = date.fromisoformat(args.end) if args.end else settings.data_end()

    logging.info("Building BBM daily prices %s -> %s", start, end)
    rows = build_daily_bbm(start, end)

    out = write_csv_rows(RAW / "bbm_prices.csv",
                         ["date", "pertalite_rp", "solar_rp", "pertamax_rp", "effective_date"], rows)

    save_json(REPORTS / "collect_bbm.json", {
        "step": "collect_bbm", "rows": len(rows),
        "period": [str(start), str(end)],
        "price_changes": len(load_history()),
        "output": out.relative_to(settings.ROOT).as_posix(),
        "finished_at_utc": now_utc(),
    })
    logging.info("BBM OK: %d baris -> %s", len(rows), out.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

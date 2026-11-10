"""
ARIF-Net -- Preprocessing data iklim.

Membaca raw JSON dari Open-Meteo -> normalisasi per lokasi per hari.
Agregasi Tier-1 mean untuk fitur model.

Output: data/processed/climate/climate_daily.csv
        data/processed/climate/climate_tier1_mean.csv

Contoh:
  python -m 02_preprocessing.preprocess_climate
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from arifnet_core.io import save_df
from arifnet_core.settings import development_end

from .utils import DATA_PROCESSED, DATA_RAW, load_json, now_utc, save_json

RAW = DATA_RAW / "climate"
OUT = DATA_PROCESSED / "climate"

WEATHER_VARS = load_json(Path(__file__).resolve().parents[1] / "configs" / "climate.json")["daily_variables"]


def location_files(lid: str) -> list[tuple[Path, str]]:
    """Berkas mentah milik lokasi `lid` saja (nama persis; 'bandung' tidak boleh mengambil 'bandung_barat')."""
    rx = re.compile(rf"{re.escape(lid)}_(\d{{8}})_(\d{{8}})(?:\.v\d+)?\.json")
    out = [(f, m.group(2)) for f in sorted(RAW.glob("*.json")) if (m := rx.fullmatch(f.name))]
    return out


def parse_openmeteo_json(path: Path) -> pd.DataFrame:
    """Parse satu file Open-Meteo JSON -> DataFrame."""
    data = json.loads(path.read_text(encoding="utf-8"))
    daily = data.get("daily", {})
    times = daily.get("time", [])
    if not times:
        return pd.DataFrame()
    records = {"date": times}
    for var in WEATHER_VARS:
        records[var] = daily.get(var, [None] * len(times))
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    locs_cfg = load_json(Path(__file__).resolve().parents[1] / "configs" / "locations.json")
    locations = locs_cfg["locations"]

    all_frames = []
    for loc in locations:
        lid = loc["location_id"]
        files = location_files(lid)
        if not files:
            logging.warning("No data for %s", lid)
            continue
        frames = []
        for f, fetch_end in files:
            df = parse_openmeteo_json(f)
            if df.empty:
                continue
            df["_fetch_end"] = fetch_end
            frames.append(df)
        if not frames:
            continue
        # Potongan berulang untuk tanggal yang sama (mis. tahun berjalan diambil ulang di fase prospektif):
        # tanggal <= batas data pengembangan memakai potongan pertama (sama dengan saat registrasi),
        # tanggal sesudahnya memakai potongan terbaru.
        df = pd.concat(frames, ignore_index=True)
        late = df["date"] > pd.Timestamp(development_end())
        df = df.sort_values(["date", "_fetch_end"])
        df = pd.concat([df[~late].drop_duplicates("date", keep="first"),
                        df[late].drop_duplicates("date", keep="last")]).sort_values("date").drop(columns="_fetch_end")
        df.insert(0, "location_id", lid)
        df.insert(1, "tier", loc["tier"])
        all_frames.append(df.reset_index(drop=True))
        logging.info("%-15s: %d file, %d hari", lid, len(files), len(df))

    if not all_frames:
        logging.error("Tidak ada data iklim!")
        return 1

    combined = pd.concat(all_frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    save_df(combined, OUT / "climate_daily.csv")
    logging.info("Climate daily: %d baris -> climate_daily.csv", len(combined))

    # Tier 1 mean
    tier1 = combined[combined["tier"] == 1].copy()
    if not tier1.empty:
        tier1_mean = tier1.groupby("date")[WEATHER_VARS].mean().reset_index()
        save_df(tier1_mean, OUT / "climate_tier1_mean.csv")
        logging.info("Tier-1 mean: %d hari -> climate_tier1_mean.csv", len(tier1_mean))

    # NaN report
    nan_report = {}
    for var in WEATHER_VARS:
        nan_count = int(combined[var].isna().sum())
        nan_report[var] = {"nan_count": nan_count, "nan_pct": round(nan_count / len(combined) * 100, 2)}

    save_json(OUT / "preprocess_climate_report.json", {
        "step": "preprocess_climate",
        "n_locations": len(set(combined["location_id"])),
        "n_rows": len(combined),
        "nan_report": nan_report,
        "finished_at_utc": now_utc(),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())

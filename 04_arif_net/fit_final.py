"""
ARIF-Net — latih ulang final (retraining) untuk penerapan ke Kawan Pasar.

Konfigurasi beku A0 (results/frozen/arifnet.json) dilatih ulang pada SELURUH data latih prospektif (origin & label
<= prospective.train_end = 2026-09-30), 5 seed, persis seperti langkah 5 protokol uji prospektif. Data latih diambil
dari snapshot registrasi (results/prospektif/train_snapshot.csv) bila sudah ada, sehingga bobot yang diterapkan sama
dengan bobot yang dinilai pada uji prospektif. Data sesudah train_end tidak pernah dipakai.

Keluaran: results/models/arifnet/
  arifnet_s<seed>.pt   bobot + σ_{c,h} + dimensi masukan + konfigurasi
  model_card.json      ringkasan, sha256 setiap bobot, sha256 data latih, commit git, versi pustaka

Dapat dilanjutkan: seed yang sudah tersimpan dilewati; seed yang terputus dilanjutkan dari checkpoint epoch.

Contoh:
  python -m 04_arif_net.fit_final
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch

from arifnet_core.io import save_json, sha256_file
from arifnet_core.logs import setup_logging

from .train import build, fit

_data = import_module("03_training.data")
_ckpt = import_module("03_training.checkpoint")
_runs = import_module("03_training.runs")
_final = import_module("03_training.final_test")

OUT = _data.RESULTS / "models" / "arifnet"
log = logging.getLogger("fit_final")


def training_frame() -> tuple[pd.DataFrame, str]:
    snap = _data.RESULTS / "prospektif" / "train_snapshot.csv"
    src = snap if snap.exists() else _data.DATA_FINAL / "dataset_prospektif_train.csv"
    if not src.exists():
        raise FileNotFoundError(f"{src} tidak ada -- jalankan preprocessing dulu.")
    df = pd.read_csv(src, parse_dates=["origin_date", "label_date", "target_date_nominal"])
    end = pd.Timestamp(_data.PROJECT["prospective"]["train_end"])
    if (df["label_date"] > end).any() or (df["origin_date"] > end).any():
        raise RuntimeError("data latih final memuat origin/label sesudah train_end -- dilarang.")
    return df, str(src)


def main() -> int:
    setup_logging("fit_final")
    frozen = json.loads((_data.RESULTS / "frozen" / "arifnet.json").read_text(encoding="utf-8"))
    cfg = frozen["config"]
    tr, src = training_frame()
    ev = tr[tr["origin_date"] == tr["origin_date"].max()]           # tidak dipakai melatih; syarat struktur fold
    fd = _data.build_fold("final-deploy", tr, ev, int(cfg["train"]["L"]))
    OUT.mkdir(parents=True, exist_ok=True)
    card = {"model": "ARIF-Net A0", "frozen_utc": frozen["frozen_utc"], "config": cfg,
            "train_source": Path(src).resolve().relative_to(_data.ROOT).as_posix(), "train_rows": len(tr),
            "train_end": _data.PROJECT["prospective"]["train_end"], "train_sha256": sha256_file(src),
            "commodities": list(_data.COMMODITIES), "horizons": list(_data.HORIZONS), "seeds": {},
            "git": _final._git(), "env": _runs.env_info()}
    for seed in _data.SEEDS:
        target = OUT / f"arifnet_s{seed}.pt"
        if target.exists():
            log.info("seed %s sudah ada, dilewati", seed)
        else:
            base = _data.RESULTS / "checkpoints" / f"fit_final_s{seed}"
            with _ckpt.scope(base):
                torch.manual_seed(seed)
                model = build(cfg, fd)
                info = fit(model, fd, cfg, seed, log=log.info)
            tmp = target.with_suffix(".pt.tmp")
            torch.save({"state_dict": model.state_dict(), "sigma": info["sigma"], "dims": fd.dims,
                        "L": fd.L, "config": cfg, "seed": seed, "lambda_drift": info.get("lambda_drift"),
                        "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}, tmp)
            tmp.replace(target)
            _ckpt.clear(base)
            log.info("seed %s tersimpan (%s)", seed, target.name)
        card["seeds"][str(seed)] = {"file": target.name, "sha256": sha256_file(target)}
    save_json(OUT / "model_card.json", card)
    log.info("Retraining final selesai: %d seed -> %s", len(card["seeds"]), OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

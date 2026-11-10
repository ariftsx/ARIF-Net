"""Pemeriksaan lingkungan sebelum pipeline berjalan: versi Python, dependensi, ruang disk, konfigurasi.

    python -m arifnet_core.doctor
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys

from . import settings

REQUIRED = ("numpy", "pandas", "scipy", "requests", "bs4", "lxml", "trafilatura", "sklearn", "statsmodels",
            "xgboost", "lightgbm", "torch", "transformers", "huggingface_hub")
MIN_FREE_GB = 15


def main() -> int:
    ok = True
    print(f"Python {platform.python_version()} ({sys.executable}) | {platform.system()} {platform.release()}")
    if sys.version_info < (3, 11):
        print("  ✗ Python >= 3.11 diperlukan (disarankan 3.12)")
        ok = False
    for mod in REQUIRED:
        try:
            v = getattr(importlib.import_module(mod), "__version__", "?")
            print(f"  ✓ {mod:<16} {v}")
        except Exception as exc:                                     # noqa: BLE001
            print(f"  ✗ {mod:<16} tidak bisa di-import: {exc}")
            ok = False
    free = shutil.disk_usage(settings.ROOT).free / 1e9
    print(f"  {'✓' if free >= MIN_FREE_GB else '✗'} ruang disk bebas {free:.0f} GB (minimal {MIN_FREE_GB} GB)")
    ok &= free >= MIN_FREE_GB
    try:
        import torch
        print(f"  • torch thread {torch.get_num_threads()} | CUDA {'ada' if torch.cuda.is_available() else 'tidak ada'}")
    except Exception:                                                # noqa: BLE001
        pass
    cfg = settings.project()
    print(f"  • fase {settings.phase()} | periode {cfg['period']['start']} s.d. {settings.data_end()} | "
          f"cutoff prospektif {cfg['prospective']['cutoff']}")
    print("LULUS" if ok else "GAGAL: perbaiki butir bertanda ✗ (lihat docs/RUNBOOK.md)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

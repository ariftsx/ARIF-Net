#!/usr/bin/env bash
# ARIF-Net - jalankan seluruh pipeline (Linux/macOS). Aman dijalankan ulang: tahap selesai dilewati.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[ARIF-Net] Membuat virtual environment .venv ..."
  python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv
fi
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements-lock.txt
exec .venv/bin/python run_all.py "$@"

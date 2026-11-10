# ARIF-Net - jalankan seluruh pipeline (PowerShell). Aman dijalankan ulang: tahap selesai dilewati.
#   .\run_all.ps1                 fase pengembangan
#   .\run_all.ps1 --status
#   .\run_all.ps1 --prospective
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[ARIF-Net] Membuat virtual environment .venv ..."
    try { py -3.12 -m venv .venv } catch { python -m venv .venv }
}
& ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements-lock.txt
& ".venv\Scripts\python.exe" run_all.py @args
exit $LASTEXITCODE

@echo off
rem ARIF-Net - jalankan seluruh pipeline (Windows). Aman dijalankan ulang: tahap selesai dilewati.
rem Pemakaian: run_all.bat            (fase pengembangan)
rem            run_all.bat --status
rem            run_all.bat --prospective
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ARIF-Net] Membuat virtual environment .venv ...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :error
)
call ".venv\Scripts\activate.bat" || goto :error
python -m pip install -q --disable-pip-version-check -r requirements-lock.txt || goto :error
python run_all.py %*
set RC=%ERRORLEVEL%
echo.
echo [ARIF-Net] selesai dengan kode %RC%. Log: logs\
exit /b %RC%
:error
echo [ARIF-Net] Gagal menyiapkan environment. Pastikan Python 3.12 terpasang (https://www.python.org).
exit /b 1

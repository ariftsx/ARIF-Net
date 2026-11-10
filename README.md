# ARIF-Net

**Agricultural Risk and Inflation Forecasting Network.** Model prediksi multi-horizon perubahan harga eceran
komoditas pangan di Pasar Kramat Jati (cabai merah keriting, bawang merah, beras medium I) untuk aplikasi
**Kawan Pasar**. Repositori ini memuat seluruh pipeline penelitian: pengumpulan data, praproses, uji ulang
13 model penelitian terdahulu, analisis celah, ARIF-Net, ablation, uji prospektif buta, dan retraining final.

[![CI](https://github.com/ariftsx/ARIF-Net/actions/workflows/ci.yml/badge.svg)](https://github.com/ariftsx/ARIF-Net/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue) ![License](https://img.shields.io/badge/license-MIT-green)

> Muhamad Nur Arif (41523010147), Teknik Informatika, Universitas Mercu Buana. Capstone tim Kawan Pasar:
> data & sentimen (Muhammad Nurul Arsy), model ARIF-Net (Muhamad Nur Arif), pipeline produksi (Firaz Rafi Nibras).

## Mulai cepat

```bash
git clone https://github.com/ariftsx/ARIF-Net.git
cd ARIF-Net
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
python run_all.py                                     # seluruh pipeline, berurutan, dapat dilanjutkan
```

Windows cukup klik ganda **`run_all.bat`** (membuat `.venv`, memasang dependensi, lalu menjalankan pipeline).
Panduan lengkap menjalankan ulang dari nol di PC, termasuk estimasi waktu dan penanganan gangguan:
**[docs/RUNBOOK.md](docs/RUNBOOK.md)**.

## Pipeline

```
collection ─► preprocessing ─► 13 baseline (search → validasi 5 seed) ─► ARIF-Net (search → validasi → ablation)
   PIHPS          sentimen IndoBERT        persistence, ARIMA, Ridge, SVR,        A0 = GRU + kepala kejadian (hurdle)
   berita         target r(t,h)            RF, XGBoost, LightGBM, LSTM, GRU,      + kepala kuantil monoton
   iklim          fitur & split            BiLSTM, DIA-LSTM, TFT, TCN-XGBoost     + drift Theil-Sen/musiman
   BBM, kalender  (purging)
        ─► gap analysis ─► test lama (eksploratif) ─► REGISTRASI uji prospektif ─► retraining final ARIF-Net
        ─► [sesudah 2026-11-30] collection prospektif ─► pembukaan uji prospektif buta (sekali)
```

| Tahap | Modul | Keluaran |
|---|---|---|
| Collection | `01_collection/` | `data/raw/` (bukti mentah + sha256, manifest resume) |
| Preprocessing | `02_preprocessing/` | `data/processed/`, `data/final/` (split F1, F2, final, test, prospektif) |
| Baseline & evaluasi | `03_training/` | `results/search/`, `results/frozen/`, `results/validation/`, `results/test/` |
| ARIF-Net | `04_arif_net/` | konfigurasi beku, ablation, `results/models/arifnet/` |
| Orkestrator | `run_all.py` | `state/run_all.json`, `logs/` |

Protokol: horizon 1, 3, 7, 14, 30, 90, 180, 365 hari; validasi *rolling-origin* F1 (2022-07) dan F2 (2023-07) dengan
*purging* label; metrik seleksi relMAE terhadap *persistence*; uji Diebold-Mariano HLN. Rinciannya di
[`docs/ARIFNET_SPEC.md`](docs/ARIFNET_SPEC.md), [`docs/PROTOKOL_UJI_PROSPEKTIF.md`](docs/PROTOKOL_UJI_PROSPEKTIF.md),
dan [`docs/MODEL_ADAPTATIONS.md`](docs/MODEL_ADAPTATIONS.md).

## Ketahanan proses

Pipeline dirancang untuk berjalan berhari-hari di PC biasa:

- **Komputer mati / proses dihentikan:** jalankan lagi `python run_all.py`. Tahap selesai dilewati; tahap yang
  terputus dilanjutkan dari checkpoint (manifest per chunk/halaman/artikel, cache sentimen per artikel, partial
  search & validasi per run, checkpoint per epoch untuk model neural). Hasil lanjutan identik dengan run tanpa gangguan.
- **Internet putus:** request yang sama ditunggu dan diulang sampai koneksi kembali; tidak ada data yang dilewati.
  Tahap collection baru dinyatakan lulus bila pemeriksaan kelengkapan (`verify`) lulus.
- **Berkas tidak pernah setengah tertulis:** semua keluaran ditulis atomik (berkas sementara → `os.replace`),
  manifest di-*fsync* per baris dan pembacanya membuang baris terpotong.
- Satu orkestrator per repo (kunci proses) dan pencegahan *sleep* selama berjalan.

## Konfigurasi

Semua parameter ada di `configs/` (periode, komoditas, horizon, split, endpoint sumber data, model, ruang pencarian,
ablation, sentimen). Tidak ada kredensial: semua sumber data publik. Pengaturan runtime opsional lewat environment
atau `.env` (lihat [`.env.example`](.env.example)), mis. `ARIFNET_THREADS`, `ARIFNET_SENTIMENT_DEVICE`.

## Pengembangan

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

Lihat [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), dan [SECURITY.md](SECURITY.md).

## Lisensi

MIT. Data mentah tetap milik sumbernya masing-masing (PIHPS Bank Indonesia, Open-Meteo, media daring) dan tidak
didistribusikan di repositori ini.

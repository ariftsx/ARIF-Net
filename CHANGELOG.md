# Changelog

Format mengikuti [Keep a Changelog](https://keepachangelog.com/id/1.1.0/); versi mengikuti [SemVer](https://semver.org/).

## [1.1.0] - 2026-11-10

Rilis untuk **run ulang penuh** di PC (collection → retraining final) dengan skema eksperimen yang sama.

### Ditambahkan
- `run_all.py` (+ `run_all.bat`, `run_all.ps1`, `run_all.sh`): orkestrator seluruh pipeline berurutan dengan status
  tersimpan, verifikasi keluaran per tahap, retry berjeda, kunci proses, pencegah *sleep*, dan fase prospektif
  yang terkunci tanggal. `scripts/install_autostart.ps1` untuk melanjutkan otomatis tiap login.
- `arifnet_core/`: konfigurasi & path terpusat (fase `development`/`prospective`, `.env`), tulis atomik, manifest
  yang di-*fsync* dan toleran baris terpotong, klien HTTP yang menunggu internet kembali, logging seragam,
  pemeriksaan lingkungan (`python -m arifnet_core.doctor`).
- Sentimen berita **IndoBERT** (`02_preprocessing/sentiment.py`, `configs/sentiment.json`): model
  `crypter70/IndoBERT-Sentiment-Analysis` (revisi dikunci), judul + seluruh isi dipecah per token, agregasi
  berbobot token, skor P(positif) − P(negatif); cache per artikel yang dapat dilanjutkan.
- Checkpoint per epoch untuk semua model neural & ARIF-Net (`03_training/checkpoint.py`); partial per run untuk
  validasi, cek ulang search, dan pembukaan test; lanjutan identik dengan run tanpa gangguan.
- `04_arif_net/fit_final.py`: retraining final A0 pada data s.d. 2026-09-30 (5 seed) + `model_card.json`.
- Perintah `verify` pada collector PIHPS, iklim, dan berita; collection dinyatakan lulus hanya bila lengkap.
- Uji otomatis (`tests/`, pytest), lint (`ruff`), CI GitHub Actions, `requirements-lock.txt`, `pyproject.toml`,
  `SECURITY.md`, `docs/RUNBOOK.md`.

### Diubah
- Cutoff uji prospektif **2027-01-15 → 2026-11-30** (protokol v1.1.0); registrasi v1.0 tidak berlaku, registrasi
  baru dibuat oleh `run_all.py` sebelum data sesudah 2026-09-30 dikumpulkan.
- Endpoint & parameter sumber data dipindah dari kode ke `configs/` (`pihps.json`, `climate.json`, `http.json`,
  `bbm_history.json`, `calendar_holidays.json`, `sentiment_keywords.json`); tidak ada nilai yang berubah.
- Iklim diambil per (lokasi, tahun); indeks berita dilanjutkan per halaman dengan penanda tanggal tuntas
  (`manifest_index_done.csv`) sehingga tanggal yang terputus tidak lagi bisa terlewat.
- Hasil v1.0 (`results/frozen`, `results/search`, arsip λ) dipindah ke `archive/v1.0_registrasi-2026-10-29/`;
  `results/` mulai kosong agar run ulang tidak bercampur data lama.

### Diperbaiki (mengubah nilai fitur; skema eksperimen tetap)
- Jam terbit artikel hilang saat `articles_relevant.csv` dibaca ulang (kolom ter-*parse* menjadi datetime), sehingga
  semua artikel dianggap "tanpa jam" dan digeser +1 hari. Kini aturan protokol berlaku: berjam → tanggal terbit,
  tanpa jam → t + 1.
- Parser waktu indeks detikFinance tidak pernah membaca jam (regex `\\d` ganda).
- Iklim lokasi `bandung` ikut membaca berkas `bandung_barat` (glob awalan), sehingga rata-rata Tier-1 tercampur
  satu lokasi Tier-2.
- Search yang terhenti sesudah log lengkap ditulis tetapi sebelum pembekuan tidak lagi mengulang dari awal.

### Tidak berubah
Periode data, komoditas, horizon, target r(t,h), aturan ketersediaan data, split F1/F2/final/test/prospektif dan
purging, 13 model pembanding beserta konfigurasi default paper dan ruang pencarian, seed (0-4) dan seed sampling
grid (2026), arsitektur ARIF-Net v1 (A0), 12 varian ablation, metrik, DM-HLN, dan kriteria K-1 s.d. K-5.

## [1.0.0] - 2026-10-29
- Benchmark 13 model, ARIF-Net v1, ablation, registrasi uji prospektif (commit `dd93046`).

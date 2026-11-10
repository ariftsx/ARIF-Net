# Runbook: menjalankan ulang ARIF-Net dari nol

Panduan ini untuk menjalankan **seluruh** pipeline di PC baru (clone bersih), dari collection sampai retraining
final ARIF-Net, lalu uji prospektif sesudah 2026-11-30. Semua perintah dijalankan dari folder repo.

## 1. Prasyarat

| Kebutuhan | Minimum | Disarankan |
|---|---|---|
| OS | Windows 10/11, Ubuntu 22.04, macOS 13 | Windows 11 |
| Python | 3.11 | **3.12** (centang *Add python.exe to PATH* saat instal) |
| Git | 2.40 | terbaru |
| RAM | 8 GB | 16 GB |
| Disk bebas | 15 GB | 30 GB |
| GPU | tidak wajib | NVIDIA (mempercepat sentimen IndoBERT & model neural) |
| Internet | wajib untuk collection | stabil; putus sesaat tidak masalah |

## 2. Clone dan jalankan

```bat
git clone https://github.com/ariftsx/ARIF-Net.git
cd ARIF-Net
run_all.bat
```

`run_all.bat` membuat `.venv`, memasang versi pustaka yang sudah diuji (`requirements-lock.txt`), lalu menjalankan
`python run_all.py`. Di Linux/macOS: `./run_all.sh`. Manual:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
python run_all.py
```

Opsional: salin `.env.example` menjadi `.env` untuk mengatur jumlah thread, perangkat sentimen, atau kecepatan
scraping. Tidak ada kredensial yang perlu diisi.

## 3. Urutan tahap

`python run_all.py --status` menampilkan status semua tahap.

| # | Tahap | Isi | Perkiraan waktu* |
|---|---|---|---|
| 1 | `env_check` | cek Python, pustaka, ruang disk | detik |
| 2 | `collect_bbm`, `collect_calendar` | BBM & kalender dari `configs/` | detik |
| 3 | `collect_pihps` | 3 komoditas × 93 bulan (2019-01 s.d. 2026-09) | ± 10 menit |
| 4 | `collect_climate` | 18 kabupaten × 8 tahun | ± 5 menit |
| 5 | `collect_news_index` | indeks Kompas, detikFinance, CNN Indonesia per tanggal | **paling lama: beberapa hari** |
| 6 | `collect_news_articles` | isi ± 45 ribu artikel relevan | ± 1-2 hari |
| 7 | `collect_news_normalize` | gabung + **verifikasi kelengkapan** berita | menit |
| 8 | `sentiment_model` | unduh IndoBERT (± 500 MB, sekali) | menit |
| 9 | `preprocess_*` | PIHPS, **sentimen IndoBERT**, iklim, target r(t,h), dataset & split | CPU ± 4-8 jam (GPU < 1 jam) |
| 10 | `train_search_<model>` | 13 baseline: default paper + grid, F1-F2 | jam-hari (LSTM/GRU/BiLSTM terberat) |
| 11 | `train_validate_<model>` | konfigurasi beku × F1-F2 × 5 seed | jam |
| 12 | `train_search/validate/ablate_arifnet` | 40 kandidat + cek ulang, validasi, 12 ablation | jam |
| 13 | `analyze_validation` | gap analysis | menit |
| 14 | `train_test_old` | test lama 2024-07 s.d. 2026-09 (eksploratif, sekali buka) | jam |
| 15 | `register_prospective` | registrasi uji prospektif (sha256 kode, konfigurasi, data) | detik |
| 16 | `fit_final_arifnet` | retraining A0 pada data s.d. 2026-09-30, 5 seed → `results/models/arifnet/` | menit |

\* Sangat bergantung pada CPU dan koneksi. Model neural dengan default paper (LSTM 128 unit, L = 250) adalah yang
paling berat; atur `ARIFNET_THREADS` di `.env` bila PC dipakai untuk pekerjaan lain.

Fase pengembangan **tidak pernah** mengambil data sesudah 2026-09-30 (`configs/project.json` `data_end`).

## 4. Bila terjadi gangguan

| Kejadian | Yang terjadi | Yang perlu dilakukan |
|---|---|---|
| Internet putus | request yang sama ditunggu dan diulang otomatis sampai koneksi kembali (maks. 6 jam per request) | tidak ada |
| Komputer mati / restart / listrik padam | proses berhenti; berkas tidak rusak (tulis atomik) | jalankan lagi `run_all.bat`; berlanjut dari checkpoint |
| Ingin otomatis lanjut tiap login | — | `powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1` |
| Ctrl+C | tahap ditandai `interrupted` | jalankan lagi perintah yang sama |
| Tahap gagal berulang | orkestrator berhenti dan menyebut log-nya | baca `logs/run_all_<tahap>.log`, perbaiki penyebab, jalankan lagi |
| Server sumber membatasi (HTTP 429/5xx) | ditunggu dengan jeda membesar | bila sering, set `ARIFNET_HTTP_DELAY_SCALE=2` di `.env` |
| "Pipeline lain masih berjalan" | ada `run_all` lain aktif | tutup jendela lainnya; kunci basi diambil alih otomatis |

Yang dilanjutkan secara rinci: chunk PIHPS per bulan (sha256 diverifikasi), iklim per lokasi-tahun, indeks berita per
tanggal-halaman, artikel per URL, sentimen per artikel (cache JSONL), search per kandidat-fold, validasi per
fold-seed, model neural per epoch, uji per model-seed. Melanjutkan menghasilkan angka yang sama persis dengan run
tanpa gangguan (diuji di `tests/`).

Perintah bantu:

```bat
python run_all.py --status                     :: status tahap
python run_all.py --only train_search_gru      :: jalankan satu tahap
python run_all.py --from preprocess_target     :: ulangi dari tahap tertentu (data mentah tidak diambil ulang)
python run_all.py --clean                      :: hapus data/ results/ logs/ state/ (minta konfirmasi)
```

## 5. Sesudah fase pengembangan selesai

1. Commit jejak yang wajib disimpan (ukurannya kecil):
   ```bat
   git add results/frozen results/search results/prospektif/REGISTERED.json results/models/arifnet
   git commit -m "chore(results): run ulang v1.1 - konfigurasi beku, registrasi, model final"
   git push
   ```
2. **Jangan mengubah kode** di `arifnet_core/` dan `01_collection/` s.d. `04_arif_net/` sampai uji prospektif dibuka:
   pembukaan menolak bila sha256 kode berbeda dari registrasi.

## 6. Uji prospektif (mulai 3 Desember 2026)

```bat
run_all.bat --prospective
```

Tahap `p_*` mengumpulkan data 2026-10-01 s.d. 2026-11-30 dengan collector yang sama, menjalankan preprocessing,
lalu membuka uji prospektif **sekali** (`results/prospektif/OPENED.json`). Perintah ditolak bila belum ada registrasi
atau tanggal belum lewat cutoff + 3 hari. Hasil: `results/prospektif/predictions/`, `summary_*.csv`, dan
`results/gap_analysis/prospektif/`.

## 7. Struktur hasil

```
results/
  search/        log pencarian per model (+ peringkat, cek ulang ARIF-Net)
  frozen/        konfigurasi beku per model (dipakai validasi, test, registrasi)
  validation/    relMAE dkk. per fold × seed
  runs/          prediksi per run (validasi/test)
  gap_analysis/  laporan celah (validasi; test/ dan prospektif/ terpisah)
  test/          test lama (OPENED.json + prediksi)
  prospektif/    REGISTERED.json, train_snapshot.csv, OPENED.json + prediksi
  models/arifnet bobot final 5 seed + model_card.json (untuk Kawan Pasar)
```

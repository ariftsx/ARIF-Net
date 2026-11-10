# Panduan kontribusi

## Lingkungan

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Sebelum commit

```bash
ruff check .          # lint (konfigurasi di pyproject.toml)
pytest                # uji unit & ketahanan resume (tanpa internet, tanpa data asli)
```

## Aturan

- **Protokol dulu.** Perubahan pada `arifnet_core/` dan `01_collection/` s.d. `04_arif_net/` sesudah registrasi uji
  prospektif akan membuat pembukaan ditolak (sha256 kode). Perubahan desain ARIF-Net dicatat di
  `04_arif_net/DEVLOG.md` beserta alasan dan skor F1-F2; data test dan data sesudah 2026-09-30 tidak boleh menjadi
  alasan perubahan.
- **Konfigurasi di `configs/`, bukan di kode.** Endpoint, parameter sumber, tabel referensi, dan hyperparameter
  tinggal di JSON. Tidak ada kredensial di repositori (lihat `SECURITY.md`).
- **Tulis atomik & dapat dilanjutkan.** Keluaran memakai `arifnet_core.io` (`save_df`, `save_json`,
  `append_csv`); proses panjang menyimpan progres agar bisa dilanjutkan.
- Commit memakai [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `chore:`).

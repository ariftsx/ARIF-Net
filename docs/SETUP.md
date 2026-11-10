# Setup

Panduan instalasi dan menjalankan pipeline sudah digabung ke **[RUNBOOK.md](RUNBOOK.md)** (prasyarat, instalasi,
urutan tahap, penanganan gangguan, uji prospektif). Ringkasnya:

```bash
git clone https://github.com/ariftsx/ARIF-Net.git && cd ARIF-Net
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
python -m arifnet_core.doctor                          # cek lingkungan
python run_all.py
```

Konfigurasi ada di `configs/` (lihat `docs/DATA_DICTIONARY.md` untuk kolom data). Pengaturan runtime opsional di
`.env` (contoh: `.env.example`).

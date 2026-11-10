# Kebijakan keamanan

- Pipeline tidak memerlukan kredensial apa pun; semua sumber data bersifat publik. Jangan menambahkan token, kata
  sandi, atau kunci API ke kode atau `configs/`. Bila suatu saat diperlukan, gunakan variabel environment atau
  berkas `.env` (sudah di-*ignore* git; contoh di `.env.example`).
- Data mentah (`data/`), cache model, log, dan state runtime tidak di-commit (`.gitignore`).
- Model sentimen diunduh dari Hugging Face dengan revisi commit yang dikunci (`configs/sentiment.json`) dan hanya
  berkas `safetensors`/konfigurasi yang diambil (tanpa kode jarak jauh, `trust_remote_code` tidak dipakai).
- Laporkan kerentanan atau kebocoran data secara privat ke pemilik repositori melalui GitHub
  (*Security → Report a vulnerability*), bukan lewat issue publik.

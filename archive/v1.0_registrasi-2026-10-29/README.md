# Arsip v1.0 — hasil sebelum run ulang v1.1

Konfigurasi beku dan log pencarian dari run pertama (registrasi uji prospektif 2026-10-29, commit `dd93046`).
Disimpan sebagai jejak riwayat dan rujukan angka yang sudah dipakai di proposal; **tidak dibaca oleh pipeline**.

| Folder | Isi |
|---|---|
| `frozen/` | konfigurasi beku 13 baseline + ARIF-Net A0 + 12 ablation (2026-10-26 s.d. 2026-10-29) |
| `search/` | log pencarian (`<model>.csv`), peringkat, dan cek ulang 5 seed ARIF-Net |
| `_arsip/arifnet_2026-10-28_lambda-beku/` | hasil ARIF-Net sebelum perbaikan laju belajar λ (lihat `04_arif_net/DEVLOG.md`) |

Run ulang v1.1 menulis hasil baru ke `results/` dari nol dengan skema yang sama (lihat `CHANGELOG.md`).

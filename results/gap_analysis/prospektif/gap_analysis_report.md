# 🔍 ARIF-Net -- Gap Analysis Report

## 1. Ringkasan Performa Model

| Rank | Model | Avg relMAE |
|---:|---|---:|
| 1 | arifnet__C-5 | 0.9751 ✓ |
| 2 | arifnet__C-2 | 0.9753 ✓ |
| 3 | arifnet | 0.9764 ✓ |
| 4 | arifnet__E-1-tcn | 0.9804 ✓ |
| 5 | arifnet__E-1-lstm | 0.9819 ✓ |
| 6 | arifnet__M-1 | 0.9835 ✓ |
| 7 | arifnet__X-1 | 0.9857 ✓ |
| 8 | arifnet__M-3 | 0.9887 ✓ |
| 9 | persistence | 1.0000 ✗ |
| 10 | arima | 1.0071 ✗ |
| 11 | arifnet__M-4 | 1.0130 ✗ |
| 12 | arifnet__M-2 | 1.0182 ✗ |
| 13 | tft | 1.1155 ✗ |
| 14 | arifnet__C-1 | 1.1403 ✗ |
| 15 | svr | 1.2026 ✗ |
| 16 | lstm | 1.3366 ✗ |
| 17 | arifnet__C-3 | 1.4009 ✗ |
| 18 | tcn_xgb | 1.4975 ✗ |
| 19 | arifnet__C-4 | 1.5156 ✗ |
| 20 | rf | 1.6945 ✗ |
| 21 | ridge | 1.8284 ✗ |
| 22 | bilstm | 1.9076 ✗ |
| 23 | dialstm | 1.9518 ✗ |
| 24 | gru | 1.9854 ✗ |
| 25 | xgb | 2.2277 ✗ |
| 26 | lgbm | 2.2358 ✗ |

## 2. Analisis Per Horizon

| Horizon | Avg relMAE | Best Model | relMAE | Models < 1.0 |
|---:|---:|---|---:|---:|
| 1d | 1.7007 | arifnet | 1.0000 | 0 |
| 3d | 1.3447 | dialstm | 0.8617 | 3 |
| 7d | 1.2105 | xgb | 0.8855 | 22 |
| 14d | 1.2990 | bilstm | 0.9208 | 13 |
| 30d | 1.1615 | ridge | 0.7864 | 19 |

## 3. Celah (Gap) yang Ditemukan

| Komoditas | Horizon | Best relMAE | Issue |
|---|---:|---:|---|
| Bawang Merah Ukuran Sedang | 1d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |
| Bawang Merah Ukuran Sedang | 3d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |
| Bawang Merah Ukuran Sedang | 7d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |
| Bawang Merah Ukuran Sedang | 14d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |
| Bawang Merah Ukuran Sedang | 30d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |
| Cabai Merah Keriting | 1d | 1.0000 | Semua model hanya marginal lebih baik dari persistence |

## 4. Multimodal vs Harga Saja

- Harga saja: relMAE = 1.5117
- Multimodal: relMAE = 1.7794
- **Multimodal belum membantu ✗**

## 5. Rekomendasi untuk ARIF-Net

1. MULTIMODAL MARGINAL: Fitur eksternal belum banyak membantu. Pertimbangkan mekanisme attention/gating untuk seleksi fitur yang lebih cerdas.
2. DITEMUKAN 6 GAP: Ada 6 skenario (komoditas×horizon) di mana semua model gagal. ARIF-Net perlu menangani skenario ini.
3. SARAN ARSITEKTUR: Berdasarkan analisis, pertimbangkan komponen: (1) Backbone temporal (LSTM/GRU/TCN) untuk harga, (2) Gated fusion untuk modalitas eksternal, (3) Horizon-aware head untuk multi-horizon, (4) Residual connection ke persistence baseline.

# Chỉ số đánh giá theo đề cương — `/content/drive/MyDrive/colab_de_cuong/ket_qua/thu`

- Ngày: 2026-11-18 11:35 · thiết bị: Tesla T4
- Tập đo: 10 câu thật, 5 giọng (anh_khoi 2, hong_nhung 2, manh_tuan 2, news_01 2, news_02 2), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 80 / 80 file; âm tiết có F0-RMSE: 3427 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 10 | 2.5 ± 1.6 | 6.2 ± 3.9 | 0 (mốc) | 1 (mốc) | 100.0 | 2.31 ± 0.29 | 100.0 | 3.95 ± 0.36 | 1 (mốc) | 5.30 ± 0.72 | 0.51 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 10 | 2.8 ± 1.8 | 7.0 ± 4.4 | 0.76 ± 0.18 | 0.976 ± 0.004 | 100.0 | 2.12 ± 0.17 | 100.0 | 3.95 ± 0.36 | 1.00 ± 0.00 | 5.40 ± 0.84 | 0.50 | 1.02 | — |
| ct_a_step009999_round_t0.3 (chỉ ID) | 10 | 2.9 ± 2.1 | 7.0 ± 4.9 | 1.81 ± 0.21 | 0.761 ± 0.037 | 100.0 | 2.21 ± 0.14 | 50.0 | 5.03 ± 0.32 | 0.78 ± 0.04 | 3.40 ± 0.84 | 0.27 | 0.64 | 0.031 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 10 | 2.6 ± 1.7 | 5.7 ± 3.8 | 1.75 ± 0.18 | 0.790 ± 0.033 | 100.0 | 2.28 ± 0.18 | 50.0 | 4.98 ± 0.38 | 0.79 ± 0.04 | 3.20 ± 1.00 | 0.29 | 0.60 | 0.030 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 10 | 3.6 ± 2.0 | 8.2 ± 4.7 | 1.81 ± 0.20 | 0.738 ± 0.082 | 90.0 | 2.12 ± 0.13 | 90.0 | 4.15 ± 0.38 | 0.96 ± 0.05 | 4.50 ± 0.79 | 0.55 | 0.85 | 0.030 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 10 | 3.7 ± 2.5 | 7.8 ± 4.6 | 1.73 ± 0.18 | 0.796 ± 0.026 | 100.0 | 2.24 ± 0.10 | 80.0 | 4.46 ± 0.41 | 0.89 ± 0.04 | 3.70 ± 0.78 | 0.45 | 0.70 | 0.035 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 10 | 2.7 ± 1.7 | 7.2 ± 4.8 | 1.79 ± 0.18 | 0.781 ± 0.043 | 100.0 | 2.17 ± 0.07 | 80.0 | 4.21 ± 0.31 | 0.94 ± 0.05 | 4.10 ± 0.46 | 0.49 | 0.77 | 0.031 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 10 | 3.3 ± 1.9 | 7.6 ± 4.4 | 1.79 ± 0.21 | 0.796 ± 0.032 | 100.0 | 2.26 ± 0.09 | 80.0 | 4.14 ± 0.39 | 0.96 ± 0.04 | 4.00 ± 0.65 | 0.55 | 0.75 | 0.030 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 6 | 3.4 ± 2.4 | 8.8 ± 5.7 | — | — | 100.0 | 3.50 ± 0.10 | — | 5.33 ± 1.20 | 0.63 |
| Audio thật (mốc) | News | 4 | 1.2 ± 1.0 | 2.4 ± 1.0 | — | — | 100.0 | 4.62 ± 0.06 | — | 5.25 ± 0.49 | 0.32 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 6 | 3.7 ± 2.7 | 9.8 ± 6.4 | 0.88 ± 0.26 | 0.974 ± 0.005 | 100.0 | 3.51 ± 0.10 | 1.00 ± 0.00 | 5.50 ± 1.41 | 0.62 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 4 | 1.5 ± 1.5 | 2.8 ± 1.6 | 0.58 ± 0.06 | 0.979 ± 0.004 | 100.0 | 4.62 ± 0.06 | 1.00 ± 0.00 | 5.25 ± 0.49 | 0.32 |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 6 | 3.5 ± 3.4 | 8.9 ± 7.7 | 1.99 ± 0.17 | 0.774 ± 0.050 | 16.7 | 4.67 ± 0.24 | 0.75 ± 0.05 | 4.17 ± 0.94 | 0.29 |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 4 | 1.9 ± 1.7 | 4.1 ± 3.2 | 1.54 ± 0.31 | 0.742 ± 0.056 | 100.0 | 5.57 ± 0.15 | 0.83 ± 0.03 | 2.25 ± 0.49 | 0.24 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.1 ± 2.7 | 7.1 ± 5.9 | 1.90 ± 0.16 | 0.814 ± 0.039 | 16.7 | 4.55 ± 0.26 | 0.77 ± 0.05 | 4.17 ± 0.94 | 0.31 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.7 ± 1.8 | 3.6 ± 3.6 | 1.53 ± 0.26 | 0.755 ± 0.043 | 100.0 | 5.62 ± 0.15 | 0.82 ± 0.02 | 1.75 ± 0.94 | 0.24 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 6 | 4.5 ± 3.0 | 10.7 ± 7.0 | 1.93 ± 0.28 | 0.745 ± 0.136 | 83.3 | 3.70 ± 0.22 | 0.95 ± 0.08 | 5.00 ± 1.13 | 0.62 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 4 | 2.3 ± 2.2 | 4.5 ± 3.5 | 1.63 ± 0.21 | 0.728 ± 0.065 | 100.0 | 4.82 ± 0.16 | 0.96 ± 0.03 | 3.75 ± 0.49 | 0.40 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 5.0 ± 3.9 | 10.5 ± 6.8 | 1.88 ± 0.17 | 0.818 ± 0.028 | 66.7 | 4.01 ± 0.32 | 0.88 ± 0.07 | 4.00 ± 1.24 | 0.49 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.7 ± 1.3 | 3.6 ± 2.1 | 1.51 ± 0.22 | 0.762 ± 0.030 | 100.0 | 5.13 ± 0.24 | 0.90 ± 0.04 | 3.25 ± 0.49 | 0.36 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 6 | 3.5 ± 2.7 | 9.6 ± 7.5 | 1.90 ± 0.23 | 0.803 ± 0.055 | 66.7 | 3.89 ± 0.25 | 0.90 ± 0.06 | 4.00 ± 0.51 | 0.58 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 4 | 1.4 ± 0.7 | 3.6 ± 1.7 | 1.63 ± 0.24 | 0.749 ± 0.061 | 100.0 | 4.67 ± 0.30 | 0.99 ± 0.06 | 4.25 ± 0.94 | 0.37 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 4.3 ± 2.9 | 10.3 ± 6.4 | 1.96 ± 0.23 | 0.823 ± 0.030 | 66.7 | 3.69 ± 0.20 | 0.95 ± 0.06 | 4.00 ± 1.01 | 0.65 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.7 ± 1.5 | 3.7 ± 2.5 | 1.54 ± 0.28 | 0.754 ± 0.046 | 100.0 | 4.83 ± 0.22 | 0.96 ± 0.03 | 4.00 ± 0.80 | 0.40 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 0.60 (n 63) | 0.91 (n 55) | 0.82 (n 51) | 1.25 (n 22) | 1.37 (n 22) | 0.90 (n 28) |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 0.42 (n 65) | 0.53 (n 48) | 0.53 (n 53) | 0.67 (n 28) | 0.71 (n 8) | 0.80 (n 50) |
| Mel thật → HiFi-GAN (mốc vocoder) | (tất cả) | 0.51 (n 128) | 0.73 (n 103) | 0.68 (n 104) | 0.93 (n 50) | 1.19 (n 30) | 0.83 (n 78) |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 1.75 (n 63) | 1.79 (n 55) | 2.09 (n 50) | 1.89 (n 21) | 2.86 (n 21) | 1.94 (n 29) |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 1.47 (n 65) | 1.38 (n 48) | 1.35 (n 53) | 1.46 (n 28) | 2.37 (n 7) | 1.86 (n 50) |
| ct_a_step009999_round_t0.3 (chỉ ID) | (tất cả) | 1.61 (n 128) | 1.60 (n 103) | 1.71 (n 103) | 1.64 (n 49) | 2.74 (n 28) | 1.89 (n 79) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.60 (n 62) | 1.60 (n 55) | 2.43 (n 51) | 1.83 (n 22) | 2.66 (n 23) | 1.68 (n 30) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.40 (n 65) | 1.37 (n 48) | 1.42 (n 53) | 1.49 (n 27) | 2.10 (n 8) | 1.85 (n 49) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.50 (n 127) | 1.49 (n 103) | 1.92 (n 104) | 1.65 (n 49) | 2.52 (n 31) | 1.79 (n 79) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 1.63 (n 63) | 1.85 (n 51) | 2.28 (n 51) | 1.56 (n 19) | 2.85 (n 18) | 1.67 (n 24) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 1.56 (n 65) | 1.39 (n 48) | 1.75 (n 53) | 1.74 (n 28) | 1.71 (n 7) | 1.74 (n 50) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | (tất cả) | 1.59 (n 128) | 1.63 (n 99) | 2.01 (n 104) | 1.67 (n 47) | 2.53 (n 25) | 1.72 (n 74) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.73 (n 63) | 1.77 (n 55) | 1.83 (n 50) | 1.91 (n 22) | 3.01 (n 22) | 1.63 (n 30) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.32 (n 65) | 1.42 (n 48) | 1.52 (n 52) | 1.39 (n 28) | 1.95 (n 8) | 1.78 (n 50) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.52 (n 128) | 1.61 (n 103) | 1.67 (n 102) | 1.62 (n 50) | 2.73 (n 30) | 1.72 (n 80) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 1.56 (n 63) | 1.71 (n 55) | 1.96 (n 52) | 1.82 (n 21) | 3.31 (n 23) | 1.92 (n 29) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 1.45 (n 65) | 1.51 (n 48) | 1.63 (n 51) | 1.70 (n 28) | 2.19 (n 7) | 1.82 (n 49) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | (tất cả) | 1.50 (n 128) | 1.62 (n 103) | 1.80 (n 103) | 1.75 (n 49) | 3.05 (n 30) | 1.86 (n 78) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.67 (n 63) | 1.73 (n 55) | 2.11 (n 50) | 1.82 (n 22) | 3.22 (n 22) | 1.95 (n 28) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.45 (n 65) | 1.37 (n 48) | 1.59 (n 53) | 1.34 (n 28) | 2.10 (n 7) | 1.77 (n 49) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.56 (n 128) | 1.56 (n 103) | 1.84 (n 103) | 1.55 (n 50) | 2.95 (n 29) | 1.84 (n 77) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 2 | 5.6 ± 4.9 | 12.2 ± 10.8 | — | — | 100.0 | 100.0 | 3.62 ± 0.20 | — | 5.50 ± 2.94 |
| Audio thật (mốc) | hong_nhung | Audiobook | 2 | 4.4 ± 0.8 | 12.6 ± 8.0 | — | — | 100.0 | 100.0 | 3.47 ± 0.14 | — | 5.00 ± 1.96 |
| Audio thật (mốc) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | — | — | 100.0 | 100.0 | 3.43 ± 0.05 | — | 5.50 ± 2.94 |
| Audio thật (mốc) | news_01 | News | 2 | 1.6 ± 1.8 | 2.4 ± 1.7 | — | — | 100.0 | 100.0 | 4.59 ± 0.13 | — | 5.00 ± 0.00 |
| Audio thật (mốc) | news_02 | News | 2 | 0.7 ± 0.8 | 2.4 ± 1.9 | — | — | 100.0 | 100.0 | 4.65 ± 0.03 | — | 5.50 ± 0.98 |
| Mel thật → HiFi-GAN (mốc vocoder) | anh_khoi | Audiobook | 2 | 6.1 ± 5.9 | 14.1 ± 14.6 | 1.14 ± 0.10 | 0.969 ± 0.014 | 100.0 | 100.0 | 3.63 ± 0.21 | 1.00 ± 0.00 | 6.00 ± 3.92 |
| Mel thật → HiFi-GAN (mốc vocoder) | hong_nhung | Audiobook | 2 | 4.7 ± 1.6 | 13.7 ± 1.8 | 0.54 ± 0.00 | 0.975 ± 0.000 | 100.0 | 100.0 | 3.47 ± 0.13 | 1.00 ± 0.00 | 5.00 ± 1.96 |
| Mel thật → HiFi-GAN (mốc vocoder) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 0.98 ± 0.50 | 0.977 ± 0.000 | 100.0 | 100.0 | 3.43 ± 0.04 | 1.00 ± 0.00 | 5.50 ± 2.94 |
| Mel thật → HiFi-GAN (mốc vocoder) | news_01 | News | 2 | 2.2 ± 2.9 | 3.2 ± 3.3 | 0.55 ± 0.09 | 0.981 ± 0.009 | 100.0 | 100.0 | 4.59 ± 0.13 | 1.00 ± 0.00 | 5.00 ± 0.00 |
| Mel thật → HiFi-GAN (mốc vocoder) | news_02 | News | 2 | 0.7 ± 0.8 | 2.4 ± 1.9 | 0.60 ± 0.08 | 0.978 ± 0.001 | 100.0 | 100.0 | 4.65 ± 0.04 | 1.00 ± 0.00 | 5.50 ± 0.98 |
| ct_a_step009999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 2 | 8.7 ± 3.9 | 20.5 ± 5.6 | 1.90 ± 0.01 | 0.790 ± 0.021 | 100.0 | 0.0 | 4.42 ± 0.16 | 0.82 ± 0.08 | 4.00 ± 1.96 |
| ct_a_step009999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 2 | 2.0 ± 0.1 | 6.3 ± 4.0 | 1.91 ± 0.27 | 0.702 ± 0.051 | 100.0 | 0.0 | 5.04 ± 0.03 | 0.69 ± 0.03 | 4.00 ± 0.00 |
| ct_a_step009999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.15 ± 0.48 | 0.830 ± 0.038 | 100.0 | 50.0 | 4.56 ± 0.10 | 0.75 ± 0.01 | 4.50 ± 2.94 |
| ct_a_step009999_round_t0.3 (chỉ ID) | news_01 | News | 2 | 2.4 ± 3.3 | 4.9 ± 6.5 | 1.76 ± 0.35 | 0.758 ± 0.117 | 100.0 | 100.0 | 5.63 ± 0.00 | 0.82 ± 0.02 | 2.00 ± 0.00 |
| ct_a_step009999_round_t0.3 (chỉ ID) | news_02 | News | 2 | 1.5 ± 2.3 | 3.3 ± 3.6 | 1.32 ± 0.29 | 0.726 ± 0.054 | 100.0 | 100.0 | 5.51 ± 0.32 | 0.84 ± 0.04 | 2.50 ± 0.98 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 6.5 ± 2.2 | 11.9 ± 3.7 | 1.75 ± 0.17 | 0.836 ± 0.017 | 100.0 | 0.0 | 4.41 ± 0.25 | 0.82 ± 0.09 | 4.00 ± 1.96 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 2.9 ± 4.7 | 9.4 ± 14.2 | 1.98 ± 0.45 | 0.759 ± 0.066 | 100.0 | 0.0 | 4.95 ± 0.06 | 0.70 ± 0.02 | 4.00 ± 0.00 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.98 ± 0.22 | 0.847 ± 0.016 | 100.0 | 50.0 | 4.30 ± 0.02 | 0.80 ± 0.01 | 4.50 ± 2.94 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 0.4 ± 0.7 | 0.8 ± 1.5 | 1.66 ± 0.51 | 0.778 ± 0.010 | 100.0 | 100.0 | 5.62 ± 0.04 | 0.82 ± 0.02 | 1.00 ± 0.00 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 3.1 ± 2.2 | 6.4 ± 4.0 | 1.40 ± 0.12 | 0.731 ± 0.082 | 100.0 | 100.0 | 5.63 ± 0.37 | 0.83 ± 0.05 | 2.50 ± 0.98 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 2 | 7.7 ± 2.9 | 15.2 ± 2.9 | 1.61 ± 0.28 | 0.816 ± 0.041 | 100.0 | 100.0 | 3.55 ± 0.49 | 1.03 ± 0.20 | 5.00 ± 3.92 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 2 | 5.9 ± 0.3 | 16.8 ± 7.9 | 2.07 ± 0.66 | 0.577 ± 0.338 | 50.0 | 50.0 | 3.83 ± 0.43 | 0.91 ± 0.14 | 4.50 ± 0.98 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.12 ± 0.26 | 0.842 ± 0.009 | 100.0 | 100.0 | 3.72 ± 0.37 | 0.92 ± 0.11 | 5.50 ± 0.98 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | news_01 | News | 2 | 2.0 ± 2.5 | 4.1 ± 4.9 | 1.81 ± 0.16 | 0.766 ± 0.101 | 100.0 | 100.0 | 4.69 ± 0.12 | 0.98 ± 0.05 | 4.00 ± 0.00 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | news_02 | News | 2 | 2.7 ± 4.6 | 5.0 ± 6.9 | 1.45 ± 0.02 | 0.690 ± 0.064 | 100.0 | 100.0 | 4.95 ± 0.07 | 0.94 ± 0.01 | 3.50 ± 0.98 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 8.9 ± 8.1 | 16.9 ± 6.1 | 1.66 ± 0.05 | 0.824 ± 0.012 | 100.0 | 100.0 | 3.74 ± 0.08 | 0.97 ± 0.03 | 4.00 ± 1.96 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.1 ± 1.2 | 14.7 ± 3.8 | 2.03 ± 0.37 | 0.783 ± 0.055 | 100.0 | 0.0 | 4.44 ± 0.66 | 0.78 ± 0.09 | 3.50 ± 2.94 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.96 ± 0.09 | 0.848 ± 0.014 | 100.0 | 100.0 | 3.86 ± 0.15 | 0.89 ± 0.02 | 4.50 ± 2.94 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.2 ± 2.9 | 4.1 ± 4.9 | 1.64 ± 0.26 | 0.778 ± 0.035 | 100.0 | 100.0 | 5.09 ± 0.24 | 0.90 ± 0.02 | 3.50 ± 0.98 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 1.2 ± 0.1 | 3.1 ± 0.5 | 1.39 ± 0.34 | 0.746 ± 0.047 | 100.0 | 100.0 | 5.17 ± 0.53 | 0.90 ± 0.09 | 3.00 ± 0.00 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 2 | 7.4 ± 0.5 | 20.5 ± 5.6 | 1.69 ± 0.04 | 0.825 ± 0.036 | 100.0 | 50.0 | 3.92 ± 0.01 | 0.92 ± 0.05 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 2 | 3.2 ± 0.3 | 8.4 ± 0.2 | 2.15 ± 0.61 | 0.738 ± 0.139 | 100.0 | 50.0 | 4.07 ± 0.46 | 0.85 ± 0.06 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.84 ± 0.14 | 0.846 ± 0.008 | 100.0 | 100.0 | 3.69 ± 0.67 | 0.94 ± 0.19 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_01 | News | 2 | 1.5 ± 1.5 | 3.2 ± 3.3 | 1.83 ± 0.01 | 0.774 ± 0.102 | 100.0 | 100.0 | 4.82 ± 0.45 | 0.95 ± 0.06 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_02 | News | 2 | 1.4 ± 0.9 | 4.0 ± 2.1 | 1.43 ± 0.19 | 0.723 ± 0.083 | 100.0 | 100.0 | 4.52 ± 0.40 | 1.03 ± 0.08 | 5.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 6.3 ± 1.1 | 16.2 ± 1.0 | 1.75 ± 0.06 | 0.823 ± 0.002 | 100.0 | 50.0 | 3.76 ± 0.46 | 0.97 ± 0.17 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.7 ± 3.7 | 14.7 ± 0.3 | 2.06 ± 0.71 | 0.787 ± 0.057 | 100.0 | 50.0 | 3.80 ± 0.41 | 0.92 ± 0.14 | 3.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.08 ± 0.11 | 0.859 ± 0.013 | 100.0 | 100.0 | 3.50 ± 0.08 | 0.98 ± 0.01 | 4.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.2 ± 2.9 | 4.1 ± 4.9 | 1.72 ± 0.46 | 0.783 ± 0.023 | 100.0 | 100.0 | 4.87 ± 0.47 | 0.94 ± 0.06 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 1.1 ± 1.6 | 3.3 ± 3.6 | 1.37 ± 0.16 | 0.726 ± 0.076 | 100.0 | 100.0 | 4.80 ± 0.23 | 0.97 ± 0.04 | 3.50 ± 0.98 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.50 | 4.88 | 0.13 | 0.64 | 0.28 | 9.84 | 3.76 | 48.06 | 29.75 | 0.28 | 2.55 |
| Audio thật (mốc) | News | 4.62 | 5.27 | 0.08 | 0.32 | 0.12 | 7.30 | 2.85 | 55.93 | 29.65 | 0.29 | 2.44 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 3.51 | 4.91 | 0.13 | 0.64 | 0.28 | 9.82 | 3.82 | 50.01 | 30.96 | 0.28 | 2.58 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 4.62 | 5.28 | 0.08 | 0.32 | 0.12 | 7.22 | 2.82 | 53.65 | 29.07 | 0.29 | 2.56 |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 4.67 | 5.39 | 0.10 | 0.29 | 0.13 | 10.54 | 3.94 | 55.70 | 23.44 | 0.24 | 2.49 |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 5.57 | 5.85 | 0.04 | 0.24 | 0.05 | 7.06 | 2.73 | 63.34 | 23.70 | 0.23 | 2.93 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 4.55 | 5.29 | 0.10 | 0.31 | 0.14 | 10.59 | 4.03 | 56.30 | 23.28 | 0.24 | 2.32 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 5.62 | 5.85 | 0.03 | 0.24 | 0.04 | 7.09 | 2.72 | 64.31 | 21.88 | 0.22 | 2.44 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 3.70 | 5.11 | 0.12 | 0.65 | 0.27 | 9.98 | 3.76 | 55.17 | 26.76 | 0.26 | 2.53 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 4.82 | 5.44 | 0.06 | 0.40 | 0.11 | 6.77 | 2.62 | 55.86 | 25.74 | 0.24 | 3.36 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 4.01 | 4.91 | 0.10 | 0.49 | 0.18 | 10.18 | 3.88 | 53.48 | 26.57 | 0.26 | 2.46 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 5.13 | 5.66 | 0.05 | 0.36 | 0.09 | 7.02 | 2.75 | 60.09 | 26.39 | 0.25 | 2.75 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 3.89 | 4.98 | 0.10 | 0.58 | 0.22 | 9.34 | 3.58 | 52.76 | 27.97 | 0.27 | 2.39 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 4.67 | 5.29 | 0.07 | 0.37 | 0.12 | 6.85 | 2.69 | 58.55 | 29.65 | 0.28 | 2.99 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.81 | 0.10 | 0.68 | 0.23 | 10.19 | 3.85 | 52.31 | 27.93 | 0.26 | 2.50 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 4.83 | 5.50 | 0.06 | 0.40 | 0.12 | 7.33 | 2.82 | 58.90 | 27.26 | 0.26 | 2.57 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

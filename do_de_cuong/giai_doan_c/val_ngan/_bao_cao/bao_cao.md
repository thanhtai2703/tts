# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val_ngan`

- Ngày: 2026-11-30 02:36 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 100 câu thật, 5 giọng (anh_khoi 20, hong_nhung 20, manh_tuan 20, news_01 20, news_02 20), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 1200 / 1200 file; âm tiết có F0-RMSE: 13402 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 100 | 4.1 ± 1.2 | 8.9 ± 2.3 | 0 (mốc) | 1 (mốc) | 100.0 | 2.66 ± 0.10 | 78.0 | 4.61 ± 0.18 | 1 (mốc) | 0.60 ± 0.14 | 0.56 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 100 | 7.5 ± 1.8 | 15.0 ± 3.7 | 1.43 ± 0.16 | 0.771 ± 0.013 | 99.0 | 1.82 ± 0.07 | 79.0 | 4.60 ± 0.17 | 1.00 ± 0.00 | 0.54 ± 0.14 | 0.59 | 0.90 | — |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.2 ± 1.2 | 8.2 ± 2.0 | 2.22 ± 0.15 | 0.707 ± 0.018 | 100.0 | 2.61 ± 0.08 | 78.0 | 4.65 ± 0.14 | 0.99 ± 0.02 | 1.14 ± 0.15 | 0.45 | 1.90 | 0.067 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.1 ± 1.8 | 10.4 ± 3.1 | 2.32 ± 0.15 | 0.704 ± 0.019 | 100.0 | 2.55 ± 0.08 | 78.0 | 4.34 ± 0.15 | 1.07 ± 0.03 | 1.18 ± 0.17 | 0.52 | 1.97 | 0.075 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.4 ± 1.4 | 9.2 ± 2.3 | 2.30 ± 0.18 | 0.685 ± 0.018 | 100.0 | 2.48 ± 0.09 | 74.0 | 4.80 ± 0.15 | 0.96 ± 0.02 | 0.79 ± 0.13 | 0.37 | 1.32 | 0.071 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.9 ± 1.9 | 12.1 ± 3.2 | 2.34 ± 0.16 | 0.683 ± 0.019 | 100.0 | 2.40 ± 0.09 | 78.0 | 4.64 ± 0.17 | 1.00 ± 0.03 | 0.83 ± 0.14 | 0.38 | 1.38 | 0.083 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.5 ± 1.5 | 9.5 ± 2.6 | 2.23 ± 0.16 | 0.693 ± 0.019 | 100.0 | 2.58 ± 0.08 | 71.0 | 4.87 ± 0.15 | 0.95 ± 0.02 | 0.95 ± 0.15 | 0.41 | 1.58 | 0.068 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.0 ± 1.6 | 10.8 ± 3.0 | 2.30 ± 0.17 | 0.687 ± 0.018 | 100.0 | 2.52 ± 0.09 | 73.0 | 4.69 ± 0.17 | 0.99 ± 0.03 | 0.60 ± 0.14 | 0.43 | 1.00 | 0.085 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.4 ± 1.6 | 9.5 ± 2.8 | 2.30 ± 0.17 | 0.682 ± 0.018 | 100.0 | 2.56 ± 0.09 | 71.0 | 4.73 ± 0.14 | 0.97 ± 0.02 | 0.57 ± 0.13 | 0.42 | 0.95 | 0.066 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.8 ± 1.7 | 10.3 ± 2.9 | 2.37 ± 0.17 | 0.682 ± 0.018 | 100.0 | 2.46 ± 0.09 | 73.0 | 4.64 ± 0.17 | 1.00 ± 0.03 | 0.40 ± 0.10 | 0.47 | 0.67 | 0.080 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.8 ± 1.6 | 10.5 ± 3.5 | 2.30 ± 0.18 | 0.692 ± 0.017 | 100.0 | 2.53 ± 0.08 | 69.0 | 4.89 ± 0.14 | 0.94 ± 0.02 | 0.76 ± 0.15 | 0.37 | 1.27 | 0.070 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.6 ± 1.8 | 11.0 ± 2.9 | 2.38 ± 0.17 | 0.686 ± 0.017 | 100.0 | 2.44 ± 0.08 | 75.0 | 4.76 ± 0.16 | 0.97 ± 0.03 | 0.44 ± 0.13 | 0.41 | 0.73 | 0.083 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 60 | 5.3 ± 1.7 | 12.2 ± 3.4 | — | — | 78.3 | 4.18 ± 0.21 | — | 0.72 ± 0.20 | 0.67 |
| Audio thật (mốc) | News | 40 | 2.3 ± 1.4 | 4.0 ± 2.1 | — | — | 77.5 | 5.27 ± 0.17 | — | 0.42 ± 0.18 | 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 60 | 10.7 ± 2.6 | 21.9 ± 5.3 | 1.77 ± 0.23 | 0.787 ± 0.019 | 71.7 | 4.16 ± 0.20 | 1.00 ± 0.00 | 0.67 ± 0.20 | 0.69 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 40 | 2.6 ± 1.4 | 4.6 ± 1.9 | 0.92 ± 0.08 | 0.747 ± 0.016 | 90.0 | 5.27 ± 0.17 | 1.00 ± 0.00 | 0.35 ± 0.18 | 0.29 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.3 ± 1.9 | 10.5 ± 3.0 | 2.38 ± 0.16 | 0.717 ± 0.024 | 71.7 | 4.20 ± 0.14 | 0.99 ± 0.04 | 1.42 ± 0.18 | 0.50 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.6 ± 1.1 | 4.9 ± 2.1 | 1.98 ± 0.26 | 0.692 ± 0.028 | 87.5 | 5.32 ± 0.09 | 0.99 ± 0.03 | 0.72 ± 0.20 | 0.30 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.6 ± 2.9 | 13.2 ± 4.7 | 2.57 ± 0.18 | 0.712 ± 0.024 | 75.0 | 3.87 ± 0.15 | 1.08 ± 0.04 | 1.42 ± 0.21 | 0.59 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.8 ± 1.2 | 6.1 ± 2.7 | 1.93 ± 0.23 | 0.691 ± 0.031 | 82.5 | 5.04 ± 0.14 | 1.05 ± 0.03 | 0.82 ± 0.23 | 0.34 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.1 ± 2.0 | 10.9 ± 3.3 | 2.53 ± 0.23 | 0.696 ± 0.024 | 66.7 | 4.34 ± 0.15 | 0.96 ± 0.03 | 0.98 ± 0.16 | 0.40 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 3.5 ± 1.5 | 6.6 ± 2.8 | 1.96 ± 0.25 | 0.668 ± 0.027 | 85.0 | 5.49 ± 0.09 | 0.96 ± 0.03 | 0.50 ± 0.20 | 0.26 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.5 ± 2.6 | 14.5 ± 4.5 | 2.56 ± 0.20 | 0.695 ± 0.023 | 71.7 | 4.06 ± 0.14 | 1.03 ± 0.04 | 1.07 ± 0.19 | 0.42 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 5.0 ± 2.6 | 8.5 ± 3.8 | 2.00 ± 0.24 | 0.666 ± 0.031 | 87.5 | 5.51 ± 0.14 | 0.96 ± 0.03 | 0.47 ± 0.19 | 0.25 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.9 ± 2.3 | 12.5 ± 3.8 | 2.40 ± 0.18 | 0.703 ± 0.025 | 61.7 | 4.42 ± 0.16 | 0.95 ± 0.03 | 1.23 ± 0.18 | 0.45 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.4 ± 1.1 | 5.1 ± 2.4 | 1.99 ± 0.28 | 0.678 ± 0.028 | 85.0 | 5.54 ± 0.10 | 0.95 ± 0.02 | 0.53 ± 0.20 | 0.26 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.3 ± 2.5 | 14.4 ± 4.6 | 2.47 ± 0.20 | 0.697 ± 0.024 | 65.0 | 4.17 ± 0.16 | 1.01 ± 0.04 | 0.85 ± 0.20 | 0.46 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.9 ± 1.4 | 5.4 ± 2.4 | 2.04 ± 0.30 | 0.673 ± 0.026 | 85.0 | 5.48 ± 0.14 | 0.96 ± 0.03 | 0.23 ± 0.15 | 0.26 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.6 ± 2.6 | 12.2 ± 4.3 | 2.49 ± 0.19 | 0.697 ± 0.022 | 70.0 | 4.29 ± 0.13 | 0.97 ± 0.03 | 0.63 ± 0.16 | 0.49 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.5 ± 1.1 | 5.6 ± 2.3 | 2.02 ± 0.28 | 0.658 ± 0.029 | 72.5 | 5.39 ± 0.11 | 0.98 ± 0.03 | 0.47 ± 0.22 | 0.27 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.9 ± 2.6 | 13.3 ± 4.4 | 2.60 ± 0.20 | 0.698 ± 0.022 | 71.7 | 4.10 ± 0.15 | 1.02 ± 0.04 | 0.57 ± 0.14 | 0.50 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 3.0 ± 1.3 | 5.9 ± 2.3 | 2.03 ± 0.26 | 0.658 ± 0.028 | 75.0 | 5.46 ± 0.12 | 0.97 ± 0.03 | 0.15 ± 0.11 | 0.29 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.1 ± 2.5 | 13.8 ± 5.4 | 2.46 ± 0.21 | 0.705 ± 0.022 | 61.7 | 4.45 ± 0.13 | 0.94 ± 0.03 | 1.05 ± 0.19 | 0.39 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.8 ± 1.4 | 5.5 ± 2.5 | 2.05 ± 0.30 | 0.671 ± 0.026 | 80.0 | 5.55 ± 0.12 | 0.95 ± 0.03 | 0.33 ± 0.16 | 0.26 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.8 ± 2.7 | 13.9 ± 4.3 | 2.60 ± 0.22 | 0.693 ± 0.023 | 70.0 | 4.25 ± 0.14 | 0.98 ± 0.04 | 0.65 ± 0.19 | 0.43 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 3.8 ± 1.7 | 6.5 ± 2.8 | 2.05 ± 0.26 | 0.676 ± 0.027 | 82.5 | 5.52 ± 0.13 | 0.96 ± 0.03 | 0.12 ± 0.10 | 0.25 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.49 (n 182) | 1.36 (n 131) | 2.40 (n 148) | 1.67 (n 52) | 2.16 (n 43) | 1.64 (n 60) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.69 (n 158) | 0.73 (n 94) | 0.95 (n 149) | 1.07 (n 61) | 1.00 (n 17) | 1.16 (n 120) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.12 (n 340) | 1.10 (n 225) | 1.67 (n 297) | 1.35 (n 113) | 1.83 (n 60) | 1.32 (n 180) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.28 (n 185) | 1.92 (n 141) | 2.75 (n 148) | 2.38 (n 55) | 2.55 (n 43) | 2.28 (n 65) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.68 (n 157) | 1.81 (n 93) | 1.88 (n 150) | 2.10 (n 58) | 2.27 (n 17) | 2.07 (n 117) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.01 (n 342) | 1.88 (n 234) | 2.31 (n 298) | 2.24 (n 113) | 2.47 (n 60) | 2.15 (n 182) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.37 (n 186) | 2.06 (n 136) | 3.11 (n 149) | 2.42 (n 55) | 2.92 (n 42) | 2.37 (n 65) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.77 (n 157) | 1.66 (n 93) | 1.82 (n 147) | 2.02 (n 55) | 2.25 (n 15) | 2.02 (n 118) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.09 (n 343) | 1.90 (n 229) | 2.47 (n 296) | 2.22 (n 110) | 2.75 (n 57) | 2.14 (n 183) |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.32 (n 184) | 1.94 (n 136) | 3.31 (n 148) | 2.36 (n 55) | 2.43 (n 43) | 2.31 (n 62) |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 157) | 1.72 (n 93) | 1.92 (n 149) | 2.10 (n 60) | 1.90 (n 17) | 2.04 (n 119) |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 341) | 1.85 (n 229) | 2.61 (n 297) | 2.22 (n 115) | 2.28 (n 60) | 2.13 (n 181) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.35 (n 183) | 1.91 (n 137) | 3.14 (n 145) | 2.66 (n 55) | 2.89 (n 42) | 2.34 (n 64) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.77 (n 158) | 1.71 (n 92) | 1.84 (n 149) | 2.20 (n 61) | 1.98 (n 17) | 2.11 (n 119) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 341) | 1.83 (n 229) | 2.48 (n 294) | 2.41 (n 116) | 2.63 (n 59) | 2.20 (n 183) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 185) | 1.93 (n 139) | 2.81 (n 146) | 2.28 (n 54) | 2.42 (n 44) | 2.39 (n 63) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 157) | 1.85 (n 92) | 1.91 (n 150) | 2.18 (n 58) | 1.95 (n 17) | 2.11 (n 119) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.05 (n 342) | 1.90 (n 231) | 2.35 (n 296) | 2.23 (n 112) | 2.29 (n 61) | 2.21 (n 182) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 184) | 1.97 (n 135) | 2.92 (n 148) | 2.41 (n 54) | 2.43 (n 42) | 2.33 (n 64) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 158) | 1.81 (n 92) | 1.96 (n 148) | 2.08 (n 57) | 2.28 (n 17) | 2.18 (n 116) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 342) | 1.91 (n 227) | 2.44 (n 296) | 2.24 (n 111) | 2.39 (n 59) | 2.23 (n 180) |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.29 (n 186) | 1.95 (n 137) | 3.10 (n 146) | 2.36 (n 54) | 2.85 (n 41) | 2.19 (n 66) |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.75 (n 157) | 1.97 (n 94) | 1.83 (n 149) | 2.21 (n 55) | 2.28 (n 17) | 2.16 (n 116) |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 343) | 1.96 (n 231) | 2.46 (n 295) | 2.29 (n 109) | 2.68 (n 58) | 2.17 (n 182) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.39 (n 183) | 2.06 (n 137) | 3.09 (n 146) | 2.66 (n 55) | 2.66 (n 41) | 2.35 (n 65) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 158) | 1.94 (n 91) | 1.90 (n 148) | 2.23 (n 58) | 2.12 (n 17) | 2.06 (n 114) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 341) | 2.01 (n 228) | 2.49 (n 294) | 2.44 (n 113) | 2.50 (n 58) | 2.16 (n 179) |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.40 (n 185) | 1.91 (n 137) | 3.08 (n 147) | 2.50 (n 55) | 2.45 (n 43) | 2.23 (n 65) |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.74 (n 157) | 1.84 (n 91) | 1.95 (n 150) | 1.99 (n 53) | 2.40 (n 17) | 2.07 (n 114) |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.10 (n 342) | 1.88 (n 228) | 2.51 (n 297) | 2.25 (n 108) | 2.43 (n 60) | 2.13 (n 179) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.49 (n 182) | 1.94 (n 138) | 3.19 (n 148) | 2.61 (n 55) | 2.78 (n 39) | 2.28 (n 66) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.80 (n 157) | 1.76 (n 88) | 1.94 (n 150) | 2.21 (n 58) | 2.13 (n 17) | 2.07 (n 113) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.17 (n 339) | 1.87 (n 226) | 2.56 (n 298) | 2.40 (n 113) | 2.58 (n 56) | 2.14 (n 179) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 20 | 5.3 ± 3.3 | 13.3 ± 7.4 | — | — | 100.0 | 90.0 | 4.08 ± 0.30 | — | 0.85 ± 0.38 |
| Audio thật (mốc) | hong_nhung | Audiobook | 20 | 4.9 ± 2.6 | 9.6 ± 4.4 | — | — | 100.0 | 60.0 | 4.41 ± 0.38 | — | 0.45 ± 0.30 |
| Audio thật (mốc) | manh_tuan | Audiobook | 20 | 5.7 ± 3.1 | 13.8 ± 5.7 | — | — | 100.0 | 85.0 | 4.03 ± 0.39 | — | 0.85 ± 0.36 |
| Audio thật (mốc) | news_01 | News | 20 | 2.5 ± 2.4 | 3.7 ± 2.9 | — | — | 100.0 | 65.0 | 5.21 ± 0.26 | — | 0.40 ± 0.30 |
| Audio thật (mốc) | news_02 | News | 20 | 2.2 ± 1.4 | 4.3 ± 3.2 | — | — | 100.0 | 90.0 | 5.33 ± 0.22 | — | 0.45 ± 0.22 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | anh_khoi | Audiobook | 20 | 10.7 ± 4.9 | 21.8 ± 10.1 | 1.91 ± 0.29 | 0.830 ± 0.019 | 100.0 | 95.0 | 4.07 ± 0.29 | 1.00 ± 0.01 | 0.75 ± 0.37 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | hong_nhung | Audiobook | 20 | 9.9 ± 3.6 | 18.8 ± 6.4 | 0.93 ± 0.12 | 0.746 ± 0.029 | 100.0 | 35.0 | 4.40 ± 0.36 | 1.00 ± 0.01 | 0.45 ± 0.30 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | manh_tuan | Audiobook | 20 | 11.6 ± 5.0 | 25.1 ± 10.9 | 2.45 ± 0.37 | 0.786 ± 0.037 | 95.0 | 85.0 | 4.02 ± 0.39 | 1.00 ± 0.00 | 0.80 ± 0.34 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_01 | News | 20 | 3.4 ± 2.5 | 5.0 ± 3.2 | 1.06 ± 0.09 | 0.757 ± 0.025 | 100.0 | 85.0 | 5.21 ± 0.25 | 1.00 ± 0.00 | 0.35 ± 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_02 | News | 20 | 1.9 ± 1.2 | 4.2 ± 2.1 | 0.77 ± 0.10 | 0.738 ± 0.021 | 100.0 | 95.0 | 5.33 ± 0.22 | 1.00 ± 0.00 | 0.35 ± 0.21 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.8 ± 3.1 | 14.1 ± 5.9 | 2.01 ± 0.23 | 0.773 ± 0.026 | 100.0 | 95.0 | 4.08 ± 0.16 | 1.00 ± 0.06 | 1.60 ± 0.33 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 3.5 ± 1.7 | 8.5 ± 3.8 | 2.18 ± 0.16 | 0.720 ± 0.029 | 100.0 | 35.0 | 4.52 ± 0.19 | 0.97 ± 0.06 | 1.30 ± 0.25 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 5.5 ± 4.3 | 8.8 ± 5.4 | 2.94 ± 0.25 | 0.657 ± 0.049 | 100.0 | 85.0 | 3.99 ± 0.29 | 1.01 ± 0.06 | 1.35 ± 0.33 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 2.6 ± 1.6 | 4.4 ± 2.9 | 2.47 ± 0.39 | 0.695 ± 0.038 | 100.0 | 75.0 | 5.33 ± 0.14 | 0.98 ± 0.04 | 1.15 ± 0.16 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.5 ± 1.6 | 5.3 ± 3.2 | 1.48 ± 0.18 | 0.688 ± 0.041 | 100.0 | 100.0 | 5.31 ± 0.12 | 1.01 ± 0.04 | 0.30 ± 0.25 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 8.1 ± 4.1 | 16.3 ± 8.8 | 2.24 ± 0.26 | 0.771 ± 0.027 | 100.0 | 95.0 | 3.72 ± 0.11 | 1.10 ± 0.07 | 1.75 ± 0.34 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.7 ± 2.1 | 11.1 ± 4.5 | 2.30 ± 0.20 | 0.697 ± 0.037 | 100.0 | 40.0 | 4.23 ± 0.26 | 1.04 ± 0.06 | 1.35 ± 0.26 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 7.0 ± 7.4 | 12.1 ± 10.0 | 3.19 ± 0.29 | 0.669 ± 0.044 | 100.0 | 90.0 | 3.67 ± 0.30 | 1.11 ± 0.08 | 1.15 ± 0.46 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.1 ± 1.9 | 6.6 ± 4.4 | 2.35 ± 0.38 | 0.687 ± 0.047 | 100.0 | 70.0 | 4.94 ± 0.22 | 1.06 ± 0.04 | 1.20 ± 0.23 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.5 ± 1.4 | 5.7 ± 3.4 | 1.51 ± 0.08 | 0.695 ± 0.042 | 100.0 | 95.0 | 5.13 ± 0.16 | 1.04 ± 0.05 | 0.45 ± 0.33 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.3 ± 3.1 | 13.1 ± 5.4 | 1.98 ± 0.32 | 0.767 ± 0.026 | 100.0 | 100.0 | 4.22 ± 0.13 | 0.96 ± 0.06 | 1.05 ± 0.30 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.2 ± 2.1 | 9.9 ± 4.4 | 2.16 ± 0.18 | 0.682 ± 0.032 | 100.0 | 10.0 | 4.81 ± 0.18 | 0.91 ± 0.06 | 1.20 ± 0.30 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 4.8 ± 4.9 | 9.8 ± 7.0 | 3.46 ± 0.28 | 0.638 ± 0.045 | 100.0 | 90.0 | 3.99 ± 0.27 | 1.01 ± 0.06 | 0.70 ± 0.21 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.6 ± 2.5 | 6.0 ± 3.9 | 2.46 ± 0.38 | 0.672 ± 0.039 | 100.0 | 70.0 | 5.42 ± 0.13 | 0.96 ± 0.04 | 0.85 ± 0.26 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 3.3 ± 1.6 | 7.3 ± 4.1 | 1.45 ± 0.12 | 0.664 ± 0.039 | 100.0 | 100.0 | 5.57 ± 0.12 | 0.96 ± 0.04 | 0.15 ± 0.21 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.9 ± 3.5 | 15.8 ± 6.8 | 2.13 ± 0.24 | 0.743 ± 0.032 | 100.0 | 95.0 | 3.90 ± 0.11 | 1.05 ± 0.07 | 1.50 ± 0.30 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 5.6 ± 2.1 | 14.6 ± 5.6 | 2.17 ± 0.20 | 0.693 ± 0.035 | 100.0 | 30.0 | 4.46 ± 0.21 | 0.99 ± 0.06 | 1.00 ± 0.35 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.9 ± 6.8 | 13.1 ± 10.7 | 3.38 ± 0.27 | 0.648 ± 0.045 | 100.0 | 90.0 | 3.81 ± 0.30 | 1.07 ± 0.08 | 0.70 ± 0.21 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 4.4 ± 3.2 | 7.2 ± 4.7 | 2.46 ± 0.36 | 0.672 ± 0.046 | 100.0 | 75.0 | 5.36 ± 0.22 | 0.98 ± 0.04 | 0.75 ± 0.24 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 5.5 ± 4.1 | 9.8 ± 6.2 | 1.54 ± 0.17 | 0.659 ± 0.042 | 100.0 | 100.0 | 5.65 ± 0.17 | 0.95 ± 0.04 | 0.20 ± 0.23 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.8 ± 3.3 | 16.0 ± 7.6 | 1.98 ± 0.25 | 0.765 ± 0.026 | 100.0 | 90.0 | 4.29 ± 0.15 | 0.95 ± 0.06 | 1.50 ± 0.27 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.6 ± 2.1 | 10.2 ± 4.4 | 2.14 ± 0.18 | 0.691 ± 0.037 | 100.0 | 10.0 | 4.94 ± 0.21 | 0.89 ± 0.05 | 1.30 ± 0.25 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.3 ± 5.8 | 11.2 ± 7.3 | 3.07 ± 0.26 | 0.652 ± 0.050 | 100.0 | 85.0 | 4.04 ± 0.29 | 1.00 ± 0.06 | 0.90 ± 0.35 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 2.7 ± 1.7 | 6.0 ± 4.2 | 2.53 ± 0.42 | 0.671 ± 0.039 | 100.0 | 70.0 | 5.47 ± 0.15 | 0.95 ± 0.03 | 0.95 ± 0.27 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.1 ± 1.3 | 4.1 ± 2.5 | 1.44 ± 0.12 | 0.684 ± 0.041 | 100.0 | 100.0 | 5.61 ± 0.13 | 0.95 ± 0.04 | 0.10 ± 0.13 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.8 ± 3.7 | 15.4 ± 7.4 | 1.94 ± 0.22 | 0.751 ± 0.028 | 100.0 | 95.0 | 4.03 ± 0.15 | 1.01 ± 0.07 | 1.35 ± 0.29 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 5.3 ± 2.1 | 13.4 ± 5.0 | 2.24 ± 0.19 | 0.691 ± 0.036 | 100.0 | 15.0 | 4.59 ± 0.25 | 0.96 ± 0.06 | 0.50 ± 0.33 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.9 ± 6.3 | 14.5 ± 10.6 | 3.22 ± 0.33 | 0.649 ± 0.047 | 100.0 | 85.0 | 3.88 ± 0.33 | 1.05 ± 0.08 | 0.70 ± 0.29 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.2 ± 2.3 | 5.1 ± 3.9 | 2.60 ± 0.46 | 0.678 ± 0.038 | 100.0 | 70.0 | 5.36 ± 0.23 | 0.97 ± 0.04 | 0.35 ± 0.26 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.7 ± 1.6 | 5.7 ± 3.0 | 1.47 ± 0.12 | 0.669 ± 0.036 | 100.0 | 100.0 | 5.60 ± 0.16 | 0.95 ± 0.04 | 0.10 ± 0.13 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.4 ± 3.8 | 12.9 ± 6.2 | 2.12 ± 0.25 | 0.753 ± 0.031 | 100.0 | 95.0 | 4.18 ± 0.14 | 0.97 ± 0.06 | 0.65 ± 0.26 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 3.5 ± 1.9 | 9.4 ± 4.3 | 2.09 ± 0.14 | 0.680 ± 0.029 | 100.0 | 25.0 | 4.59 ± 0.18 | 0.96 ± 0.06 | 0.60 ± 0.33 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.9 ± 6.4 | 14.2 ± 10.5 | 3.24 ± 0.30 | 0.658 ± 0.041 | 100.0 | 90.0 | 4.09 ± 0.26 | 0.98 ± 0.06 | 0.65 ± 0.26 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 2.8 ± 1.6 | 6.6 ± 3.4 | 2.63 ± 0.40 | 0.666 ± 0.041 | 100.0 | 45.0 | 5.23 ± 0.14 | 0.99 ± 0.03 | 0.70 ± 0.35 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.2 ± 1.7 | 4.5 ± 3.2 | 1.41 ± 0.11 | 0.650 ± 0.043 | 100.0 | 100.0 | 5.55 ± 0.13 | 0.96 ± 0.04 | 0.25 ± 0.24 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 7.1 ± 3.6 | 15.9 ± 7.2 | 2.30 ± 0.26 | 0.750 ± 0.032 | 100.0 | 100.0 | 3.95 ± 0.13 | 1.03 ± 0.07 | 0.70 ± 0.29 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.1 ± 1.9 | 10.3 ± 4.5 | 2.29 ± 0.24 | 0.686 ± 0.032 | 100.0 | 30.0 | 4.46 ± 0.25 | 0.99 ± 0.04 | 0.40 ± 0.22 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.6 ± 6.8 | 13.7 ± 10.3 | 3.20 ± 0.37 | 0.657 ± 0.041 | 100.0 | 85.0 | 3.88 ± 0.30 | 1.05 ± 0.08 | 0.60 ± 0.22 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.2 ± 2.1 | 5.7 ± 3.2 | 2.54 ± 0.40 | 0.672 ± 0.036 | 100.0 | 50.0 | 5.32 ± 0.16 | 0.98 ± 0.03 | 0.20 ± 0.18 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.9 ± 1.5 | 6.1 ± 3.3 | 1.52 ± 0.13 | 0.645 ± 0.042 | 100.0 | 100.0 | 5.59 ± 0.15 | 0.96 ± 0.04 | 0.10 ± 0.13 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.0 ± 2.9 | 13.6 ± 6.0 | 2.07 ± 0.29 | 0.758 ± 0.027 | 100.0 | 75.0 | 4.35 ± 0.14 | 0.94 ± 0.06 | 1.30 ± 0.35 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.7 ± 2.7 | 11.2 ± 6.5 | 2.16 ± 0.20 | 0.688 ± 0.036 | 100.0 | 20.0 | 4.77 ± 0.18 | 0.92 ± 0.06 | 1.30 ± 0.29 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 7.6 ± 6.5 | 16.6 ± 13.8 | 3.16 ± 0.35 | 0.669 ± 0.038 | 100.0 | 90.0 | 4.24 ± 0.26 | 0.95 ± 0.06 | 0.55 ± 0.22 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.3 ± 2.4 | 6.1 ± 4.2 | 2.68 ± 0.46 | 0.666 ± 0.036 | 100.0 | 60.0 | 5.31 ± 0.13 | 0.98 ± 0.03 | 0.60 ± 0.26 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.3 ± 1.4 | 4.8 ± 2.8 | 1.43 ± 0.11 | 0.677 ± 0.040 | 100.0 | 100.0 | 5.80 ± 0.13 | 0.92 ± 0.04 | 0.05 ± 0.10 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 9.4 ± 5.1 | 17.7 ± 8.2 | 2.30 ± 0.30 | 0.739 ± 0.034 | 100.0 | 100.0 | 4.09 ± 0.13 | 1.00 ± 0.07 | 0.80 ± 0.37 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.9 ± 2.7 | 13.2 ± 6.9 | 2.15 ± 0.20 | 0.680 ± 0.032 | 100.0 | 20.0 | 4.58 ± 0.23 | 0.96 ± 0.06 | 0.60 ± 0.39 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.2 ± 5.7 | 11.0 ± 7.2 | 3.37 ± 0.36 | 0.658 ± 0.043 | 100.0 | 90.0 | 4.08 ± 0.29 | 0.99 ± 0.08 | 0.55 ± 0.22 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 4.6 ± 3.0 | 7.1 ± 4.9 | 2.57 ± 0.38 | 0.673 ± 0.039 | 100.0 | 65.0 | 5.30 ± 0.16 | 0.98 ± 0.04 | 0.15 ± 0.16 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 3.1 ± 1.6 | 5.9 ± 2.6 | 1.52 ± 0.15 | 0.679 ± 0.039 | 100.0 | 100.0 | 5.74 ± 0.16 | 0.93 ± 0.04 | 0.10 ± 0.13 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 4.18 | 4.97 | 0.06 | 0.38 | 0.14 | 9.71 | 3.69 | 53.66 | 28.28 | 0.26 | 2.23 |
| Audio thật (mốc) | News | 5.27 | 5.48 | 0.02 | 0.11 | 0.04 | 7.24 | 2.76 | 53.82 | 31.38 | 0.27 | 2.53 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 4.16 | 4.91 | 0.05 | 0.39 | 0.13 | 10.25 | 3.88 | 59.72 | 29.05 | 0.26 | 2.43 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 5.27 | 5.42 | 0.02 | 0.09 | 0.03 | 6.75 | 2.59 | 56.17 | 29.75 | 0.27 | 2.73 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.20 | 5.91 | 0.14 | 0.48 | 0.27 | 9.56 | 3.66 | 54.45 | 24.37 | 0.20 | 2.10 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.32 | 5.87 | 0.05 | 0.19 | 0.09 | 7.28 | 2.81 | 59.55 | 24.38 | 0.21 | 2.10 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.87 | 5.58 | 0.13 | 0.54 | 0.28 | 9.58 | 3.68 | 55.48 | 29.82 | 0.30 | 2.00 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.04 | 5.69 | 0.06 | 0.23 | 0.10 | 7.41 | 2.82 | 59.01 | 26.88 | 0.27 | 2.21 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.34 | 5.14 | 0.09 | 0.32 | 0.15 | 9.79 | 3.68 | 55.54 | 24.03 | 0.20 | 2.27 |
| p3_v2_step004999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.49 | 5.83 | 0.04 | 0.11 | 0.05 | 7.34 | 2.81 | 58.89 | 24.53 | 0.21 | 2.12 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.06 | 4.83 | 0.09 | 0.33 | 0.15 | 9.85 | 3.72 | 55.50 | 29.91 | 0.30 | 2.16 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.51 | 5.76 | 0.03 | 0.11 | 0.04 | 7.08 | 2.73 | 58.38 | 24.99 | 0.23 | 2.30 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.42 | 5.72 | 0.11 | 0.40 | 0.21 | 9.42 | 3.59 | 54.16 | 25.00 | 0.20 | 2.16 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.54 | 5.84 | 0.03 | 0.12 | 0.05 | 7.40 | 2.84 | 61.56 | 24.78 | 0.22 | 2.08 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.17 | 4.79 | 0.07 | 0.29 | 0.12 | 9.46 | 3.58 | 54.34 | 30.75 | 0.30 | 2.07 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.48 | 5.56 | 0.01 | 0.05 | 0.01 | 7.33 | 2.80 | 59.71 | 25.99 | 0.24 | 2.14 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.29 | 4.77 | 0.05 | 0.27 | 0.10 | 9.47 | 3.63 | 54.97 | 24.59 | 0.20 | 2.19 |
| p3_v2_step014999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.39 | 5.59 | 0.03 | 0.10 | 0.04 | 7.53 | 2.89 | 60.36 | 25.13 | 0.21 | 2.07 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.10 | 4.47 | 0.04 | 0.27 | 0.08 | 9.38 | 3.62 | 54.01 | 28.77 | 0.29 | 2.28 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.46 | 5.51 | 0.01 | 0.04 | 0.01 | 7.62 | 2.89 | 59.60 | 24.66 | 0.21 | 2.22 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.45 | 5.34 | 0.09 | 0.30 | 0.15 | 10.11 | 3.82 | 55.32 | 25.49 | 0.21 | 2.17 |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.55 | 5.73 | 0.02 | 0.08 | 0.03 | 7.35 | 2.81 | 60.34 | 26.25 | 0.23 | 2.11 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.25 | 4.65 | 0.05 | 0.21 | 0.08 | 10.06 | 3.84 | 56.55 | 29.45 | 0.29 | 2.21 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.52 | 5.57 | 0.01 | 0.03 | 0.01 | 7.29 | 2.77 | 59.67 | 27.13 | 0.25 | 2.40 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

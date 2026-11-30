# Chỉ số đánh giá theo đề cương — `/content/drive/MyDrive/colab_de_cuong/ket_qua/giai_doan_a/val_ngan`

- Ngày: 2026-11-25 06:06 · thiết bị: Tesla T4
- Tập đo: 100 câu thật, 5 giọng (anh_khoi 20, hong_nhung 20, manh_tuan 20, news_01 20, news_02 20), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 800 / 800 file; âm tiết có F0-RMSE: 8548 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 100 | 4.1 ± 1.2 | 8.9 ± 2.3 | 0 (mốc) | 1 (mốc) | 100.0 | 2.66 ± 0.10 | 78.0 | 4.61 ± 0.18 | 1 (mốc) | 0.60 ± 0.14 | 0.56 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 100 | 7.5 ± 1.8 | 15.2 ± 3.7 | 1.42 ± 0.16 | 0.772 ± 0.013 | 99.0 | 1.82 ± 0.07 | 78.0 | 4.60 ± 0.17 | 1.00 ± 0.00 | 0.54 ± 0.14 | 0.59 | 0.90 | — |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.6 ± 1.6 | 8.5 ± 2.3 | 2.21 ± 0.15 | 0.706 ± 0.018 | 100.0 | 2.63 ± 0.09 | 77.0 | 4.64 ± 0.14 | 0.99 ± 0.02 | 1.15 ± 0.15 | 0.45 | 1.92 | 0.072 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.0 ± 1.8 | 10.0 ± 2.9 | 2.31 ± 0.15 | 0.705 ± 0.019 | 100.0 | 2.54 ± 0.08 | 79.0 | 4.35 ± 0.15 | 1.07 ± 0.03 | 1.18 ± 0.17 | 0.52 | 1.97 | 0.083 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 6.9 ± 2.0 | 14.1 ± 3.7 | 2.33 ± 0.15 | 0.700 ± 0.019 | 100.0 | 2.59 ± 0.08 | 74.0 | 4.71 ± 0.14 | 0.98 ± 0.03 | 0.89 ± 0.14 | 0.48 | 1.48 | 0.074 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 6.8 ± 2.2 | 13.2 ± 3.5 | 2.35 ± 0.14 | 0.692 ± 0.020 | 100.0 | 2.50 ± 0.08 | 76.0 | 4.38 ± 0.15 | 1.06 ± 0.03 | 0.86 ± 0.16 | 0.54 | 1.43 | 0.079 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 6.3 ± 1.8 | 12.7 ± 3.1 | 2.33 ± 0.15 | 0.699 ± 0.019 | 100.0 | 2.57 ± 0.08 | 75.0 | 4.69 ± 0.15 | 0.99 ± 0.03 | 0.89 ± 0.16 | 0.49 | 1.48 | 0.071 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 7.2 ± 2.6 | 14.5 ± 4.3 | 2.35 ± 0.15 | 0.692 ± 0.020 | 100.0 | 2.49 ± 0.08 | 76.0 | 4.36 ± 0.15 | 1.07 ± 0.03 | 0.87 ± 0.16 | 0.55 | 1.45 | 0.085 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 60 | 5.3 ± 1.7 | 12.2 ± 3.4 | — | — | 78.3 | 4.18 ± 0.21 | — | 0.72 ± 0.20 | 0.67 |
| Audio thật (mốc) | News | 40 | 2.3 ± 1.4 | 4.0 ± 2.1 | — | — | 77.5 | 5.27 ± 0.17 | — | 0.42 ± 0.18 | 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 60 | 10.8 ± 2.6 | 22.1 ± 5.4 | 1.77 ± 0.23 | 0.788 ± 0.019 | 71.7 | 4.16 ± 0.20 | 1.00 ± 0.00 | 0.67 ± 0.20 | 0.69 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 40 | 2.7 ± 1.4 | 4.7 ± 2.0 | 0.91 ± 0.08 | 0.748 ± 0.016 | 87.5 | 5.26 ± 0.17 | 1.00 ± 0.00 | 0.35 ± 0.18 | 0.29 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.9 ± 2.6 | 10.9 ± 3.5 | 2.37 ± 0.16 | 0.714 ± 0.024 | 71.7 | 4.20 ± 0.14 | 0.99 ± 0.04 | 1.43 ± 0.17 | 0.50 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.5 ± 1.1 | 4.9 ± 2.0 | 1.98 ± 0.26 | 0.693 ± 0.028 | 85.0 | 5.32 ± 0.09 | 0.99 ± 0.03 | 0.72 ± 0.20 | 0.30 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.4 ± 2.9 | 12.6 ± 4.4 | 2.55 ± 0.18 | 0.714 ± 0.024 | 75.0 | 3.87 ± 0.15 | 1.08 ± 0.04 | 1.42 ± 0.21 | 0.59 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.9 ± 1.4 | 6.0 ± 2.7 | 1.95 ± 0.23 | 0.691 ± 0.031 | 85.0 | 5.06 ± 0.14 | 1.05 ± 0.03 | 0.82 ± 0.23 | 0.34 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 8.7 ± 3.1 | 18.1 ± 5.7 | 2.52 ± 0.18 | 0.714 ± 0.025 | 65.0 | 4.31 ± 0.16 | 0.97 ± 0.04 | 1.08 ± 0.20 | 0.53 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 4.2 ± 1.7 | 8.0 ± 3.1 | 2.04 ± 0.25 | 0.679 ± 0.030 | 87.5 | 5.32 ± 0.13 | 0.99 ± 0.03 | 0.60 ± 0.17 | 0.34 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 7.5 ± 2.8 | 14.8 ± 4.5 | 2.56 ± 0.19 | 0.704 ± 0.025 | 73.3 | 3.94 ± 0.15 | 1.06 ± 0.04 | 1.02 ± 0.21 | 0.60 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 5.7 ± 3.3 | 10.8 ± 5.7 | 2.04 ± 0.19 | 0.674 ± 0.032 | 80.0 | 5.03 ± 0.15 | 1.05 ± 0.04 | 0.62 ± 0.23 | 0.39 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 8.2 ± 2.7 | 16.8 ± 4.7 | 2.53 ± 0.17 | 0.712 ± 0.025 | 66.7 | 4.27 ± 0.17 | 0.99 ± 0.04 | 1.10 ± 0.22 | 0.54 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 3.4 ± 1.3 | 6.6 ± 2.2 | 2.03 ± 0.25 | 0.679 ± 0.031 | 87.5 | 5.33 ± 0.13 | 0.99 ± 0.03 | 0.57 ± 0.18 | 0.35 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 8.1 ± 3.8 | 16.7 ± 6.1 | 2.57 ± 0.19 | 0.706 ± 0.025 | 73.3 | 3.92 ± 0.15 | 1.08 ± 0.05 | 1.05 ± 0.22 | 0.61 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 5.9 ± 3.3 | 11.2 ± 5.7 | 2.03 ± 0.19 | 0.671 ± 0.031 | 80.0 | 5.03 ± 0.15 | 1.05 ± 0.04 | 0.60 ± 0.22 | 0.38 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.50 (n 182) | 1.36 (n 131) | 2.39 (n 148) | 1.67 (n 52) | 2.15 (n 43) | 1.66 (n 60) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.69 (n 158) | 0.73 (n 94) | 0.95 (n 149) | 1.07 (n 61) | 0.99 (n 17) | 1.16 (n 120) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.12 (n 340) | 1.10 (n 225) | 1.67 (n 297) | 1.35 (n 113) | 1.82 (n 60) | 1.33 (n 180) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.26 (n 185) | 1.92 (n 141) | 2.78 (n 147) | 2.33 (n 55) | 2.56 (n 43) | 2.23 (n 66) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.68 (n 157) | 1.79 (n 92) | 1.89 (n 150) | 2.10 (n 59) | 2.31 (n 17) | 2.10 (n 118) |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 1.99 (n 342) | 1.87 (n 233) | 2.33 (n 297) | 2.21 (n 114) | 2.49 (n 60) | 2.15 (n 184) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.37 (n 185) | 2.06 (n 136) | 3.07 (n 149) | 2.38 (n 55) | 2.90 (n 42) | 2.33 (n 66) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.78 (n 157) | 1.68 (n 93) | 1.83 (n 146) | 2.01 (n 55) | 2.24 (n 15) | 2.06 (n 118) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.10 (n 342) | 1.91 (n 229) | 2.46 (n 295) | 2.19 (n 110) | 2.72 (n 57) | 2.16 (n 184) |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.34 (n 185) | 2.09 (n 140) | 2.91 (n 148) | 2.46 (n 55) | 2.84 (n 43) | 2.36 (n 66) |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.77 (n 157) | 1.76 (n 93) | 1.94 (n 149) | 2.29 (n 58) | 2.20 (n 17) | 2.16 (n 116) |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 342) | 1.96 (n 233) | 2.42 (n 297) | 2.38 (n 113) | 2.66 (n 60) | 2.23 (n 182) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.28 (n 185) | 2.06 (n 137) | 3.10 (n 147) | 2.52 (n 52) | 2.75 (n 42) | 2.43 (n 65) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.76 (n 158) | 1.76 (n 93) | 1.95 (n 149) | 2.17 (n 58) | 2.38 (n 17) | 2.22 (n 116) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 343) | 1.93 (n 230) | 2.52 (n 296) | 2.34 (n 110) | 2.64 (n 59) | 2.29 (n 181) |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.35 (n 184) | 2.11 (n 141) | 2.97 (n 147) | 2.48 (n 54) | 2.69 (n 42) | 2.40 (n 65) |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.78 (n 157) | 1.75 (n 92) | 1.89 (n 149) | 2.24 (n 58) | 2.31 (n 17) | 2.10 (n 117) |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.09 (n 341) | 1.97 (n 233) | 2.43 (n 296) | 2.35 (n 112) | 2.58 (n 59) | 2.21 (n 182) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.30 (n 184) | 2.10 (n 138) | 3.01 (n 145) | 2.47 (n 52) | 2.86 (n 42) | 2.38 (n 66) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.75 (n 158) | 1.77 (n 93) | 1.88 (n 149) | 2.19 (n 58) | 2.29 (n 17) | 2.21 (n 115) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.05 (n 342) | 1.97 (n 231) | 2.44 (n 294) | 2.32 (n 110) | 2.70 (n 59) | 2.27 (n 181) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 20 | 5.3 ± 3.3 | 13.3 ± 7.4 | — | — | 100.0 | 90.0 | 4.08 ± 0.30 | — | 0.85 ± 0.38 |
| Audio thật (mốc) | hong_nhung | Audiobook | 20 | 4.9 ± 2.6 | 9.6 ± 4.4 | — | — | 100.0 | 60.0 | 4.41 ± 0.38 | — | 0.45 ± 0.30 |
| Audio thật (mốc) | manh_tuan | Audiobook | 20 | 5.7 ± 3.1 | 13.8 ± 5.7 | — | — | 100.0 | 85.0 | 4.03 ± 0.39 | — | 0.85 ± 0.36 |
| Audio thật (mốc) | news_01 | News | 20 | 2.5 ± 2.4 | 3.7 ± 2.9 | — | — | 100.0 | 65.0 | 5.21 ± 0.26 | — | 0.40 ± 0.30 |
| Audio thật (mốc) | news_02 | News | 20 | 2.2 ± 1.4 | 4.3 ± 3.2 | — | — | 100.0 | 90.0 | 5.33 ± 0.22 | — | 0.45 ± 0.22 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | anh_khoi | Audiobook | 20 | 10.5 ± 4.9 | 21.8 ± 10.1 | 1.91 ± 0.29 | 0.831 ± 0.018 | 100.0 | 95.0 | 4.07 ± 0.29 | 1.00 ± 0.01 | 0.75 ± 0.37 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | hong_nhung | Audiobook | 20 | 10.1 ± 3.5 | 19.2 ± 6.2 | 0.94 ± 0.12 | 0.746 ± 0.029 | 100.0 | 35.0 | 4.40 ± 0.36 | 1.00 ± 0.01 | 0.45 ± 0.30 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | manh_tuan | Audiobook | 20 | 11.8 ± 5.2 | 25.5 ± 11.2 | 2.45 ± 0.37 | 0.787 ± 0.036 | 95.0 | 85.0 | 4.02 ± 0.39 | 1.00 ± 0.00 | 0.80 ± 0.34 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_01 | News | 20 | 3.4 ± 2.5 | 5.3 ± 3.4 | 1.05 ± 0.09 | 0.756 ± 0.025 | 100.0 | 80.0 | 5.20 ± 0.26 | 1.00 ± 0.00 | 0.35 ± 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_02 | News | 20 | 1.9 ± 1.2 | 4.2 ± 2.1 | 0.77 ± 0.10 | 0.739 ± 0.021 | 100.0 | 95.0 | 5.33 ± 0.22 | 1.00 ± 0.00 | 0.35 ± 0.21 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 7.7 ± 4.0 | 14.1 ± 5.9 | 1.98 ± 0.22 | 0.773 ± 0.025 | 100.0 | 95.0 | 4.08 ± 0.16 | 1.00 ± 0.06 | 1.65 ± 0.29 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 3.8 ± 1.9 | 8.9 ± 4.0 | 2.19 ± 0.16 | 0.716 ± 0.031 | 100.0 | 35.0 | 4.52 ± 0.19 | 0.97 ± 0.06 | 1.30 ± 0.25 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 6.3 ± 6.4 | 9.6 ± 7.6 | 2.95 ± 0.24 | 0.655 ± 0.049 | 100.0 | 85.0 | 3.99 ± 0.29 | 1.01 ± 0.06 | 1.35 ± 0.33 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 2.1 ± 1.4 | 3.3 ± 2.1 | 2.48 ± 0.39 | 0.698 ± 0.039 | 100.0 | 70.0 | 5.33 ± 0.14 | 0.98 ± 0.04 | 1.15 ± 0.16 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 3.0 ± 1.7 | 6.4 ± 3.4 | 1.48 ± 0.16 | 0.688 ± 0.042 | 100.0 | 100.0 | 5.31 ± 0.12 | 1.01 ± 0.04 | 0.30 ± 0.25 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 7.9 ± 4.1 | 15.3 ± 7.5 | 2.22 ± 0.26 | 0.775 ± 0.026 | 100.0 | 95.0 | 3.72 ± 0.11 | 1.10 ± 0.07 | 1.75 ± 0.34 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 4.3 ± 2.2 | 10.7 ± 4.7 | 2.28 ± 0.19 | 0.698 ± 0.037 | 100.0 | 40.0 | 4.23 ± 0.26 | 1.04 ± 0.06 | 1.35 ± 0.26 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 7.0 ± 7.4 | 11.7 ± 9.9 | 3.15 ± 0.29 | 0.669 ± 0.045 | 100.0 | 90.0 | 3.67 ± 0.31 | 1.11 ± 0.08 | 1.15 ± 0.46 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.3 ± 2.4 | 6.2 ± 4.3 | 2.39 ± 0.37 | 0.688 ± 0.047 | 100.0 | 70.0 | 4.98 ± 0.22 | 1.05 ± 0.04 | 1.20 ± 0.23 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.6 ± 1.4 | 5.9 ± 3.4 | 1.50 ± 0.08 | 0.694 ± 0.042 | 100.0 | 100.0 | 5.13 ± 0.16 | 1.04 ± 0.05 | 0.45 ± 0.33 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 5.8 ± 3.1 | 11.7 ± 5.2 | 2.13 ± 0.20 | 0.778 ± 0.025 | 100.0 | 95.0 | 4.20 ± 0.18 | 0.97 ± 0.06 | 1.35 ± 0.29 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 8.3 ± 4.5 | 19.1 ± 8.9 | 2.25 ± 0.16 | 0.711 ± 0.028 | 100.0 | 20.0 | 4.55 ± 0.24 | 0.97 ± 0.07 | 0.90 ± 0.37 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 12.1 ± 7.6 | 23.4 ± 13.3 | 3.18 ± 0.33 | 0.652 ± 0.052 | 100.0 | 80.0 | 4.17 ± 0.35 | 0.98 ± 0.07 | 1.00 ± 0.35 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 4.0 ± 2.0 | 6.7 ± 3.1 | 2.52 ± 0.38 | 0.687 ± 0.044 | 100.0 | 75.0 | 5.30 ± 0.18 | 0.98 ± 0.04 | 0.90 ± 0.20 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 4.3 ± 2.7 | 9.3 ± 5.3 | 1.56 ± 0.13 | 0.672 ± 0.042 | 100.0 | 100.0 | 5.35 ± 0.18 | 1.00 ± 0.05 | 0.30 ± 0.21 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.2 ± 4.1 | 11.7 ± 6.4 | 2.29 ± 0.28 | 0.764 ± 0.028 | 100.0 | 100.0 | 3.79 ± 0.11 | 1.07 ± 0.07 | 1.35 ± 0.36 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 8.4 ± 3.6 | 16.8 ± 6.8 | 2.22 ± 0.20 | 0.698 ± 0.033 | 100.0 | 30.0 | 4.23 ± 0.23 | 1.04 ± 0.07 | 0.95 ± 0.36 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 7.9 ± 6.7 | 16.1 ± 10.0 | 3.18 ± 0.30 | 0.651 ± 0.053 | 100.0 | 90.0 | 3.80 ± 0.33 | 1.07 ± 0.08 | 0.75 ± 0.31 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 4.2 ± 2.1 | 8.1 ± 4.5 | 2.39 ± 0.30 | 0.677 ± 0.041 | 100.0 | 65.0 | 4.98 ± 0.19 | 1.05 ± 0.05 | 0.90 ± 0.35 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 7.3 ± 6.2 | 13.6 ± 10.5 | 1.68 ± 0.11 | 0.671 ± 0.050 | 100.0 | 95.0 | 5.08 ± 0.22 | 1.06 ± 0.06 | 0.35 ± 0.26 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 6.5 ± 3.1 | 13.0 ± 5.0 | 2.16 ± 0.20 | 0.772 ± 0.026 | 100.0 | 95.0 | 4.20 ± 0.17 | 0.97 ± 0.06 | 1.35 ± 0.38 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 7.7 ± 4.6 | 17.5 ± 9.1 | 2.24 ± 0.15 | 0.712 ± 0.028 | 100.0 | 20.0 | 4.54 ± 0.24 | 0.97 ± 0.08 | 0.95 ± 0.41 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 10.4 ± 6.0 | 19.9 ± 9.7 | 3.20 ± 0.28 | 0.651 ± 0.053 | 100.0 | 85.0 | 4.07 ± 0.38 | 1.01 ± 0.09 | 1.00 ± 0.32 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 3.9 ± 1.8 | 6.7 ± 3.0 | 2.50 ± 0.38 | 0.687 ± 0.044 | 100.0 | 75.0 | 5.29 ± 0.19 | 0.98 ± 0.04 | 0.90 ± 0.24 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 2.9 ± 1.7 | 6.6 ± 3.2 | 1.55 ± 0.12 | 0.671 ± 0.044 | 100.0 | 100.0 | 5.36 ± 0.18 | 1.00 ± 0.05 | 0.25 ± 0.19 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 20 | 5.8 ± 4.0 | 12.8 ± 6.3 | 2.29 ± 0.28 | 0.769 ± 0.027 | 100.0 | 100.0 | 3.80 ± 0.11 | 1.07 ± 0.07 | 1.40 ± 0.44 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 20 | 8.4 ± 3.6 | 17.0 ± 6.8 | 2.20 ± 0.19 | 0.697 ± 0.032 | 100.0 | 30.0 | 4.22 ± 0.24 | 1.05 ± 0.07 | 0.95 ± 0.36 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 20 | 10.1 ± 10.2 | 20.2 ± 15.8 | 3.23 ± 0.32 | 0.651 ± 0.054 | 100.0 | 90.0 | 3.73 ± 0.35 | 1.11 ± 0.10 | 0.80 ± 0.30 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 20 | 4.2 ± 2.1 | 8.1 ± 4.5 | 2.38 ± 0.30 | 0.675 ± 0.040 | 100.0 | 65.0 | 4.97 ± 0.19 | 1.05 ± 0.05 | 0.90 ± 0.35 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 20 | 7.7 ± 6.2 | 14.3 ± 10.4 | 1.67 ± 0.11 | 0.668 ± 0.048 | 100.0 | 95.0 | 5.09 ± 0.22 | 1.05 ± 0.06 | 0.30 ± 0.21 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 4.18 | 4.97 | 0.06 | 0.38 | 0.14 | 9.71 | 3.69 | 53.66 | 28.27 | 0.26 | 2.23 |
| Audio thật (mốc) | News | 5.27 | 5.48 | 0.02 | 0.11 | 0.04 | 7.24 | 2.76 | 53.82 | 31.38 | 0.27 | 2.53 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 4.16 | 4.91 | 0.05 | 0.39 | 0.13 | 10.25 | 3.88 | 59.89 | 29.01 | 0.26 | 2.43 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 5.26 | 5.41 | 0.02 | 0.09 | 0.03 | 6.76 | 2.59 | 56.17 | 29.72 | 0.27 | 2.73 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.20 | 5.94 | 0.14 | 0.50 | 0.28 | 9.51 | 3.66 | 54.09 | 24.56 | 0.20 | 2.10 |
| ct_abc_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.32 | 5.87 | 0.05 | 0.19 | 0.09 | 7.26 | 2.81 | 59.58 | 24.19 | 0.21 | 2.08 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.87 | 5.59 | 0.13 | 0.54 | 0.28 | 9.60 | 3.68 | 55.24 | 29.97 | 0.30 | 1.99 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.06 | 5.72 | 0.06 | 0.23 | 0.10 | 7.42 | 2.82 | 59.28 | 26.68 | 0.27 | 2.19 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.31 | 5.78 | 0.10 | 0.38 | 0.21 | 9.31 | 3.55 | 53.72 | 28.48 | 0.24 | 2.21 |
| ct_abc_step019999_round_t0.3_k2_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.32 | 5.86 | 0.04 | 0.19 | 0.08 | 7.04 | 2.74 | 57.96 | 28.40 | 0.25 | 2.26 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.94 | 5.11 | 0.09 | 0.41 | 0.19 | 9.34 | 3.58 | 53.71 | 34.60 | 0.34 | 2.22 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.03 | 5.47 | 0.04 | 0.18 | 0.07 | 7.40 | 2.82 | 59.44 | 31.07 | 0.30 | 2.54 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.27 | 5.73 | 0.10 | 0.39 | 0.21 | 9.37 | 3.55 | 53.08 | 28.95 | 0.25 | 2.20 |
| ct_abc_step019999_round_t0.3_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.33 | 5.86 | 0.04 | 0.18 | 0.08 | 7.04 | 2.73 | 57.88 | 28.53 | 0.25 | 2.27 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.92 | 5.12 | 0.09 | 0.42 | 0.20 | 9.24 | 3.55 | 53.79 | 34.05 | 0.33 | 2.21 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.03 | 5.45 | 0.04 | 0.18 | 0.07 | 7.39 | 2.82 | 59.32 | 31.04 | 0.30 | 2.55 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

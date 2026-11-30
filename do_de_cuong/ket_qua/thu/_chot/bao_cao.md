# Chỉ số đánh giá theo đề cương — `/content/drive/MyDrive/colab_de_cuong/ket_qua/thu`

- Ngày: 2026-11-18 12:07 · thiết bị: Tesla T4
- Tập đo: 10 câu thật, 5 giọng (anh_khoi 2, hong_nhung 2, manh_tuan 2, news_01 2, news_02 2), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 180 / 180 file; âm tiết có F0-RMSE: 8365 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 10 | 2.5 ± 1.6 | 6.2 ± 3.9 | 0 (mốc) | 1 (mốc) | 100.0 | 2.31 ± 0.29 | 100.0 | 3.95 ± 0.36 | 1 (mốc) | 5.30 ± 0.72 | 0.51 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 10 | 2.8 ± 1.8 | 7.0 ± 4.4 | 0.76 ± 0.18 | 0.976 ± 0.004 | 100.0 | 2.12 ± 0.17 | 100.0 | 3.95 ± 0.36 | 1.00 ± 0.00 | 5.40 ± 0.84 | 0.50 | 1.02 | — |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | 10 | 3.2 ± 2.1 | 8.2 ± 5.0 | 0.78 ± 0.15 | 0.905 ± 0.014 | 100.0 | 2.21 ± 0.15 | 90.0 | 3.95 ± 0.36 | 1.00 ± 0.00 | 5.40 ± 0.84 | 0.51 | 1.02 | — |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | 10 | 3.0 ± 1.8 | 6.9 ± 3.9 | 1.80 ± 0.16 | 0.810 ± 0.024 | 100.0 | 2.16 ± 0.12 | 90.0 | 4.22 ± 0.36 | 0.94 ± 0.04 | 4.00 ± 1.01 | 0.49 | 0.75 | 0.030 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | 10 | 2.3 ± 1.3 | 5.5 ± 3.1 | 1.79 ± 0.16 | 0.797 ± 0.029 | 100.0 | 2.29 ± 0.08 | 100.0 | 4.13 ± 0.41 | 0.96 ± 0.04 | 4.40 ± 0.73 | 0.52 | 0.83 | 0.038 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | 10 | 2.7 ± 1.5 | 6.1 ± 3.1 | 1.79 ± 0.24 | 0.789 ± 0.025 | 100.0 | 2.17 ± 0.09 | 90.0 | 4.20 ± 0.45 | 0.95 ± 0.05 | 3.80 ± 0.82 | 0.52 | 0.72 | 0.026 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 10 | 2.7 ± 1.7 | 7.2 ± 4.8 | 1.79 ± 0.18 | 0.781 ± 0.043 | 100.0 | 2.17 ± 0.07 | 80.0 | 4.21 ± 0.31 | 0.94 ± 0.05 | 4.10 ± 0.46 | 0.49 | 0.77 | 0.031 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | 10 | 5.2 ± 3.6 | 10.9 ± 6.8 | 1.81 ± 0.21 | 0.806 ± 0.029 | 100.0 | 2.23 ± 0.09 | 90.0 | 4.27 ± 0.44 | 0.93 ± 0.04 | 4.40 ± 0.73 | 0.49 | 0.83 | 0.040 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | 10 | 3.4 ± 1.9 | 7.6 ± 4.4 | 1.78 ± 0.20 | 0.769 ± 0.046 | 100.0 | 2.16 ± 0.13 | 90.0 | 4.08 ± 0.44 | 0.98 ± 0.05 | 3.90 ± 0.80 | 0.54 | 0.74 | 0.030 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | 10 | 2.9 ± 1.7 | 7.6 ± 4.7 | 1.71 ± 0.19 | 0.783 ± 0.031 | 100.0 | 2.24 ± 0.10 | 50.0 | 5.16 ± 0.42 | 0.77 ± 0.04 | 3.70 ± 0.93 | 0.31 | 0.70 | 0.032 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | 10 | 2.1 ± 1.4 | 5.8 ± 4.2 | 1.67 ± 0.18 | 0.793 ± 0.030 | 100.0 | 2.27 ± 0.12 | 60.0 | 4.76 ± 0.42 | 0.83 ± 0.03 | 3.90 ± 0.94 | 0.42 | 0.74 | 0.030 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | 10 | 3.1 ± 1.6 | 7.8 ± 4.1 | 1.74 ± 0.20 | 0.766 ± 0.035 | 100.0 | 2.09 ± 0.17 | 40.0 | 5.53 ± 0.41 | 0.72 ± 0.05 | 2.60 ± 1.10 | 0.27 | 0.49 | 0.034 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 10 | 3.3 ± 1.9 | 7.6 ± 4.4 | 1.79 ± 0.21 | 0.796 ± 0.032 | 100.0 | 2.26 ± 0.09 | 80.0 | 4.14 ± 0.39 | 0.96 ± 0.04 | 4.00 ± 0.65 | 0.55 | 0.75 | 0.030 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | 10 | 4.1 ± 3.0 | 9.1 ± 6.0 | 1.72 ± 0.16 | 0.801 ± 0.029 | 100.0 | 2.24 ± 0.06 | 80.0 | 4.28 ± 0.42 | 0.93 ± 0.04 | 4.50 ± 0.73 | 0.45 | 0.85 | 0.034 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | 10 | 2.6 ± 1.5 | 6.1 ± 3.2 | 1.76 ± 0.17 | 0.784 ± 0.038 | 100.0 | 2.16 ± 0.13 | 80.0 | 4.21 ± 0.44 | 0.95 ± 0.07 | 4.50 ± 0.94 | 0.50 | 0.85 | 0.029 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | 10 | 3.0 ± 2.1 | 7.7 ± 4.9 | 1.89 ± 0.30 | 0.748 ± 0.037 | 100.0 | 2.15 ± 0.04 | 100.0 | 4.06 ± 0.39 | 0.97 ± 0.03 | 4.70 ± 0.93 | 0.56 | 0.89 | 0.028 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | 10 | 3.1 ± 2.0 | 7.3 ± 4.3 | 1.82 ± 0.20 | 0.794 ± 0.025 | 100.0 | 2.36 ± 0.10 | 90.0 | 4.21 ± 0.43 | 0.94 ± 0.06 | 3.70 ± 0.97 | 0.51 | 0.70 | 0.033 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | 10 | 2.2 ± 1.3 | 5.7 ± 3.1 | 1.82 ± 0.18 | 0.798 ± 0.028 | 100.0 | 2.21 ± 0.08 | 90.0 | 4.23 ± 0.39 | 0.94 ± 0.04 | 4.10 ± 0.94 | 0.45 | 0.77 | 0.028 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 6 | 3.4 ± 2.4 | 8.8 ± 5.7 | — | — | 100.0 | 3.50 ± 0.10 | — | 5.33 ± 1.20 | 0.63 |
| Audio thật (mốc) | News | 4 | 1.2 ± 1.0 | 2.4 ± 1.0 | — | — | 100.0 | 4.62 ± 0.06 | — | 5.25 ± 0.49 | 0.32 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 6 | 3.7 ± 2.7 | 9.8 ± 6.4 | 0.88 ± 0.26 | 0.974 ± 0.005 | 100.0 | 3.51 ± 0.10 | 1.00 ± 0.00 | 5.50 ± 1.41 | 0.62 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 4 | 1.5 ± 1.5 | 2.8 ± 1.6 | 0.58 ± 0.06 | 0.979 ± 0.004 | 100.0 | 4.62 ± 0.06 | 1.00 ± 0.00 | 5.25 ± 0.49 | 0.32 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | Audiobook | 6 | 4.4 ± 3.1 | 11.8 ± 7.0 | 0.89 ± 0.20 | 0.902 ± 0.020 | 83.3 | 3.51 ± 0.10 | 1.00 ± 0.00 | 5.50 ± 1.41 | 0.62 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | News | 4 | 1.5 ± 1.5 | 2.8 ± 1.6 | 0.63 ± 0.08 | 0.910 ± 0.018 | 100.0 | 4.62 ± 0.06 | 1.00 ± 0.00 | 5.25 ± 0.49 | 0.33 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | Audiobook | 6 | 2.9 ± 2.4 | 7.7 ± 5.7 | 1.93 ± 0.15 | 0.832 ± 0.025 | 83.3 | 3.81 ± 0.22 | 0.92 ± 0.06 | 4.67 ± 1.40 | 0.56 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | News | 4 | 3.1 ± 3.0 | 5.7 ± 5.3 | 1.62 ± 0.23 | 0.777 ± 0.020 | 100.0 | 4.84 ± 0.23 | 0.96 ± 0.03 | 3.00 ± 0.80 | 0.33 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.0 ± 1.8 | 7.3 ± 4.4 | 1.89 ± 0.18 | 0.821 ± 0.030 | 100.0 | 3.65 ± 0.19 | 0.97 ± 0.07 | 4.83 ± 0.94 | 0.59 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.3 ± 1.4 | 2.9 ± 2.6 | 1.64 ± 0.24 | 0.760 ± 0.033 | 100.0 | 4.86 ± 0.16 | 0.95 ± 0.02 | 3.75 ± 0.94 | 0.38 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.3 ± 1.9 | 8.0 ± 4.1 | 1.94 ± 0.29 | 0.810 ± 0.028 | 83.3 | 3.69 ± 0.23 | 0.95 ± 0.07 | 4.17 ± 1.06 | 0.60 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.8 ± 2.3 | 3.3 ± 3.4 | 1.56 ± 0.32 | 0.756 ± 0.021 | 100.0 | 4.97 ± 0.37 | 0.93 ± 0.07 | 3.25 ± 1.23 | 0.35 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 6 | 3.5 ± 2.7 | 9.6 ± 7.5 | 1.90 ± 0.23 | 0.803 ± 0.055 | 66.7 | 3.89 ± 0.25 | 0.90 ± 0.06 | 4.00 ± 0.51 | 0.58 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 4 | 1.4 ± 0.7 | 3.6 ± 1.7 | 1.63 ± 0.24 | 0.749 ± 0.061 | 100.0 | 4.67 ± 0.30 | 0.99 ± 0.06 | 4.25 ± 0.94 | 0.37 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | Audiobook | 6 | 6.8 ± 5.7 | 14.1 ± 10.7 | 2.01 ± 0.19 | 0.831 ± 0.009 | 83.3 | 3.73 ± 0.17 | 0.94 ± 0.05 | 5.00 ± 0.72 | 0.56 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | News | 4 | 2.9 ± 1.8 | 6.0 ± 3.3 | 1.51 ± 0.26 | 0.769 ± 0.054 | 100.0 | 5.07 ± 0.15 | 0.91 ± 0.04 | 3.50 ± 0.98 | 0.32 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | Audiobook | 6 | 4.0 ± 2.8 | 9.5 ± 6.7 | 1.93 ± 0.24 | 0.786 ± 0.065 | 83.3 | 3.56 ± 0.27 | 0.99 ± 0.09 | 4.50 ± 0.84 | 0.62 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | News | 4 | 2.4 ± 2.2 | 4.9 ± 3.9 | 1.56 ± 0.24 | 0.743 ± 0.065 | 100.0 | 4.85 ± 0.07 | 0.95 ± 0.01 | 3.00 ± 1.13 | 0.34 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.8 ± 2.4 | 10.5 ± 6.8 | 1.86 ± 0.20 | 0.808 ± 0.037 | 16.7 | 4.71 ± 0.37 | 0.75 ± 0.07 | 4.67 ± 0.83 | 0.33 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | News | 4 | 1.7 ± 2.2 | 3.3 ± 3.4 | 1.49 ± 0.29 | 0.746 ± 0.027 | 100.0 | 5.84 ± 0.17 | 0.79 ± 0.02 | 2.25 ± 0.49 | 0.24 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.1 ± 2.1 | 8.3 ± 6.4 | 1.77 ± 0.21 | 0.823 ± 0.023 | 33.3 | 4.27 ± 0.15 | 0.82 ± 0.05 | 4.67 ± 0.97 | 0.47 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | News | 4 | 0.6 ± 0.2 | 2.0 ± 0.9 | 1.52 ± 0.30 | 0.749 ± 0.033 | 100.0 | 5.51 ± 0.20 | 0.84 ± 0.04 | 2.75 ± 1.23 | 0.29 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | Audiobook | 6 | 3.9 ± 2.5 | 10.4 ± 6.0 | 1.90 ± 0.21 | 0.800 ± 0.036 | 0.0 | 5.12 ± 0.41 | 0.69 ± 0.07 | 3.83 ± 0.60 | 0.27 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | News | 4 | 2.0 ± 0.9 | 4.0 ± 1.6 | 1.50 ± 0.28 | 0.714 ± 0.016 | 100.0 | 6.16 ± 0.16 | 0.75 ± 0.02 | 0.75 ± 0.94 | 0.27 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 6 | 4.3 ± 2.9 | 10.3 ± 6.4 | 1.96 ± 0.23 | 0.823 ± 0.030 | 66.7 | 3.69 ± 0.20 | 0.95 ± 0.06 | 4.00 ± 1.01 | 0.65 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 4 | 1.7 ± 1.5 | 3.7 ± 2.5 | 1.54 ± 0.28 | 0.754 ± 0.046 | 100.0 | 4.83 ± 0.22 | 0.96 ± 0.03 | 4.00 ± 0.80 | 0.40 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | Audiobook | 6 | 6.1 ± 4.3 | 13.6 ± 8.1 | 1.83 ± 0.14 | 0.827 ± 0.024 | 66.7 | 3.78 ± 0.20 | 0.93 ± 0.07 | 4.83 ± 1.06 | 0.54 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | News | 4 | 1.0 ± 1.4 | 2.4 ± 2.9 | 1.54 ± 0.28 | 0.762 ± 0.039 | 100.0 | 5.03 ± 0.12 | 0.92 ± 0.02 | 4.00 ± 0.80 | 0.30 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | Audiobook | 6 | 3.4 ± 2.2 | 8.2 ± 4.4 | 1.89 ± 0.18 | 0.815 ± 0.034 | 66.7 | 3.77 ± 0.43 | 0.94 ± 0.11 | 4.67 ± 1.49 | 0.62 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | News | 4 | 1.4 ± 1.6 | 2.9 ± 2.6 | 1.57 ± 0.23 | 0.737 ± 0.057 | 100.0 | 4.87 ± 0.23 | 0.95 ± 0.04 | 4.25 ± 0.94 | 0.31 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | Audiobook | 6 | 4.3 ± 3.1 | 11.2 ± 6.8 | 2.11 ± 0.39 | 0.743 ± 0.055 | 100.0 | 3.59 ± 0.10 | 0.98 ± 0.04 | 4.83 ± 1.18 | 0.69 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | News | 4 | 1.0 ± 0.8 | 2.4 ± 2.1 | 1.55 ± 0.26 | 0.755 ± 0.052 | 100.0 | 4.76 ± 0.20 | 0.97 ± 0.04 | 4.50 ± 1.70 | 0.35 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 6 | 4.2 ± 2.9 | 9.7 ± 6.3 | 1.96 ± 0.23 | 0.804 ± 0.036 | 83.3 | 3.73 ± 0.30 | 0.95 ± 0.10 | 4.50 ± 1.10 | 0.55 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | News | 4 | 1.5 ± 1.7 | 3.6 ± 3.1 | 1.60 ± 0.25 | 0.779 ± 0.031 | 100.0 | 4.93 ± 0.19 | 0.94 ± 0.03 | 2.50 ± 0.98 | 0.40 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | Audiobook | 6 | 2.6 ± 2.0 | 6.9 ± 4.9 | 1.93 ± 0.21 | 0.817 ± 0.033 | 83.3 | 3.78 ± 0.21 | 0.93 ± 0.07 | 4.83 ± 0.94 | 0.50 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | News | 4 | 1.6 ± 1.2 | 4.0 ± 2.2 | 1.64 ± 0.27 | 0.770 ± 0.037 | 100.0 | 4.91 ± 0.12 | 0.94 ± 0.03 | 3.00 ± 1.39 | 0.34 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 0.60 (n 63) | 0.91 (n 55) | 0.82 (n 51) | 1.25 (n 22) | 1.37 (n 22) | 0.90 (n 28) |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 0.42 (n 65) | 0.53 (n 48) | 0.53 (n 53) | 0.67 (n 28) | 0.71 (n 8) | 0.80 (n 50) |
| Mel thật → HiFi-GAN (mốc vocoder) | (tất cả) | 0.51 (n 128) | 0.73 (n 103) | 0.68 (n 104) | 0.93 (n 50) | 1.19 (n 30) | 0.83 (n 78) |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | Audiobook | 0.63 (n 63) | 0.93 (n 55) | 0.78 (n 51) | 1.26 (n 21) | 1.25 (n 22) | 0.99 (n 28) |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | News | 0.42 (n 65) | 0.59 (n 48) | 0.56 (n 53) | 0.78 (n 28) | 0.71 (n 8) | 0.90 (n 49) |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | (tất cả) | 0.52 (n 128) | 0.77 (n 103) | 0.67 (n 104) | 0.99 (n 49) | 1.11 (n 30) | 0.93 (n 77) |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | Audiobook | 1.69 (n 63) | 1.80 (n 54) | 2.21 (n 51) | 2.03 (n 22) | 2.44 (n 23) | 1.90 (n 29) |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | News | 1.57 (n 65) | 1.34 (n 47) | 1.62 (n 51) | 1.68 (n 28) | 2.36 (n 7) | 1.77 (n 49) |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | (tất cả) | 1.63 (n 128) | 1.59 (n 101) | 1.91 (n 102) | 1.83 (n 50) | 2.42 (n 30) | 1.82 (n 78) |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.58 (n 63) | 1.68 (n 55) | 2.16 (n 50) | 1.65 (n 22) | 3.07 (n 23) | 1.81 (n 30) |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | News | 1.44 (n 65) | 1.31 (n 48) | 1.72 (n 53) | 1.71 (n 28) | 2.11 (n 7) | 1.98 (n 50) |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.51 (n 128) | 1.51 (n 103) | 1.93 (n 103) | 1.68 (n 50) | 2.85 (n 30) | 1.91 (n 80) |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.55 (n 63) | 1.82 (n 55) | 2.10 (n 53) | 1.88 (n 22) | 3.20 (n 21) | 1.95 (n 30) |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | News | 1.32 (n 65) | 1.28 (n 48) | 1.49 (n 53) | 1.67 (n 28) | 2.54 (n 8) | 1.93 (n 49) |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.43 (n 128) | 1.57 (n 103) | 1.79 (n 106) | 1.76 (n 50) | 3.02 (n 29) | 1.93 (n 79) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 1.56 (n 63) | 1.71 (n 55) | 1.96 (n 52) | 1.82 (n 21) | 3.31 (n 23) | 1.92 (n 29) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 1.45 (n 65) | 1.51 (n 48) | 1.63 (n 51) | 1.70 (n 28) | 2.19 (n 7) | 1.82 (n 49) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | (tất cả) | 1.50 (n 128) | 1.62 (n 103) | 1.80 (n 103) | 1.75 (n 49) | 3.05 (n 30) | 1.86 (n 78) |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | Audiobook | 1.73 (n 63) | 1.76 (n 55) | 2.19 (n 50) | 1.99 (n 22) | 3.25 (n 21) | 1.91 (n 30) |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | News | 1.40 (n 65) | 1.30 (n 48) | 1.56 (n 53) | 1.38 (n 28) | 1.79 (n 8) | 1.76 (n 50) |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | (tất cả) | 1.56 (n 128) | 1.55 (n 103) | 1.87 (n 103) | 1.65 (n 50) | 2.84 (n 29) | 1.82 (n 80) |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | Audiobook | 1.68 (n 62) | 1.74 (n 55) | 1.96 (n 52) | 1.81 (n 22) | 3.05 (n 23) | 2.00 (n 30) |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | News | 1.42 (n 65) | 1.31 (n 48) | 1.57 (n 53) | 1.57 (n 28) | 2.66 (n 8) | 1.74 (n 50) |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | (tất cả) | 1.55 (n 127) | 1.54 (n 103) | 1.76 (n 105) | 1.68 (n 50) | 2.95 (n 31) | 1.84 (n 80) |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | Audiobook | 1.64 (n 63) | 1.91 (n 55) | 1.93 (n 49) | 1.82 (n 22) | 2.47 (n 22) | 1.66 (n 28) |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | News | 1.40 (n 65) | 1.42 (n 48) | 1.34 (n 53) | 1.51 (n 28) | 1.81 (n 7) | 1.75 (n 50) |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | (tất cả) | 1.51 (n 128) | 1.68 (n 103) | 1.62 (n 102) | 1.65 (n 50) | 2.31 (n 29) | 1.72 (n 78) |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | Audiobook | 1.47 (n 63) | 1.68 (n 55) | 2.00 (n 51) | 1.67 (n 22) | 2.41 (n 22) | 1.82 (n 27) |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | News | 1.39 (n 65) | 1.43 (n 48) | 1.51 (n 53) | 1.45 (n 28) | 2.14 (n 7) | 1.66 (n 50) |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | (tất cả) | 1.43 (n 128) | 1.56 (n 103) | 1.75 (n 104) | 1.55 (n 50) | 2.34 (n 29) | 1.72 (n 77) |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | Audiobook | 1.65 (n 63) | 1.84 (n 55) | 2.05 (n 51) | 1.75 (n 22) | 2.82 (n 22) | 1.71 (n 29) |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | News | 1.42 (n 65) | 1.35 (n 47) | 1.42 (n 53) | 1.77 (n 28) | 1.69 (n 6) | 1.62 (n 49) |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | (tất cả) | 1.53 (n 128) | 1.62 (n 102) | 1.73 (n 104) | 1.76 (n 50) | 2.58 (n 28) | 1.66 (n 78) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 1.67 (n 63) | 1.73 (n 55) | 2.11 (n 50) | 1.82 (n 22) | 3.22 (n 22) | 1.95 (n 28) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.45 (n 65) | 1.37 (n 48) | 1.59 (n 53) | 1.34 (n 28) | 2.10 (n 7) | 1.77 (n 49) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 1.56 (n 128) | 1.56 (n 103) | 1.84 (n 103) | 1.55 (n 50) | 2.95 (n 29) | 1.84 (n 77) |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | Audiobook | 1.59 (n 63) | 1.69 (n 55) | 2.04 (n 49) | 1.89 (n 22) | 2.78 (n 22) | 1.61 (n 29) |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | News | 1.42 (n 65) | 1.40 (n 48) | 1.55 (n 52) | 1.46 (n 27) | 2.26 (n 8) | 1.71 (n 50) |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | (tất cả) | 1.50 (n 128) | 1.56 (n 103) | 1.79 (n 101) | 1.65 (n 49) | 2.64 (n 30) | 1.67 (n 79) |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | Audiobook | 1.63 (n 63) | 1.61 (n 55) | 2.17 (n 51) | 1.82 (n 22) | 3.04 (n 22) | 1.77 (n 31) |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | News | 1.56 (n 65) | 1.21 (n 48) | 1.65 (n 51) | 1.64 (n 28) | 2.42 (n 7) | 1.64 (n 50) |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | (tất cả) | 1.59 (n 128) | 1.42 (n 103) | 1.91 (n 102) | 1.72 (n 50) | 2.89 (n 29) | 1.69 (n 81) |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | Audiobook | 2.08 (n 63) | 1.84 (n 54) | 2.26 (n 52) | 1.69 (n 21) | 3.09 (n 23) | 1.95 (n 27) |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | News | 1.47 (n 65) | 1.20 (n 48) | 1.78 (n 51) | 1.40 (n 28) | 2.35 (n 8) | 1.62 (n 50) |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | (tất cả) | 1.77 (n 128) | 1.54 (n 102) | 2.02 (n 103) | 1.53 (n 49) | 2.90 (n 31) | 1.74 (n 77) |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 1.72 (n 63) | 1.83 (n 55) | 1.97 (n 52) | 1.84 (n 22) | 3.32 (n 23) | 1.71 (n 29) |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | News | 1.62 (n 65) | 1.32 (n 48) | 1.56 (n 53) | 1.55 (n 28) | 2.25 (n 7) | 1.78 (n 50) |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | (tất cả) | 1.67 (n 128) | 1.60 (n 103) | 1.76 (n 105) | 1.68 (n 50) | 3.07 (n 30) | 1.75 (n 79) |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | Audiobook | 1.71 (n 63) | 1.77 (n 55) | 2.20 (n 52) | 1.75 (n 22) | 2.53 (n 22) | 1.89 (n 29) |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | News | 1.63 (n 65) | 1.35 (n 48) | 1.69 (n 52) | 1.69 (n 28) | 2.10 (n 8) | 1.73 (n 50) |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | (tất cả) | 1.66 (n 128) | 1.57 (n 103) | 1.95 (n 104) | 1.72 (n 50) | 2.41 (n 30) | 1.79 (n 79) |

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
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | anh_khoi | Audiobook | 2 | 7.9 ± 5.0 | 20.1 ± 6.7 | 1.16 ± 0.10 | 0.928 ± 0.001 | 100.0 | 100.0 | 3.62 ± 0.22 | 1.00 ± 0.00 | 6.00 ± 3.92 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | hong_nhung | Audiobook | 2 | 4.9 ± 2.1 | 13.7 ± 1.8 | 0.63 ± 0.04 | 0.900 ± 0.011 | 100.0 | 50.0 | 3.47 ± 0.14 | 1.00 ± 0.00 | 5.00 ± 1.96 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 0.88 ± 0.24 | 0.877 ± 0.034 | 100.0 | 100.0 | 3.43 ± 0.04 | 1.00 ± 0.00 | 5.50 ± 2.94 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | news_01 | News | 2 | 2.2 ± 2.9 | 3.2 ± 3.3 | 0.56 ± 0.07 | 0.905 ± 0.020 | 100.0 | 100.0 | 4.59 ± 0.13 | 1.00 ± 0.00 | 5.00 ± 0.00 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | news_02 | News | 2 | 0.7 ± 0.8 | 2.4 ± 1.9 | 0.69 ± 0.04 | 0.916 ± 0.038 | 100.0 | 100.0 | 4.65 ± 0.03 | 1.00 ± 0.00 | 5.50 ± 0.98 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 2.4 ± 1.8 | 7.3 ± 1.2 | 1.84 ± 0.51 | 0.822 ± 0.007 | 100.0 | 100.0 | 3.60 ± 0.01 | 1.01 ± 0.06 | 4.00 ± 3.92 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.4 ± 0.3 | 15.8 ± 1.7 | 1.98 ± 0.19 | 0.809 ± 0.046 | 100.0 | 50.0 | 4.04 ± 0.58 | 0.86 ± 0.09 | 4.50 ± 0.98 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.96 ± 0.10 | 0.866 ± 0.008 | 100.0 | 100.0 | 3.81 ± 0.11 | 0.90 ± 0.01 | 5.50 ± 2.94 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | news_01 | News | 2 | 1.3 ± 1.1 | 2.4 ± 1.7 | 1.70 ± 0.48 | 0.788 ± 0.026 | 100.0 | 100.0 | 4.79 ± 0.49 | 0.96 ± 0.07 | 3.50 ± 0.98 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | news_02 | News | 2 | 5.0 ± 5.3 | 9.0 ± 9.0 | 1.53 ± 0.15 | 0.765 ± 0.025 | 100.0 | 100.0 | 4.89 ± 0.24 | 0.95 ± 0.04 | 2.50 ± 0.98 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 3.6 ± 0.5 | 8.2 ± 3.1 | 1.67 ± 0.16 | 0.830 ± 0.003 | 100.0 | 100.0 | 3.57 ± 0.39 | 1.02 ± 0.17 | 5.50 ± 2.94 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 4.9 ± 3.1 | 12.7 ± 4.4 | 1.91 ± 0.34 | 0.781 ± 0.039 | 100.0 | 100.0 | 3.77 ± 0.35 | 0.92 ± 0.12 | 4.50 ± 0.98 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.6 ± 1.1 | 1.1 ± 2.2 | 2.11 ± 0.04 | 0.853 ± 0.037 | 100.0 | 100.0 | 3.60 ± 0.44 | 0.96 ± 0.10 | 4.50 ± 0.98 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 0.7 ± 0.0 | 1.6 ± 0.1 | 1.80 ± 0.31 | 0.775 ± 0.007 | 100.0 | 100.0 | 4.81 ± 0.27 | 0.95 ± 0.03 | 4.00 ± 1.96 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 1.9 ± 3.1 | 4.1 ± 5.2 | 1.48 ± 0.25 | 0.746 ± 0.070 | 100.0 | 100.0 | 4.90 ± 0.27 | 0.95 ± 0.05 | 3.50 ± 0.98 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 5.1 ± 1.1 | 10.9 ± 1.7 | 1.64 ± 0.07 | 0.822 ± 0.019 | 100.0 | 100.0 | 3.76 ± 0.06 | 0.96 ± 0.07 | 3.00 ± 1.96 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 4.4 ± 0.8 | 11.6 ± 1.8 | 1.99 ± 0.66 | 0.767 ± 0.007 | 100.0 | 50.0 | 3.89 ± 0.01 | 0.89 ± 0.03 | 4.50 ± 0.98 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 2.19 ± 0.46 | 0.842 ± 0.001 | 100.0 | 100.0 | 3.44 ± 0.63 | 1.01 ± 0.20 | 5.00 ± 1.96 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 0.7 ± 0.0 | 1.6 ± 0.1 | 1.75 ± 0.53 | 0.767 ± 0.028 | 100.0 | 100.0 | 5.07 ± 0.48 | 0.91 ± 0.06 | 2.50 ± 0.98 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 2.8 ± 4.9 | 5.0 ± 6.9 | 1.37 ± 0.22 | 0.746 ± 0.031 | 100.0 | 100.0 | 4.86 ± 0.69 | 0.96 ± 0.13 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 2 | 7.4 ± 0.5 | 20.5 ± 5.6 | 1.69 ± 0.04 | 0.825 ± 0.036 | 100.0 | 50.0 | 3.92 ± 0.01 | 0.92 ± 0.05 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 2 | 3.2 ± 0.3 | 8.4 ± 0.2 | 2.15 ± 0.61 | 0.738 ± 0.139 | 100.0 | 50.0 | 4.07 ± 0.46 | 0.85 ± 0.06 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.84 ± 0.14 | 0.846 ± 0.008 | 100.0 | 100.0 | 3.69 ± 0.67 | 0.94 ± 0.19 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_01 | News | 2 | 1.5 ± 1.5 | 3.2 ± 3.3 | 1.83 ± 0.01 | 0.774 ± 0.102 | 100.0 | 100.0 | 4.82 ± 0.45 | 0.95 ± 0.06 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_02 | News | 2 | 1.4 ± 0.9 | 4.0 ± 2.1 | 1.43 ± 0.19 | 0.723 ± 0.083 | 100.0 | 100.0 | 4.52 ± 0.40 | 1.03 ± 0.08 | 5.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 12.9 ± 12.2 | 24.5 ± 17.3 | 1.83 ± 0.07 | 0.826 ± 0.001 | 100.0 | 100.0 | 3.60 ± 0.09 | 1.01 ± 0.08 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 7.6 ± 4.0 | 17.8 ± 14.1 | 2.04 ± 0.34 | 0.832 ± 0.025 | 100.0 | 50.0 | 3.88 ± 0.24 | 0.89 ± 0.02 | 5.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.15 ± 0.44 | 0.835 ± 0.023 | 100.0 | 100.0 | 3.71 ± 0.49 | 0.93 ± 0.11 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.9 ± 4.3 | 5.7 ± 8.1 | 1.57 ± 0.46 | 0.814 ± 0.029 | 100.0 | 100.0 | 5.20 ± 0.01 | 0.88 ± 0.03 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | news_02 | News | 2 | 2.9 ± 1.2 | 6.3 ± 1.0 | 1.45 ± 0.38 | 0.724 ± 0.036 | 100.0 | 100.0 | 4.94 ± 0.05 | 0.94 ± 0.00 | 3.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | anh_khoi | Audiobook | 2 | 7.2 ± 3.6 | 15.8 ± 11.3 | 1.65 ± 0.01 | 0.821 ± 0.007 | 100.0 | 100.0 | 3.49 ± 0.07 | 1.04 ± 0.08 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | hong_nhung | Audiobook | 2 | 4.9 ± 2.1 | 12.6 ± 3.9 | 2.13 ± 0.63 | 0.716 ± 0.181 | 100.0 | 50.0 | 3.72 ± 0.39 | 0.94 ± 0.13 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.01 ± 0.09 | 0.821 ± 0.043 | 100.0 | 100.0 | 3.47 ± 0.87 | 1.00 ± 0.27 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | news_01 | News | 2 | 2.4 ± 3.3 | 4.9 ± 6.5 | 1.73 ± 0.21 | 0.773 ± 0.110 | 100.0 | 100.0 | 4.84 ± 0.12 | 0.95 ± 0.00 | 3.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | news_02 | News | 2 | 2.5 ± 4.2 | 5.0 ± 6.9 | 1.39 ± 0.31 | 0.714 ± 0.083 | 100.0 | 100.0 | 4.87 ± 0.11 | 0.96 ± 0.02 | 3.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 4.4 ± 2.6 | 11.2 ± 8.8 | 1.82 ± 0.15 | 0.821 ± 0.014 | 100.0 | 0.0 | 4.28 ± 0.28 | 0.85 ± 0.10 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.6 ± 2.1 | 18.9 ± 3.7 | 1.91 ± 0.66 | 0.753 ± 0.021 | 100.0 | 0.0 | 5.21 ± 0.28 | 0.67 ± 0.01 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 1.84 ± 0.36 | 0.850 ± 0.013 | 100.0 | 50.0 | 4.64 ± 0.47 | 0.74 ± 0.06 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | news_01 | News | 2 | 0.7 ± 0.0 | 1.6 ± 0.1 | 1.64 ± 0.54 | 0.768 ± 0.026 | 100.0 | 100.0 | 5.87 ± 0.20 | 0.78 ± 0.01 | 2.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | news_02 | News | 2 | 2.7 ± 4.6 | 5.0 ± 6.9 | 1.35 ± 0.19 | 0.724 ± 0.016 | 100.0 | 100.0 | 5.80 ± 0.36 | 0.80 ± 0.04 | 2.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 4.1 ± 2.1 | 9.2 ± 5.0 | 1.57 ± 0.03 | 0.825 ± 0.002 | 100.0 | 0.0 | 4.06 ± 0.10 | 0.89 ± 0.07 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 5.1 ± 2.2 | 15.7 ± 10.0 | 1.88 ± 0.61 | 0.790 ± 0.021 | 100.0 | 0.0 | 4.45 ± 0.04 | 0.78 ± 0.02 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.85 ± 0.25 | 0.853 ± 0.005 | 100.0 | 100.0 | 4.28 ± 0.24 | 0.80 ± 0.03 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | news_01 | News | 2 | 0.7 ± 0.0 | 1.6 ± 0.1 | 1.67 ± 0.53 | 0.768 ± 0.004 | 100.0 | 100.0 | 5.68 ± 0.10 | 0.81 ± 0.01 | 2.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | news_02 | News | 2 | 0.5 ± 0.4 | 2.4 ± 1.9 | 1.37 ± 0.30 | 0.730 ± 0.061 | 100.0 | 100.0 | 5.34 ± 0.14 | 0.87 ± 0.02 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 4.5 ± 1.4 | 12.8 ± 5.6 | 1.75 ± 0.27 | 0.812 ± 0.052 | 100.0 | 0.0 | 4.57 ± 0.24 | 0.79 ± 0.09 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.9 ± 2.2 | 16.8 ± 3.8 | 1.99 ± 0.58 | 0.753 ± 0.038 | 100.0 | 0.0 | 5.69 ± 0.03 | 0.61 ± 0.02 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 1.97 ± 0.31 | 0.836 ± 0.023 | 100.0 | 0.0 | 5.10 ± 0.05 | 0.67 ± 0.02 | 3.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | news_01 | News | 2 | 1.8 ± 2.2 | 3.2 ± 3.3 | 1.63 ± 0.54 | 0.720 ± 0.016 | 100.0 | 100.0 | 6.27 ± 0.17 | 0.73 ± 0.00 | 0.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | news_02 | News | 2 | 2.1 ± 0.3 | 4.7 ± 0.7 | 1.38 ± 0.24 | 0.708 ± 0.030 | 100.0 | 100.0 | 6.05 ± 0.15 | 0.77 ± 0.01 | 1.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 6.3 ± 1.1 | 16.2 ± 1.0 | 1.75 ± 0.06 | 0.823 ± 0.002 | 100.0 | 50.0 | 3.76 ± 0.46 | 0.97 ± 0.17 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.7 ± 3.7 | 14.7 ± 0.3 | 2.06 ± 0.71 | 0.787 ± 0.057 | 100.0 | 50.0 | 3.80 ± 0.41 | 0.92 ± 0.14 | 3.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.08 ± 0.11 | 0.859 ± 0.013 | 100.0 | 100.0 | 3.50 ± 0.08 | 0.98 ± 0.01 | 4.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.2 ± 2.9 | 4.1 ± 4.9 | 1.72 ± 0.46 | 0.783 ± 0.023 | 100.0 | 100.0 | 4.87 ± 0.47 | 0.94 ± 0.06 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 2 | 1.1 ± 1.6 | 3.3 ± 3.6 | 1.37 ± 0.16 | 0.726 ± 0.076 | 100.0 | 100.0 | 4.80 ± 0.23 | 0.97 ± 0.04 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 11.1 ± 6.7 | 21.5 ± 3.7 | 1.63 ± 0.15 | 0.837 ± 0.005 | 100.0 | 100.0 | 3.53 ± 0.10 | 1.03 ± 0.09 | 5.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.8 ± 3.6 | 17.8 ± 9.9 | 1.99 ± 0.04 | 0.794 ± 0.047 | 100.0 | 0.0 | 4.03 ± 0.17 | 0.86 ± 0.07 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 1.87 ± 0.01 | 0.850 ± 0.010 | 100.0 | 100.0 | 3.78 ± 0.34 | 0.91 ± 0.07 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | news_01 | News | 2 | 0.4 ± 0.7 | 0.8 ± 1.5 | 1.66 ± 0.57 | 0.781 ± 0.051 | 100.0 | 100.0 | 5.04 ± 0.19 | 0.91 ± 0.01 | 4.00 ± 0.00 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | news_02 | News | 2 | 1.7 ± 2.7 | 4.1 ± 5.2 | 1.42 ± 0.23 | 0.742 ± 0.059 | 100.0 | 100.0 | 5.02 ± 0.23 | 0.93 ± 0.05 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 6.5 ± 0.7 | 12.5 ± 1.5 | 1.69 ± 0.17 | 0.838 ± 0.007 | 100.0 | 100.0 | 3.47 ± 0.18 | 1.04 ± 0.00 | 5.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 3.2 ± 0.6 | 10.5 ± 3.9 | 1.90 ± 0.41 | 0.763 ± 0.033 | 100.0 | 0.0 | 4.41 ± 0.12 | 0.79 ± 0.01 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 2.08 ± 0.11 | 0.846 ± 0.024 | 100.0 | 100.0 | 3.44 ± 0.62 | 1.01 ± 0.20 | 5.00 ± 3.92 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | news_01 | News | 2 | 0.7 ± 0.0 | 1.6 ± 0.1 | 1.69 ± 0.34 | 0.758 ± 0.114 | 100.0 | 100.0 | 4.77 ± 0.08 | 0.96 ± 0.04 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | news_02 | News | 2 | 2.1 ± 3.4 | 4.1 ± 5.2 | 1.45 ± 0.29 | 0.716 ± 0.055 | 100.0 | 100.0 | 4.96 ± 0.50 | 0.94 ± 0.09 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 8.7 ± 3.5 | 18.4 ± 10.0 | 1.58 ± 0.05 | 0.826 ± 0.005 | 100.0 | 100.0 | 3.48 ± 0.05 | 1.04 ± 0.04 | 5.00 ± 3.92 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 3.9 ± 0.2 | 13.7 ± 1.8 | 2.42 ± 0.48 | 0.693 ± 0.066 | 100.0 | 100.0 | 3.70 ± 0.24 | 0.94 ± 0.02 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.3 ± 0.7 | 1.5 ± 3.0 | 2.35 ± 0.58 | 0.710 ± 0.026 | 100.0 | 100.0 | 3.60 ± 0.00 | 0.95 ± 0.02 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | news_01 | News | 2 | 0.4 ± 0.7 | 0.8 ± 1.5 | 1.72 ± 0.22 | 0.772 ± 0.102 | 100.0 | 100.0 | 4.83 ± 0.35 | 0.95 ± 0.04 | 3.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | news_02 | News | 2 | 1.6 ± 0.6 | 4.0 ± 2.1 | 1.38 ± 0.39 | 0.738 ± 0.058 | 100.0 | 100.0 | 4.70 ± 0.30 | 0.99 ± 0.06 | 5.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 5.3 ± 0.1 | 9.2 ± 5.0 | 1.68 ± 0.15 | 0.840 ± 0.017 | 100.0 | 100.0 | 3.46 ± 0.62 | 1.06 ± 0.25 | 4.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 6.5 ± 7.0 | 16.9 ± 12.7 | 2.04 ± 0.55 | 0.753 ± 0.044 | 100.0 | 50.0 | 4.08 ± 0.45 | 0.85 ± 0.06 | 4.50 ± 0.98 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.7 ± 1.4 | 3.0 ± 5.9 | 2.15 ± 0.19 | 0.820 ± 0.030 | 100.0 | 100.0 | 3.64 ± 0.09 | 0.94 ± 0.01 | 4.50 ± 2.94 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.4 ± 3.3 | 4.9 ± 6.5 | 1.72 ± 0.44 | 0.796 ± 0.059 | 100.0 | 100.0 | 5.02 ± 0.41 | 0.92 ± 0.05 | 2.00 ± 1.96 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | news_02 | News | 2 | 0.5 ± 0.4 | 2.4 ± 1.9 | 1.49 ± 0.27 | 0.762 ± 0.008 | 100.0 | 100.0 | 4.85 ± 0.09 | 0.96 ± 0.01 | 3.00 ± 0.00 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 2 | 4.5 ± 4.3 | 11.2 ± 8.8 | 1.83 ± 0.05 | 0.827 ± 0.013 | 100.0 | 100.0 | 3.66 ± 0.42 | 0.99 ± 0.17 | 5.50 ± 0.98 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 2 | 3.2 ± 0.3 | 9.5 ± 1.9 | 1.91 ± 0.74 | 0.773 ± 0.060 | 100.0 | 50.0 | 4.00 ± 0.29 | 0.87 ± 0.10 | 4.00 ± 1.96 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.06 ± 0.03 | 0.851 ± 0.005 | 100.0 | 100.0 | 3.67 ± 0.34 | 0.94 ± 0.07 | 5.00 ± 1.96 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | news_01 | News | 2 | 2.0 ± 2.5 | 4.1 ± 4.9 | 1.75 ± 0.44 | 0.786 ± 0.003 | 100.0 | 100.0 | 4.98 ± 0.18 | 0.92 ± 0.01 | 2.50 ± 0.98 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | news_02 | News | 2 | 1.3 ± 1.2 | 4.0 ± 2.1 | 1.53 ± 0.40 | 0.754 ± 0.081 | 100.0 | 100.0 | 4.85 ± 0.14 | 0.96 ± 0.03 | 3.50 ± 2.94 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.50 | 4.88 | 0.13 | 0.64 | 0.28 | 9.84 | 3.76 | 48.06 | 29.75 | 0.28 | 2.55 |
| Audio thật (mốc) | News | 4.62 | 5.27 | 0.08 | 0.32 | 0.12 | 7.30 | 2.85 | 55.93 | 29.65 | 0.29 | 2.44 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 3.51 | 4.91 | 0.13 | 0.64 | 0.28 | 9.82 | 3.82 | 50.01 | 30.96 | 0.28 | 2.58 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 4.62 | 5.28 | 0.08 | 0.32 | 0.12 | 7.22 | 2.82 | 53.65 | 29.07 | 0.29 | 2.56 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | Audiobook | 3.51 | 4.92 | 0.13 | 0.64 | 0.29 | 9.69 | 3.79 | 49.30 | 31.15 | 0.30 | 2.73 |
| Mel thật → HiFi-GAN (mốc vocoder, kr0.02) | News | 4.62 | 5.29 | 0.08 | 0.33 | 0.13 | 7.22 | 2.82 | 52.46 | 29.72 | 0.29 | 2.63 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 5.00 | 0.11 | 0.59 | 0.23 | 10.01 | 3.80 | 53.55 | 29.15 | 0.27 | 2.49 |
| ct_abc_step019999_round_idaudio (ID + audio mẫu) | News | 4.84 | 5.24 | 0.05 | 0.32 | 0.08 | 7.56 | 2.85 | 62.00 | 29.45 | 0.29 | 2.60 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.65 | 4.82 | 0.12 | 0.60 | 0.24 | 9.94 | 3.78 | 51.22 | 25.94 | 0.26 | 2.43 |
| ct_abc_step019999_round_s20_t0.3_idaudio (ID + audio mẫu) | News | 4.86 | 5.46 | 0.06 | 0.38 | 0.11 | 7.33 | 2.82 | 59.36 | 26.44 | 0.26 | 2.41 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.79 | 0.10 | 0.61 | 0.22 | 10.01 | 3.81 | 54.23 | 27.88 | 0.26 | 2.50 |
| ct_abc_step019999_round_s4_t0.3_idaudio (ID + audio mẫu) | News | 4.97 | 5.45 | 0.05 | 0.33 | 0.09 | 7.22 | 2.82 | 63.82 | 28.89 | 0.26 | 2.61 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 3.89 | 4.98 | 0.10 | 0.58 | 0.22 | 9.34 | 3.58 | 52.76 | 27.97 | 0.27 | 2.39 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 4.67 | 5.29 | 0.07 | 0.37 | 0.12 | 6.85 | 2.69 | 58.55 | 29.65 | 0.28 | 2.99 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | Audiobook | 3.73 | 4.98 | 0.12 | 0.56 | 0.25 | 10.32 | 3.90 | 48.77 | 26.44 | 0.26 | 2.86 |
| ct_abc_step019999_round_t0.3_cfg2-giong_idaudio (ID + audio mẫu) | News | 5.07 | 5.57 | 0.05 | 0.32 | 0.09 | 6.87 | 2.74 | 54.43 | 27.14 | 0.26 | 2.29 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | Audiobook | 3.56 | 4.68 | 0.11 | 0.65 | 0.24 | 9.46 | 3.64 | 52.57 | 27.77 | 0.27 | 2.42 |
| ct_abc_step019999_round_t0.3_chot (chỉ ID) | News | 4.85 | 5.27 | 0.05 | 0.36 | 0.08 | 7.24 | 2.76 | 57.50 | 28.68 | 0.28 | 2.99 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | Audiobook | 4.71 | 5.68 | 0.11 | 0.32 | 0.17 | 10.11 | 3.75 | 56.11 | 25.45 | 0.25 | 2.72 |
| ct_abc_step019999_round_t0.3_dt0.5_idaudio (ID + audio mẫu) | News | 5.84 | 6.14 | 0.04 | 0.24 | 0.05 | 6.65 | 2.61 | 62.76 | 26.27 | 0.26 | 2.58 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | Audiobook | 4.27 | 5.50 | 0.11 | 0.48 | 0.22 | 10.01 | 3.77 | 53.71 | 26.07 | 0.25 | 2.40 |
| ct_abc_step019999_round_t0.3_dt0.7_idaudio (ID + audio mẫu) | News | 5.51 | 5.92 | 0.04 | 0.28 | 0.07 | 6.72 | 2.63 | 59.89 | 26.43 | 0.25 | 2.54 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | Audiobook | 5.12 | 5.88 | 0.09 | 0.27 | 0.13 | 9.77 | 3.68 | 56.06 | 24.47 | 0.27 | 2.49 |
| ct_abc_step019999_round_t0.3_dt0_idaudio (ID + audio mẫu) | News | 6.16 | 6.28 | 0.01 | 0.13 | 0.02 | 6.62 | 2.58 | 65.26 | 26.92 | 0.28 | 2.34 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.81 | 0.10 | 0.68 | 0.23 | 10.19 | 3.85 | 52.31 | 27.93 | 0.26 | 2.50 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 4.83 | 5.50 | 0.06 | 0.40 | 0.12 | 7.33 | 2.82 | 58.90 | 27.26 | 0.26 | 2.57 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | Audiobook | 3.78 | 4.93 | 0.12 | 0.55 | 0.23 | 9.65 | 3.69 | 51.10 | 29.57 | 0.27 | 2.59 |
| ct_abc_step019999_round_t0.3_idaudio_chot (ID + audio mẫu) | News | 5.03 | 5.55 | 0.06 | 0.29 | 0.09 | 6.96 | 2.72 | 59.04 | 29.95 | 0.28 | 2.56 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | Audiobook | 3.77 | 5.06 | 0.11 | 0.65 | 0.25 | 9.80 | 3.76 | 51.04 | 28.50 | 0.29 | 2.62 |
| ct_abc_step019999_round_t0.3_idaudio_uv1 (ID + audio mẫu) | News | 4.87 | 5.42 | 0.07 | 0.31 | 0.10 | 6.82 | 2.62 | 55.33 | 27.58 | 0.26 | 3.35 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | Audiobook | 3.59 | 5.11 | 0.11 | 0.71 | 0.29 | 9.81 | 3.75 | 54.31 | 24.65 | 0.25 | 2.68 |
| ct_abc_step019999_round_t0.3_idaudio_uv2 (ID + audio mẫu) | News | 4.76 | 5.40 | 0.07 | 0.35 | 0.12 | 7.21 | 2.77 | 57.13 | 29.69 | 0.27 | 3.24 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 3.73 | 4.79 | 0.11 | 0.59 | 0.22 | 10.10 | 3.79 | 51.15 | 27.00 | 0.27 | 2.71 |
| ct_abc_step019999_round_t0.3_kr0.02_idaudio (ID + audio mẫu) | News | 4.93 | 5.35 | 0.04 | 0.43 | 0.08 | 7.32 | 2.77 | 59.01 | 29.34 | 0.27 | 2.56 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | Audiobook | 3.78 | 4.84 | 0.12 | 0.52 | 0.22 | 10.06 | 3.85 | 51.96 | 28.03 | 0.27 | 2.50 |
| ct_abc_step019999_round_t0.5_idaudio (ID + audio mẫu) | News | 4.91 | 5.32 | 0.05 | 0.33 | 0.08 | 7.16 | 2.72 | 60.73 | 29.19 | 0.28 | 2.63 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

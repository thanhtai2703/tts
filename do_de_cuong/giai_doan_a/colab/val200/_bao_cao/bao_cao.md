# Chỉ số đánh giá theo đề cương — `/content/drive/MyDrive/colab_de_cuong/ket_qua/giai_doan_a/val200`

- Ngày: 2026-11-25 05:58 · thiết bị: Tesla T4
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 1450 / 1450 file; âm tiết có F0-RMSE: 54127 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.1 ± 0.5 | 6.5 ± 0.8 | 2.22 ± 0.10 | 0.813 ± 0.010 | 100.0 | 2.25 ± 0.05 | 92.5 | 4.14 ± 0.10 | 0.96 ± 0.01 | 4.34 ± 0.24 | 0.47 | 0.95 | 0.038 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 3.3 ± 0.7 | 7.9 ± 1.4 | 2.36 ± 0.12 | 0.730 ± 0.029 | 100.0 | 1.63 ± 0.05 | 100.0 | 3.39 ± 0.06 | 1.02 ± 0.02 | 5.33 ± 0.43 | 0.64 | 1.11 | 0.036 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | 30 | 2.2 ± 0.7 | 5.5 ± 1.6 | 2.10 ± 0.20 | 0.804 ± 0.027 | 100.0 | 2.27 ± 0.15 | 96.7 | 4.06 ± 0.28 | 1.00 ± 0.03 | 4.57 ± 0.66 | 0.49 | 1.02 | 0.040 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 4.3 ± 0.5 | 9.1 ± 0.9 | 2.26 ± 0.09 | 0.811 ± 0.010 | 100.0 | 2.22 ± 0.05 | 85.0 | 4.14 ± 0.11 | 0.96 ± 0.01 | 3.90 ± 0.22 | 0.53 | 0.85 | 0.037 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 5.6 ± 1.1 | 12.7 ± 2.3 | 2.41 ± 0.11 | 0.727 ± 0.029 | 100.0 | 1.64 ± 0.05 | 97.5 | 3.39 ± 0.09 | 1.03 ± 0.03 | 5.03 ± 0.39 | 0.71 | 1.05 | 0.036 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | 30 | 4.2 ± 1.9 | 9.5 ± 3.9 | 2.18 ± 0.23 | 0.801 ± 0.028 | 100.0 | 2.23 ± 0.15 | 83.3 | 4.05 ± 0.30 | 1.01 ± 0.03 | 4.20 ± 0.69 | 0.57 | 0.94 | 0.036 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 40 | 2.9 ± 0.7 | 7.3 ± 1.5 | 2.17 ± 0.13 | 0.820 ± 0.013 | 100.0 | 2.40 ± 0.06 | 92.5 | 3.42 ± 0.06 | 1.02 ± 0.03 | 5.33 ± 0.42 | 0.64 | 1.11 | 0.036 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 3.1 ± 0.6 | 7.6 ± 1.2 | 2.39 ± 0.11 | 0.719 ± 0.029 | 100.0 | 1.60 ± 0.04 | 100.0 | 3.06 ± 0.05 | 1.13 ± 0.03 | 5.42 ± 0.44 | 0.70 | 1.13 | 0.034 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | 40 | 4.7 ± 1.0 | 11.0 ± 2.1 | 2.21 ± 0.11 | 0.820 ± 0.013 | 100.0 | 2.32 ± 0.06 | 62.5 | 3.47 ± 0.09 | 1.00 ± 0.03 | 4.60 ± 0.35 | 0.71 | 0.96 | 0.035 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 5.0 ± 1.0 | 11.4 ± 2.0 | 2.41 ± 0.12 | 0.726 ± 0.029 | 100.0 | 1.60 ± 0.05 | 100.0 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.25 ± 0.43 | 0.75 | 1.09 | 0.034 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | 40 | 5.1 ± 1.0 | 11.7 ± 2.3 | 2.26 ± 0.12 | 0.819 ± 0.014 | 100.0 | 2.33 ± 0.06 | 67.5 | 3.44 ± 0.10 | 1.01 ± 0.04 | 4.38 ± 0.32 | 0.77 | 0.91 | 0.034 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 5.6 ± 0.9 | 12.9 ± 2.0 | 2.44 ± 0.13 | 0.724 ± 0.028 | 100.0 | 1.58 ± 0.05 | 97.5 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.05 ± 0.39 | 0.76 | 1.05 | 0.032 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 4.3 ± 0.5 | 9.0 ± 1.0 | 2.26 ± 0.10 | 0.811 ± 0.010 | 100.0 | 2.21 ± 0.05 | 85.5 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.73 ± 0.23 | 0.55 | 0.81 | 0.036 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | 40 | 6.0 ± 1.1 | 13.4 ± 2.3 | 2.44 ± 0.12 | 0.726 ± 0.030 | 100.0 | 1.64 ± 0.04 | 92.5 | 3.41 ± 0.09 | 1.02 ± 0.03 | 4.92 ± 0.39 | 0.70 | 1.03 | 0.035 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | 30 | 4.4 ± 2.0 | 10.3 ± 4.1 | 2.15 ± 0.22 | 0.801 ± 0.027 | 100.0 | 2.20 ± 0.14 | 86.7 | 4.07 ± 0.31 | 1.00 ± 0.04 | 3.97 ± 0.69 | 0.59 | 0.89 | 0.038 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 120 | 6.7 ± 0.8 | 15.2 ± 1.5 | 1.69 ± 0.12 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.1 ± 0.4 | 7.8 ± 0.9 | 2.47 ± 0.11 | 0.807 ± 0.015 | 87.5 | 3.57 ± 0.05 | 0.95 ± 0.02 | 5.10 ± 0.29 | 0.54 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.0 ± 1.1 | 4.6 ± 1.3 | 1.85 ± 0.13 | 0.821 ± 0.010 | 100.0 | 5.00 ± 0.06 | 0.98 ± 0.01 | 3.21 ± 0.24 | 0.32 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 3.3 ± 0.7 | 7.9 ± 1.4 | 2.36 ± 0.12 | 0.730 ± 0.029 | 100.0 | 3.39 ± 0.06 | 1.02 ± 0.02 | 5.33 ± 0.43 | 0.64 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 18 | 2.5 ± 0.8 | 7.1 ± 2.3 | 2.36 ± 0.25 | 0.793 ± 0.043 | 94.4 | 3.49 ± 0.16 | 1.00 ± 0.03 | 5.28 ± 0.88 | 0.56 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 12 | 1.7 ± 1.1 | 3.1 ± 1.4 | 1.71 ± 0.19 | 0.820 ± 0.018 | 100.0 | 4.91 ± 0.15 | 0.99 ± 0.04 | 3.50 ± 0.66 | 0.33 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 5.1 ± 0.6 | 11.8 ± 1.2 | 2.51 ± 0.11 | 0.806 ± 0.015 | 75.0 | 3.57 ± 0.07 | 0.95 ± 0.02 | 4.45 ± 0.27 | 0.61 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.1 ± 0.7 | 5.1 ± 0.9 | 1.89 ± 0.13 | 0.818 ± 0.010 | 100.0 | 4.98 ± 0.07 | 0.98 ± 0.01 | 3.06 ± 0.28 | 0.37 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 5.6 ± 1.1 | 12.7 ± 2.3 | 2.41 ± 0.11 | 0.727 ± 0.029 | 97.5 | 3.39 ± 0.09 | 1.03 ± 0.03 | 5.03 ± 0.39 | 0.71 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 18 | 6.1 ± 2.8 | 14.1 ± 5.6 | 2.46 ± 0.30 | 0.790 ± 0.044 | 72.2 | 3.43 ± 0.18 | 1.02 ± 0.04 | 4.83 ± 0.87 | 0.66 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 12 | 1.3 ± 0.6 | 2.7 ± 1.2 | 1.75 ± 0.20 | 0.817 ± 0.018 | 100.0 | 4.98 ± 0.16 | 0.98 ± 0.04 | 3.25 ± 0.91 | 0.37 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 40 | 2.9 ± 0.7 | 7.3 ± 1.5 | 2.17 ± 0.13 | 0.820 ± 0.013 | 92.5 | 3.42 ± 0.06 | 1.02 ± 0.03 | 5.33 ± 0.42 | 0.64 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 3.1 ± 0.6 | 7.6 ± 1.2 | 2.39 ± 0.11 | 0.719 ± 0.029 | 100.0 | 3.06 ± 0.05 | 1.13 ± 0.03 | 5.42 ± 0.44 | 0.70 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 40 | 4.7 ± 1.0 | 11.0 ± 2.1 | 2.21 ± 0.11 | 0.820 ± 0.013 | 62.5 | 3.47 ± 0.09 | 1.00 ± 0.03 | 4.60 ± 0.35 | 0.71 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 5.0 ± 1.0 | 11.4 ± 2.0 | 2.41 ± 0.12 | 0.726 ± 0.029 | 100.0 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.25 ± 0.43 | 0.75 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 40 | 5.1 ± 1.0 | 11.7 ± 2.3 | 2.26 ± 0.12 | 0.819 ± 0.014 | 67.5 | 3.44 ± 0.10 | 1.01 ± 0.04 | 4.38 ± 0.32 | 0.77 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 5.6 ± 0.9 | 12.9 ± 2.0 | 2.44 ± 0.13 | 0.724 ± 0.028 | 97.5 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.05 ± 0.39 | 0.76 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 5.0 ± 0.7 | 11.6 ± 1.3 | 2.51 ± 0.11 | 0.805 ± 0.015 | 75.8 | 3.58 ± 0.07 | 0.95 ± 0.02 | 4.37 ± 0.28 | 0.62 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.3 ± 0.8 | 5.2 ± 1.1 | 1.89 ± 0.13 | 0.819 ± 0.010 | 100.0 | 5.01 ± 0.07 | 0.97 ± 0.01 | 2.76 ± 0.28 | 0.37 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 40 | 6.0 ± 1.1 | 13.4 ± 2.3 | 2.44 ± 0.12 | 0.726 ± 0.030 | 92.5 | 3.41 ± 0.09 | 1.02 ± 0.03 | 4.92 ± 0.39 | 0.70 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 18 | 6.3 ± 2.9 | 15.1 ± 5.7 | 2.45 ± 0.26 | 0.789 ± 0.044 | 77.8 | 3.43 ± 0.18 | 1.03 ± 0.05 | 4.61 ± 0.81 | 0.68 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 12 | 1.5 ± 0.9 | 3.1 ± 1.6 | 1.70 ± 0.19 | 0.818 ± 0.018 | 100.0 | 5.03 ± 0.16 | 0.97 ± 0.04 | 3.00 ± 1.02 | 0.36 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.99 (n 940) | 1.64 (n 354) | 1.99 (n 246) | 1.56 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.71 (n 1354) | 0.74 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1986) | 1.28 (n 787) | 1.64 (n 388) | 1.32 (n 1308) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.31 (n 1267) | 1.96 (n 931) | 2.80 (n 954) | 2.29 (n 363) | 3.02 (n 250) | 2.27 (n 526) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.73 (n 1356) | 1.65 (n 795) | 1.81 (n 1047) | 1.83 (n 432) | 2.23 (n 143) | 2.08 (n 812) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.01 (n 2623) | 1.82 (n 1726) | 2.28 (n 2001) | 2.04 (n 795) | 2.73 (n 393) | 2.15 (n 1338) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.29 (n 449) | 1.78 (n 363) | 3.14 (n 395) | 1.81 (n 135) | 2.94 (n 86) | 2.09 (n 216) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.29 (n 449) | 1.78 (n 363) | 3.14 (n 395) | 1.81 (n 135) | 2.94 (n 86) | 2.09 (n 216) |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.25 (n 188) | 1.88 (n 157) | 2.57 (n 152) | 2.07 (n 66) | 3.41 (n 34) | 2.14 (n 63) |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.68 (n 187) | 1.51 (n 127) | 1.70 (n 161) | 1.79 (n 60) | 2.22 (n 20) | 1.78 (n 122) |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 1.97 (n 375) | 1.72 (n 284) | 2.12 (n 313) | 1.93 (n 126) | 2.97 (n 54) | 1.90 (n 185) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.35 (n 1268) | 2.01 (n 933) | 2.83 (n 945) | 2.31 (n 362) | 3.04 (n 249) | 2.34 (n 524) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.79 (n 1358) | 1.70 (n 794) | 1.86 (n 1043) | 1.93 (n 428) | 2.34 (n 142) | 2.10 (n 811) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.06 (n 2626) | 1.87 (n 1727) | 2.32 (n 1988) | 2.10 (n 790) | 2.79 (n 391) | 2.19 (n 1335) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.41 (n 449) | 1.89 (n 364) | 3.07 (n 389) | 1.81 (n 135) | 2.99 (n 85) | 2.12 (n 214) |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.41 (n 449) | 1.89 (n 364) | 3.07 (n 389) | 1.81 (n 135) | 2.99 (n 85) | 2.12 (n 214) |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.22 (n 188) | 2.05 (n 158) | 2.78 (n 151) | 2.10 (n 63) | 3.58 (n 36) | 2.09 (n 62) |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.67 (n 187) | 1.61 (n 126) | 1.75 (n 161) | 1.66 (n 61) | 2.29 (n 20) | 1.83 (n 121) |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 1.95 (n 375) | 1.86 (n 284) | 2.25 (n 312) | 1.89 (n 124) | 3.12 (n 56) | 1.92 (n 183) |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.04 (n 449) | 1.83 (n 365) | 2.68 (n 390) | 1.84 (n 136) | 2.54 (n 88) | 2.16 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 449) | 1.83 (n 365) | 2.68 (n 390) | 1.84 (n 136) | 2.54 (n 88) | 2.16 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.21 (n 449) | 1.80 (n 364) | 3.21 (n 395) | 1.78 (n 135) | 3.11 (n 87) | 2.20 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.21 (n 449) | 1.80 (n 364) | 3.21 (n 395) | 1.78 (n 135) | 3.11 (n 87) | 2.20 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.09 (n 449) | 1.91 (n 364) | 2.67 (n 396) | 1.93 (n 136) | 2.56 (n 86) | 2.11 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.09 (n 449) | 1.91 (n 364) | 2.67 (n 396) | 1.93 (n 136) | 2.56 (n 86) | 2.11 (n 214) |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.36 (n 449) | 1.90 (n 363) | 3.08 (n 389) | 1.86 (n 136) | 3.07 (n 86) | 2.17 (n 212) |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.36 (n 449) | 1.90 (n 363) | 3.08 (n 389) | 1.86 (n 136) | 3.07 (n 86) | 2.17 (n 212) |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.12 (n 449) | 1.93 (n 365) | 2.76 (n 394) | 1.94 (n 135) | 2.61 (n 87) | 2.18 (n 213) |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.12 (n 449) | 1.93 (n 365) | 2.76 (n 394) | 1.94 (n 135) | 2.61 (n 87) | 2.18 (n 213) |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.38 (n 449) | 1.91 (n 363) | 3.17 (n 391) | 1.84 (n 136) | 3.09 (n 83) | 2.18 (n 213) |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.38 (n 449) | 1.91 (n 363) | 3.17 (n 391) | 1.84 (n 136) | 3.09 (n 83) | 2.18 (n 213) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.37 (n 1268) | 1.99 (n 931) | 2.80 (n 951) | 2.39 (n 361) | 2.98 (n 248) | 2.37 (n 528) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.79 (n 1356) | 1.71 (n 794) | 1.87 (n 1043) | 1.95 (n 427) | 2.36 (n 140) | 2.03 (n 811) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.07 (n 2624) | 1.86 (n 1725) | 2.31 (n 1994) | 2.15 (n 788) | 2.76 (n 388) | 2.16 (n 1339) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 2.43 (n 449) | 1.87 (n 363) | 3.12 (n 391) | 1.83 (n 136) | 3.11 (n 86) | 2.16 (n 212) |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | News | — | — | — | — | — | — |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | (tất cả) | 2.43 (n 449) | 1.87 (n 363) | 3.12 (n 391) | 1.83 (n 136) | 3.11 (n 86) | 2.16 (n 212) |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.24 (n 188) | 2.01 (n 157) | 2.70 (n 152) | 2.35 (n 66) | 3.36 (n 36) | 2.28 (n 61) |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.62 (n 187) | 1.60 (n 127) | 1.72 (n 160) | 1.61 (n 60) | 2.28 (n 20) | 1.74 (n 121) |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 1.94 (n 375) | 1.83 (n 284) | 2.20 (n 312) | 2.00 (n 126) | 2.98 (n 56) | 1.92 (n 182) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 40 | 5.2 ± 3.7 | 10.2 ± 3.9 | — | — | 100.0 | 100.0 | 3.52 ± 0.07 | — | 5.33 ± 0.54 |
| Audio thật (mốc) | hong_nhung | Audiobook | 40 | 4.1 ± 0.7 | 9.2 ± 1.5 | — | — | 100.0 | 85.0 | 3.46 ± 0.09 | — | 4.80 ± 0.39 |
| Audio thật (mốc) | manh_tuan | Audiobook | 40 | 3.3 ± 0.8 | 9.1 ± 2.0 | — | — | 100.0 | 100.0 | 3.17 ± 0.12 | — | 4.70 ± 0.55 |
| Audio thật (mốc) | news_01 | News | 40 | 2.1 ± 0.7 | 3.2 ± 1.0 | — | — | 100.0 | 100.0 | 4.86 ± 0.10 | — | 4.05 ± 0.49 |
| Audio thật (mốc) | news_02 | News | 40 | 2.1 ± 0.6 | 3.6 ± 0.9 | — | — | 100.0 | 100.0 | 4.90 ± 0.10 | — | 4.10 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | anh_khoi | Audiobook | 40 | 5.6 ± 1.1 | 12.9 ± 2.3 | 1.65 ± 0.12 | 0.896 ± 0.007 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.28 ± 0.53 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | hong_nhung | Audiobook | 40 | 6.8 ± 1.1 | 14.1 ± 2.0 | 0.99 ± 0.06 | 0.803 ± 0.012 | 100.0 | 72.5 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.85 ± 0.39 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | manh_tuan | Audiobook | 40 | 7.7 ± 1.6 | 18.5 ± 3.1 | 2.43 ± 0.15 | 0.847 ± 0.015 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.67 ± 0.59 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_01 | News | 40 | 2.3 ± 0.8 | 3.7 ± 1.2 | 1.04 ± 0.04 | 0.838 ± 0.011 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 3.92 ± 0.46 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_02 | News | 40 | 2.7 ± 0.7 | 4.7 ± 1.1 | 0.71 ± 0.04 | 0.806 ± 0.010 | 100.0 | 100.0 | 4.90 ± 0.09 | 1.00 ± 0.00 | 4.05 ± 0.47 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.1 ± 0.8 | 10.4 ± 1.8 | 2.13 ± 0.17 | 0.873 ± 0.012 | 100.0 | 100.0 | 3.57 ± 0.05 | 0.99 ± 0.02 | 5.67 ± 0.52 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.0 ± 0.6 | 7.0 ± 1.2 | 2.19 ± 0.12 | 0.819 ± 0.014 | 100.0 | 62.5 | 3.78 ± 0.07 | 0.92 ± 0.02 | 5.40 ± 0.41 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.2 ± 0.7 | 6.0 ± 1.6 | 3.10 ± 0.13 | 0.730 ± 0.026 | 100.0 | 100.0 | 3.35 ± 0.06 | 0.95 ± 0.03 | 4.22 ± 0.49 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.5 ± 1.7 | 5.4 ± 1.9 | 2.23 ± 0.19 | 0.828 ± 0.015 | 100.0 | 100.0 | 5.04 ± 0.09 | 0.97 ± 0.02 | 3.52 ± 0.30 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.5 ± 1.5 | 3.8 ± 1.8 | 1.46 ± 0.05 | 0.814 ± 0.013 | 100.0 | 100.0 | 4.96 ± 0.07 | 0.99 ± 0.02 | 2.90 ± 0.36 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.3 ± 0.7 | 7.9 ± 1.4 | 2.36 ± 0.12 | 0.730 ± 0.029 | 100.0 | 100.0 | 3.39 ± 0.06 | 1.02 ± 0.02 | 5.33 ± 0.43 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 6 | 3.4 ± 1.4 | 8.2 ± 4.2 | 2.00 ± 0.24 | 0.890 ± 0.025 | 100.0 | 100.0 | 3.58 ± 0.13 | 1.01 ± 0.03 | 7.17 ± 0.79 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 6 | 2.9 ± 1.1 | 8.4 ± 3.2 | 2.29 ± 0.53 | 0.797 ± 0.018 | 100.0 | 83.3 | 3.81 ± 0.18 | 0.98 ± 0.08 | 4.67 ± 1.31 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 6 | 1.2 ± 1.1 | 4.7 ± 4.4 | 2.78 ± 0.26 | 0.691 ± 0.055 | 100.0 | 100.0 | 3.08 ± 0.10 | 1.02 ± 0.06 | 4.00 ± 1.13 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 6 | 2.1 ± 2.1 | 3.5 ± 2.1 | 1.96 ± 0.24 | 0.812 ± 0.034 | 100.0 | 100.0 | 4.86 ± 0.20 | 1.00 ± 0.07 | 3.33 ± 0.83 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 6 | 1.3 ± 1.1 | 2.6 ± 1.9 | 1.46 ± 0.11 | 0.828 ± 0.014 | 100.0 | 100.0 | 4.97 ± 0.23 | 0.99 ± 0.06 | 3.67 ± 1.09 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.2 ± 0.9 | 13.6 ± 1.6 | 2.17 ± 0.16 | 0.868 ± 0.011 | 100.0 | 100.0 | 3.56 ± 0.08 | 0.99 ± 0.03 | 4.88 ± 0.54 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.2 ± 0.9 | 12.4 ± 2.0 | 2.21 ± 0.13 | 0.820 ± 0.013 | 100.0 | 30.0 | 3.82 ± 0.10 | 0.91 ± 0.03 | 4.45 ± 0.31 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 3.8 ± 1.1 | 9.5 ± 2.3 | 3.15 ± 0.13 | 0.729 ± 0.027 | 100.0 | 95.0 | 3.34 ± 0.11 | 0.96 ± 0.04 | 4.03 ± 0.51 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.5 ± 1.1 | 5.4 ± 1.5 | 2.26 ± 0.19 | 0.826 ± 0.014 | 100.0 | 100.0 | 5.04 ± 0.09 | 0.97 ± 0.02 | 2.92 ± 0.35 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.7 ± 0.7 | 4.7 ± 1.1 | 1.53 ± 0.05 | 0.811 ± 0.013 | 100.0 | 100.0 | 4.92 ± 0.09 | 1.00 ± 0.02 | 3.20 ± 0.43 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.6 ± 1.1 | 12.7 ± 2.3 | 2.41 ± 0.11 | 0.727 ± 0.029 | 100.0 | 97.5 | 3.39 ± 0.09 | 1.03 ± 0.03 | 5.03 ± 0.39 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 6 | 5.9 ± 2.5 | 12.9 ± 3.8 | 2.12 ± 0.24 | 0.886 ± 0.028 | 100.0 | 100.0 | 3.48 ± 0.22 | 1.04 ± 0.06 | 6.50 ± 1.41 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 6 | 7.3 ± 4.5 | 16.9 ± 8.5 | 2.22 ± 0.48 | 0.792 ± 0.042 | 100.0 | 16.7 | 3.79 ± 0.14 | 0.99 ± 0.11 | 4.17 ± 0.94 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 6 | 5.1 ± 7.1 | 12.5 ± 14.9 | 3.05 ± 0.47 | 0.691 ± 0.052 | 100.0 | 100.0 | 3.03 ± 0.15 | 1.04 ± 0.05 | 3.83 ± 1.28 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 6 | 1.4 ± 1.0 | 2.6 ± 2.0 | 2.01 ± 0.22 | 0.815 ± 0.030 | 100.0 | 100.0 | 4.99 ± 0.13 | 0.97 ± 0.05 | 2.50 ± 0.84 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 6 | 1.2 ± 0.7 | 2.9 ± 1.5 | 1.48 ± 0.11 | 0.818 ± 0.022 | 100.0 | 100.0 | 4.96 ± 0.30 | 0.99 ± 0.07 | 4.00 ± 1.43 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.9 ± 0.7 | 7.3 ± 1.5 | 2.17 ± 0.13 | 0.820 ± 0.013 | 100.0 | 92.5 | 3.42 ± 0.06 | 1.02 ± 0.03 | 5.33 ± 0.42 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.1 ± 0.6 | 7.6 ± 1.2 | 2.39 ± 0.11 | 0.719 ± 0.029 | 100.0 | 100.0 | 3.06 ± 0.05 | 1.13 ± 0.03 | 5.42 ± 0.44 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 4.7 ± 1.0 | 11.0 ± 2.1 | 2.21 ± 0.11 | 0.820 ± 0.013 | 100.0 | 62.5 | 3.47 ± 0.09 | 1.00 ± 0.03 | 4.60 ± 0.35 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.0 ± 1.0 | 11.4 ± 2.0 | 2.41 ± 0.12 | 0.726 ± 0.029 | 100.0 | 100.0 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.25 ± 0.43 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.1 ± 1.0 | 11.7 ± 2.3 | 2.26 ± 0.12 | 0.819 ± 0.014 | 100.0 | 67.5 | 3.44 ± 0.10 | 1.01 ± 0.04 | 4.38 ± 0.32 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.6 ± 0.9 | 12.9 ± 2.0 | 2.44 ± 0.13 | 0.724 ± 0.028 | 100.0 | 97.5 | 3.08 ± 0.08 | 1.13 ± 0.03 | 5.05 ± 0.39 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.1 ± 1.0 | 13.1 ± 2.0 | 2.16 ± 0.16 | 0.866 ± 0.012 | 100.0 | 100.0 | 3.59 ± 0.09 | 0.99 ± 0.03 | 4.72 ± 0.56 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.0 ± 1.2 | 11.7 ± 2.3 | 2.21 ± 0.11 | 0.820 ± 0.014 | 100.0 | 32.5 | 3.81 ± 0.11 | 0.92 ± 0.04 | 4.30 ± 0.30 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 3.9 ± 1.2 | 9.8 ± 2.6 | 3.16 ± 0.12 | 0.729 ± 0.027 | 100.0 | 95.0 | 3.33 ± 0.11 | 0.96 ± 0.04 | 4.08 ± 0.54 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 4.0 ± 1.5 | 5.9 ± 1.8 | 2.27 ± 0.20 | 0.825 ± 0.014 | 100.0 | 100.0 | 5.06 ± 0.09 | 0.96 ± 0.02 | 2.73 ± 0.42 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.6 ± 0.7 | 4.5 ± 1.0 | 1.51 ± 0.05 | 0.813 ± 0.013 | 100.0 | 100.0 | 4.97 ± 0.09 | 0.99 ± 0.02 | 2.80 ± 0.38 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 6.0 ± 1.1 | 13.4 ± 2.3 | 2.44 ± 0.12 | 0.726 ± 0.030 | 100.0 | 92.5 | 3.41 ± 0.09 | 1.02 ± 0.03 | 4.92 ± 0.39 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 6 | 5.9 ± 2.9 | 12.8 ± 4.1 | 2.13 ± 0.29 | 0.886 ± 0.025 | 100.0 | 100.0 | 3.51 ± 0.24 | 1.04 ± 0.07 | 6.00 ± 1.52 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 6 | 7.1 ± 5.5 | 15.9 ± 8.7 | 2.24 ± 0.42 | 0.785 ± 0.046 | 100.0 | 33.3 | 3.70 ± 0.29 | 1.02 ± 0.14 | 4.17 ± 0.94 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 6 | 5.8 ± 7.0 | 16.6 ± 15.4 | 2.97 ± 0.31 | 0.695 ± 0.053 | 100.0 | 100.0 | 3.07 ± 0.16 | 1.03 ± 0.05 | 3.67 ± 1.09 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 6 | 1.9 ± 1.8 | 3.6 ± 2.9 | 1.96 ± 0.23 | 0.814 ± 0.032 | 100.0 | 100.0 | 5.03 ± 0.14 | 0.96 ± 0.05 | 2.00 ± 1.01 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 6 | 1.1 ± 0.7 | 2.6 ± 1.5 | 1.44 ± 0.09 | 0.823 ± 0.019 | 100.0 | 100.0 | 5.04 ± 0.31 | 0.98 ± 0.07 | 4.00 ± 1.43 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.62 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.93 | 29.93 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.21 | 30.56 | 0.30 | 2.95 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.57 | 4.94 | 0.14 | 0.56 | 0.28 | 10.23 | 3.84 | 57.20 | 25.10 | 0.24 | 2.11 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.00 | 5.49 | 0.06 | 0.32 | 0.09 | 7.32 | 2.83 | 58.35 | 25.71 | 0.25 | 2.35 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.39 | 4.72 | 0.13 | 0.65 | 0.28 | 9.23 | 3.47 | 63.34 | 26.52 | 0.25 | 1.77 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.49 | 4.99 | 0.15 | 0.60 | 0.30 | 10.08 | 3.80 | 56.54 | 26.72 | 0.25 | 2.12 |
| ct_abc_step019999_round_t0.3_k1_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 4.91 | 5.48 | 0.06 | 0.33 | 0.10 | 7.37 | 2.84 | 57.33 | 26.05 | 0.26 | 2.28 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.57 | 5.04 | 0.13 | 0.63 | 0.27 | 10.06 | 3.79 | 55.53 | 28.69 | 0.27 | 2.41 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 4.98 | 5.51 | 0.05 | 0.37 | 0.10 | 7.34 | 2.84 | 57.09 | 27.90 | 0.28 | 2.55 |
| ct_abc_step019999_round_t0.3_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.39 | 4.85 | 0.12 | 0.73 | 0.29 | 9.10 | 3.44 | 61.62 | 30.73 | 0.29 | 2.13 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.43 | 5.71 | 0.13 | 0.72 | 0.33 | 10.01 | 3.77 | 56.64 | 30.31 | 0.28 | 2.43 |
| ct_abc_step019999_round_t0.3_k2_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 4.98 | 5.60 | 0.06 | 0.37 | 0.11 | 7.48 | 2.84 | 57.23 | 28.32 | 0.27 | 2.41 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.42 | 4.80 | 0.13 | 0.66 | 0.29 | 8.20 | 3.10 | 54.10 | 27.75 | 0.25 | 2.48 |
| ct_abc_step019999_round_t0.3_ls1.11111_k1_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.06 | 4.27 | 0.13 | 0.72 | 0.28 | 9.16 | 3.45 | 60.77 | 27.38 | 0.25 | 1.76 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.47 | 5.08 | 0.11 | 0.74 | 0.28 | 8.08 | 3.08 | 52.42 | 31.19 | 0.29 | 2.89 |
| ct_abc_step019999_round_t0.3_ls1.11111_k2_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.08 | 4.34 | 0.13 | 0.77 | 0.29 | 9.09 | 3.45 | 59.39 | 30.88 | 0.28 | 2.03 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.44 | 5.09 | 0.11 | 0.80 | 0.29 | 8.11 | 3.07 | 52.39 | 31.43 | 0.29 | 2.84 |
| ct_abc_step019999_round_t0.3_ls1.11111_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.08 | 4.30 | 0.12 | 0.77 | 0.28 | 9.05 | 3.45 | 59.82 | 31.30 | 0.29 | 2.04 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.58 | 5.03 | 0.12 | 0.64 | 0.27 | 10.08 | 3.80 | 55.37 | 29.26 | 0.28 | 2.42 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.01 | 5.51 | 0.05 | 0.36 | 0.09 | 7.33 | 2.84 | 57.34 | 28.39 | 0.28 | 2.54 |
| ct_abc_step019999_round_t0.3_sc_hifigan_ft_idaudio_hn1414 (ID + audio mẫu) | Audiobook | 3.41 | 4.85 | 0.12 | 0.72 | 0.29 | 9.12 | 3.45 | 62.14 | 30.98 | 0.29 | 2.12 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.43 | 5.69 | 0.13 | 0.74 | 0.32 | 9.92 | 3.75 | 54.65 | 29.92 | 0.28 | 2.42 |
| ct_abc_step019999_round_t0.3_sc_the_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.03 | 5.61 | 0.05 | 0.34 | 0.10 | 7.51 | 2.85 | 57.38 | 27.72 | 0.27 | 2.45 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

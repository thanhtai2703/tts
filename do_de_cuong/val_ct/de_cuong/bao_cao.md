# Chỉ số đánh giá theo đề cương — `/content/drive/MyDrive/colab_de_cuong/ket_qua/val_ct`

- Ngày: 2026-11-18 09:12 · thiết bị: Tesla T4
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 1600 / 1600 file; âm tiết có F0-RMSE: 61717 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 200 | 3.7 ± 0.4 | 8.1 ± 0.9 | 0.85 ± 0.04 | 0.973 ± 0.001 | 100.0 | 2.13 ± 0.04 | 96.0 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.58 ± 0.23 | 0.56 | 1.00 | — |
| ct_a_step009999_round_t0.3 (chỉ ID) | 200 | 3.8 ± 0.5 | 8.7 ± 1.0 | 2.17 ± 0.08 | 0.727 ± 0.009 | 100.0 | 2.25 ± 0.04 | 62.0 | 5.00 ± 0.08 | 0.79 ± 0.01 | 3.27 ± 0.23 | 0.29 | 0.71 | 0.037 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 200 | 3.0 ± 0.4 | 6.4 ± 0.8 | 2.16 ± 0.09 | 0.701 ± 0.010 | 100.0 | 2.42 ± 0.05 | 69.0 | 4.95 ± 0.09 | 0.80 ± 0.01 | 3.17 ± 0.23 | 0.30 | 0.69 | 0.037 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 200 | 4.9 ± 0.6 | 10.3 ± 1.2 | 2.14 ± 0.08 | 0.740 ± 0.009 | 100.0 | 2.27 ± 0.04 | 83.5 | 4.22 ± 0.10 | 0.94 ± 0.01 | 3.62 ± 0.23 | 0.51 | 0.79 | 0.035 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 200 | 4.0 ± 0.5 | 8.5 ± 1.0 | 2.21 ± 0.09 | 0.715 ± 0.010 | 100.0 | 2.36 ± 0.03 | 84.5 | 4.36 ± 0.11 | 0.91 ± 0.01 | 3.60 ± 0.21 | 0.47 | 0.78 | 0.036 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 200 | 4.8 ± 0.6 | 10.6 ± 1.2 | 2.10 ± 0.08 | 0.748 ± 0.009 | 100.0 | 2.27 ± 0.04 | 91.5 | 4.03 ± 0.11 | 0.99 ± 0.02 | 3.90 ± 0.22 | 0.57 | 0.85 | 0.035 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 200 | 3.5 ± 0.5 | 7.4 ± 0.9 | 2.18 ± 0.09 | 0.711 ± 0.010 | 100.0 | 2.36 ± 0.03 | 88.5 | 4.12 ± 0.11 | 0.97 ± 0.02 | 3.83 ± 0.23 | 0.55 | 0.83 | 0.035 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 120 | 4.6 ± 0.5 | 11.0 ± 1.1 | 1.02 ± 0.06 | 0.972 ± 0.001 | 93.3 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.92 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 80 | 2.4 ± 0.7 | 3.8 ± 0.8 | 0.61 ± 0.02 | 0.974 ± 0.001 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 4.08 ± 0.34 | 0.33 |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 120 | 4.7 ± 0.6 | 11.6 ± 1.3 | 2.42 ± 0.09 | 0.747 ± 0.011 | 36.7 | 4.57 ± 0.05 | 0.74 ± 0.01 | 4.11 ± 0.27 | 0.30 |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 80 | 2.5 ± 0.7 | 4.4 ± 1.0 | 1.79 ± 0.12 | 0.696 ± 0.012 | 100.0 | 5.64 ± 0.06 | 0.87 ± 0.01 | 2.01 ± 0.22 | 0.26 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.3 ± 0.5 | 7.8 ± 1.1 | 2.37 ± 0.10 | 0.718 ± 0.013 | 48.3 | 4.47 ± 0.06 | 0.76 ± 0.01 | 4.03 ± 0.27 | 0.31 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 80 | 2.6 ± 0.6 | 4.3 ± 0.8 | 1.85 ± 0.14 | 0.676 ± 0.013 | 100.0 | 5.67 ± 0.06 | 0.86 ± 0.01 | 1.89 ± 0.20 | 0.26 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 120 | 6.2 ± 0.7 | 14.1 ± 1.5 | 2.34 ± 0.09 | 0.761 ± 0.010 | 73.3 | 3.69 ± 0.07 | 0.92 ± 0.02 | 4.10 ± 0.29 | 0.59 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 80 | 2.9 ± 1.0 | 4.7 ± 1.2 | 1.83 ± 0.12 | 0.708 ± 0.013 | 98.8 | 5.01 ± 0.07 | 0.98 ± 0.02 | 2.91 ± 0.33 | 0.36 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 120 | 4.9 ± 0.6 | 11.5 ± 1.4 | 2.48 ± 0.11 | 0.726 ± 0.013 | 74.2 | 3.81 ± 0.08 | 0.90 ± 0.02 | 4.09 ± 0.28 | 0.53 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 80 | 2.6 ± 0.8 | 4.1 ± 1.0 | 1.81 ± 0.12 | 0.698 ± 0.012 | 100.0 | 5.20 ± 0.07 | 0.94 ± 0.01 | 2.86 ± 0.27 | 0.34 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 120 | 6.2 ± 0.7 | 14.5 ± 1.5 | 2.29 ± 0.09 | 0.768 ± 0.010 | 86.7 | 3.47 ± 0.07 | 0.99 ± 0.03 | 4.34 ± 0.28 | 0.67 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 80 | 2.8 ± 0.8 | 4.8 ± 1.0 | 1.81 ± 0.11 | 0.718 ± 0.013 | 98.8 | 4.87 ± 0.07 | 1.00 ± 0.01 | 3.25 ± 0.28 | 0.38 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 120 | 4.2 ± 0.6 | 9.7 ± 1.2 | 2.42 ± 0.10 | 0.724 ± 0.014 | 80.8 | 3.54 ± 0.07 | 0.96 ± 0.02 | 4.42 ± 0.29 | 0.63 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 80 | 2.3 ± 0.7 | 3.9 ± 0.9 | 1.82 ± 0.12 | 0.691 ± 0.012 | 100.0 | 4.98 ± 0.06 | 0.98 ± 0.01 | 2.95 ± 0.28 | 0.37 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 0.70 (n 1265) | 1.06 (n 934) | 0.97 (n 954) | 1.30 (n 360) | 1.34 (n 248) | 1.15 (n 526) |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 0.48 (n 1356) | 0.51 (n 796) | 0.60 (n 1045) | 0.70 (n 436) | 0.81 (n 142) | 0.85 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder) | (tất cả) | 0.59 (n 2621) | 0.81 (n 1730) | 0.78 (n 1999) | 0.97 (n 796) | 1.15 (n 390) | 0.97 (n 1339) |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 2.31 (n 1263) | 2.06 (n 932) | 2.57 (n 935) | 2.35 (n 358) | 3.02 (n 237) | 2.27 (n 522) |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 1.73 (n 1357) | 1.64 (n 799) | 1.78 (n 1040) | 1.77 (n 432) | 2.17 (n 138) | 1.95 (n 803) |
| ct_a_step009999_round_t0.3 (chỉ ID) | (tất cả) | 2.01 (n 2620) | 1.87 (n 1731) | 2.15 (n 1975) | 2.03 (n 790) | 2.71 (n 375) | 2.08 (n 1325) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 2.32 (n 1266) | 1.96 (n 937) | 2.54 (n 935) | 2.28 (n 360) | 3.14 (n 241) | 2.24 (n 527) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.76 (n 1357) | 1.71 (n 785) | 1.82 (n 1034) | 1.82 (n 399) | 2.20 (n 140) | 1.96 (n 773) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 2.03 (n 2623) | 1.85 (n 1722) | 2.16 (n 1969) | 2.04 (n 759) | 2.79 (n 381) | 2.07 (n 1300) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 2.14 (n 1264) | 2.05 (n 929) | 2.59 (n 949) | 2.32 (n 359) | 3.14 (n 229) | 2.23 (n 518) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 1.79 (n 1356) | 1.64 (n 799) | 1.81 (n 1041) | 1.79 (n 435) | 2.21 (n 134) | 1.94 (n 806) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | (tất cả) | 1.96 (n 2620) | 1.86 (n 1728) | 2.18 (n 1990) | 2.03 (n 794) | 2.80 (n 363) | 2.05 (n 1324) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 2.34 (n 1269) | 2.00 (n 932) | 2.78 (n 945) | 2.44 (n 360) | 3.24 (n 237) | 2.23 (n 517) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.71 (n 1360) | 1.62 (n 796) | 1.83 (n 1042) | 1.84 (n 422) | 2.19 (n 138) | 1.95 (n 790) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 2.02 (n 2629) | 1.83 (n 1728) | 2.28 (n 1987) | 2.11 (n 782) | 2.85 (n 375) | 2.06 (n 1307) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 2.14 (n 1264) | 1.95 (n 934) | 2.51 (n 950) | 2.16 (n 361) | 2.89 (n 238) | 2.18 (n 532) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 1.76 (n 1358) | 1.62 (n 797) | 1.81 (n 1041) | 1.76 (n 434) | 2.14 (n 140) | 1.99 (n 801) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | (tất cả) | 1.94 (n 2622) | 1.80 (n 1731) | 2.14 (n 1991) | 1.94 (n 795) | 2.61 (n 378) | 2.06 (n 1333) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 2.30 (n 1268) | 2.03 (n 937) | 2.66 (n 944) | 2.22 (n 362) | 3.09 (n 243) | 2.28 (n 537) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 1.74 (n 1353) | 1.63 (n 779) | 1.82 (n 1037) | 1.83 (n 414) | 2.21 (n 137) | 1.92 (n 784) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | (tất cả) | 2.01 (n 2621) | 1.85 (n 1716) | 2.22 (n 1981) | 2.01 (n 776) | 2.77 (n 380) | 2.07 (n 1321) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 40 | 5.2 ± 3.7 | 10.2 ± 3.9 | — | — | 100.0 | 100.0 | 3.52 ± 0.07 | — | 5.33 ± 0.54 |
| Audio thật (mốc) | hong_nhung | Audiobook | 40 | 4.1 ± 0.7 | 9.2 ± 1.5 | — | — | 100.0 | 85.0 | 3.46 ± 0.09 | — | 4.80 ± 0.39 |
| Audio thật (mốc) | manh_tuan | Audiobook | 40 | 3.3 ± 0.8 | 9.1 ± 2.0 | — | — | 100.0 | 100.0 | 3.17 ± 0.12 | — | 4.70 ± 0.55 |
| Audio thật (mốc) | news_01 | News | 40 | 2.1 ± 0.7 | 3.2 ± 1.0 | — | — | 100.0 | 100.0 | 4.86 ± 0.10 | — | 4.05 ± 0.49 |
| Audio thật (mốc) | news_02 | News | 40 | 2.1 ± 0.6 | 3.6 ± 0.9 | — | — | 100.0 | 100.0 | 4.90 ± 0.10 | — | 4.10 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder) | anh_khoi | Audiobook | 40 | 4.4 ± 0.8 | 10.1 ± 1.7 | 1.15 ± 0.04 | 0.966 ± 0.002 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.40 ± 0.55 |
| Mel thật → HiFi-GAN (mốc vocoder) | hong_nhung | Audiobook | 40 | 4.6 ± 0.8 | 10.4 ± 1.7 | 0.66 ± 0.05 | 0.978 ± 0.002 | 100.0 | 80.0 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.72 ± 0.37 |
| Mel thật → HiFi-GAN (mốc vocoder) | manh_tuan | Audiobook | 40 | 4.9 ± 1.1 | 12.5 ± 2.4 | 1.23 ± 0.07 | 0.973 ± 0.002 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.62 ± 0.58 |
| Mel thật → HiFi-GAN (mốc vocoder) | news_01 | News | 40 | 2.1 ± 0.7 | 3.3 ± 1.0 | 0.64 ± 0.03 | 0.976 ± 0.002 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 4.00 ± 0.48 |
| Mel thật → HiFi-GAN (mốc vocoder) | news_02 | News | 40 | 2.7 ± 1.1 | 4.3 ± 1.2 | 0.58 ± 0.04 | 0.971 ± 0.002 | 100.0 | 100.0 | 4.90 ± 0.10 | 1.00 ± 0.00 | 4.15 ± 0.48 |
| ct_a_step009999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 40 | 5.9 ± 0.8 | 13.9 ± 1.7 | 2.35 ± 0.16 | 0.747 ± 0.020 | 100.0 | 32.5 | 4.47 ± 0.05 | 0.79 ± 0.01 | 4.30 ± 0.52 |
| ct_a_step009999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 40 | 3.5 ± 0.8 | 8.1 ± 1.6 | 2.14 ± 0.12 | 0.722 ± 0.020 | 100.0 | 10.0 | 4.70 ± 0.09 | 0.74 ± 0.02 | 4.53 ± 0.38 |
| ct_a_step009999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 40 | 4.8 ± 1.1 | 12.8 ± 2.8 | 2.76 ± 0.14 | 0.772 ± 0.016 | 100.0 | 67.5 | 4.53 ± 0.08 | 0.70 ± 0.02 | 3.50 ± 0.46 |
| ct_a_step009999_round_t0.3 (chỉ ID) | news_01 | News | 40 | 2.6 ± 1.2 | 4.5 ± 1.6 | 2.10 ± 0.18 | 0.721 ± 0.015 | 100.0 | 100.0 | 5.62 ± 0.09 | 0.86 ± 0.02 | 1.90 ± 0.27 |
| ct_a_step009999_round_t0.3 (chỉ ID) | news_02 | News | 40 | 2.4 ± 0.7 | 4.3 ± 1.2 | 1.48 ± 0.05 | 0.671 ± 0.014 | 100.0 | 100.0 | 5.66 ± 0.08 | 0.87 ± 0.01 | 2.12 ± 0.34 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 5.3 ± 0.9 | 12.1 ± 2.1 | 2.08 ± 0.16 | 0.761 ± 0.020 | 100.0 | 75.0 | 4.46 ± 0.06 | 0.79 ± 0.01 | 4.30 ± 0.53 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.7 ± 0.6 | 6.7 ± 1.3 | 2.23 ± 0.12 | 0.696 ± 0.017 | 100.0 | 2.5 | 4.76 ± 0.06 | 0.73 ± 0.02 | 4.35 ± 0.37 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.8 ± 0.7 | 4.7 ± 1.6 | 2.82 ± 0.11 | 0.698 ± 0.024 | 100.0 | 67.5 | 4.18 ± 0.07 | 0.76 ± 0.03 | 3.42 ± 0.46 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.3 ± 0.9 | 4.2 ± 1.4 | 2.21 ± 0.21 | 0.685 ± 0.020 | 100.0 | 100.0 | 5.61 ± 0.09 | 0.87 ± 0.02 | 1.85 ± 0.24 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.8 ± 0.7 | 4.4 ± 1.0 | 1.48 ± 0.04 | 0.667 ± 0.016 | 100.0 | 100.0 | 5.73 ± 0.07 | 0.86 ± 0.01 | 1.93 ± 0.33 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 40 | 6.9 ± 1.1 | 15.3 ± 2.4 | 2.12 ± 0.15 | 0.778 ± 0.015 | 100.0 | 90.0 | 3.75 ± 0.07 | 0.94 ± 0.03 | 4.15 ± 0.53 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 40 | 6.3 ± 1.2 | 13.7 ± 2.3 | 2.24 ± 0.12 | 0.740 ± 0.020 | 100.0 | 40.0 | 3.77 ± 0.13 | 0.93 ± 0.03 | 4.30 ± 0.39 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 40 | 5.5 ± 1.2 | 13.2 ± 2.9 | 2.66 ± 0.14 | 0.764 ± 0.015 | 100.0 | 90.0 | 3.55 ± 0.14 | 0.90 ± 0.04 | 3.85 ± 0.57 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | news_01 | News | 40 | 2.2 ± 0.7 | 3.9 ± 1.2 | 2.19 ± 0.19 | 0.746 ± 0.015 | 100.0 | 97.5 | 4.92 ± 0.12 | 0.99 ± 0.03 | 3.00 ± 0.40 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | news_02 | News | 40 | 3.7 ± 1.8 | 5.5 ± 2.0 | 1.48 ± 0.05 | 0.671 ± 0.013 | 100.0 | 100.0 | 5.09 ± 0.06 | 0.96 ± 0.02 | 2.83 ± 0.52 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.7 ± 1.0 | 14.8 ± 2.3 | 2.15 ± 0.18 | 0.785 ± 0.016 | 100.0 | 97.5 | 3.79 ± 0.08 | 0.93 ± 0.02 | 4.53 ± 0.50 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.0 ± 1.1 | 11.2 ± 2.1 | 2.30 ± 0.14 | 0.691 ± 0.019 | 100.0 | 27.5 | 4.18 ± 0.11 | 0.83 ± 0.03 | 3.92 ± 0.39 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 3.1 ± 0.9 | 8.4 ± 2.3 | 3.00 ± 0.13 | 0.703 ± 0.023 | 100.0 | 97.5 | 3.46 ± 0.10 | 0.92 ± 0.04 | 3.83 ± 0.51 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.8 ± 1.4 | 4.4 ± 1.6 | 2.13 ± 0.19 | 0.707 ± 0.020 | 100.0 | 100.0 | 5.16 ± 0.11 | 0.94 ± 0.02 | 2.85 ± 0.39 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.4 ± 0.8 | 3.9 ± 1.2 | 1.48 ± 0.06 | 0.689 ± 0.014 | 100.0 | 100.0 | 5.24 ± 0.08 | 0.94 ± 0.02 | 2.88 ± 0.39 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | anh_khoi | Audiobook | 40 | 6.0 ± 0.9 | 13.3 ± 2.0 | 2.04 ± 0.15 | 0.774 ± 0.016 | 100.0 | 97.5 | 3.60 ± 0.10 | 0.98 ± 0.03 | 4.50 ± 0.51 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | hong_nhung | Audiobook | 40 | 5.4 ± 1.0 | 12.5 ± 2.4 | 2.17 ± 0.10 | 0.740 ± 0.019 | 100.0 | 67.5 | 3.49 ± 0.12 | 1.01 ± 0.05 | 4.42 ± 0.38 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | manh_tuan | Audiobook | 40 | 7.3 ± 1.5 | 17.6 ± 3.1 | 2.65 ± 0.12 | 0.789 ± 0.014 | 100.0 | 95.0 | 3.33 ± 0.15 | 0.97 ± 0.05 | 4.10 ± 0.56 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_01 | News | 40 | 2.8 ± 1.1 | 4.7 ± 1.4 | 2.11 ± 0.17 | 0.749 ± 0.016 | 100.0 | 97.5 | 4.92 ± 0.11 | 0.99 ± 0.02 | 3.17 ± 0.34 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | news_02 | News | 40 | 2.8 ± 1.1 | 4.9 ± 1.3 | 1.52 ± 0.06 | 0.688 ± 0.015 | 100.0 | 100.0 | 4.81 ± 0.08 | 1.02 ± 0.02 | 3.33 ± 0.45 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 5.7 ± 1.0 | 12.5 ± 2.3 | 2.06 ± 0.16 | 0.773 ± 0.017 | 100.0 | 100.0 | 3.56 ± 0.09 | 0.99 ± 0.02 | 5.00 ± 0.56 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 4.0 ± 0.9 | 9.7 ± 1.9 | 2.28 ± 0.12 | 0.696 ± 0.020 | 100.0 | 42.5 | 3.79 ± 0.11 | 0.92 ± 0.04 | 4.08 ± 0.34 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.9 ± 0.8 | 7.0 ± 1.8 | 2.94 ± 0.13 | 0.701 ± 0.025 | 100.0 | 100.0 | 3.28 ± 0.12 | 0.98 ± 0.05 | 4.17 ± 0.53 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.9 ± 1.2 | 4.6 ± 1.6 | 2.13 ± 0.20 | 0.696 ± 0.020 | 100.0 | 100.0 | 5.02 ± 0.10 | 0.97 ± 0.02 | 3.10 ± 0.39 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | news_02 | News | 40 | 1.7 ± 0.4 | 3.3 ± 0.8 | 1.50 ± 0.05 | 0.685 ± 0.015 | 100.0 | 100.0 | 4.94 ± 0.08 | 0.99 ± 0.02 | 2.80 ± 0.41 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.62 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.38 | 3.94 | 52.53 | 29.80 | 0.28 | 2.45 |
| Mel thật → HiFi-GAN (mốc vocoder) | News | 4.88 | 5.51 | 0.07 | 0.34 | 0.11 | 7.22 | 2.75 | 52.89 | 30.71 | 0.30 | 2.83 |
| ct_a_step009999_round_t0.3 (chỉ ID) | Audiobook | 4.57 | 5.41 | 0.11 | 0.31 | 0.16 | 10.31 | 3.90 | 57.90 | 23.97 | 0.24 | 2.24 |
| ct_a_step009999_round_t0.3 (chỉ ID) | News | 5.64 | 5.94 | 0.03 | 0.25 | 0.05 | 7.25 | 2.78 | 61.92 | 26.15 | 0.25 | 3.01 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 4.47 | 5.30 | 0.11 | 0.32 | 0.16 | 9.87 | 3.77 | 55.39 | 24.77 | 0.25 | 2.14 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 5.67 | 5.95 | 0.03 | 0.25 | 0.05 | 7.37 | 2.78 | 63.68 | 26.19 | 0.25 | 2.45 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | Audiobook | 3.69 | 4.87 | 0.11 | 0.59 | 0.24 | 9.77 | 3.76 | 53.30 | 28.93 | 0.28 | 2.57 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | News | 5.01 | 5.49 | 0.05 | 0.35 | 0.09 | 7.34 | 2.79 | 56.89 | 27.91 | 0.27 | 3.36 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 4.95 | 0.11 | 0.54 | 0.23 | 9.63 | 3.68 | 52.60 | 27.78 | 0.27 | 2.40 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | News | 5.20 | 5.70 | 0.05 | 0.34 | 0.09 | 7.18 | 2.75 | 60.00 | 27.59 | 0.27 | 2.68 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | Audiobook | 3.47 | 4.88 | 0.12 | 0.69 | 0.28 | 9.44 | 3.62 | 51.82 | 28.67 | 0.28 | 2.49 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | News | 4.87 | 5.43 | 0.06 | 0.38 | 0.10 | 7.51 | 2.87 | 58.73 | 28.76 | 0.28 | 3.03 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | Audiobook | 3.54 | 4.98 | 0.13 | 0.67 | 0.28 | 9.41 | 3.59 | 51.36 | 28.79 | 0.28 | 2.42 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | News | 4.98 | 5.50 | 0.05 | 0.38 | 0.09 | 7.47 | 2.82 | 59.55 | 28.63 | 0.28 | 2.55 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

# Chỉ số đánh giá theo đề cương — `/root/so_vocoder`

- Ngày: 2026-11-19 11:45 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 2200 / 2200 file; âm tiết có F0-RMSE: 88112 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | 200 | 5.3 ± 0.6 | 11.5 ± 1.4 | 1.52 ± 0.12 | 0.849 ± 0.007 | 100.0 | 1.50 ± 0.03 | 94.0 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.56 ± 0.24 | 0.55 | 0.99 | — |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | 200 | 5.0 ± 0.5 | 10.9 ± 1.2 | 1.21 ± 0.07 | 0.855 ± 0.006 | 100.0 | 1.58 ± 0.03 | 95.0 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.53 ± 0.23 | 0.56 | 0.99 | — |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | 200 | 3.7 ± 0.4 | 8.1 ± 0.9 | 0.85 ± 0.04 | 0.973 ± 0.001 | 100.0 | 2.13 ± 0.04 | 95.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.58 ± 0.23 | 0.56 | 1.00 | — |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | 200 | 4.2 ± 0.5 | 9.2 ± 1.1 | 0.89 ± 0.04 | 0.897 ± 0.004 | 100.0 | 2.19 ± 0.04 | 95.0 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.59 ± 0.23 | 0.56 | 1.00 | — |
| ft025k_idaudio (ID + audio mẫu) | 200 | 4.7 ± 0.5 | 9.7 ± 1.0 | 2.32 ± 0.10 | 0.811 ± 0.008 | 100.0 | 2.08 ± 0.04 | 85.5 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.83 ± 0.24 | 0.52 | 0.83 | — |
| ft050k_idaudio (ID + audio mẫu) | 200 | 4.2 ± 0.5 | 8.8 ± 0.9 | 2.25 ± 0.09 | 0.811 ± 0.010 | 100.0 | 2.20 ± 0.05 | 87.0 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.85 ± 0.23 | 0.52 | 0.84 | — |
| ftcuoi_idaudio (ID + audio mẫu) | 200 | 4.4 ± 0.5 | 9.1 ± 0.9 | 2.21 ± 0.09 | 0.817 ± 0.011 | 100.0 | 2.22 ± 0.05 | 88.0 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.92 ± 0.23 | 0.52 | 0.85 | — |
| univ_idaudio (ID + audio mẫu) | 200 | 3.8 ± 0.5 | 8.1 ± 0.9 | 2.18 ± 0.09 | 0.710 ± 0.010 | 100.0 | 2.36 ± 0.04 | 88.5 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.91 ± 0.23 | 0.52 | 0.85 | — |
| univ_kr0.02_idaudio (ID + audio mẫu) | 200 | 4.6 ± 0.6 | 9.3 ± 1.1 | 2.19 ± 0.09 | 0.718 ± 0.012 | 100.0 | 2.45 ± 0.03 | 87.5 | 4.15 ± 0.11 | 0.96 ± 0.01 | 3.90 ± 0.23 | 0.52 | 0.85 | — |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | Audiobook | 120 | 7.2 ± 0.8 | 16.4 ± 1.8 | 1.93 ± 0.15 | 0.848 ± 0.009 | 90.0 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.91 ± 0.31 | 0.67 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.7 | 0.91 ± 0.06 | 0.849 ± 0.009 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 4.04 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | Audiobook | 120 | 6.7 ± 0.8 | 15.3 ± 1.5 | 1.69 ± 0.13 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | Audiobook | 120 | 6.6 ± 0.7 | 15.2 ± 1.5 | 1.46 ± 0.10 | 0.861 ± 0.008 | 91.7 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.88 ± 0.29 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | News | 80 | 2.7 ± 0.5 | 4.6 ± 0.8 | 0.83 ± 0.03 | 0.845 ± 0.007 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 4.01 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | Audiobook | 120 | 4.6 ± 0.5 | 10.9 ± 1.1 | 1.02 ± 0.05 | 0.973 ± 0.001 | 92.5 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.92 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | News | 80 | 2.4 ± 0.7 | 3.8 ± 0.8 | 0.61 ± 0.02 | 0.973 ± 0.002 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | Audiobook | 120 | 5.4 ± 0.6 | 12.8 ± 1.3 | 1.03 ± 0.05 | 0.894 ± 0.005 | 91.7 | 3.39 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | News | 80 | 2.5 ± 0.7 | 3.9 ± 0.8 | 0.66 ± 0.03 | 0.902 ± 0.005 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 4.08 ± 0.34 | 0.34 |
| ft025k_idaudio (ID + audio mẫu) | Audiobook | 120 | 5.6 ± 0.6 | 12.3 ± 1.2 | 2.58 ± 0.12 | 0.809 ± 0.012 | 75.8 | 3.59 ± 0.07 | 0.95 ± 0.02 | 4.40 ± 0.30 | 0.59 |
| ft025k_idaudio (ID + audio mẫu) | News | 80 | 3.5 ± 0.9 | 5.9 ± 1.3 | 1.93 ± 0.13 | 0.814 ± 0.011 | 100.0 | 4.99 ± 0.06 | 0.98 ± 0.01 | 2.98 ± 0.30 | 0.36 |
| ft050k_idaudio (ID + audio mẫu) | Audiobook | 120 | 4.8 ± 0.6 | 10.8 ± 1.2 | 2.50 ± 0.11 | 0.805 ± 0.015 | 78.3 | 3.59 ± 0.07 | 0.95 ± 0.02 | 4.40 ± 0.29 | 0.60 |
| ft050k_idaudio (ID + audio mẫu) | News | 80 | 3.4 ± 0.8 | 5.7 ± 1.3 | 1.88 ± 0.13 | 0.819 ± 0.010 | 100.0 | 4.99 ± 0.07 | 0.98 ± 0.01 | 3.01 ± 0.28 | 0.36 |
| ftcuoi_idaudio (ID + audio mẫu) | Audiobook | 120 | 5.3 ± 0.6 | 11.8 ± 1.2 | 2.44 ± 0.11 | 0.803 ± 0.016 | 80.0 | 3.59 ± 0.07 | 0.95 ± 0.02 | 4.51 ± 0.30 | 0.59 |
| ftcuoi_idaudio (ID + audio mẫu) | News | 80 | 3.0 ± 0.7 | 5.1 ± 1.1 | 1.86 ± 0.13 | 0.837 ± 0.011 | 100.0 | 4.99 ± 0.07 | 0.98 ± 0.01 | 3.05 ± 0.28 | 0.36 |
| univ_idaudio (ID + audio mẫu) | Audiobook | 120 | 4.6 ± 0.6 | 10.7 ± 1.2 | 2.42 ± 0.10 | 0.723 ± 0.013 | 80.8 | 3.59 ± 0.07 | 0.95 ± 0.02 | 4.48 ± 0.30 | 0.59 |
| univ_idaudio (ID + audio mẫu) | News | 80 | 2.5 ± 0.6 | 4.2 ± 0.9 | 1.83 ± 0.12 | 0.691 ± 0.013 | 100.0 | 4.99 ± 0.06 | 0.98 ± 0.01 | 3.05 ± 0.29 | 0.36 |
| univ_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 120 | 5.7 ± 0.8 | 12.4 ± 1.5 | 2.43 ± 0.10 | 0.708 ± 0.017 | 79.2 | 3.59 ± 0.07 | 0.95 ± 0.02 | 4.46 ± 0.30 | 0.59 |
| univ_kr0.02_idaudio (ID + audio mẫu) | News | 80 | 2.9 ± 0.7 | 4.7 ± 1.0 | 1.85 ± 0.12 | 0.733 ± 0.013 | 100.0 | 4.99 ± 0.07 | 0.98 ± 0.01 | 3.08 ± 0.28 | 0.37 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | Audiobook | 1.34 (n 1228) | 1.55 (n 849) | 2.19 (n 931) | 1.93 (n 330) | 2.35 (n 243) | 1.89 (n 479) |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | News | 0.71 (n 1356) | 0.76 (n 797) | 0.92 (n 1047) | 1.10 (n 435) | 1.08 (n 142) | 1.22 (n 812) |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | (tất cả) | 1.01 (n 2584) | 1.17 (n 1646) | 1.52 (n 1978) | 1.46 (n 765) | 1.88 (n 385) | 1.47 (n 1291) |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.98 (n 941) | 1.64 (n 354) | 2.00 (n 246) | 1.55 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | News | 0.71 (n 1354) | 0.75 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1987) | 1.28 (n 787) | 1.64 (n 388) | 1.32 (n 1308) |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | Audiobook | 1.17 (n 1262) | 1.20 (n 909) | 1.71 (n 948) | 1.50 (n 355) | 1.75 (n 248) | 1.32 (n 508) |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | News | 0.67 (n 1354) | 0.70 (n 797) | 0.81 (n 1045) | 0.91 (n 433) | 1.05 (n 140) | 1.11 (n 811) |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | (tất cả) | 0.91 (n 2616) | 0.97 (n 1706) | 1.24 (n 1993) | 1.18 (n 788) | 1.50 (n 388) | 1.19 (n 1319) |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | Audiobook | 0.70 (n 1265) | 1.06 (n 933) | 0.97 (n 954) | 1.31 (n 360) | 1.35 (n 249) | 1.13 (n 525) |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | News | 0.48 (n 1356) | 0.51 (n 796) | 0.61 (n 1045) | 0.70 (n 436) | 0.81 (n 142) | 0.85 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | (tất cả) | 0.59 (n 2621) | 0.81 (n 1729) | 0.78 (n 1999) | 0.97 (n 796) | 1.16 (n 391) | 0.96 (n 1338) |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | Audiobook | 0.72 (n 1265) | 1.07 (n 929) | 1.00 (n 957) | 1.33 (n 360) | 1.34 (n 248) | 1.19 (n 525) |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | News | 0.52 (n 1355) | 0.55 (n 796) | 0.68 (n 1038) | 0.73 (n 434) | 0.91 (n 142) | 0.93 (n 808) |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | (tất cả) | 0.62 (n 2620) | 0.83 (n 1725) | 0.83 (n 1995) | 1.00 (n 794) | 1.18 (n 390) | 1.03 (n 1333) |
| ft025k_idaudio (ID + audio mẫu) | Audiobook | 2.39 (n 1266) | 2.04 (n 929) | 3.00 (n 947) | 2.29 (n 362) | 3.18 (n 248) | 2.29 (n 518) |
| ft025k_idaudio (ID + audio mẫu) | News | 1.78 (n 1355) | 1.76 (n 789) | 1.88 (n 1046) | 2.16 (n 423) | 2.35 (n 142) | 2.12 (n 809) |
| ft025k_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 2621) | 1.91 (n 1718) | 2.41 (n 1993) | 2.22 (n 785) | 2.88 (n 390) | 2.19 (n 1327) |
| ft050k_idaudio (ID + audio mẫu) | Audiobook | 2.37 (n 1266) | 2.00 (n 937) | 2.88 (n 948) | 2.25 (n 363) | 2.92 (n 250) | 2.24 (n 522) |
| ft050k_idaudio (ID + audio mẫu) | News | 1.78 (n 1356) | 1.71 (n 793) | 1.85 (n 1046) | 1.91 (n 427) | 2.28 (n 143) | 2.05 (n 807) |
| ft050k_idaudio (ID + audio mẫu) | (tất cả) | 2.07 (n 2622) | 1.87 (n 1730) | 2.34 (n 1994) | 2.06 (n 790) | 2.69 (n 393) | 2.12 (n 1329) |
| ftcuoi_idaudio (ID + audio mẫu) | Audiobook | 2.35 (n 1268) | 1.97 (n 933) | 2.75 (n 952) | 2.19 (n 365) | 2.84 (n 249) | 2.22 (n 529) |
| ftcuoi_idaudio (ID + audio mẫu) | News | 1.77 (n 1354) | 1.68 (n 791) | 1.84 (n 1045) | 1.85 (n 423) | 2.29 (n 143) | 2.02 (n 806) |
| ftcuoi_idaudio (ID + audio mẫu) | (tất cả) | 2.05 (n 2622) | 1.84 (n 1724) | 2.27 (n 1997) | 2.01 (n 788) | 2.64 (n 392) | 2.09 (n 1335) |
| univ_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 1269) | 2.02 (n 938) | 2.65 (n 942) | 2.24 (n 366) | 2.97 (n 243) | 2.23 (n 528) |
| univ_idaudio (ID + audio mẫu) | News | 1.77 (n 1349) | 1.64 (n 781) | 1.86 (n 1038) | 1.77 (n 416) | 2.22 (n 138) | 1.95 (n 789) |
| univ_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2618) | 1.85 (n 1719) | 2.24 (n 1980) | 1.99 (n 782) | 2.70 (n 381) | 2.06 (n 1317) |
| univ_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 1268) | 2.05 (n 938) | 2.67 (n 947) | 2.25 (n 365) | 2.98 (n 244) | 2.22 (n 529) |
| univ_kr0.02_idaudio (ID + audio mẫu) | News | 1.78 (n 1349) | 1.65 (n 781) | 1.86 (n 1040) | 1.79 (n 417) | 2.28 (n 139) | 1.98 (n 788) |
| univ_kr0.02_idaudio (ID + audio mẫu) | (tất cả) | 2.05 (n 2617) | 1.87 (n 1719) | 2.25 (n 1987) | 2.01 (n 782) | 2.73 (n 383) | 2.07 (n 1317) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 40 | 5.2 ± 3.7 | 10.2 ± 3.9 | — | — | 100.0 | 100.0 | 3.52 ± 0.07 | — | 5.33 ± 0.54 |
| Audio thật (mốc) | hong_nhung | Audiobook | 40 | 4.1 ± 0.7 | 9.2 ± 1.5 | — | — | 100.0 | 85.0 | 3.46 ± 0.09 | — | 4.80 ± 0.39 |
| Audio thật (mốc) | manh_tuan | Audiobook | 40 | 3.3 ± 0.8 | 9.1 ± 2.0 | — | — | 100.0 | 100.0 | 3.17 ± 0.12 | — | 4.70 ± 0.55 |
| Audio thật (mốc) | news_01 | News | 40 | 2.1 ± 0.7 | 3.2 ± 1.0 | — | — | 100.0 | 100.0 | 4.86 ± 0.10 | — | 4.05 ± 0.49 |
| Audio thật (mốc) | news_02 | News | 40 | 2.1 ± 0.6 | 3.6 ± 0.9 | — | — | 100.0 | 100.0 | 4.90 ± 0.10 | — | 4.10 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | anh_khoi | Audiobook | 40 | 6.2 ± 1.1 | 13.0 ± 1.9 | 2.01 ± 0.11 | 0.889 ± 0.007 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.20 ± 0.54 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | hong_nhung | Audiobook | 40 | 6.5 ± 1.1 | 13.9 ± 2.1 | 1.02 ± 0.06 | 0.830 ± 0.013 | 100.0 | 70.0 | 3.47 ± 0.09 | 1.00 ± 0.00 | 4.97 ± 0.50 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | manh_tuan | Audiobook | 40 | 9.0 ± 1.8 | 22.2 ± 4.1 | 2.75 ± 0.23 | 0.825 ± 0.018 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.55 ± 0.58 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | news_01 | News | 40 | 2.3 ± 0.7 | 3.7 ± 1.0 | 1.14 ± 0.05 | 0.878 ± 0.009 | 100.0 | 100.0 | 4.86 ± 0.10 | 1.00 ± 0.00 | 4.03 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | news_02 | News | 40 | 2.6 ± 0.6 | 4.7 ± 1.0 | 0.68 ± 0.03 | 0.821 ± 0.008 | 100.0 | 100.0 | 4.90 ± 0.09 | 1.00 ± 0.00 | 4.05 ± 0.48 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | anh_khoi | Audiobook | 40 | 5.6 ± 1.2 | 13.0 ± 2.3 | 1.65 ± 0.12 | 0.896 ± 0.007 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.28 ± 0.53 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | hong_nhung | Audiobook | 40 | 6.8 ± 1.1 | 14.1 ± 2.0 | 0.98 ± 0.06 | 0.803 ± 0.012 | 100.0 | 72.5 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.85 ± 0.39 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | manh_tuan | Audiobook | 40 | 7.8 ± 1.6 | 18.7 ± 3.1 | 2.43 ± 0.15 | 0.847 ± 0.015 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.67 ± 0.59 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | news_01 | News | 40 | 2.3 ± 0.8 | 3.7 ± 1.2 | 1.04 ± 0.04 | 0.838 ± 0.011 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 3.92 ± 0.46 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | news_02 | News | 40 | 2.7 ± 0.7 | 4.7 ± 1.1 | 0.71 ± 0.04 | 0.806 ± 0.010 | 100.0 | 100.0 | 4.90 ± 0.09 | 1.00 ± 0.00 | 4.05 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | anh_khoi | Audiobook | 40 | 5.7 ± 1.0 | 13.2 ± 2.4 | 1.50 ± 0.09 | 0.908 ± 0.006 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.28 ± 0.52 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | hong_nhung | Audiobook | 40 | 6.7 ± 1.2 | 14.2 ± 2.2 | 0.89 ± 0.06 | 0.830 ± 0.008 | 100.0 | 75.0 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.80 ± 0.37 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | manh_tuan | Audiobook | 40 | 7.4 ± 1.5 | 18.2 ± 3.1 | 1.99 ± 0.12 | 0.846 ± 0.015 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.55 ± 0.59 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | news_01 | News | 40 | 2.6 ± 0.8 | 4.2 ± 1.2 | 0.93 ± 0.04 | 0.861 ± 0.009 | 100.0 | 100.0 | 4.86 ± 0.10 | 1.00 ± 0.00 | 4.00 ± 0.49 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | news_02 | News | 40 | 2.9 ± 0.7 | 4.9 ± 1.0 | 0.72 ± 0.03 | 0.829 ± 0.009 | 100.0 | 100.0 | 4.90 ± 0.10 | 1.00 ± 0.00 | 4.03 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | anh_khoi | Audiobook | 40 | 4.3 ± 0.8 | 10.0 ± 1.7 | 1.15 ± 0.04 | 0.966 ± 0.002 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.40 ± 0.55 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | hong_nhung | Audiobook | 40 | 4.6 ± 0.8 | 10.4 ± 1.7 | 0.67 ± 0.05 | 0.978 ± 0.002 | 100.0 | 77.5 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.72 ± 0.37 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | manh_tuan | Audiobook | 40 | 4.9 ± 1.1 | 12.3 ± 2.3 | 1.23 ± 0.07 | 0.973 ± 0.002 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.62 ± 0.58 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | news_01 | News | 40 | 2.1 ± 0.7 | 3.3 ± 1.0 | 0.65 ± 0.03 | 0.976 ± 0.002 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 4.00 ± 0.48 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | news_02 | News | 40 | 2.7 ± 1.1 | 4.3 ± 1.2 | 0.58 ± 0.04 | 0.971 ± 0.002 | 100.0 | 100.0 | 4.90 ± 0.10 | 1.00 ± 0.00 | 4.15 ± 0.48 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | anh_khoi | Audiobook | 40 | 5.4 ± 1.0 | 12.4 ± 2.1 | 1.17 ± 0.05 | 0.908 ± 0.006 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.42 ± 0.57 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | hong_nhung | Audiobook | 40 | 5.6 ± 0.9 | 12.1 ± 1.8 | 0.71 ± 0.05 | 0.883 ± 0.011 | 100.0 | 75.0 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.70 ± 0.39 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | manh_tuan | Audiobook | 40 | 5.2 ± 1.2 | 13.8 ± 2.9 | 1.22 ± 0.06 | 0.890 ± 0.006 | 100.0 | 100.0 | 3.17 ± 0.12 | 1.00 ± 0.00 | 4.67 ± 0.58 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | news_01 | News | 40 | 2.6 ± 1.2 | 3.7 ± 1.3 | 0.69 ± 0.03 | 0.897 ± 0.008 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 4.00 ± 0.48 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | news_02 | News | 40 | 2.4 ± 0.7 | 4.0 ± 0.9 | 0.64 ± 0.04 | 0.908 ± 0.007 | 100.0 | 100.0 | 4.90 ± 0.10 | 1.00 ± 0.00 | 4.15 ± 0.48 |
| ft025k_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.0 ± 1.1 | 13.2 ± 2.0 | 2.22 ± 0.16 | 0.863 ± 0.012 | 100.0 | 100.0 | 3.55 ± 0.10 | 0.99 ± 0.03 | 4.95 ± 0.58 |
| ft025k_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.8 ± 1.0 | 12.2 ± 1.9 | 2.26 ± 0.12 | 0.802 ± 0.012 | 100.0 | 30.0 | 3.81 ± 0.11 | 0.91 ± 0.03 | 4.38 ± 0.43 |
| ft025k_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 4.9 ± 1.2 | 11.6 ± 2.6 | 3.26 ± 0.12 | 0.761 ± 0.023 | 100.0 | 97.5 | 3.41 ± 0.11 | 0.93 ± 0.03 | 3.88 ± 0.49 |
| ft025k_idaudio (ID + audio mẫu) | news_01 | News | 40 | 4.2 ± 1.6 | 6.5 ± 2.1 | 2.33 ± 0.18 | 0.822 ± 0.016 | 100.0 | 100.0 | 5.00 ± 0.10 | 0.97 ± 0.02 | 3.15 ± 0.47 |
| ft025k_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.8 ± 0.8 | 5.2 ± 1.4 | 1.53 ± 0.05 | 0.807 ± 0.015 | 100.0 | 100.0 | 4.99 ± 0.08 | 0.98 ± 0.02 | 2.80 ± 0.37 |
| ft050k_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 5.9 ± 1.0 | 13.0 ± 2.1 | 2.13 ± 0.15 | 0.867 ± 0.013 | 100.0 | 100.0 | 3.55 ± 0.10 | 1.00 ± 0.03 | 4.83 ± 0.56 |
| ft050k_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 4.5 ± 1.0 | 9.9 ± 2.0 | 2.23 ± 0.12 | 0.824 ± 0.012 | 100.0 | 35.0 | 3.81 ± 0.11 | 0.91 ± 0.03 | 4.42 ± 0.41 |
| ft050k_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 3.9 ± 0.9 | 9.6 ± 1.9 | 3.16 ± 0.13 | 0.724 ± 0.028 | 100.0 | 100.0 | 3.40 ± 0.11 | 0.94 ± 0.03 | 3.95 ± 0.50 |
| ft050k_idaudio (ID + audio mẫu) | news_01 | News | 40 | 4.0 ± 1.5 | 6.3 ± 2.3 | 2.25 ± 0.19 | 0.826 ± 0.016 | 100.0 | 100.0 | 5.00 ± 0.10 | 0.97 ± 0.02 | 3.12 ± 0.44 |
| ft050k_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.7 ± 0.7 | 5.2 ± 1.2 | 1.51 ± 0.05 | 0.812 ± 0.013 | 100.0 | 100.0 | 4.99 ± 0.08 | 0.98 ± 0.02 | 2.90 ± 0.35 |
| ftcuoi_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.4 ± 1.3 | 13.7 ± 2.1 | 2.09 ± 0.16 | 0.865 ± 0.013 | 100.0 | 100.0 | 3.55 ± 0.10 | 1.00 ± 0.03 | 4.90 ± 0.57 |
| ftcuoi_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.1 ± 1.0 | 11.4 ± 2.1 | 2.24 ± 0.13 | 0.826 ± 0.014 | 100.0 | 42.5 | 3.82 ± 0.11 | 0.91 ± 0.03 | 4.58 ± 0.42 |
| ftcuoi_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 4.3 ± 0.9 | 10.3 ± 1.9 | 2.99 ± 0.13 | 0.717 ± 0.030 | 100.0 | 97.5 | 3.41 ± 0.11 | 0.93 ± 0.03 | 4.05 ± 0.51 |
| ftcuoi_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.2 ± 1.2 | 5.0 ± 1.7 | 2.22 ± 0.19 | 0.831 ± 0.016 | 100.0 | 100.0 | 5.00 ± 0.10 | 0.97 ± 0.02 | 3.17 ± 0.45 |
| ftcuoi_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.8 ± 0.7 | 5.1 ± 1.3 | 1.49 ± 0.05 | 0.843 ± 0.014 | 100.0 | 100.0 | 4.99 ± 0.08 | 0.98 ± 0.02 | 2.92 ± 0.34 |
| univ_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 6.0 ± 1.0 | 13.5 ± 2.1 | 2.05 ± 0.15 | 0.773 ± 0.017 | 100.0 | 100.0 | 3.56 ± 0.10 | 0.99 ± 0.03 | 4.95 ± 0.57 |
| univ_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 4.5 ± 0.9 | 10.2 ± 1.9 | 2.29 ± 0.13 | 0.694 ± 0.019 | 100.0 | 47.5 | 3.81 ± 0.11 | 0.92 ± 0.03 | 4.40 ± 0.42 |
| univ_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 3.4 ± 1.0 | 8.4 ± 2.0 | 2.92 ± 0.10 | 0.702 ± 0.025 | 100.0 | 95.0 | 3.41 ± 0.11 | 0.93 ± 0.03 | 4.10 ± 0.52 |
| univ_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.0 ± 1.1 | 4.8 ± 1.6 | 2.16 ± 0.19 | 0.697 ± 0.019 | 100.0 | 100.0 | 5.00 ± 0.10 | 0.97 ± 0.02 | 3.15 ± 0.46 |
| univ_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.0 ± 0.6 | 3.7 ± 1.0 | 1.51 ± 0.05 | 0.686 ± 0.017 | 100.0 | 100.0 | 4.99 ± 0.08 | 0.98 ± 0.02 | 2.95 ± 0.35 |
| univ_kr0.02_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 7.0 ± 1.3 | 15.2 ± 2.4 | 2.06 ± 0.15 | 0.800 ± 0.014 | 100.0 | 100.0 | 3.56 ± 0.10 | 0.99 ± 0.03 | 4.92 ± 0.58 |
| univ_kr0.02_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 5.5 ± 1.2 | 12.2 ± 2.6 | 2.31 ± 0.14 | 0.662 ± 0.023 | 100.0 | 42.5 | 3.81 ± 0.11 | 0.91 ± 0.03 | 4.35 ± 0.44 |
| univ_kr0.02_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 4.5 ± 1.5 | 9.7 ± 2.4 | 2.91 ± 0.10 | 0.662 ± 0.028 | 100.0 | 95.0 | 3.41 ± 0.11 | 0.93 ± 0.03 | 4.10 ± 0.52 |
| univ_kr0.02_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.1 ± 1.2 | 4.9 ± 1.8 | 2.15 ± 0.19 | 0.747 ± 0.020 | 100.0 | 100.0 | 5.00 ± 0.10 | 0.97 ± 0.02 | 3.17 ± 0.45 |
| univ_kr0.02_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.7 ± 0.8 | 4.5 ± 1.1 | 1.54 ± 0.05 | 0.719 ± 0.016 | 100.0 | 100.0 | 4.99 ± 0.08 | 0.98 ± 0.02 | 2.98 ± 0.35 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.61 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | Audiobook | 3.38 | 4.97 | 0.14 | 0.71 | 0.31 | 10.58 | 3.88 | 57.45 | 29.51 | 0.28 | 2.54 |
| Mel thật → HiFi-GAN (mốc vocoder, ft025k) | News | 4.88 | 5.49 | 0.07 | 0.33 | 0.11 | 6.69 | 2.58 | 52.22 | 29.93 | 0.30 | 3.01 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.83 | 29.90 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, ft050k) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.19 | 30.49 | 0.30 | 2.95 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | Audiobook | 3.38 | 4.99 | 0.14 | 0.72 | 0.31 | 10.86 | 4.04 | 57.27 | 29.18 | 0.28 | 2.46 |
| Mel thật → HiFi-GAN (mốc vocoder, ftcuoi) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.92 | 2.66 | 54.18 | 30.48 | 0.30 | 2.78 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.38 | 3.94 | 52.53 | 29.85 | 0.28 | 2.45 |
| Mel thật → HiFi-GAN (mốc vocoder, univ) | News | 4.88 | 5.51 | 0.07 | 0.34 | 0.11 | 7.23 | 2.75 | 52.96 | 30.68 | 0.30 | 2.83 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | Audiobook | 3.39 | 5.02 | 0.14 | 0.72 | 0.32 | 10.37 | 3.94 | 51.95 | 29.81 | 0.29 | 2.54 |
| Mel thật → HiFi-GAN (mốc vocoder, univ_kr0.02) | News | 4.88 | 5.51 | 0.07 | 0.34 | 0.11 | 7.24 | 2.76 | 51.88 | 31.36 | 0.31 | 2.91 |
| ft025k_idaudio (ID + audio mẫu) | Audiobook | 3.59 | 4.88 | 0.12 | 0.61 | 0.26 | 9.66 | 3.67 | 54.54 | 28.73 | 0.27 | 2.47 |
| ft025k_idaudio (ID + audio mẫu) | News | 4.99 | 5.49 | 0.05 | 0.36 | 0.09 | 7.13 | 2.73 | 56.63 | 28.33 | 0.28 | 2.56 |
| ft050k_idaudio (ID + audio mẫu) | Audiobook | 3.59 | 4.88 | 0.12 | 0.61 | 0.26 | 10.15 | 3.82 | 54.59 | 29.03 | 0.28 | 2.38 |
| ft050k_idaudio (ID + audio mẫu) | News | 4.99 | 5.51 | 0.05 | 0.36 | 0.09 | 7.29 | 2.82 | 57.17 | 28.63 | 0.28 | 2.55 |
| ftcuoi_idaudio (ID + audio mẫu) | Audiobook | 3.59 | 4.91 | 0.13 | 0.61 | 0.26 | 10.02 | 3.73 | 51.23 | 28.92 | 0.27 | 2.37 |
| ftcuoi_idaudio (ID + audio mẫu) | News | 4.99 | 5.51 | 0.05 | 0.36 | 0.09 | 7.36 | 2.83 | 55.48 | 28.98 | 0.28 | 2.40 |
| univ_idaudio (ID + audio mẫu) | Audiobook | 3.59 | 4.92 | 0.13 | 0.61 | 0.26 | 9.46 | 3.61 | 50.80 | 28.64 | 0.27 | 2.36 |
| univ_idaudio (ID + audio mẫu) | News | 4.99 | 5.51 | 0.05 | 0.37 | 0.09 | 7.45 | 2.80 | 60.03 | 28.54 | 0.28 | 2.57 |
| univ_kr0.02_idaudio (ID + audio mẫu) | Audiobook | 3.59 | 4.92 | 0.12 | 0.61 | 0.26 | 9.44 | 3.60 | 49.94 | 28.56 | 0.27 | 2.44 |
| univ_kr0.02_idaudio (ID + audio mẫu) | News | 4.99 | 5.53 | 0.05 | 0.37 | 0.10 | 7.45 | 2.80 | 58.88 | 29.86 | 0.29 | 2.65 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

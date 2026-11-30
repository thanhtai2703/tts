# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val200`

- Ngày: 2026-11-30 01:18 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 800 / 800 file; âm tiết có F0-RMSE: 26388 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.9 ± 0.4 | 6.4 ± 0.8 | 2.33 ± 0.11 | 0.798 ± 0.009 | 100.0 | 2.19 ± 0.06 | 86.0 | 4.26 ± 0.10 | 0.93 ± 0.01 | 4.14 ± 0.25 | 0.46 | 0.90 | 0.020 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | 200 | 2.5 ± 0.4 | 5.4 ± 0.7 | 2.17 ± 0.10 | 0.730 ± 0.010 | 100.0 | 2.54 ± 0.04 | 92.0 | 4.27 ± 0.10 | 0.93 ± 0.01 | 4.13 ± 0.25 | 0.46 | 0.90 | 0.021 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 120 | 6.7 ± 0.8 | 15.2 ± 1.5 | 1.69 ± 0.13 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.9 ± 0.4 | 7.6 ± 1.1 | 2.62 ± 0.14 | 0.799 ± 0.014 | 76.7 | 3.69 ± 0.04 | 0.92 ± 0.01 | 4.76 ± 0.33 | 0.53 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.9 ± 0.9 | 4.7 ± 1.1 | 1.88 ± 0.14 | 0.797 ± 0.010 | 100.0 | 5.12 ± 0.06 | 0.95 ± 0.01 | 3.21 ± 0.29 | 0.31 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.6 ± 0.4 | 6.4 ± 0.9 | 2.38 ± 0.12 | 0.742 ± 0.014 | 86.7 | 3.69 ± 0.04 | 0.92 ± 0.01 | 4.71 ± 0.33 | 0.53 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 80 | 2.4 ± 0.8 | 3.9 ± 1.1 | 1.85 ± 0.14 | 0.714 ± 0.013 | 100.0 | 5.13 ± 0.06 | 0.95 ± 0.01 | 3.26 ± 0.29 | 0.31 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.98 (n 941) | 1.63 (n 354) | 2.00 (n 246) | 1.55 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.71 (n 1354) | 0.75 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1987) | 1.28 (n 787) | 1.64 (n 388) | 1.31 (n 1308) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.44 (n 1264) | 1.96 (n 935) | 3.10 (n 952) | 2.30 (n 364) | 3.18 (n 248) | 2.27 (n 521) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.75 (n 1357) | 1.78 (n 797) | 1.83 (n 1046) | 1.91 (n 426) | 2.27 (n 142) | 2.10 (n 805) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 2621) | 1.88 (n 1732) | 2.44 (n 1998) | 2.09 (n 790) | 2.85 (n 390) | 2.17 (n 1326) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 2.26 (n 1266) | 1.93 (n 936) | 2.69 (n 955) | 2.21 (n 365) | 2.95 (n 238) | 2.13 (n 533) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 1.73 (n 1340) | 1.75 (n 778) | 1.82 (n 1030) | 1.77 (n 398) | 2.17 (n 140) | 2.01 (n 782) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | (tất cả) | 1.99 (n 2606) | 1.85 (n 1714) | 2.24 (n 1985) | 1.98 (n 763) | 2.67 (n 378) | 2.06 (n 1315) |

## 4. Theo giọng

| Cấu hình | Giọng | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Nhận dạng % | Phân loại PC % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | anh_khoi | Audiobook | 40 | 5.3 ± 3.7 | 10.2 ± 3.9 | — | — | 100.0 | 100.0 | 3.52 ± 0.07 | — | 5.33 ± 0.54 |
| Audio thật (mốc) | hong_nhung | Audiobook | 40 | 4.1 ± 0.7 | 9.2 ± 1.5 | — | — | 100.0 | 85.0 | 3.46 ± 0.09 | — | 4.80 ± 0.39 |
| Audio thật (mốc) | manh_tuan | Audiobook | 40 | 3.3 ± 0.8 | 9.1 ± 2.0 | — | — | 100.0 | 100.0 | 3.17 ± 0.12 | — | 4.70 ± 0.55 |
| Audio thật (mốc) | news_01 | News | 40 | 2.1 ± 0.7 | 3.2 ± 1.0 | — | — | 100.0 | 100.0 | 4.86 ± 0.10 | — | 4.05 ± 0.49 |
| Audio thật (mốc) | news_02 | News | 40 | 2.1 ± 0.6 | 3.6 ± 0.9 | — | — | 100.0 | 100.0 | 4.90 ± 0.10 | — | 4.10 ± 0.47 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | anh_khoi | Audiobook | 40 | 5.6 ± 1.2 | 13.0 ± 2.3 | 1.65 ± 0.12 | 0.896 ± 0.007 | 100.0 | 100.0 | 3.52 ± 0.07 | 1.00 ± 0.00 | 5.28 ± 0.53 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | hong_nhung | Audiobook | 40 | 6.8 ± 1.1 | 14.1 ± 1.9 | 0.98 ± 0.06 | 0.803 ± 0.012 | 100.0 | 72.5 | 3.46 ± 0.09 | 1.00 ± 0.00 | 4.85 ± 0.39 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | manh_tuan | Audiobook | 40 | 7.8 ± 1.6 | 18.6 ± 3.2 | 2.43 ± 0.15 | 0.847 ± 0.015 | 100.0 | 100.0 | 3.16 ± 0.12 | 1.00 ± 0.00 | 4.67 ± 0.59 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_01 | News | 40 | 2.3 ± 0.8 | 3.7 ± 1.2 | 1.04 ± 0.04 | 0.838 ± 0.011 | 100.0 | 100.0 | 4.85 ± 0.10 | 1.00 ± 0.00 | 3.92 ± 0.46 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | news_02 | News | 40 | 2.7 ± 0.7 | 4.7 ± 1.1 | 0.71 ± 0.04 | 0.806 ± 0.010 | 100.0 | 100.0 | 4.90 ± 0.09 | 1.00 ± 0.00 | 4.05 ± 0.47 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.4 ± 0.9 | 11.2 ± 2.2 | 2.28 ± 0.17 | 0.858 ± 0.012 | 100.0 | 95.0 | 3.66 ± 0.05 | 0.96 ± 0.02 | 5.35 ± 0.60 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.4 ± 0.7 | 6.2 ± 1.5 | 2.12 ± 0.13 | 0.807 ± 0.013 | 100.0 | 35.0 | 3.85 ± 0.06 | 0.90 ± 0.02 | 5.30 ± 0.46 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.9 ± 0.5 | 5.4 ± 1.4 | 3.47 ± 0.14 | 0.733 ± 0.024 | 100.0 | 100.0 | 3.57 ± 0.06 | 0.89 ± 0.03 | 3.62 ± 0.46 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.8 ± 1.4 | 4.5 ± 1.8 | 2.31 ± 0.21 | 0.811 ± 0.014 | 100.0 | 100.0 | 5.08 ± 0.10 | 0.96 ± 0.02 | 3.62 ± 0.41 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 3.0 ± 1.2 | 4.9 ± 1.2 | 1.45 ± 0.05 | 0.782 ± 0.014 | 100.0 | 100.0 | 5.17 ± 0.07 | 0.95 ± 0.01 | 2.80 ± 0.39 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.0 ± 0.7 | 9.9 ± 1.8 | 2.01 ± 0.16 | 0.802 ± 0.016 | 100.0 | 95.0 | 3.66 ± 0.05 | 0.96 ± 0.02 | 5.10 ± 0.61 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.2 ± 0.5 | 5.7 ± 1.3 | 2.13 ± 0.14 | 0.713 ± 0.020 | 100.0 | 65.0 | 3.85 ± 0.06 | 0.90 ± 0.02 | 5.33 ± 0.46 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.4 ± 0.5 | 3.7 ± 1.1 | 3.01 ± 0.14 | 0.710 ± 0.023 | 100.0 | 100.0 | 3.57 ± 0.07 | 0.89 ± 0.03 | 3.70 ± 0.49 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.0 ± 1.5 | 4.8 ± 2.0 | 2.27 ± 0.21 | 0.707 ± 0.019 | 100.0 | 100.0 | 5.08 ± 0.10 | 0.96 ± 0.02 | 3.65 ± 0.39 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_02 | News | 40 | 1.8 ± 0.6 | 3.0 ± 0.8 | 1.43 ± 0.05 | 0.721 ± 0.016 | 100.0 | 100.0 | 5.18 ± 0.06 | 0.95 ± 0.01 | 2.88 ± 0.40 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.61 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.83 | 29.90 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.17 | 30.49 | 0.30 | 2.95 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.94 | 0.13 | 0.54 | 0.25 | 9.99 | 3.74 | 57.65 | 24.86 | 0.23 | 2.26 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.12 | 5.60 | 0.06 | 0.31 | 0.09 | 7.58 | 2.91 | 59.26 | 26.42 | 0.24 | 2.40 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.95 | 0.13 | 0.55 | 0.25 | 9.65 | 3.65 | 53.19 | 24.24 | 0.23 | 2.14 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 5.13 | 5.62 | 0.06 | 0.31 | 0.09 | 8.04 | 2.99 | 61.94 | 26.18 | 0.24 | 2.35 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

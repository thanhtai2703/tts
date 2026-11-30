# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val200`

- Ngày: 2026-11-30 02:19 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 768 / 768 file; âm tiết có F0-RMSE: 24755 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.8 ± 0.4 | 6.2 ± 0.7 | 2.28 ± 0.10 | 0.798 ± 0.010 | 100.0 | 2.16 ± 0.06 | 86.0 | 4.40 ± 0.11 | 0.90 ± 0.01 | 3.93 ± 0.26 | 0.43 | 0.86 | 0.021 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 2.8 ± 0.3 | 6.8 ± 0.8 | 2.41 ± 0.12 | 0.792 ± 0.011 | 100.0 | 2.20 ± 0.06 | 85.1 | 4.26 ± 0.11 | 0.91 ± 0.01 | 4.12 ± 0.28 | 0.44 | 0.89 | 0.048 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 120 | 6.7 ± 0.8 | 15.2 ± 1.5 | 1.69 ± 0.13 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.0 ± 0.4 | 7.5 ± 0.9 | 2.58 ± 0.12 | 0.790 ± 0.015 | 76.7 | 3.81 ± 0.05 | 0.89 ± 0.01 | 4.76 ± 0.32 | 0.49 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.5 ± 0.7 | 4.2 ± 0.8 | 1.83 ± 0.13 | 0.810 ± 0.009 | 100.0 | 5.27 ± 0.06 | 0.93 ± 0.01 | 2.69 ± 0.26 | 0.29 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.3 ± 0.4 | 8.4 ± 1.1 | 2.63 ± 0.14 | 0.786 ± 0.015 | 78.4 | 3.80 ± 0.05 | 0.89 ± 0.01 | 4.77 ± 0.32 | 0.48 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 1.8 ± 0.5 | 3.0 ± 0.7 | 1.92 ± 0.19 | 0.807 ± 0.012 | 100.0 | 5.27 ± 0.07 | 0.93 ± 0.01 | 2.69 ± 0.30 | 0.30 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.98 (n 941) | 1.63 (n 354) | 2.00 (n 246) | 1.55 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.71 (n 1354) | 0.75 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1987) | 1.28 (n 787) | 1.64 (n 388) | 1.31 (n 1308) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.41 (n 1268) | 1.91 (n 932) | 3.12 (n 952) | 2.15 (n 363) | 3.12 (n 246) | 2.34 (n 517) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.69 (n 1355) | 1.73 (n 797) | 1.78 (n 1048) | 1.86 (n 429) | 2.10 (n 142) | 2.05 (n 813) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2623) | 1.83 (n 1729) | 2.42 (n 2000) | 1.99 (n 792) | 2.75 (n 388) | 2.16 (n 1330) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.49 (n 1217) | 1.89 (n 904) | 3.24 (n 930) | 2.26 (n 355) | 3.17 (n 240) | 2.26 (n 505) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 837) | 1.87 (n 515) | 1.83 (n 703) | 1.96 (n 284) | 2.31 (n 85) | 2.13 (n 548) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.18 (n 2054) | 1.88 (n 1419) | 2.63 (n 1633) | 2.12 (n 639) | 2.95 (n 325) | 2.19 (n 1053) |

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
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.1 ± 0.7 | 9.6 ± 1.4 | 2.28 ± 0.18 | 0.859 ± 0.012 | 100.0 | 100.0 | 3.83 ± 0.05 | 0.92 ± 0.02 | 5.30 ± 0.57 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.0 ± 0.6 | 7.6 ± 1.6 | 2.12 ± 0.12 | 0.787 ± 0.020 | 100.0 | 30.0 | 4.01 ± 0.06 | 0.86 ± 0.02 | 5.33 ± 0.43 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.0 ± 0.6 | 5.4 ± 1.4 | 3.32 ± 0.12 | 0.725 ± 0.025 | 100.0 | 100.0 | 3.59 ± 0.07 | 0.88 ± 0.03 | 3.65 ± 0.49 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.2 ± 0.7 | 4.0 ± 1.1 | 2.24 ± 0.18 | 0.812 ± 0.014 | 100.0 | 100.0 | 5.23 ± 0.09 | 0.93 ± 0.02 | 3.10 ± 0.34 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.8 ± 1.2 | 4.4 ± 1.2 | 1.41 ± 0.05 | 0.808 ± 0.013 | 100.0 | 100.0 | 5.31 ± 0.07 | 0.92 ± 0.02 | 2.27 ± 0.34 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 39 | 4.6 ± 0.7 | 11.5 ± 2.0 | 2.38 ± 0.18 | 0.857 ± 0.012 | 100.0 | 100.0 | 3.81 ± 0.05 | 0.92 ± 0.02 | 5.31 ± 0.59 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.1 ± 0.6 | 7.6 ± 1.4 | 2.11 ± 0.12 | 0.787 ± 0.019 | 100.0 | 37.5 | 3.99 ± 0.06 | 0.87 ± 0.02 | 5.30 ± 0.42 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 37 | 2.2 ± 0.6 | 6.0 ± 1.6 | 3.46 ± 0.13 | 0.710 ± 0.024 | 100.0 | 100.0 | 3.57 ± 0.06 | 0.90 ± 0.03 | 3.62 ± 0.50 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 27 | 1.8 ± 0.9 | 3.1 ± 1.2 | 2.42 ± 0.24 | 0.804 ± 0.016 | 100.0 | 100.0 | 5.23 ± 0.11 | 0.93 ± 0.02 | 3.00 ± 0.42 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 25 | 1.7 ± 0.5 | 2.9 ± 0.7 | 1.39 ± 0.07 | 0.810 ± 0.018 | 100.0 | 100.0 | 5.32 ± 0.08 | 0.93 ± 0.02 | 2.36 ± 0.39 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.61 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.83 | 29.90 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.17 | 30.49 | 0.30 | 2.95 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 5.03 | 0.13 | 0.50 | 0.24 | 10.18 | 3.80 | 57.21 | 25.54 | 0.24 | 2.11 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.27 | 5.67 | 0.05 | 0.29 | 0.07 | 7.05 | 2.70 | 57.80 | 26.47 | 0.25 | 2.15 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.80 | 4.99 | 0.13 | 0.49 | 0.24 | 10.54 | 3.92 | 57.24 | 25.72 | 0.25 | 2.28 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.27 | 5.68 | 0.05 | 0.29 | 0.07 | 7.32 | 2.79 | 58.47 | 26.31 | 0.25 | 2.33 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

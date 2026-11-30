# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val200`

- Ngày: 2026-11-30 01:56 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 768 / 768 file; âm tiết có F0-RMSE: 24725 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.1 ± 0.4 | 6.5 ± 0.7 | 2.20 ± 0.09 | 0.801 ± 0.009 | 100.0 | 2.22 ± 0.06 | 91.0 | 4.26 ± 0.11 | 0.94 ± 0.01 | 4.25 ± 0.25 | 0.49 | 0.92 | 0.021 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 3.1 ± 0.5 | 6.8 ± 0.9 | 2.31 ± 0.10 | 0.798 ± 0.010 | 100.0 | 2.26 ± 0.06 | 89.3 | 4.12 ± 0.12 | 0.94 ± 0.01 | 4.48 ± 0.26 | 0.50 | 0.96 | 0.048 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 120 | 6.7 ± 0.8 | 15.2 ± 1.5 | 1.69 ± 0.13 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.2 ± 0.4 | 7.6 ± 0.9 | 2.41 ± 0.11 | 0.800 ± 0.014 | 85.0 | 3.63 ± 0.05 | 0.93 ± 0.02 | 4.93 ± 0.32 | 0.57 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.0 ± 0.9 | 4.7 ± 1.1 | 1.87 ± 0.13 | 0.801 ± 0.010 | 100.0 | 5.21 ± 0.06 | 0.94 ± 0.01 | 3.21 ± 0.27 | 0.31 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.4 ± 0.5 | 8.1 ± 1.0 | 2.45 ± 0.12 | 0.797 ± 0.014 | 84.5 | 3.63 ± 0.05 | 0.94 ± 0.02 | 4.98 ± 0.31 | 0.56 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 2.5 ± 1.2 | 3.9 ± 1.5 | 1.99 ± 0.19 | 0.799 ± 0.013 | 100.0 | 5.21 ± 0.07 | 0.95 ± 0.01 | 3.37 ± 0.33 | 0.32 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.98 (n 941) | 1.63 (n 354) | 2.00 (n 246) | 1.55 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.71 (n 1354) | 0.75 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1987) | 1.28 (n 787) | 1.64 (n 388) | 1.31 (n 1308) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.29 (n 1268) | 1.92 (n 930) | 2.68 (n 953) | 2.23 (n 360) | 2.75 (n 248) | 2.39 (n 514) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.74 (n 1356) | 1.77 (n 797) | 1.81 (n 1047) | 1.94 (n 425) | 2.21 (n 142) | 2.11 (n 808) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.00 (n 2624) | 1.85 (n 1727) | 2.23 (n 2000) | 2.08 (n 785) | 2.56 (n 390) | 2.21 (n 1322) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 1220) | 1.88 (n 899) | 2.78 (n 933) | 2.28 (n 354) | 2.88 (n 242) | 2.26 (n 500) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.78 (n 831) | 1.93 (n 511) | 1.89 (n 703) | 2.04 (n 277) | 2.36 (n 85) | 2.21 (n 552) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.11 (n 2051) | 1.90 (n 1410) | 2.40 (n 1636) | 2.17 (n 631) | 2.75 (n 327) | 2.23 (n 1052) |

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
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 3.8 ± 0.6 | 8.7 ± 1.3 | 2.09 ± 0.18 | 0.860 ± 0.011 | 100.0 | 100.0 | 3.62 ± 0.06 | 0.97 ± 0.02 | 5.55 ± 0.55 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.3 ± 0.7 | 7.9 ± 1.7 | 2.13 ± 0.12 | 0.803 ± 0.017 | 100.0 | 55.0 | 3.91 ± 0.06 | 0.89 ± 0.02 | 5.40 ± 0.42 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.6 ± 0.7 | 6.4 ± 1.5 | 3.01 ± 0.12 | 0.738 ± 0.025 | 100.0 | 100.0 | 3.36 ± 0.07 | 0.94 ± 0.03 | 3.85 ± 0.51 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.7 ± 1.2 | 4.5 ± 1.8 | 2.30 ± 0.17 | 0.796 ± 0.014 | 100.0 | 100.0 | 5.17 ± 0.10 | 0.94 ± 0.02 | 3.52 ± 0.35 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 3.3 ± 1.3 | 4.9 ± 1.3 | 1.44 ± 0.05 | 0.807 ± 0.014 | 100.0 | 100.0 | 5.25 ± 0.07 | 0.93 ± 0.01 | 2.90 ± 0.38 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 39 | 4.7 ± 0.8 | 10.7 ± 1.5 | 2.16 ± 0.18 | 0.859 ± 0.012 | 100.0 | 100.0 | 3.61 ± 0.06 | 0.97 ± 0.02 | 5.51 ± 0.56 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.3 ± 0.7 | 8.0 ± 1.7 | 2.12 ± 0.12 | 0.803 ± 0.017 | 100.0 | 55.0 | 3.90 ± 0.06 | 0.89 ± 0.02 | 5.42 ± 0.43 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 37 | 2.1 ± 0.6 | 5.6 ± 1.5 | 3.10 ± 0.14 | 0.726 ± 0.023 | 100.0 | 100.0 | 3.37 ± 0.06 | 0.95 ± 0.03 | 3.95 ± 0.51 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 27 | 2.9 ± 2.2 | 4.3 ± 2.8 | 2.49 ± 0.22 | 0.786 ± 0.018 | 100.0 | 100.0 | 5.17 ± 0.11 | 0.95 ± 0.02 | 3.63 ± 0.45 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 25 | 2.1 ± 0.8 | 3.5 ± 1.0 | 1.44 ± 0.08 | 0.812 ± 0.018 | 100.0 | 100.0 | 5.25 ± 0.08 | 0.95 ± 0.02 | 3.08 ± 0.47 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.61 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.83 | 29.90 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.17 | 30.49 | 0.30 | 2.95 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.63 | 5.05 | 0.14 | 0.59 | 0.28 | 9.89 | 3.68 | 54.87 | 25.42 | 0.24 | 2.10 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.21 | 5.72 | 0.06 | 0.31 | 0.09 | 7.39 | 2.82 | 58.67 | 26.38 | 0.25 | 2.56 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.63 | 5.05 | 0.14 | 0.58 | 0.28 | 10.19 | 3.80 | 55.62 | 25.45 | 0.24 | 2.29 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.21 | 5.75 | 0.06 | 0.31 | 0.09 | 7.73 | 2.93 | 58.13 | 25.98 | 0.24 | 2.82 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

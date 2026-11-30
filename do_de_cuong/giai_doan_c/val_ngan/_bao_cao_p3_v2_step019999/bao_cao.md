# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val_ngan`

- Ngày: 2026-11-30 01:33 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 100 câu thật, 5 giọng (anh_khoi 20, hong_nhung 20, manh_tuan 20, news_01 20, news_02 20), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 400 / 400 file; âm tiết có F0-RMSE: 3640 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 100 | 4.1 ± 1.2 | 8.9 ± 2.3 | 0 (mốc) | 1 (mốc) | 100.0 | 2.66 ± 0.10 | 78.0 | 4.61 ± 0.18 | 1 (mốc) | 0.60 ± 0.14 | 0.56 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 100 | 7.5 ± 1.8 | 15.0 ± 3.7 | 1.43 ± 0.16 | 0.771 ± 0.013 | 99.0 | 1.82 ± 0.07 | 79.0 | 4.60 ± 0.17 | 1.00 ± 0.00 | 0.54 ± 0.14 | 0.59 | 0.90 | — |
| p3_v2_step019999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.8 ± 1.6 | 10.5 ± 3.5 | 2.30 ± 0.18 | 0.692 ± 0.017 | 100.0 | 2.53 ± 0.08 | 69.0 | 4.89 ± 0.14 | 0.94 ± 0.02 | 0.76 ± 0.15 | 0.37 | 1.27 | 0.070 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.6 ± 1.8 | 11.0 ± 2.9 | 2.38 ± 0.17 | 0.686 ± 0.017 | 100.0 | 2.44 ± 0.08 | 75.0 | 4.76 ± 0.16 | 0.97 ± 0.03 | 0.44 ± 0.13 | 0.41 | 0.73 | 0.083 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 60 | 5.3 ± 1.7 | 12.2 ± 3.4 | — | — | 78.3 | 4.18 ± 0.21 | — | 0.72 ± 0.20 | 0.67 |
| Audio thật (mốc) | News | 40 | 2.3 ± 1.4 | 4.0 ± 2.1 | — | — | 77.5 | 5.27 ± 0.17 | — | 0.42 ± 0.18 | 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 60 | 10.7 ± 2.6 | 21.9 ± 5.3 | 1.77 ± 0.23 | 0.787 ± 0.019 | 71.7 | 4.16 ± 0.20 | 1.00 ± 0.00 | 0.67 ± 0.20 | 0.69 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 40 | 2.6 ± 1.4 | 4.6 ± 1.9 | 0.92 ± 0.08 | 0.747 ± 0.016 | 90.0 | 5.27 ± 0.17 | 1.00 ± 0.00 | 0.35 ± 0.18 | 0.29 |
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

# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val_ngan`

- Ngày: 2026-11-30 01:06 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 100 câu thật, 5 giọng (anh_khoi 20, hong_nhung 20, manh_tuan 20, news_01 20, news_02 20), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 400 / 400 file; âm tiết có F0-RMSE: 3654 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 100 | 4.1 ± 1.2 | 8.9 ± 2.3 | 0 (mốc) | 1 (mốc) | 100.0 | 2.66 ± 0.10 | 78.0 | 4.61 ± 0.18 | 1 (mốc) | 0.60 ± 0.14 | 0.56 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 100 | 7.5 ± 1.8 | 15.0 ± 3.7 | 1.43 ± 0.16 | 0.771 ± 0.013 | 99.0 | 1.82 ± 0.07 | 79.0 | 4.60 ± 0.17 | 1.00 ± 0.00 | 0.54 ± 0.14 | 0.59 | 0.90 | — |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 4.5 ± 1.5 | 9.5 ± 2.6 | 2.23 ± 0.16 | 0.693 ± 0.019 | 100.0 | 2.58 ± 0.08 | 71.0 | 4.87 ± 0.15 | 0.95 ± 0.02 | 0.95 ± 0.15 | 0.41 | 1.58 | 0.068 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 100 | 5.0 ± 1.6 | 10.8 ± 3.0 | 2.30 ± 0.17 | 0.687 ± 0.018 | 100.0 | 2.52 ± 0.09 | 73.0 | 4.69 ± 0.17 | 0.99 ± 0.03 | 0.60 ± 0.14 | 0.43 | 1.00 | 0.085 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 60 | 5.3 ± 1.7 | 12.2 ± 3.4 | — | — | 78.3 | 4.18 ± 0.21 | — | 0.72 ± 0.20 | 0.67 |
| Audio thật (mốc) | News | 40 | 2.3 ± 1.4 | 4.0 ± 2.1 | — | — | 77.5 | 5.27 ± 0.17 | — | 0.42 ± 0.18 | 0.29 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 60 | 10.7 ± 2.6 | 21.9 ± 5.3 | 1.77 ± 0.23 | 0.787 ± 0.019 | 71.7 | 4.16 ± 0.20 | 1.00 ± 0.00 | 0.67 ± 0.20 | 0.69 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 40 | 2.6 ± 1.4 | 4.6 ± 1.9 | 0.92 ± 0.08 | 0.747 ± 0.016 | 90.0 | 5.27 ± 0.17 | 1.00 ± 0.00 | 0.35 ± 0.18 | 0.29 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 5.9 ± 2.3 | 12.5 ± 3.8 | 2.40 ± 0.18 | 0.703 ± 0.025 | 61.7 | 4.42 ± 0.16 | 0.95 ± 0.03 | 1.23 ± 0.18 | 0.45 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.4 ± 1.1 | 5.1 ± 2.4 | 1.99 ± 0.28 | 0.678 ± 0.028 | 85.0 | 5.54 ± 0.10 | 0.95 ± 0.02 | 0.53 ± 0.20 | 0.26 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 60 | 6.3 ± 2.5 | 14.4 ± 4.6 | 2.47 ± 0.20 | 0.697 ± 0.024 | 65.0 | 4.17 ± 0.16 | 1.01 ± 0.04 | 0.85 ± 0.20 | 0.46 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 40 | 2.9 ± 1.4 | 5.4 ± 2.4 | 2.04 ± 0.30 | 0.673 ± 0.026 | 85.0 | 5.48 ± 0.14 | 0.96 ± 0.03 | 0.23 ± 0.15 | 0.26 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.49 (n 182) | 1.36 (n 131) | 2.40 (n 148) | 1.67 (n 52) | 2.16 (n 43) | 1.64 (n 60) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.69 (n 158) | 0.73 (n 94) | 0.95 (n 149) | 1.07 (n 61) | 1.00 (n 17) | 1.16 (n 120) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.12 (n 340) | 1.10 (n 225) | 1.67 (n 297) | 1.35 (n 113) | 1.83 (n 60) | 1.32 (n 180) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 185) | 1.93 (n 139) | 2.81 (n 146) | 2.28 (n 54) | 2.42 (n 44) | 2.39 (n 63) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 157) | 1.85 (n 92) | 1.91 (n 150) | 2.18 (n 58) | 1.95 (n 17) | 2.11 (n 119) |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.05 (n 342) | 1.90 (n 231) | 2.35 (n 296) | 2.23 (n 112) | 2.29 (n 61) | 2.21 (n 182) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 184) | 1.97 (n 135) | 2.92 (n 148) | 2.41 (n 54) | 2.43 (n 42) | 2.33 (n 64) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 158) | 1.81 (n 92) | 1.96 (n 148) | 2.08 (n 57) | 2.28 (n 17) | 2.18 (n 116) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 342) | 1.91 (n 227) | 2.44 (n 296) | 2.24 (n 111) | 2.39 (n 59) | 2.23 (n 180) |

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

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 4.18 | 4.97 | 0.06 | 0.38 | 0.14 | 9.71 | 3.69 | 53.66 | 28.28 | 0.26 | 2.23 |
| Audio thật (mốc) | News | 5.27 | 5.48 | 0.02 | 0.11 | 0.04 | 7.24 | 2.76 | 53.82 | 31.38 | 0.27 | 2.53 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 4.16 | 4.91 | 0.05 | 0.39 | 0.13 | 10.25 | 3.88 | 59.72 | 29.05 | 0.26 | 2.43 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 5.27 | 5.42 | 0.02 | 0.09 | 0.03 | 6.75 | 2.59 | 56.17 | 29.75 | 0.27 | 2.73 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.42 | 5.72 | 0.11 | 0.40 | 0.21 | 9.42 | 3.59 | 54.16 | 25.00 | 0.20 | 2.16 |
| p3_v2_step009999_round_t0.3_k1_sc_dem_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.54 | 5.84 | 0.03 | 0.12 | 0.05 | 7.40 | 2.84 | 61.56 | 24.78 | 0.22 | 2.08 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 4.17 | 4.79 | 0.07 | 0.29 | 0.12 | 9.46 | 3.58 | 54.34 | 30.75 | 0.30 | 2.07 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.48 | 5.56 | 0.01 | 0.05 | 0.01 | 7.33 | 2.80 | 59.71 | 25.99 | 0.24 | 2.14 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

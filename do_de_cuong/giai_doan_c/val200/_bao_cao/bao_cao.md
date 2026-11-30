# Chỉ số đánh giá theo đề cương — `/root/Matcha-TTS/do_p3/val200`

- Ngày: 2026-11-30 02:35 · thiết bị: NVIDIA GeForce RTX 3090
- Tập đo: 200 câu thật, 5 giọng (anh_khoi 40, hong_nhung 40, manh_tuan 40, news_01 40, news_02 40), phong cách: Audiobook, News
- ASR: `vinai/PhoWhisper-large` · giọng: `speechbrain/spkrec-ecapa-voxceleb` · căn chỉnh: `torchaudio MMS_FA` · F0: Praat (parselmouth 0.4.5) · UTMOS: utmos22_strong (SpeechMOS v1.2.0)
- Căn chỉnh được 3672 / 3672 file; âm tiết có F0-RMSE: 152216 (cần >= 3/10 điểm hữu thanh ở cả hai bản)
- Khoảng ± là khoảng tin cậy 95 % theo câu. F0-RMSE, SECS, tỉ lệ độ dài, ngừng sinh/thật: so với audio thật CÙNG câu.

## 1. Bảng chính

| Cấu hình | n | CER % | WER % | F0-RMSE (nửa cung) | SECS | Nhận dạng giọng % | UTMOS | Phân loại phong cách % | Tốc độ đọc (âm tiết/s) | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) | Ngừng sinh/thật | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | 0 (mốc) | 1 (mốc) | 100.0 | 2.29 ± 0.06 | 97.0 | 3.98 ± 0.11 | 1 (mốc) | 4.59 ± 0.23 | 0.55 | 1 (mốc) | — |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | 200 | 5.0 ± 0.6 | 10.8 ± 1.2 | 1.36 ± 0.09 | 0.838 ± 0.007 | 100.0 | 1.54 ± 0.03 | 94.5 | 3.98 ± 0.11 | 1.00 ± 0.00 | 4.55 ± 0.23 | 0.56 | 0.99 | — |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.9 ± 0.4 | 6.2 ± 0.7 | 2.22 ± 0.10 | 0.813 ± 0.010 | 100.0 | 2.26 ± 0.05 | 93.5 | 4.14 ± 0.10 | 0.96 ± 0.01 | 4.33 ± 0.24 | 0.47 | 0.94 | 0.023 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.4 ± 0.5 | 7.2 ± 0.8 | 2.27 ± 0.11 | 0.792 ± 0.009 | 100.0 | 2.15 ± 0.06 | 82.0 | 4.41 ± 0.11 | 0.90 ± 0.01 | 3.85 ± 0.26 | 0.42 | 0.84 | 0.022 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 3.2 ± 0.4 | 7.5 ± 0.9 | 2.39 ± 0.12 | 0.790 ± 0.011 | 100.0 | 2.21 ± 0.07 | 79.2 | 4.27 ± 0.12 | 0.90 ± 0.01 | 4.08 ± 0.28 | 0.43 | 0.88 | 0.050 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.1 ± 0.4 | 6.5 ± 0.7 | 2.20 ± 0.09 | 0.801 ± 0.009 | 100.0 | 2.22 ± 0.06 | 91.0 | 4.26 ± 0.11 | 0.94 ± 0.01 | 4.25 ± 0.25 | 0.49 | 0.92 | 0.021 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 3.1 ± 0.5 | 6.8 ± 0.9 | 2.31 ± 0.10 | 0.798 ± 0.010 | 100.0 | 2.26 ± 0.06 | 89.3 | 4.12 ± 0.12 | 0.94 ± 0.01 | 4.48 ± 0.26 | 0.50 | 0.96 | 0.048 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.3 ± 0.5 | 6.8 ± 0.8 | 2.29 ± 0.11 | 0.796 ± 0.009 | 100.0 | 2.19 ± 0.06 | 84.0 | 4.32 ± 0.10 | 0.92 ± 0.01 | 3.92 ± 0.26 | 0.44 | 0.85 | 0.021 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 2.8 ± 0.4 | 6.7 ± 0.8 | 2.42 ± 0.12 | 0.796 ± 0.010 | 100.0 | 2.25 ± 0.07 | 80.4 | 4.19 ± 0.11 | 0.92 ± 0.01 | 4.15 ± 0.28 | 0.45 | 0.89 | 0.048 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.8 ± 0.4 | 6.2 ± 0.7 | 2.28 ± 0.10 | 0.798 ± 0.010 | 100.0 | 2.16 ± 0.06 | 86.0 | 4.40 ± 0.11 | 0.90 ± 0.01 | 3.93 ± 0.26 | 0.43 | 0.86 | 0.021 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | 168 | 2.8 ± 0.3 | 6.8 ± 0.8 | 2.41 ± 0.12 | 0.792 ± 0.011 | 100.0 | 2.20 ± 0.06 | 85.1 | 4.26 ± 0.11 | 0.91 ± 0.01 | 4.12 ± 0.28 | 0.44 | 0.89 | 0.048 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.2 ± 0.5 | 6.9 ± 0.8 | 2.30 ± 0.12 | 0.792 ± 0.010 | 100.0 | 2.13 ± 0.07 | 81.5 | 4.34 ± 0.11 | 0.92 ± 0.01 | 4.04 ± 0.25 | 0.42 | 0.88 | 0.021 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | 200 | 2.8 ± 0.4 | 6.0 ± 0.8 | 2.16 ± 0.10 | 0.733 ± 0.009 | 100.0 | 2.46 ± 0.05 | 87.0 | 4.34 ± 0.11 | 0.92 ± 0.01 | 4.13 ± 0.24 | 0.43 | 0.90 | 0.022 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.8 ± 0.4 | 6.1 ± 0.7 | 2.21 ± 0.10 | 0.800 ± 0.009 | 100.0 | 2.21 ± 0.06 | 85.0 | 4.30 ± 0.11 | 0.93 ± 0.01 | 4.16 ± 0.26 | 0.47 | 0.90 | 0.021 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | 200 | 2.3 ± 0.3 | 5.1 ± 0.6 | 2.12 ± 0.09 | 0.740 ± 0.009 | 100.0 | 2.60 ± 0.05 | 89.0 | 4.30 ± 0.11 | 0.92 ± 0.01 | 4.22 ± 0.25 | 0.47 | 0.92 | 0.022 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 2.9 ± 0.4 | 6.4 ± 0.8 | 2.33 ± 0.11 | 0.798 ± 0.009 | 100.0 | 2.19 ± 0.06 | 86.0 | 4.26 ± 0.10 | 0.93 ± 0.01 | 4.14 ± 0.25 | 0.46 | 0.90 | 0.020 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | 200 | 2.5 ± 0.4 | 5.4 ± 0.7 | 2.17 ± 0.10 | 0.730 ± 0.010 | 100.0 | 2.54 ± 0.04 | 92.0 | 4.27 ± 0.10 | 0.93 ± 0.01 | 4.13 ± 0.25 | 0.46 | 0.90 | 0.021 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | 200 | 3.2 ± 0.4 | 6.9 ± 0.8 | 2.31 ± 0.11 | 0.797 ± 0.010 | 100.0 | 2.17 ± 0.06 | 88.5 | 4.40 ± 0.11 | 0.90 ± 0.01 | 3.81 ± 0.27 | 0.42 | 0.83 | 0.022 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | 200 | 2.5 ± 0.3 | 5.5 ± 0.7 | 2.15 ± 0.10 | 0.741 ± 0.009 | 100.0 | 2.52 ± 0.04 | 92.0 | 4.40 ± 0.11 | 0.90 ± 0.01 | 3.79 ± 0.26 | 0.43 | 0.83 | 0.022 |

## 2. Theo phong cách

| Cấu hình | Phong cách | n | CER % | WER % | F0-RMSE | SECS | Phân loại phong cách % | Tốc độ đọc | Tỉ lệ độ dài | Ngừng/câu | Độ dài ngừng TB (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 120 | 4.2 ± 1.3 | 9.5 ± 1.5 | — | — | 95.0 | 3.38 ± 0.06 | — | 4.94 ± 0.29 | 0.68 |
| Audio thật (mốc) | News | 80 | 2.1 ± 0.4 | 3.4 ± 0.7 | — | — | 100.0 | 4.88 ± 0.07 | — | 4.08 ± 0.34 | 0.33 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 120 | 6.7 ± 0.8 | 15.2 ± 1.5 | 1.69 ± 0.13 | 0.849 ± 0.010 | 90.8 | 3.38 ± 0.06 | 1.00 ± 0.00 | 4.93 ± 0.30 | 0.68 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 80 | 2.5 ± 0.5 | 4.2 ± 0.8 | 0.88 ± 0.05 | 0.822 ± 0.008 | 100.0 | 4.88 ± 0.07 | 1.00 ± 0.00 | 3.99 ± 0.33 | 0.33 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.0 ± 0.4 | 7.5 ± 0.9 | 2.48 ± 0.11 | 0.807 ± 0.015 | 89.2 | 3.57 ± 0.05 | 0.95 ± 0.02 | 5.09 ± 0.29 | 0.54 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.7 ± 0.9 | 4.4 ± 1.1 | 1.84 ± 0.13 | 0.822 ± 0.010 | 100.0 | 5.01 ± 0.06 | 0.98 ± 0.01 | 3.20 ± 0.24 | 0.32 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.4 ± 0.5 | 8.2 ± 1.0 | 2.57 ± 0.14 | 0.789 ± 0.014 | 70.0 | 3.81 ± 0.05 | 0.89 ± 0.01 | 4.73 ± 0.31 | 0.47 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.5 ± 1.2 | 5.6 ± 1.4 | 1.82 ± 0.13 | 0.796 ± 0.011 | 100.0 | 5.33 ± 0.06 | 0.92 ± 0.01 | 2.54 ± 0.25 | 0.29 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.4 ± 0.5 | 8.6 ± 1.1 | 2.61 ± 0.14 | 0.787 ± 0.015 | 69.8 | 3.80 ± 0.05 | 0.90 ± 0.01 | 4.78 ± 0.31 | 0.47 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 2.9 ± 0.9 | 4.9 ± 1.4 | 1.88 ± 0.17 | 0.798 ± 0.013 | 100.0 | 5.33 ± 0.08 | 0.92 ± 0.01 | 2.54 ± 0.31 | 0.29 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.2 ± 0.4 | 7.6 ± 0.9 | 2.41 ± 0.11 | 0.800 ± 0.014 | 85.0 | 3.63 ± 0.05 | 0.93 ± 0.02 | 4.93 ± 0.32 | 0.57 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.0 ± 0.9 | 4.7 ± 1.1 | 1.87 ± 0.13 | 0.801 ± 0.010 | 100.0 | 5.21 ± 0.06 | 0.94 ± 0.01 | 3.21 ± 0.27 | 0.31 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.4 ± 0.5 | 8.1 ± 1.0 | 2.45 ± 0.12 | 0.797 ± 0.014 | 84.5 | 3.63 ± 0.05 | 0.94 ± 0.02 | 4.98 ± 0.31 | 0.56 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 2.5 ± 1.2 | 3.9 ± 1.5 | 1.99 ± 0.19 | 0.799 ± 0.013 | 100.0 | 5.21 ± 0.07 | 0.95 ± 0.01 | 3.37 ± 0.33 | 0.32 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.2 ± 0.5 | 7.8 ± 1.0 | 2.59 ± 0.13 | 0.796 ± 0.013 | 73.3 | 3.75 ± 0.04 | 0.90 ± 0.01 | 4.69 ± 0.32 | 0.49 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.4 ± 1.1 | 5.3 ± 1.3 | 1.84 ± 0.13 | 0.794 ± 0.011 | 100.0 | 5.17 ± 0.06 | 0.94 ± 0.01 | 2.76 ± 0.28 | 0.30 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.1 ± 0.4 | 7.9 ± 1.0 | 2.63 ± 0.14 | 0.797 ± 0.014 | 71.6 | 3.75 ± 0.04 | 0.91 ± 0.01 | 4.72 ± 0.33 | 0.49 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 2.3 ± 0.8 | 4.1 ± 1.2 | 1.94 ± 0.19 | 0.795 ± 0.013 | 100.0 | 5.18 ± 0.07 | 0.95 ± 0.01 | 2.87 ± 0.33 | 0.30 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.0 ± 0.4 | 7.5 ± 0.9 | 2.58 ± 0.12 | 0.790 ± 0.015 | 76.7 | 3.81 ± 0.05 | 0.89 ± 0.01 | 4.76 ± 0.32 | 0.49 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.5 ± 0.7 | 4.2 ± 0.8 | 1.83 ± 0.13 | 0.810 ± 0.009 | 100.0 | 5.27 ± 0.06 | 0.93 ± 0.01 | 2.69 ± 0.26 | 0.29 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 116 | 3.3 ± 0.4 | 8.4 ± 1.1 | 2.63 ± 0.14 | 0.786 ± 0.015 | 78.4 | 3.80 ± 0.05 | 0.89 ± 0.01 | 4.77 ± 0.32 | 0.48 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 52 | 1.8 ± 0.5 | 3.0 ± 0.7 | 1.92 ± 0.19 | 0.807 ± 0.012 | 100.0 | 5.27 ± 0.07 | 0.93 ± 0.01 | 2.69 ± 0.30 | 0.30 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.2 ± 0.4 | 8.0 ± 0.9 | 2.61 ± 0.15 | 0.790 ± 0.014 | 69.2 | 3.74 ± 0.06 | 0.91 ± 0.01 | 4.79 ± 0.32 | 0.47 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 3.2 ± 1.0 | 5.1 ± 1.2 | 1.84 ± 0.13 | 0.796 ± 0.010 | 100.0 | 5.23 ± 0.06 | 0.93 ± 0.01 | 2.91 ± 0.25 | 0.30 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.8 ± 0.4 | 7.2 ± 1.0 | 2.41 ± 0.12 | 0.743 ± 0.013 | 78.3 | 3.75 ± 0.05 | 0.90 ± 0.02 | 4.77 ± 0.31 | 0.48 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 80 | 2.6 ± 0.9 | 4.2 ± 1.1 | 1.79 ± 0.13 | 0.717 ± 0.012 | 100.0 | 5.24 ± 0.06 | 0.93 ± 0.01 | 3.17 ± 0.28 | 0.30 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.1 ± 0.5 | 7.6 ± 1.0 | 2.46 ± 0.12 | 0.798 ± 0.014 | 75.0 | 3.72 ± 0.06 | 0.91 ± 0.01 | 4.94 ± 0.32 | 0.53 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.4 ± 0.6 | 4.0 ± 0.8 | 1.83 ± 0.13 | 0.803 ± 0.010 | 100.0 | 5.17 ± 0.06 | 0.95 ± 0.01 | 2.98 ± 0.27 | 0.31 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.5 ± 0.4 | 6.3 ± 0.9 | 2.35 ± 0.11 | 0.745 ± 0.012 | 81.7 | 3.72 ± 0.06 | 0.91 ± 0.01 | 4.97 ± 0.30 | 0.53 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 80 | 1.9 ± 0.5 | 3.3 ± 0.7 | 1.77 ± 0.13 | 0.732 ± 0.012 | 100.0 | 5.18 ± 0.06 | 0.94 ± 0.01 | 3.09 ± 0.27 | 0.31 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.9 ± 0.4 | 7.6 ± 1.1 | 2.62 ± 0.14 | 0.799 ± 0.014 | 76.7 | 3.69 ± 0.04 | 0.92 ± 0.01 | 4.76 ± 0.33 | 0.53 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.9 ± 0.9 | 4.7 ± 1.1 | 1.88 ± 0.14 | 0.797 ± 0.010 | 100.0 | 5.12 ± 0.06 | 0.95 ± 0.01 | 3.21 ± 0.29 | 0.31 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.6 ± 0.4 | 6.4 ± 0.9 | 2.38 ± 0.12 | 0.742 ± 0.014 | 86.7 | 3.69 ± 0.04 | 0.92 ± 0.01 | 4.71 ± 0.33 | 0.53 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 80 | 2.4 ± 0.8 | 3.9 ± 1.1 | 1.85 ± 0.14 | 0.714 ± 0.013 | 100.0 | 5.13 ± 0.06 | 0.95 ± 0.01 | 3.26 ± 0.29 | 0.31 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 120 | 3.4 ± 0.5 | 8.4 ± 1.1 | 2.61 ± 0.14 | 0.792 ± 0.015 | 80.8 | 3.81 ± 0.04 | 0.89 ± 0.01 | 4.72 ± 0.32 | 0.47 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 80 | 2.9 ± 0.8 | 4.7 ± 0.9 | 1.86 ± 0.14 | 0.804 ± 0.010 | 100.0 | 5.28 ± 0.06 | 0.93 ± 0.01 | 2.45 ± 0.25 | 0.29 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 120 | 2.8 ± 0.4 | 7.0 ± 1.0 | 2.37 ± 0.11 | 0.750 ± 0.012 | 86.7 | 3.80 ± 0.04 | 0.89 ± 0.01 | 4.61 ± 0.32 | 0.48 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 80 | 2.0 ± 0.5 | 3.4 ± 0.7 | 1.81 ± 0.14 | 0.726 ± 0.012 | 100.0 | 5.28 ± 0.06 | 0.92 ± 0.01 | 2.58 ± 0.25 | 0.29 |

## 3. F0-RMSE theo thanh (nửa cung; trung bình theo âm tiết, n = số âm tiết)

| Cấu hình | Phong cách | ngang | huyền | sắc | hỏi | ngã | nặng |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 1.38 (n 1258) | 1.28 (n 890) | 1.98 (n 941) | 1.63 (n 354) | 2.00 (n 246) | 1.55 (n 495) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 0.71 (n 1354) | 0.75 (n 798) | 0.86 (n 1046) | 0.98 (n 433) | 1.01 (n 142) | 1.17 (n 813) |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | (tất cả) | 1.03 (n 2612) | 1.03 (n 1688) | 1.39 (n 1987) | 1.28 (n 787) | 1.64 (n 388) | 1.31 (n 1308) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.32 (n 1268) | 1.96 (n 933) | 2.79 (n 949) | 2.28 (n 365) | 3.04 (n 250) | 2.28 (n 525) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 1358) | 1.68 (n 797) | 1.81 (n 1046) | 1.82 (n 431) | 2.26 (n 143) | 2.04 (n 813) |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.01 (n 2626) | 1.83 (n 1730) | 2.28 (n 1995) | 2.03 (n 796) | 2.76 (n 393) | 2.13 (n 1338) |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.40 (n 1268) | 1.93 (n 932) | 2.97 (n 944) | 2.33 (n 364) | 3.13 (n 250) | 2.28 (n 514) |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 1357) | 1.67 (n 799) | 1.78 (n 1045) | 1.87 (n 436) | 2.18 (n 143) | 2.07 (n 813) |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2625) | 1.81 (n 1731) | 2.35 (n 1989) | 2.08 (n 800) | 2.78 (n 393) | 2.15 (n 1327) |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.45 (n 1220) | 1.90 (n 893) | 3.04 (n 929) | 2.45 (n 350) | 3.22 (n 243) | 2.27 (n 488) |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 839) | 1.77 (n 525) | 1.84 (n 707) | 1.90 (n 293) | 2.34 (n 85) | 2.09 (n 563) |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.15 (n 2059) | 1.85 (n 1418) | 2.52 (n 1636) | 2.20 (n 643) | 2.99 (n 328) | 2.17 (n 1051) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.29 (n 1268) | 1.92 (n 930) | 2.68 (n 953) | 2.23 (n 360) | 2.75 (n 248) | 2.39 (n 514) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.74 (n 1356) | 1.77 (n 797) | 1.81 (n 1047) | 1.94 (n 425) | 2.21 (n 142) | 2.11 (n 808) |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.00 (n 2624) | 1.85 (n 1727) | 2.23 (n 2000) | 2.08 (n 785) | 2.56 (n 390) | 2.21 (n 1322) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.33 (n 1220) | 1.88 (n 899) | 2.78 (n 933) | 2.28 (n 354) | 2.88 (n 242) | 2.26 (n 500) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.78 (n 831) | 1.93 (n 511) | 1.89 (n 703) | 2.04 (n 277) | 2.36 (n 85) | 2.21 (n 552) |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.11 (n 2051) | 1.90 (n 1410) | 2.40 (n 1636) | 2.17 (n 631) | 2.75 (n 327) | 2.23 (n 1052) |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.39 (n 1265) | 2.01 (n 931) | 2.99 (n 952) | 2.34 (n 363) | 3.20 (n 249) | 2.32 (n 515) |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 1353) | 1.74 (n 798) | 1.79 (n 1046) | 1.92 (n 427) | 2.24 (n 142) | 2.07 (n 811) |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2618) | 1.88 (n 1729) | 2.36 (n 1998) | 2.11 (n 790) | 2.85 (n 391) | 2.17 (n 1326) |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.44 (n 1218) | 1.91 (n 900) | 3.21 (n 929) | 2.34 (n 349) | 3.16 (n 244) | 2.30 (n 500) |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.78 (n 834) | 1.90 (n 518) | 1.85 (n 704) | 1.88 (n 285) | 2.44 (n 85) | 2.17 (n 556) |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.17 (n 2052) | 1.91 (n 1418) | 2.62 (n 1633) | 2.13 (n 634) | 2.97 (n 329) | 2.23 (n 1056) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.41 (n 1268) | 1.91 (n 932) | 3.12 (n 952) | 2.15 (n 363) | 3.12 (n 246) | 2.34 (n 517) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.69 (n 1355) | 1.73 (n 797) | 1.78 (n 1048) | 1.86 (n 429) | 2.10 (n 142) | 2.05 (n 813) |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2623) | 1.83 (n 1729) | 2.42 (n 2000) | 1.99 (n 792) | 2.75 (n 388) | 2.16 (n 1330) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.49 (n 1217) | 1.89 (n 904) | 3.24 (n 930) | 2.26 (n 355) | 3.17 (n 240) | 2.26 (n 505) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.72 (n 837) | 1.87 (n 515) | 1.83 (n 703) | 1.96 (n 284) | 2.31 (n 85) | 2.13 (n 548) |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.18 (n 2054) | 1.88 (n 1419) | 2.63 (n 1633) | 2.12 (n 639) | 2.95 (n 325) | 2.19 (n 1053) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.38 (n 1268) | 1.92 (n 925) | 3.17 (n 951) | 2.26 (n 356) | 3.17 (n 250) | 2.30 (n 510) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.73 (n 1360) | 1.66 (n 798) | 1.81 (n 1048) | 1.85 (n 433) | 2.16 (n 143) | 2.06 (n 815) |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.04 (n 2628) | 1.80 (n 1723) | 2.46 (n 1999) | 2.03 (n 789) | 2.80 (n 393) | 2.15 (n 1325) |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 2.24 (n 1267) | 1.90 (n 935) | 2.77 (n 947) | 2.17 (n 363) | 3.07 (n 249) | 2.16 (n 535) |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 1.71 (n 1353) | 1.63 (n 796) | 1.80 (n 1044) | 1.71 (n 423) | 2.11 (n 142) | 1.93 (n 805) |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | (tất cả) | 1.96 (n 2620) | 1.78 (n 1731) | 2.26 (n 1991) | 1.93 (n 786) | 2.72 (n 391) | 2.02 (n 1340) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.31 (n 1268) | 1.94 (n 928) | 2.80 (n 953) | 2.25 (n 364) | 2.86 (n 250) | 2.32 (n 513) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.70 (n 1360) | 1.72 (n 798) | 1.79 (n 1044) | 1.86 (n 431) | 2.09 (n 143) | 2.07 (n 813) |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.00 (n 2628) | 1.84 (n 1726) | 2.27 (n 1997) | 2.04 (n 795) | 2.58 (n 393) | 2.16 (n 1326) |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 2.21 (n 1268) | 1.96 (n 934) | 2.56 (n 945) | 2.15 (n 362) | 3.00 (n 247) | 2.23 (n 530) |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 1.69 (n 1358) | 1.66 (n 796) | 1.78 (n 1041) | 1.72 (n 421) | 2.08 (n 142) | 1.90 (n 799) |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | (tất cả) | 1.94 (n 2626) | 1.82 (n 1730) | 2.15 (n 1986) | 1.92 (n 783) | 2.67 (n 389) | 2.03 (n 1329) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.44 (n 1264) | 1.96 (n 935) | 3.10 (n 952) | 2.30 (n 364) | 3.18 (n 248) | 2.27 (n 521) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.75 (n 1357) | 1.78 (n 797) | 1.83 (n 1046) | 1.91 (n 426) | 2.27 (n 142) | 2.10 (n 805) |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.08 (n 2621) | 1.88 (n 1732) | 2.44 (n 1998) | 2.09 (n 790) | 2.85 (n 390) | 2.17 (n 1326) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 2.26 (n 1266) | 1.93 (n 936) | 2.69 (n 955) | 2.21 (n 365) | 2.95 (n 238) | 2.13 (n 533) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 1.73 (n 1340) | 1.75 (n 778) | 1.82 (n 1030) | 1.77 (n 398) | 2.17 (n 140) | 2.01 (n 782) |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | (tất cả) | 1.99 (n 2606) | 1.85 (n 1714) | 2.24 (n 1985) | 1.98 (n 763) | 2.67 (n 378) | 2.06 (n 1315) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 2.48 (n 1267) | 1.91 (n 938) | 3.04 (n 947) | 2.29 (n 363) | 3.25 (n 245) | 2.32 (n 515) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 1.71 (n 1354) | 1.76 (n 795) | 1.79 (n 1042) | 1.88 (n 429) | 2.22 (n 142) | 2.12 (n 805) |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | (tất cả) | 2.09 (n 2621) | 1.85 (n 1733) | 2.38 (n 1989) | 2.07 (n 792) | 2.87 (n 387) | 2.20 (n 1320) |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 2.27 (n 1268) | 1.93 (n 942) | 2.64 (n 944) | 2.16 (n 368) | 2.86 (n 235) | 2.18 (n 534) |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 1.70 (n 1350) | 1.70 (n 780) | 1.77 (n 1031) | 1.77 (n 404) | 2.15 (n 139) | 1.98 (n 775) |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | (tất cả) | 1.98 (n 2618) | 1.83 (n 1722) | 2.19 (n 1975) | 1.95 (n 772) | 2.60 (n 374) | 2.06 (n 1309) |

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
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.2 ± 0.7 | 10.3 ± 1.4 | 2.15 ± 0.18 | 0.872 ± 0.011 | 100.0 | 100.0 | 3.57 ± 0.05 | 0.99 ± 0.02 | 5.67 ± 0.52 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.8 ± 0.7 | 6.7 ± 1.6 | 2.19 ± 0.12 | 0.821 ± 0.014 | 100.0 | 67.5 | 3.79 ± 0.07 | 0.92 ± 0.02 | 5.38 ± 0.40 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.0 ± 0.7 | 5.4 ± 1.5 | 3.10 ± 0.13 | 0.726 ± 0.026 | 100.0 | 100.0 | 3.35 ± 0.07 | 0.95 ± 0.03 | 4.22 ± 0.49 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.4 ± 1.7 | 5.1 ± 1.9 | 2.21 ± 0.19 | 0.828 ± 0.015 | 100.0 | 100.0 | 5.06 ± 0.09 | 0.96 ± 0.02 | 3.50 ± 0.30 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.1 ± 0.7 | 3.6 ± 1.0 | 1.47 ± 0.05 | 0.815 ± 0.013 | 100.0 | 100.0 | 4.96 ± 0.07 | 0.99 ± 0.02 | 2.90 ± 0.36 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.6 ± 0.8 | 11.0 ± 1.7 | 2.19 ± 0.18 | 0.858 ± 0.012 | 100.0 | 97.5 | 3.77 ± 0.06 | 0.93 ± 0.02 | 5.17 ± 0.58 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.2 ± 0.7 | 7.9 ± 1.6 | 2.09 ± 0.13 | 0.787 ± 0.015 | 100.0 | 12.5 | 4.06 ± 0.07 | 0.85 ± 0.02 | 5.12 ± 0.42 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.3 ± 0.7 | 5.7 ± 1.4 | 3.43 ± 0.14 | 0.724 ± 0.024 | 100.0 | 100.0 | 3.58 ± 0.06 | 0.89 ± 0.03 | 3.90 ± 0.54 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 4.2 ± 2.0 | 6.4 ± 2.4 | 2.22 ± 0.18 | 0.813 ± 0.015 | 100.0 | 100.0 | 5.29 ± 0.10 | 0.92 ± 0.02 | 2.67 ± 0.38 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.8 ± 1.2 | 4.7 ± 1.3 | 1.43 ± 0.05 | 0.780 ± 0.013 | 100.0 | 100.0 | 5.36 ± 0.08 | 0.91 ± 0.02 | 2.40 ± 0.33 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 39 | 4.6 ± 0.8 | 11.6 ± 1.8 | 2.28 ± 0.19 | 0.858 ± 0.013 | 100.0 | 100.0 | 3.76 ± 0.06 | 0.93 ± 0.02 | 5.18 ± 0.58 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.4 ± 0.8 | 8.1 ± 1.7 | 2.11 ± 0.12 | 0.790 ± 0.014 | 100.0 | 12.5 | 4.05 ± 0.07 | 0.86 ± 0.02 | 5.10 ± 0.42 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 37 | 2.0 ± 0.6 | 6.0 ± 1.6 | 3.50 ± 0.15 | 0.708 ± 0.023 | 100.0 | 100.0 | 3.56 ± 0.06 | 0.90 ± 0.03 | 4.00 ± 0.56 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 27 | 3.3 ± 1.6 | 5.6 ± 2.5 | 2.29 ± 0.23 | 0.815 ± 0.017 | 100.0 | 100.0 | 5.30 ± 0.12 | 0.92 ± 0.02 | 2.52 ± 0.45 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 25 | 2.4 ± 0.8 | 4.2 ± 1.3 | 1.45 ± 0.07 | 0.780 ± 0.017 | 100.0 | 100.0 | 5.37 ± 0.09 | 0.93 ± 0.02 | 2.56 ± 0.42 |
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
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.7 ± 0.7 | 10.9 ± 1.5 | 2.33 ± 0.19 | 0.859 ± 0.012 | 100.0 | 97.5 | 3.75 ± 0.05 | 0.94 ± 0.02 | 5.33 ± 0.63 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.9 ± 0.8 | 6.8 ± 1.7 | 2.11 ± 0.13 | 0.802 ± 0.011 | 100.0 | 22.5 | 3.92 ± 0.06 | 0.88 ± 0.02 | 5.10 ± 0.46 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.9 ± 0.5 | 5.7 ± 1.4 | 3.32 ± 0.16 | 0.729 ± 0.023 | 100.0 | 100.0 | 3.56 ± 0.06 | 0.89 ± 0.03 | 3.65 ± 0.44 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.4 ± 1.6 | 5.2 ± 2.1 | 2.25 ± 0.19 | 0.811 ± 0.015 | 100.0 | 100.0 | 5.12 ± 0.11 | 0.95 ± 0.02 | 3.12 ± 0.40 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 3.4 ± 1.5 | 5.3 ± 1.6 | 1.43 ± 0.05 | 0.777 ± 0.015 | 100.0 | 100.0 | 5.23 ± 0.07 | 0.94 ± 0.01 | 2.40 ± 0.36 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 39 | 4.3 ± 0.8 | 10.7 ± 1.8 | 2.40 ± 0.18 | 0.859 ± 0.013 | 100.0 | 97.4 | 3.75 ± 0.05 | 0.94 ± 0.02 | 5.28 ± 0.63 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.7 ± 0.6 | 6.7 ± 1.5 | 2.12 ± 0.13 | 0.806 ± 0.013 | 100.0 | 20.0 | 3.91 ± 0.06 | 0.88 ± 0.02 | 5.15 ± 0.46 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 37 | 2.3 ± 0.6 | 6.3 ± 1.3 | 3.42 ± 0.15 | 0.722 ± 0.020 | 100.0 | 100.0 | 3.57 ± 0.06 | 0.90 ± 0.03 | 3.68 ± 0.46 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 27 | 2.2 ± 1.4 | 3.7 ± 2.0 | 2.43 ± 0.24 | 0.804 ± 0.016 | 100.0 | 100.0 | 5.14 ± 0.12 | 0.95 ± 0.02 | 3.15 ± 0.48 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 25 | 2.4 ± 0.8 | 4.6 ± 1.3 | 1.42 ± 0.07 | 0.784 ± 0.019 | 100.0 | 100.0 | 5.23 ± 0.08 | 0.95 ± 0.02 | 2.56 ± 0.42 |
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
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.0 ± 0.8 | 10.0 ± 1.8 | 2.19 ± 0.19 | 0.858 ± 0.012 | 100.0 | 97.5 | 3.75 ± 0.05 | 0.94 ± 0.02 | 5.25 ± 0.60 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.5 ± 0.7 | 8.5 ± 1.4 | 2.09 ± 0.12 | 0.790 ± 0.014 | 100.0 | 10.0 | 4.03 ± 0.07 | 0.86 ± 0.02 | 5.22 ± 0.42 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.0 ± 0.5 | 5.7 ± 1.3 | 3.56 ± 0.14 | 0.721 ± 0.026 | 100.0 | 100.0 | 3.44 ± 0.06 | 0.92 ± 0.03 | 3.90 ± 0.52 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.6 ± 1.8 | 5.5 ± 2.1 | 2.22 ± 0.20 | 0.811 ± 0.014 | 100.0 | 100.0 | 5.24 ± 0.10 | 0.93 ± 0.02 | 3.25 ± 0.35 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.7 ± 1.1 | 4.7 ± 1.3 | 1.45 ± 0.05 | 0.782 ± 0.013 | 100.0 | 100.0 | 5.23 ± 0.06 | 0.94 ± 0.01 | 2.58 ± 0.34 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.2 ± 0.7 | 10.5 ± 1.6 | 1.99 ± 0.16 | 0.798 ± 0.017 | 100.0 | 97.5 | 3.76 ± 0.05 | 0.94 ± 0.02 | 5.03 ± 0.61 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.6 ± 0.6 | 6.3 ± 1.3 | 2.09 ± 0.13 | 0.718 ± 0.017 | 100.0 | 37.5 | 4.03 ± 0.07 | 0.86 ± 0.02 | 5.22 ± 0.44 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.7 ± 0.6 | 4.8 ± 1.6 | 3.16 ± 0.14 | 0.712 ± 0.024 | 100.0 | 100.0 | 3.46 ± 0.06 | 0.92 ± 0.03 | 4.05 ± 0.51 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_01 | News | 40 | 3.3 ± 1.7 | 4.9 ± 2.1 | 2.12 ± 0.21 | 0.726 ± 0.020 | 100.0 | 100.0 | 5.24 ± 0.10 | 0.93 ± 0.02 | 3.45 ± 0.38 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_02 | News | 40 | 1.9 ± 0.6 | 3.4 ± 0.9 | 1.45 ± 0.05 | 0.709 ± 0.014 | 100.0 | 100.0 | 5.24 ± 0.06 | 0.94 ± 0.01 | 2.90 ± 0.38 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.7 ± 0.8 | 10.7 ± 1.6 | 2.09 ± 0.18 | 0.863 ± 0.010 | 100.0 | 100.0 | 3.70 ± 0.05 | 0.95 ± 0.02 | 5.45 ± 0.56 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.8 ± 0.7 | 6.7 ± 1.4 | 2.14 ± 0.12 | 0.803 ± 0.017 | 100.0 | 25.0 | 4.02 ± 0.07 | 0.86 ± 0.02 | 5.38 ± 0.41 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.9 ± 0.6 | 5.2 ± 1.5 | 3.16 ± 0.14 | 0.729 ± 0.024 | 100.0 | 100.0 | 3.42 ± 0.07 | 0.93 ± 0.03 | 4.00 ± 0.55 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.5 ± 1.0 | 4.1 ± 1.3 | 2.22 ± 0.18 | 0.799 ± 0.014 | 100.0 | 100.0 | 5.19 ± 0.09 | 0.94 ± 0.02 | 3.23 ± 0.38 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.2 ± 0.6 | 3.9 ± 0.8 | 1.44 ± 0.06 | 0.807 ± 0.013 | 100.0 | 100.0 | 5.14 ± 0.07 | 0.95 ± 0.02 | 2.73 ± 0.36 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 3.6 ± 0.7 | 8.7 ± 1.7 | 1.99 ± 0.17 | 0.788 ± 0.016 | 100.0 | 97.5 | 3.70 ± 0.05 | 0.95 ± 0.02 | 5.17 ± 0.60 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.3 ± 0.5 | 6.0 ± 1.3 | 2.14 ± 0.13 | 0.735 ± 0.017 | 100.0 | 47.5 | 4.02 ± 0.07 | 0.86 ± 0.02 | 5.33 ± 0.42 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.6 ± 0.6 | 4.1 ± 1.3 | 2.92 ± 0.13 | 0.711 ± 0.024 | 100.0 | 100.0 | 3.43 ± 0.07 | 0.93 ± 0.03 | 4.42 ± 0.50 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.2 ± 0.9 | 3.7 ± 1.2 | 2.12 ± 0.20 | 0.740 ± 0.018 | 100.0 | 100.0 | 5.19 ± 0.09 | 0.94 ± 0.02 | 3.23 ± 0.37 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_02 | News | 40 | 1.7 ± 0.5 | 3.0 ± 0.7 | 1.42 ± 0.06 | 0.725 ± 0.016 | 100.0 | 100.0 | 5.16 ± 0.06 | 0.95 ± 0.01 | 2.95 ± 0.39 |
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
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.9 ± 0.9 | 11.7 ± 2.0 | 2.23 ± 0.17 | 0.857 ± 0.012 | 100.0 | 97.5 | 3.82 ± 0.05 | 0.92 ± 0.02 | 5.40 ± 0.59 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 3.3 ± 0.8 | 7.8 ± 1.7 | 2.15 ± 0.13 | 0.794 ± 0.017 | 100.0 | 45.0 | 3.97 ± 0.06 | 0.87 ± 0.02 | 5.22 ± 0.39 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 2.0 ± 0.6 | 5.7 ± 1.6 | 3.44 ± 0.15 | 0.724 ± 0.025 | 100.0 | 100.0 | 3.64 ± 0.06 | 0.87 ± 0.03 | 3.52 ± 0.48 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_01 | News | 40 | 2.6 ± 1.0 | 4.2 ± 1.2 | 2.29 ± 0.20 | 0.805 ± 0.015 | 100.0 | 100.0 | 5.20 ± 0.10 | 0.94 ± 0.02 | 2.85 ± 0.32 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | news_02 | News | 40 | 3.2 ± 1.3 | 5.2 ± 1.4 | 1.44 ± 0.05 | 0.803 ± 0.014 | 100.0 | 100.0 | 5.35 ± 0.07 | 0.92 ± 0.02 | 2.05 ± 0.34 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | anh_khoi | Audiobook | 40 | 4.1 ± 0.8 | 10.1 ± 1.8 | 2.00 ± 0.17 | 0.795 ± 0.015 | 100.0 | 95.0 | 3.82 ± 0.05 | 0.92 ± 0.02 | 4.95 ± 0.60 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | hong_nhung | Audiobook | 40 | 2.8 ± 0.7 | 6.8 ± 1.6 | 2.16 ± 0.13 | 0.743 ± 0.016 | 100.0 | 65.0 | 3.96 ± 0.06 | 0.87 ± 0.02 | 5.20 ± 0.41 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | manh_tuan | Audiobook | 40 | 1.5 ± 0.6 | 4.1 ± 1.3 | 2.96 ± 0.14 | 0.714 ± 0.023 | 100.0 | 100.0 | 3.64 ± 0.06 | 0.87 ± 0.03 | 3.67 ± 0.52 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_01 | News | 40 | 1.7 ± 0.7 | 3.0 ± 1.0 | 2.17 ± 0.23 | 0.732 ± 0.020 | 100.0 | 100.0 | 5.20 ± 0.10 | 0.94 ± 0.02 | 3.00 ± 0.33 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | news_02 | News | 40 | 2.2 ± 0.7 | 3.7 ± 0.9 | 1.45 ± 0.05 | 0.720 ± 0.015 | 100.0 | 100.0 | 5.37 ± 0.07 | 0.91 ± 0.02 | 2.15 ± 0.33 |

## 5. Đặc trưng của bộ phân loại phong cách (trung bình theo câu)

Lớp: Audiobook, News. Kiểm định chéo loại trừ theo người nói; dòng audio thật = độ chính xác trên audio thật của giọng bị giữ lại (trần của phép đo).

| Cấu hình | Phong cách | tốc độ đọc (âm tiết/s) | tốc độ phát âm, bỏ ngừng (âm tiết/s) | số ngừng / âm tiết | độ dài ngừng TB (s) | tỉ lệ thời gian ngừng | biên độ F0 p10–p90 (nửa cung) | độ lệch chuẩn F0 (nửa cung) | |ΔF0| TB (nửa cung/s) | nPVI độ dài âm tiết | độ lệch log độ dài âm tiết | độ lệch năng lượng âm tiết (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | Audiobook | 3.38 | 5.01 | 0.14 | 0.71 | 0.32 | 10.18 | 3.80 | 53.97 | 29.23 | 0.28 | 2.33 |
| Audio thật (mốc) | News | 4.88 | 5.50 | 0.07 | 0.33 | 0.11 | 7.29 | 2.78 | 53.16 | 29.61 | 0.29 | 2.74 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | Audiobook | 3.38 | 4.99 | 0.14 | 0.71 | 0.31 | 10.84 | 4.05 | 59.83 | 29.90 | 0.29 | 2.51 |
| Mel thật → HiFi-GAN (mốc vocoder, hifigan_ft) | News | 4.88 | 5.48 | 0.07 | 0.33 | 0.11 | 6.74 | 2.62 | 54.17 | 30.49 | 0.30 | 2.95 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.57 | 4.94 | 0.14 | 0.56 | 0.28 | 10.24 | 3.85 | 57.22 | 24.98 | 0.24 | 2.12 |
| ct_abc_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.01 | 5.50 | 0.06 | 0.32 | 0.09 | 7.34 | 2.84 | 58.51 | 25.53 | 0.25 | 2.32 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 4.98 | 0.13 | 0.49 | 0.24 | 10.11 | 3.78 | 57.50 | 24.86 | 0.24 | 2.09 |
| p3_2b_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.33 | 5.71 | 0.04 | 0.28 | 0.07 | 7.08 | 2.74 | 56.94 | 26.22 | 0.25 | 2.42 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.80 | 4.97 | 0.13 | 0.48 | 0.23 | 10.37 | 3.88 | 56.85 | 25.00 | 0.24 | 2.29 |
| p3_2b_step004999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.33 | 5.71 | 0.04 | 0.28 | 0.07 | 7.38 | 2.84 | 56.92 | 25.44 | 0.23 | 2.60 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.63 | 5.05 | 0.14 | 0.59 | 0.28 | 9.89 | 3.68 | 54.87 | 25.42 | 0.24 | 2.10 |
| p3_2b_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.21 | 5.72 | 0.06 | 0.31 | 0.09 | 7.39 | 2.82 | 58.67 | 26.38 | 0.25 | 2.56 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.63 | 5.05 | 0.14 | 0.58 | 0.28 | 10.19 | 3.80 | 55.62 | 25.45 | 0.24 | 2.29 |
| p3_2b_step009999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.21 | 5.75 | 0.06 | 0.31 | 0.09 | 7.73 | 2.93 | 58.13 | 25.98 | 0.24 | 2.82 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.75 | 4.92 | 0.13 | 0.51 | 0.24 | 9.76 | 3.68 | 57.12 | 25.42 | 0.24 | 2.22 |
| p3_2b_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.17 | 5.57 | 0.05 | 0.29 | 0.07 | 7.35 | 2.82 | 59.63 | 26.15 | 0.25 | 2.35 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.75 | 4.93 | 0.13 | 0.51 | 0.24 | 10.16 | 3.81 | 58.02 | 25.57 | 0.24 | 2.43 |
| p3_2b_step014999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.18 | 5.60 | 0.05 | 0.29 | 0.07 | 7.65 | 2.94 | 60.10 | 25.71 | 0.23 | 2.56 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 5.03 | 0.13 | 0.50 | 0.24 | 10.18 | 3.80 | 57.21 | 25.54 | 0.24 | 2.11 |
| p3_2b_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.27 | 5.67 | 0.05 | 0.29 | 0.07 | 7.05 | 2.70 | 57.80 | 26.47 | 0.25 | 2.15 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.80 | 4.99 | 0.13 | 0.49 | 0.24 | 10.54 | 3.92 | 57.24 | 25.72 | 0.25 | 2.28 |
| p3_2b_step019999_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.27 | 5.68 | 0.05 | 0.29 | 0.07 | 7.32 | 2.79 | 58.47 | 26.31 | 0.25 | 2.33 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.74 | 4.89 | 0.13 | 0.49 | 0.23 | 10.13 | 3.78 | 57.27 | 25.39 | 0.24 | 2.24 |
| p3_v2_step004999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.23 | 5.68 | 0.05 | 0.30 | 0.08 | 7.07 | 2.75 | 57.12 | 26.21 | 0.24 | 2.54 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 3.75 | 4.92 | 0.13 | 0.50 | 0.24 | 9.62 | 3.63 | 52.72 | 24.77 | 0.23 | 2.08 |
| p3_v2_step004999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 5.24 | 5.72 | 0.05 | 0.30 | 0.08 | 7.40 | 2.82 | 60.84 | 26.35 | 0.24 | 2.50 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.72 | 5.08 | 0.14 | 0.55 | 0.27 | 10.03 | 3.74 | 56.27 | 25.20 | 0.24 | 2.10 |
| p3_v2_step009999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.17 | 5.62 | 0.05 | 0.31 | 0.08 | 7.33 | 2.81 | 57.79 | 26.47 | 0.25 | 2.41 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 3.72 | 5.11 | 0.14 | 0.54 | 0.27 | 9.40 | 3.55 | 50.79 | 24.80 | 0.24 | 2.20 |
| p3_v2_step009999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 5.18 | 5.66 | 0.05 | 0.31 | 0.08 | 7.58 | 2.85 | 59.99 | 26.42 | 0.25 | 2.48 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.94 | 0.13 | 0.54 | 0.25 | 9.99 | 3.74 | 57.65 | 24.86 | 0.23 | 2.26 |
| p3_v2_step014999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.12 | 5.60 | 0.06 | 0.31 | 0.09 | 7.58 | 2.91 | 59.26 | 26.42 | 0.24 | 2.40 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 3.69 | 4.95 | 0.13 | 0.55 | 0.25 | 9.65 | 3.65 | 53.19 | 24.24 | 0.23 | 2.14 |
| p3_v2_step014999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 5.13 | 5.62 | 0.06 | 0.31 | 0.09 | 8.04 | 2.99 | 61.94 | 26.18 | 0.24 | 2.35 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | Audiobook | 3.81 | 4.97 | 0.13 | 0.49 | 0.23 | 10.57 | 3.94 | 57.01 | 25.77 | 0.24 | 2.18 |
| p3_v2_step019999_round_t0.3_k1_sc_hifigan_ft_idaudio (ID + audio mẫu) | News | 5.28 | 5.63 | 0.04 | 0.28 | 0.06 | 7.35 | 2.80 | 58.07 | 27.98 | 0.26 | 2.41 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | Audiobook | 3.80 | 4.95 | 0.13 | 0.49 | 0.23 | 9.92 | 3.74 | 51.92 | 25.93 | 0.25 | 2.22 |
| p3_v2_step019999_round_t0.3_k1_sc_idaudio (ID + audio mẫu) | News | 5.28 | 5.65 | 0.04 | 0.28 | 0.07 | 7.60 | 2.83 | 59.87 | 27.74 | 0.26 | 2.44 |

Đọc kết quả:
- Hàng audio thật là mốc của từng chỉ số; hàng mel thật → HiFi-GAN tách phần do vocoder: khoảng cách thật → vocoder là lỗi vocoder, vocoder → cấu hình là lỗi mô hình âm học.
- F0-RMSE đo dáng đường cao độ trong từng âm tiết so với audio thật cùng câu (đã bỏ lệch âm vực chung của giọng); lớn ở một thanh nghĩa là thanh đó bị méo. Hàng vocoder cho mức sai của chính phép đo (căn chỉnh, dò F0).
- Phân loại phong cách: audio sinh đạt gần hàng audio thật nghĩa là cách đọc (nhịp, ngừng, cao độ) giữ được đặc trưng của phong cách, không phải chỉ nhờ âm sắc (đặc trưng không chứa âm vực hay phổ).
- Tỉ lệ độ dài < 1 và ngừng sinh/thật < 1: lời sinh ra bị rút ngắn, mất khoảng ngừng (bộ độ dài tất định).
- UTMOS học trên tiếng Anh: chỉ so giữa các hàng, không so với số công bố.
- RTF đo trên máy đã sinh; chỉ so các hàng sinh trên cùng máy.

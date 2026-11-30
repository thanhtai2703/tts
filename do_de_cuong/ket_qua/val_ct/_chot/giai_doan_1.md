# Chốt phương án — giai đoạn 1: từng nút một (`ct_abc_step019999`)

- Mốc: `ct_abc_step019999_round_t0.3_idaudio` (T 0.3, 10 bước, DUR_T theo ckpt, CFG 1, khử rè 0.00025 · ID + audio mẫu). Mỗi hàng chỉ đổi MỘT nút; cột là hiệu ghép cặp theo câu so với mốc, [khoảng tin cậy 95 %]. 200 câu, 5 giọng.
- Luật chọn: xem đầu `matcha_prep/chot_phuong_an.py`. Chiều tốt: lỗi mới, CER, lệch biên độ F0, F0-RMSE, ngừng thêm, RTF càng thấp càng tốt; SECS, phong cách, ngừng ở phẩy, UTMOS càng cao càng tốt; tỉ lệ độ dài gần 1.

## DUR_T (nhiệt độ lấy mẫu độ dài, sửa đổi C)

| Cấu hình | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **mốc** `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 | — |
| `ct_abc_step019999_round_t0.3_dt0_idaudio` | +1.31 [+0.53; +2.09] | +0.90 [+0.40; +1.40] | -0.035 [-0.039; -0.031] | -0.035 [-0.038; -0.031] | -39.5 [-46.3; -32.7] | -0.25 [-0.26; -0.23] | -16.4 [-21.2; -11.6] | -0.41 [-0.51; -0.32] | +0.014 [+0.004; +0.024] | -0.03 [-0.06; +0.00] | -0.13 [-0.17; -0.09] | 0.041 ± 0.001 | SECS -0.035; phong cách -39.5 điểm; tỉ lệ độ dài 0.72; lỗi mới có thể tăng (cận trên +2.09) |
| `ct_abc_step019999_round_t0.3_dt0.5_idaudio` | +0.48 [-0.21; +1.17] | +0.45 [+0.02; +0.88] | -0.013 [-0.017; -0.010] | -0.014 [-0.017; -0.011] | -18.0 [-23.3; -12.7] | -0.19 [-0.20; -0.18] | -10.3 [-15.3; -5.3] | -0.34 [-0.43; -0.24] | -0.007 [-0.016; +0.002] | -0.05 [-0.08; -0.02] | +0.02 [-0.00; +0.05] | 0.039 ± 0.001 | SECS -0.013; phong cách -18.0 điểm; tỉ lệ độ dài 0.78; lỗi mới có thể tăng (cận trên +1.17) |
| `ct_abc_step019999_round_t0.3_dt0.7_idaudio` | +0.53 [-0.18; +1.23] | +0.50 [+0.06; +0.94] | -0.007 [-0.010; -0.003] | -0.008 [-0.010; -0.005] | -11.0 [-15.3; -6.7] | -0.13 [-0.14; -0.12] | -6.1 [-10.3; -1.8] | -0.23 [-0.33; -0.14] | -0.003 [-0.013; +0.006] | -0.03 [-0.06; +0.00] | +0.02 [-0.00; +0.05] | 0.037 ± 0.001 | phong cách -11.0 điểm; tỉ lệ độ dài 0.84; lỗi mới có thể tăng (cận trên +1.23) |

**Chọn:** không mức nào vừa qua rào vừa cải thiện có ý nghĩa: giữ theo checkpoint.

## Temperature của decoder

| Cấu hình | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **mốc** `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 | — |
| `ct_abc_step019999_round_t0.5_idaudio` | +1.23 [+0.54; +1.92] | +0.66 [+0.27; +1.05] | +0.005 [+0.002; +0.007] | +0.004 [+0.001; +0.007] | -0.5 [-4.8; +3.8] | -0.01 [-0.02; +0.00] | -0.7 [-4.8; +3.4] | -0.01 [-0.11; +0.10] | -0.006 [-0.016; +0.005] | +0.05 [+0.01; +0.08] | -0.03 [-0.05; -0.00] | 0.034 ± 0.001 | lỗi mới có thể tăng (cận trên +1.92) |
| `ct_abc_step019999_round_idaudio` | +2.22 [+1.45; +3.00] | +1.39 [+0.96; +1.83] | +0.013 [+0.009; +0.016] | +0.013 [+0.010; +0.016] | +0.5 [-3.3; +4.3] | -0.00 [-0.02; +0.01] | -0.6 [-4.8; +3.6] | +0.03 [-0.08; +0.14] | -0.004 [-0.015; +0.007] | +0.09 [+0.06; +0.13] | -0.09 [-0.11; -0.06] | 0.034 ± 0.001 | lỗi mới có thể tăng (cận trên +3.00) |

**Chọn:** không mức nào vừa qua rào vừa giảm lệch biên độ F0 có ý nghĩa: giữ 0.3.

## Số bước ODE

| Cấu hình | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **mốc** `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 | — |
| `ct_abc_step019999_round_s4_t0.3_idaudio` | +0.34 [-0.37; +1.05] | +0.25 [-0.17; +0.67] | -0.003 [-0.006; -0.000] | -0.004 [-0.006; -0.001] | +2.0 [-1.9; +5.9] | -0.00 [-0.02; +0.01] | -0.2 [-4.9; +4.5] | -0.04 [-0.14; +0.06] | -0.001 [-0.011; +0.008] | +0.01 [-0.02; +0.04] | -0.07 [-0.09; -0.04] | 0.027 ± 0.001 | lỗi mới có thể tăng (cận trên +1.05) |
| `ct_abc_step019999_round_s20_t0.3_idaudio` | +0.51 [-0.25; +1.27] | +0.48 [-0.06; +1.02] | +0.000 [-0.003; +0.003] | -0.000 [-0.003; +0.002] | +0.0 [-3.4; +3.4] | -0.02 [-0.03; -0.00] | -0.7 [-4.8; +3.5] | -0.07 [-0.17; +0.02] | -0.006 [-0.016; +0.003] | -0.01 [-0.04; +0.02] | +0.03 [+0.01; +0.05] | 0.047 ± 0.002 | lỗi mới có thể tăng (cận trên +1.27) |

**Chọn:** giữ 10 bước.

## CFG (sửa đổi B)

| Cấu hình | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **mốc** `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 | — |
| `ct_abc_step019999_round_t0.3_cfg2-giong_idaudio` | +2.01 [+1.17; +2.85] | +1.35 [+0.77; +1.94] | +0.012 [+0.005; +0.018] | +0.011 [+0.006; +0.017] | +0.0 [-3.1; +3.1] | -0.01 [-0.02; +0.00] | -4.6 [-9.5; +0.2] | -0.06 [-0.16; +0.05] | +0.006 [-0.006; +0.018] | +0.06 [+0.03; +0.10] | -0.00 [-0.03; +0.02] | 0.049 ± 0.002 | lỗi mới có thể tăng (cận trên +2.85) |

**Chọn:** không mức nào tăng SECS đủ mà vẫn qua rào: tắt CFG (w = 1).

## Khử rè HiFi-GAN (denoiser)

| Cấu hình | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **mốc** `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 | — |
| `ct_abc_step019999_round_t0.3_kr0.02_idaudio` | +1.51 [+0.69; +2.32] | +1.10 [+0.51; +1.69] | +0.008 [+0.001; +0.016] | +0.005 [-0.001; +0.011] | +0.0 [-3.9; +3.9] | -0.02 [-0.03; -0.00] | -2.1 [-6.1; +1.9] | +0.03 [-0.07; +0.13] | +0.001 [-0.010; +0.011] | -0.00 [-0.04; +0.03] | +0.08 [+0.06; +0.10] | 0.034 ± 0.001 | lỗi mới có thể tăng (cận trên +2.32) |

**Chọn:** khử rè mạnh làm kém một chỉ số qua rào: giữ 0,00025.

### Khử rè trên mel thật (copy-synth, không qua mô hình âm học)

| Nguồn | lỗi mới % | CER % | SECS | UTMOS |
|---|---|---|---|---|
| `_vocoder` | 1.88 ± 0.45 | 3.74 ± 0.44 | 0.973 ± 0.001 | 2.13 ± 0.04 |
| `_vocoder_kr0.02` | 3.11 ± 0.61 | 4.23 ± 0.49 | 0.897 ± 0.004 | 2.19 ± 0.04 |

## Audio mẫu theo giọng

SECS khác câu (TB với audio thật các câu khác của giọng) và lỗi mới của giọng; ứng viên lấy trong train (`chot_phuong_an.py ung-vien`: similarity cao nhất, cer_2asr <= 0,02; uv2 ở bộ thu / file gốc khác).

| Giọng | hiện tại | uv1 | uv2 | chọn |
|---|---|---|---|---|
| anh_khoi | anh_khoi_v2_000005: SECS kc 0.735, lỗi mới 7.28 | anh_khoi_v2_000661: SECS kc 0.746, lỗi mới 8.52 (+1.24) | anh_khoi_v2_000085: SECS kc 0.743, lỗi mới 7.63 (+0.35) | giữ audio mẫu hiện tại |
| hong_nhung | hong_nhung_v2_000010: SECS kc 0.661, lỗi mới 5.27 | hong_nhung_v2_000551: SECS kc 0.659, lỗi mới 7.21 (+1.94) | hong_nhung_v2_001414: SECS kc 0.689, lỗi mới 5.61 (+0.34) | uv2: SECS khác câu +0.028, lỗi mới +0.34 |
| manh_tuan | manh_tuan_v2_000010: SECS kc 0.670, lỗi mới 3.82 | manh_tuan_v2_001198: SECS kc 0.684, lỗi mới 4.85 (+1.02) | manh_tuan_v2_002106: SECS kc 0.741, lỗi mới 13.59 (+9.76) | giữ audio mẫu hiện tại |
| news_01 | news_01_v2_000004: SECS kc 0.668, lỗi mới 2.72 | news_01_v2_000519: SECS kc 0.701, lỗi mới 1.61 (-1.11) | news_01_v2_001176: SECS kc 0.689, lỗi mới 1.58 (-1.13) | uv1: SECS khác câu +0.033, lỗi mới -1.11 |
| news_02 | news_02_v2_000001: SECS kc 0.655, lỗi mới 1.63 | news_02_v2_000938: SECS kc 0.663, lỗi mới 3.04 (+1.42) | news_02_v2_001093: SECS kc 0.675, lỗi mới 2.27 (+0.64) | uv2: SECS khác câu +0.021, lỗi mới +0.64 |

## Cấu hình kết hợp cho giai đoạn 2

- temperature **0.3**, số bước **10**, DUR_T **theo checkpoint**, CFG **1**, khử rè **0.00025**; audio mẫu: `speakers_chot.tsv`.
- Mốc chỉ ID của giai đoạn 2: `ct_abc_step019999_round_t0.3`.
- Giai đoạn 2 sinh cấu hình này ở cả hai chế độ (thư mục có hậu tố `_chot`) và so với mốc.


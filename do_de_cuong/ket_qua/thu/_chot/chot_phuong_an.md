# Chốt phương án suy luận cho web — `ct_abc_step019999`

- Tập đo: val dự án, 10 câu, 5 giọng. Cấu hình chốt (từ giai đoạn 1): T 0.3, 10 bước, DUR_T theo ckpt, CFG 1, khử rè 0.00025, audio mẫu chot · ID + audio mẫu.
- Hiệu ghép cặp theo câu, [khoảng tin cậy 95 %]. Chi tiết từng nút: `giai_doan_1.md`; mọi chỉ số đề cương: `bao_cao.md`.

## 1. Tổng hợp

| Nguồn | thư mục | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audio thật | `_goc` | — | 2.54 ± 1.58 | 1 | 0.869 ± 0.018 | 100.0 ± 0.0 | 1 | 100 | 0 | 0 | 0 | 2.31 ± 0.29 | — |
| mốc chỉ ID | `ct_abc_step019999_round_t0.3` | 3.53 ± 3.10 | 2.70 ± 1.69 | 0.781 ± 0.043 | 0.760 ± 0.034 | 80.0 ± 26.1 | 0.94 ± 0.05 | 80.2 ± 11.6 | 0.50 ± 0.44 | 0.092 ± 0.042 | 1.79 ± 0.18 | 2.17 ± 0.07 | 0.034 ± 0.007 |
| **chốt** chỉ ID | `ct_abc_step019999_round_t0.3_chot` | 3.68 ± 2.06 | 3.39 ± 1.90 | 0.769 ± 0.046 | 0.745 ± 0.033 | 90.0 ± 19.6 | 0.98 ± 0.05 | 78.8 ± 17.7 | 0.80 ± 0.64 | 0.061 ± 0.028 | 1.78 ± 0.20 | 2.16 ± 0.13 | 0.036 ± 0.010 |
| mốc ID + audio mẫu | `ct_abc_step019999_round_t0.3_idaudio` | 4.44 ± 2.94 | 3.25 ± 1.93 | 0.796 ± 0.032 | 0.766 ± 0.030 | 80.0 ± 26.1 | 0.96 ± 0.04 | 85.0 ± 8.4 | 0.50 ± 0.33 | 0.084 ± 0.044 | 1.79 ± 0.21 | 2.26 ± 0.09 | 0.033 ± 0.006 |
| demo hiện tại (khử rè 0,02) | `ct_abc_step019999_round_t0.3_kr0.02_idaudio` | 4.02 ± 3.49 | 3.07 ± 1.96 | 0.794 ± 0.025 | 0.765 ± 0.019 | 90.0 ± 19.6 | 0.94 ± 0.06 | 79.2 ± 16.2 | 0.50 ± 0.33 | 0.079 ± 0.053 | 1.82 ± 0.20 | 2.36 ± 0.10 | 0.037 ± 0.006 |
| **chốt** ID + audio mẫu | `ct_abc_step019999_round_t0.3_idaudio_chot` | 4.78 ± 3.99 | 4.06 ± 3.02 | 0.801 ± 0.029 | 0.776 ± 0.025 | 80.0 ± 26.1 | 0.93 ± 0.04 | 83.3 ± 15.2 | 0.50 ± 0.44 | 0.058 ± 0.028 | 1.72 ± 0.16 | 2.24 ± 0.06 | 0.038 ± 0.007 |

## 2. Cấu hình chốt so với mốc và với demo hiện tại (hiệu ghép cặp)

| So sánh | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **chốt** ID + audio mẫu − mốc ID + audio mẫu | +0.34 [-1.50; +2.18] | +0.80 [-1.24; +2.85] | +0.005 [-0.003; +0.013] | +0.010 [-0.000; +0.020] | +0.0 [-29.2; +29.2] | -0.03 [-0.07; +0.01] | -1.7 [-19.0; +15.7] | +0.00 [-0.29; +0.29] | -0.026 [-0.075; +0.023] | -0.08 [-0.21; +0.05] | -0.02 [-0.09; +0.06] | tỉ lệ độ dài 0.93; lỗi mới có thể tăng (cận trên +2.18) |
| **chốt** ID + audio mẫu − demo hiện tại (khử rè 0,02) | +0.76 [-3.63; +5.15] | +0.99 [-1.63; +3.60] | +0.007 [-0.012; +0.025] | +0.011 [-0.008; +0.031] | -10.0 [-29.6; +9.6] | -0.02 [-0.05; +0.02] | +4.2 [-14.9; +23.2] | +0.00 [-0.51; +0.51] | -0.021 [-0.069; +0.027] | -0.10 [-0.22; +0.02] | -0.12 [-0.18; -0.06] | phong cách -10.0 điểm; tỉ lệ độ dài 0.93; lỗi mới có thể tăng (cận trên +5.15) |
| **chốt** chỉ ID − mốc chỉ ID | +0.14 [-2.33; +2.62] | +0.70 [-0.32; +1.71] | -0.012 [-0.023; -0.001] | -0.014 [-0.026; -0.002] | +10.0 [-25.2; +45.2] | +0.04 [-0.02; +0.09] | -1.3 [-19.2; +16.5] | +0.30 [-0.48; +1.08] | -0.031 [-0.056; -0.005] | -0.01 [-0.08; +0.07] | -0.01 [-0.12; +0.09] | SECS -0.012; lỗi mới có thể tăng (cận trên +2.62) |

## 3. Chế độ cho từng giọng trên web

Luật: dùng ID + audio mẫu, trừ khi lỗi mới cao hơn chỉ ID quá 1 điểm hoặc SECS khác câu thấp hơn quá 0.02.

| Giọng | chốt chỉ ID: lỗi mới / SECS kc | chốt ID + audio mẫu: lỗi mới / SECS kc | audio mẫu | dùng trên web |
|---|---|---|---|---|
| anh_khoi | 7.25 / 0.782 | 12.94 / 0.794 | anh_khoi_v2_000661 | **chỉ ID** |
| hong_nhung | 5.27 / 0.711 | 8.42 / 0.771 | hong_nhung_v2_000010 | **chỉ ID** |
| manh_tuan | 0.00 / 0.785 | 0.00 / 0.830 | manh_tuan_v2_000010 | **ID + audio mẫu** |
| news_01 | 2.46 / 0.748 | 0.00 / 0.763 | news_01_v2_000004 | **ID + audio mẫu** |
| news_02 | 3.39 / 0.701 | 2.54 / 0.722 | news_02_v2_001093 | **ID + audio mẫu** |

## 4. Tốc độ

- RTF trên GPU của lần đo (cấu hình chốt ID + audio mẫu): 0.038 ± 0.007; mốc 0.033 ± 0.006.
- RTF trên CPU của máy đo (trung vị, bỏ câu đầu): 2.722.
- RTF < 1 = sinh nhanh hơn thời gian nói. Máy chủ web khác máy đo: đo lại trên máy chủ thật trước khi chạy thật.

## 5. Chốt bằng tai: nghe mù A/B

- Tải thư mục `nghe/` về máy, mở `index.html` bằng trình duyệt: 10 cặp, mỗi cặp là cùng một câu, một bản **demo hiện tại** (`ct_abc_step019999_round_t0.3_kr0.02_idaudio`) và một bản **chốt** (chế độ theo bảng 3), thứ tự ngẫu nhiên, không ghi nhãn.
- Chọn bản nghe tự nhiên, dễ nghe hơn (hoặc như nhau) và đánh dấu bản nào nghe rè. Hết bài trang hiện kết quả và nút tải CSV.

## 6. Quyết định

- Số đo: cấu hình chốt so với demo hiện tại vi phạm: phong cách -10.0 điểm; tỉ lệ độ dài 0.93; lỗi mới có thể tăng (cận trên +5.15).
- **Áp dụng cho web** khi: (1) số đo qua rào, và (2) nghe A/B: số lần *chốt* thắng > số lần *hiện tại* thắng, và số lần *chốt* bị đánh dấu rè không nhiều hơn *hiện tại*. Khi đó dùng `cau_hinh_web.json` và `speakers_web.tsv`.
- Nếu chốt thua khi nghe dù số đo tốt hơn: giữ cấu hình demo hiện tại; số đo không bắt được điều tai nghe thấy (rè, độ mượt) — ghi lại câu nào thua để xem nút nào gây ra (giai_doan_1.md).


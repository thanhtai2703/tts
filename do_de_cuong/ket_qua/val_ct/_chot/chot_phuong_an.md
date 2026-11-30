# Chốt phương án suy luận cho web — `ct_abc_step019999`

- Tập đo: val dự án, 200 câu, 5 giọng. Cấu hình chốt (từ giai đoạn 1): T 0.3, 10 bước, DUR_T theo ckpt, CFG 1, khử rè 0.00025, audio mẫu chot · ID + audio mẫu.
- Hiệu ghép cặp theo câu, [khoảng tin cậy 95 %]. Chi tiết từng nút: `giai_doan_1.md`; mọi chỉ số đề cương: `bao_cao.md`.

## 1. Tổng hợp

| Nguồn | thư mục | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | RTF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audio thật | `_goc` | — | 3.34 ± 0.80 | 1 | 0.781 ± 0.006 | 97.0 ± 2.4 | 1 | 100 | 0 | 0 | 0 | 2.29 ± 0.06 | — |
| mốc chỉ ID | `ct_abc_step019999_round_t0.3` | 6.67 ± 0.92 | 4.84 ± 0.56 | 0.748 ± 0.009 | 0.703 ± 0.006 | 91.5 ± 3.9 | 0.99 ± 0.02 | 82.9 ± 3.5 | 0.69 ± 0.13 | 0.116 ± 0.012 | 2.10 ± 0.08 | 2.27 ± 0.04 | 0.037 ± 0.001 |
| **chốt** chỉ ID | `ct_abc_step019999_round_t0.3_chot` | 6.54 ± 0.84 | 4.85 ± 0.51 | 0.746 ± 0.009 | 0.703 ± 0.006 | 91.0 ± 4.0 | 0.99 ± 0.01 | 83.2 ± 3.7 | 0.62 ± 0.11 | 0.115 ± 0.012 | 2.12 ± 0.08 | 2.25 ± 0.03 | 0.033 ± 0.001 |
| mốc ID + audio mẫu | `ct_abc_step019999_round_t0.3_idaudio` | 4.14 ± 0.69 | 3.46 ± 0.45 | 0.711 ± 0.010 | 0.678 ± 0.005 | 88.5 ± 4.4 | 0.97 ± 0.02 | 84.8 ± 3.6 | 0.52 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.36 ± 0.03 | 0.037 ± 0.001 |
| demo hiện tại (khử rè 0,02) | `ct_abc_step019999_round_t0.3_kr0.02_idaudio` | 5.65 ± 0.83 | 4.56 ± 0.62 | 0.719 ± 0.012 | 0.683 ± 0.008 | 88.5 ± 4.4 | 0.95 ± 0.01 | 82.7 ± 3.4 | 0.55 ± 0.10 | 0.110 ± 0.013 | 2.18 ± 0.09 | 2.44 ± 0.03 | 0.034 ± 0.001 |
| **chốt** ID + audio mẫu | `ct_abc_step019999_round_t0.3_idaudio_chot` | 4.55 ± 0.67 | 3.64 ± 0.41 | 0.727 ± 0.009 | 0.693 ± 0.004 | 97.5 ± 2.2 | 0.99 ± 0.01 | 87.2 ± 3.1 | 0.57 ± 0.10 | 0.114 ± 0.014 | 2.19 ± 0.08 | 2.30 ± 0.03 | 0.034 ± 0.001 |

## 2. Cấu hình chốt so với mốc và với demo hiện tại (hiệu ghép cặp)

| So sánh | lỗi mới % | CER % | SECS | SECS khác câu | phong cách % | tỉ lệ độ dài | ngừng ở phẩy % | ngừng thêm/câu | lệch biên độ F0 | F0-RMSE | UTMOS | rào |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **chốt** ID + audio mẫu − mốc ID + audio mẫu | +0.41 [-0.33; +1.14] | +0.18 [-0.21; +0.57] | +0.017 [+0.010; +0.024] | +0.016 [+0.012; +0.019] | +9.0 [+4.0; +14.0] | +0.01 [-0.00; +0.03] | +2.4 [-1.8; +6.6] | +0.06 [-0.06; +0.17] | +0.004 [-0.009; +0.017] | +0.01 [-0.03; +0.04] | -0.06 [-0.09; -0.04] | lỗi mới có thể tăng (cận trên +1.14) |
| **chốt** ID + audio mẫu − demo hiện tại (khử rè 0,02) | -1.10 [-1.87; -0.33] | -0.92 [-1.45; -0.38] | +0.009 [-0.001; +0.018] | +0.011 [+0.005; +0.016] | +9.0 [+4.1; +13.9] | +0.03 [+0.02; +0.05] | +4.5 [+0.2; +8.8] | +0.03 [-0.09; +0.14] | +0.003 [-0.008; +0.015] | +0.01 [-0.02; +0.04] | -0.14 [-0.17; -0.11] | qua |
| **chốt** chỉ ID − mốc chỉ ID | -0.13 [-0.87; +0.60] | +0.01 [-0.44; +0.46] | -0.002 [-0.005; +0.002] | -0.000 [-0.002; +0.002] | -0.5 [-4.8; +3.8] | -0.01 [-0.02; +0.01] | +0.3 [-4.6; +5.2] | -0.07 [-0.19; +0.05] | -0.001 [-0.013; +0.010] | +0.02 [-0.01; +0.06] | -0.01 [-0.03; +0.01] | qua |

## 3. Chế độ cho từng giọng trên web

Luật: dùng ID + audio mẫu, trừ khi lỗi mới cao hơn chỉ ID quá 1 điểm hoặc SECS khác câu thấp hơn quá 0.02.

| Giọng | chốt chỉ ID: lỗi mới / SECS kc | chốt ID + audio mẫu: lỗi mới / SECS kc | audio mẫu | dùng trên web |
|---|---|---|---|---|
| anh_khoi | 7.94 / 0.738 | 6.71 / 0.737 | anh_khoi_v2_000005 | **ID + audio mẫu** |
| hong_nhung | 8.70 / 0.676 | 6.20 / 0.691 | hong_nhung_v2_001414 | **ID + audio mẫu** |
| manh_tuan | 10.61 / 0.732 | 5.49 / 0.667 | manh_tuan_v2_000010 | **chỉ ID** |
| news_01 | 2.31 / 0.715 | 1.70 / 0.697 | news_01_v2_000519 | **ID + audio mẫu** |
| news_02 | 3.14 / 0.654 | 2.63 / 0.675 | news_02_v2_001093 | **ID + audio mẫu** |

## 4. Tốc độ

- RTF trên GPU của lần đo (cấu hình chốt ID + audio mẫu): 0.034 ± 0.001; mốc 0.037 ± 0.001.
- RTF trên CPU của máy đo (trung vị, bỏ câu đầu): 2.673.
- RTF < 1 = sinh nhanh hơn thời gian nói. Máy chủ web khác máy đo: đo lại trên máy chủ thật trước khi chạy thật.

## 5. Chốt bằng tai: nghe mù A/B

- Tải thư mục `nghe/` về máy, mở `index.html` bằng trình duyệt: 15 cặp, mỗi cặp là cùng một câu, một bản **demo hiện tại** (`ct_abc_step019999_round_t0.3_kr0.02_idaudio`) và một bản **chốt** (chế độ theo bảng 3), thứ tự ngẫu nhiên, không ghi nhãn.
- Chọn bản nghe tự nhiên, dễ nghe hơn (hoặc như nhau) và đánh dấu bản nào nghe rè. Hết bài trang hiện kết quả và nút tải CSV.

## 6. Quyết định

- Số đo: cấu hình chốt so với demo hiện tại **qua mọi rào**.
- **Áp dụng cho web** khi: (1) số đo qua rào, và (2) nghe A/B: số lần *chốt* thắng > số lần *hiện tại* thắng, và số lần *chốt* bị đánh dấu rè không nhiều hơn *hiện tại*. Khi đó dùng `cau_hinh_web.json` và `speakers_web.tsv`.
- Nếu chốt thua khi nghe dù số đo tốt hơn: giữ cấu hình demo hiện tại; số đo không bắt được điều tai nghe thấy (rè, độ mượt) — ghi lại câu nào thua để xem nút nào gây ra (giai_doan_1.md).


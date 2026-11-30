# Đánh giá khách quan — listen_ct_val

- Ngày: 2026-11-11 15:16 · thiết bị: NVIDIA GeForce RTX 3090
- Tập test: 200 câu thật, 5 giọng (40–40 câu/giọng), không có trong dữ liệu train
- ASR đo CER/SER: `vinai/PhoWhisper-large` · speaker encoder: `speechbrain/spkrec-ecapa-voxceleb` · tâm giọng: 10 clip train/giọng
- Văn bản tham chiếu: `/root/Matcha-TTS/data/da_giong_v2b/metadata.tsv`
- Khoảng ngừng: lặng bên trong câu ≥ 0.2 s (khung 10 ms dưới p99 − 25 dB của câu, De Jong & Wempe 2009); `Ngừng/câu` = số khoảng ngừng trung bình, `Tổng ngừng` = giây lặng trung bình mỗi câu, `Ngừng sinh/thật` = tổng số ngừng câu sinh / câu thật cùng câu
- `_goc` = audio thật; `_vocoder` = mel thật → HiFi-GAN; còn lại = Matcha sinh từ văn bản. Hậu tố: `_round` làm tròn độ dài tích lũy (không có = `ceil` như Matcha gốc), `_sN` N bước ODE (mặc định 10), `_tX` temperature (mặc định 0,667), `_lsX` / `_lsgiong` length_scale chung / riêng từng giọng, `_bigvgan` vocoder BigVGAN v2 (không có = HiFi-GAN; `_vocoder_bigvgan` = mel thật → BigVGAN), `_cham` câu vào đã bỏ `, ; :` (mô hình train trên transcript không dấu câu), `_cfgW-kiểu` CFG khi sinh (sửa đổi B) với hệ số W và nhánh không điều kiện (giong, tat_ca, mu_tb), `[chéo]` câu đọc bằng giọng khác
- Khoảng ± là khoảng tin cậy 95 %; nhận dạng: Wilson

## Tổng hợp theo điều kiện

| Điều kiện | n | CER % | SER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng/câu | Tổng ngừng s/câu | Ngừng sinh/thật | RTF | UTMOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| _goc | 200 | 3.3 ± 0.8 | 7.1 ± 1.0 | — | 0.862 ± 0.008 | 100.0 [98.1–100.0] | — | 4.59 ± 0.23 | 2.55 ± 0.20 | — | — | — |
| _vocoder | 200 | 3.7 ± 0.4 | 8.1 ± 0.9 | 0.973 ± 0.001 | 0.848 ± 0.008 | 100.0 [98.1–100.0] | 1.00 ± 0.00 | 4.58 ± 0.23 | 2.55 ± 0.20 | 1.00 | — | — |
| ct_abc_step009999_round_t0.3 | 200 | 4.7 ± 0.5 | 10.3 ± 1.2 | 0.744 ± 0.009 | 0.777 ± 0.008 | 99.5 [97.2–99.9] | 0.94 ± 0.01 | 3.67 ± 0.20 | 1.88 ± 0.15 | 0.80 | 0.024 | — |
| ct_abc_step009999_round_t0.3_idaudio | 200 | 4.2 ± 0.6 | 8.9 ± 1.0 | 0.714 ± 0.010 | 0.776 ± 0.007 | 100.0 [98.1–100.0] | 0.91 ± 0.01 | 3.54 ± 0.23 | 1.69 ± 0.14 | 0.77 | 0.025 | — |
| ct_abc_step019999_round_t0.3 | 200 | 4.8 ± 0.6 | 10.4 ± 1.3 | 0.750 ± 0.009 | 0.781 ± 0.006 | 100.0 [98.1–100.0] | 0.97 ± 0.02 | 3.84 ± 0.21 | 2.20 ± 0.19 | 0.84 | 0.023 | — |
| ct_abc_step019999_round_t0.3_cfg3-giong | 200 | 7.6 ± 0.9 | 15.1 ± 1.7 | 0.771 ± 0.009 | 0.796 ± 0.009 | 100.0 [98.1–100.0] | 0.97 ± 0.02 | 3.81 ± 0.22 | 2.16 ± 0.19 | 0.83 | 0.034 | — |
| ct_abc_step019999_round_t0.3_cfg3-giong_idaudio | 200 | 6.5 ± 1.0 | 12.2 ± 1.4 | 0.713 ± 0.012 | 0.781 ± 0.007 | 100.0 [98.1–100.0] | 0.95 ± 0.01 | 3.42 ± 0.27 | 1.85 ± 0.18 | 0.74 | 0.035 | — |
| ct_abc_step019999_round_t0.3_idaudio | 200 | 4.2 ± 0.7 | 8.6 ± 1.1 | 0.710 ± 0.010 | 0.774 ± 0.007 | 100.0 [98.1–100.0] | 0.95 ± 0.01 | 3.83 ± 0.22 | 1.98 ± 0.16 | 0.83 | 0.024 | — |

## Theo giọng — `ct_abc_step019999_round_t0.3_idaudio`

| Giọng | spk | CER % thật | CER % vocoder | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật | length_scale gợi ý | Ngừng/câu thật | Ngừng/câu sinh | Ngừng sinh/thật |
|---|---|---|---|---|---|---|---|---|---|---|---|
| anh_khoi | 0 | 5.2 | 4.3 | 7.2 | 0.775 | 100 | 0.96 | 1.05 | 5.33 | 4.65 | 0.87 |
| hong_nhung | 1 | 4.1 | 4.6 | 4.6 | 0.690 | 100 | 0.91 | 1.09 | 4.80 | 4.25 | 0.89 |
| manh_tuan | 2 | 3.3 | 4.9 | 3.7 | 0.705 | 100 | 0.94 | 1.07 | 4.70 | 4.33 | 0.92 |
| news_01 | 3 | 2.1 | 2.1 | 3.1 | 0.693 | 100 | 0.95 | 1.05 | 4.05 | 3.05 | 0.75 |
| news_02 | 4 | 2.1 | 2.8 | 2.3 | 0.688 | 100 | 0.98 | 1.02 | 4.10 | 2.88 | 0.70 |

## Theo phong cách — `ct_abc_step019999_round_t0.3_idaudio`

| Phong cách | Giọng | n | CER % thật | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật |
|---|---|---|---|---|---|---|---|
| Audiobook | anh_khoi, hong_nhung, manh_tuan | 120 | 4.2 ± 1.3 | 5.2 ± 1.1 | 0.723 ± 0.013 | 100.0 | 0.94 ± 0.02 |
| News | news_01, news_02 | 80 | 2.1 ± 0.4 | 2.7 ± 0.7 | 0.690 ± 0.013 | 100.0 | 0.96 ± 0.01 |

## Ma trận nhận dạng giọng — `_goc` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 | thuyminh |
|---|---|---|---|---|---|---|
| **anh_khoi** | **100** | · | · | · | · | · |
| **hong_nhung** | · | **100** | · | · | · | · |
| **manh_tuan** | · | · | **100** | · | · | · |
| **news_01** | · | · | · | **100** | · | · |
| **news_02** | · | · | · | · | **100** | · |

## Ma trận nhận dạng giọng — `ct_abc_step019999_round_t0.3_idaudio` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 | thuyminh |
|---|---|---|---|---|---|---|
| **anh_khoi** | **100** | · | · | · | · | · |
| **hong_nhung** | · | **100** | · | · | · | · |
| **manh_tuan** | · | · | **100** | · | · | · |
| **news_01** | · | · | · | **100** | · | · |
| **news_02** | · | · | · | · | **100** | · |

Đọc kết quả:
- Nhận dạng giọng trên `_goc` gần 100 % = nhãn dữ liệu sạch; thấp ở giọng nào thì giọng đó lẫn người hoặc trùng kênh thu với giọng khác.
- Checkpoint: nhận dạng cao + SECS cặp tiến gần `_vocoder` = mô hình giữ được âm sắc từng giọng.
- CER sinh so với CER thật: chênh lệch là phần mất độ dễ hiểu do mô hình (ASR cũng sai trên audio thật).
- Độ dài sinh/thật < 1: duration predictor đoán ngắn; dùng `length_scale` gợi ý trong demo (speakers.tsv).
- Ngừng sinh/thật gần 1 = mô hình ngừng nghỉ nhiều như người đọc trên cùng câu; gần 0 = đọc liền một mạch.

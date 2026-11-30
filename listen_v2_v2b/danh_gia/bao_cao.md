# Đánh giá khách quan — listen_v2_v2b

- Ngày: 2026-10-20 15:10 · thiết bị: Tesla V100-SXM2-32GB
- Tập test: 232 câu thật, 6 giọng (32–40 câu/giọng), không có trong dữ liệu train
- ASR đo CER/SER: `vinai/PhoWhisper-medium` · speaker encoder: `speechbrain/spkrec-ecapa-voxceleb` · tâm giọng: 30 clip train/giọng
- Văn bản tham chiếu: `/root/Matcha-TTS/data/da_giong_v2b/metadata.tsv`
- Khoảng ngừng: lặng bên trong câu ≥ 0.2 s (khung 10 ms dưới p99 − 25 dB của câu, De Jong & Wempe 2009); `Ngừng/câu` = số khoảng ngừng trung bình, `Tổng ngừng` = giây lặng trung bình mỗi câu, `Ngừng sinh/thật` = tổng số ngừng câu sinh / câu thật cùng câu
- `_goc` = audio thật; `_vocoder` = mel thật → HiFi-GAN; còn lại = Matcha sinh từ văn bản. Hậu tố: `_round` làm tròn độ dài tích lũy (không có = `ceil` như Matcha gốc), `_sN` N bước ODE (mặc định 10), `_tX` temperature (mặc định 0,667), `_lsX` / `_lsgiong` length_scale chung / riêng từng giọng, `_bigvgan` vocoder BigVGAN v2 (không có = HiFi-GAN; `_vocoder_bigvgan` = mel thật → BigVGAN), `_cham` câu vào đã bỏ `, ; :` (mô hình train trên transcript không dấu câu), `[chéo]` câu đọc bằng giọng khác
- Khoảng ± là khoảng tin cậy 95 %; nhận dạng: Wilson

## Tổng hợp theo điều kiện

| Điều kiện | n | CER % | SER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng/câu | Tổng ngừng s/câu | Ngừng sinh/thật | RTF | UTMOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| _goc | 232 | 3.6 ± 0.5 | 7.6 ± 0.9 | — | 0.868 ± 0.007 | 100.0 [98.4–100.0] | — | 4.50 ± 0.22 | 2.50 ± 0.18 | — | — | — |
| _vocoder | 232 | 3.9 ± 0.4 | 8.3 ± 0.9 | 0.973 ± 0.001 | 0.854 ± 0.007 | 100.0 [98.4–100.0] | 1.00 ± 0.00 | 4.50 ± 0.22 | 2.50 ± 0.18 | 1.00 | — | — |
| v2b_epoch049_round_t0.3 | 232 | 5.4 ± 0.6 | 10.5 ± 1.1 | 0.727 ± 0.010 | 0.773 ± 0.008 | 100.0 [98.4–100.0] | 0.81 ± 0.01 | 3.45 ± 0.20 | 1.16 ± 0.08 | 0.77 | 0.017 | — |
| checkpoint_epoch149_round_t0.3 | 232 | 6.4 ± 0.8 | 12.1 ± 1.3 | 0.696 ± 0.012 | 0.741 ± 0.009 | 100.0 [98.4–100.0] | 0.78 ± 0.01 | 3.25 ± 0.20 | 1.07 ± 0.08 | 0.72 | 0.017 | — |

## Theo giọng — `v2b_epoch049_round_t0.3`

| Giọng | spk | CER % thật | CER % vocoder | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật | length_scale gợi ý | Ngừng/câu thật | Ngừng/câu sinh | Ngừng sinh/thật |
|---|---|---|---|---|---|---|---|---|---|---|---|
| anh_khoi | 0 | 3.2 | 4.3 | 6.8 | 0.796 | 100 | 0.80 | 1.24 | 5.33 | 4.17 | 0.78 |
| hong_nhung | 1 | 4.3 | 4.9 | 4.6 | 0.733 | 100 | 0.78 | 1.28 | 4.80 | 4.38 | 0.91 |
| manh_tuan | 2 | 4.7 | 5.0 | 6.6 | 0.774 | 100 | 0.72 | 1.38 | 4.70 | 3.75 | 0.80 |
| news_01 | 3 | 2.3 | 2.3 | 5.5 | 0.739 | 100 | 0.90 | 1.11 | 4.05 | 2.52 | 0.62 |
| news_02 | 4 | 2.3 | 2.2 | 2.9 | 0.700 | 100 | 0.90 | 1.12 | 4.10 | 2.85 | 0.70 |
| thuyminh | 6 | 4.9 | 5.1 | 5.8 | 0.597 | 100 | 0.75 | 1.33 | 3.91 | 2.91 | 0.74 |

## Theo phong cách — `v2b_epoch049_round_t0.3`

| Phong cách | Giọng | n | CER % thật | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật |
|---|---|---|---|---|---|---|---|
| Audiobook | anh_khoi, hong_nhung, manh_tuan | 120 | 4.1 ± 0.7 | 6.0 ± 0.8 | 0.768 ± 0.010 | 100.0 | 0.77 ± 0.01 |
| News | news_01, news_02 | 80 | 2.3 ± 0.6 | 4.2 ± 1.1 | 0.719 ± 0.011 | 100.0 | 0.90 ± 0.01 |
| Podcast | thuyminh | 32 | 4.9 ± 1.4 | 5.8 ± 1.5 | 0.597 ± 0.019 | 100.0 | 0.75 ± 0.04 |

## Ma trận nhận dạng giọng — `_goc` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 | thuyminh |
|---|---|---|---|---|---|---|
| **anh_khoi** | **100** | · | · | · | · | · |
| **hong_nhung** | · | **100** | · | · | · | · |
| **manh_tuan** | · | · | **100** | · | · | · |
| **news_01** | · | · | · | **100** | · | · |
| **news_02** | · | · | · | · | **100** | · |
| **thuyminh** | · | · | · | · | · | **100** |

## Ma trận nhận dạng giọng — `v2b_epoch049_round_t0.3` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 | thuyminh |
|---|---|---|---|---|---|---|
| **anh_khoi** | **100** | · | · | · | · | · |
| **hong_nhung** | · | **100** | · | · | · | · |
| **manh_tuan** | · | · | **100** | · | · | · |
| **news_01** | · | · | · | **100** | · | · |
| **news_02** | · | · | · | · | **100** | · |
| **thuyminh** | · | · | · | · | · | **100** |

Đọc kết quả:
- Nhận dạng giọng trên `_goc` gần 100 % = nhãn dữ liệu sạch; thấp ở giọng nào thì giọng đó lẫn người hoặc trùng kênh thu với giọng khác.
- Checkpoint: nhận dạng cao + SECS cặp tiến gần `_vocoder` = mô hình giữ được âm sắc từng giọng.
- CER sinh so với CER thật: chênh lệch là phần mất độ dễ hiểu do mô hình (ASR cũng sai trên audio thật).
- Độ dài sinh/thật < 1: duration predictor đoán ngắn; dùng `length_scale` gợi ý trong demo (speakers.tsv).
- Ngừng sinh/thật gần 1 = mô hình ngừng nghỉ nhiều như người đọc trên cùng câu; gần 0 = đọc liền một mạch.

# Đánh giá khách quan — listen_val

- Ngày: 2026-12-19 14:27 · thiết bị: Tesla T4
- Tập test: 399 câu thật, 12 giọng (24–40 câu/giọng), không có trong dữ liệu train
- ASR đo CER/SER: `vinai/PhoWhisper-large` · speaker encoder: `speechbrain/spkrec-ecapa-voxceleb` · tâm giọng: 30 clip train/giọng
- Văn bản tham chiếu: `/content/tam/c12/metadata.tsv`
- Khoảng ngừng: lặng bên trong câu ≥ 0.2 s (khung 10 ms dưới p99 − 25 dB của câu, De Jong & Wempe 2009); `Ngừng/câu` = số khoảng ngừng trung bình, `Tổng ngừng` = giây lặng trung bình mỗi câu, `Ngừng sinh/thật` = tổng số ngừng câu sinh / câu thật cùng câu
- `_goc` = audio thật; `_vocoder` = mel thật → HiFi-GAN; còn lại = Matcha sinh từ văn bản. Hậu tố: `_round` làm tròn độ dài tích lũy (không có = `ceil` như Matcha gốc), `_sN` N bước ODE (mặc định 10), `_tX` temperature (mặc định 0,667), `_lsX` / `_lsgiong` length_scale chung / riêng từng giọng, `_bigvgan` vocoder BigVGAN v2 (không có = HiFi-GAN; `_vocoder_bigvgan` = mel thật → BigVGAN), `_cham` câu vào đã bỏ `, ; :` (mô hình train trên transcript không dấu câu), `_cfgW-kiểu` CFG khi sinh (sửa đổi B) với hệ số W và nhánh không điều kiện (giong, tat_ca, mu_tb), `[chéo]` câu đọc bằng giọng khác
- Khoảng ± là khoảng tin cậy 95 %; nhận dạng: Wilson

## Tổng hợp theo điều kiện

| Điều kiện | n | CER % | SER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng/câu | Tổng ngừng s/câu | Ngừng sinh/thật | RTF | UTMOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| _goc | 399 | 0.1 ± 0.0 | 0.2 ± 0.1 | — | 0.826 ± 0.007 | 100.0 [99.0–100.0] | — | 1.85 ± 0.14 | 0.95 ± 0.08 | — | — | — |
| _vocoder | 399 | 0.7 ± 0.2 | 1.5 ± 0.3 | 0.966 ± 0.001 | 0.812 ± 0.007 | 100.0 [99.0–100.0] | 1.00 ± 0.00 | 1.88 ± 0.15 | 0.96 ± 0.08 | 1.01 | — | — |
| ct_moi_step004999_round_t0.3_k1_idaudio | 399 | 0.8 ± 0.2 | 2.2 ± 0.4 | 0.678 ± 0.008 | 0.726 ± 0.006 | 99.7 [98.6–100.0] | 0.93 ± 0.01 | 1.76 ± 0.13 | 0.80 ± 0.06 | 0.95 | 0.052 | — |
| ct_moi_step009999_round_t0.3_k1_idaudio | 399 | 1.1 ± 0.2 | 2.7 ± 0.5 | 0.701 ± 0.008 | 0.755 ± 0.005 | 99.7 [98.6–100.0] | 0.90 ± 0.01 | 1.77 ± 0.14 | 0.75 ± 0.06 | 0.96 | 0.053 | — |
| ct_moi_step014999_round_t0.3_k1_idaudio | 399 | 0.9 ± 0.2 | 2.5 ± 0.4 | 0.709 ± 0.007 | 0.761 ± 0.005 | 99.7 [98.6–100.0] | 0.93 ± 0.01 | 1.75 ± 0.14 | 0.74 ± 0.06 | 0.94 | 0.052 | — |
| ct_moi_step019999_round_t0.3_k1_idaudio | 399 | 0.9 ± 0.2 | 2.4 ± 0.4 | 0.715 ± 0.007 | 0.773 ± 0.005 | 100.0 [99.0–100.0] | 0.92 ± 0.01 | 1.75 ± 0.14 | 0.77 ± 0.06 | 0.95 | 0.051 | — |
| ct_moi_step024999_round_t0.3_k1_idaudio | 399 | 1.2 ± 0.2 | 3.1 ± 0.5 | 0.713 ± 0.007 | 0.769 ± 0.005 | 100.0 [99.0–100.0] | 0.91 ± 0.01 | 1.77 ± 0.14 | 0.80 ± 0.06 | 0.96 | 0.052 | — |
| ct_moi_step029999_round_t0.3_k1_idaudio | 399 | 0.8 ± 0.2 | 2.3 ± 0.4 | 0.716 ± 0.007 | 0.774 ± 0.005 | 100.0 [99.0–100.0] | 0.96 ± 0.01 | 1.76 ± 0.14 | 0.83 ± 0.06 | 0.95 | 0.052 | — |
| ct_moi_step034999_round_t0.3_k1_idaudio | 399 | 0.8 ± 0.2 | 2.3 ± 0.4 | 0.707 ± 0.007 | 0.767 ± 0.005 | 100.0 [99.0–100.0] | 0.97 ± 0.01 | 1.79 ± 0.14 | 0.92 ± 0.07 | 0.97 | 0.050 | — |

## Theo giọng — `ct_moi_step034999_round_t0.3_k1_idaudio`

| Giọng | spk | CER % thật | CER % vocoder | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật | length_scale gợi ý | Ngừng/câu thật | Ngừng/câu sinh | Ngừng sinh/thật |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chi_nguyen | 50 | 0.1 | 1.2 | 0.5 | 0.738 | 100 | 0.95 | 1.05 | 1.74 | 1.57 | 0.90 |
| hieu_nguyen | 51 | 0.3 | 0.3 | 0.5 | 0.752 | 100 | 1.01 | 0.99 | 1.85 | 1.85 | 1.00 |
| phi_tung | 52 | 0.1 | 0.4 | 0.5 | 0.612 | 100 | 0.99 | 1.01 | 1.55 | 1.47 | 0.95 |
| tuan_anh | 53 | 0.1 | 1.4 | 1.9 | 0.700 | 100 | 1.05 | 0.95 | 3.85 | 3.90 | 1.01 |
| nguyen_huy | 54 | 0.0 | 0.9 | 1.1 | 0.695 | 100 | 0.95 | 1.05 | 1.79 | 1.67 | 0.93 |
| dinh_soan | 55 | 0.1 | 0.9 | 1.9 | 0.770 | 100 | 0.88 | 1.14 | 1.70 | 1.68 | 0.99 |
| thanh_mai | 56 | 0.1 | 0.0 | 0.6 | 0.750 | 100 | 1.00 | 1.00 | 1.70 | 1.70 | 1.00 |
| tam_an | 57 | 0.0 | 0.6 | 0.5 | 0.769 | 100 | 0.98 | 1.02 | 1.58 | 1.53 | 0.96 |
| minh_niem | 58 | 0.0 | 0.1 | 0.0 | 0.664 | 100 | 0.94 | 1.07 | 1.27 | 1.13 | 0.89 |
| thanh_nam | 59 | 0.0 | 0.1 | 0.3 | 0.668 | 100 | 0.99 | 1.01 | 2.02 | 1.98 | 0.98 |
| co_ba_binh_duong | 60 | 0.0 | 0.5 | 0.6 | 0.704 | 100 | 0.97 | 1.03 | 1.30 | 1.15 | 0.89 |
| vanh_khuyen_le | 61 | 0.5 | 2.3 | 1.3 | 0.656 | 100 | 0.96 | 1.04 | 1.25 | 1.21 | 0.97 |

## Theo phong cách — `ct_moi_step034999_round_t0.3_k1_idaudio`

| Phong cách | Giọng | n | CER % thật | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật |
|---|---|---|---|---|---|---|---|
| cooking | co_ba_binh_duong, vanh_khuyen_le | 51 | 0.2 ± 0.3 | 0.9 ± 0.6 | 0.682 ± 0.017 | 100.0 | 0.96 ± 0.02 |
| horror | nguyen_huy, dinh_soan | 73 | 0.0 ± 0.1 | 1.6 ± 0.5 | 0.736 ± 0.015 | 100.0 | 0.91 ± 0.02 |
| meditation | minh_niem, thanh_nam | 70 | 0.0 ± 0.0 | 0.2 ± 0.2 | 0.666 ± 0.013 | 100.0 | 0.97 ± 0.02 |
| podcast | chi_nguyen, hieu_nguyen | 62 | 0.2 ± 0.2 | 0.5 ± 0.3 | 0.744 ± 0.010 | 100.0 | 0.97 ± 0.02 |
| social_fiction | thanh_mai, tam_an | 66 | 0.0 ± 0.1 | 0.6 ± 0.3 | 0.761 ± 0.014 | 100.0 | 0.99 ± 0.02 |
| xianxia | phi_tung, tuan_anh | 77 | 0.1 ± 0.1 | 1.2 ± 0.4 | 0.656 ± 0.017 | 100.0 | 1.02 ± 0.02 |

## Ma trận nhận dạng giọng — `_goc` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | chi_nguyen | hieu_nguyen | phi_tung | tuan_anh | nguyen_huy | dinh_soan | thanh_mai | tam_an | minh_niem | thanh_nam | co_ba_binh_duong | vanh_khuyen_le |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **chi_nguyen** | **100** | · | · | · | · | · | · | · | · | · | · | · |
| **hieu_nguyen** | · | **100** | · | · | · | · | · | · | · | · | · | · |
| **phi_tung** | · | · | **100** | · | · | · | · | · | · | · | · | · |
| **tuan_anh** | · | · | · | **100** | · | · | · | · | · | · | · | · |
| **nguyen_huy** | · | · | · | · | **100** | · | · | · | · | · | · | · |
| **dinh_soan** | · | · | · | · | · | **100** | · | · | · | · | · | · |
| **thanh_mai** | · | · | · | · | · | · | **100** | · | · | · | · | · |
| **tam_an** | · | · | · | · | · | · | · | **100** | · | · | · | · |
| **minh_niem** | · | · | · | · | · | · | · | · | **100** | · | · | · |
| **thanh_nam** | · | · | · | · | · | · | · | · | · | **100** | · | · |
| **co_ba_binh_duong** | · | · | · | · | · | · | · | · | · | · | **100** | · |
| **vanh_khuyen_le** | · | · | · | · | · | · | · | · | · | · | · | **100** |

## Ma trận nhận dạng giọng — `ct_moi_step034999_round_t0.3_k1_idaudio` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)

| | chi_nguyen | hieu_nguyen | phi_tung | tuan_anh | nguyen_huy | dinh_soan | thanh_mai | tam_an | minh_niem | thanh_nam | co_ba_binh_duong | vanh_khuyen_le |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **chi_nguyen** | **100** | · | · | · | · | · | · | · | · | · | · | · |
| **hieu_nguyen** | · | **100** | · | · | · | · | · | · | · | · | · | · |
| **phi_tung** | · | · | **100** | · | · | · | · | · | · | · | · | · |
| **tuan_anh** | · | · | · | **100** | · | · | · | · | · | · | · | · |
| **nguyen_huy** | · | · | · | · | **100** | · | · | · | · | · | · | · |
| **dinh_soan** | · | · | · | · | · | **100** | · | · | · | · | · | · |
| **thanh_mai** | · | · | · | · | · | · | **100** | · | · | · | · | · |
| **tam_an** | · | · | · | · | · | · | · | **100** | · | · | · | · |
| **minh_niem** | · | · | · | · | · | · | · | · | **100** | · | · | · |
| **thanh_nam** | · | · | · | · | · | · | · | · | · | **100** | · | · |
| **co_ba_binh_duong** | · | · | · | · | · | · | · | · | · | · | **100** | · |
| **vanh_khuyen_le** | · | · | · | · | · | · | · | · | · | · | · | **100** |

Đọc kết quả:
- Nhận dạng giọng trên `_goc` gần 100 % = nhãn dữ liệu sạch; thấp ở giọng nào thì giọng đó lẫn người hoặc trùng kênh thu với giọng khác.
- Checkpoint: nhận dạng cao + SECS cặp tiến gần `_vocoder` = mô hình giữ được âm sắc từng giọng.
- CER sinh so với CER thật: chênh lệch là phần mất độ dễ hiểu do mô hình (ASR cũng sai trên audio thật).
- Độ dài sinh/thật < 1: duration predictor đoán ngắn; dùng `length_scale` gợi ý trong demo (speakers.tsv).
- Ngừng sinh/thật gần 1 = mô hình ngừng nghỉ nhiều như người đọc trên cùng câu; gần 0 = đọc liền một mạch.

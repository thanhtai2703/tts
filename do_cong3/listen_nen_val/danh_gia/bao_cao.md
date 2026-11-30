# Đánh giá khách quan — listen_nen_val

- Ngày: 2026-11-11 15:42 · thiết bị: NVIDIA GeForce RTX 3090
- Tập test: 200 câu thật, 200 giọng (1–1 câu/giọng), không có trong dữ liệu train
- ASR đo CER/SER: `vinai/PhoWhisper-large` · speaker encoder: `speechbrain/spkrec-ecapa-voxceleb` · tâm giọng: 10 clip train/giọng
- Văn bản tham chiếu: `/root/Matcha-TTS/data/pho_nen/metadata.tsv`
- Khoảng ngừng: lặng bên trong câu ≥ 0.2 s (khung 10 ms dưới p99 − 25 dB của câu, De Jong & Wempe 2009); `Ngừng/câu` = số khoảng ngừng trung bình, `Tổng ngừng` = giây lặng trung bình mỗi câu, `Ngừng sinh/thật` = tổng số ngừng câu sinh / câu thật cùng câu
- `_goc` = audio thật; `_vocoder` = mel thật → HiFi-GAN; còn lại = Matcha sinh từ văn bản. Hậu tố: `_round` làm tròn độ dài tích lũy (không có = `ceil` như Matcha gốc), `_sN` N bước ODE (mặc định 10), `_tX` temperature (mặc định 0,667), `_lsX` / `_lsgiong` length_scale chung / riêng từng giọng, `_bigvgan` vocoder BigVGAN v2 (không có = HiFi-GAN; `_vocoder_bigvgan` = mel thật → BigVGAN), `_cham` câu vào đã bỏ `, ; :` (mô hình train trên transcript không dấu câu), `_cfgW-kiểu` CFG khi sinh (sửa đổi B) với hệ số W và nhánh không điều kiện (giong, tat_ca, mu_tb), `[chéo]` câu đọc bằng giọng khác
- Khoảng ± là khoảng tin cậy 95 %; nhận dạng: Wilson

## Tổng hợp theo điều kiện

| Điều kiện | n | CER % | SER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng/câu | Tổng ngừng s/câu | Ngừng sinh/thật | RTF | UTMOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| _goc | 200 | 1.2 ± 1.0 | 1.3 ± 0.9 | — | 0.876 ± 0.007 | 91.0 [86.2–94.2] | — | 3.99 ± 0.22 | 2.30 ± 0.14 | — | — | — |
| _vocoder | 200 | 1.7 ± 1.0 | 2.2 ± 1.0 | 0.975 ± 0.001 | 0.864 ± 0.007 | 93.5 [89.2–96.2] | 1.00 ± 0.00 | 4.01 ± 0.22 | 2.31 ± 0.14 | 1.01 | — | — |
| pho_nen_c_step049999_round_t0.3 | 200 | 2.4 ± 0.4 | 4.8 ± 0.8 | 0.622 ± 0.017 | 0.661 ± 0.017 | 42.5 [35.9–49.4] | 0.96 ± 0.01 | 3.94 ± 0.19 | 2.18 ± 0.13 | 0.99 | 0.024 | — |
| pho_nen_c_step049999_round_t0.3_idaudio | 200 | 2.1 ± 0.4 | 4.2 ± 0.8 | 0.628 ± 0.015 | 0.666 ± 0.014 | 44.5 [37.8–51.4] | 0.96 ± 0.01 | 4.05 ± 0.20 | 2.15 ± 0.13 | 1.02 | 0.023 | — |

## Theo giọng — `pho_nen_c_step049999_round_t0.3_idaudio`

| Giọng | spk | CER % thật | CER % vocoder | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật | length_scale gợi ý | Ngừng/câu thật | Ngừng/câu sinh | Ngừng sinh/thật |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50_Nghệ_Sĩ-02-Ngo Thanh Van | 101 | 0.0 | 1.4 | 0.0 | 0.517 | 0 | 1.03 | 0.97 | 1.00 | 2.00 | 2.00 |
| 50_Nghệ_Sĩ-14-Binh Minh | 112 | 3.3 | 3.3 | 10.6 | 0.418 | 0 | 1.17 | 0.85 | 3.00 | 5.00 | 1.67 |
| 50_Nghệ_Sĩ-16-Ngo Phuong Lan | 113 | 0.0 | 0.0 | 0.0 | 0.362 | 0 | 1.01 | 0.99 | 0.00 | 2.00 | — |
| 50_Nghệ_Sĩ-17-Anh Thu | 114 | 0.0 | 0.0 | 2.0 | 0.386 | 0 | 0.92 | 1.08 | 2.00 | 1.00 | 0.50 |
| 50_Nghệ_Sĩ-19-Bao Quoc | 116 | 0.0 | 0.0 | 0.0 | 0.599 | 0 | 0.99 | 1.01 | 3.00 | 4.00 | 1.33 |
| 50_Nghệ_Sĩ-25-Xuan Lan | 122 | 0.0 | 0.0 | 0.0 | 0.364 | 0 | 0.85 | 1.18 | 1.00 | 2.00 | 2.00 |
| 50_Nghệ_Sĩ-26-Vo Hoang Yen | 123 | 0.0 | 0.0 | 0.6 | 0.415 | 0 | 1.04 | 0.96 | 2.00 | 4.00 | 2.00 |
| 50_Nghệ_Sĩ-32-Giang My | 127 | 0.0 | 0.0 | 0.0 | 0.435 | 0 | 0.89 | 1.12 | 3.00 | 6.00 | 2.00 |
| 50_Nghệ_Sĩ-40-Tu Trinh | 133 | 0.0 | 0.0 | 0.0 | 0.540 | 0 | 1.18 | 0.85 | 3.00 | 5.00 | 1.67 |
| 50_Nghệ_Sĩ-44-Mai Phuong Thuy | 137 | 0.0 | 0.0 | 0.0 | 0.425 | 0 | 0.99 | 1.01 | 1.00 | 5.00 | 5.00 |
| 50_Nghệ_Sĩ-47-Thanh Dien Thanh Kim Hue | 139 | 0.0 | 0.0 | 7.6 | 0.393 | 0 | 0.89 | 1.12 | 2.00 | 2.00 | 1.00 |
| 50_Nghệ_Sĩ-48-Tang Bao Quyen | 140 | 0.0 | 0.0 | 0.0 | 0.613 | 0 | 0.93 | 1.07 | 0.00 | 4.00 | — |
| 50_Nghệ_Sĩ-49-Cam Ly | 141 | 0.0 | 0.0 | 1.3 | 0.441 | 0 | 1.00 | 1.00 | 1.00 | 3.00 | 3.00 |
| An | 146 | 0.0 | 0.0 | 0.0 | 0.587 | 0 | 0.85 | 1.17 | 5.00 | 3.00 | 0.60 |
| Bi | 159 | 0.0 | 0.0 | 2.8 | 0.651 | 100 | 1.13 | 0.88 | 3.00 | 5.00 | 1.67 |
| Bookaholic | 162 | 0.0 | 2.9 | 0.6 | 0.593 | 0 | 0.92 | 1.08 | 4.00 | 4.00 | 1.00 |
| Bot | 163 | 3.0 | 5.4 | 4.8 | 0.831 | 100 | 1.07 | 0.94 | 4.00 | 4.00 | 1.00 |
| Bà_Già_Đọc_Sách | 164 | 0.0 | 1.8 | 6.4 | 0.707 | 100 | 0.87 | 1.15 | 4.00 | 5.00 | 1.25 |
| Bình_An | 170 | 0.0 | 0.0 | 2.1 | 0.557 | 100 | 0.84 | 1.20 | 3.00 | 2.00 | 0.67 |
| Bình_Minh | 171 | 0.0 | 0.6 | 0.0 | 0.687 | 100 | 1.03 | 0.97 | 4.00 | 5.00 | 1.25 |
| Bích_Ngọc | 173 | 0.0 | 0.0 | 0.0 | 0.771 | 100 | 0.96 | 1.04 | 6.00 | 3.00 | 0.50 |
| Băng_Tâm | 175 | 0.0 | 0.0 | 5.5 | 0.498 | 0 | 0.91 | 1.10 | 6.00 | 4.00 | 0.67 |
| Bảo_Ngọc | 180 | 0.0 | 0.0 | 3.5 | 0.701 | 100 | 0.84 | 1.19 | 3.00 | 5.00 | 1.67 |
| Bắp | 182 | 0.0 | 0.0 | 0.0 | 0.472 | 0 | 0.80 | 1.25 | 7.00 | 4.00 | 0.57 |
| Bửu_Xim | 184 | 1.6 | 1.6 | 2.1 | 0.702 | 100 | 1.02 | 0.99 | 4.00 | 5.00 | 1.25 |
| Chiều_Thứ_6 | 191 | 0.0 | 0.0 | 2.8 | 0.672 | 100 | 1.03 | 0.97 | 5.00 | 5.00 | 1.00 |
| Chân_Như | 193 | 0.0 | 0.0 | 5.6 | 0.607 | 0 | 0.96 | 1.04 | 5.00 | 1.00 | 0.20 |
| Châu_Reading | 195 | 0.0 | 0.0 | 3.6 | 0.659 | 0 | 0.88 | 1.14 | 0.00 | 4.00 | — |
| Chúc_Sen | 197 | 0.0 | 0.0 | 3.1 | 0.635 | 0 | 0.84 | 1.19 | 4.00 | 4.00 | 1.00 |
| Công_Tuấn | 201 | 0.0 | 0.0 | 1.7 | 0.712 | 100 | 0.92 | 1.09 | 4.00 | 3.00 | 0.75 |
| Cú_Đêm_Radio | 203 | 0.0 | 0.0 | 1.1 | 0.666 | 0 | 0.99 | 1.01 | 4.00 | 5.00 | 1.25 |
| Danh_Nhân | 211 | 0.0 | 0.0 | 0.0 | 0.480 | 0 | 0.73 | 1.36 | 3.00 | 2.00 | 0.67 |
| Diễm_Khanh | 218 | 0.0 | 0.0 | 0.0 | 0.667 | 0 | 1.05 | 0.95 | 4.00 | 5.00 | 1.25 |
| Diệp_Thiên | 219 | 0.0 | 0.0 | 1.2 | 0.710 | 0 | 1.01 | 0.99 | 4.00 | 3.00 | 0.75 |
| Diệu_Âm_Như_Lai | 220 | 0.0 | 0.0 | 0.0 | 0.626 | 100 | 0.98 | 1.02 | 4.00 | 5.00 | 1.25 |
| Douglas_Stone | 222 | 0.0 | 0.0 | 0.0 | 0.469 | 100 | 0.95 | 1.05 | 5.00 | 5.00 | 1.00 |
| Dương_Liễu | 226 | 0.0 | 0.0 | 3.3 | 0.564 | 0 | 0.96 | 1.05 | 7.00 | 5.00 | 0.71 |
| Dương_Nhi | 227 | 1.2 | 2.4 | 1.8 | 0.633 | 100 | 1.01 | 0.99 | 4.00 | 5.00 | 1.25 |
| Fonos.vn | 233 | 7.3 | 7.3 | 3.9 | 0.676 | 0 | 0.97 | 1.03 | 4.00 | 3.00 | 0.75 |
| Giáng_Châu | 238 | 0.4 | 0.4 | 0.0 | 0.696 | 0 | 0.96 | 1.05 | 5.00 | 5.00 | 1.00 |
| Halfbob | 242 | 0.0 | 0.0 | 1.7 | 0.709 | 0 | 0.85 | 1.18 | 3.00 | 4.00 | 1.33 |
| Happy_Life | 243 | 0.0 | 0.0 | 1.5 | 0.560 | 0 | 1.13 | 0.88 | 6.00 | 4.00 | 0.67 |
| Henry_Brook | 245 | 0.0 | 0.0 | 0.6 | 0.728 | 0 | 0.94 | 1.06 | 4.00 | 3.00 | 0.75 |
| Hiền_Lương | 249 | 0.0 | 0.0 | 1.9 | 0.645 | 0 | 0.98 | 1.02 | 5.00 | 5.00 | 1.00 |
| Hiền_Lương_Xal | 250 | 0.0 | 1.0 | 3.6 | 0.518 | 0 | 1.01 | 0.99 | 4.00 | 5.00 | 1.25 |
| Hoa_Yêu_Audio | 253 | 2.5 | 2.5 | 1.5 | 0.719 | 100 | 0.92 | 1.09 | 7.00 | 6.00 | 0.86 |
| Hoài_Thu | 257 | 0.0 | 0.0 | 1.2 | 0.774 | 0 | 1.02 | 0.98 | 4.00 | 5.00 | 1.25 |
| Hoàng_Hiệp | 262 | 0.0 | 0.8 | 1.6 | 0.692 | 100 | 0.97 | 1.03 | 8.00 | 9.00 | 1.12 |
| Hoàng_Nguyễn | 265 | 0.0 | 0.0 | 2.7 | 0.646 | 100 | 0.96 | 1.04 | 5.00 | 2.00 | 0.40 |
| Hoàng_Tùng | 273 | 0.0 | 1.3 | 0.6 | 0.517 | 0 | 0.77 | 1.30 | 4.00 | 5.00 | 1.25 |
| Hoàng_Vinh | 274 | 0.0 | 1.1 | 1.1 | 0.736 | 100 | 1.06 | 0.94 | 4.00 | 4.00 | 1.00 |
| Huệ_Leo | 279 | 0.7 | 3.6 | 2.1 | 0.638 | 100 | 0.86 | 1.17 | 4.00 | 4.00 | 1.00 |
| Hà_Diễm | 284 | 3.6 | 3.6 | 1.8 | 0.369 | 0 | 1.05 | 0.95 | 4.00 | 4.00 | 1.00 |
| Hà_Thu | 288 | 0.0 | 0.0 | 1.5 | 0.698 | 0 | 0.92 | 1.08 | 3.00 | 5.00 | 1.67 |
| Hà_Thái | 289 | 0.0 | 0.0 | 0.0 | 0.692 | 100 | 1.03 | 0.97 | 6.00 | 5.00 | 0.83 |
| Hân_Phạm | 291 | 0.0 | 0.0 | 0.0 | 0.701 | 100 | 0.93 | 1.08 | 3.00 | 2.00 | 0.67 |
| Hùng_Thanh | 293 | 0.0 | 0.0 | 4.9 | 0.727 | 100 | 1.15 | 0.87 | 5.00 | 6.00 | 1.20 |
| Hương_Hoàng | 294 | 2.0 | 2.0 | 3.3 | 0.481 | 0 | 0.92 | 1.08 | 5.00 | 4.00 | 0.80 |
| Hướng_Dương | 295 | 3.2 | 3.9 | 7.7 | 0.689 | 0 | 1.02 | 0.98 | 0.00 | 2.00 | — |
| Hải_Hưng | 299 | 0.0 | 0.0 | 1.1 | 0.631 | 0 | 0.81 | 1.23 | 8.00 | 6.00 | 0.75 |
| Hồng_Hà | 304 | 0.0 | 0.0 | 0.7 | 0.560 | 0 | 0.97 | 1.03 | 2.00 | 3.00 | 1.50 |
| Hồng_Phượng | 308 | 0.0 | 1.5 | 1.0 | 0.655 | 0 | 0.96 | 1.05 | 6.00 | 5.00 | 0.83 |
| Hồng_Trinh | 309 | 0.0 | 2.9 | 0.0 | 0.718 | 100 | 0.98 | 1.02 | 4.00 | 4.00 | 1.00 |
| Inner_Space | 315 | 0.0 | 0.0 | 0.9 | 0.701 | 100 | 0.98 | 1.02 | 2.00 | 3.00 | 1.50 |
| Jasmine | 320 | 2.1 | 2.1 | 3.6 | 0.674 | 100 | 0.82 | 1.21 | 5.00 | 3.00 | 0.60 |
| Jessica | 323 | 0.0 | 0.0 | 4.2 | 0.594 | 100 | 0.84 | 1.19 | 4.00 | 3.00 | 0.75 |
| Jessica_Thảo_Nguyễn | 324 | 0.0 | 0.0 | 3.5 | 0.491 | 0 | 1.05 | 0.96 | 3.00 | 4.00 | 1.33 |
| Jesus.net | 325 | 2.3 | 5.3 | 0.0 | 0.374 | 0 | 1.05 | 0.95 | 5.00 | 6.00 | 1.20 |
| JinDo | 326 | 0.0 | 0.6 | 0.6 | 0.653 | 100 | 0.94 | 1.07 | 4.00 | 4.00 | 1.00 |
| Joe_Vitale | 327 | 0.0 | 0.0 | 0.0 | 0.588 | 0 | 0.79 | 1.26 | 0.00 | 5.00 | — |
| Kim_Anh | 341 | 0.0 | 0.5 | 4.4 | 0.564 | 100 | 0.93 | 1.08 | 6.00 | 4.00 | 0.67 |
| Kim_Liên | 344 | 3.4 | 3.4 | 5.5 | 0.525 | 0 | 0.86 | 1.17 | 4.00 | 4.00 | 1.00 |
| Kim_Oanh | 345 | 0.0 | 37.0 | 2.8 | 0.567 | 0 | 0.78 | 1.28 | 3.00 | 3.00 | 1.00 |
| Kim_Phụng | 347 | 0.0 | 0.0 | 0.0 | 0.574 | 100 | 0.97 | 1.03 | 4.00 | 5.00 | 1.25 |
| Kim_Quỳnh | 348 | 6.8 | 3.4 | 0.0 | 0.694 | 100 | 0.92 | 1.08 | 3.00 | 4.00 | 1.33 |
| Kim_Xuân | 349 | 0.0 | 0.0 | 12.5 | 0.713 | 100 | 0.95 | 1.05 | 5.00 | 5.00 | 1.00 |
| Ký_Ức_Lính | 356 | 0.0 | 0.0 | 0.0 | 0.608 | 0 | 0.87 | 1.15 | 4.00 | 6.00 | 1.50 |
| Linh_Nguyễn | 365 | 0.0 | 1.1 | 0.0 | 0.568 | 100 | 0.97 | 1.03 | 4.00 | 3.00 | 0.75 |
| Linh_Vo | 366 | 0.0 | 0.0 | 0.0 | 0.538 | 0 | 0.76 | 1.31 | 4.00 | 4.00 | 1.00 |
| Lê_Duy | 377 | 0.0 | 0.0 | 0.5 | 0.583 | 0 | 0.93 | 1.07 | 5.00 | 6.00 | 1.20 |
| Lê_Như_Quỳnh | 381 | 0.0 | 0.0 | 1.2 | 0.753 | 0 | 1.12 | 0.90 | 3.00 | 4.00 | 1.33 |
| Lê_Sơn | 382 | 0.9 | 1.3 | 1.3 | 0.630 | 0 | 0.84 | 1.18 | 5.00 | 4.00 | 0.80 |
| Lê_Đỗ_Quỳnh_Hương | 387 | 0.0 | 0.0 | 0.0 | 0.527 | 0 | 0.86 | 1.17 | 2.00 | 4.00 | 2.00 |
| Lê_Đức_Quân | 388 | 0.0 | 0.0 | 2.0 | 0.533 | 100 | 0.77 | 1.30 | 6.00 | 4.00 | 0.67 |
| Lộc_Trần | 394 | 0.0 | 0.0 | 0.0 | 0.759 | 0 | 0.99 | 1.01 | 4.00 | 4.00 | 1.00 |
| M.D | 397 | 1.9 | 1.9 | 7.4 | 0.700 | 0 | 1.02 | 0.98 | 8.00 | 6.00 | 0.75 |
| MC_Bảo_Linh | 398 | 2.7 | 4.9 | 1.6 | 0.700 | 0 | 1.02 | 0.98 | 4.00 | 3.00 | 0.75 |
| Mai_Hân_Voice | 408 | 0.0 | 0.0 | 0.0 | 0.660 | 100 | 1.05 | 0.95 | 2.00 | 3.00 | 1.50 |
| Mark_Minervini | 410 | 0.0 | 0.0 | 0.0 | 0.690 | 0 | 0.95 | 1.06 | 5.00 | 2.00 | 0.40 |
| Meredith_Mclver | 417 | 0.0 | 0.0 | 3.8 | 0.679 | 0 | 0.82 | 1.21 | 5.00 | 4.00 | 0.80 |
| Michele_Borba | 418 | 0.0 | 0.0 | 0.0 | 0.697 | 0 | 0.93 | 1.07 | 3.00 | 3.00 | 1.00 |
| Minh_Hòa | 423 | 0.0 | 0.0 | 2.6 | 0.700 | 0 | 1.00 | 1.00 | 5.00 | 7.00 | 1.40 |
| Minh_Hạnh | 424 | 0.0 | 0.0 | 4.0 | 0.555 | 0 | 1.14 | 0.88 | 5.00 | 6.00 | 1.20 |
| Minh_Niệm | 427 | 0.0 | 0.0 | 0.0 | 0.654 | 0 | 1.01 | 0.99 | 3.00 | 3.00 | 1.00 |
| Mèo | 432 | 0.0 | 0.0 | 0.0 | 0.498 | 0 | 0.90 | 1.11 | 3.00 | 1.00 | 0.33 |
| Mèo_Lười | 433 | 0.0 | 0.0 | 0.0 | 0.584 | 0 | 0.99 | 1.01 | 5.00 | 7.00 | 1.40 |
| Mẹ_Su | 438 | 0.0 | 0.0 | 0.0 | 0.725 | 100 | 0.93 | 1.08 | 2.00 | 2.00 | 1.00 |
| Mộc | 440 | 0.0 | 0.0 | 0.7 | 0.734 | 100 | 0.90 | 1.11 | 3.00 | 3.00 | 1.00 |
| Mộc_Nhi | 441 | 0.0 | 1.4 | 2.1 | 0.700 | 0 | 1.02 | 0.98 | 3.00 | 5.00 | 1.67 |
| Mỹ_Hiền | 443 | 1.3 | 1.3 | 0.0 | 0.739 | 100 | 0.96 | 1.05 | 6.00 | 4.00 | 0.67 |
| Nan_Silver | 450 | 0.0 | 0.0 | 0.0 | 0.673 | 100 | 1.00 | 1.00 | 5.00 | 5.00 | 1.00 |
| Nguyễn_Hiến_Lê | 458 | 0.0 | 0.0 | 1.1 | 0.665 | 0 | 0.91 | 1.10 | 2.00 | 4.00 | 2.00 |
| Nguyễn_Kim_Ngân | 462 | 0.0 | 0.6 | 0.0 | 0.640 | 0 | 0.93 | 1.07 | 4.00 | 4.00 | 1.00 |
| Nguyễn_Nguyệt_Ánh | 465 | 0.0 | 0.0 | 0.0 | 0.808 | 100 | 0.97 | 1.03 | 5.00 | 4.00 | 0.80 |
| Nguyễn_Ngọc_Truyền | 466 | 4.5 | 4.5 | 6.4 | 0.770 | 100 | 0.99 | 1.01 | 5.00 | 5.00 | 1.00 |
| Nguyễn_Như_Mai | 467 | 0.0 | 0.0 | 0.0 | 0.761 | 100 | 1.12 | 0.89 | 4.00 | 2.00 | 0.50 |
| Nguyễn_Tài | 479 | 0.8 | 0.8 | 10.0 | 0.742 | 100 | 0.91 | 1.09 | 3.00 | 4.00 | 1.33 |
| Nguyễn_Văn_Khỏa | 480 | 0.0 | 0.0 | 2.0 | 0.463 | 100 | 0.84 | 1.19 | 4.00 | 2.00 | 0.50 |
| Ngọc_Như | 490 | 0.0 | 1.4 | 2.1 | 0.426 | 0 | 0.79 | 1.27 | 4.00 | 3.00 | 0.75 |
| Ngọc_Thiện | 494 | 0.0 | 0.0 | 3.9 | 0.780 | 0 | 1.23 | 0.81 | 4.00 | 4.00 | 1.00 |
| Ngọc_Xuân | 497 | 6.1 | 6.1 | 8.2 | 0.563 | 0 | 0.96 | 1.04 | 4.00 | 2.00 | 0.50 |
| Nhã_Quỳnh | 500 | 0.0 | 0.0 | 1.5 | 0.764 | 100 | 1.06 | 0.95 | 2.00 | 6.00 | 3.00 |
| Như_Tâm | 508 | 0.0 | 0.0 | 2.5 | 0.637 | 0 | 0.89 | 1.12 | 3.00 | 3.00 | 1.00 |
| Park_Jongseak | 514 | 3.4 | 3.4 | 0.0 | 0.716 | 100 | 0.90 | 1.11 | 5.00 | 3.00 | 0.60 |
| Phan_Hồng | 519 | 3.2 | 6.5 | 9.7 | 0.709 | 100 | 1.11 | 0.90 | 5.00 | 6.00 | 1.20 |
| Phúc_Lâm | 529 | 0.0 | 0.0 | 0.0 | 0.813 | 100 | 0.88 | 1.14 | 3.00 | 3.00 | 1.00 |
| Phương_Anh | 530 | 0.0 | 0.0 | 2.0 | 0.746 | 100 | 0.98 | 1.02 | 4.00 | 5.00 | 1.25 |
| Phượng_Trần | 535 | 0.0 | 0.0 | 0.0 | 0.699 | 100 | 1.09 | 0.92 | 5.00 | 4.00 | 0.80 |
| Phượng_Đinh | 536 | 0.0 | 0.0 | 1.1 | 0.678 | 0 | 0.85 | 1.18 | 4.00 | 1.00 | 0.25 |
| Quang_Thanh | 544 | 0.0 | 1.7 | 0.0 | 0.665 | 100 | 1.07 | 0.94 | 3.00 | 3.00 | 1.00 |
| Quang_Điền | 546 | 0.0 | 0.0 | 0.0 | 0.778 | 100 | 0.93 | 1.07 | 5.00 | 2.00 | 0.40 |
| Quốc_Minh | 552 | 0.0 | 0.0 | 3.4 | 0.614 | 100 | 0.95 | 1.05 | 4.00 | 3.00 | 0.75 |
| Quốc_Thịnh | 553 | 2.2 | 2.2 | 1.1 | 0.625 | 0 | 1.12 | 0.89 | 6.00 | 8.00 | 1.33 |
| Quỳnh_Cư | 555 | 6.1 | 6.1 | 13.3 | 0.608 | 100 | 0.84 | 1.19 | 4.00 | 4.00 | 1.00 |
| Quỳnh_Hái | 558 | 0.0 | 0.0 | 2.0 | 0.554 | 0 | 0.96 | 1.04 | 2.00 | 2.00 | 1.00 |
| Quỳnh_Lê | 561 | 0.0 | 0.0 | 0.0 | 0.716 | 100 | 0.95 | 1.06 | 0.00 | 0.00 | — |
| Ray_Josephs | 568 | 0.0 | 0.0 | 1.2 | 0.853 | 100 | 1.06 | 0.94 | 3.00 | 5.00 | 1.67 |
| Sherrie_Scheneider | 578 | 0.0 | 0.0 | 0.0 | 0.752 | 100 | 0.96 | 1.05 | 4.00 | 3.00 | 0.75 |
| Shu | 581 | 14.2 | 14.8 | 1.3 | 0.730 | 100 | 0.81 | 1.23 | 6.00 | 6.00 | 1.00 |
| Sophie_Mas | 582 | 0.0 | 0.0 | 4.2 | 0.702 | 0 | 1.06 | 0.95 | 2.00 | 3.00 | 1.50 |
| Stephen_G.Hyslop | 583 | 0.6 | 1.2 | 3.0 | 0.554 | 0 | 0.74 | 1.35 | 7.00 | 4.00 | 0.57 |
| Suzy_Welch | 587 | 2.3 | 2.3 | 0.0 | 0.806 | 100 | 1.06 | 0.94 | 4.00 | 4.00 | 1.00 |
| Sách_Hay_Bizbook | 588 | 0.0 | 0.0 | 3.4 | 0.868 | 100 | 1.04 | 0.96 | 4.00 | 5.00 | 1.25 |
| Sách_Nói_Công_Giáo | 590 | 0.0 | 0.0 | 0.8 | 0.820 | 100 | 0.94 | 1.06 | 4.00 | 4.00 | 1.00 |
| Thanh_Cúc | 597 | 0.0 | 0.0 | 0.0 | 0.610 | 100 | 0.93 | 1.08 | 3.00 | 2.00 | 0.67 |
| Thanh_Huyền | 598 | 0.0 | 0.7 | 0.0 | 0.672 | 100 | 1.06 | 0.94 | 2.00 | 4.00 | 2.00 |
| Thanh_Mai | 601 | 0.0 | 0.0 | 0.6 | 0.656 | 100 | 0.89 | 1.12 | 5.00 | 5.00 | 1.00 |
| Thanh_Sang | 604 | 0.0 | 0.0 | 0.0 | 0.749 | 100 | 1.03 | 0.97 | 3.00 | 4.00 | 1.33 |
| Thanh_Thủy | 605 | 2.2 | 1.6 | 0.0 | 0.466 | 0 | 0.89 | 1.13 | 4.00 | 3.00 | 0.75 |
| Thiền_Đăng | 615 | 0.0 | 0.0 | 7.2 | 0.634 | 100 | 0.93 | 1.08 | 1.00 | 5.00 | 5.00 |
| Thoan_Đây | 616 | 0.0 | 0.0 | 1.7 | 0.572 | 100 | 0.76 | 1.32 | 3.00 | 2.00 | 0.67 |
| Thu_Dung | 620 | 0.0 | 20.0 | 0.8 | 0.657 | 100 | 0.83 | 1.21 | 4.00 | 5.00 | 1.25 |
| Thu_Hà | 623 | 0.0 | 0.0 | 0.0 | 0.617 | 0 | 0.89 | 1.12 | 6.00 | 4.00 | 0.67 |
| Thu_Uy | 631 | 1.4 | 0.0 | 2.9 | 0.515 | 100 | 1.04 | 0.96 | 4.00 | 5.00 | 1.25 |
| Thyều_Shi | 633 | 0.0 | 0.0 | 0.0 | 0.525 | 0 | 0.98 | 1.02 | 2.00 | 2.00 | 1.00 |
| Thái_Bảo | 634 | 1.7 | 1.7 | 0.0 | 0.625 | 0 | 1.18 | 0.85 | 6.00 | 5.00 | 0.83 |
| Thùy_Dung | 637 | 0.0 | 1.1 | 0.0 | 0.648 | 100 | 1.09 | 0.92 | 4.00 | 6.00 | 1.50 |
| Thương_Huyền | 645 | 4.0 | 4.0 | 0.0 | 0.603 | 0 | 1.04 | 0.96 | 4.00 | 3.00 | 0.75 |
| Thảo_Nguyên | 647 | 0.0 | 0.0 | 0.0 | 0.781 | 0 | 1.04 | 0.96 | 4.00 | 4.00 | 1.00 |
| Tiểu_Thư_Thỏ | 653 | 0.0 | 0.0 | 1.9 | 0.471 | 0 | 1.07 | 0.93 | 4.00 | 5.00 | 1.25 |
| Tom_Buckley | 655 | 5.6 | 2.5 | 1.2 | 0.549 | 0 | 0.95 | 1.05 | 4.00 | 2.00 | 0.50 |
| Tom_Corley | 656 | 1.5 | 1.5 | 1.5 | 0.784 | 0 | 0.94 | 1.06 | 5.00 | 3.00 | 0.60 |
| Tom_Rath | 657 | 0.0 | 0.0 | 0.4 | 0.579 | 0 | 1.08 | 0.93 | 2.00 | 3.00 | 1.50 |
| Trang_Hạ | 660 | 0.0 | 0.0 | 2.8 | 0.701 | 100 | 1.08 | 0.92 | 5.00 | 6.00 | 1.20 |
| Trang_Nghi | 661 | 0.0 | 0.0 | 0.0 | 0.576 | 100 | 1.05 | 0.95 | 5.00 | 5.00 | 1.00 |
| Travis_Bradberry | 664 | 0.0 | 0.0 | 0.5 | 0.661 | 0 | 0.98 | 1.02 | 6.00 | 6.00 | 1.00 |
| Troy_Amdahl | 665 | 0.0 | 0.0 | 0.0 | 0.670 | 0 | 1.02 | 0.98 | 4.00 | 3.00 | 0.75 |
| Trí | 671 | 0.0 | 0.0 | 0.0 | 0.731 | 0 | 0.98 | 1.02 | 5.00 | 4.00 | 0.80 |
| Trí_Tuệ_Nhân_Tạo | 673 | 2.8 | 3.5 | 0.0 | 0.686 | 0 | 0.99 | 1.01 | 7.00 | 5.00 | 0.71 |
| Trương_Hân_Vũ | 678 | 4.3 | 4.3 | 0.0 | 0.804 | 100 | 0.95 | 1.05 | 3.00 | 3.00 | 1.00 |
| Trầm_Radio | 681 | 0.0 | 0.6 | 7.8 | 0.561 | 100 | 1.02 | 0.98 | 5.00 | 7.00 | 1.40 |
| Trần_Thu_Yên | 689 | 0.0 | 0.8 | 7.7 | 0.751 | 100 | 0.93 | 1.07 | 4.00 | 3.00 | 0.75 |
| Trần_Vũ | 693 | 0.0 | 0.0 | 3.2 | 0.546 | 0 | 0.87 | 1.15 | 4.00 | 5.00 | 1.25 |
| Trịnh_Trọng_Tuân | 695 | 0.0 | 0.0 | 16.2 | 0.404 | 100 | 0.90 | 1.11 | 2.00 | 5.00 | 2.50 |
| Trở_Lại_Làm_Người | 697 | 0.0 | 0.0 | 6.8 | 0.659 | 100 | 0.90 | 1.11 | 2.00 | 5.00 | 2.50 |
| Tuấn_Anh | 698 | 0.0 | 0.0 | 2.7 | 0.766 | 100 | 1.01 | 0.99 | 6.00 | 3.00 | 0.50 |
| Tuệ_Tâm | 701 | 0.0 | 0.0 | 11.6 | 0.449 | 100 | 0.92 | 1.09 | 5.00 | 5.00 | 1.00 |
| Tào_Dư_Chương | 702 | 1.4 | 0.9 | 3.3 | 0.466 | 0 | 0.91 | 1.10 | 5.00 | 4.00 | 0.80 |
| Tám_Hà | 703 | 0.0 | 0.0 | 0.0 | 0.595 | 0 | 0.97 | 1.03 | 3.00 | 4.00 | 1.33 |
| Tình_Yêu | 710 | 0.0 | 0.0 | 0.0 | 0.620 | 0 | 1.15 | 0.87 | 5.00 | 3.00 | 0.60 |
| Tịnh_Không | 716 | 7.3 | 8.0 | 0.0 | 0.665 | 0 | 1.07 | 0.93 | 6.00 | 4.00 | 0.67 |
| Tịnh_Khẩu | 717 | 0.0 | 0.0 | 0.0 | 0.710 | 100 | 1.07 | 0.93 | 6.00 | 6.00 | 1.00 |
| Uyên_Minh | 719 | 0.0 | 0.0 | 0.0 | 0.769 | 100 | 1.06 | 0.95 | 4.00 | 5.00 | 1.25 |
| VN_Youtuber | 722 | 0.0 | 0.9 | 0.9 | 0.680 | 100 | 0.98 | 1.02 | 6.00 | 4.00 | 0.67 |
| Vera_Tuệ_An | 725 | 0.0 | 0.0 | 1.6 | 0.473 | 0 | 0.98 | 1.02 | 3.00 | 3.00 | 1.00 |
| Vi_Khanh | 726 | 0.0 | 0.0 | 1.2 | 0.757 | 100 | 0.89 | 1.13 | 5.00 | 3.00 | 0.60 |
| Vivien_Phi | 729 | 0.0 | 0.0 | 0.0 | 0.559 | 0 | 0.83 | 1.21 | 3.00 | 3.00 | 1.00 |
| Viết_Linh | 730 | 0.0 | 0.0 | 0.7 | 0.554 | 0 | 0.89 | 1.13 | 5.00 | 6.00 | 1.20 |
| Việt_Dũng | 733 | 0.0 | 0.0 | 0.0 | 0.684 | 100 | 1.05 | 0.95 | 4.00 | 6.00 | 1.50 |
| Việt_Hùng | 734 | 0.0 | 0.0 | 2.3 | 0.690 | 0 | 1.11 | 0.90 | 4.00 | 6.00 | 1.50 |
| Việt_Nguyễn | 736 | 0.0 | 0.0 | 3.0 | 0.546 | 0 | 1.01 | 0.99 | 3.00 | 3.00 | 1.00 |
| Việt_Sử_Oai_Hùng | 737 | 12.0 | 12.0 | 1.2 | 0.711 | 100 | 0.85 | 1.18 | 4.00 | 3.00 | 0.75 |
| Vmt27 | 738 | 0.6 | 0.6 | 10.7 | 0.410 | 0 | 0.94 | 1.07 | 5.00 | 4.00 | 0.80 |
| Voiz | 739 | 0.0 | 0.0 | 0.0 | 0.597 | 0 | 0.77 | 1.29 | 4.00 | 5.00 | 1.25 |
| Volker_Kitz | 740 | 0.0 | 0.8 | 5.9 | 0.661 | 100 | 0.92 | 1.08 | 1.00 | 4.00 | 4.00 |
| Vân_An | 743 | 0.0 | 0.0 | 0.0 | 0.490 | 0 | 0.92 | 1.09 | 4.00 | 4.00 | 1.00 |
| Võ_Anh_Thơ | 746 | 0.0 | 0.8 | 2.3 | 0.704 | 0 | 1.03 | 0.97 | 5.00 | 8.00 | 1.60 |
| Văn_Hoàng | 748 | 0.0 | 0.0 | 0.0 | 0.751 | 100 | 1.13 | 0.88 | 2.00 | 4.00 | 2.00 |
| Văn_Tài | 749 | 0.0 | 0.0 | 0.0 | 0.569 | 0 | 0.97 | 1.03 | 6.00 | 7.00 | 1.17 |
| Vũ_Liêm | 751 | 0.0 | 0.0 | 2.8 | 0.445 | 0 | 0.95 | 1.05 | 6.00 | 4.00 | 0.67 |
| Vườn_Xanh_Audio_Book | 755 | 0.0 | 0.8 | 1.6 | 0.661 | 0 | 1.00 | 1.00 | 4.00 | 4.00 | 1.00 |
| Xuân_Hùng | 764 | 0.0 | 0.0 | 0.0 | 0.744 | 0 | 0.98 | 1.02 | 6.00 | 5.00 | 0.83 |
| Yogi_Quỳnh_Nga | 769 | 0.0 | 0.0 | 3.9 | 0.624 | 100 | 0.82 | 1.21 | 3.00 | 2.00 | 0.67 |
| Yunana | 770 | 0.0 | 0.0 | 5.2 | 0.576 | 0 | 0.98 | 1.02 | 3.00 | 3.00 | 1.00 |
| Zuzanna_Cele | 776 | 95.6 | 95.6 | 9.9 | 0.576 | 100 | 0.84 | 1.19 | 4.00 | 4.00 | 1.00 |
| Ánh_Tuyết | 781 | 0.0 | 0.0 | 10.1 | 0.507 | 0 | 1.05 | 0.95 | 4.00 | 4.00 | 1.00 |
| Đoàn_Văn_Nguyên | 785 | 0.0 | 0.0 | 2.3 | 0.572 | 0 | 0.84 | 1.20 | 7.00 | 4.00 | 0.57 |
| Đình_Duy | 791 | 0.0 | 0.0 | 0.0 | 0.569 | 100 | 0.94 | 1.06 | 5.00 | 5.00 | 1.00 |
| Định_Phương | 801 | 0.0 | 0.0 | 0.0 | 0.604 | 0 | 1.00 | 1.00 | 3.00 | 3.00 | 1.00 |
| Đức_Uy | 809 | 0.0 | 2.0 | 0.0 | 0.556 | 100 | 0.81 | 1.23 | 6.00 | 4.00 | 0.67 |

## Theo phong cách — `pho_nen_c_step049999_round_t0.3_idaudio`

| Phong cách | Giọng | n | CER % thật | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật |
|---|---|---|---|---|---|---|---|
| ? | 50_Nghệ_Sĩ-01-Quyen Linh, 50_Nghệ_Sĩ-02-Ngo Thanh Van, 50_Nghệ_Sĩ-03-Thien Ly, 50_Nghệ_Sĩ-04-Dam Vinh Hung, 50_Nghệ_Sĩ-05-Trung Dung, 50_Nghệ_Sĩ-06-Kim Xuan, 50_Nghệ_Sĩ-07-Thanh Mai, 50_Nghệ_Sĩ-08-Ha Kieu Anh, 50_Nghệ_Sĩ-09-Thanh Loc, 50_Nghệ_Sĩ-11-Nguyen Thi Huyen, 50_Nghệ_Sĩ-12-Thanh Thuy Duc Thinh, 50_Nghệ_Sĩ-13-Thanh Thuy, 50_Nghệ_Sĩ-14-Binh Minh, 50_Nghệ_Sĩ-16-Ngo Phuong Lan, 50_Nghệ_Sĩ-17-Anh Thu, 50_Nghệ_Sĩ-18-Cam Van, 50_Nghệ_Sĩ-19-Bao Quoc, 50_Nghệ_Sĩ-20-Quynh Hoa, 50_Nghệ_Sĩ-21-Truong Minh Quoc Thai, 50_Nghệ_Sĩ-22-Thanh Tung, 50_Nghệ_Sĩ-23-Ha Xuyen, 50_Nghệ_Sĩ-24-Duong Yen Ngoc, 50_Nghệ_Sĩ-25-Xuan Lan, 50_Nghệ_Sĩ-26-Vo Hoang Yen, 50_Nghệ_Sĩ-29-Phuoc Sang, 50_Nghệ_Sĩ-30-Le Khanh, 50_Nghệ_Sĩ-31-Thanh Bach, 50_Nghệ_Sĩ-32-Giang My, 50_Nghệ_Sĩ-33-Viet Trinh, 50_Nghệ_Sĩ-34-Thanh Van, 50_Nghệ_Sĩ-35-Phuong Thanh, 50_Nghệ_Sĩ-37-Thuy Dung, 50_Nghệ_Sĩ-38-Hong Hanh, 50_Nghệ_Sĩ-40-Tu Trinh, 50_Nghệ_Sĩ-41-Le Quy Binh, 50_Nghệ_Sĩ-42-Hong Anh, 50_Nghệ_Sĩ-43-Chi Bao, 50_Nghệ_Sĩ-44-Mai Phuong Thuy, 50_Nghệ_Sĩ-46-Anh Quan, 50_Nghệ_Sĩ-47-Thanh Dien Thanh Kim Hue, 50_Nghệ_Sĩ-48-Tang Bao Quyen, 50_Nghệ_Sĩ-49-Cam Ly, 50_Nghệ_Sĩ-50-Dai Nghia, 9asic, Agne_Minh_Lý, AlphaBê, An, An_Nhiên, An_Đồng, Anh_Chi, Anh_Khôi, Anh_Thơ, Anh_Tú, Annie, Audio_Phật_Pháp, Banni, Barbara_Pease, Bary_J.Nalebuff, Battlecry, Bi, Bibimbap_Bắp, Bili, Bookaholic, Bot, Bà_Già_Đọc_Sách, Bà_Tùng_Long, Bá_Tiến, Bá_Trung, Bách_Diệp, Bánh_Hoa_Tròn, Bình_An, Bình_Minh, Bình_Nguyên, Bích_Ngọc, Bích_Phương, Băng_Tâm, Bạch_Lý, Bạch_Nga, Bảo_Anh, Bảo_Linh, Bảo_Ngọc, Bảo_Trung, Bắp, Bối_Bối, Bửu_Xim, CNTN, Cao_Hương, Cara, Chester_Elton, Chiếu_Thành, Chiều_Thương, Chiều_Thứ_6, Chu_Hạo_Huy, Chân_Như, Châu_Nhựt_Hoa, Châu_Reading, Chí_Tài, Chúc_Sen, Chương_Vũ, Cá_Bống, Công_Nghĩa, Công_Tuấn, Cùng_Bạn_Đọc_Sách, Cú_Đêm_Radio, Cún, Cẩm_Thu, Cậu_Đây, Cỏ_Lông_Chông, Daisy, Dan_Heath, Dan_Sullivan, Danh_Nhân, Dauphine_Julliand, David_Devin, David_L._Dodd, Di_Li, Diên_Vỹ, Diễm_Hân, Diễm_Khanh, Diệp_Thiên, Diệu_Âm_Như_Lai, Dong_Do_Studio, Douglas_Stone, Dr.Fredrick_J.Pashkow, Ds_Ngọc, Duy_Ly, Dương_Liễu, Dương_Nhi, Dương_Trần, Dương_Tường, Edmondo_De_Amicis, Elaine_Mazlish, Elly_Trương, Fonos.vn, Giang_MJ, Giang_Nguyễn, Giang_Ngọc, Giác_Duyên, Giáng_Châu, Giáng_Tiên, HTV, Hal_F.Rosenbluth, Halfbob, Happy_Life, Harvey_McKinnon, Henry_Brook, Hie_Hie, Hiếu_Hạnh, Hiền_Dũng, Hiền_Lương, Hiền_Lương_Xal, Hiểu_Kỳ, Hoa_Vô_Ưu, Hoa_Yêu_Audio, Honey, Howard_Schultz, Hoài_Thanh, Hoài_Thu, Hoàn_Lê, Hoàng, Hoàng_Anh, Hoàng_Chi, Hoàng_Hiệp, Hoàng_Hương, Hoàng_Ly, Hoàng_Nguyễn, Hoàng_Ngọc, Hoàng_Quân, Hoàng_Quí, Hoàng_Thùy_Linh, Hoàng_Thúy, Hoàng_Trang, Hoàng_Tuấn, Hoàng_Tùng, Hoàng_Vinh, Hoàng_Yến, Huy_Hồ, Huy_Tâm, Huyền_Trang, Huệ_Leo, Huệ_Tâm, Huỳnh_Hữu_Thiên_Ân, Huỳnh_Thu_Thảo, Hy, Hà_Diễm, Hà_Mai, Hà_Phương, Hà_Thao, Hà_Thu, Hà_Thái, Hà_Vy, Hân_Phạm, Hùng_Sơn, Hùng_Thanh, Hương_Hoàng, Hướng_Dương, Hạ_An, Hạ_Dịch_Ân, Hạnh_Thúy, Hải_Hưng, Hải_Yến, Hải_Đước, Hằng_Lê, Hồng_Huệ, Hồng_Hà, Hồng_Nhung, Hồng_Nương_Tử, Hồng_Phong, Hồng_Phượng, Hồng_Trinh, Hồng_Vị, Hồng_Đào, Hộ_Sách_199x, Hữu_Nhân, I_Am_Nang, Inner_Space, Iris_Cao, Isabelle_Thomas, Jack_Trout, James_A._Robinson, Jasmine, Jason, Jay_Papasan, Jessica, Jessica_Thảo_Nguyễn, Jesus.net, JinDo, Joe_Vitale, John_David_Mann, John_Robino, John_Toại, Julie_Nguyễn, Ka_Nguyễn, Kent_Healy, Kevin_Harrington, Khánh_Hoàng, Khánh_Trắng, Khương_Ngọc_Đình, Khắc_Huy, Khắc_Thiệu, Khởi_Nguyên, Kim_Anh, Kim_Duyên, Kim_Kiều, Kim_Liên, Kim_Oanh, Kim_Phượng, Kim_Phụng, Kim_Quỳnh, Kim_Xuân, Kin, Kiến_Văn, Kiều_Duyên, Kiều_Hạnh, Kiều_My, Koga_Fumitake, Ký_Ức_Lính, Kỳ_Duyên, Labibi, Lam_Phương, Lan_Chi, Lan_Thi, Laura_Ries, Lemon_Media, LiLi, Linh_Nguyễn, Linh_Vo, Lisa_Trần, LittleHaley, Liên_Xuyến, Liêu_Lãm, Loren_Cunningham, Love_Kids, Lychee, Lát_Radio, Lâm_Thanh_Toàn, Lâm_Tiểu_Giao, Lê_Duy, Lê_Duyên, Lê_Minh_Ngọc, Lê_Minh_Thương, Lê_Như_Quỳnh, Lê_Sơn, Lê_Thảo, Lê_Vương, Lê_Xuân_Khoa, Lê_Yến, Lê_Đỗ_Quỳnh_Hương, Lê_Đức_Quân, Lôi_Mễ, Lưu_Hà, Lương_Lệ_Khoa, Lạc_Lạc, Lệ_Quyên, Lộc_Trần, Lời_Của_Gió, Lữ_Thứ, M.D, MC_Bảo_Linh, MC_Hải_Yến, MC_Ngọc_Lâm, MC_Quốc_Bình, MC_Rin, MC_Thu_Trang, MC_Thảo_Nguyên, MC_Tuấn_Anh, Mai_Anh, Mai_Hân, Mai_Hân_Voice, Mai_Trang, Mark_Minervini, Mark_Scullard, Mark_Twain, Mark_Victor_Hansen, Matean, MayMayMay, Meredith_McIver, Meredith_Mclver, Michele_Borba, Minh_Dũng, Minh_Hiền, Minh_Hoàng, Minh_Huệ, Minh_Hòa, Minh_Hạnh, Minh_Hằng, Minh_Nguyệt, Minh_Niệm, Minh_Thạnh, Minh_Trung, Minh_Tân, Mr_Thu, Mèo, Mèo_Lười, Mạc_Duy_Thắng, Mạc_Ngôn, Mạnh_Linh, Mạnh_Tuấn, Mẹ_Su, Mến_Yêu_Giêsu, Mộc, Mộc_Nhi, Mỹ_Duyên, Mỹ_Hiền, Mỹ_Lan, Mỹ_Trang, NH, Nalik_Book, Nam_Miền_Nam, Nam_Phong, Nan_Silver, Nghe_Nắng_Kể, Nguyên, Nguyên_Hà, Nguyên_Phong, Nguyễn_Bảo_Hùng, Nguyễn_Cao_Kỳ_Duyên, Nguyễn_Duy_Minh, Nguyễn_Hiến_Lê, Nguyễn_Huy, Nguyễn_Huy_Thắng, Nguyễn_Kim_Mai_Thư, Nguyễn_Kim_Ngân, Nguyễn_Nam_Dương, Nguyễn_Nguyễn, Nguyễn_Nguyệt_Ánh, Nguyễn_Ngọc_Truyền, Nguyễn_Như_Mai, Nguyễn_Nhật_Ánh, Nguyễn_Phương_Văn, Nguyễn_Phước_Hải, Nguyễn_Thu, Nguyễn_Thành, Nguyễn_Thành_Vũ, Nguyễn_Thúy_Phương, Nguyễn_Thị_Hiệp, Nguyễn_Thị_Ngọc_Diệp, Nguyễn_Thị_Xuân, Nguyễn_Trang, Nguyễn_Tài, Nguyễn_Văn_Khỏa, Nguyễn_Văn_Ái, Ngô_Hồng, Ngô_Thị_Mềm, Ngọc_Diễm, Ngọc_Hiếu, Ngọc_Hân, Ngọc_Lan, Ngọc_Long, Ngọc_Minh, Ngọc_Như, Ngọc_Quý, Ngọc_Quế, Ngọc_Quỳnh, Ngọc_Thiện, Ngọc_Trà, Ngọc_Vân, Ngọc_Xuân, Ngọc_Ánh, Nhà_Hát_Kịch_VN, Nhã_Quỳnh, Nhã_Trâm, Nhím_Xù, Nhơn_Trần, Như_Hải, Như_Minh, Như_Ngọc, Như_Quỳnh, Như_Tâm, Nhất_Linh, Nina, Norm_Brodsky, Nàng_Gió, Nào_Đi_Thôi, Park_Jongseak, Park_Soon_Ae, Peggy_Van_Pelt, Peter_D._Schiff, Peter_Lynch, Phan_Hồng, Phan_Phương_Thảo, Phan_Quốc_Bảo, Phan_Vũ_Linh, Phàm_Tỷ, Phát_Thanh_Sóc_Trăng, Phùng_Thu_Ngân, Phú_Cường, Phú_Thăng, Phúc_An, Phúc_Lâm, Phương_Anh, Phương_Minh, Phương_Ocean, Phương_Thảo, Phượng_Hồng, Phượng_Trần, Phượng_Đinh, Phạm_Bá_Hoa, Phạm_Công_Luận, Phạm_Hùng, Phạm_Ngọc_Đông, Phạm_Vân, QiQi, Quang_Dũng, Quang_Thanh, Quang_Tâm, Quang_Điền, Queen_Voice, Quyên_Di, Quảng_Bùi, Quảng_Âm, Quế_Anh, Quốc_Minh, Quốc_Thịnh, Quỳnh_Anh, Quỳnh_Cư, Quỳnh_Dao, Quỳnh_Giang, Quỳnh_Hái, Quỳnh_Khang_Media, Quỳnh_Lan, Quỳnh_Lê, Quỳnh_Như, Quỳnh_Phương, Quỳnh_Trang, Quỳnh_Trâm, Quỷ_Cổ_Nữ, Radio_Kết_Nối, Ray_Josephs, Rin, Robert_Kiyosaki, Robin_Stuart-Kotze, Rocky, Ron_Taylor, Russ_Hudson, S.J._Scott, SHI, San_Hô, Sherrie_Scheneider, Sherryl_Sandberg, Shine_Bright, Shu, Sophie_Mas, Stephen_G.Hyslop, Stephen_Hawking, Steve_Chandler, Steven_D.Levitt, Suzy_Welch, Sách_Hay_Bizbook, Sách_Nói_Bản_Full, Sách_Nói_Công_Giáo, Sách_Nói_Hay_Mỗi_Ngày, Sách_Và_Bạn, Sống_Lành, TPD124, TV5050, Thanh_Bình, Thanh_Cúc, Thanh_Huyền, Thanh_Hảo, Thanh_Long, Thanh_Mai, Thanh_Nguyệt, Thanh_Phương, Thanh_Sang, Thanh_Thủy, Thanh_Trúc, Thanh_Tuấn, Thanh_Tùng, Thanh_Xuân, The_Rose, Thi_Lê, Thiên_Kim, Thiên_Thảo, Thiên_Ân, Thiền_Đăng, Thoan_Đây, Thomas_Cathcart, Thomas_M._Campbell_II, Thu, Thu_Dung, Thu_Hiền, Thu_Hoàn, Thu_Hà, Thu_Hằng, Thu_Hồng, Thu_Loan, Thu_Sao, Thu_Thảo, Thu_Thủy, Thu_Trang, Thu_Uy, Thy_Mai, Thyều_Shi, Thái_Bảo, Thái_Hoàng_Phi, Thùy_Châu, Thùy_Dung, Thùy_Duyên, Thùy_Dương, Thùy_Khanh, Thùy_Thương_Ánh_Dương, Thùy_Uyên, Thúy_Công, Thúy_Trà, Thương_Huyền, Thảo_Chi, Thảo_Nguyên, Thảo_Trang, Thế_Nam, Thủy_Tiên, Tiểu_Quyên, Tiểu_Thiện_Linh, Tiểu_Thư_Thỏ, Tiểu_Yết, Tom_Buckley, Tom_Corley, Tom_Rath, Tony_Schwartz, Trang_Hip, Trang_Hạ, Trang_Nghi, Trang_Radio, Trang_Trần, Travis_Bradberry, Troy_Amdahl, Trung_Can, Trung_Hậu, Trung_Nghị, Trái_Táo, Trân_Châu, Trí, Trí_An, Trí_Tuệ_Nhân_Tạo, Trí_Viễn, Trúc_Vĩnh_Hoa, Trương_Anh_Quốc, Trương_Gia_Hòa, Trương_Hân_Vũ, Trương_Thị_Đệ, Trường_Tân, Trầm_Radio, Trần_Anh_Kiệt, Trần_Diệu_Lan, Trần_Huỳnh_Phương_Trang, Trần_Hữu_Kham, Trần_Kim_Bảng, Trần_Ngọc_San, Trần_Thu_Uyên, Trần_Thu_Yên, Trần_Trung_Đạo, Trần_Tuyết_Minh, Trần_Vân, Trần_Vũ, Trần_Đào_Nguyễn, Trịnh_Trọng_Tuân, Trọng_Thanh, Trở_Lại_Làm_Người, Tuấn_Anh, Tuệ_Ngọc_Vân_Vân, Tuệ_Nhi, Tuệ_Tâm, Tào_Dư_Chương, Tám_Hà, Tám_Tình_Tang, Tâm_An, Tâm_Hiếu, Tâm_Hồn_Của_Sách, Tâm_Kiến_Chánh, Tâm_Từ, Tình_Yêu, Tô_Hoài, Túc_Xuân_Lễ, Tường_Vi, Tường_Vy, Tạ_Ngọc_Ái, Tịnh_Không, Tịnh_Khẩu, Tố_Oanh, Uyên_Minh, Uyển_Sĩ_Quân, VDC_Audio, VN_Youtuber, VOH, VOV_Giao_Thông, Vera_Tuệ_An, Vi_Khanh, Vicky, Vicky_Robin, Vivien_Phi, Viết_Linh, Việt_Anh, Việt_Cường, Việt_Dũng, Việt_Hùng, Việt_Hằng, Việt_Nguyễn, Việt_Sử_Oai_Hùng, Vmt27, Voiz, Volker_Kitz, Vu_Truong_Huynh, Vy_Vy, Vân_An, Vân_Anh, Vân_Ngọc, Võ_Anh_Thơ, Võ_Hoài_Nam, Văn_Hoàng, Văn_Tài, Vĩnh_Trinh, Vũ_Liêm, Vũ_Trung_Hải, Vũ_Trụ_Nguyên_Thủy, Vương_Hồng_Sển, Vườn_Xanh_Audio_Book, Wally_Wood, Warren_H._Schmidt, Wilhelm_Grimm, William_Doyle, Xuân, Xuân_Diệu, Xuân_Hiếu, Xuân_Huy, Xuân_Hùng, Xuân_Khoa, Xuân_Mai, Xíu, YaYa, Yogi_Quỳnh_Nga, Yunana, Yên_Như, Yến_Anh, Yến_Linh, Yến_Nhi, Yến_Thanh, Zuzanna_Cele, Ái_Hòa, Ái_Hằng, Ái_Vân, Ánh_Ngọc, Ánh_Tuyết, Ân_Thúy_Nga, Ý_Ý, Đi_và_Đọc, Đoàn_Văn_Nguyên, Đàm_Hà_Phú, Đàm_Thanh_Phượng, Đào_Duy_Anh, Đào_Hiếu, Đào_Mai, Đình_Duy, Đình_Soạn, Đông_Quân, Đăng_Trân, Đại_Thúc_Thụ, Đạt_Phi, Đằng_Đông, Đặng_Thiều_Quang, Đặng_Võ_Tuấn, Định_Nguyễn, Định_Phương, Đọc_Sách_Dùm_Bạn, Đồng_Linh, Đồng_Ngôn, Đỗ_Thụy, Độc_Thám_TV, Đức_Huy, Đức_Trọng, Đức_Uy | 200 | 1.2 ± 1.0 | 2.1 ± 0.4 | 0.628 ± 0.015 | 44.5 | 0.96 ± 0.01 |

Ma trận nhận dạng giọng: bỏ (710 giọng > 30); giọng đoán ở cột `du_doan` của `chi_tiet.tsv`, tỉ lệ đúng ở cột `Nhận dạng giọng %` (chọn trong cả 710 tâm giọng).

Đọc kết quả:
- Nhận dạng giọng trên `_goc` gần 100 % = nhãn dữ liệu sạch; thấp ở giọng nào thì giọng đó lẫn người hoặc trùng kênh thu với giọng khác.
- Checkpoint: nhận dạng cao + SECS cặp tiến gần `_vocoder` = mô hình giữ được âm sắc từng giọng.
- CER sinh so với CER thật: chênh lệch là phần mất độ dễ hiểu do mô hình (ASR cũng sai trên audio thật).
- Độ dài sinh/thật < 1: duration predictor đoán ngắn; dùng `length_scale` gợi ý trong demo (speakers.tsv).
- Ngừng sinh/thật gần 1 = mô hình ngừng nghỉ nhiều như người đọc trên cùng câu; gần 0 = đọc liền một mạch.

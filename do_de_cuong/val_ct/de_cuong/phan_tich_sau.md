# Phân tích sâu — `do_de_cuong/val_ct`

- 200 câu, 5 giọng, 7 nguồn so với audio thật. Không sinh lại: dùng embedding ECAPA, văn bản ASR và căn chỉnh MMS đã lưu trong `de_cuong/dac_trung.jsonl`.

## 1. Giống giọng

SECS (ECAPA, cosine). **Cùng câu** = chỉ số trong bao_cao.md. **Khác câu** = so với audio thật của các câu KHÁC cùng giọng: so được trực tiếp với hàng audio thật (hai bản ghi khác câu của chính người đó) — đây là trần tự nhiên. **Giọng khác** = sàn (TB với audio thật của 4 giọng còn lại). **Vị trí** = (khác câu − giọng khác) của nguồn chia cho cùng hiệu đó của audio thật: 100 % = giống người thật như chính người đó ở câu khác.

| Nguồn | SECS cùng câu | SECS khác câu (cùng giọng) | SECS giọng khác (sàn) | Vị trí |
|---|---|---|---|---|
| Audio thật (mốc) | 1 (mốc) | 0.781 ± 0.006 | 0.296 ± 0.006 | 100 % |
| Mel thật → HiFi-GAN (mốc vocoder) | 0.973 ± 0.001 | 0.769 ± 0.006 | 0.299 ± 0.006 | 97 % |
| ct_a_step009999_round_t0.3 (chỉ ID) | 0.727 ± 0.009 | 0.687 ± 0.005 | 0.293 ± 0.004 | 81 % |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.701 ± 0.010 | 0.669 ± 0.005 | 0.301 ± 0.005 | 76 % |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 0.740 ± 0.009 | 0.699 ± 0.006 | 0.297 ± 0.004 | 83 % |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.715 ± 0.010 | 0.680 ± 0.006 | 0.291 ± 0.004 | 80 % |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 0.748 ± 0.009 | 0.703 ± 0.006 | 0.290 ± 0.005 | 85 % |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 0.711 ± 0.010 | 0.678 ± 0.005 | 0.293 ± 0.005 | 79 % |

### Theo giọng: SECS khác câu (cùng giọng), sàn trong ngoặc

| Nguồn | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 |
|---|---|---|---|---|---|
| Audio thật (mốc) | 0.813 (0.337) | 0.749 (0.250) | 0.760 (0.336) | 0.790 (0.288) | 0.793 (0.269) |
| Mel thật → HiFi-GAN (mốc vocoder) | 0.797 (0.334) | 0.738 (0.253) | 0.755 (0.332) | 0.781 (0.296) | 0.775 (0.282) |
| ct_a_step009999_round_t0.3 (chỉ ID) | 0.716 (0.305) | 0.665 (0.274) | 0.721 (0.331) | 0.689 (0.279) | 0.642 (0.277) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.731 (0.324) | 0.659 (0.274) | 0.657 (0.337) | 0.658 (0.302) | 0.639 (0.266) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 0.742 (0.312) | 0.684 (0.282) | 0.716 (0.332) | 0.710 (0.285) | 0.641 (0.273) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.748 (0.317) | 0.655 (0.275) | 0.666 (0.329) | 0.677 (0.279) | 0.655 (0.258) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 0.734 (0.316) | 0.676 (0.263) | 0.735 (0.320) | 0.715 (0.294) | 0.656 (0.256) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 0.735 (0.323) | 0.661 (0.258) | 0.670 (0.326) | 0.668 (0.297) | 0.655 (0.260) |

### Theo bộ thu (giọng có hơn một bộ thu trong val)

Cột *cùng câu* = SECS sinh–thật cùng câu, tách theo bộ thu của câu đo. Cột *gần tâm* = cos TB của audio nguồn (mọi câu val của giọng) với tâm audio thật từng bộ thu (hàng audio thật: bỏ chính câu đó khỏi tâm) — cho biết giọng sinh ra nghiêng về bộ thu nào.

**hong_nhung**: val nguoi_hang_xom 20 câu, tap_1_4 20 câu. Audio mẫu `hong_nhung_v2_000010` thuộc bộ thu **tap_1_4**.

| Nguồn | cùng câu: nguoi_hang_xom | cùng câu: tap_1_4 | gần tâm nguoi_hang_xom | gần tâm tap_1_4 |
|---|---|---|---|---|
| Audio thật (mốc) | — | — | 0.832 | 0.829 |
| Mel thật → HiFi-GAN (mốc vocoder) | 0.981 ± 0.002 | 0.974 ± 0.003 | 0.829 | 0.818 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 0.759 ± 0.023 | 0.684 ± 0.023 | 0.770 | 0.706 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.680 ± 0.025 | 0.712 ± 0.020 | 0.704 | 0.759 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 0.760 ± 0.022 | 0.721 ± 0.031 | 0.759 | 0.761 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.652 ± 0.023 | 0.729 ± 0.019 | 0.671 | 0.784 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 0.747 ± 0.030 | 0.733 ± 0.025 | 0.736 | 0.765 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 0.659 ± 0.024 | 0.733 ± 0.024 | 0.682 | 0.786 |

**manh_tuan**: val chien_tranh 6 câu, dan_huong 34 câu. Audio mẫu `manh_tuan_v2_000010` thuộc bộ thu **chien_tranh**.

| Nguồn | cùng câu: chien_tranh | cùng câu: dan_huong | gần tâm chien_tranh | gần tâm dan_huong |
|---|---|---|---|---|
| Audio thật (mốc) | — | — | 0.740 | 0.865 |
| Mel thật → HiFi-GAN (mốc vocoder) | 0.978 ± 0.003 | 0.973 ± 0.002 | 0.730 | 0.867 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 0.825 ± 0.024 | 0.763 ± 0.017 | 0.782 | 0.806 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.829 ± 0.021 | 0.675 ± 0.019 | 0.840 | 0.711 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 0.770 ± 0.054 | 0.763 ± 0.015 | 0.731 | 0.809 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.828 ± 0.032 | 0.681 ± 0.018 | 0.841 | 0.722 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 0.811 ± 0.027 | 0.785 ± 0.016 | 0.741 | 0.833 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 0.838 ± 0.026 | 0.677 ± 0.020 | 0.847 | 0.727 |

## 2. Lỗi nhận dạng theo âm tiết

Căn văn bản tham chiếu với kết quả PhoWhisper theo âm tiết. **Lỗi mới** = âm tiết audio thật CÙNG câu nhận đúng mà nguồn này nhận sai: bỏ phần do văn bản tham chiếu sai sẵn hoặc ASR yếu với câu đó. Sai thanh = chỉ khác dấu thanh (vd. *mới* → *mơi*, *gặt* → *gạt*); sai âm = khác phụ âm / vần; mất = âm tiết không được nhận ra. Tỉ lệ tính trên số âm tiết tham chiếu.

| Nguồn | âm tiết | lỗi âm tiết % (≈ WER) | lỗi mới % |   sai thanh % |   sai âm % |   mất % | chèn % | phần sai thanh trong lỗi mới |
|---|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 9014 | 6.53 | — | — | — | — | 0.36 | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 9014 | 7.34 | 1.58 | 0.34 | 1.11 | 0.12 | 0.33 | 22 % |
| ct_a_step009999_round_t0.3 (chỉ ID) | 9014 | 7.68 | 4.48 | 0.73 | 3.53 | 0.22 | 0.13 | 16 % |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 9014 | 6.17 | 3.25 | 0.37 | 2.60 | 0.29 | 0.12 | 11 % |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 9014 | 9.01 | 5.59 | 0.72 | 4.40 | 0.47 | 0.28 | 13 % |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 9014 | 7.78 | 4.69 | 0.60 | 3.65 | 0.44 | 0.20 | 13 % |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 9014 | 9.15 | 5.55 | 0.91 | 4.28 | 0.36 | 0.28 | 16 % |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 9014 | 6.87 | 3.83 | 0.47 | 3.13 | 0.23 | 0.18 | 12 % |

### Lỗi mới chỉ sai thanh, theo thanh tham chiếu (% số âm tiết mang thanh đó)

| Nguồn | ngang (n 2641) | huyền (n 1749) | sắc (n 2023) | hỏi (n 811) | ngã (n 401) | nặng (n 1389) | cặp nhầm nhiều nhất |
|---|---|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder) | 0.49 | 0.40 | 0.00 | 0.37 | 0.50 | 0.43 | ngang→huyền 10, huyền→nặng 4, nặng→huyền 3, hỏi→sắc 2 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 0.98 | 1.20 | 0.15 | 0.49 | 2.24 | 0.22 | ngang→huyền 14, huyền→nặng 9, huyền→hỏi 5, ngang→sắc 5 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.27 | 0.86 | 0.10 | 0.37 | 0.25 | 0.36 | huyền→nặng 8, ngang→huyền 5, huyền→ngang 4, nặng→huyền 4 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 0.68 | 0.97 | 0.49 | 1.36 | 1.00 | 0.36 | ngang→huyền 14, huyền→nặng 12, hỏi→huyền 8, sắc→ngang 3 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 0.34 | 0.97 | 0.30 | 1.73 | 0.75 | 0.36 | huyền→nặng 12, ngang→huyền 7, hỏi→huyền 6, nặng→huyền 4 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 0.95 | 0.91 | 0.59 | 1.23 | 1.50 | 0.94 | ngang→huyền 15, huyền→nặng 8, hỏi→huyền 7, nặng→huyền 5 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 0.30 | 0.57 | 0.30 | 0.37 | 1.50 | 0.65 | huyền→nặng 7, nặng→huyền 6, ngang→huyền 6, sắc→ngang 3 |

### Lỗi mới theo giọng (% âm tiết; sai thanh / sai âm / mất)

| Nguồn | anh_khoi | hong_nhung | manh_tuan | news_01 | news_02 |
|---|---|---|---|---|---|
| Mel thật → HiFi-GAN (mốc vocoder) | 2.7 (0.5 / 2.2 / 0.0) | 1.9 (0.4 / 1.5 / 0.0) | 4.0 (1.3 / 2.7 / 0.0) | 0.2 (0.0 / 0.2 / 0.0) | 0.7 (0.0 / 0.2 / 0.4) |
| ct_a_step009999_round_t0.3 (chỉ ID) | 8.6 (1.2 / 7.3 / 0.1) | 3.8 (0.4 / 3.3 / 0.1) | 8.0 (2.9 / 5.1 / 0.0) | 2.5 (0.2 / 1.9 / 0.4) | 2.5 (0.1 / 2.0 / 0.3) |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 6.8 (1.0 / 5.8 / 0.1) | 3.0 (0.4 / 2.6 / 0.0) | 2.0 (0.4 / 1.6 / 0.0) | 2.1 (0.2 / 1.3 / 0.5) | 2.8 (0.0 / 2.2 / 0.6) |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 9.4 (1.4 / 8.0 / 0.0) | 8.3 (1.0 / 7.2 / 0.2) | 8.5 (1.8 / 6.4 / 0.3) | 1.7 (0.0 / 1.3 / 0.3) | 3.5 (0.2 / 2.0 / 1.3) |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 9.1 (1.4 / 7.6 / 0.1) | 7.1 (1.0 / 6.0 / 0.1) | 5.0 (1.0 / 4.0 / 0.0) | 2.2 (0.1 / 1.0 / 1.0) | 2.3 (0.1 / 1.7 / 0.5) |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 7.7 (0.9 / 6.8 / 0.0) | 7.8 (0.9 / 6.7 / 0.2) | 11.3 (3.5 / 7.6 / 0.2) | 2.4 (0.2 / 1.5 / 0.6) | 2.8 (0.3 / 1.9 / 0.5) |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 7.2 (1.0 / 6.2 / 0.0) | 5.4 (1.0 / 4.4 / 0.0) | 3.8 (0.5 / 3.2 / 0.0) | 2.8 (0.0 / 1.9 / 0.8) | 1.5 (0.1 / 1.3 / 0.1) |

## 3. Chỗ ngừng theo vị trí

Ngừng = lặng liên tục ≥ 0.2 s (dưới mức p99 − 25 dB, như do_de_cuong.py) nằm giữa hai âm tiết liền nhau theo căn chỉnh MMS (chỉ ngừng GIỮA câu, không tính đầu và cuối). Ranh giới được gắn theo dấu câu trong văn bản: **,** = phẩy / gạch, **.** = dấu kết câu (. ; : ! ? …), **không dấu**. *Mất* = audio thật ngừng ở ranh giới đó mà nguồn không ngừng; *thêm* = ngược lại.

Kiểm tra cách đếm: audio thật có 4.12 ngừng giữa câu / câu theo cách này, 4.59 theo do_de_cuong.py (đếm cả đầu/cuối câu nếu có).

### (tất cả)

Số ranh giới: phẩy 719, kết câu 56, không dấu 8039.

| Nguồn | có ngừng ở **,** (độ dài TB) | ở **.** | ở không dấu | mất ở **,** | mất ở **.** | mất ở không dấu | ngừng thêm / câu |
|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 87 % (0.60 s) | 96 % (0.77 s) | 2 % (0.28 s) | — | — | — | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 87 % (0.60 s) | 89 % (0.73 s) | 2 % (0.28 s) | 1 % | 7 % | 3 % | 0.04 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 85 % (0.28 s) | 96 % (0.36 s) | 0 % (0.21 s) | 9 % | 4 % | 97 % | 0.23 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 83 % (0.29 s) | 98 % (0.37 s) | 0 % (0.20 s) | 12 % | 2 % | 99 % | 0.23 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 80 % (0.53 s) | 98 % (0.60 s) | 1 % (0.32 s) | 16 % | 2 % | 83 % | 0.61 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 79 % (0.47 s) | 96 % (0.65 s) | 1 % (0.30 s) | 15 % | 4 % | 90 % | 0.45 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 80 % (0.58 s) | 98 % (0.77 s) | 1 % (0.36 s) | 17 % | 2 % | 79 % | 0.69 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 81 % (0.54 s) | 100 % (0.73 s) | 1 % (0.33 s) | 14 % | 0 % | 82 % | 0.52 |

### Audiobook

Số ranh giới: phẩy 481, kết câu 25, không dấu 3760.

| Nguồn | có ngừng ở **,** (độ dài TB) | ở **.** | ở không dấu | mất ở **,** | mất ở **.** | mất ở không dấu | ngừng thêm / câu |
|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 93 % (0.71 s) | 96 % (1.19 s) | 2 % (0.28 s) | — | — | — | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 93 % (0.71 s) | 88 % (1.12 s) | 2 % (0.28 s) | 1 % | 8 % | 3 % | 0.03 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 98 % (0.29 s) | 100 % (0.43 s) | 0 % (0.22 s) | 2 % | 0 % | 95 % | 0.27 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 97 % (0.30 s) | 100 % (0.45 s) | 0 % (0.20 s) | 3 % | 0 % | 100 % | 0.26 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 86 % (0.59 s) | 100 % (0.74 s) | 1 % (0.34 s) | 13 % | 0 % | 85 % | 0.55 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 87 % (0.52 s) | 100 % (0.88 s) | 1 % (0.33 s) | 12 % | 0 % | 97 % | 0.38 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 85 % (0.67 s) | 96 % (1.07 s) | 2 % (0.41 s) | 14 % | 4 % | 78 % | 0.63 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 89 % (0.61 s) | 100 % (1.05 s) | 1 % (0.35 s) | 10 % | 0 % | 83 % | 0.41 |

### News

Số ranh giới: phẩy 238, kết câu 31, không dấu 4279.

| Nguồn | có ngừng ở **,** (độ dài TB) | ở **.** | ở không dấu | mất ở **,** | mất ở **.** | mất ở không dấu | ngừng thêm / câu |
|---|---|---|---|---|---|---|---|
| Audio thật (mốc) | 75 % (0.32 s) | 97 % (0.43 s) | 2 % (0.28 s) | — | — | — | — |
| Mel thật → HiFi-GAN (mốc vocoder) | 74 % (0.33 s) | 90 % (0.43 s) | 2 % (0.29 s) | 1 % | 7 % | 4 % | 0.04 |
| ct_a_step009999_round_t0.3 (chỉ ID) | 59 % (0.24 s) | 94 % (0.29 s) | 0 % (0.20 s) | 28 % | 7 % | 99 % | 0.16 |
| ct_a_step009999_round_t0.3_idaudio (ID + audio mẫu) | 54 % (0.24 s) | 97 % (0.30 s) | 0 % (0.20 s) | 35 % | 3 % | 99 % | 0.17 |
| ct_abc_step009999_round_t0.3 (chỉ ID) | 66 % (0.35 s) | 97 % (0.48 s) | 1 % (0.30 s) | 24 % | 3 % | 82 % | 0.71 |
| ct_abc_step009999_round_t0.3_idaudio (ID + audio mẫu) | 64 % (0.33 s) | 94 % (0.44 s) | 1 % (0.29 s) | 24 % | 7 % | 85 % | 0.56 |
| ct_abc_step019999_round_t0.3 (chỉ ID) | 69 % (0.36 s) | 100 % (0.54 s) | 1 % (0.29 s) | 22 % | 0 % | 80 % | 0.79 |
| ct_abc_step019999_round_t0.3_idaudio (ID + audio mẫu) | 66 % (0.34 s) | 100 % (0.47 s) | 1 % (0.31 s) | 25 % | 0 % | 81 % | 0.69 |


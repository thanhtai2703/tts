# Đo `ct_moi` ở máy nhà: chọn mốc và rào zero-shot

_19/12/2026 14:42 · luật: docs/KE_HOACH_KHOA_LUAN.md mục 4, phần ghi 19/12/2026_

## 1. Chọn mốc (chế độ chọn giọng, val Clean12)

ID + audio mẫu cố định (cột `audio_mau` của `speakers.tsv`), T 0,3, K1, không CFG, HiFi-GAN universal. CER: PhoWhisper-large. SECS cặp: ECAPA giữa câu sinh và câu thật cùng câu. Nhận dạng: tâm gần nhất trong 12 tâm giọng (30 câu train mỗi giọng). Lời của val Clean12 là transcript của PhoWhisper-large, nên CER của audio thật bị kéo thấp: chỉ dùng để so các mốc với nhau.

| Mốc | Câu | CER (%) | SECS cặp | SECS tâm | Nhận dạng (%) | Độ dài sinh/thật | Ngừng sinh/thật | UTMOS | Độ dài đạt | SECS đạt | Chọn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Audio thật | 399 | 0,08 | — | 0,826 | 100,0 | — | — | — | | | |
| 5k | 399 | 0,85 ± 0,17 | 0,678 ± 0,008 | 0,726 | 99,8 | 0,929 ± 0,010 | 0,95 | — | không | không |  |
| 10k | 399 | 1,12 ± 0,22 | 0,701 ± 0,008 | 0,755 | 99,8 | 0,901 ± 0,009 | 0,96 | — | không | không |  |
| 15k | 399 | 0,92 ± 0,18 | 0,709 ± 0,007 | 0,761 | 99,8 | 0,930 ± 0,009 | 0,94 | — | không | có |  |
| 20k | 399 | 0,88 ± 0,17 | 0,715 ± 0,007 | 0,773 | 100,0 | 0,919 ± 0,009 | 0,95 | — | không | có |  |
| 25k | 399 | 1,21 ± 0,23 | 0,713 ± 0,007 | 0,769 | 100,0 | 0,911 ± 0,009 | 0,96 | — | không | có |  |
| 30k | 399 | 0,84 ± 0,16 | 0,716 ± 0,007 | 0,774 | 100,0 | 0,962 ± 0,010 | 0,95 | — | có | có | **chọn** |
| 35k | 399 | 0,84 ± 0,17 | 0,707 ± 0,007 | 0,767 | 100,0 | 0,972 ± 0,009 | 0,97 | — | có | có |  |

**Mốc chọn: 30k** (`ct_moi_step029999_round_t0.3_k1_idaudio`).

### Theo giọng, mốc 30k

| ID | Giọng | Phong cách | Câu | CER (%) | CER thật (%) | SECS cặp | Nhận dạng (%) | Độ dài sinh/thật | Nhầm nhiều nhất sang |
|---|---|---|---|---|---|---|---|---|---|
| 50 | chi_nguyen | podcast | 35 | 0,54 | 0,07 | 0,738 | 100,0 | 0,917 | — |
| 51 | hieu_nguyen | podcast | 27 | 0,54 | 0,27 | 0,763 | 100,0 | 0,987 | — |
| 52 | phi_tung | xianxia | 38 | 0,69 | 0,06 | 0,622 | 100,0 | 0,954 | — |
| 53 | tuan_anh | xianxia | 39 | 2,08 | 0,10 | 0,732 | 100,0 | 1,000 | — |
| 54 | nguyen_huy | horror | 33 | 1,37 | 0,02 | 0,718 | 100,0 | 0,913 | — |
| 55 | dinh_soan | horror | 40 | 1,63 | 0,06 | 0,774 | 100,0 | 0,856 | — |
| 56 | thanh_mai | social_fiction | 30 | 0,58 | 0,09 | 0,743 | 100,0 | 1,040 | — |
| 57 | tam_an | social_fiction | 36 | 0,30 | 0,00 | 0,770 | 100,0 | 1,032 | — |
| 58 | minh_niem | meditation | 30 | 0,38 | 0,00 | 0,663 | 100,0 | 0,918 | — |
| 59 | thanh_nam | meditation | 40 | 0,24 | 0,00 | 0,693 | 100,0 | 0,991 | — |
| 60 | co_ba_binh_duong | cooking | 27 | 0,46 | 0,00 | 0,705 | 100,0 | 1,023 | — |
| 61 | vanh_khuyen_le | cooking | 24 | 0,97 | 0,46 | 0,659 | 100,0 | 0,930 | — |

## 2. Rào zero-shot (val_zs, cách sinh zero-shot của web)

| Mô hình | Câu | CER (%) | SECS ECAPA với audio mẫu |
|---|---|---|---|
| ct_abc 20k (web hiện tại) | 141 | 1,25 | 0,620 |
| ct_moi 30k | 141 | 0,99 | 0,642 |

| Hiệu theo cặp câu (ct_moi − ct_abc) | Trung bình | Khoảng tin cậy 95 % | Ngưỡng | Đạt |
|---|---|---|---|---|
| CER (điểm %) | -0,25 | -0,55 … 0,03 | ≤ +0,50 | có |
| SECS ECAPA | 0,023 | 0,016 … 0,029 | ≥ −0,010 | có |

Cặp câu: 141. Thư mục: `ct_abc_step019999_round_t1_cfg2-mu_tb_k1_sc_kr0.02`, `ct_moi_step029999_round_t1_cfg2-mu_tb_k1_sc_kr0.02`.

**Rào zero-shot: ĐẠT theo số đo.** Bước tiếp: nghe mù A/B 10 cặp zero-shot (2 cặp mỗi người). Không thua nhiều hơn thắng thì `ct_moi` phục vụ cả hai chế độ.

## 3. Sau bảng này

- Nghe 12 giọng trên mốc 30k, chọn audio mẫu chính thức cho từng giọng.
- Phần 2 (vocoder): mel GTA sinh từ `ct_moi_step=029999.ckpt`.

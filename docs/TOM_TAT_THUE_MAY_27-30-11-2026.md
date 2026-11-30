# Tóm tắt lần thuê máy 27–30/11/2026 (giai đoạn C)

Máy: RTX 3090 24 GB, 28 vCPU. Luật quyết định viết trước khi đo: `docs/KE_HOACH_KHOA_LUAN.md` mục 3.7. Lệnh đã chạy:
`matcha_prep/THUE_MAY.md` mục 14.

## Mục tiêu

1. Train tiếp mô hình nền từ 200k lên 400k bước để zero-shot giống giọng hơn (luật Z1-3b đạt ở máy nhà), có luật dừng sớm
   Z1-3c ở 300k.
2. Train v2 (P3: thêm đoạn ngắn 1–5 s, tách ID theo bộ thu) và 2b (điều khiển cao độ, năng lượng theo âm tiết) để cải
   thiện giọng đích.
3. Train `ct_doi_chung` 10 000 bước làm đối chứng cho RQ1.
4. Lưu wav `train_thu` của PhoAudiobook về máy nhà.

## Đã chạy

| Việc | Kết quả |
|---|---|
| Mô hình nền 200k → 400k | Xong, 1,40–1,49 bước/s (kế hoạch 1,83) |
| `pho_nen_c_moi`, `ct_abc_moi` | Bỏ theo luật Z1-3c: bản đầu dừng ở khoảng 25 000/50 000 bước, bản sau không chạy |
| v2, 2b | Mỗi bản 20 000 bước, khởi tạo từ `ct_abc_step=019999`, đo ở 4 mốc |
| `ct_doi_chung` | 10 000 bước, khởi tạo từ nền 199 999 như `ct_a` và `ct_abc`; chưa đo |
| `train_thu` | 27 190 wav, 86,8 giờ, khoảng 14 GB, đã ở máy nhà |

## Kết quả

**Zero-shot theo số bước của mô hình nền** (25 câu val_zs, 5 người chưa gặp, đo trên GPU máy nhà):

| Bước | 100k | 200k | 300k | 400k |
|---|---|---|---|---|
| SECS cặp | 0,638 | 0,676 | 0,682 | 0,698 |
| % giống | 54 | 59 | 63 | 65 |

- Luật Z1-3c (290k–300k so với 190k–200k): +0,005 ± 0,010, dưới ngưỡng +0,013, nên **Dừng**.
- 390k–400k so với 190k–200k: +0,016 ± 0,010, khoảng một phần ba mức dự kiến. Train thêm gần như không còn tác dụng.
  Chỗ nghẽn nhiều khả năng là số người nói (710).

**v2 và 2b so với v1** (168 câu val 200, bỏ câu có từ nước ngoài). Mức v1: lỗi mới 2,96 điểm, độ dài 0,959, SECS khác
câu 0,771.

| Mốc | v2: hiệu lỗi mới | v2: độ dài | v2: hiệu SECS khác câu | 2b: hiệu lỗi mới | 2b: khớp điều khiển |
|---|---|---|---|---|---|
| 5k | +0,50 | 0,915 | −0,019 | +0,88 | 3,1 % |
| 10k | +0,39 | 0,923 | −0,012 | +0,31 | 3,1 % |
| 15k | +0,43 | 0,930 | −0,016 | +0,63 | 6,2 % |
| 20k | +0,96 | 0,901 | −0,018 | +0,23 | 4,9 % |

- **P3 (v2) không đạt.** Không mốc nào có độ dài trong 0,95–1,05, và SECS khác câu giảm quá 0,01 ở mọi mốc. Trên 200 câu,
  v2 đọc nhanh hơn (4,26–4,40 so với 4,14 âm tiết/s) và tỉ lệ đúng phong cách giảm (81,5–88,5 % so với 93,5 %).
  Zero-shot không bị kém đi (qua luật 6).
- **2b không đạt.** Không mốc nào qua rào, vì cùng lỗi độ dài và SECS như v2. Khớp điều khiển chỉ 3–6 % số từ (cần 80 %),
  tỉ lệ trung vị 0,04–0,08: mô hình gần như bỏ qua nhãn.
- Nguyên nhân có thể, chưa kiểm: đoạn ngắn có lặng đầu, lặng cuối bị giới hạn; vocoder `g_00050000` học trên mel của
  `ct_abc` nên có thể lệch với mel của v2.

## Quyết định

- Web giữ nguyên: `ct_abc` + K1 + thẻ 2a + HiFi-GAN `g_00050000`; zero-shot như cũ.
- Bỏ các việc chỉ cần khi P3 hoặc 2b đạt: tinh chỉnh vocoder cho v2, A/B 20 cặp, chọn ID 7/8, nghe đoán 2b.
- Báo cáo đưa vào: kết quả âm tính của P3 và 2b, và đường học zero-shot 100k–400k.

## Lỗi quy trình

- Z1-3c bị bỏ sót ở 300k, đến khi mô hình nền đã tới 400k mới đo. Việc này tốn thêm khoảng 21 giờ GPU (100k bước nền và 25k
  bước `pho_nen_c_moi`), bù lại có mô hình nền 400k và đường học tới 400k. Lần sau nên để script tự đo khi tới mốc cần kiểm.
- Máy train chậm hơn kế hoạch khoảng 20 %, có thể do nạp dữ liệu chậm, nên chuỗi chạy lâu hơn dự tính.

## File ở máy nhà

| Nội dung | Ở đâu |
|---|---|
| Mô hình nền 399 999 và 6 mốc 290k–300k, 390k–400k | `runs/matcha_pho_nen_tiep/checkpoints/` |
| v2, 2b: 4 mốc và `last.ckpt` | `runs/matcha_p3_v2/`, `runs/matcha_p3_2b/` |
| `ct_doi_chung` mốc 9 999 | `runs/matcha_ct_doi_chung/checkpoints/` |
| Số đo P3, 2b (val 200, val ngắn, val_zs) | `do_de_cuong/giai_doan_c/`; báo cáo luật ở `_giai_doan_c/bao_cao_giai_doan_c.md` |
| Số đo Z1-3c | `do_zs_xu_huong_gpu/bao_cao_xu_huong.md` |
| wav `train_thu` | `data/matcha/pho_nen/wavs/` |

## Việc tiếp theo

1. Đo bậc thang RQ1 ở mốc 9 999 (`ct_doi_chung` → `ct_a` → `ct_abc`) ở máy nhà.
2. Zero-shot: đề xuất học giọng mới từ vài phút audio (hướng chính) và thử đổi âm sắc sau Matcha (thử nhanh), có luật đặt
   trước. Đang chờ nhóm quyết.
3. Phân tích vì sao v2 trượt, trên số đo đã kéo về (chỉ cần CPU), để đưa vào báo cáo.

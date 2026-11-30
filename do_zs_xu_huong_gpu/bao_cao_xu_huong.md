# Zero-shot: mô hình nền qua các mốc (luật Z1-3b)

- Ngày 2026-11-29 16:56; luật Z1-3b trong docs/KE_HOACH_KHOA_LUAN.md mục 3.7 (Z1), viết trước khi đo.
- 25 câu val_zs của 5 người chưa gặp, 27 mốc; cùng cách sinh với dòng "Mô hình nền" của bao_cao_tang1.md (ID rỗng, T 0,3, K1, seed theo câu, universal + khử rè 0,02).
- Mức tăng mỗi lần gấp đôi số bước = hệ số góc của số đo theo log2(bước): 100k → 200k là một lần gấp đôi, 200k → 400k là lần kế tiếp. ± là khoảng tin cậy 95 %, lấy rộng hơn trong hai cách: theo câu và theo mốc.
- % giống chỉ trên 20 câu có người lạ cùng giới làm sàn (như bao_cao_tang1.md).

## 1. Từng mốc

| Bước | SECS cặp | % giống |
|---|---|---|
| 100k | 0,638 ± 0,041 | 54 |
| 105k | 0,616 ± 0,039 | 50 |
| 110k | 0,639 ± 0,046 | 56 |
| 115k | 0,636 ± 0,042 | 56 |
| 120k | 0,642 ± 0,044 | 56 |
| 125k | 0,629 ± 0,043 | 51 |
| 130k | 0,636 ± 0,037 | 53 |
| 135k | 0,650 ± 0,044 | 57 |
| 140k | 0,653 ± 0,047 | 57 |
| 145k | 0,648 ± 0,037 | 57 |
| 150k | 0,649 ± 0,040 | 57 |
| 155k | 0,653 ± 0,038 | 55 |
| 160k | 0,640 ± 0,047 | 57 |
| 165k | 0,660 ± 0,041 | 57 |
| 170k | 0,671 ± 0,040 | 59 |
| 175k | 0,653 ± 0,036 | 58 |
| 180k | 0,654 ± 0,040 | 56 |
| 185k | 0,666 ± 0,039 | 59 |
| 190k | 0,672 ± 0,037 | 60 |
| 195k | 0,675 ± 0,046 | 59 |
| 200k | 0,676 ± 0,038 | 59 |
| 290k | 0,684 ± 0,040 | 62 |
| 295k | 0,671 ± 0,041 | 60 |
| 300k | 0,682 ± 0,043 | 63 |
| 390k | 0,690 ± 0,036 | 65 |
| 395k | 0,684 ± 0,039 | 62 |
| 400k | 0,698 ± 0,038 | 65 |

## 2. Mức tăng mỗi lần gấp đôi số bước

| Số đo | Hệ số góc | CI theo câu | CI theo mốc | Đường khớp ở mốc cuối | Dự kiến ở gấp đôi mốc cuối |
|---|---|---|---|---|---|
| SECS cặp | +0,045 | ± 0,018 | ± 0,012 | 0,670 | 0,715 |
| % giống | +6,5 | ± 3,4 | ± 2,7 | 59,2 | 65,7 |

Dự kiến ở gấp đôi mốc cuối giả sử mỗi lần gấp đôi vẫn tăng như đoạn đã đo; nếu đường đang chậm lại thì số thật thấp hơn.

Theo người (hệ số góc SECS cặp): 50_Nghệ_Sĩ-45-Thanh Hang +0,027, Mai_Phương +0,104, Nhật_Ngữ_Minh_Việt +0,001, Sài_Gòn_Voice +0,069, William_Whitehead +0,023 → 5/5 người tăng.

## 3. Kết luận theo luật Z1-3b

- Ngưỡng: hệ số góc SECS cặp ≥ +0,03 mỗi lần gấp đôi (cận dưới > 0) và ít nhất 4/5 người tăng.
- **Đạt** → đề xuất train tiếp mô hình nền tới 400k (khoảng 30 giờ trên RTX 3090; v2 và 2b khởi tạo lại từ bản mới); nhóm quyết.

## 5. Dừng sớm ở 300k: luật Z1-3c

- Trung bình 3 mốc 290k, 295k, 300k trừ trung bình 3 mốc 190k, 195k, 200k, theo cặp câu: SECS cặp +0,005 ± 0,010, % giống +2,1 ± 2,0. Dự kiến theo hệ số góc ở mục 2: +0,027.
- Ngưỡng: SECS cặp tăng ≥ +0,013 (một nửa mức dự kiến +0,027 lúc viết luật).
- **Dừng** → tắt chuỗi train trên máy thuê; v2, 2b khởi tạo từ ct_abc cũ như kế hoạch ban đầu (THUE_MAY mục 14, nhánh dừng sớm).

## 6. Mô hình nền 400k so với 200k (đo thêm, không phải luật)

- Trung bình 3 mốc 390k, 395k, 400k trừ trung bình 3 mốc 190k, 195k, 200k, theo cặp câu: SECS cặp +0,016 ± 0,010, % giống +4,6 ± 2,3. Dự kiến theo hệ số góc ở mục 2: +0,046.
- Mốc 399 999 là mô hình nền của pho_nen_c_moi, ct_abc_moi, v2 và 2b.

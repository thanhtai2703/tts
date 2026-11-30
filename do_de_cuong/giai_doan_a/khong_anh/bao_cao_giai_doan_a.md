# Giai đoạn A: kết quả đo và trang nghe

_Sinh bởi `matcha_prep/giai_doan_a.py phan-tich`. Luật ở docs/KE_HOACH_KHOA_LUAN.md mục 3.7 và đầu script._

Val 168 câu (ID + audio mẫu, T 0,3, 10 bước, seed theo câu, HiFi-GAN tinh chỉnh `g_00050000`); val ngắn 95 đoạn. Hiệu = cấu hình − K0, ghép cặp theo câu, [khoảng tin cậy 95 %].

Đã bỏ câu có từ nước ngoài (`cau_tieng_anh.tsv`; sửa 25/11/2026 sau lần đo đầu, mục 3.7): val 200 bỏ 32/200 câu, val ngắn 5/100 đoạn, 2a 4/30 câu. Trang nghe thay các câu đó bằng câu khác cùng giọng.

## P1. Cách lấy độ dài: luật 1 (rào)

| Cấu hình | lỗi mới (điểm) | độ dài TB | phong cách (điểm) | ngừng thêm/câu | ngừng ở phẩy (điểm) | rào |
|---|---|---|---|---|---|---|
| K0 (một mẫu, như cũ) | 5.76 (mức) | 0.959 | 82.7 (mức) | 0.46 (mức) | 80.9 (mức) | mốc |
| K1 (trung bình 16 mẫu) | -2.52 [-3.21; -1.83] | 0.961 | +8.3 [+3.8; +12.8] | -0.11 [-0.19; -0.02] | +13.8 [+10.2; +17.3] | **qua** |
| K2 (một mẫu, chặn ngừng) | +0.19 [-0.34; +0.71] | 0.962 | -0.6 [-1.8; +0.6] | -0.02 [-0.07; +0.03] | +9.1 [+6.1; +12.1] | **qua** |

Thứ tự nghe A/B (luật 2): K1 (trung bình 16 mẫu), K2 (một mẫu, chặn ngừng).

## P1. Đệm câu ngắn (val ngắn), theo từng cách lấy độ dài

| Cách lấy độ dài | lỗi mới: có đệm − không đệm | |tốc độ/thật − 1|: có − không đệm | tốc độ sinh/thật khi không đệm | số đo (luật 4) |
|---|---|---|---|---|
| K0 (một mẫu, như cũ) | -0.92 [-3.64; +1.81] | -0.012 | 0.96 | không đạt |
| K1 (trung bình 16 mẫu) | -1.49 [-3.21; +0.23] | -0.016 | 0.95 | không đạt |
| K2 (một mẫu, chặn ngừng) | +0.36 [-1.86; +2.58] | -0.010 | 0.96 | không đạt |

## 2a. Thẻ điều khiển nhịp: lỗi mới, có thẻ so với không thẻ (cùng câu, cùng seed)

| Cách lấy độ dài | lỗi mới: có thẻ − không thẻ | số câu | số đo (luật 2a) |
|---|---|---|---|
| K0 (một mẫu, như cũ) | +2.52 [+0.59; +4.45] | 26 | không đạt |
| K1 (trung bình 16 mẫu) | -0.37 [-1.52; +0.78] | 26 | **đạt** |
| K2 (một mẫu, chặn ngừng) | +1.41 [-0.18; +3.01] | 26 | không đạt |

## P1. hong_nhung (40 câu val): audio mẫu và tốc độ

Chỉ để tham khảo, luật 5 quyết bằng nghe A/B. Tốc độ đọc thật của hong_nhung: 3.46 âm tiết/s.

| Cách lấy độ dài | audio mẫu | tốc độ | âm tiết/s | độ dài sinh/thật | lỗi mới % | ngừng thêm/câu |
|---|---|---|---|---|---|---|
| K0 (một mẫu, như cũ) | 000010 | 1,0 | 3.81 | 0.92 | 7.28 | 0.42 |
| K0 (một mẫu, như cũ) | 000010 | 0,9 | 3.44 | 1.01 | 7.58 | 0.42 |
| K0 (một mẫu, như cũ) | 001414 | 1,0 | 3.41 | 1.02 | 8.87 | 0.70 |
| K0 (một mẫu, như cũ) | 001414 | 0,9 | 3.08 | 1.13 | 8.51 | 0.80 |
| K1 (trung bình 16 mẫu) | 000010 | 1,0 | 3.78 | 0.92 | 3.26 | 0.53 |
| K1 (trung bình 16 mẫu) | 000010 | 0,9 | 3.42 | 1.02 | 3.25 | 0.53 |
| K1 (trung bình 16 mẫu) | 001414 | 1,0 | 3.39 | 1.02 | 4.34 | 0.57 |
| K1 (trung bình 16 mẫu) | 001414 | 0,9 | 3.06 | 1.13 | 3.89 | 0.62 |
| K2 (một mẫu, chặn ngừng) | 000010 | 1,0 | 3.82 | 0.91 | 7.96 | 0.45 |
| K2 (một mẫu, chặn ngừng) | 000010 | 0,9 | 3.47 | 1.00 | 6.71 | 0.42 |
| K2 (một mẫu, chặn ngừng) | 001414 | 1,0 | 3.39 | 1.03 | 8.26 | 0.62 |
| K2 (một mẫu, chặn ngừng) | 001414 | 0,9 | 3.08 | 1.13 | 7.52 | 0.75 |

## Đối chiếu: tính cả câu có từ nước ngoài (như lần đo đầu)

Chỉ để đối chiếu và ghi vào báo cáo; luật dùng các bảng trên. Số ở đây phải khớp báo cáo lần đo đầu.

| Cách lấy độ dài | P1: lỗi mới (200 câu) | P1: ngừng ở phẩy (điểm) | P1: rào | đệm: lỗi mới (100 đoạn) | 2a: lỗi mới (30 câu) |
|---|---|---|---|---|---|
| K0 (một mẫu, như cũ) | mốc | mốc | mốc | -1.20 [-3.87; +1.47] | +1.87 [+0.07; +3.67] |
| K1 (trung bình 16 mẫu) | -2.18 [-2.83; -1.54] | +13.4 [+10.1; +16.8] | qua | -1.33 [-2.98; +0.32] | -0.44 [-1.46; +0.58] |
| K2 (một mẫu, chặn ngừng) | +0.06 [-0.41; +0.53] | +9.0 [+6.0; +12.1] | qua | +0.68 [-1.53; +2.88] | +1.05 [-0.38; +2.49] |

## Trang nghe

Mở `nghe/index.html` (tải cả thư mục `nghe` về máy). Sau khi nghe, chạy `giai_doan_a.py quyet` với thư mục chứa các file `ket_qua_*.csv`.

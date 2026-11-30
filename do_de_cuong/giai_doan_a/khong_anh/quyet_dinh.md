# Giai đoạn A: quyết định theo luật

_tom_tat: `do_de_cuong\giai_doan_a\khong_anh\tom_tat.json`; CSV: `do_de_cuong\giai_doan_a\ket_qua_colab`._

Bỏ câu có từ nước ngoài (`cau_tieng_anh.tsv`, 37 câu/đoạn; sửa 25/11/2026, mục 3.7) khi đếm cặp nghe. Số đo của tom_tat đã bỏ: val 200 32 câu, val ngắn 5 đoạn, 2a 4 câu.

- P1, K1 (trung bình 16 mẫu) so với K0: thắng 9, thua 2, hòa 2 (bỏ 2 cặp có từ nước ngoài, còn 13); dấu bản mới {'rè': 1}, K0 {'rè': 1} -> **ÁP DỤNG**
- Cách lấy độ dài cho web: **K1 (trung bình 16 mẫu)**; P4 không cần
- Đệm câu ngắn: số đo không đạt -> **không bật** (không cần nghe trang đệm)
- 2a: số đo đạt; 10/10 mẫu tự nhiên hoặc chấp nhận được, cần 7 -> **BẬT thẻ**

**Còn thiếu:** ket_qua_hn_am_k1.csv (nghe các trang tương ứng trong nghe/index.html rồi chạy lại).

```json
{
 "cach_do_dai": "k1",
 "p4": false,
 "dem": false,
 "hn_audio_mau": "000010",
 "hn_toc_do": 1.0,
 "the_2a": true
}
```

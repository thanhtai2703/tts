# Zero-shot tầng 1: đo ở máy nhà

- Ngày 2026-11-26 22:43; luật Z1 trong docs/KE_HOACH_KHOA_LUAN.md mục 3.7, viết trước khi đo.
- 25 câu val_zs của 5 người chưa gặp; ± là khoảng tin cậy 95 % (t, theo câu).
- SECS cặp = cos ECAPA giữa câu sinh và câu thật cùng câu của đúng người. % giống = (SECS cặp − sàn) / (trần − sàn): 0 là như một người lạ cùng giới, 100 là như chính người đó đọc câu khác.
- Trần trung bình 0,858, sàn trung bình 0,361; CER audio thật 1,0 ± 0,8 %.
- Giới theo trung vị F0: 50_Nghệ_Sĩ-45-Thanh Hang 192 Hz (nữ), Mai_Phương 118 Hz (nam), Nhật_Ngữ_Minh_Việt 199 Hz (nữ), Sài_Gòn_Voice 210 Hz (nữ), William_Whitehead 272 Hz (nữ), rieng:zeroshot_nam 134 Hz (nam), rieng:zeroshot_nu 226 Hz (nữ).

- Mai_Phương: không có người lạ cùng giới trong val_zs nên không tính % giống và chỉ số audio mẫu (sàn khác giới làm số cao giả); SECS cặp và các luật theo cặp câu vẫn tính đủ.

## 1. Từng cách sinh trên val_zs

| Cách sinh | n | SECS cặp | % giống | CER % | SECS với audio mẫu | Chỉ số audio mẫu |
|---|---|---|---|---|---|---|
| Web hiện tại (T 0,3, audio mẫu 3 s, universal + khử rè 0,02) | 25 | 0,668 ± 0,039 | 58 ± 8 | 1,1 ± 0,6 | 0,629 ± 0,037 | 72 ± 14 |
| T 0,667 | 25 | 0,685 ± 0,035 | 62 ± 7 | 1,5 ± 0,5 | 0,641 ± 0,033 | 77 ± 14 |
| CFG 2 | 25 | 0,692 ± 0,041 | 62 ± 8 | 2,2 ± 1,0 | 0,650 ± 0,034 | 76 ± 13 |
| Audio mẫu 6 s | 25 | 0,664 ± 0,044 | 56 ± 9 | 1,5 ± 1,0 | 0,665 ± 0,041 | 68 ± 11 |
| Vocoder ft050k | 25 | 0,643 ± 0,038 | 53 ± 7 | 3,6 ± 3,9 | 0,591 ± 0,031 | 61 ± 10 |
| Mô hình nền 100k bước | 25 | 0,643 ± 0,038 | 56 ± 7 | — | 0,610 ± 0,037 | 71 ± 13 |
| Mô hình nền 150k bước | 25 | 0,645 ± 0,043 | 56 ± 9 | — | 0,616 ± 0,036 | 71 ± 12 |
| Mô hình nền 200k bước | 25 | 0,680 ± 0,038 | 60 ± 8 | — | 0,632 ± 0,036 | 71 ± 11 |

Chỉ số audio mẫu = (cos(câu sinh, audio mẫu) − sàn) / (trần − sàn), trần và sàn đo trên chính đoạn audio mẫu đó. Câu sinh bám sát đúng đoạn nó đã nhận nên chỉ số này cao hơn % giống: chỉ dùng để đặt audio của bạn cạnh val_zs (mục 4), không đọc như % giống. Dòng "Audio mẫu 6 s" đo với chính đoạn 6 s nên không so được ở cột này; so bằng SECS cặp.

## 2. So với cách web (theo cặp câu): luật Z1-1, Z1-2

| Cách sinh | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Ngưỡng | Kết quả |
|---|---|---|---|---|---|
| T 0,667 | +0,017 ± 0,013 | +4 ± 3 | +0,4 ± 0,3 | Δ SECS ≥ +0,02, cận dưới > 0, Δ CER ≤ +1,0 | không đạt |
| CFG 2 | +0,025 ± 0,015 | +4 ± 3 | +1,1 ± 0,9 | Δ SECS ≥ +0,02, cận dưới > 0, Δ CER ≤ +1,0 | không đạt |
| Audio mẫu 6 s | -0,004 ± 0,014 | -2 ± 3 | +0,3 ± 0,9 | Δ SECS ≥ +0,02, cận dưới > 0, Δ CER ≤ +1,0 | không đạt |
| Vocoder ft050k | -0,025 ± 0,016 | -5 ± 4 | +2,4 ± 3,9 | Δ SECS ≥ +0,02, cận dưới > 0, Δ CER ≤ +1,0 | không đạt |

## 3. Mô hình nền qua các mốc: luật Z1-3

| So sánh | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Ngưỡng | Kết quả |
|---|---|---|---|---|---|
| Nền 150k − 100k | +0,002 ± 0,019 | -0 ± 6 | — | chỉ để xem | — |
| Nền 200k − 150k | +0,035 ± 0,018 | +4 ± 3 | — | Δ SECS ≥ +0,01, cận dưới > 0 | **đạt** |
| ct_abc (web) − nền 200k | -0,012 ± 0,017 | -2 ± 5 | — | chỉ để xem | — |

## 4. Audio của bạn: luật Z1-4

Không có câu thật thứ hai của người trong file, nên chỉ đo được bằng chỉ số audio mẫu; trần lấy trung bình val_zs cùng cách sinh (ước lượng), sàn là câu thật của người val_zs cùng giới.

| Cách sinh | File | Giới | SECS với audio mẫu | Chỉ số audio mẫu | val_zs cùng cách | CER % |
|---|---|---|---|---|---|---|
| Web hiện tại (T 0,3, audio mẫu 3 s, universal + khử rè 0,02) | zeroshot_nam | nam | 0,627 ± 0,057 | 55 ± 23 | 72 ± 14 | — |
| Web hiện tại (T 0,3, audio mẫu 3 s, universal + khử rè 0,02) | zeroshot_nu | nữ | 0,601 ± 0,041 | 68 ± 9 | 72 ± 14 | — |
| T 0,667 | zeroshot_nam | nam | 0,620 ± 0,055 | 52 ± 22 | 77 ± 14 | — |
| T 0,667 | zeroshot_nu | nữ | 0,610 ± 0,049 | 70 ± 11 | 77 ± 14 | — |
| CFG 2 | zeroshot_nam | nam | 0,581 ± 0,065 | 36 ± 26 | 76 ± 13 | — |
| CFG 2 | zeroshot_nu | nữ | 0,626 ± 0,034 | 74 ± 8 | 76 ± 13 | — |
| Audio mẫu 6 s | zeroshot_nam | nam | 0,640 ± 0,044 | 56 ± 12 | 68 ± 11 | — |
| Audio mẫu 6 s | zeroshot_nu | nữ | 0,624 ± 0,043 | 61 ± 9 | 68 ± 11 | — |
| Vocoder ft050k | zeroshot_nam | nam | 0,615 ± 0,044 | 50 ± 18 | 61 ± 10 | — |
| Vocoder ft050k | zeroshot_nu | nữ | 0,586 ± 0,027 | 65 ± 6 | 61 ± 10 | — |
| Mô hình nền 100k bước | zeroshot_nam | nam | 0,560 ± 0,028 | 28 ± 11 | 71 ± 13 | — |
| Mô hình nền 100k bước | zeroshot_nu | nữ | 0,564 ± 0,047 | 60 ± 11 | 71 ± 13 | — |
| Mô hình nền 150k bước | zeroshot_nam | nam | 0,606 ± 0,045 | 46 ± 18 | 71 ± 12 | — |
| Mô hình nền 150k bước | zeroshot_nu | nữ | 0,607 ± 0,025 | 69 ± 6 | 71 ± 12 | — |
| Mô hình nền 200k bước | zeroshot_nam | nam | 0,567 ± 0,040 | 30 ± 16 | 71 ± 11 | — |
| Mô hình nền 200k bước | zeroshot_nu | nữ | 0,597 ± 0,065 | 67 ± 15 | 71 ± 11 | — |

## 5. Kết luận theo luật

- Hiệu chỉnh tai: cách web đạt 58 % giống trên val_zs (cảm nhận của Tài trên audio riêng: 30–40 %).
- Z1-1, T 0,667: không đạt → không làm.
- Z1-1, CFG 2: không đạt → không làm.
- Z1-1, Audio mẫu 6 s: không đạt → không làm.
- Z1-2, Vocoder ft050k: không đạt → không làm.
- Z1-3, train thêm: **còn tăng** → đề xuất train tiếp, nhóm quyết riêng (20–30 giờ, v2 và 2b khởi tạo lại).
- Z1-4, zeroshot_nam: chỉ số audio mẫu 55, val_zs 72 → **thấp hơn rõ**: lệch miền thu âm là một nguyên nhân; ghi hướng dẫn thu audio mẫu.
- Z1-4, zeroshot_nu: chỉ số audio mẫu 68, val_zs 72 → không thấp hơn rõ: file này khó ngang người lạ trong val_zs.

Nghe: mở nghe.html trong cùng thư mục.

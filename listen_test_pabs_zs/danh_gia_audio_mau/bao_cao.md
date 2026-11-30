# Cổng 1: chế độ audio mẫu — listen_test_pabs_zs

- Ngày: 2026-11-10 03:00 · thiết bị: NVIDIA GeForce RTX 3090
- 262 câu của 20 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-large` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật |
|---|---|---|---|---|---|---|---|---|---|---|
| pho_nen_step199999_round_t0.3 | 262 | 0.932 ± 0.004 | 0.713 ± 0.019 | 0.219 ± 0.020 | có | 0.932 ± 0.004 | 0.956 ± 0.003 | 0.9 ± 0.2 | 1.0 ± 0.2 | 0.5 ± 0.2 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.950 ± 0.003 (trần thực tế của SECS đúng người).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

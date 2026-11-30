# Cổng 1: chế độ audio mẫu — listen_nen_zs

- Ngày: 2026-11-11 15:24 · thiết bị: NVIDIA GeForce RTX 3090
- 141 câu của 5 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-large` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật |
|---|---|---|---|---|---|---|---|---|---|---|
| pho_nen_c_step049999_round_t0.3 | 141 | 0.945 ± 0.004 | 0.748 ± 0.027 | 0.197 ± 0.027 | có | 0.941 ± 0.004 | 0.965 ± 0.003 | 2.2 ± 0.4 | 2.5 ± 0.5 | 0.6 ± 0.3 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.953 ± 0.004 (trần thực tế của SECS đúng người).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

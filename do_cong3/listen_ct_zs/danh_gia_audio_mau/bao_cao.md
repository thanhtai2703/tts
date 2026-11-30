# Cổng 1: chế độ audio mẫu — listen_ct_zs

- Ngày: 2026-11-11 15:04 · thiết bị: NVIDIA GeForce RTX 3090
- 141 câu của 5 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-large` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật |
|---|---|---|---|---|---|---|---|---|---|---|
| ct_abc_step009999_round_t0.3 | 141 | 0.945 ± 0.004 | 0.757 ± 0.026 | 0.188 ± 0.026 | có | 0.942 ± 0.004 | 0.965 ± 0.003 | 2.2 ± 0.4 | 2.6 ± 0.5 | 0.6 ± 0.3 |
| ct_abc_step019999_round_t0.3 | 141 | 0.945 ± 0.004 | 0.754 ± 0.025 | 0.190 ± 0.025 | có | 0.942 ± 0.004 | 0.964 ± 0.003 | 2.3 ± 0.4 | 2.9 ± 0.6 | 0.6 ± 0.3 |
| ct_abc_step019999_round_t0.3_cfg3-giong | 141 | 0.938 ± 0.005 | 0.738 ± 0.026 | 0.200 ± 0.026 | có | 0.934 ± 0.005 | 0.957 ± 0.004 | 6.6 ± 1.1 | 6.6 ± 1.1 | 0.6 ± 0.3 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.953 ± 0.002 (trần thực tế của SECS đúng người).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

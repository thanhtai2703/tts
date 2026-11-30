# Cổng 1: chế độ audio mẫu — val_zs

- Ngày: 2026-11-30 02:21 · thiết bị: NVIDIA GeForce RTX 3090
- 141 câu của 5 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-medium` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật | SECS ECAPA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p3_2b_step004999_round_t0.3_k1_sc_kr0.02 | 141 | 0.937 ± 0.004 | 0.765 ± 0.027 | 0.172 ± 0.026 | có | 0.932 ± 0.005 | 0.956 ± 0.003 | 2.0 ± 1.0 | 2.0 ± 0.5 | 1.2 ± 0.3 | 0.609 ± 0.014 |
| p3_2b_step009999_round_t0.3_k1_sc_kr0.02 | 141 | 0.938 ± 0.004 | 0.767 ± 0.026 | 0.171 ± 0.025 | có | 0.933 ± 0.005 | 0.955 ± 0.003 | 1.7 ± 0.5 | 1.9 ± 0.5 | 1.2 ± 0.3 | 0.620 ± 0.016 |
| p3_2b_step014999_round_t0.3_k1_sc_kr0.02 | 141 | 0.936 ± 0.005 | 0.769 ± 0.026 | 0.167 ± 0.025 | có | 0.933 ± 0.004 | 0.955 ± 0.003 | 1.6 ± 0.5 | 1.6 ± 0.4 | 1.2 ± 0.3 | 0.617 ± 0.015 |
| p3_2b_step019999_round_t0.3_k1_sc_kr0.02 | 141 | 0.938 ± 0.004 | 0.765 ± 0.026 | 0.173 ± 0.026 | có | 0.935 ± 0.005 | 0.958 ± 0.003 | 1.4 ± 0.3 | 1.9 ± 0.4 | 1.2 ± 0.3 | 0.620 ± 0.015 |
| p3_v2_step004999_round_t0.3_k1_sc_kr0.02 | 141 | 0.937 ± 0.004 | 0.768 ± 0.026 | 0.170 ± 0.025 | có | 0.932 ± 0.005 | 0.956 ± 0.003 | 1.7 ± 0.5 | 2.1 ± 0.6 | 1.2 ± 0.3 | 0.613 ± 0.014 |
| p3_v2_step009999_round_t0.3_k1_sc_kr0.02 | 141 | 0.936 ± 0.004 | 0.764 ± 0.026 | 0.172 ± 0.025 | có | 0.932 ± 0.005 | 0.955 ± 0.003 | 1.9 ± 0.5 | 2.0 ± 0.5 | 1.2 ± 0.3 | 0.622 ± 0.015 |
| p3_v2_step014999_round_t0.3_k1_sc_kr0.02 | 141 | 0.937 ± 0.005 | 0.766 ± 0.026 | 0.171 ± 0.026 | có | 0.934 ± 0.005 | 0.956 ± 0.003 | 1.6 ± 0.5 | 2.0 ± 0.6 | 1.2 ± 0.3 | 0.620 ± 0.014 |
| p3_v2_step019999_round_t0.3_k1_sc_kr0.02 | 141 | 0.937 ± 0.005 | 0.764 ± 0.026 | 0.173 ± 0.025 | có | 0.933 ± 0.005 | 0.956 ± 0.003 | 1.4 ± 0.4 | 1.8 ± 0.5 | 1.2 ± 0.3 | 0.624 ± 0.015 |
| ct_abc_step019999_round_t0.3_k1_sc_kr0.02 | 141 | 0.937 ± 0.005 | 0.764 ± 0.025 | 0.173 ± 0.025 | có | 0.935 ± 0.005 | 0.955 ± 0.003 | 1.8 ± 0.5 | 1.7 ± 0.5 | 1.2 ± 0.3 | 0.623 ± 0.014 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.953 ± 0.001 (trần thực tế của SECS đúng người); SECS ECAPA cùng cặp = 0.748 ± 0.004. SECS ECAPA = cos ECAPA (speechbrain/spkrec-ecapa-voxceleb) giữa câu sinh và audio mẫu đúng người (luật 6 của P3, mục 3.7).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

# Cổng 1: chế độ audio mẫu — listen_nen_zs

- Ngày: 2026-11-10 02:34 · thiết bị: NVIDIA GeForce RTX 3090
- 141 câu của 5 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-large` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật |
|---|---|---|---|---|---|---|---|---|---|---|
| pho_nen_step004999_round_t0.3 | 141 | 0.813 ± 0.015 | 0.707 ± 0.025 | 0.106 ± 0.030 | có | 0.822 ± 0.017 | 0.832 ± 0.014 | 28.5 ± 2.1 | 27.8 ± 2.0 | 0.6 ± 0.3 |
| pho_nen_step009999_round_t0.3 | 141 | 0.860 ± 0.011 | 0.730 ± 0.025 | 0.131 ± 0.026 | có | 0.867 ± 0.008 | 0.876 ± 0.009 | 12.1 ± 1.3 | 12.1 ± 1.4 | 0.6 ± 0.3 |
| pho_nen_step014999_round_t0.3 | 141 | 0.863 ± 0.011 | 0.736 ± 0.022 | 0.127 ± 0.023 | có | 0.862 ± 0.011 | 0.877 ± 0.010 | 8.0 ± 1.1 | 8.1 ± 1.1 | 0.6 ± 0.3 |
| pho_nen_step019999_round_t0.3 | 141 | 0.896 ± 0.007 | 0.749 ± 0.024 | 0.147 ± 0.024 | có | 0.896 ± 0.007 | 0.912 ± 0.006 | 6.8 ± 1.2 | 6.5 ± 1.1 | 0.6 ± 0.3 |
| pho_nen_step024999_round_t0.3 | 141 | 0.901 ± 0.007 | 0.763 ± 0.023 | 0.138 ± 0.022 | có | 0.902 ± 0.007 | 0.915 ± 0.006 | 4.0 ± 1.0 | 4.0 ± 0.7 | 0.6 ± 0.3 |
| pho_nen_step049999_round_t0.3 | 141 | 0.923 ± 0.007 | 0.769 ± 0.025 | 0.154 ± 0.024 | có | 0.924 ± 0.006 | 0.939 ± 0.005 | 2.9 ± 0.6 | 2.6 ± 0.6 | 0.6 ± 0.3 |
| pho_nen_step074999_round_t0.3 | 141 | 0.934 ± 0.005 | 0.777 ± 0.026 | 0.158 ± 0.024 | có | 0.934 ± 0.006 | 0.950 ± 0.004 | 2.1 ± 0.4 | 2.2 ± 0.5 | 0.6 ± 0.3 |
| pho_nen_step099999_round_t0.3 | 141 | 0.935 ± 0.005 | 0.762 ± 0.026 | 0.173 ± 0.026 | có | 0.934 ± 0.005 | 0.951 ± 0.004 | 2.0 ± 0.4 | 2.1 ± 0.5 | 0.6 ± 0.3 |
| pho_nen_step124999_round_t0.3 | 141 | 0.935 ± 0.005 | 0.755 ± 0.026 | 0.180 ± 0.026 | có | 0.935 ± 0.004 | 0.954 ± 0.003 | 2.0 ± 0.5 | 1.9 ± 0.4 | 0.6 ± 0.3 |
| pho_nen_step149999_round_t0.3 | 141 | 0.941 ± 0.004 | 0.760 ± 0.025 | 0.181 ± 0.024 | có | 0.938 ± 0.005 | 0.959 ± 0.003 | 1.7 ± 0.4 | 1.9 ± 0.4 | 0.6 ± 0.3 |
| pho_nen_step174999_round_t0.3 | 141 | 0.942 ± 0.004 | 0.760 ± 0.024 | 0.182 ± 0.024 | có | 0.940 ± 0.004 | 0.963 ± 0.002 | 1.6 ± 0.4 | 1.7 ± 0.4 | 0.6 ± 0.3 |
| pho_nen_step199999_round_t0.3 | 141 | 0.943 ± 0.004 | 0.754 ± 0.026 | 0.188 ± 0.026 | có | 0.939 ± 0.004 | 0.964 ± 0.003 | 1.1 ± 0.4 | 1.4 ± 0.3 | 0.6 ± 0.3 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.953 ± 0.001 (trần thực tế của SECS đúng người).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

# Cổng 1: chế độ audio mẫu — listen_zs

- Ngày: 2026-12-19 14:42 · thiết bị: Tesla T4
- 141 câu của 5 người; mỗi câu hai bản cùng seed: audio mẫu đúng người (3 s của một câu khác cùng người) và audio mẫu người khác
- SECS-WavLM: `microsoft/wavlm-base-plus-sv` (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; số tuyệt đối không so trực tiếp với bài báo)
- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ 0.10 (đề xuất)
- CER: `vinai/PhoWhisper-large` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %

| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật | CER % | CER % người khác | CER % audio thật | SECS ECAPA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_abc_step019999_round_t1_cfg2-mu_tb_k1_sc_kr0.02 | 141 | 0.939 ± 0.005 | 0.779 ± 0.025 | 0.160 ± 0.024 | có | 0.936 ± 0.005 | 0.959 ± 0.003 | 1.2 ± 0.3 | 1.5 ± 0.3 | 0.6 ± 0.3 | 0.620 ± 0.014 |
| ct_moi_step029999_round_t1_cfg2-mu_tb_k1_sc_kr0.02 | 141 | 0.940 ± 0.004 | 0.778 ± 0.026 | 0.162 ± 0.025 | có | 0.937 ± 0.005 | 0.962 ± 0.003 | 1.0 ± 0.2 | 1.5 ± 0.4 | 0.6 ± 0.3 | 0.642 ± 0.012 |

Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = 0.953 ± 0.003 (trần thực tế của SECS đúng người); SECS ECAPA cùng cặp = 0.748 ± 0.008. SECS ECAPA = cos ECAPA (speechbrain/spkrec-ecapa-voxceleb) giữa câu sinh và audio mẫu đúng người (luật 6 của P3, mục 3.7).
Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5).

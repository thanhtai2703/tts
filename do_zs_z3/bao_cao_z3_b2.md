# Bước Z3, vòng b2: luật B2 của loss căn chỉnh giọng ở mốc 50k (S so với mô hình nền 400k)

- Ngày 2026-12-14 10:17; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3" (ghi 12/12/2026, trước khi viết mã và train; luật B2 sửa 14/12/2026, trước khi đo: so với mô hình nền 400k, không train K tới 50k).
- 246 câu của 25 người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).

| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |
|---|---|---|---|---|---|---|---|
| Mô hình nền 400k, cách sinh của web | 246 | 0,651 ± 0,014 | 61 ± 2 | 0,936 ± 0,006 | 1,6 ± 0,2 | 0,703 | 71 |
| S (loss căn chỉnh giọng), mốc 50k (EMA), cách sinh của web | 246 | 0,667 ± 0,013 | 64 ± 2 | 0,945 ± 0,005 | 1,9 ± 0,3 | 0,717 | 74 |
| K, mốc 20k (EMA), cách sinh của web | 246 | 0,653 ± 0,014 | 61 ± 2 | 0,938 ± 0,006 | 1,4 ± 0,2 | 0,704 | 71 |
| S (loss căn chỉnh giọng), mốc 20k (EMA), cách sinh của web | 246 | 0,664 ± 0,013 | 63 ± 3 | 0,943 ± 0,005 | 1,6 ± 0,2 | 0,717 | 74 |
| Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,6 ± 0,3 | 0,689 | 68 |

## Luật

| Cách | Δ SECS ECAPA so với Mô hình nền 400k, cách sinh của web | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |
|---|---|---|---|---|---|---|
| S (loss căn chỉnh giọng), mốc 50k (EMA), cách sinh của web | +0,016 ± 0,006 | +0,008 ± 0,003 | +0,3 ± 0,3 | +0,014 ± 0,007 | +0,019 ± 0,010 | không đạt |

Đạt khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +1,0 điểm, Δ SECS WavLM > 0.
- Đo phụ, không xét luật: K, mốc 20k (EMA), cách sinh của web so với Mô hình nền 400k, cách sinh của web: Δ SECS ECAPA +0,002 ± 0,004, Δ WavLM +0,002 ± 0,002, Δ CER -0,3 ± 0,2.
- Đo phụ, không xét luật: S (loss căn chỉnh giọng), mốc 50k (EMA), cách sinh của web so với S (loss căn chỉnh giọng), mốc 20k (EMA), cách sinh của web: Δ SECS ECAPA +0,004 ± 0,004, Δ WavLM +0,001 ± 0,002, Δ CER +0,3 ± 0,3.

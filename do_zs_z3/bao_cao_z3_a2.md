# Bước Z3, vòng a2: luật A2 (G5) của vocoder zero-shot ở mốc 50k

- Ngày 2026-12-14 04:36; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3" (ghi 12/12/2026, trước khi viết mã và train).
- 246 câu của 25 người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).

| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |
|---|---|---|---|---|---|---|---|
| Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,6 ± 0,3 | 0,689 | 68 |
| Như web, vocoder zero-shot 50k, khử rè 0,00025 | 246 | 0,661 ± 0,012 | 64 ± 2 | 0,948 ± 0,004 | 2,0 ± 0,3 | 0,702 | 71 |

## Luật

| Cách | Δ SECS ECAPA so với Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |
|---|---|---|---|---|---|---|
| Như web, vocoder zero-shot 50k, khử rè 0,00025 | +0,011 ± 0,006 | +0,006 ± 0,003 | +0,4 ± 0,2 | +0,014 ± 0,009 | +0,008 ± 0,010 | không đạt |

Đạt khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +0,5 điểm, Δ SECS WavLM > 0.

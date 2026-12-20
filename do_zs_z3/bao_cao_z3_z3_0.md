# Bước Z3, vòng z3_0: sway sampling trên web (không thuê máy)

- Ngày 2026-12-12 15:42; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3" (ghi 12/12/2026, trước khi viết mã và train).
- 246 câu của 25 người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).

| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |
|---|---|---|---|---|---|---|---|
| Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,6 ± 0,3 | 0,689 | 68 |
| Như web, sway −1, 10 bước | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,5 ± 0,3 | 0,690 | 68 |
| Như web, sway −1, 16 bước | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,943 ± 0,005 | 1,6 ± 0,3 | 0,690 | 68 |

## Luật

| Cách | Δ SECS ECAPA so với Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |
|---|---|---|---|---|---|---|
| Như web, sway −1, 10 bước | +0,000 ± 0,001 | -0,000 ± 0,001 | -0,1 ± 0,1 | +0,001 ± 0,001 | -0,001 ± 0,002 | không đạt |
| Như web, sway −1, 16 bước | +0,001 ± 0,001 | +0,001 ± 0,000 | -0,0 ± 0,1 | +0,001 ± 0,001 | +0,000 ± 0,001 | không đạt |

Đạt khi Δ SECS ECAPA ≥ +0,01 với cận dưới > 0, Δ CER ≤ +0,5 điểm, Δ SECS WavLM > 0.

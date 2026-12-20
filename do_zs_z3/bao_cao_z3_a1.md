# Bước Z3, vòng a1: dừng sớm của vocoder zero-shot ở mốc 10k

- Ngày 2026-12-13 15:10; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3" (ghi 12/12/2026, trước khi viết mã và train).
- 246 câu của 25 người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).

| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |
|---|---|---|---|---|---|---|---|
| Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,6 ± 0,3 | 0,689 | 68 |
| Như web, vocoder zero-shot 10k, khử rè 0,00025 | 246 | 0,657 ± 0,013 | 62 ± 2 | 0,951 ± 0,005 | 1,8 ± 0,3 | 0,710 | 72 |

## Luật

| Cách | Δ SECS ECAPA so với Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |
|---|---|---|---|---|---|---|
| Như web, vocoder zero-shot 10k, khử rè 0,00025 | +0,006 ± 0,007 | +0,009 ± 0,003 | +0,1 ± 0,2 | +0,021 ± 0,008 | -0,008 ± 0,011 | **train tiếp** |

Train tiếp khi Δ SECS ECAPA ≥ +0,005 (điểm ước) và Δ CER ≤ +1,0 điểm; ngược lại dừng sớm.

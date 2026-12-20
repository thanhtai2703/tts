# Bước Z3, vòng b1: dừng sớm của loss căn chỉnh giọng ở mốc 20k (S so với K)

- Ngày 2026-12-14 04:04; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, phần "Bước Z3" (ghi 12/12/2026, trước khi viết mã và train).
- 246 câu của 25 người chưa gặp (val_zs và PAB-U). ± là khoảng tin cậy 95 % theo câu; so theo cặp câu. % giống val_zs dùng trần 0,844, sàn 0,356 (đích 80 % = SECS 0,746).

| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | CER % | SECS ECAPA val_zs | % giống val_zs |
|---|---|---|---|---|---|---|---|
| K, mốc 20k (EMA), cách sinh của web | 246 | 0,653 ± 0,014 | 61 ± 2 | 0,938 ± 0,006 | 1,4 ± 0,2 | 0,704 | 71 |
| S (loss căn chỉnh giọng), mốc 20k (EMA), cách sinh của web | 246 | 0,664 ± 0,013 | 63 ± 3 | 0,943 ± 0,005 | 1,6 ± 0,2 | 0,717 | 74 |
| Web hiện tại (ct_abc, T 1,0, CFG mu_tb, khử rè 0,02) | 246 | 0,651 ± 0,013 | 61 ± 2 | 0,942 ± 0,005 | 1,6 ± 0,3 | 0,689 | 68 |

## Luật

| Cách | Δ SECS ECAPA so với K, mốc 20k (EMA), cách sinh của web | Δ SECS WavLM | Δ CER (điểm) | Δ val_zs | Δ PAB-U | Kết quả |
|---|---|---|---|---|---|---|
| S (loss căn chỉnh giọng), mốc 20k (EMA), cách sinh của web | +0,011 ± 0,005 | +0,005 ± 0,003 | +0,2 ± 0,2 | +0,013 ± 0,006 | +0,008 ± 0,008 | **train tiếp** |

Train tiếp khi Δ SECS ECAPA ≥ +0,005 (điểm ước) và Δ CER ≤ +1,0 điểm; ngược lại dừng sớm.

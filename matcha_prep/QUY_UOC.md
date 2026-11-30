# Quy ước dữ liệu cho Matcha-TTS

Mọi giọng — 6 giọng đang dùng (ID 0–4 và 6) và các giọng thêm sau — đều theo đúng các quy ước này.
Đổi bất kỳ mục nào sau khi đã train là phải train lại từ đầu.

| Hạng mục | Giá trị | Nằm ở |
|---|---|---|
| Giọng | một dòng `speakers.tsv` = một người nói, tên theo thư mục `data/Processed/<phong_cach>/<ten>/`; dữ liệu v2 làm lại từ `data/Raw` (THUE_MAY.md mục 3) | `speakers.tsv` |
| ID giọng | số nguyên, cấp một lần, không bao giờ đổi hay cấp lại; bỏ giọng = `trang_thai = bo` (ID 5 `news_03` đã bỏ) | `speakers.tsv` |
| Audio | 22 050 Hz, mono, PCM 16-bit; mỗi giọng một hệ số độ to về −20 LUFS | `build_da_giong.py` |
| Mel | 80 kênh, n_fft 1024, hop 256, win 1024, 0–8 000 Hz (mặc định Matcha) | `configs/data/da_giong.yaml` |
| Text frontend | `normalize_text` của `pipeline/p5_build.py` (ép tắt vinorm) → espeak-ng `vi` → IPA | `vi_frontend.py` |
| espeak-ng | **1.52.0**, qua `pip install espeakng-loader==0.2.4 phonemizer==3.4.0` ở mọi máy | `vi_frontend.py` tự dừng nếu khác phiên bản |
| Bộ ký hiệu | 229 ký hiệu, chỉ thêm vào cuối (id = vị trí trong danh sách) | `symbols_vi.py` |
| `n_vocab` | 256 | `symbols_vi.N_VOCAB` |
| `n_spks` | 16 (6 dùng + dự trữ) cho v1/v2/v2b; **1024** cho mô hình nền lai (`pho_nen`); chỉ được TĂNG | `configs/data/da_giong.yaml`, `configs/data/pho_nen.yaml`, xem "Thêm giọng" |
| Dải ID (mô hình nền lai) | 0–99 dự án (`speakers.tsv`, đang dùng 0–4 và 6); 100–809 PhoAudiobook (`speakers_pho.tsv`, `build_pho_nen.py` cấp một lần, chạy lại giữ ID cũ); 1023 = **ID rỗng** | `speakers.tsv`, `speakers_pho.tsv` |
| ID rỗng 1023 | một hàng học được của bảng ID, nghĩa là "không có ID": thay cho ID bị bỏ khi train (xác suất 0,5), dùng ở chế độ audio mẫu khi sinh, và cho dữ liệu không có ID đáng tin (ví dụ ViMD). Không cấp cho người nào | `configs/model/matcha.yaml` (`audio_mau.id_rong`) |
| Audio mẫu | đoạn mel **259 khung (3 s)** của giọng cần bắt chước, chuẩn hóa bằng `mel_mean` / `mel_std` của mô hình. Khi train: cắt ngẫu nhiên trong chính câu (câu ≥ 259 + 86 khung), đặt trước âm vị trong text encoder, không tính loss trên đoạn đó, bỏ với xác suất 0,2. Khi sinh: 3 s có tiếng nói nhiều nhất của một câu khác (`tools_vi/audio_mau.py`); giọng dự án dùng audio mẫu cố định ở cột `audio_mau` của `speakers.tsv` (một câu train, đường dẫn tính từ gốc Matcha-TTS) | `configs/model/matcha.yaml` (khối `audio_mau`), `CODE_MO_HINH_LAI.md` |
| `spk_emb_dim` | 64 | config Matcha (mặc định) |
| Filelist | `data/<bộ>/wavs/<phong_cach>/<ten>/<file>.wav\|<spk>\|<IPA>` (bộ: `da_giong`, `da_giong_v2`, `da_giong_v2b`), tính từ thư mục gốc Matcha-TTS; `pho_nen`: `data/pho_nen/wavs/<ID>/<file parquet>_<dòng>.wav` cộng các dòng của `da_giong_v2b` | `build_da_giong.py --wav-prefix`, `build_pho_nen.py --wav-prefix` |
| `mel_mean` / `mel_std` | **−5,662742 / 2,477376**, tính 2026-10-15 trên `train.txt` của lần train đầu, cố định | `setup_rental.sh` bước 5 → `configs/data/da_giong.yaml` |

## Vì sao

- **Tắt vinorm.** `normalize_text` dùng vinorm nếu import được. Trên Python 3.13 vinorm hỏng, trên máy thuê Python 3.10
  thì chạy — hai máy sẽ chuẩn hóa khác nhau. Bộ nội bộ đã kiểm thử.
- **Ghim espeak.** IPA lúc train và lúc demo có thể tính trên hai máy khác nhau. Hai bản espeak khác nhau có thể phiên âm
  khác nhau mà không báo lỗi. Bản cài hệ thống trên Ubuntu không phải 1.52.0, nên dùng bản pip.
- **IPA tính sẵn trong filelist.** Dataset Matcha gọi cleaner ở mỗi `__getitem__`; để espeak chạy lúc train là phiên âm
  lại cả tập mỗi epoch. Khi train dùng cleaner `ipa_passthrough` trả nguyên văn.
- **Mel stats cố định.** `mel_mean` / `mel_std` được lưu trong checkpoint và dùng để chuẩn hóa mel; đổi số sau khi đã
  train thì checkpoint cũ không còn khớp dữ liệu mới.
- **Một ID = một người + một bộ thu** là lý tưởng: trộn kênh thu vào một ID làm âm sắc nhòe và lẫn "phong cách" với kênh.
  Quyết định 2026-10-14: giọng = thư mục, nên `manh_tuan` (Đàn Hương 11 kHz / −80 dB + Chiến tranh 8,4 kHz / −55 dB) và
  `hong_nhung` (tập 1–4 + Người hàng xóm) mỗi giọng gộp hai bộ thu. Tách sau này = chia thư mục + cấp ID mới.

## Thêm giọng

1. Thêm audio gốc (đã Demucs) vào `data/Raw/` và một dòng `speakers.tsv` với ID mới.
2. Chạy lại pipeline `THUE_MAY.md` mục 3, dựng lại bộ dữ liệu, giữ dữ liệu giọng cũ trong filelist. Lưu ý:
   `pho_chuan_bi.py` hiện lấy ánh xạ file gốc → giọng và clip mẫu ECAPA từ `data/Processed/<phong_cach>/<ten>/clips.csv`,
   nên giọng mới cần có thư mục đó (hoặc phải sửa script).
3. Finetune từ checkpoint đã train bằng callback `tools_vi/init_weights.py` (chỉ nạp trọng số; optimizer và epoch mới),
   giữ nguyên mel stats — như v2b (`configs/experiment/da_giong_v2b.yaml`).

Với `n_spks > 1`, `n_spks` chỉ quyết định số hàng của `spk_emb` (`matcha_tts.py:52-53`); encoder và decoder giữ nguyên
kích thước. Vượt 16 giọng thì tăng `n_spks`: `init_weights.py` chép các hàng cũ vào đầu bảng mới, hàng mới giữ khởi tạo
N(0, 1), mọi tensor khác nạp strict (đã thử trên CPU 2026-10-14). Giảm `n_spks` hoặc đổi `spk_emb_dim` thì dừng.
Đi từ `n_spks = 1` lên > 1 thì KHÔNG được: encoder đổi 192 → 256 kênh.

Mô hình nền lai (`pho_nen`, `n_spks` 1024): giọng dự án mới nhận ID còn trống dưới 100; người PhoAudiobook chỉ nhận ID qua `build_pho_nen.py` (ghi `speakers_pho.tsv` của project, kéo file này về máy bạn sau mỗi lần dựng); giọng mới chưa có ID vẫn sinh được ở chế độ audio mẫu (ID rỗng + 3 s audio). Thêm giọng dự án vào mô hình nền thì điền cả cột `audio_mau` của `speakers.tsv`.

## Bẫy cấu hình đã gặp

- `configs/data/da_giong.yaml` **không kế thừa** `ljspeech.yaml`: Hydra/OmegaConf khi merge không cho `???` ghi đè giá trị
  có sẵn, nên kế thừa thì config âm thầm dùng mel stats của LJSpeech (−5,54 / 2,12) thay vì báo thiếu (thử 2026-10-14).
- Chỉ v1: transcript PhoWhisper không có dấu câu → model chỉ học dấu chấm cuối câu; câu suy luận cho v1 dùng
  `--chi-dau-cham` (`vi_frontend.chi_giu_dau_cham`). v2/v2b train có dấu câu: không dùng cờ này.
- Matcha gốc làm tròn lên (`ceil`) độ dài từng ký hiệu → audio dài hơn thật ~20 %; `synth_checkpoints.py` và `app.py`
  làm tròn theo tổng tích lũy.

## Dữ liệu đã dựng

| Bộ | Thư mục | Train / val / test | Ghi chú | Ngày |
|---|---|---|---|---|
| 6 giọng `data/Processed` | `data/matcha/da_giong` (dựng trên máy thuê; báo cáo + metadata kéo về máy) | 10 567 / 240 / 120 clip = 16,20 / 0,37 / 0,16 giờ | giữ 16 485 / 19 548 clip (24,63 giờ); loại chủ yếu `viet_tat_tu_muon` 3 003 (tên nước ngoài: Iran, Pierre, Ukraine…); train tối đa 3 giờ/giọng, dư 5 558 clip; md5 train `ac8283bb…` | 2026-10-15 |
| v2: 6 giọng xử lý lại từ `data/Raw` theo PhoAudiobook | `data/matcha/da_giong_v2` (dựng trên máy thuê; báo cáo + metadata kéo về) | 4 763 / 232 / — (test = 120 câu `test_sach` cố định) = 14,74 / 0,74 giờ | mẫu 5–15 s ghép từ đoạn Whisper-large-v3 cùng giọng (ECAPA), lọc hai ASR CER ≤ 0,10, ≤ 2 từ nước ngoài, dấu phẩy ở chỗ ngừng, loại mọi mẫu chồng lên audio 120 câu test (theo nội dung + theo thời gian trong file gốc); mel stats giữ của v1; md5 train `fcf38280…`, val `70108d0c…`; dữ liệu có wav ở `E:/Research/Matcha-TTS/data/da_giong_v2`, mô hình ở `runs/matcha_da_giong_v2` | 2026-10-18 |
| v2b: v2 + thêm dữ liệu hong_nhung, manh_tuan | `E:/Research/Matcha-TTS/data/da_giong_v2b` (dựng trên máy bạn) | 6 186 / 232 / — = 19,15 / 0,74 giờ | như v2, bỏ giới hạn 3 giờ cho hong_nhung (5,45 giờ) và manh_tuan (4,97 giờ); 4 giọng còn lại và val trùng v2 từng mẫu; mô hình tốt nhất hiện tại ở `runs/matcha_da_giong_v2b` | 2026-10-20 |

InfoRe (25 giờ) và Nguyễn Ngọc Ngạn đã bỏ khỏi dự án 2026-10-14; code, config, checkpoint và bản cũ của tài liệu này nằm ở
`_luu_tru/infore_nnn/`.

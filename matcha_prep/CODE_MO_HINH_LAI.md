# Code mô hình nền lai ID + audio mẫu

_Lập 7/11/2026. Mục tiêu: xong code và kiểm thử trên CPU khoảng 15/11, để thuê máy dựng dữ liệu PhoAudiobook, chạy thử và
huấn luyện trước._

File này là nguồn duy nhất cho phần code của mô hình lai. Thiết kế và lý do nằm ở `docs/KE_HOACH_KHOA_LUAN.md` mục 6. Lệnh chạy
trên máy thuê nằm ở `matcha_prep/THUE_MAY.md`, quy ước dữ liệu ở `matcha_prep/QUY_UOC.md`.

## 0. Cách dùng file này

Mở session mới bằng câu: *"Đọc `matcha_prep/CODE_MO_HINH_LAI.md`, xem nhật ký ở mục 9 rồi làm bước tiếp theo."*

Sau mỗi bước: đánh dấu ô của bước đó ở mục 5 và ghi một dòng vào nhật ký (mục 9), gồm ngày, bước, kết quả kiểm thử, việc
còn dở.

**Thuật ngữ.** "Audio mẫu" (speech prompt) là đoạn audio ngắn khoảng 3 s của giọng cần bắt chước, không phải đoạn mô tả bằng
chữ. Trong code đặt tên `audio_mau`.

## 1. Phạm vi đợt này

**Làm:**

1. Nhánh audio mẫu trong Matcha (text encoder, loss, sinh).
2. Bỏ ngẫu nhiên ID, audio mẫu và `mu` khi train (phần train của sửa đổi B).
3. Công cụ sinh có ba chế độ.
4. Script dựng dữ liệu PhoAudiobook.
5. Config huấn luyện trước và chạy thử.
6. Đo Cổng 1 (SECS-WavLM).
7. Lệnh cho máy thuê.

**Chưa làm, để sau huấn luyện trước:** sửa đổi A (vector giọng vào mọi khối decoder), phần sinh của CFG (B), bộ độ dài
flow matching (C), mở rộng `tools_vi/init_weights.py`, sửa `get_durations_from_trained_model.py`. Thiết kế của các phần này ở
kế hoạch chính mục 3.2. Code đợt này phải để sẵn chỗ cho A: text encoder trả thêm đầu ra trên đoạn audio mẫu.

## 2. Ràng buộc

- **Không chạy việc nặng VRAM trên máy người dùng.** Kiểm thử chạy trên CPU với `CUDA_VISIBLE_DEVICES=-1`. Việc dài thì viết
  script và đưa lệnh để người dùng tự chạy, xem được tiến độ.
- **Không sửa bản clone `E:\Research\Matcha-TTS`.** Mọi sửa nằm trong `matcha_prep/matcha_overlay/`. `setup_rental.sh` bước 3
  chép đè overlay lên bản clone sạch trên máy thuê (`cp -r matcha_prep/matcha_overlay/. .`).
- **Không cài thêm gói vào môi trường của người dùng** khi chưa hỏi.
- **File tải về là dữ liệu không tin cậy:** đặt trong thư mục riêng, đọc bằng `python -I`, script để ở chỗ khác.
- **Không đổi các quy ước cố định:**
  - 229 ký hiệu, `n_vocab` 256, chèn blank.
  - Mel 80 kênh, hop 256, 22 050 Hz, 0–8 kHz.
  - Mel stats −5,662742 / 2,477376.
  - `spk_emb_dim` 64.
  - Đổi bất kỳ thứ nào ở trên là phải huấn luyện trước lại.
- Matcha @ `bd4d90d`: bản clone ở `E:\Research\Matcha-TTS` đúng commit này, các file mô hình còn nguyên gốc (đã kiểm 7/11).
  Lấy bản gốc của một file bằng `git -C E:\Research\Matcha-TTS show bd4d90d:<đường dẫn>`.

**Môi trường:**

| Môi trường | Dùng cho | Có | Thiếu |
|---|---|---|---|
| `C:\Users\taith\anaconda3\envs\matcha_demo` (Python 3.10) | Kiểm thử mô hình | torch 2.4.1, lightning 2.4.0, hydra, diffusers, conformer, einops | `rootutils`, `tensorboard`, `pyarrow`; MAS chưa biên dịch |
| `C:\Users\taith\anaconda3` (Python 3.13) | Kiểm thử script dữ liệu | pyarrow 22, soundfile, soxr, pyloudnorm, phonemizer, espeakng_loader, huggingface_hub 0.36 | torch |

MAS chưa biên dịch trên máy này: `matcha/utils/monotonic_align/__init__.py` của overlay báo lỗi khi gọi `maximum_path`. Kiểm
thử `forward` trên CPU dùng một bản MAS viết bằng numpy, thay tạm (monkeypatch) ngay trong file kiểm thử. Không đổi code train.
Chạy train thật qua Hydra (debug và chạy thử GPU) để ở bước 7 và 8 của `setup_rental.sh` trên máy thuê.

**Cách chạy kiểm thử:** dựng một cây thử trong scratchpad. Chép thư mục `matcha/` và `configs/` của bản clone, chép đè
overlay lên, rồi chạy kiểm thử với cây đó đứng đầu `sys.path`. Đây đúng là cách máy thuê làm.

Lệnh (Git Bash, từ `E:\Research\Final`; `PY` là `matcha_demo`, `T` là một thư mục tạm):

```bash
PY=/c/Users/taith/anaconda3/envs/matcha_demo/python.exe; export CUDA_VISIBLE_DEVICES=-1
$PY matcha_prep/dung_cay_thu.py --out $T/cay_goc --goc        # cây với 5 file mô hình gốc bd4d90d
$PY matcha_prep/dung_cay_thu.py --out $T/cay                  # cây với overlay đang sửa
$PY $T/cay_goc/tools_vi/kiem_thu_lai.py moc --out $T/moc       # mốc hồi quy (bước 1), ~15 s, file ~170 MB
$PY $T/cay/tools_vi/kiem_thu_lai.py kiem --moc $T/moc/moc.pt   # 6 kiểm thử bắt buộc (mục 6), ~2 phút
$PY $T/cay/tools_vi/kiem_thu_lai.py cau_hinh                   # bước 7: Hydra dựng pho_nen, pho_nen_thu, pho_nen_c
$PY $T/cay/tools_vi/kiem_thu_lai.py ckpt --out $T/ngau_nhien.ckpt   # checkpoint ngẫu nhiên để thử công cụ sinh
bash matcha_prep/chay_thu_dau_cuoi.sh $T/dau_cuoi              # bước 10: cả chuỗi, ~6 phút
```

## 3. Thiết kế cần cài

**Khi train:**

1. Mỗi câu được cắt ngẫu nhiên 259 khung mel (3 s) **trong chính câu đó** làm audio mẫu. Câu ngắn hơn 259 + 86 khung
   (dưới khoảng 4 s) thì không dùng audio mẫu.
2. Đưa audio mẫu vào encoder:
   - Lớp chiếu 80 → 192 (`n_channels`).
   - Prenet dùng chung trọng số với âm vị, nhưng chạy riêng trên đoạn audio mẫu, không chạy xuyên qua chỗ nối.
   - Cộng một trong hai embedding đoạn (audio mẫu, âm vị).
   - Ghép ID 64 chiều vào mọi vị trí như cũ (thành 256 kênh).
   - Ghép `[audio mẫu ; âm vị]` theo thời gian, cho qua transformer.
   - Cắt lấy phần âm vị cho `proj_m` và bộ độ dài (vẫn `detach`).
   - Trả thêm đầu ra trên phần audio mẫu, để A dùng sau.
3. Audio mẫu bị bỏ thì **che bằng mask**, không xóa khỏi chuỗi. `Encoder` của Matcha nhân `x_mask` trước attention và FFN, nên
   đoạn bị che không lọt vào đâu.
4. **Không tính loss trên đoạn audio mẫu**, ở cả prior loss lẫn loss decoder, khi mẫu đó có dùng audio mẫu. MAS, loss độ dài
   và decoder giữ nguyên.
5. Bỏ ngẫu nhiên, độc lập từng mẫu, **chỉ khi `self.training`**:
   - ID với xác suất 0,5, thay bằng ID rỗng 1023 (một hàng học được trong bảng).
   - Audio mẫu với xác suất 0,2.
   - `mu` với xác suất 0,1 (đầu vào decoder thành 0).
   - Lúc validation không bỏ gì, nhưng vẫn cắt audio mẫu và vẫn che loss.
6. Dữ liệu ghi ID 1023 trong filelist (ví dụ ViMD) thì luôn là ID rỗng.

**Khi sinh:** `synthesise(..., spks=None, audio_mau=None)`. `audio_mau` là mel 80 × 259 đã chuẩn hóa bằng `mel_mean` /
`mel_std` của mô hình.

| Chế độ | `spks` | `audio_mau` |
|---|---|---|
| `id_audio` (chọn giọng) | ID của giọng | Audio mẫu cố định của giọng (cột `audio_mau` của `speakers.tsv`) |
| `id` (đối chứng) | ID | Không |
| `audio` (zero-shot) | 1023 | 3 s của người bất kỳ |

**Cấu hình** `model.audio_mau` (mặc định `bat: false`; tắt thì code đi đúng đường cũ, kết quả y hệt Matcha gốc):

```yaml
audio_mau:
  bat: false
  so_khung: 259
  khung_ngoai_toi_thieu: 86   # thêm ở bước 2: ngưỡng "259 + 86 khung" của ý 1 thành khóa cấu hình
  p_bo_id: 0.5
  p_bo_audio_mau: 0.2
  p_bo_mu: 0.1
  id_rong: 1023
```

`n_spks` của bộ nền là 1024: ID 0–99 cho dự án (đang dùng 0–4 và 6), 100–809 cho PhoAudiobook, 1023 là ID rỗng.

## 4. Điểm nối trong mã gốc (bd4d90d)

| File | Dòng | Nội dung |
|---|---|---|
| `matcha/models/components/text_encoder.py` | 329–376 | `TextEncoder.__init__`: `emb`, `prenet` (ConvReluNorm, kernel 5, 3 lớp), `encoder` (256 kênh khi có ID), `proj_m`, `proj_w` |
| | 378–410 | `forward`: prenet 401, ghép ID 402–403, encoder 404, `proj_m` 405, `x_dp = torch.detach(x)` 407, `proj_w` 408 |
| | 97, 175 | `RotaryPositionalEmbeddings`, `MultiHeadAttention`: vị trí bằng RoPE |
| `matcha/models/matcha_tts.py` | 52–53 | `spk_emb = Embedding(n_spks, spk_emb_dim)` |
| | 76–151 | `synthesise`: tra ID 114–116, `denormalize` 148 |
| | 153–245 | `forward`: tra ID 174–176, encoder 179, MAS 189–198, loss độ dài 202–203, `out_size` 208–230 (dự án để `null`), `mu_y` 233–234, loss decoder 237, prior loss 239–241 |
| `matcha/models/components/flow_matching.py` | 87–118 | `compute_loss`: một `mask` dùng chung cho đầu vào estimator và loss (115–117) |
| `matcha/models/components/decoder.py` | 58, 315, 382, 384–388 | time embedding vào resnet; `initialize_weights()`; chỗ có `t`; ghép `spks` vào đầu vào (cần cho A sau này) |
| `matcha/models/baselightningmodule.py` | 61–66, 79, 128, 168, 187 | gọi `self(...)`; `training_step`; `validation_step`; `on_validation_end` gọi `synthesise(..., spks=spks)` để vẽ ảnh |
| `matcha/data/text_mel_datamodule.py` | 164–180, 232–270 | `get_datapoint` trả `spk`; `TextMelBatchCollate`. Không cần sửa: audio mẫu cắt từ `y` ngay trong mô hình |

## 5. Các bước

- [x] **Bước 1. Mốc hồi quy.**
  - Chép `matcha_tts.py`, `components/text_encoder.py`, `components/flow_matching.py`, `baselightningmodule.py` và
    `configs/model/matcha.yaml` từ bản clone vào cùng đường dẫn trong overlay, **chưa sửa gì**.
  - Viết `matcha_prep/matcha_overlay/tools_vi/kiem_thu_lai.py`. Script dựng mô hình đúng cấu hình `da_giong` (16 ID), seed cố
    định, batch giả 2 câu. Chạy `forward` (MAS bản numpy) và `synthesise` (temperature 0 để tất định), lưu loss và mel làm mốc.
  - Xong khi: chạy hai lần ra y hệt.
- [x] **Bước 2. Cờ cấu hình.**
  - Thêm khối `audio_mau` vào `configs/model/matcha.yaml` của overlay và vào `MatchaTTS.__init__`, mặc định tắt.
  - Xong khi: tắt cờ thì kết quả y hệt mốc bước 1.
- [x] **Bước 3. Nhánh audio mẫu trong text encoder** (mục 3, ý 2–3).
  - Xong khi: đúng kích thước với batch có câu dài, ngắn khác nhau; audio mẫu bị che thì đổi nội dung audio mẫu không làm đổi
    `mu`.
- [x] **Bước 4. Loss, `forward`, `synthesise`, validation.**
  - `compute_loss(..., loss_mask=None)`, mặc định bằng `mask`.
  - `forward`: cắt audio mẫu, bỏ ngẫu nhiên khi train, mask loss cho prior và decoder.
  - `synthesise` có ba chế độ.
  - `on_validation_end` vẽ ảnh ở chế độ `id_audio` (audio mẫu lấy 3 s đầu của chính câu val).
  - Xong khi: đạt các kiểm thử ở mục 6.
- [x] **Bước 5. Công cụ sinh.**
  - Hàm `doc_audio_mau(wav)`: đọc, đưa về 22 050 Hz mono, tính mel giống datamodule (`matcha.utils.audio.mel_spectrogram`), bỏ
    lặng đầu cuối, lấy 3 s có tiếng nói nhiều nhất, chuẩn hóa bằng mel stats của mô hình.
  - `tools_vi/synth_checkpoints.py` và `tools_vi/app.py`: thêm `--che-do id|id_audio|audio` và `--audio-mau <wav>`. Sửa luôn
    bản chép `synthesise_rounded` ở cả hai file, nếu không tham số mới sẽ bị bỏ qua.
  - Thêm cột `audio_mau` vào `matcha_prep/speakers.tsv`.
  - Xong khi: sinh được ba chế độ từ một checkpoint khởi tạo ngẫu nhiên, trên CPU.
- [x] **Bước 6. `matcha_prep/build_pho_nen.py`.**
  - Đầu vào: parquet PhoAudiobook. Cột `audio` (struct `bytes`, `path`), `text`, `speaker`. Train 803 file, 1 042 919 mẫu;
    validation 1 file, 141 câu, 5 người chưa gặp; test 1 file, 383 câu, gồm PAB-S và PAB-U, tách theo việc người đó có trong
    train hay không.
  - `--khao-sat`: chỉ đọc, báo định dạng audio, tần số lấy mẫu, phân bố độ dài, số người mỗi file và số file mỗi người, vài
    văn bản mẫu, mật độ dấu phẩy so với số khoảng ngừng đo trên audio.
  - Lọc: dùng lại `tu_la`, `AO_GIAC`, cách tính hệ số độ to từ `build_da_giong.py`, và `lap_vong`, `norm_for_cer` từ
    `pipeline/p4_filter.py` (import nhẹ, torch chỉ nạp trong hàm). Gồm tốc độ 1,5–8 âm tiết/s, tối đa 2 từ nước ngoài, ký hiệu
    ngoài bảng, và trùng câu test theo 4-gram với `data/pho/test_loai_tru.tsv`.
  - **Cửa sổ độ dài mặc định 10–15 s.** Mẫu ghép của PhoAudiobook dài 10–20 s; phần "audio ngắn tăng cường" là chính các mẫu đó
    chưa ghép, nên ngắn hơn 10 s và trùng nội dung. Khảo sát phải xác nhận phân bố có hai cụm trước khi chốt.
  - Xử lý: `--bo-dau-phay` (tùy chọn, quyết sau khảo sát); 22 050 Hz mono 16-bit; −20 LUFS một hệ số mỗi người; IPA qua
    `vi_frontend`.
  - ID 100–809 ghi vào `matcha_prep/speakers_pho.tsv`, cấp một lần; chạy lại thì giữ nguyên ID cũ. `--them <thư mục>` gộp
    filelist dữ liệu dự án (`da_giong_v2b`).
  - Đầu ra:
    - `filelists/train.txt`.
    - `val.txt`: 232 câu val dự án và 1 câu mỗi người cho 200 người PhoAudiobook, các câu này bị bỏ khỏi train.
    - `train_thu.txt`: khoảng 8 phút mỗi người, đủ 710 người, tức khoảng 95 giờ, để chạy thử.
    - `val_zs.tsv`, `test_pabs.tsv`, `test_pabu.tsv`: có wav, văn bản, IPA, người nói.
    - `report.txt` có md5 các filelist.
  - Chạy song song theo file bằng `multiprocessing`. Đọc parquet bằng `python -I`.
  - Xong khi: chạy đúng trên vài file parquet giả cùng định dạng Audio của Hugging Face, kể cả chạy lại giữ ID.
- [x] **Bước 7. Config.**
  - `configs/data/pho_nen.yaml`: kế thừa `da_giong` như `da_giong_v2b.yaml` để giữ mel stats cố định, `n_spks: 1024`, đường dẫn
    filelist.
  - `configs/experiment/pho_nen.yaml`: bật `audio_mau`, `trainer.max_steps: 200000`, `trainer.max_epochs: -1`,
    `check_val_every_n_epoch: 1`, checkpoint mỗi epoch (khoảng 8 700 bước), `save_top_k: -1`.
  - `pho_nen_thu.yaml`: filelist `train_thu.txt`, `max_steps: 20000`, val và checkpoint khoảng mỗi 4 500 bước.
  - Xong khi: Hydra dựng được mô hình và datamodule từ hai config, kiểm bằng `hydra.compose` trên CPU, không cần `rootutils`.
- [x] **Bước 8. Đo Cổng 1.**
  - `tools_vi/sinh_audio_mau.py` sinh hàng loạt:
    - Trên `val_zs.tsv`: mỗi câu có hai bản. Bản thứ nhất dùng audio mẫu từ một câu **khác** của cùng người; bản thứ hai dùng
      audio mẫu từ **người khác**, làm đối chứng. Seed cố định.
    - Trên val dự án: chế độ `id_audio`.
  - Thêm SECS-WavLM vào `matcha_prep/danh_gia.py`. Ưu tiên WavLM-large + ECAPA-TDNN như mã đánh giá của F5-TTS (cosine giữa
    câu sinh và audio mẫu); không lấy được thì dùng `microsoft/wavlm-base-plus-sv` và ghi rõ trong báo cáo.
  - Bảng Cổng 1: SECS đúng người, SECS người khác, hiệu số (đề xuất đạt khi ≥ 0,10), CER.
  - Xong khi: ra bảng trên một checkpoint khởi tạo ngẫu nhiên với 5 câu (số liệu vô nghĩa, chỉ kiểm đường chạy).
- [x] **Bước 9. Máy thuê.**
  - Thêm `pyarrow==17.0.0` vào `requirements_rental.txt`.
  - `setup_rental.sh`: chạy được với `DS=pho_nen DATA_DIR=...`. Bước 6 của setup đọc `n_spks` từ `pho_nen.yaml`. Bước 8 lấy
    320 mẫu dài nhất nên dùng độ dài trong metadata thay vì `sf.info` trên khoảng 280 000 file.
  - Thêm `THUE_MAY.md` mục 10 với các lệnh:
    - Khảo sát 11 file rải đều (`data/train-000{00,80,...}`), rồi tải toàn bộ.
    - Dựng dữ liệu, chạy thử CPU và GPU.
    - Chạy thử 20 000 bước, đo Cổng 1.
    - Huấn luyện trước, đo mỗi 25 000 bước, sao lưu checkpoint.
  - Cập nhật `QUY_UOC.md`: `n_spks` 1024, dải ID, ID rỗng, quy ước audio mẫu.
  - Xong khi: có đủ lệnh cho cả đợt thuê, theo thứ tự.
- [x] **Bước 10. Chạy thử đầu cuối trên CPU.**
  - Parquet giả → `build_pho_nen.py` → filelist → datamodule thật (cấu hình `pho_nen`) → 1 bước train (MAS numpy) → sinh ba chế
    độ → `danh_gia.py`.
  - Xong khi: không lỗi. Sẵn sàng thuê máy.

### Đợt 2: sửa đổi sau huấn luyện trước (thiết kế ở kế hoạch chính mục 3.2; mô hình nền ở Phụ lục C)

**Bản khôi phục** (tạo 10/11, trước khi viết A; mọi file chỉ đọc): `E:/Research/Final/_sao_luu/nen_2026-11-10/` gồm
`matcha_prep/` (code đã train và đo mô hình nền, cộng B; B với `cfg_w = 1` y hệt bản trước B), `run_pho_nen/`
(`pho_nen_step=199999.ckpt`, md5 `2a8d0ae891ef5d2c10623c825ff6d80d`, `.hydra/`, `train.log`), `demo/speakers_demo_nen.tsv`
và `md5.txt`. Không ghi vào thư mục này. Quay lại: chép `_sao_luu/nen_2026-11-10/matcha_prep/` đè lên `matcha_prep/` (xóa
cờ chỉ đọc ở bản chép), hoặc dựng cây demo thẳng từ bản khôi phục:
`python _sao_luu/nen_2026-11-10/matcha_prep/dung_cay_thu.py --out <thư mục>`.

- [x] **Bước 11. B: CFG khi sinh.** Xong 10/11: kiểm thử 1–7 đạt; nghe trên app, `w` = 3–4 làm giống giọng rõ hơn ở zero-shot. Còn đo bằng số ở lần thuê máy tới (`do_moc.sh` với `CFG_W`, `CFG_KIEU`; docs/KE_HOACH_KHOA_LUAN.md C.7).
  - `flow_matching.py`: `forward` / `solve_euler` nhận `cfg_w`, `mu_khong`, `spks_khong`. Mỗi bước ODE:
    `v = v_khong + cfg_w (v_co − v_khong)`. `cfg_w = 1` không gọi nhánh không điều kiện, đúng đường mã gốc.
  - `matcha_tts.py`: `CFG_KIEU`, `nhanh_khong_dieu_kien(kieu, ...)` dùng chung `attn` của nhánh có điều kiện, và
    `synthesise(..., cfg_w, cfg_kieu)`. Ba kiểu nhánh không điều kiện: `giong` (ID rỗng, không audio mẫu, `mu` tính lại; khi
    train chiếm 10 % mẫu), `tat_ca` (`mu` = 0 và ID rỗng; 5 % mẫu), `mu_tb` (P-Flow, `mu` trung bình theo thời gian, giữ
    giọng; không cần train, dùng được cả với mô hình cũ).
  - Công cụ: `synthesise_rounded`; `synth_checkpoints.py` và `sinh_audio_mau.py` có `--cfg-w`, `--cfg-kieu`, hậu tố thư mục
    `_cfg<w>-<kiểu>`; `app.py` có thanh "CFG w" và lựa chọn nhánh trong phần Nâng cao; `do_moc.sh` nhận `CFG_W`, `CFG_KIEU`;
    chú giải hậu tố trong `danh_gia.py`.
  - Xong khi: kiểm thử 1–7 đạt; nghe được trên app với checkpoint nền.
- [x] **Bước 12. A: vector giọng vào mọi khối decoder.** Xong 10/11: kiểm thử 1–8 đạt trên CPU. Hiệu quả chỉ đo được sau tinh chỉnh (bản `ct_a` so với `ct_doi_chung`, kế hoạch chính mục 3.4).
  - Cờ `model.giong_moi_khoi` (`bat: false`, `an: 256`) trong `configs/model/matcha.yaml`, `CauHinhGiongMoiKhoi` trong
    `matcha_tts.py`. Cần `audio_mau.bat`. Checkpoint không có khóa này (như `pho_nen_step=199999.ckpt`) là tắt.
  - `MatchaTTS.vector_giong(spks, ra_audio_mau, bo_mu)`: [embedding ID 64 ; trung bình đầu ra encoder trên các khung audio
    mẫu được dùng, 256] = 320 chiều. Theo đúng các quyết định bỏ: ID rỗng khi bỏ ID và ở chế độ audio; phần audio mẫu = 0
    khi không có audio mẫu, khi bị che, và khi **bỏ `mu`** (quy tắc mới, để nhánh `tat_ca` của B vẫn có 5 % mẫu khi train).
  - `decoder.py`, file mới trong overlay (chép từ `git show bd4d90d` rồi mới sửa): `Decoder(giong_kenh, giong_an)` tạo
    `giong_mlp` (Linear 320 → 256, SiLU, Linear 256 → 1024; khoảng 0,35 triệu tham số) **sau** `initialize_weights()`,
    lớp cuối khởi tạo 0. `forward(..., giong)` cộng vào time embedding ngay sau `time_mlp`, nên vào mọi khối resnet. Có A
    mà thiếu `giong`, hoặc không có A mà nhận `giong`: báo lỗi.
  - `flow_matching.py`: `giong`, `giong_khong` qua `forward`, `solve_euler`, `compute_loss`. `nhanh_khong_dieu_kien` trả
    thêm `giong_khong`: `[ID rỗng ; 0]` cho `giong` và `tat_ca`, giữ nguyên cho `mu_tb`. `synthesise_rounded` tính vector
    giọng như `synthesise` (lớp Matcha gốc và mô hình tắt cờ không nhận thêm tham số).
  - `tools_vi/init_weights.py`: nạp mô hình nền vào mô hình có A thì chỉ được thiếu đủ 4 tensor của A (`TIEN_TO_A`), lớp
    cuối phải bằng 0; thiếu hay thừa khóa khác vẫn dừng như trước. Checkpoint đã có A nạp đủ như thường.
  - `dung_cay_thu.py --goc` đưa cả `decoder.py` về bản gốc (mốc hồi quy vẫn là Matcha gốc).
  - Dùng khi tinh chỉnh: `model.giong_moi_khoi.bat=true` cùng callback `init_weights` trỏ `pho_nen_step=199999.ckpt`.
    Config tinh chỉnh viết khi có dữ liệu giọng mục tiêu.
  - Xong khi: kiểm thử 1–8 đạt.
- [x] **Bước 13. C: bộ độ dài flow matching.** Xong 11/11: kiểm thử 1–9 đạt trên CPU. Train C trên mô hình nền đóng băng và đo ở lần thuê máy (bước 14–16).
  - Cờ `model.do_dai` trong `configs/model/matcha.yaml` (`kieu: tat_dinh | flow`, `so_buoc: 10`, `temperature: 1.0`,
    `trong_so: 1.0`, `chi_train: false`), `CauHinhDoDai` trong `matcha_tts.py`. Checkpoint không có khóa này là tất định.
    Không cần nhánh audio mẫu.
  - `matcha/models/components/duration_flow.py` (mới): `DurationEstimator` cỡ `DurationPredictor` (2 lớp conv, LayerNorm,
    dropout lấy từ `encoder.duration_predictor_params`), nhận `[z_t ; h]`, bước thời gian qua embedding sin + MLP cộng vào
    sau mỗi lớp conv, lớp chiếu cuối khởi tạo 0. `FlowDurationPredictor(BASECFM)`, `n_feats = 1`: `compute_loss` của
    `BASECFM` với `loss_mask = x_mask`; `sample(h, x_mask, so_buoc, temperature)` giải Euler.
  - `text_encoder.py`: `do_dai_flow` thì `proj_w_flow` **thay** `proj_w` và `forward` trả `h = detach(x)` ở chỗ `logw`.
  - `matcha_tts.py`: loss độ dài = loss flow trên `logw_` (MAS) × `trong_so`; `du_doan_logw` lấy mẫu khi sinh (bộ tất định
    trả nguyên `logw`); `synthesise(..., dur_so_buoc, dur_temperature)`. `chi_train`: chỉ bộ flow cần gradient, `forward`
    trả loss độ dài và prior = decoder = 0, không chạy decoder. Độ dài đích là MAS tính ngay lúc train (không trích trước
    bằng `get_durations_from_trained_model.py`; lý do ở kế hoạch chính mục 3.2 C).
  - `baselightningmodule.py`: `get_losses` trả `dur_flow_loss` thay `dur_loss` với bộ flow, chỉ `dur_flow_loss` khi
    `chi_train`; log theo khóa; `configure_optimizers` chỉ nhận tensor cần gradient (mô hình không đóng băng: y hệt).
  - `tools_vi/init_weights.py`: mô hình nền nạp vào mô hình có C thì bỏ đủ tensor bộ tất định (`TIEN_TO_C_CU`) và thiếu đủ
    tensor bộ flow (`TIEN_TO_C`); lệch khác vẫn dừng.
  - Công cụ: `synthesise_rounded(..., dur_so_buoc, dur_temperature)`; `synth_checkpoints.py`, `sinh_audio_mau.py` có
    `--dur-so-buoc`, `--dur-temperature` (hậu tố `_ds<n>`, `_dt<t>`; mô hình tất định thì dừng); `app.py` có thanh
    "Temperature độ dài", chỉ hiện với checkpoint có C.
  - Xong khi: kiểm thử 1–9 đạt.
- [ ] **Bước 14. Dữ liệu và config tinh chỉnh** (kế hoạch chính mục 3.4): filelist trộn 5 giọng dự án (`da_giong_v2b`
  bỏ thuyminh, spk 6, từ 11/11: 5 898 câu train = 18,3 giờ, 200 câu val) với `train_thu.txt` (PhoAudiobook, 8 phút × 710 người, 87 giờ), tỉ lệ trộn đề xuất rồi người dùng duyệt;
  `configs/experiment/ct_{doi_chung,a,c,abc}.yaml`, cùng số bước, seed, tỉ lệ bỏ, callback `init_weights` trỏ
  `pho_nen_step=199999.ckpt`. B không train riêng: lấy bằng CFG khi sinh từ `ct_doi_chung` và `ct_abc`. Thêm config
  train C trên mô hình nền đóng băng (`model.do_dai.kieu=flow`, `model.do_dai.chi_train=true`, `train.txt` đầy đủ,
  `init_weights` trỏ mô hình nền); `ct_c`, `ct_abc` khởi tạo từ checkpoint đó.
  - 11/11: đã có `configs/experiment/pho_nen_c.yaml` (C trên mô hình nền đóng băng, `train.txt`, trần 50 000 bước,
    val + checkpoint mỗi 5 000 bước, `init_weights` → `~/nen/pho_nen_step=199999.ckpt`; `InitWeights` mở rộng `~`);
    `kiem_thu_lai.py cau_hinh` kiểm thêm config này.
  - 11/11 (rút gọn, người dùng duyệt): trộn phương án (a), `data/ct` dựng bằng awk ở `THUE_MAY.md` 11.7 (train dự án bỏ
    spk 6 × 2 + `train_thu.txt` = 38 986 dòng, val 200; md5 tính ở máy nhà). Ba config bậc thang
    `ct_doi_chung` → `ct_a` → `ct_abc` (bỏ `ct_c`: C riêng đã đo bằng `pho_nen_c`); `ct_abc` khởi tạo từ
    `logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt`. `cau_hinh` kiểm 6 config (A, C, InitWeights, filelist, seed;
    với `--goc-du-lieu`: 5 giọng × 2, val 200). Còn: chạy `cau_hinh` trên máy thuê.
- [ ] **Bước 15. Đo Cổng 3:** chế độ `ct` của `do_moc.sh` (viết 11/11; mức 4, 6 của RQ1 chưa viết): chọn giọng và chỉ ID trên 200 câu val dự án (5 giọng, bỏ spk 6;
  audio mẫu cố định của `speakers.tsv`), zero-shot trên `val_zs`, các mức CFG cho B, độ dài và khoảng ngừng cho C. Viết thêm mức 4
  (hiệu chỉnh log-normal, σ ước lượng trên val theo loại ký hiệu) và mức 6 (oracle: độ dài MAS từ audio thật) của RQ1.
- [ ] **Bước 16. Sẵn sàng thuê máy:** `THUE_MAY.md` mục 11 (cài, đẩy mô hình nền + `da_giong_v2b` + wav đo, dựng lại
  PhoAudiobook và kiểm md5 với `report.txt`, đo B trên mô hình nền, trích độ dài + train C, chạy thử vài trăm bước, 4 bản
  tinh chỉnh, đo, kéo về); chạy thử đầu cuối trên CPU với config `ct`.

## 6. Kiểm thử bắt buộc (bước 4, chạy lại sau mỗi lần sửa mô hình)

1. Tắt nhánh audio mẫu và mọi tỉ lệ bỏ: loss và mel y hệt mốc bước 1.
2. Mask loss: tổng mask bằng độ dài câu trừ 259 khung; đổi mel trong đoạn bị che không làm đổi loss decoder và prior loss.
3. Audio mẫu bị che: đổi nội dung audio mẫu không làm đổi `mu`.
4. Tỉ lệ bỏ đo trên 10 000 lần rút khớp cấu hình (sai lệch dưới 1 điểm phần trăm); lúc `eval()` không bỏ gì.
5. Ba chế độ sinh chạy được, đúng kích thước, chế độ `audio` dùng đúng ID 1023.
6. 50 bước train trên batch giả với cờ bật: loss giảm, không NaN, gradient tới được lớp chiếu audio mẫu.
7. CFG (bước 11): `cfg_w = 1` y hệt không CFG ở `synthesise` và `synthesise_rounded` (3 chế độ × 3 kiểu); `cfg_w = 2` gọi
   estimator gấp đôi, giữ độ dài; `cfg_w = 0` cho đúng mel sinh riêng từ nhánh không điều kiện; đầu vào từng kiểu đúng;
   mô hình tắt cờ chỉ nhận `mu_tb`.
8. A (bước 12): bật cờ chỉ thêm 4 tensor MLP, lớp cuối 0, cùng seed thì tensor gốc y hệt mô hình tắt cờ; khởi tạo 0 thì
   loss y hệt từng bit, sinh 1 câu y hệt, 2 câu chỉ lệch bit cuối; vector giọng đúng cả 8 tổ hợp bỏ; lớp cuối khác 0 thì A
   có tác dụng và a–d của kiểm thử 7 vẫn đạt; `init_weights` nạp mô hình nền đúng, khóa lệch thì dừng; nạp checkpoint có A
   và mô hình nền đúng cờ; 20 bước train: lớp cuối rời 0, lớp đầu có gradient.
9. C (bước 13): bật cờ chỉ thay bộ tất định bằng bộ flow; loss và mẫu không phụ thuộc phần đệm, temperature 0 tất
   định; trên dữ liệu tổng hợp (log độ dài ~ N(μ, 0,6²)) bộ flow khôi phục độ dài trung bình (0,9–1,1) còn bộ tất định
   tốt nhất chỉ 0,835; loss độ dài = loss flow × `trong_so`, gradient chỉ tới bộ flow; `chi_train` chỉ train bộ flow,
   không chạy decoder; sinh 3 chế độ × 2 hàm, CFG, A + C; `init_weights` và nạp checkpoint đúng.

## 7. Cần từ người dùng

- **Không còn bắt buộc** (bước 8 và 10 đã kiểm trên parquet giả, 7/11): tải val và test của PhoAudiobook (khoảng 200 MB)
  bằng token Hugging Face, vào thư mục riêng, để thử `build_pho_nen.py --khao-sat` trên định dạng thật trước khi thuê máy:
  `huggingface-cli download thivux/phoaudiobook --repo-type dataset --include "data/validation-*" "data/test-*" --local-dir data/PhoAudiobook`,
  rồi `python -I matcha_prep/build_pho_nen.py --khao-sat --pho data/PhoAudiobook --out data/matcha/pho_khao_sat_val`.
- **Trước khi dựng dữ liệu trên máy thuê:** kiểm tay 120 câu test (`THUE_MAY.md` mục 4), rồi chạy lại `pho_chuan_bi.py`
  để cập nhật `data/pho/test_loai_tru.tsv`. Ngày 7/11 cả 120 câu vẫn trống cột `ket_qua`.
- **Trên máy thuê:** người dùng chạy các lệnh GPU, theo dõi được tiến độ (tmux).

## 8. Tài liệu liên quan

- `docs/KE_HOACH_KHOA_LUAN.md` mục 6 (thiết kế, dữ liệu, huấn luyện, cổng), mục 3.2 (A, B, C), mục 5 (đánh giá).
- P-Flow, NeurIPS 2023: cách đưa audio mẫu vào text encoder và che loss; dẫn hướng không cần train bằng trung bình `mu` (dùng
  cho B sau này).
- `matcha_prep/QUY_UOC.md` (quy ước, bẫy Hydra `???`), `matcha_prep/THUE_MAY.md` (máy thuê, setup, train).

## 9. Nhật ký

| Ngày | Bước | Kết quả | Còn dở |
|---|---|---|---|
| 7/11 | — | Lập file; kiểm bản clone ở `bd4d90d`, file mô hình còn gốc; MAS chưa biên dịch trên máy người dùng | Bắt đầu bước 1 |
| 7/11 | 1 | Chép 5 file gốc vào overlay (md5 khớp `git show bd4d90d`). `matcha_prep/dung_cay_thu.py` dựng cây thử bằng `git archive` + `symbols_vi` + overlay (`--goc` đưa 5 file về gốc để dựng lại mốc). `kiem_thu_lai.py moc` (Hydra `experiment=da_giong`, 16 ID, MAS numpy đã đối chiếu bản dịch thẳng `core.pyx`): 625 mục gồm trọng số khởi tạo, loss và gradient chế độ train, loss và alignment chế độ eval, mel `synthesise` và `synthesise_rounded` ở temperature 0. Hai lần chạy y hệt từng bit; `so` báo OK | Bước 2 |
| 7/11 | 2 | Khối `audio_mau` trong `configs/model/matcha.yaml` của overlay, `CauHinhAudioMau` trong `matcha_tts.py` (mặc định tắt; checkpoint cũ không có khóa này cũng là tắt). Bật cờ thì kiểm `n_spks > id_rong` và `out_size: null`. `so`: cờ tắt y hệt mốc, cả khi đặt tỉ lệ bỏ 0,9; cây `--goc` cũng y hệt mốc | Bước 3 |
| 7/11 | 3 | `TextEncoder(audio_mau=True)` tạo `audio_mau_proj` (Conv1d 80 → 192) và `doan_emb` (2 × 192) sau mọi lớp gốc. `forward(..., audio_mau, audio_mau_mask)` luôn trả 4 giá trị, thêm `ra_audio_mau = (h, mask)` trên đoạn audio mẫu hoặc `None`; đã sửa 2 nơi gọi (`matcha_tts.py`, `synthesise_rounded`; `app.py` dùng lại hàm này). `kiem --chi 3`: kích thước đúng với 4 câu dài/ngắn; đổi audio mẫu bị che không đổi `mu`, `logw` từng bit ở eval và train; che hết so với không đưa audio mẫu lệch 2,1e-6 (RoPE); gradient tới lớp chiếu khi không che, bằng 0 khi che hết. `so` vẫn y hệt mốc | Bước 4 |
| 7/11 | 4 | `compute_loss(..., loss_mask=None)`: None giữ đúng công thức gốc; có `loss_mask` thì nhân cả dự đoán lẫn đích (khung đệm hết cộng hằng số vào giá trị loss, gradient không đổi). `forward`: `_cat_audio_mau` (cắt ngẫu nhiên cả lúc val), `_rut_bo` (chỉ khi `self.training`), ID rỗng vào bảng ID, decoder nhận `mu` = 0 khi bỏ `mu`, prior loss vẫn dùng `mu` thật; che loss chỉ ở câu **có dùng** audio mẫu (bị bỏ thì tính cả câu); `self.audio_mau_lan_cuoi` ghi các quyết định. `synthesise(..., audio_mau)`: `spks=None` = ID rỗng; `chuan_bi_sinh` dùng chung với công cụ sinh. `on_validation_end` sinh ảnh `id_audio`. `kiem --moc`: cả 6 kiểm thử đạt (1: 3 biến thể cờ tắt y hệt mốc; 2: tổng mask = độ dài − 259, đổi mel đích hoặc dự đoán trong đoạn che không đổi loss decoder (kiểm ở `compute_loss` bằng hook vì estimator thấy cả câu) và prior loss; 4: 50,35 / 19,79 / 10,03 %; 6: loss 4,77 → 4,15 sau 50 bước, 45/50 bước có audio mẫu, gradient tới lớp chiếu) | Bước 5 |
| 7/11 | 5 | `tools_vi/audio_mau.py`: `doc_audio_mau` (soxr VHQ như `build_da_giong.py`, mel của Matcha, khung tiếng nói = năng lượng > p95 − 35 dB, cửa sổ 259 khung nhiều tiếng nói nhất, hòa thì gần giữa vùng có tiếng; `lufs` tùy chọn cho audio tải lên, cần `pyloudnorm`). `synthesise_rounded(..., audio_mau)` (chỉ một bản: `app.py` import từ `synth_checkpoints.py`). `synth_checkpoints.py --che-do` (`id`, `id_audio`, `audio`) `--audio-mau --speakers`, hậu tố thư mục `_idaudio`, `_audio-<tên>`, ghi `audio_mau.tsv`. `app.py`: chọn chế độ, tải lên/thu audio mẫu, `--che-do`, `--audio-mau`. Cột `audio_mau` của `speakers.tsv`: mỗi giọng một câu **train** v2b 6–10 s, hai ASR khớp, không chữ số, similarity cao nhất (anh_khoi `000320`, hong_nhung `001683`, manh_tuan `000910` thuộc bộ thu Chiến tranh, news_01 `000118`, news_02 `000550`, thuyminh `000467`); nên nghe lại. Kiểm: `kiem` test 5 mở rộng (rounded ba chế độ, `doc_audio_mau` trên tín hiệu 44,1 kHz stereo); checkpoint ngẫu nhiên (`kiem_thu_lai.py ckpt`) sinh đủ ba chế độ trên CPU, 6 câu mỗi chế độ; app gọi thẳng hàm nút bấm ba chế độ; checkpoint ghi bằng mã gốc (như v2b) vẫn nạp, chỉ chế độ `id`, chế độ khác báo lỗi rõ. `matcha_demo` thiếu `pyloudnorm` nên audio tải lên chưa chỉnh độ to | Bước 6 |
| 7/11 | 6 | `build_pho_nen.py` (`--khao-sat` chỉ đọc; dựng ba lượt song song theo file, `spawn`: A đọc header + lọc + IPA, B đo độ to trên `--n-mau-lufs 50` mẫu mỗi người, C ghi wav qua `.tmp`). Dùng lại `tu_la`, `AO_GIAC`, `lap_vong`, `norm_for_cer`; tách `do_to_clip`, `he_so_do_to` ra hàm trong `build_da_giong.py` và `khoang_ngung_x` trong `danh_gia.py` (cùng kết quả). Val/test PhoAudiobook không lọc nội dung; PAB-S/PAB-U theo người có mặt trong file train trước lọc. `train_thu.txt` = 8 phút mỗi người PhoAudiobook **cộng toàn bộ train dự án** (Cổng 1 cần chế độ chọn giọng trên val dự án). Thêm `--dinh-dang flac` (cùng mẫu 16-bit; khảo sát in ước tính dung lượng: phần 10–15 s khoảng 140 GB nếu wav). `tao_pho_gia.py` tạo parquet giả cùng định dạng Audio của HF (struct `bytes`, `path`; hai cụm độ dài; câu dính từng bộ lọc). Trên dữ liệu giả: khảo sát ra hai cụm, dấu phẩy/chỗ ngừng 0,98; dựng đúng (72 giữ, đủ 6 lý do loại, 92 wav 22 050 Hz PCM_16, val 5 + 232 câu dự án, ID 100–111); chạy lại: 0 wav ghi mới, md5 filelist/tsv và ID y hệt; dữ liệu có 2 người mới: ID cũ giữ nguyên, người mới nhận 112–113; `--bo-dau-phay` hết dấu phẩy trong IPA; flac đọc được bằng torchaudio | Bước 7 |
| 7/11 | 7 | `configs/data/pho_nen.yaml` (kế thừa `da_giong`, `n_spks` 1024), `configs/experiment/pho_nen.yaml` (bật `audio_mau`, 200 000 bước, val + checkpoint mỗi epoch, tên `pho_nen_{epoch}_{step}`), `pho_nen_thu.yaml` (`train_thu.txt`, 20 000 bước; val và checkpoint theo **bước**, mỗi 4 000 thay cho "khoảng 4 500" để bước 20 000 cũng có checkpoint, vì một epoch chạy thử chỉ khoảng 1 100 bước). `kiem_thu_lai.py cau_hinh --goc-du-lieu`: cả hai config dựng được mô hình (n_spks 1024, ID rỗng 1023, mel stats cố định), datamodule (`setup()` trên bộ giả của bước 6, đọc được một mẫu PhoAudiobook), callback và Trainer CPU (Lightning chấp nhận tổ hợp lịch val/checkpoint), không cần `rootutils` | Bước 8 |
| 7/11 | 8 | `tools_vi/sinh_audio_mau.py --tsv`: câu đích lấy vòng tròn theo người; mỗi câu hai bản cùng seed (`<id>.wav` audio mẫu từ câu khác của cùng người, `<id>_khac.wav` audio mẫu người khác), ghi `_goc/`, `_audio_mau/` (đúng 3 s mô hình nhận, cắt theo khung bắt đầu), `cap.tsv`, `index.tsv`. `--du-an <filelist>` gọi `synth_checkpoints.py --che-do id_audio --copy-synth`. `danh_gia.py --audio-mau`: SECS-WavLM, **so cả hai bản với cùng audio mẫu đúng người** (so mỗi bản với audio mẫu của chính nó thì không phân biệt được mô hình có dùng audio mẫu hay không); bảng: SECS đúng người, người khác, hiệu theo cặp (đạt ≥ 0,10), bám audio mẫu người khác, SECS với audio thật, CER ba loại, và mốc SECS audio thật – audio mẫu. WavLM-large + ECAPA-TDNN của F5-TTS dùng khi có `--wavlm-ecapa wavlm_large_finetune.pth` (cần `f5_tts`, `s3prl`; **chưa chạy thử**: máy người dùng không có checkpoint đó); mặc định `microsoft/wavlm-base-plus-sv`, báo cáo ghi rõ. Kiểm: checkpoint ngẫu nhiên, 5 câu của val_zs giả, môi trường `danh_gia` trên CPU, mô hình đã có trong cache (PhoWhisper-small cho nhanh): ra bảng, hiệu −0,001 (vô nghĩa, đúng với mô hình chưa train); nhánh `--du-an` sinh được 2 câu | Bước 9 |
| 7/11 | 9 | `requirements_rental.txt` thêm `pyarrow==17.0.0`; `requirements_demo.txt` thêm `soxr`, `pyloudnorm` (chỉ ghi, chưa cài vào `matcha_demo`). `setup_rental.sh`: `CHI_CAI=1` (dừng sau bước 3), `LINK_DATA="ten=đường_dẫn"` (liên kết `data/da_giong_v2b` mà filelist `pho_nen` trỏ vào), bước 4 với `DS=pho_nen` gọi `python3 -I build_pho_nen.py` từ `PHO_DIR` và ghi ID vào `speakers_pho.tsv` **của project** (`vi_tts/` bị xóa mỗi lần setup); `DS=pho_nen DATA_DIR=...` vẫn chạy; bước 6 đọc `n_spks` 1024 từ `pho_nen.yaml` (regex có sẵn khớp); bước 8 lấy độ dài từ `metadata.tsv`, thử trên bộ giả: 6 253/6 253 dòng có độ dài, không cần `sf.info`. `bash -n` đạt, vẫn LF; chưa chạy được trên máy này (cần GPU Linux). `THUE_MAY.md` mục 10 (10.0–10.8): kiểm thử CPU trước khi thuê, cấu hình máy (đĩa ≥ 400 GB), đẩy code và `da_giong_v2b`, cài + kiểm thử trên máy thuê, khảo sát 11 file rồi tải hết, dựng + chạy thử CPU/GPU, chạy thử 20 000 bước và đo Cổng 1, huấn luyện trước đo mỗi ~25 000 bước, sao lưu, kéo về trước khi trả máy. `QUY_UOC.md`: `n_spks` 1024, dải ID, ID rỗng, quy ước audio mẫu, filelist `pho_nen` | Bước 10 |
| 7/11 | 10 | `matcha_prep/chay_thu_dau_cuoi.sh` (một lệnh, ~6 phút, CPU, offline, không đụng bản clone): cây như máy thuê (`dung_cay_thu.py --vi-tts`) → `da_giong_v2b` thu nhỏ (12 train + 6 val, có đủ câu audio mẫu của `speakers.tsv`) → parquet giả → `build_pho_nen.py --khao-sat` rồi dựng → `kiem_thu_lai.py dau_cuoi` (Hydra `experiment=pho_nen debug=fdr`, datamodule thật: batch 8 gồm 3 câu dự án + 5 câu PhoAudiobook; Trainer CPU fast_dev_run 1 bước train + 1 batch val, `on_validation_end` sinh ảnh `id_audio`; lưu và nạp lại checkpoint) → `synth_checkpoints.py` ba chế độ (9 wav) → `sinh_audio_mau.py` (val_zs 4 câu × 2 bản; val dự án `id_audio` 6 câu) → `danh_gia.py --audio-mau` (bảng Cổng 1) và chế độ chọn giọng (bảng dự án; `_vocoder` SECS cặp 0,972). **Không lỗi.** Chạy lại `kiem --moc` trên mã cuối: 6/6 đạt; `git status` bản clone như đầu buổi. Bước 8 và 10 kiểm trên dữ liệu PhoAudiobook giả; khảo sát trên parquet thật là việc đầu tiên ở máy thuê (`THUE_MAY.md` 10.3). **Sẵn sàng thuê máy** sau khi người dùng làm mục 7 | Sau huấn luyện trước: A, phần sinh của B, C (mục 1) |
| 8/11 | sau 10 | Khảo sát thật (11 file): tên người trong test có tiền tố `sachnoi-seen-` / `sachnoi-unseen-`, train và val không có, nên PAB-S không khớp train và mọi người test thành PAB-U. Sửa `build_pho_nen.py` (`ten_test`; tách theo nhãn của bộ dữ liệu, không nhãn thì theo có mặt trong train; ID theo tên đã bóc tiền tố; report in nhãn lệch và `PAB-S có ID`); `tao_pho_gia.py` đặt tên test như dữ liệu thật. Dựng lại bộ giả: PAB-S 2 người ID 100 và 101, PAB-U 2 người, lệch 0. Huấn luyện trước chỉ dùng PhoAudiobook (bỏ `--them`, `LINK_DATA`) | Lệnh đo Cổng 1 chế độ chọn giọng trên val PhoAudiobook (`THUE_MAY.md` 10.6 còn trỏ `--du-an` dự án); sửa `synthesise_rounded` cho lớp Matcha gốc; nới dải ID |
| 10/11 | — | Huấn luyện trước xong, chấp nhận mô hình nền `pho_nen_step=199999.ckpt` (kế hoạch chính Phụ lục C). Không chạy thử riêng; checkpoint theo bước; `do_moc.sh` đo val và test (PhoWhisper-large); sửa `danh_gia.py` cho 710 người, `synth_checkpoints.py` chế độ `id` cho mô hình lai | Đợt 2: B, A, C |
| 10/11 | 11 | Viết B (CFG khi sinh) ở 6 file + `do_moc.sh`, kiểm thử 7 trong `kiem_thu_lai.py`. Mới kiểm cú pháp (biên dịch 7 file, `bash -n`) | Chạy kiểm thử 1–7 trên CPU; nghe trên app |
| 10/11 | 11 | Kiểm thử 1–6 đạt; kiểm thử 7 hỏng hai lần vì lỗi của chính bản đối chứng (dựng `mu_y` liền bộ nhớ, trong khi `synthesise` dùng `mu_y` chuyển vị: `randn_like` sinh nhiễu theo bố cục bộ nhớ, và phép trung bình của `mu_tb` cộng theo thứ tự khác nên lệch bit cuối). Sửa: dựng `mu_y` đối chứng theo đúng bố cục của `synthesise`. Kiểm thử 7 đạt; code mô hình không đổi | Nghe trên app (w, kiểu nhánh); đo bằng `do_moc.sh` với `CFG_W`, `CFG_KIEU` ở lần thuê máy tới |
| 10/11 | 11 | Nghe trên app `_demo_nen`, mốc 199 999, temperature 0,3: `w` = 3–4 cải thiện rõ độ giống giọng ở zero-shot. Đóng giai đoạn mô hình nền | Đo B bằng số ở lần thuê máy tới; bước 12 (A) |
| 10/11 | 12 | Viết A: `decoder.py` vào overlay (md5 khớp `git show bd4d90d` trước khi sửa), `flow_matching.py`, `matcha_tts.py`, `synth_checkpoints.py`, `init_weights.py`, `configs/model/matcha.yaml`, `dung_cay_thu.py` (thêm `decoder.py` vào danh sách `--goc`). Kiểm thử 8; tách a–d của kiểm thử 7 thành `_kiem_cfg` để chạy lại trên mô hình có A. Bản khôi phục trước A: `_sao_luu/nen_2026-11-10`. Mới kiểm cú pháp (biên dịch 7 file, đọc YAML) | Chạy kiểm thử 1–8 trên CPU (dựng lại cả hai cây và mốc) |
| 10/11 | 12 | Người dùng chạy trên CPU (dựng lại `cay_goc`, `cay` và mốc): `kiem --moc` 8/8 đạt. A xong về mã | Bước 13 (C); config `ct_*`, đo `ct`, `THUE_MAY.md` cho lần thuê tinh chỉnh |
| 10/11 | 13 | Viết C: `duration_flow.py` (mới), `text_encoder.py`, `matcha_tts.py`, `baselightningmodule.py`, `configs/model/matcha.yaml` (khối `do_dai`), `init_weights.py`, `synth_checkpoints.py`, `sinh_audio_mau.py`, `app.py`; kiểm thử 9. Độ dài đích là MAS tính lúc train, nên không sửa `get_durations_from_trained_model.py`; mức 4 và 6 của RQ1 chuyển sang bước 15. Mới kiểm cú pháp (biên dịch 9 file, đọc YAML, dò tên chưa định nghĩa) | Chạy kiểm thử 1–9 trên CPU |
| 11/11 | 13 | Người dùng chạy trên CPU (dựng lại `cay_goc`, `cay` và mốc): `kiem --moc` 9/9 đạt. C xong về mã | Bước 14–16; thuê máy |
| 11/11 | 14 | `configs/experiment/pho_nen_c.yaml`; `init_weights.py` mở rộng `~` trong `ckpt_path`; `cau_hinh` kiểm thêm `pho_nen_c` (chỉ bộ flow cần gradient, đúng một `InitWeights` trỏ mô hình nền). Mới kiểm cú pháp và đọc YAML | Chạy `cau_hinh` trên máy thuê; filelist trộn + `ct_*` sau khi người dùng duyệt tỉ lệ |
| 11/11 | 14–15 | `ct_doi_chung.yaml`, `ct_a.yaml`, `ct_abc.yaml`; `cau_hinh` thành bảng 6 config, kiểm thêm A, seed, thành phần `data/ct`; `do_moc.sh ct` (zero-shot `val_zs` → `listen_ct_zs`, chọn giọng + chỉ ID trên `data/ct/filelists/val.txt` với `speakers.tsv` → `listen_ct_val`, tâm giọng từ `da_giong_v2b`); `chon_giong` nhận thêm thư mục dữ liệu. thuyminh `trang_thai = bo`. Mới kiểm cú pháp (`ast`, `bash -n`), chưa chạy Hydra | `cau_hinh` trên máy thuê; train theo `THUE_MAY.md` 11.7 |

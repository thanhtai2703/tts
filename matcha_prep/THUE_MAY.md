# Matcha-TTS đa giọng: dữ liệu v2 (PhoAudiobook) → train v2 → v2b

Quy trình đang dùng, từ audio gốc tới mô hình tốt nhất hiện tại **v2b**
(`runs/matcha_da_giong_v2b/checkpoints/v2b_epoch=049.ckpt`). Mô hình nền lai ID + audio mẫu trên PhoAudiobook: mục 10. Tinh chỉnh A, B, C từ mô hình nền (Cổng 3): mục 11. Tinh chỉnh vocoder HiFi-GAN cho 5 giọng web: mục 12. Giai đoạn C của `docs/KE_HOACH_KHOA_LUAN.md` mục 3.7 (v2, 2b): mục 13; danh sách bước để làm theo (đo zero-shot ở nhà, train tiếp mô hình nền, v2, 2b): mục 14. Kế hoạch, kết quả và số liệu:
`docs/KE_HOACH_KHOA_LUAN.md` (số liệu v2b ở Phụ lục A); quy ước dữ liệu: `QUY_UOC.md`. Bản đầy đủ cũ của runbook này (gồm v1 và
thí điểm A/B, không chạy): `_luu_tru/tai_lieu_cu/THUE_MAY_day_du_2026-10-24.md`.

Mọi lệnh chuyển file dùng **rsync chạy trong WSL Ubuntu** trên máy bạn. Bước dùng GPU chạy trên máy thuê (V100 32 GB)
hoặc Colab, trong tmux.

| ID  | Giọng      | Phong cách | Audio gốc        | Train v2 | Train v2b | Ghi chú                                                          |
| --- | ---------- | ---------- | ---------------- | -------- | --------- | ---------------------------------------------------------------- |
| 0   | anh_khoi   | Audiobook  | 3,2 giờ          | 2,25     | 2,24      |                                                                  |
| 1   | hong_nhung | Audiobook  | 7,7 giờ          | 3,00     | 5,45      | 2 bộ thu (tập 1–4; Người hàng xóm)                               |
| 2   | manh_tuan  | Audiobook  | 10,7 giờ         | 3,00     | 4,97      | 2 bộ thu (Đàn Hương; Chiến tranh)                                |
| 3   | news_01    | News       | 11,1 giờ (chung) | 3,00     | 3,00      | 60 video cùng kênh, 1–3 người dẫn mỗi video                      |
| 4   | news_02    | News       |                  | 2,67     | 2,65      |                                                                  |
| 6   | thuyminh   | Podcast    | 8,6 giờ          | 0,85     | 0,84      | có khách mời; bỏ tập iPoiiEbFgkA (người nói chính là người khác) |

ID 5 (`news_03`) đã bỏ (`trang_thai = bo`), chỉ dùng làm mẫu "người khác" khi gán giọng; không cấp lại.

| File                                                                                              | Việc                                                                                                                                              |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pho_chuan_bi.py` (+ `bo_thu.tsv`, `loai_file.tsv`)                                               | máy bạn: manifest file gốc → giọng, clip mẫu ECAPA theo bộ thu, danh sách câu test cần loại (theo nội dung + thời gian), clip test cho Whisper-v3 |
| `pho_b3_whisper.py`, `colab_b3_whisper.ipynb`                                                     | Whisper-large-v3 + dấu thời gian trên file dài                                                                                                    |
| `pho_b6_gan_giong.py`                                                                             | ECAPA gán giọng cho từng đoạn (tâm theo bộ thu, ngưỡng theo độ dài đoạn)                                                                          |
| `pho_b4_ghep.py`                                                                                  | ghép đoạn liền nhau cùng giọng thành mẫu 5–15 s, cắt lặng, thêm dấu phẩy ở ranh giới đoạn                                                         |
| `asr_processed.py`                                                                                | PhoWhisper-large (ASR thứ hai); Whisper-v3 cho 120 câu test                                                                                       |
| `build_da_giong.py`                                                                               | đối chiếu hai ASR, lọc, IPA, −20 LUFS, val, giới hạn giờ/giọng → bộ dữ liệu Matcha                                                                |
| `test_sach_v3.py`                                                                                 | máy bạn: bảng nghe kiểm tra 120 câu test → `test_sach_v3.{txt,tsv}`                                                                               |
| `setup_rental.sh`                                                                                 | cài Matcha, dựng dữ liệu (`DS`, `BUILD_ARGS`, `DATA_DIR`), kiểm tra, chạy thử CPU + GPU                                                           |
| `configs/{data,experiment}/da_giong_v2.yaml`, `da_giong_v2b.yaml`                                 | v2 từ đầu 150 epoch; v2b train tiếp 50 epoch từ v2 mốc 149                                                                                        |
| `tools_vi/synth_checkpoints.py`, `danh_gia.py`, `tools_vi/xuat_tensorboard.py`, `tools_vi/app.py` | sinh câu, đo số liệu, loss theo epoch, demo                                                                                                       |

Thời gian đã đo trên V100: Whisper-v3 ~14 lần thời gian thực với 3 tiến trình · gán giọng + ghép + PhoWhisper ~1 giờ ·
cài đặt 20–30 phút · v2 150 epoch ≈ 5,3 giờ (1,18 it/s) · v2b 50 epoch ≈ 2,3 giờ.

---

## 1. Thuê máy và kết nối

| Thứ          | Nên chọn                          | Vì sao                                                                        |
| ------------ | --------------------------------- | ----------------------------------------------------------------------------- |
| GPU          | V100 32 GB (đã dùng) hoặc ≥ 24 GB | batch 32 với mẫu dài tới 15,6 s đã chạy thử trên V100 32 GB                   |
| vCPU, RAM    | ≥ 8 vCPU, ≥ 32 GB                 | mel tính trên CPU trong worker; MAS chạy 1 luồng CPU mỗi batch                |
| Đĩa          | ≥ 80 GB (mục 10: ≥ 400 GB)        | Raw 10,6 + Processed_v2 + bộ dựng + 2 môi trường + 3 mô hình ASR + checkpoint |
| Hệ điều hành | Ubuntu, Python 3.10 hoặc 3.11     | numpy 1.24.3 để build MAS không có bản cho 3.12+                              |
| Driver       | `nvidia-smi` báo CUDA 12.x        | PyTorch cu124                                                                 |
| Kiểu thuê    | on-demand, không spot             |                                                                               |

WSL dùng khóa SSH riêng (`~/.ssh/id_ed25519` trong Ubuntu), khác khóa trong `C:/Users/taith/.ssh`: khai báo **khóa của
WSL** với nhà cung cấp trước khi tạo máy. Mỗi phiên terminal WSL:

```bash
PORT=<port>; HOST=root@<ip>
cd /mnt/e/Research/Final
ssh -p $PORT $HOST 'apt-get update -qq && apt-get install -y -qq rsync tmux python3.10-venv; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; python3.10 --version; df -h ~ | tail -1; nproc; free -g | sed -n 2p'
rsync -avhP -e "ssh -p $PORT" --exclude __pycache__ matcha_prep pipeline $HOST:~/vi-style-tts/
```

Báo `$'\r': command not found` khi chạy `.sh`: `sed -i 's/\r$//' ~/vi-style-tts/matcha_prep/setup_rental.sh`.

## 2. Môi trường ASR `~/asr` (máy thuê)

Riêng với Matcha vì Matcha ghim `huggingface-hub==0.25.2`. Dùng cho Whisper-v3, ECAPA, PhoWhisper và `danh_gia.py`.

```bash
python3.10 -m venv ~/asr && source ~/asr/bin/activate
pip install -q torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers==4.46.3 speechbrain==1.1.1 soundfile==0.12.1 scipy==1.13.1 numpy==1.26.4 PyYAML==6.0.2 packaging
```

## 3. Xử lý dữ liệu theo PhoAudiobook

Đối chiếu từng bước với bài báo (arXiv 2506.01322, mục 2.1) và lý do mỗi chỗ khác: `docs/KE_HOACH_KHOA_LUAN.md` Phụ lục B.
Audio gốc `data/Raw/{Audiobook,Podcast,news}` đã qua Demucs.

### 3.0 Máy bạn: chuẩn bị

```bash
# E:\Research\Final, môi trường có soundfile
python matcha_prep/pho_chuan_bi.py
```

Phải thấy: 83 file gốc = 40,0 giờ (84 file trừ `thuyminh / iPoiiEbFgkA` trong `loai_file.tsv`), clip mẫu giọng chọn
riêng mỗi bộ thu (`bo_thu.tsv`), `câu test cố định cần loại trừ: 120 dòng`, 120 clip test → `data/pho/test_asr/`.

Clip mẫu kèm bảng nghe `data/pho/mau_giong/_nghe.csv`: nghe clip mẫu của giọng có độ giống thấp (thuyminh lẫn một người nữ
khác) và ghi `ket_qua = khac` cho clip không phải người đó; b6 bỏ clip `khac` khỏi tâm giọng và dùng làm mẫu "người khác".
Sửa `bo_thu.tsv` / `loai_file.tsv` / `_nghe.csv` thì chạy lại lệnh trên và đẩy lại `data/pho`.

### 3.1 Đẩy lên (WSL, mỗi lệnh rsync một cửa sổ, chạy song song; ngắt thì chạy lại đúng lệnh)

```bash
tail -n +2 data/pho/manifest.tsv | cut -f1 | sed 's/$/.wav/' > /tmp/raw_all.txt
for d in Audiobook/anh_khoi Audiobook/hong_nhung Audiobook/manh_tuan Podcast/thuy_minh news; do
  grep "^$d/" /tmp/raw_all.txt > "/tmp/raw_${d##*/}.txt"; done
wc -l /tmp/raw_*.txt
rsync -avhP -e "ssh -p $PORT" data/pho $HOST:~/
rsync -avh --delete -e "ssh -p $PORT" data/pho/mau_giong/ $HOST:~/pho/mau_giong/   # --delete chỉ ở đây: clip mẫu của lần chọn cũ phải mất
```

Năm cửa sổ WSL (đặt lại `PORT`, `HOST`, `cd /mnt/e/Research/Final` trước):

```bash
rsync -avhP --partial --files-from=/tmp/raw_anh_khoi.txt   -e "ssh -p $PORT" data/Raw/ $HOST:~/Raw/    # 0,94 GB
rsync -avhP --partial --files-from=/tmp/raw_hong_nhung.txt -e "ssh -p $PORT" data/Raw/ $HOST:~/Raw/    # 2,29 GB
rsync -avhP --partial --files-from=/tmp/raw_manh_tuan.txt  -e "ssh -p $PORT" data/Raw/ $HOST:~/Raw/    # 3,18 GB
rsync -avhP --partial --files-from=/tmp/raw_thuy_minh.txt  -e "ssh -p $PORT" data/Raw/ $HOST:~/Raw/    # 2,55 GB
rsync -avhP --partial --files-from=/tmp/raw_news.txt       -e "ssh -p $PORT" data/Raw/ $HOST:~/Raw/    # 1,63 GB
```

`--partial` giữ phần đã nhận dưới đúng tên file gốc: chỉ chạy b3 cho toàn bộ khi cả năm lệnh đã kết thúc bình thường.

### 3.2 Whisper-large-v3 (tmux `xu_ly`, môi trường `~/asr`)

Đã có `data/pho/asr_v3/` (84 file, kéo về từ lần chạy 18/10) thì b3 bỏ qua mọi file đã có: chỉ cần từ 3.3.

```bash
tmux -u new -s xu_ly
source ~/asr/bin/activate && cd ~/vi-style-tts
FID=$(sed -n 2p ~/pho/manifest.tsv | cut -f1)
python3 matcha_prep/pho_b3_whisper.py --raw ~/Raw --pho ~/pho --chi "$FID"     # thử 1 file trước
head -n 5 ~/pho/asr_v3/"$FID".jsonl          # câu tiếng Việt đúng, mốc thời gian tăng dần
# văn bản Whisper-v3 cho 120 câu test (1–2 phút; tin tức ~11 token/giây nên nới trần token)
python3 matcha_prep/asr_processed.py --processed ~/pho/test_asr --model openai/whisper-large-v3 --max-new-tokens 224
```

Một tiến trình chỉ đạt ~8 lần thời gian thực (GPU gần như rảnh). Chạy ba cửa sổ tmux (`b3_0`, `b3_1`, `b3_2`), mỗi cửa
sổ `source ~/asr/bin/activate && cd ~/vi-style-tts` rồi
`python3 matcha_prep/pho_b3_whisper.py --raw ~/Raw --pho ~/pho --phan I/3` với I = 0, 1, 2 (~4 GB VRAM mỗi tiến trình).
Xong khi cả ba in `[XONG]` và `find ~/pho/asr_v3 -name '*.jsonl' | wc -l` ra đủ số file của manifest. Bị ngắt: chạy lại,
file đã xong được bỏ qua.

Hoặc chạy trên Colab: `matcha_prep/colab_b3_whisper.ipynb` (b3 + Whisper-v3 cho 120 câu test). Đưa lên Drive bằng Google
Drive for desktop (PowerShell, sau 3.0; cần Drive trống ≥ 11 GB):

```powershell
$dich = "G:\My Drive\vi-tts"     # đổi G: nếu Drive for desktop dùng ổ khác
robocopy E:\Research\Final\matcha_prep "$dich\code\matcha_prep" /E /XD __pycache__
robocopy E:\Research\Final\pipeline "$dich\code\pipeline" /E /XD __pycache__
robocopy E:\Research\Final\data\pho "$dich\pho" /E
foreach ($tm in "Audiobook\anh_khoi", "Audiobook\hong_nhung", "Audiobook\manh_tuan", "Podcast\thuy_minh", "news") {
  robocopy "E:\Research\Final\data\Raw\$tm" "$dich\Raw\$tm" /E }
```

Đừng đặt biến vòng lặp trùng tên biến đích (PowerShell không phân biệt hoa/thường: `$d` ghi đè `$D`). Mỗi lần robocopy,
dòng `Dest :` phải bắt đầu bằng `G:\My Drive\vi-tts\Raw\`.

Kéo văn bản test về máy bạn để làm bước 4 trong lúc chờ:
`rsync -avh --mkpath -e "ssh -p $PORT" $HOST:~/pho/test_asr/_asr/ /mnt/e/Research/Final/data/pho/test_asr/_asr/`

### 3.3 Gán giọng (b6) → 3.4 ghép (b4) → PhoWhisper

```bash
cd ~/vi-style-tts && source ~/asr/bin/activate
python3 matcha_prep/pho_b6_gan_giong.py --raw ~/Raw --pho ~/pho                     # ~10–20 phút
python3 matcha_prep/pho_b4_ghep.py --raw ~/Raw --pho ~/pho --out ~/Processed_v2     # CPU, ~10–20 phút
python3 matcha_prep/asr_processed.py --processed ~/Processed_v2 --batch-size 32 --max-new-tokens 224   # ~20–40 phút
```

`--max-new-tokens 224`: mẫu tin tức 15 s cần ~165 token; trần mặc định 160 cắt cụt văn bản PhoWhisper, rồi bước lọc
hai ASR loại oan các mẫu đó.

| Đọc ở                                                      | Ổn (lần chạy 18/10)                                                                                      | Không ổn → làm gì                                                                 |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Bảng tâm giọng của b6 (mỗi giọng/bộ thu, mỗi độ dài 1–5 s) | ngưỡng theo `của mình p5`; `<- theo người khác` chỉ ở độ dài ngắn                                        | Nhiều dòng `<- theo người khác` ở ≥ 2 s: nghe gói dưới, đánh dấu thêm clip `khac` |
| Bảng cuối của b6: tỉ lệ được gán theo bộ thu               | anh_khoi 87 %, hong_nhung 87–90 %, Chiến tranh 80 %, Đàn Hương 67 %; podcast thấp là bình thường (khách) | Sách nói thấp hẳn: nghe đoạn bị loại; đúng người thì báo lại trước khi hạ ngưỡng  |
| `~/Processed_v2/_bao_cao_ghep.txt`                         | 7 831 mẫu, 24,3 giờ                                                                                      | Nhiều `bỏ: ngắn` (ngừng giữa các câu > 3 s): thử `--max-ho 4`                     |

Gói nghe kiểm tra gán giọng (10 mẫu/giọng, kèm `clips.csv` để đọc `text_v3`):

```bash
for d in ~/Processed_v2/*/*/; do g=$(basename "$d"); mkdir -p ~/nghe_v2/giong/$g; cp "$d/clips.csv" ~/nghe_v2/giong/$g/
  ls "$d/wavs" | shuf -n 10 --random-source=<(yes) | xargs -I{} cp "$d/wavs/{}" ~/nghe_v2/giong/$g/; done
# WSL: rsync -avhP --mkpath -e "ssh -p $PORT" $HOST:~/nghe_v2/ /mnt/e/Research/Final/data/_nghe/v2/
```

### 3.5 Dựng `data/da_giong_v2` (cài Matcha cùng lúc)

Setup build lại MAS nên **không chạy khi đang có lần train nào**. Lượt 1 chưa lọc theo độ lệch hai ASR, để xem bảng giờ
giữ lại theo ngưỡng:

```bash
DS=da_giong_v2 PROCESSED=~/Processed_v2 SKIP_SMOKE=1 \
BUILD_ARGS="--van-ban v3 --chon-val deu --n-test 0 --max-tu-la 2 --loai-tru-test $HOME/pho/test_loai_tru.tsv" \
  bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_v2.log
sed -n '/giờ giữ lại theo ngưỡng CER/,/^$/p' ~/Matcha-TTS/data/da_giong_v2/report.txt
```

Ngưỡng đã chốt (18/10): CER hai ASR ≤ 0,10 (CER = 0 như PhoAudiobook chỉ giữ 2,7 / 21,5 giờ), tối đa 2 từ nước ngoài mỗi
mẫu. Lượt 2 lọc thật và chạy thử GPU với 320 mẫu dài nhất:

```bash
rm -rf ~/Matcha-TTS/data/da_giong_v2
DS=da_giong_v2 PROCESSED=~/Processed_v2 \
BUILD_ARGS="--van-ban v3 --chon-val deu --n-test 0 --max-tu-la 2 --loai-tru-test $HOME/pho/test_loai_tru.tsv --max-cer-2asr 0.10" \
  bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee -a ~/setup_v2.log
```

| Trong `data/da_giong_v2/report.txt` | Kết quả 18/10                                                                                 |
| ----------------------------------- | --------------------------------------------------------------------------------------------- |
| train / val                         | 4 763 / 232 mẫu = 14,74 / 0,74 giờ; md5 train `fcf38280…`, val `70108d0c…`                    |
| `dấu câu trong IPA train`           | nhiều `,` và `.` (mật độ dấu câu ≈ mật độ khoảng ngừng đo trên audio)                         |
| rò rỉ test                          | 0: mẫu trùng nội dung **hoặc** chồng thời gian (dù chỉ một phần) với 120 câu test đều bị loại |
| bước 8 của setup                    | 320 mẫu dài nhất (15,6 s), batch 32, không `CUDA out of memory`                               |

Kéo về (không kéo wav): `rsync -avh --mkpath --exclude wavs -e "ssh -p $PORT" $HOST:~/Matcha-TTS/data/da_giong_v2/ /mnt/e/Research/Final/data/matcha/da_giong_v2/`

## 4. Tập test: nghe kiểm tra 120 câu (máy bạn, ~1 giờ) — chưa làm

PhoAudiobook: "manually inspect each audio sample and its corresponding transcription". 120 câu `test_sach` cố định (nằm
trong val/test của v1, không chồng audio với train/val của v2/v2b). Văn bản lấy từ Whisper-large-v3 (cùng nguồn, cùng kiểu
dấu câu với văn bản train), rồi nghe kiểm tra tay. Cần `data/pho/test_asr/_asr/whisper-large-v3.jsonl` (3.2, đã có).

```powershell
# E:\Research\Final — điền văn bản Whisper-v3 vào bảng nghe (đóng Excel trước)
python matcha_prep/test_sach_v3.py dien
```

Mở `data/_nghe/test_sach/kiem_tra_test_sach.csv` bằng Excel; wav ở `data/_nghe/test_sach/wavs/` (số đầu tên file = cột
`stt`). Mỗi dòng: nghe, sửa `van_ban_dung` cho đúng lời đọc, điền `ket_qua`:

| `ket_qua` | Khi nào                                                                                                                                                                                                                                                                                                   |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ok`      | đúng hết, không sửa gì                                                                                                                                                                                                                                                                                    |
| `sua`     | đã sửa ít nhất một chữ hoặc một dấu câu                                                                                                                                                                                                                                                                   |
| `bo`      | bỏ câu, ghi lý do ở `ghi_chu`: tên/từ nước ngoài hoặc viết tắt đọc từng chữ cái; không đúng giọng, người khác chen vào, nhạc hay tiếng ồn lớn; mất chữ đầu/cuối, đọc vấp, lặp; câu chào mở/kết chương trình; nghe không chắc từng chữ. Câu stt 118–120 (thuyminh, tập iPoiiEbFgkA) gần như chắc chắn `bo` |

- Chữ: đúng từng chữ người đọc nói. Cột `cer_2asr` > 0 là chỗ Whisper-v3 và PhoWhisper (cột `asr`) nghe khác nhau: nghe kỹ.
- Dấu câu: giữ như Whisper-v3 ghi; chỉ sửa khi sai rõ ràng. Không thêm dấu phẩy chỉ vì nghe thấy người đọc ngừng.
- Lưu: File → Save As → **CSV UTF-8 (Comma delimited)**, giữ tên file (bản "CSV (Comma delimited)" mất dấu tiếng Việt).

```powershell
python matcha_prep/test_sach_v3.py ap     # báo lỗi thì sửa đúng dòng được chỉ ra rồi chạy lại
python matcha_prep/pho_chuan_bi.py        # cập nhật data/pho/test_loai_tru.tsv
```

`ap` ghi `data/matcha/da_giong/filelists/test_sach_v3.{txt,tsv}`, in bảng ok/sua/bo theo giọng và số câu mỗi ASR sai so
với bản đã kiểm tra (đưa vào báo cáo), liệt kê câu còn chữ số kèm cách đọc tự động (khác lời đọc thì viết số thành chữ
trong `van_ban_dung` rồi chạy lại). Mỗi giọng còn dưới 15 câu thì báo lại trước khi đo. Chép hai file `test_sach_v3.*`
vào `<Matcha-TTS>/data/da_giong/filelists/` (máy bạn) hoặc `~/v1/da_giong/filelists/` (máy thuê) trước bước 7.

## 5. Train v2 (máy thuê, tmux, từ đầu 150 epoch)

Mọi lệnh `python3` chạy sau `cd ~/Matcha-TTS && source .venv/bin/activate` (mỗi cửa sổ tmux mới).

```bash
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=da_giong_v2
```

Không nối `| tee` (RichProgressBar chỉ vẽ khi đầu ra là terminal; log ở `logs/da_giong_v2/train.log`). Thoát tmux mà
train vẫn chạy: `Ctrl+b` rồi `d`; vào lại `tmux attach -t train`. Bị ngắt:
`python3 matcha/train.py experiment=da_giong_v2 ckpt_path=logs/da_giong_v2/checkpoints/last.ckpt`.

Mốc `checkpoint_epoch=009.ckpt`, `019`, … ghi sau validation ở epoch chia hết cho 10; `last.ckpt` mỗi 5 epoch (ghi đè).
`nvidia-smi -l 5` báo GPU-Util thường xuyên dưới 60 % là CPU đang kìm → tăng `data.num_workers` (≤ số vCPU).

Theo dõi bằng TensorBoard, môi trường riêng (setuptools mới đã bỏ `pkg_resources`; không cài vào `.venv` khi đang train):

```bash
python3.10 -m venv ~/tb && ~/tb/bin/pip install -q "tensorboard==2.18.0" "setuptools<81"
~/tb/bin/tensorboard --logdir ~/Matcha-TTS/logs/da_giong_v2/tensorboard --port 6006
# WSL, giữ cửa sổ mở, rồi mở http://localhost:6006
ssh -p $PORT -N -L 6006:localhost:6006 $HOST
```

| Nhìn vào                                      | Bình thường                                           | Bất thường → làm gì                                        |
| --------------------------------------------- | ----------------------------------------------------- | ---------------------------------------------------------- |
| IMAGES `alignment/0`, `alignment/1`           | thành đường chéo rõ trong ~20 epoch đầu               | vẫn nhòe sau epoch 30 → dừng; text và audio có thể lệch    |
| `sub_loss/train_dur_loss`, `train_prior_loss` | giảm nhanh rồi phẳng                                  | tăng lại hoặc `nan` → dừng, xem `grad_norm/*`              |
| `sub_loss/val_*`                              | đi theo train (v2: val 1,84 / train 1,86 ở epoch 149) | val tăng khi train vẫn giảm → học thuộc; chọn mốc trước đó |

Sao lưu định kỳ (WSL, cửa sổ riêng):

```bash
while true; do
  rsync -ahP --partial --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/logs/da_giong_v2/checkpoints/ /mnt/e/Research/Final/runs/matcha_da_giong_v2/checkpoints/
  date; sleep 1800
done
```

Nghe nhanh trong lúc train (cửa sổ tmux khác, dùng chung GPU):
`python3 tools_vi/synth_checkpoints.py --ckpt "logs/da_giong_v2/checkpoints/checkpoint_epoch=*.ckpt" --filelist data/da_giong_v2/filelists/val.txt --n-moi-giong 3 --temperature 0.3 --out listen_da_giong_v2`

## 6. v2b: thêm dữ liệu cho hong_nhung và manh_tuan, train tiếp từ v2 mốc 149

hong_nhung 3,00 → 5,45 giờ, manh_tuan 3,00 → 4,97 giờ (dữ liệu đã xử lý bị bỏ vì giới hạn 3 giờ:
`--toi-da-gio-giong hong_nhung=0,manh_tuan=0`). 4 giọng còn lại, val và các mẫu bị loại vì trùng test giữ nguyên từng mẫu
(cùng bộ sinh số ngẫu nhiên đi qua mọi giọng) → làm đối chứng.

### 6.1 Máy bạn (CPU): ghép lại mẫu, dựng `da_giong_v2b`

Môi trường riêng, cùng phiên bản thư viện với máy thuê (số liệu và wav khớp v2):

```powershell
conda create -n dung_du_lieu python=3.10 -y
conda activate dung_du_lieu
pip install numpy==1.26.4 scipy==1.13.1 soundfile==0.12.1 soxr==0.5.0.post1 pyloudnorm==0.1.1 phonemizer==3.4.0 espeakng-loader==0.2.4 PyYAML==6.0.2
cd E:\Research\Final
python matcha_prep/pho_b4_ghep.py --raw data/Raw --pho data/pho --out data/Processed_v2
```

Ghép lại phải ra đúng các mẫu của máy thuê (cùng `start`, `end`, `duration`, `text_v3` với `clips.csv` sao lưu ở
`data/_Processed_v2_may_thue`), thì kết quả PhoWhisper đã kéo về mới dùng được. Đúng thì dựng (chép bộ v2 sang trước để
dùng lại wav đã có: cùng hệ số độ to thì không ghi lại):

```powershell
robocopy E:\Research\Matcha-TTS\data\da_giong_v2 E:\Research\Matcha-TTS\data\da_giong_v2b /E
python matcha_prep/build_da_giong.py --processed data/Processed_v2 --asr data/Processed_v2/_asr/PhoWhisper-large.jsonl --out E:/Research/Matcha-TTS/data/da_giong_v2b --wav-prefix data/da_giong_v2b/wavs --van-ban v3 --chon-val deu --n-test 0 --max-tu-la 2 --max-cer-2asr 0.10 --loai-tru-test data/pho/test_loai_tru.tsv --toi-da-gio-giong hong_nhung=0,manh_tuan=0
```

Phải thấy `wav: ghi mới` khoảng 1 423 (737 + 686 mẫu thêm). Ghi mới gần hết thì hệ số độ to đã khác v2 → dừng, kiểm tra
phiên bản thư viện. Trước khi thuê máy: 4 giọng đối chứng và val trùng v2 từng dòng, rò rỉ test = 0. Kết quả 20/10:
train / val 6 186 / 232 mẫu = 19,15 / 0,74 giờ.

### 6.2 Máy thuê: train tiếp

```bash
# WSL
cd /mnt/e/Research/Final
rsync -avhP -e "ssh -p $PORT" --exclude __pycache__ matcha_prep pipeline $HOST:~/vi-style-tts/
rsync -avhP --partial -e "ssh -p $PORT" /mnt/e/Research/Matcha-TTS/data/da_giong_v2b/ $HOST:~/da_giong_v2b/
rsync -avhP --mkpath -e "ssh -p $PORT" "runs/matcha_da_giong_v2/checkpoints/checkpoint_epoch=149.ckpt" $HOST:~/v2/
# máy thuê
DS=da_giong_v2b DATA_DIR=~/da_giong_v2b SKIP_SMOKE=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_v2b.log
cd ~/Matcha-TTS && source .venv/bin/activate
mkdir -p logs/da_giong_v2/checkpoints && cp ~/v2/checkpoint_epoch=149.ckpt logs/da_giong_v2/checkpoints/
tmux -u new -s train
python3 matcha/train.py experiment=da_giong_v2b
```

Checkpoint chỉ đặt vào `logs/` SAU setup (setup clone Matcha vào `~/Matcha-TTS`, thư mục phải chưa tồn tại). Đầu log phải
có `[InitWeights] ... checkpoint_epoch=149.ckpt`. Mốc `logs/da_giong_v2b/checkpoints/v2b_epoch=009 … 049.ckpt`.

## 7. Đo số liệu cho báo cáo

Đã có (`docs/KE_HOACH_KHOA_LUAN.md` Phụ lục A): v2 mốc 149 so với v2b mốc 049 trên 232 câu val
(`listen_v2_v2b/danh_gia/`). Còn lại: đo chính thức trên tập test đã kiểm tra tay (bước 4). Chạy được trên máy thuê, hoặc
trên máy bạn từ `E:\Research\Matcha-TTS` (môi trường Matcha để sinh, môi trường ASR riêng để đo). Hai mốc tham chiếu luôn
đi kèm: audio thật (`_goc`) và mel thật → HiFi-GAN (`_vocoder`), để tách lỗi vocoder khỏi lỗi Matcha.

| TN  | Câu hỏi                                               | Ra bảng / hình                                                  | Nguồn                                                                                |
| --- | ----------------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| 1   | Dữ liệu có gì, lọc bỏ bao nhiêu, vì sao               | Bảng theo giọng; lượng dữ liệu qua từng bước                    | `data/matcha/da_giong_v2*/report.txt`, `_bao_cao_ghep.txt`, `gan_giong/_bao_cao.txt` |
| 2   | Train tốn bao nhiêu, hội tụ ra sao                    | Loss train/val theo epoch; giờ GPU                              | `xuat_tensorboard.py` trên `runs/matcha_da_giong_v2{,b}/tensorboard`                 |
| 4   | Giữ được 6 giọng không, so với v1 (**kết quả chính**) | Bảng theo giọng, theo phong cách; ma trận nhầm lẫn              | `listen_test/danh_gia/bao_cao.md`                                                    |
| 5   | Lựa chọn lúc suy luận ảnh hưởng thế nào               | số bước ODE, temperature, ceil ↔ round, length_scale theo giọng | cùng `listen_test`                                                                   |
| 6   | Giọng do ID điều khiển hay do nội dung câu            | Ma trận khi cùng câu đọc bằng 6 giọng                           | `listen_cheo/danh_gia/`                                                              |
| 7   | Người nghe đánh giá thế nào (tùy chọn)                | MOS 1–5, bài nhận dạng giọng                                    | wav đã sinh ở TN4–TN6                                                                |

Chỉ còn mốc cuối của mỗi lần train (v1 `149_slim`, v2 `149`, v2b `049`); các mốc giữa đã xóa 24/10, nên không còn bảng
"số đo theo epoch". Lệnh dưới viết theo đường dẫn máy thuê. Trên máy thuê: đặt checkpoint vào
`logs/da_giong{,_v2,_v2b}/checkpoints/`; dữ liệu v1 (`data/da_giong`, chỉ các wav trong train/val/test_sach, 2,45 GB) đẩy
từ `E:/Research/Matcha-TTS/data/da_giong` lên `~/v1/da_giong` rồi `ln -sfn ~/v1/da_giong ~/Matcha-TTS/data/da_giong`.
Trên máy bạn: chạy từ `E:/Research/Matcha-TTS`, thay `~/Matcha-TTS` bằng `E:/Research/Matcha-TTS`, `~/vi-style-tts` bằng
`E:/Research/Final`, và `--ckpt` trỏ vào `E:/Research/Final/runs/matcha_da_giong{,_v2,_v2b}/checkpoints/`.

### TN4: v1, v2, v2b trên tập test

v1 train trên transcript không dấu phẩy nên nhận câu đã bỏ `, ; :` (`--chi-dau-cham`, thư mục kết quả có hậu tố `_cham`);
v2, v2b nhận đủ dấu câu. Cùng temperature 0,3.

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
F=data/da_giong/filelists/test_sach_v3.txt
python3 tools_vi/synth_checkpoints.py --filelist $F --n-moi-giong 20 --copy-synth --temperature 0.3 --chi-dau-cham --out listen_test \
  --ckpt logs/da_giong/checkpoints/checkpoint_epoch=149_slim.ckpt
python3 tools_vi/synth_checkpoints.py --filelist $F --n-moi-giong 20 --copy-synth --temperature 0.3 --out listen_test \
  --ckpt logs/da_giong_v2/checkpoints/checkpoint_epoch=149.ckpt "logs/da_giong_v2b/checkpoints/v2b_epoch=049.ckpt"
deactivate; source ~/asr/bin/activate
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --listen ~/Matcha-TTS/listen_test --data ~/Matcha-TTS/data/da_giong \
  --tham-chieu ~/Matcha-TTS/data/da_giong/filelists/test_sach_v3.tsv --chon v2b_epoch049_round_t0.3
```

Số theo giọng của mọi điều kiện nằm trong `theo_giong.tsv`; bảng markdown của điều kiện khác: chép `bao_cao.md` ra tên khác
rồi chạy lại lệnh cuối với `--chon <tên thư mục>` (đặc trưng đã lưu đệm, vài giây).

### TN5: chỉ suy luận, trên v2b

Cấu hình khác mặc định được ghi vào tên thư mục (`_s4`, `_t1`, `_lsgiong`, không có `_round` = ceil), nên `danh_gia.py`
xếp chung một bảng với TN4.

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
CK="logs/da_giong_v2b/checkpoints/v2b_epoch=049.ckpt"; F=data/da_giong/filelists/test_sach_v3.txt
for S in 2 4 32; do python3 tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist $F --n-moi-giong 20 --temperature 0.3 --steps $S --out listen_test; done
python3 tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist $F --n-moi-giong 20 --temperature 1.0 --out listen_test
python3 tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist $F --n-moi-giong 20 --temperature 0.3 --durations ceil --out listen_test
# length_scale theo giọng: điền cột length_scale của speakers.tsv trước (theo tốc độ phát âm của v2b:
# anh_khoi 1.09, hong_nhung 1.10, manh_tuan 1.13, news_01 1.06, news_02 1.07, thuyminh 1.23)
python3 tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist $F --n-moi-giong 20 --temperature 0.3 --out listen_test \
  --length-scale-theo-giong ~/vi-style-tts/matcha_prep/speakers.tsv
```

Rồi chạy lại lệnh `danh_gia.py` của TN4 (chỉ tính file mới). Đã biết từ val (v2 mốc 149): số bước ODE 4–64 không đổi kết
quả; temperature 0,3 rõ hơn 0,667 và 1,0. Hệ số `length_scale gợi ý` của `danh_gia.py` tính cả thời gian ngừng còn thiếu,
nên làm câu chậm quá: dùng hệ số theo tốc độ phát âm ở trên.

### TN6: đọc chéo — cùng câu, 6 giọng

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
python3 tools_vi/synth_checkpoints.py --ckpt "logs/da_giong_v2b/checkpoints/v2b_epoch=049.ckpt" --filelist data/da_giong/filelists/test_sach_v3.txt \
  --n-moi-giong 3 --temperature 0.3 --spk 0 1 2 3 4 6 --out listen_cheo
deactivate; source ~/asr/bin/activate
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --listen ~/Matcha-TTS/listen_cheo --data ~/Matcha-TTS/data/da_giong \
  --tham-chieu ~/Matcha-TTS/data/da_giong/filelists/test_sach_v3.tsv --chon "v2b_epoch049_round_t0.3 [chéo]"
```

Điều kiện `[chéo]` là câu đọc bằng giọng **khác** người đọc gốc: vẫn nhận đúng giọng mục tiêu nghĩa là giọng do ID điều
khiển, không bám vào nội dung hay độ dài câu.

### Chỉ số và cách viết vào báo cáo

| Chỉ số                               | Đo gì                                                                         | Ghi chú khi báo cáo                                                         |
| ------------------------------------ | ----------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Nhận dạng giọng % + ma trận nhầm lẫn | câu sinh gần tâm giọng mục tiêu nhất trong 6 tâm (ECAPA, 30 clip train/giọng) | mức ngẫu nhiên 16,7 %; trên `_goc` là trần (độ sạch nhãn)                   |
| SECS cặp                             | cosine ECAPA câu sinh ↔ câu thật cùng câu                                     | so với `_vocoder` (trần thực tế, v2: 0,973)                                 |
| CER / SER %                          | PhoWhisper-medium trên audio so với văn bản tham chiếu                        | so với CER của `_goc`; PhoWhisper-medium khác bản large đã dùng lọc dữ liệu |
| Độ dài, khoảng ngừng sinh/thật       | bộ dự đoán độ dài đoán ngắn; mô hình có ngừng ở dấu câu không                 | ngừng = lặng ≥ 0,2 s, ngưỡng p99 − 25 dB (De Jong & Wempe 2009)             |
| RTF                                  | thời gian sinh (cả vocoder) / độ dài audio                                    | ghi rõ GPU và số bước ODE                                                   |

- Ghi kèm khoảng tin cậy 95 % và số câu `n`; so v2 với v2b theo cặp câu.
- `manh_tuan`, `hong_nhung` gộp hai bộ thu nên tâm giọng rộng hơn: SECS có thể thấp hơn mà không do mô hình.
- `news_01`, `news_02` cùng một kênh: nhầm lẫn giữa chúng (nếu có) là thông tin về RQ3 (phong cách hay kênh thu).

TN7 (tùy chọn, sau khi trả máy): mỗi giọng 3 câu × 3 điều kiện (`_goc`, `_vocoder`, v2b) = 54 mẫu, xáo trộn, 8–10 người
nghe chấm MOS 1–5; thêm bài nhận dạng giọng (nghe câu sinh, chọn 1 trong 6 giọng thật).

## 8. Demo

Máy bạn, môi trường `matcha_demo`, chạy từ `E:\Research\Matcha-TTS` (đã chép `matcha_overlay` vào): v2b có dấu câu nên
**không** `--chi-dau-cham`; HiFi-GAN; temperature 0,3.

```bash
python tools_vi/app.py --ckpt "E:/Research/Final/runs/matcha_da_giong_v2b/checkpoints/v2b_epoch=049.ckpt" \
    --ids 0-4,6 --vocoders hifigan --temperature 0.3 \
    --speakers E:/Research/Final/matcha_prep/speakers.tsv --frontend-dir E:/Research/Final/matcha_prep
```

Không có GPU thì thêm `--cpu`. Tốc độ riêng từng giọng lấy từ cột `length_scale` của `speakers.tsv` (giá trị ở TN5).
Trên máy thuê: chạy `tools_vi/app.py` với checkpoint trong `logs/`, mở tunnel từ WSL
`ssh -p $PORT -N -L 7860:localhost:7860 $HOST` rồi vào http://localhost:7860.

**Nhiều mô hình cùng lúc ở máy bạn (12/11/2026).** Cây `E:/Research/Final/_demo_moi` dựng bằng
`python matcha_prep/dung_cay_thu.py --out E:/Research/Final/_demo_moi` (mã có A, B, C; nạp được mọi checkpoint, kể cả mô
hình nền). Mỗi mô hình một cửa sổ Anaconda Prompt, một cổng; chạy từ `_demo_moi`, `--cpu`. Mô hình nền và `pho_nen_c` dùng
`data/matcha/pho_nen/speakers_demo_nen.tsv` (200 người PhoAudiobook); `ct_a`, `ct_abc` dùng
`data/matcha/ct/speakers_demo_ct.tsv` (bản của `speakers.tsv` với audio mẫu đường dẫn tuyệt đối vào
`E:/Research/Matcha-TTS/data/da_giong_v2b`) và `--ids 0-4`. Cổng: 7860 nền, 7861 `pho_nen_c`, 7862 `ct_a`, 7863 `ct_abc`.

## 9. Trước khi trả máy

```bash
R=/mnt/e/Research/Final
rsync -avhP --partial --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/logs/da_giong_v2b/ $R/runs/matcha_da_giong_v2b/     # thay v2b bằng lần train vừa chạy
for d in listen_test listen_cheo; do rsync -avhP --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/$d/ $R/$d/; done
rsync -avh --mkpath --exclude wavs -e "ssh -p $PORT" $HOST:~/Matcha-TTS/data/da_giong_v2/ $R/data/matcha/da_giong_v2/
rsync -avh -e "ssh -p $PORT" $HOST:~/setup_v2*.log $R/runs/
# lần xử lý dữ liệu: kết quả GPU, đủ để dựng lại Processed_v2 từ data/Raw mà không chạy lại GPU (không kéo wav)
rsync -avh --mkpath -e "ssh -p $PORT" $HOST:~/pho/asr_v3 $HOST:~/pho/gan_giong $R/data/pho/
rsync -avhm --mkpath --include "*/" --include "clips.csv" --include "_asr/***" --include "_bao_cao_ghep.txt" --exclude "*" \
  -e "ssh -p $PORT" $HOST:~/Processed_v2/ $R/data/Processed_v2/
```

Kiểm tra đã có trên máy bạn: checkpoint mốc đã chọn, tensorboard, `.hydra/config.yaml`, `listen_*/danh_gia/`,
`data/matcha/da_giong_v2*/report.txt` — đủ để tái lập và viết báo cáo mà không cần thuê lại máy.

## 10. Mô hình nền lai ID + audio mẫu trên PhoAudiobook

Thiết kế: `docs/KE_HOACH_KHOA_LUAN.md` mục 6. Code và kiểm thử CPU: `matcha_prep/CODE_MO_HINH_LAI.md`. "Audio mẫu" là đoạn audio
khoảng 3 s của giọng cần bắt chước, không phải mô tả bằng chữ. Làm theo đúng thứ tự 10.0 → 10.8. Ước tính: tải và dựng dữ liệu
3–6 giờ (CPU, mạng), chạy thử 20 000 bước khoảng 5 giờ V100, huấn luyện trước 35–50 giờ.

| File                                                                    | Việc                                                                                                                   |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `build_pho_nen.py`                                                      | khảo sát (`--khao-sat`, chỉ đọc) và dựng `data/pho_nen` từ parquet PhoAudiobook; cấp ID 100–809 vào `speakers_pho.tsv` |
| `configs/{data,experiment}/pho_nen.yaml`, `experiment/pho_nen_thu.yaml` | huấn luyện trước 200 000 bước; chạy thử 20 000 bước trên `train_thu.txt`                                               |
| `tools_vi/sinh_audio_mau.py`                                            | sinh hàng loạt cho Cổng 1: val PhoAudiobook ở chế độ audio mẫu (hai bản mỗi câu), val dự án ở chế độ chọn giọng        |
| `danh_gia.py --audio-mau`                                               | bảng Cổng 1: SECS-WavLM đúng người, người khác, hiệu, CER                                                              |
| `tools_vi/kiem_thu_lai.py`                                              | kiểm thử mô hình trên CPU (mục 6 của `CODE_MO_HINH_LAI.md`)                                                            |

### 10.0 Trước khi thuê (máy bạn)

1. Nghe kiểm tra 120 câu test (mục 4) rồi chạy lại `python matcha_prep/pho_chuan_bi.py`: `data/pho/test_loai_tru.tsv` mới nhất
   được dùng để loại mẫu PhoAudiobook trùng câu test.
2. Chạy lại kiểm thử CPU nếu đã sửa code mô hình (đạt cả 6 ngày 7/11). Git Bash, từ `E:\Research\Final`:

   ```bash
   PY=/c/Users/taith/anaconda3/envs/matcha_demo/python.exe; T=$(mktemp -d)
   $PY matcha_prep/dung_cay_thu.py --out $T/cay_goc --goc && $PY matcha_prep/dung_cay_thu.py --out $T/cay
   CUDA_VISIBLE_DEVICES=-1 $PY $T/cay_goc/tools_vi/kiem_thu_lai.py moc --out $T/moc     # mốc từ mã gốc bd4d90d, ~15 s
   CUDA_VISIBLE_DEVICES=-1 $PY $T/cay/tools_vi/kiem_thu_lai.py kiem --moc $T/moc/moc.pt  # ~2 phút; phải ra "[XONG] 6 kiểm thử đạt"
   ```

3. Chọn máy:

| Thứ  | Cần                     | Vì sao                                                                                                                                                |
| ---- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU  | V100 32 GB hoặc ≥ 24 GB | như các lần trước; 24 GB tràn thì `data.batch_size=16 trainer.accumulate_grad_batches=2`                                                              |
| vCPU | ≥ 16                    | `build_pho_nen.py` chạy song song theo file; mel tính trên CPU khi train                                                                              |
| RAM  | ≥ 32 GB                 |                                                                                                                                                       |
| Đĩa  | ≥ 400 GB                | parquet (ước tính ở 10.3) + wav đầu ra (~140 GB cho ~900 giờ; `--dinh-dang flac` khoảng một nửa) + dữ liệu dự án 3 GB + môi trường + checkpoint ~6 GB |

### 10.1 Đẩy code và dữ liệu dự án lên (WSL)

Kết nối như mục 1. Dữ liệu dự án (`da_giong_v2b`, 3 GB) được gộp vào `data/pho_nen` qua `--them`; filelist trỏ vào
`data/da_giong_v2b/wavs`, nên bộ này phải có trên máy thuê.

```bash
cd /mnt/e/Research/Final
rsync -avhP -e "ssh -p $PORT" --exclude __pycache__ matcha_prep pipeline $HOST:~/vi-style-tts/
rsync -avhP --mkpath -e "ssh -p $PORT" data/pho/test_loai_tru.tsv $HOST:~/pho/
rsync -avhP --partial -e "ssh -p $PORT" /mnt/e/Research/Matcha-TTS/data/da_giong_v2b/ $HOST:~/da_giong_v2b/
```

### 10.2 Cài Matcha (chưa dựng dữ liệu) và môi trường ASR

```bash
tmux -u new -s xu_ly
CHI_CAI=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_cai.log    # 20–30 phút
cd ~/Matcha-TTS && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_lai.py kiem --chi 2 3 4 5 6           # ~3 phút: kiểm môi trường máy thuê
```

Phải thấy `[XONG] 5 kiểm thử đạt` (kiểm thử 1 cần mốc từ mã gốc, đã chạy ở 10.0). Tạo môi trường `~/asr` như mục 2 (dùng cho
`danh_gia.py`).

### 10.3 Khảo sát 11 file rải đều rồi mới tải hết

Parquet tải về là dữ liệu không tin cậy: để riêng trong `~/PhoAudiobook`, đọc bằng `python3 -I`, script nằm ở `~/vi-style-tts`.

```bash
cd ~ && source ~/Matcha-TTS/.venv/bin/activate
huggingface-cli login          # token Hugging Face; dataset thivux/phoaudiobook cần đồng ý điều khoản trên trang dataset
PAT=(); for i in $(seq 0 80 800); do PAT+=("data/train-$(printf %05d "$i")-of-*.parquet"); done
huggingface-cli download thivux/phoaudiobook --repo-type dataset --local-dir ~/PhoAudiobook \
  --include "${PAT[@]}" "data/validation-*" "data/test-*"
ls ~/PhoAudiobook/data | wc -l; du -sh ~/PhoAudiobook/data          # 13 file; dung lượng x 803/11 ≈ cả bộ train
python3 -I ~/vi-style-tts/matcha_prep/build_pho_nen.py --khao-sat --pho ~/PhoAudiobook --out ~/pho_khao_sat --nproc "$(nproc)"
```

Kéo báo cáo về (WSL): `rsync -avh --mkpath -e "ssh -p $PORT" $HOST:~/pho_khao_sat/ /mnt/e/Research/Final/data/matcha/pho_khao_sat/`

| Trong `~/pho_khao_sat/khao_sat.txt`            | Kỳ vọng                                                                            | Không như vậy → làm gì                                          |
| ---------------------------------------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| phân bố độ dài train                           | hai cụm: dưới 10 s (audio ngắn tăng cường) và 10–20 s (mẫu ghép), khe quanh 9–10 s | không có khe: báo lại, chọn `--cua-so` theo bảng trước khi dựng |
| `ước tính cả 803 file`                         | khoảng 900 giờ trong cửa sổ 10–15 s                                                | thấp hẳn: báo lại                                               |
| định dạng, tần số lấy mẫu                      | một loại, soundfile đọc được (không có `LỖI`)                                      | có `LỖI`: báo lại                                               |
| dấu câu so với chỗ ngừng                       | tỉ lệ chỗ ngừng / dấu câu gần 1, tương quan theo mẫu rõ                            | thấp hẳn 1 hoặc tương quan yếu: thêm `--bo-dau-phay` khi dựng   |
| dung lượng `du -sh` × 803/11 cộng wav ước tính | nhỏ hơn đĩa trống                                                                  | thiếu: `--dinh-dang flac`, hoặc xóa parquet train ngay sau 10.5 |

### 10.4 Tải hết

```bash
huggingface-cli download thivux/phoaudiobook --repo-type dataset --local-dir ~/PhoAudiobook   # bị ngắt: chạy lại đúng lệnh
ls ~/PhoAudiobook/data/train-*.parquet | wc -l       # 803
```

### 10.5 Dựng `data/pho_nen`, kiểm tra, chạy thử CPU và GPU

Thêm `--bo-dau-phay` và/hoặc `--dinh-dang flac` vào `BUILD_ARGS` theo kết quả khảo sát. Setup chạy lại bước 0–3 nhanh (đã cài),
dựng dữ liệu ở bước 4 (ba lượt, in tiến độ mỗi 20 file), mel stats giữ số cố định của `da_giong.yaml`, rồi kiểm tra, chạy thử
một batch trên CPU và 10 batch của 320 mẫu dài nhất trên GPU.

```bash
deactivate 2>/dev/null; cd ~
DS=pho_nen PHO_DIR=~/PhoAudiobook LINK_DATA="da_giong_v2b=$HOME/da_giong_v2b" \
BUILD_ARGS="--them data/da_giong_v2b --loai-tru-test $HOME/pho/test_loai_tru.tsv" \
  bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_pho_nen.log
```

| Trong `~/Matcha-TTS/data/pho_nen/report.txt` | Kỳ vọng                                                                                 |
| -------------------------------------------- | --------------------------------------------------------------------------------------- |
| `người train`                                | khoảng 710, ID mới trong 100–809 (lần dựng đầu: ID mới = số người)                      |
| `PhoAudiobook train`                         | khoảng 900 giờ                                                                          |
| bảng lý do loại                              | `ngoai_cua_so` gồm phần audio ngắn (~554 giờ) và mẫu dài hơn 15 s; các lý do khác vài % |
| `val`                                        | 200 câu của 200 người PhoAudiobook + 232 câu dự án                                      |
| `chạy thử` / `train_thu`                     | khoảng 95 giờ PhoAudiobook + 19,15 giờ dự án                                            |
| `val_zs`, `test_pabs`, `test_pabu`           | 141 câu 5 người (0 người có trong train); PAB-S 20 người, PAB-U 20 người                |
| `trùng câu test cố định`                     | thường 0                                                                                |
| bước 8 của setup (`setup_pho_nen.log`)       | `độ dài từ metadata` gần đủ số dòng; không `CUDA out of memory`                         |

Kéo về (WSL, không kéo wav). `speakers_pho.tsv` giữ ID cố định: luôn kéo về sau mỗi lần dựng.

```bash
rsync -avh --mkpath --exclude wavs -e "ssh -p $PORT" $HOST:~/Matcha-TTS/data/pho_nen/ /mnt/e/Research/Final/data/matcha/pho_nen/
rsync -avh -e "ssh -p $PORT" $HOST:~/vi-style-tts/matcha_prep/speakers_pho.tsv /mnt/e/Research/Final/matcha_prep/
```

Report ổn thì có thể xóa parquet train để lấy chỗ: `rm ~/PhoAudiobook/data/train-*.parquet` (giữ val, test). Dựng lại sau
này cho đúng ID và cùng cách chia: cùng dữ liệu, cùng tùy chọn, có `speakers_pho.tsv`.

### 10.6 Chạy thử 20 000 bước và đo Cổng 1

```bash
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=pho_nen_thu
# bị ngắt: python3 matcha/train.py experiment=pho_nen_thu ckpt_path=logs/pho_nen_thu/checkpoints/last.ckpt
```

Validation và checkpoint mỗi 4 000 bước: `logs/pho_nen_thu/checkpoints/pho_nen_thu_step=004000.ckpt` … `020000`. TensorBoard
như mục 5 với `--logdir ~/Matcha-TTS/logs/pho_nen_thu/tensorboard`.

| Nhìn vào                            | Bình thường                     | Bất thường → làm gì                                                  |
| ----------------------------------- | ------------------------------- | -------------------------------------------------------------------- |
| IMAGES `alignment/0`, `alignment/1` | gần đường chéo ở ảnh bước 4 000 | còn nhòe ở bước 8 000: dừng, báo lại (Cổng 1, điều 1)                |
| `sub_loss/train_*`                  | giảm rồi phẳng, không `nan`     | `nan`: dừng, xem `grad_norm/*`                                       |
| tốc độ                              | khoảng 1,2 it/s trên V100       | `nvidia-smi -l 5` GPU-Util thường dưới 60 %: tăng `data.num_workers` |

Đo khi đã có checkpoint (cửa sổ tmux khác, dùng chung GPU; val_zs 141 câu × 2 bản × 5 checkpoint khoảng 30–45 phút):

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
CK="logs/pho_nen_thu/checkpoints/pho_nen_thu_step=*.ckpt"
python3 tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv data/pho_nen/val_zs.tsv --out listen_thu_zs --temperature 0.3
python3 tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an data/da_giong_v2b/filelists/val.txt \
  --speakers vi_tts/matcha_prep/speakers.tsv --out listen_thu_val --temperature 0.3
deactivate; source ~/asr/bin/activate
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --audio-mau --listen ~/Matcha-TTS/listen_thu_zs
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --listen ~/Matcha-TTS/listen_thu_val --data ~/Matcha-TTS/data/da_giong_v2b
```

Kéo về để nghe và ghi số (WSL): `for d in listen_thu_zs listen_thu_val; do rsync -avh --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/$d/ /mnt/e/Research/Final/$d/; done`

Cổng 1 đạt khi cả ba đúng: alignment thành đường chéo trước bước 5 000; nghe `listen_thu_val/<mốc 20000>_idaudio` hiểu được;
trong `listen_thu_zs/danh_gia_audio_mau/bao_cao.md` SECS đúng người tăng qua các mốc và cột `Hiệu` ≥ 0,10 ở mốc cuối. SECS mặc
định đo bằng `microsoft/wavlm-base-plus-sv` (báo cáo ghi rõ); muốn đo như F5-TTS (WavLM-large + ECAPA-TDNN) cần môi trường có
`f5_tts`, `s3prl` và file `wavlm_large_finetune.pth`, rồi thêm `--wavlm-ecapa <file>` (đường này chưa chạy thử). Không đạt điều
3: báo lại để kiểm mask loss và tỉ lệ bỏ ID, chạy thử lại một lần; vẫn không đạt thì huấn luyện trước chỉ với ID (kế hoạch mục
6.5).

### 10.7 Huấn luyện trước

```bash
tmux attach -t train            # hoặc tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=pho_nen
# bị ngắt: python3 matcha/train.py experiment=pho_nen ckpt_path=logs/pho_nen/checkpoints/last.ckpt
```

Checkpoint mỗi epoch (khoảng 8 700 bước), tên `pho_nen_epoch=XXX_step=YYYYYY.ckpt`, ghi sau validation; `last.ckpt` cũng vậy.
Không chạy lại setup khi đang train (setup build lại MAS). Đo mỗi khoảng 25 000 bước, với checkpoint có `step` gần bội 25 000
nhất (ví dụ `pho_nen_epoch=002_step=026*.ckpt`):

```bash
CK="logs/pho_nen/checkpoints/pho_nen_epoch=002_step=026*.ckpt"       # đổi theo mốc cần đo
python3 tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv data/pho_nen/val_zs.tsv --out listen_nen_zs --temperature 0.3
python3 tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an data/da_giong_v2b/filelists/val.txt \
  --speakers vi_tts/matcha_prep/speakers.tsv --out listen_nen_val --temperature 0.3
deactivate; source ~/asr/bin/activate
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --audio-mau --listen ~/Matcha-TTS/listen_nen_zs
python3 ~/vi-style-tts/matcha_prep/danh_gia.py --listen ~/Matcha-TTS/listen_nen_val --data ~/Matcha-TTS/data/da_giong_v2b
```

Hai bảng cộng dồn các mốc đã đo. Dừng khi SECS đúng người trên val_zs không tăng qua hai lần đo liên tiếp (Ctrl+C trong tmux;
`last.ckpt` còn nguyên). Cổng 2: chọn mốc có SECS cao nhất mà CER không tệ hơn quá 0,5 điểm so với mốc có CER tốt nhất.

Sao lưu định kỳ (WSL, cửa sổ riêng):

```bash
while true; do
  for r in pho_nen_thu pho_nen; do
    rsync -ahP --partial --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/logs/$r/checkpoints/ /mnt/e/Research/Final/runs/matcha_$r/checkpoints/
  done
  date; sleep 1800
done
```

### 10.8 Trước khi trả máy

```bash
R=/mnt/e/Research/Final
for r in pho_nen_thu pho_nen; do rsync -avhP --partial --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/logs/$r/ $R/runs/matcha_$r/; done
for d in listen_thu_zs listen_thu_val listen_nen_zs listen_nen_val; do rsync -avh --mkpath -e "ssh -p $PORT" $HOST:~/Matcha-TTS/$d/ $R/$d/; done
rsync -avh --mkpath --exclude wavs -e "ssh -p $PORT" $HOST:~/Matcha-TTS/data/pho_nen/ $R/data/matcha/pho_nen/
rsync -avh -e "ssh -p $PORT" $HOST:~/vi-style-tts/matcha_prep/speakers_pho.tsv $R/matcha_prep/
rsync -avh -e "ssh -p $PORT" $HOST:~/setup_cai.log $HOST:~/setup_pho_nen.log $R/runs/
```

Kiểm tra đã có trên máy bạn: checkpoint mốc chọn ở Cổng 2 và các mốc đã đo, `tensorboard/`, `.hydra/config.yaml`, hai bảng
`danh_gia*`, `data/matcha/pho_nen/report.txt`, `matcha_prep/speakers_pho.tsv`. Tinh chỉnh sau này (giai đoạn 3) cần một phần
PhoAudiobook: giữ máy hoặc tải và dựng lại (10.3–10.5) ra đúng ID và cùng cách chia.

## 11. Tinh chỉnh A, B, C từ mô hình nền (Cổng 3)

Thiết kế và tiêu chí: `docs/KE_HOACH_KHOA_LUAN.md` mục 3.2, 3.4. Code: `matcha_prep/CODE_MO_HINH_LAI.md` đợt 2 (bước 11–16).
Một lần thuê làm hết: dựng lại PhoAudiobook đúng như lúc huấn luyện trước, đo B trên mô hình nền, train C trên mô hình nền đóng
băng, 3 bản tinh chỉnh (đối chứng, A, A+C; B là CFG lúc sinh), đo. Làm theo thứ tự 11.0 → 11.7.

### 11.0 Trước khi thuê (máy bạn): SSH không phải gõ mật khẩu

Một lần (WSL): tạo khóa nếu chưa có, rồi dán khóa công khai vào mục SSH key của nhà cung cấp **trước khi tạo máy**.

```bash
ls ~/.ssh/id_ed25519.pub 2>/dev/null || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
cat ~/.ssh/id_ed25519.pub
```

Mỗi lần thuê máy mới (WSL): điền IP và cổng rồi chạy cả khối. Khối này ghi tên `thue` vào cấu hình SSH, nên từ đó mọi lệnh
viết `ssh thue`, `rsync ... thue:~/...`, không cần `-e "ssh -p $PORT"` và `$HOST`. `ControlMaster` giữ một kết nối đã xác thực
8 giờ cho mọi lệnh ssh, rsync sau đó, kể cả nhiều cửa sổ rsync chạy song song.

```bash
IP=<ip>; PORT=<port>
mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/config
cat > ~/.ssh/config_thue <<EOF
Host thue
  HostName $IP
  Port $PORT
  User root
  IdentityFile ~/.ssh/id_ed25519
  ServerAliveInterval 30
  ConnectTimeout 15
  ControlMaster auto
  ControlPath ~/.ssh/cm-%C
  ControlPersist 8h
  StrictHostKeyChecking accept-new
EOF
grep -qxF 'Include ~/.ssh/config_thue' ~/.ssh/config || { { echo 'Include ~/.ssh/config_thue'; cat ~/.ssh/config; } > ~/.ssh/config.moi && mv ~/.ssh/config.moi ~/.ssh/config; }
chmod 600 ~/.ssh/config ~/.ssh/config_thue
ssh-keygen -R "[$IP]:$PORT" >/dev/null 2>&1      # máy mới trùng IP và cổng với máy cũ: bỏ khóa của máy cũ
ssh thue 'echo OK; nvidia-smi -L'
```

| Lời nhắc khi chạy `ssh thue` | Nghĩa | Làm gì |
|---|---|---|
| Không hiện gì, sau 15 giây báo `Connection timed out` | Sai IP hoặc cổng, hoặc máy chưa chạy xong | Lấy lại IP, cổng ở trang quản lý máy thuê, chạy lại khối trên |
| `root@...'s password:` | Máy chưa có khóa của bạn | `ssh-copy-id thue`, gõ mật khẩu một lần; từ đó không hỏi nữa |
| `Enter passphrase for key ...` | Khóa có passphrase | Mỗi phiên WSL: `eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519` |

Không ghi mật khẩu vào lệnh (`sshpass -p ...`): mật khẩu nằm lại trong lịch sử shell và danh sách tiến trình.

Chọn máy như 10.0: GPU ≥ 24 GB, ≥ 16 vCPU, RAM ≥ 32 GB, đĩa ≥ 400 GB.

### 11.1 Đẩy code, dữ liệu dự án và mô hình nền lên (WSL)

```bash
cd /mnt/e/Research/Final
ssh thue 'apt-get update -qq && apt-get install -y -qq rsync tmux python3.10-venv; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; python3.10 --version; df -h ~ | tail -1; nproc; free -g | sed -n 2p'
rsync -avhP --exclude __pycache__ matcha_prep pipeline thue:~/vi-style-tts/
rsync -avhP --mkpath data/pho/test_loai_tru.tsv thue:~/pho/
rsync -avhP --mkpath "runs/matcha_pho_nen/checkpoints/pho_nen_step=199999.ckpt" thue:~/nen/
rsync -avhP --partial /mnt/e/Research/Matcha-TTS/data/da_giong_v2b/ thue:~/da_giong_v2b/      # 3 GB, mở cửa sổ riêng
```

`matcha_prep/speakers_pho.tsv` (đi cùng `matcha_prep`) giữ ID 100–809 của lần dựng trước. `test_loai_tru.tsv` phải là bản đã
dùng ngày 8/11 (chưa chạy lại `pho_chuan_bi.py` từ đó), nếu không filelist sẽ khác.

### 11.2 Cài Matcha, kiểm thử trên máy thuê, môi trường ASR

```bash
ssh thue
tmux -u new -s xu_ly
CHI_CAI=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_cai.log    # 20–30 phút
cd ~/Matcha-TTS && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_lai.py kiem --chi 2 3 4 5 6 7 8 9      # khoảng 6 phút
```

Phải thấy `[XONG] 8 kiểm thử đạt` (kiểm thử 1 cần mốc từ mã gốc, đã đạt ở máy bạn ngày 11/11). Rồi tạo `~/asr` như mục 2
(dùng cho `danh_gia.py`).

### 11.3 Tải lại PhoAudiobook

Không cần khảo sát lại (đã làm ngày 8/11). Parquet là dữ liệu không tin cậy: để riêng trong `~/PhoAudiobook`, đọc bằng
`python3 -I` (setup đã làm vậy).

```bash
cd ~ && source ~/Matcha-TTS/.venv/bin/activate
huggingface-cli login
huggingface-cli download thivux/phoaudiobook --repo-type dataset --local-dir ~/PhoAudiobook   # bị ngắt: chạy lại đúng lệnh
ls ~/PhoAudiobook/data/train-*.parquet | wc -l       # 803
```

### 11.4 Dựng lại `data/pho_nen` y hệt lúc huấn luyện trước, kiểm md5

Đúng tùy chọn ngày 8/11: chỉ PhoAudiobook, **không** `--them` (lệnh ở 10.5 còn `--them` là bản trước khi bỏ dữ liệu dự án khỏi
huấn luyện trước). `LINK_DATA` chỉ tạo liên kết `data/da_giong_v2b` cho bước tinh chỉnh, không đổi `data/pho_nen`. Setup
dựng dữ liệu (lần trước 24 phút), rồi chạy thử CPU và GPU như 10.5.

```bash
deactivate 2>/dev/null; cd ~
DS=pho_nen PHO_DIR=~/PhoAudiobook LINK_DATA="da_giong_v2b=$HOME/da_giong_v2b" \
BUILD_ARGS="--loai-tru-test $HOME/pho/test_loai_tru.tsv" \
  bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_pho_nen.log
cd ~/Matcha-TTS && md5sum data/pho_nen/filelists/{train,val,train_thu}.txt data/pho_nen/{val_zs,test_pabs,test_pabu}.tsv
grep "^người train" data/pho_nen/report.txt          # phải có "ID mới 0, giữ 710"
```

| File | md5 lần dựng 8/11 (`data/matcha/pho_nen/report.txt` ở máy bạn) |
|---|---|
| `train.txt` | `076a97de5f8a1aaf41191acb976f63d1` |
| `val.txt` | `5a46d0e7812d0a058222110c2a950412` |
| `train_thu.txt` | `8d6bd37fafb697376ef27c238ab5498d` |
| `val_zs.tsv` | `338f843a731ab314c5c97477975a5360` |
| `test_pabs.tsv` | `515b695c1326579463985943b203ea6f` |
| `test_pabu.tsv` | `77aaf09868845cff0171c267a9d51fff` |

Khớp cả 6 thì dữ liệu đúng như lúc train mô hình nền. Lệch thì **dừng, chưa train**: kéo `data/pho_nen/report.txt` về để so
(thường do bộ dữ liệu trên Hugging Face đã đổi, hoặc `test_loai_tru.tsv` khác).

### 11.5 Train C trên mô hình nền đóng băng

Chỉ làm khi 6 md5 ở 11.4 khớp. `experiment=pho_nen_c`: chỉ bộ độ dài flow học (MAS tính lúc train, mô hình nền không đổi),
trên `train.txt` đầy đủ; trần 50 000 bước, val và checkpoint mỗi 5 000 bước. `ct_c`, `ct_abc` (11.6) khởi tạo từ checkpoint
của lần này.

Đẩy 3 file đổi ngày 11/11 (WSL). Không chạy lại setup:

```bash
cd /mnt/e/Research/Final
rsync -avhP --exclude __pycache__ matcha_prep thue:~/vi-style-tts/
ssh thue 'cd ~/vi-style-tts/matcha_prep/matcha_overlay && cp configs/experiment/pho_nen_c.yaml ~/Matcha-TTS/configs/experiment/ && cp tools_vi/init_weights.py tools_vi/kiem_thu_lai.py ~/Matcha-TTS/tools_vi/'
```

Máy thuê:

```bash
tmux -u new -s train            # hoặc tmux attach -t train
cd ~/Matcha-TTS && source .venv/bin/activate
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_lai.py cau_hinh --goc-du-lieu ~/Matcha-TTS    # dưới 1 phút
python3 matcha/train.py experiment=pho_nen_c
# bị ngắt: python3 matcha/train.py experiment=pho_nen_c ckpt_path=logs/pho_nen_c/checkpoints/last.ckpt
```

Không thêm `| tee`: đầu ra không phải terminal thì thanh tiến trình (rich) không vẽ, log đứng sau dòng `[InitWeights]` như
bị treo. tmux đã giữ đầu ra.

`cau_hinh` phải in 3 dòng `[OK]`; dòng `pho_nen_c` có `chỉ train bộ độ dài flow (... tham số), InitWeights
~/nen/pho_nen_step=199999.ckpt`, không có `CHƯA CÓ FILE`. Đầu log train phải có hai dòng:

- `[InitWeights] sửa đổi C: bỏ ... tensor bộ độ dài tất định của checkpoint; bộ flow (... tensor) ... học từ đầu`
- `[InitWeights] đã nạp trọng số từ /root/nen/pho_nen_step=199999.ckpt (epoch ..., step ...)`

Thiếu một trong hai thì Ctrl+C. Thanh tiến trình chỉ có `loss/train` (= `dur_flow_loss`). Ghi lại tốc độ it/s: thời gian ước
tính là 50 000 / (it/s) giây. Dừng (Ctrl+C, `last.ckpt` còn nguyên): sau ít nhất 20 000 bước, khi `loss/val` giảm dưới 1 % so với lần val trước, hai
lần liên tiếp. Loss flow matching không về 0 và mỗi lần val bốc lại thời điểm và nhiễu, nên đợi "không giảm" có thể kéo tới
trần. Xem `loss/val` bằng TensorBoard (mục 5, `--logdir ~/Matcha-TTS/logs/pho_nen_c/tensorboard`) hoặc in ra terminal:

```bash
python3 - <<'PY'
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for v in sorted(Path("logs/pho_nen_c/tensorboard").glob("version_*")):
    ea = EventAccumulator(str(v), size_guidance={"scalars": 0}); ea.Reload()
    if "loss/val_epoch" in ea.Tags()["scalars"]:
        for e in ea.Scalars("loss/val_epoch"): print(v.name, e.step, round(e.value, 4))
PY
```

Checkpoint
`logs/pho_nen_c/checkpoints/pho_nen_c_step=004999.ckpt` …; mốc dùng cho `ct_c`, `ct_abc` chọn ở bước 15 theo độ dài sinh/thật
trên val.

Sao lưu (WSL, cửa sổ riêng):

```bash
while true; do
  rsync -ahP --partial --mkpath thue:~/Matcha-TTS/logs/pho_nen_c/ /mnt/e/Research/Final/runs/matcha_pho_nen_c/
  date; sleep 1800
done
```

### 11.6 Sau khi C dừng: đo mốc C (rút gọn)

Train C xong khi tmux in `` `Trainer.fit` stopped: `max_steps=50000` reached. ``. Lần chạy 11/11: loss train trung bình mỗi
5 000 bước 0,639 → 0,619 → 0,609 → 0,610 → 0,613 (phẳng từ khoảng 15 000 bước); `loss/val` nhiễu ±3 % quanh 0,61, không
dùng để chọn mốc. Sao lưu lần cuối (WSL): chạy vòng rsync ở 11.5 thêm một lần.

Rút gọn (11/11): chỉ đo mốc cuối 49 999 (loss đã phẳng); mô hình nền không đo lại (cùng dữ liệu md5 11.4, cùng giao thức,
so với số đã có ở `docs/KE_HOACH_KHOA_LUAN.md` C.4); B không đo trên mô hình nền, đo trên bản tinh chỉnh ở 11.7. Khoảng 20
phút, tmux `train`:

```bash
ls ~/asr/bin/python3 && cd ~/Matcha-TTS && bash ~/vi-style-tts/matcha_prep/do_moc.sh val "logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt"
```

Đọc `listen_nen_val/danh_gia/bao_cao.md` (chọn giọng, 200 người val) và `listen_nen_zs/danh_gia_audio_mau/bao_cao.md`
(zero-shot). C đạt (quy tắc đặt trước khi xem số) khi ở cả hai dòng chọn giọng (chỉ ID / ID + audio mẫu):

| Chỉ số | Mô hình nền (C.4) | C phải đạt |
|---|---|---|
| Độ dài sinh/thật | 0,75 / 0,77 | 0,95–1,05 |
| Ngừng sinh/thật | 0,69 / 0,73 (2,75 / 2,92 so với 3,99 mỗi câu) | ≥ 0,90 |
| CER % | 1,2 / 1,1 | ≤ 1,5 / 1,4 |
| CER % zero-shot | 1,1 | ≤ 1,4 |

Đạt: `ct_abc` khởi tạo từ mốc này (mặc định trong config). Không đạt: tinh chỉnh `ct_a` trước, quét `--dur-temperature` sau.

**Kết quả 11/11 (mốc 49 999, temperature độ dài 1,0): không đạt, chỉ vì CER.** Độ dài 0,96 / 0,96 và ngừng 0,99 / 1,02 đạt
rõ; CER 2,4 / 2,1 (cần ≤ 1,5 / 1,4), zero-shot 2,2 (cần ≤ 1,4). Phụ: SECS tâm 0,661 / 0,666 (nền 0,649 / 0,657), nhận
dạng 42,5 / 44,5 % (nền 35,5 / 40,0), zero-shot SECS 0,945, Hiệu 0,197 (nền 0,943, 0,188). Decoder và encoder đóng băng,
nên CER tăng là do độ dài lấy mẫu. Quét temperature độ dài (tmux `do`, mỗi lệnh khoảng 25 phút khi chạy chung GPU):

```bash
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_moc.sh
DUR_T=0.7 bash $D val "logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt" && DUR_T=0.5 bash $D val "logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt"
```

Giá trị nào đạt cả bốn dòng của bảng trên thì C đạt với giá trị đó, và các bản có C đo lại với cùng `DUR_T`.

### 11.7 Tinh chỉnh 5 giọng dự án (3 bản) và đo Cổng 3

Giọng mục tiêu từ 11/11: 5 giọng dự án (thuyminh tạm bỏ, `trang_thai = bo`, bổ sung sau); audio mẫu cố định là cột
`audio_mau` của `speakers.tsv` (đều trong `da_giong_v2b`). Ba bản theo bậc thang, mỗi bậc thêm đúng một sửa đổi, cùng dữ
liệu, seed, số bước: `ct_doi_chung` → `ct_a` (+A) → `ct_abc` (+C; B là CFG lúc sinh). Bỏ `ct_c` riêng (rút gọn 11/11): tác dụng
riêng của C đã đo trên mô hình nền đóng băng (11.6), trong tinh chỉnh thì so `ct_abc` với `ct_a`. Dữ liệu `data/ct` theo
phương án trộn (a): train dự án bỏ spk 6 × 2 (2 × 18,3 giờ) + `train_thu.txt` (86,8 giờ), dự án khoảng 30 % số giờ.

**1. Đẩy code (WSL).** Chạy được cả khi lệnh đo 11.6 đang chạy (rsync thay file bằng file mới, bash đang chạy vẫn đọc bản cũ):

```bash
cd /mnt/e/Research/Final
rsync -avhP --exclude __pycache__ matcha_prep thue:~/vi-style-tts/
ssh thue 'cd ~/vi-style-tts/matcha_prep/matcha_overlay && cp configs/experiment/ct_doi_chung.yaml configs/experiment/ct_a.yaml configs/experiment/ct_abc.yaml ~/Matcha-TTS/configs/experiment/ && cp tools_vi/kiem_thu_lai.py ~/Matcha-TTS/tools_vi/'
ssh thue 'cd ~/Matcha-TTS && cut -f11 ~/vi-style-tts/matcha_prep/speakers.tsv | tail -n +2 | grep . | xargs ls -la'   # 5 file
```

**2. Dựng `data/ct` và kiểm config (máy thuê, cửa sổ tmux khác, CPU):**

```bash
cd ~/Matcha-TTS && source .venv/bin/activate && mkdir -p data/ct/filelists
V=data/da_giong_v2b/filelists
{ awk -F'|' '$2 != 6' $V/train.txt; awk -F'|' '$2 != 6' $V/train.txt; cat data/pho_nen/filelists/train_thu.txt; } > data/ct/filelists/train.txt
awk -F'|' '$2 != 6' $V/val.txt > data/ct/filelists/val.txt
wc -l data/ct/filelists/*.txt && md5sum data/ct/filelists/*.txt
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_lai.py cau_hinh --goc-du-lieu ~/Matcha-TTS    # khoảng 1 phút
```

Phải ra 38 986 / 200 dòng, md5 `9197ffc3bfc9f2b7886164fe0d7b33a4` (train) và `92da758a68fd3710a6f82939a9a45f94` (val), tính
ở máy bạn từ cùng file ngày 11/11. `cau_hinh` phải in 6 dòng `[OK]`; ba dòng `ct_*` có `dự án 11796 dòng (5898 câu x 2, 5
giọng), PhoAudiobook 27190 dòng`, không có `CHƯA CÓ FILE`.

**3. Train `ct_abc` trước** (bản dự kiến làm mô hình cuối, có sớm nhất; tmux `train`, khoảng 3–4 giờ):

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=ct_abc
# bị ngắt: python3 matcha/train.py experiment=ct_abc ckpt_path=logs/ct_abc/checkpoints/last.ckpt
```

Đầu log phải có `[InitWeights] sửa đổi A: checkpoint chưa có ... tensor MLP vector giọng` và `[InitWeights] đã nạp trọng số
từ logs/pho_nen_c/checkpoints/pho_nen_c_step=049999.ckpt (epoch ..., step 50000)`. Ghi lại it/s. C không đạt ở 11.6: chạy
`experiment=ct_a` ở bước này thay cho `ct_abc`.

**4. Đo trong lúc train** (cửa sổ tmux khác, dùng chung GPU; mỗi lệnh khoảng 20 phút; các lệnh đo chạy nối tiếp nhau, không
song song). Khi có mốc 9 999 của `ct_abc`, rồi khi `ct_abc` xong:

```bash
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_moc.sh
bash $D ct "logs/ct_abc/checkpoints/ct_abc_step=009999.ckpt"
bash $D ct "logs/ct_abc/checkpoints/ct_abc_step=019999.ckpt" && CFG_W=3 bash $D ct "logs/ct_abc/checkpoints/ct_abc_step=019999.ckpt"
```

Rút gọn số bước: nếu ở `listen_ct_val/danh_gia/bao_cao.md` mốc 19 999 không hơn mốc 9 999 (SECS tâm tăng dưới 0,01 và CER
không giảm từ 0,3 điểm), hai bản còn lại chỉ train 10 000 bước và cả ba so ở mốc 9 999 (lr cố định, không lịch, nên mốc
9 999 của lần 20 000 bước y hệt một lần 10 000 bước). `w` = 3 lấy từ lần nghe 10/11 (w 3–4 giống giọng rõ hơn); CER tăng quá
0,3 điểm thì đo thêm `CFG_W=2`.

Kết quả 11/11: 19 999 không hơn 9 999 (SECS tâm +0,004 / −0,002, CER 4,7 → 4,8 / 4,2 → 4,2), nên **`S=10000`**, so cả
ba bản ở mốc 9 999. `CFG_W=3` làm CER tăng 2,8 / 2,3 điểm (zero-shot 2,3 → 6,6), SECS tâm chỉ +0,015 / +0,007, nên đo
thêm `CFG_W=2`, ở mốc 9 999 của `ct_abc` và `ct_doi_chung`. Nhánh audio mẫu không quên: zero-shot SECS 0,945, Hiệu
0,188–0,190, CER 2,2–2,3, bằng `pho_nen_c`.

**5. Hai bản còn lại** (tmux `train`). `ct_a` chạy ngay khi `ct_abc` xong, không đợi số đo bước 4: bản nào cũng cần
nó, lr cố định nên mốc 9 999 giống hệt lần 10 000 bước. Đo bước 4 chạy song song ở cửa sổ khác.

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=ct_a
```

**11/11: `ct_doi_chung` để sau demo** (Tài quyết: demo `ct_abc` trước, đối chứng dành cho báo cáo). Train 10 000 bước
(khoảng 2 giờ) khi demo xong; chạy song song với app demo cũng được.

**Trả máy 12/11/2026** sau khi `rsync -rcn --itemize-changes` (so checksum, bỏ qua quyền: ổ NTFS trong WSL không giữ quyền
Linux nên `-a` luôn báo khác) không in file nào cho `logs/{ct_abc,ct_a,pho_nen_c}` và `listen_{nen,ct}_{val,zs}`. `ct_a`
dừng ở mốc 9 999. Lần thuê sau (11.1–11.4, rồi nạp lại checkpoint từ `runs/`): train `ct_doi_chung` 10 000 bước, đo `ct_a`
và `ct_doi_chung` ở 9 999 (kèm `CFG_W=3`, `CFG_W=2`), `CFG_W=2` cho `ct_abc` 9 999, quét `DUR_T` ở 11.6. Thêm
`CFG_W=3 bash do_moc.sh val "<mô hình nền 199999>"` (khoảng 25 phút): nghe 12/11 thấy mô hình nền ở w = 3 vẫn rõ chữ, trong
khi trên `ct_abc` (có C) w = 3 làm CER tăng 2,3–2,8 điểm; đo để biết CFG làm hại CER do chính nó hay do đi cùng C.

`S` theo bước 4. `S=20000`: `ct_a` chạy hết rồi mới `python3 matcha/train.py experiment=ct_doi_chung`. `S=10000`: có
`ct_a_step=009999.ckpt` thì đợi khoảng 1 phút, Ctrl+C `ct_a`, rồi
`python3 matcha/train.py experiment=ct_doi_chung trainer.max_steps=10000`. Bị ngắt: chạy lại bản dở với
`ckpt_path=logs/<bản>/checkpoints/last.ckpt`. Đo mỗi bản ở mốc cuối (`M=009999` hoặc `019999`); đo `ct_a` được ngay lúc
`ct_doi_chung` đang train:

```bash
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_moc.sh M=019999
bash $D ct "logs/ct_a/checkpoints/ct_a_step=$M.ckpt"
bash $D ct "logs/ct_doi_chung/checkpoints/ct_doi_chung_step=$M.ckpt" && CFG_W=3 bash $D ct "logs/ct_doi_chung/checkpoints/ct_doi_chung_step=$M.ckpt"
```

`S=10000` thì đo thêm `CFG_W=3 bash $D ct "logs/ct_abc/checkpoints/ct_abc_step=009999.ckpt"` (bước 4 chỉ đo CFG ở 19 999).

Bảng Cổng 3 (`docs/KE_HOACH_KHOA_LUAN.md` mục 3.4): đối chứng → +A (`ct_a` so `ct_doi_chung`), +C (`ct_abc` so `ct_a`), +B
(`_cfg3-giong` so không CFG, trên `ct_doi_chung` và `ct_abc`), ở chế độ chọn giọng (`listen_ct_val`) và zero-shot
(`listen_ct_zs`).

**6. Kéo về (WSL)**, vào thư mục mới:

```bash
R=/mnt/e/Research/Final
for d in listen_nen_zs listen_nen_val listen_ct_zs listen_ct_val; do rsync -avh --mkpath thue:~/Matcha-TTS/$d/ $R/do_cong3/$d/; done
for r in pho_nen_c ct_abc ct_a ct_doi_chung; do rsync -avhP --partial --mkpath thue:~/Matcha-TTS/logs/$r/ $R/runs/matcha_$r/; done
```

`listen_nen_*` ở máy bạn là số của lần thuê trước, không ghi đè (vì vậy kéo vào `do_cong3/`).

## 12. Tinh chỉnh vocoder HiFi-GAN cho 5 giọng web

Thiết kế, lý do và luật quyết định: `docs/KE_HOACH_KHOA_LUAN.md` mục 3.6. Tóm tắt: nghe mù A/B ngày 19/11 cho thấy tiếng rè
là lỗi nặng nhất (bỏ khử rè 0,02 thì 14/15 cặp bị rè, demo thắng 12–0). Rè có sẵn ngay khi đưa mel thật qua HiFi-GAN
universal (train trên tiếng Anh). Khử rè 0,02 che bớt nhưng làm đọc sai thêm 1,5 điểm. Lần thuê này **không train lại Matcha**:
giữ v1 (`ct_abc_step=019999`), chỉ tinh chỉnh HiFi-GAN trên mel khớp nhịp (GTA) do chính v1 sinh, khớp từng khung với audio
thật của 5 giọng (5 898 câu train, 18,3 giờ). Làm theo thứ tự 12.0 → 12.8; mỗi bước chạy lại được (bỏ qua phần đã xong).

| Script | Việc |
|---|---|
| `tools_vi/gta_mel.py` | mel GTA cho train + val: MAS trên mel thật như lúc train, bộ giải mã như web (T 0,3, 10 bước, ID + audio mẫu) |
| `tools_vi/train_hifigan.py` | tinh chỉnh HiFi-GAN V1 từ universal (bộ sinh + bộ phân biệt), lưu `g_<bước>` mỗi 5 000 bước, mẫu nghe |
| `tools_vi/so_vocoder.py` | `mel`: mel suy luận 200 câu val một lần; `wav`: cùng bộ mel đó qua từng vocoder (+ mel thật qua vocoder) |
| `matcha_prep/nghe_ab.py` | trang nghe mù A/B giữa hai thư mục (giao diện như lần chốt 18/11) |
| `tools_vi/vocoders.py`, `tools_vi/app.py` | vocoder `hifigan_ft`; app nhận `--hifigan-ft <g_...>` |

`tools_vi/` ở đây là `matcha_prep/matcha_overlay/tools_vi/` (setup chép vào `~/Matcha-TTS/tools_vi/`; bản giống hệt ở
`_demo_moi/tools_vi/` cho máy bạn).

Máy: GPU ≥ 16 GB (nên 24 GB: RTX 3090/4090, A5000), ≥ 8 vCPU (đọc dữ liệu), RAM ≥ 32 GB, đĩa ≥ 60 GB, Ubuntu với Python
3.10, driver CUDA 12.x. Thời gian: cài 20–30 phút, mel GTA 10–30 phút, train 100 000 bước theo tốc độ đo ở 12.5 (4 it/s thì
khoảng 7 giờ), đo và nghe khoảng 1 giờ.

### 12.0 Trước khi thuê (máy bạn)

Kiểm thử CPU (đã đạt ngày 19/11; chạy lại nếu sửa script), Git Bash:

```bash
cd /e/Research/Final/_demo_moi
/c/Users/taith/anaconda3/envs/matcha_demo/python.exe tools_vi/gta_mel.py --tu-kiem
/c/Users/taith/anaconda3/envs/matcha_demo/python.exe tools_vi/train_hifigan.py --tu-kiem
```

Phải thấy `[ĐẠT] MAS numpy = vét cạn ...` và `[XONG] kiểm thử train_hifigan đạt`. SSH: khóa WSL và khối `config_thue` như
11.0 (mỗi lần thuê máy mới chạy lại khối đó với IP, cổng mới).

### 12.1 Đẩy code, dữ liệu và v1 lên (WSL)

```bash
cd /mnt/e/Research/Final
ssh thue 'apt-get update -qq && apt-get install -y -qq rsync tmux python3.10-venv; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; python3.10 --version; df -h ~ | tail -1; nproc; free -g | sed -n 2p'
rsync -avhP --exclude __pycache__ matcha_prep pipeline thue:~/vi-style-tts/
rsync -avhP --mkpath data/matcha/ct/speakers_demo_ct.tsv thue:~/vi-style-tts/data/matcha/ct/
rsync -avhP --mkpath "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" thue:~/ct/
rsync -avhP --partial /mnt/e/Research/Matcha-TTS/data/da_giong_v2b/ thue:~/da_giong_v2b/      # 3 GB, mở cửa sổ riêng
```

`speakers_demo_ct.tsv` là audio mẫu demo đang dùng (đường dẫn `E:/...`; script tự đổi sang `data/...` trên máy thuê).

### 12.2 Cài Matcha và thư viện đo, kiểm thử trên máy thuê

```bash
ssh thue
tmux -u new -s xu_ly
CHI_CAI=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_cai.log      # 20–30 phút
cd ~/Matcha-TTS && source .venv/bin/activate
mkdir -p data && ln -sfn ~/da_giong_v2b data/da_giong_v2b                 # CHI_CAI=1 dừng trước khi tạo data/
pip install -q transformers==4.46.3 speechbrain==1.1.1 praat-parselmouth==0.4.5           # cho do_de_cuong.py
python3 tools_vi/gta_mel.py --tu-kiem
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/train_hifigan.py --tu-kiem
python3 ~/vi-style-tts/matcha_prep/do_de_cuong.py --tu-kiem
```

Phải thấy hai dòng `[ĐẠT]` của MAS (dòng thứ hai: bản numpy = bản Cython), `[XONG] kiểm thử train_hifigan đạt` và
`[XONG]` của `do_de_cuong.py`.

### 12.3 Tải HiFi-GAN universal: bộ sinh và bộ phân biệt

Bộ sinh là `hifigan_univ_v1` Matcha đang dùng. Bộ phân biệt `do_02500000` (khoảng 1 GB) nằm cùng thư mục `UNIVERSAL_V1`
trên Drive chính thức của jik876/hifi-gan (ID bộ sinh trong thư mục đó trùng file Matcha tải, nên là cùng một lần train).

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
python3 -c "from tools_vi.train_hifigan import tai_univ; print(tai_univ())"
mkdir -p ~/hifigan_univ && gdown 1O63eHZR9t1haCdRHQcEgMfMNxiOciSru -O ~/hifigan_univ/do_02500000
ls -la ~/hifigan_univ/
```

`gdown` báo quá lượt tải: mở `https://drive.google.com/file/d/1O63eHZR9t1haCdRHQcEgMfMNxiOciSru` trên máy bạn, tải về
`E:\Research\Final\runs\hifigan_univ\do_02500000`, rồi (WSL)
`rsync -avhP --mkpath /mnt/e/Research/Final/runs/hifigan_univ/do_02500000 thue:~/hifigan_univ/`. Không lấy được thì bỏ
`--do` ở 12.5, 12.6: bộ phân biệt khởi tạo ngẫu nhiên, 2 000 bước đầu chỉ train bộ phân biệt.

### 12.4 Mel GTA (train + val) và mel suy luận để so vocoder

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
CK="$HOME/ct/ct_abc_step=019999.ckpt"; SPK=~/vi-style-tts/data/matcha/ct/speakers_demo_ct.tsv
python3 tools_vi/gta_mel.py --ckpt "$CK" --speakers $SPK --out ~/gta \
  --filelist data/da_giong_v2b/filelists/train.txt data/da_giong_v2b/filelists/val.txt 2>&1 | tee ~/gta.log
python3 tools_vi/so_vocoder.py mel --ckpt "$CK" --speakers $SPK --out ~/so_vocoder --filelist data/da_giong_v2b/filelists/val.txt
```

Cuối `gta.log`: `[train.tsv] 5898 câu, 18.3 giờ` và `[val.tsv] 200 câu`; tương quan năng lượng trung vị khoảng 0,99 (máy bạn
đo 4 câu: 0,992). Câu dưới 0,8 bị `train_hifigan.py` bỏ (`--tq-min`); quá 50 câu thì dừng, gửi 5 dòng "thấp nhất".
`so_vocoder.py mel`: `[XONG] .../_mel: 200 mel`.

### 12.5 Chạy thử 300 bước: tốc độ, nạp bộ phân biệt

```bash
python3 tools_vi/train_hifigan.py --gta ~/gta --out logs/hifigan_thu --do ~/hifigan_univ/do_02500000 \
  --mel-nghe ~/so_vocoder/_mel --so-buoc 300 --val-moi 300 --luu-moi 300
rm -rf logs/hifigan_thu
```

Đọc `it/s` ở dòng log cuối: train chính mất `100000 / it_s / 3600` giờ. Phải thấy `[KHỞI TẠO] bộ phân biệt: ...` (lỗi
`không khớp MPD/MSD` thì bỏ `--do`), `[VAL] bước 0 (universal): mel L1 ...` (máy bạn, 2 câu: 0,572), mel L1 không tăng vọt.

### 12.6 Train chính (tmux `train`)

```bash
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 tools_vi/train_hifigan.py --gta ~/gta --out logs/hifigan_ft --do ~/hifigan_univ/do_02500000 \
  --mel-nghe ~/so_vocoder/_mel 2>&1 | tee -a ~/hifigan_ft.log
# bị ngắt: python3 tools_vi/train_hifigan.py --gta ~/gta --out logs/hifigan_ft --mel-nghe ~/so_vocoder/_mel --tiep 2>&1 | tee -a ~/hifigan_ft.log
```

Mặc định 100 000 bước, lr 1e-4, batch 16, đoạn 8 192 mẫu, lưu `g_<bước>` mỗi 5 000 bước, val mỗi 1 000 bước. Nghe tiến triển
trong lúc train (WSL; chạy lại sau mỗi mốc 5 000):

```bash
rsync -avh --mkpath thue:~/Matcha-TTS/logs/hifigan_ft/nghe/ /mnt/e/Research/Final/runs/hifigan_ft/nghe/
```

`nghe/00000000_univ_kr0.02/` là đúng tiếng demo hiện tại (universal, khử rè 0,02), `nghe/00000000_univ/` là universal không
khử rè, `nghe/<bước>/` là bản tinh chỉnh **không khử rè**; cùng 10 câu val, mel suy luận như web. Mốc 10 000–20 000: bớt rè rõ
thì để chạy tiếp; tiếng méo, kim loại hoặc rè hơn thì Ctrl+C và gửi `~/hifigan_ft.log` cùng `logs/hifigan_ft/val.tsv`.
Đủ hài lòng ở mốc 50 000 thì có thể dừng sớm (Ctrl+C lưu mốc hiện tại), đo ở 12.7 với các mốc đã có.

### 12.7 Đo và dựng trang nghe A/B

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
R=logs/hifigan_ft
python3 tools_vi/so_vocoder.py wav --out ~/so_vocoder --copy-synth --vocoder univ_kr0.02_idaudio=univ:0.02 \
  univ_idaudio=univ ft025k_idaudio=$R/g_00025000 ft050k_idaudio=$R/g_00050000 ft075k_idaudio=$R/g_00075000 \
  ft100k_idaudio=$R/g_00100000
python3 ~/vi-style-tts/matcha_prep/do_de_cuong.py --listen ~/so_vocoder --data data/da_giong_v2b \
  --speakers ~/vi-style-tts/matcha_prep/speakers.tsv
```

Dừng sớm thì bỏ các mốc chưa có khỏi `--vocoder`. Báo cáo: `~/so_vocoder/de_cuong/bao_cao.md`. Chọn mốc theo luật mục 3.6
(UTMOS cao nhất trong các mốc có CER không cao hơn `univ_idaudio` quá 0,5 điểm), rồi dựng trang nghe, thay `050k` bằng mốc
đã chọn:

```bash
python3 ~/vi-style-tts/matcha_prep/nghe_ab.py --listen ~/so_vocoder --moi ft050k_idaudio \
  --hien-tai univ_kr0.02_idaudio --data data/da_giong_v2b --nhan-moi "HiFi-GAN mới"
```

### 12.8 Kéo về (WSL) rồi trả máy

Kéo song song 8 luồng. Mỗi luồng là một kết nối ssh riêng (`ControlPath=none`): kết nối chung của `ControlMaster` dồn mọi
lệnh vào một đường TCP, chạy song song trên đó không nhanh hơn. Kết nối riêng phải đăng nhập bằng khóa, nên lệnh đầu tiên
phải in `KET_NOI_RIENG_OK` ngay, không hỏi mật khẩu. `BatchMode=yes` làm luồng báo lỗi ngay thay vì treo chờ mật khẩu.

```bash
ssh -o ControlPath=none -o BatchMode=yes thue 'echo KET_NOI_RIENG_OK'

# keo <thư mục trên máy thuê, tính từ ~> <thư mục đích> [số luồng]: chia file thành N phần đều theo dung lượng
keo() {
  local src=$1 dst=$2 n=${3:-8} ds=/tmp/keo_$(basename "$1")
  mkdir -p "$dst"
  ssh thue "cd ~/$src && find . -type f -printf '%s %P\n'" | sort -rn | cut -d' ' -f2- > $ds.txt
  echo "$(wc -l < $ds.txt) file -> $dst"
  rm -f $ds.phan_*; split -n r/$n $ds.txt $ds.phan_
  ls $ds.phan_* | xargs -P $n -I{} sh -c 'rsync -ah --partial --files-from="$1" -e "ssh -o ControlPath=none -o BatchMode=yes" "thue:$2/" "$3/" && echo "  xong $(basename $1)" || echo "  LỖI $(basename $1): chạy lại lệnh keo này"' _ {} "$src" "$dst"
}
# "thue:$2/" không có "~/": đường dẫn tương đối đã tính từ thư mục nhà. Với --files-from, rsync 3.2.7 KHÔNG mở rộng "~"
# (báo change_dir "/root/~/..." failed rồi "connection unexpectedly closed").

R=/mnt/e/Research/Final
ssh thue 'du -sh ~/Matcha-TTS/logs/hifigan_ft ~/so_vocoder'          # dung lượng cần kéo
keo Matcha-TTS/logs/hifigan_ft $R/runs/hifigan_ft
keo so_vocoder $R/do_vocoder/so_vocoder
rsync -avh --mkpath thue:~/gta/train.tsv thue:~/gta/val.tsv thue:~/gta/cau_hinh.json thue:~/gta.log thue:~/hifigan_ft.log $R/do_vocoder/gta/
rsync -rcn --itemize-changes thue:~/Matcha-TTS/logs/hifigan_ft/ $R/runs/hifigan_ft/
rsync -rcn --itemize-changes thue:~/so_vocoder/ $R/do_vocoder/so_vocoder/
```

Xem tiến độ ở cửa sổ WSL thứ hai: `watch -n 10 du -sh /mnt/e/Research/Final/runs/hifigan_ft /mnt/e/Research/Final/do_vocoder/so_vocoder`.
Kết nối riêng không vào được thì dùng một luồng như cũ: `rsync -avhP --partial --mkpath thue:~/Matcha-TTS/logs/hifigan_ft/ $R/runs/hifigan_ft/`
và `rsync -avhP --partial --mkpath thue:~/so_vocoder/ $R/do_vocoder/so_vocoder/`.

Hai lệnh `rsync -rcn` cuối không in file nào thì trả máy; in ra file nào thì chạy lại lệnh `keo` tương ứng (file đã đủ được
bỏ qua) rồi kiểm lại. Mel GTA (`~/gta/mel`, khoảng 2 GB) không kéo về: dựng lại được bằng
12.4. Hai file `do_*` (mỗi file khoảng 1 GB) chỉ cần nếu muốn train tiếp.

Sau khi trả máy (máy bạn): mở `E:\Research\Final\do_vocoder\so_vocoder\nghe_<mốc>\index.html`, nghe 15 cặp, tải CSV. Thắng
theo luật mục 3.6 thì gắn vào web: `app.py --hifigan-ft E:/Research/Final/runs/hifigan_ft/g_<mốc>` (vocoder `hifigan_ft` thành
mặc định; khử rè theo kết quả nghe).

## 13. Giai đoạn C: v2 (P3) và 2b, một lần thuê

Thiết kế và luật: `docs/KE_HOACH_KHOA_LUAN.md` mục 3.7. Một lần thuê, khoảng 11–12 giờ. Việc trên máy thuê:

1. dựng lại PhoAudiobook;
2. train v2 (`experiment=p3_v2`) rồi 2b (`experiment=p3_2b`), mỗi bản 20 000 bước từ v1 `ct_abc_step=019999`;
3. trong lúc train, đo v1 và 4 mốc mỗi bản bằng `do_p3.sh`;
4. áp phần số đo của các luật, rồi kéo về.

Phần nghe làm ở giai đoạn D, sau khi trả máy. Máy: RTX 3090 24 GB (hoặc GPU ≥ 24 GB), ≥ 16 vCPU, RAM ≥ 32 GB, đĩa ≥ 400 GB.
Làm theo thứ tự 13.0 → 13.9.

| Bước | Giờ (ước tính) |
|---|---|
| 13.1–13.2 đẩy lên, cài | khoảng 1 |
| 13.3–13.4 tải và dựng lại PhoAudiobook, kiểm md5, dữ liệu P3 | khoảng 1–2 (song song với 13.2) |
| 13.5 v2, 20 000 bước (đo v1 và các mốc v2 chạy song song) | khoảng 4,2 |
| 13.6 2b, 20 000 bước (đo các mốc 2b chạy song song) | khoảng 4,2 |
| 13.7 bảng gộp và luật; 13.9 kéo về | khoảng 1 |
| Có điều kiện, 13.8: tinh chỉnh tiếp HiFi-GAN (luật P3-5 không đạt) | thêm khoảng 2 |

### 13.0 Trước khi thuê (máy bạn)

**Bước 1. Kiểm thử CPU toàn bộ mã train và mã đo của giai đoạn B** (PowerShell, khoảng 3 phút):

```powershell
conda activate matcha_demo
cd E:\Research\Final\_demo_moi
python tools_vi/kiem_thu_p3.py --ckpt "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" --goc E:/Research/Matcha-TTS
```

Dòng cuối phải là `[XONG] mọi mục đạt` (11 mục).

**Bước 2. SSH:** khóa và cấu hình tên `thue` như 11.0.

### 13.1 Đẩy code, dữ liệu, checkpoint lên (WSL)

Hai lệnh lớn cuối chạy mỗi lệnh một cửa sổ, song song; ngắt thì chạy lại đúng lệnh.

```bash
cd /mnt/e/Research/Final
ssh thue 'apt-get update -qq && apt-get install -y -qq rsync tmux python3.10-venv; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h ~ | tail -1; nproc; free -g | sed -n 2p'
rsync -avhP --exclude __pycache__ matcha_prep pipeline thue:~/vi-style-tts/
rsync -avhPR data/matcha/val_ngan data/matcha/giai_doan_b/the_2b.tsv data/matcha/giai_doan_b/mas data/matcha/giai_doan_a/cau_tieng_anh.tsv thue:~/vi-style-tts/
rsync -avhP --mkpath data/pho/test_loai_tru.tsv thue:~/pho/
rsync -avhP --mkpath "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" runs/hifigan_ft/g_00050000 thue:~/nen/
rsync -avhP --mkpath /mnt/e/Research/Matcha-TTS/data/p3/ thue:~/p3/
rsync -avhP --partial -e "ssh -o ControlPath=none -o BatchMode=yes" /mnt/e/Research/Matcha-TTS/data/da_giong_v2b/ thue:~/da_giong_v2b/   # 3 GB
rsync -avhP --partial -e "ssh -o ControlPath=none -o BatchMode=yes" /mnt/e/Research/Matcha-TTS/data/doan_ngan/ thue:~/doan_ngan/         # 0,7 GB
```

- `~/p3` (23 MB) gồm `filelists/du_an.txt`, `filelists/val.txt`, `nhan_2b/`. File `train.txt` ghép ở 13.4.
- `test_loai_tru.tsv` phải là bản ngày 8/11, như 11.1.

### 13.2 Cài Matcha và môi trường đo (máy thuê)

```bash
ssh thue
tmux -u new -s xu_ly
CHI_CAI=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_cai.log    # 20–30 phút
~/Matcha-TTS/.venv/bin/python3 -c "import parselmouth; print(parselmouth.__version__)"     # 0.4.5 (requirements_rental.txt)
python3.10 -m venv ~/asr
~/asr/bin/pip install -q torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
~/asr/bin/pip install -q transformers==4.46.3 speechbrain==1.1.1 soundfile==0.12.1 scipy==1.13.1 numpy==1.26.4 PyYAML==6.0.2 packaging praat-parselmouth==0.4.5
```

- `~/asr` như mục 2, thêm parselmouth, vì `do_de_cuong.py` đo F0 bằng Praat.
- Trong lúc cài, mở cửa sổ tmux thứ hai và làm luôn 13.3.

### 13.3 Tải lại PhoAudiobook

Như 11.3 (cửa sổ tmux khác):

```bash
cd ~ && source ~/Matcha-TTS/.venv/bin/activate
huggingface-cli login
huggingface-cli download thivux/phoaudiobook --repo-type dataset --local-dir ~/PhoAudiobook   # bị ngắt: chạy lại đúng lệnh
ls ~/PhoAudiobook/data/train-*.parquet | wc -l       # 803
```

### 13.4 Dựng lại `data/pho_nen`, dữ liệu P3, kiểm md5, kiểm thử trên máy thuê

**Bước 1. Dựng lại `data/pho_nen` y hệt 11.4, nối dữ liệu dự án và đoạn ngắn:**

```bash
deactivate 2>/dev/null; cd ~
DS=pho_nen PHO_DIR=~/PhoAudiobook LINK_DATA="da_giong_v2b=$HOME/da_giong_v2b doan_ngan=$HOME/doan_ngan" \
BUILD_ARGS="--loai-tru-test $HOME/pho/test_loai_tru.tsv" \
  bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_pho_nen.log
cd ~/Matcha-TTS && md5sum data/pho_nen/filelists/{train,val,train_thu}.txt data/pho_nen/{val_zs,test_pabs,test_pabu}.tsv
```

Sáu md5 phải khớp bảng ở 11.4. Đặc biệt `train_thu.txt` phải là `8d6bd37fafb697376ef27c238ab5498d` và `val_zs.tsv` phải là
`338f843a731ab314c5c97477975a5360`. Lệch thì **dừng, chưa train**.

**Bước 2. Dữ liệu P3** (filelist train = dự án × 2 nối phần PhoAudiobook):

```bash
cd ~/Matcha-TTS && cp -r ~/p3 data/p3
cat data/p3/filelists/du_an.txt data/pho_nen/filelists/train_thu.txt > data/p3/filelists/train.txt
wc -l data/p3/filelists/{du_an,train,val}.txt data/p3/nhan_2b/nhan.tsv
md5sum data/p3/filelists/{du_an,train,val}.txt data/p3/nhan_2b/nhan.tsv
ls data/doan_ngan/wavs | head -3 && ls -la ~/nen/
```

| File | Dòng | md5 |
|---|---|---|
| `du_an.txt` | 21 990 | `cda73643c4bf5e6b4db1652dc6be88ab` |
| `train.txt` | 49 180 | `ac48d98d318bdc2d1e470438b72f8d2b` |
| `val.txt` | 200 | `5ae29226acd7d687cdcbe3e6c7e7fc60` |
| `nhan_2b/nhan.tsv` | 11 196 | `08d86b0f3d138f75dbaebca98a2a8873` |

**Bước 3. Kiểm thử trên máy thuê** (CPU, khoảng 3 phút):

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
git show HEAD:matcha/data/text_mel_datamodule.py > ~/dm_goc.py
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_p3.py --ckpt ~/nen/ct_abc_step=019999.ckpt --goc ~/Matcha-TTS \
  --dm-goc ~/dm_goc.py --mas ~/vi-style-tts/data/matcha/giai_doan_b/mas/train.tsv \
  --the-2b ~/vi-style-tts/data/matcha/giai_doan_b/the_2b.tsv
```

Dòng cuối phải là `[XONG] mọi mục đạt`. Mục nào `[HỎNG]` thì dừng, gửi tôi phần in ra.

### 13.5 Train v2 và đo trong lúc train

**Bước 1. Train v2** (tmux `train`, khoảng 4,2 giờ khi đo chạy song song):

```bash
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=p3_v2
# bị ngắt: python3 matcha/train.py experiment=p3_v2 ckpt_path=logs/p3_v2/checkpoints/last.ckpt
```

Đầu log phải có ba dòng; thiếu dòng nào thì Ctrl+C:

- `[InitWeights] khởi tạo hàng ID: 7 = hàng 1; 8 = hàng 2`
- `[InitWeights] đã nạp trọng số từ /root/nen/ct_abc_step=019999.ckpt (epoch 16, step 20000)`
- Hydra in `train_filelist_path: data/p3/filelists/train.txt` và `so_khung_audio_mau: 259`.

Ghi lại it/s. Checkpoint là `logs/p3_v2/checkpoints/p3_v2_step=004999.ckpt`, 009999, 014999, 019999.

**Bước 2. Đo v1 rồi từng mốc v2** (tmux `do`, dùng chung GPU):

```bash
tmux -u new -s do
cd ~/Matcha-TTS
bash ~/vi-style-tts/matcha_prep/do_p3.sh moc ~/nen/ct_abc_step=019999.ckpt
bash ~/vi-style-tts/matcha_prep/do_p3.sh cho p3_v2 4
```

- Lệnh đầu đo v1 làm mốc so sánh, chạy ngay khi bắt đầu train, khoảng 40 phút.
- Lệnh `cho` tự đợi mốc mới (kiểm mỗi 5 phút) và đo lần lượt; mỗi mốc khoảng 40 phút; đủ 4 mốc thì dừng.
- Bảng từng mốc ở `~/Matcha-TTS/do_p3/val200/_bao_cao_<mốc>/bao_cao.md`.
- Bị ngắt: chạy lại đúng lệnh; phần đã sinh, đã chấm bỏ qua.

**Bước 3. Sao lưu** (WSL, cửa sổ riêng, để chạy suốt lần thuê):

```bash
while true; do
  for r in p3_v2 p3_2b; do rsync -ahP --partial --mkpath thue:~/Matcha-TTS/logs/$r/ /mnt/e/Research/Final/runs/matcha_$r/; done
  date; sleep 1800
done
```

### 13.6 Train 2b và đo

Chạy ngay khi v2 in `` `Trainer.fit` stopped: `max_steps=20000` reached. ``, không đợi đo v2 xong.

**Bước 1. Train 2b** (tmux `train`):

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=p3_2b
# bị ngắt: python3 matcha/train.py experiment=p3_2b ckpt_path=logs/p3_2b/checkpoints/last.ckpt
```

Đầu log phải có thêm `[InitWeights] 2b: checkpoint chưa có 2 tensor lớp chiếu nhãn, giữ khởi tạo 0`, cùng hai dòng như v2.

**Bước 2. Đo các mốc 2b** (tmux `do`, sau khi `cho p3_v2 4` in `[XONG]`):

```bash
cd ~/Matcha-TTS && bash ~/vi-style-tts/matcha_prep/do_p3.sh cho p3_2b 4
```

Mỗi mốc 2b gồm sinh hai lượt trên 168 câu, mỗi câu một `[nhấn]`. Số đo từng từ được nhấn ghi ở
`do_p3/val200/p3_2b_step<mốc>_round_t0.3_k1_sc_the_2b_hifigan_ft_idaudio/hai_luot.tsv`.

### 13.7 Bảng gộp và phần số đo của các luật

Khi `cho p3_2b 4` in `[XONG]` (tmux `do`, khoảng 15 phút):

```bash
cd ~/Matcha-TTS && bash ~/vi-style-tts/matcha_prep/do_p3.sh quyet
cat do_p3/_giai_doan_c/bao_cao_giai_doan_c.md
```

Báo cáo có các luật sau:

- P3-6: rào zero-shot của từng mốc.
- P3-1: mốc v2 được chọn.
- P3-2: phần số đo.
- P3-4: đệm câu ngắn.
- P3-5: vocoder.
- 2b-1: mốc 2b được chọn, khớp điều khiển.
- 2b-2: lỗi ở từ được nhấn.

Gửi tôi toàn bộ file đó. P3-5 không đạt thì làm 13.8 trước khi trả máy. Đạt thì sang 13.9.

### 13.8 Có điều kiện: tinh chỉnh tiếp HiFi-GAN trên mel của v2 (luật P3-5 không đạt)

Thay `<MỐC>` bằng mốc v2 đã chọn trong báo cáo, sáu chữ số, ví dụ `009999`.

**Bước 1. Đẩy mốc HiFi-GAN cuối của mục 12** (WSL, khoảng 2 GB):

```bash
rsync -avhP --mkpath /mnt/e/Research/Final/runs/hifigan_ft/g_00062098 /mnt/e/Research/Final/runs/hifigan_ft/do_00062098 thue:~/nen/hifigan/
```

**Bước 2. Mel GTA của v2 và mel suy luận để nghe** (máy thuê, như 12.4):

```bash
cd ~/Matcha-TTS && source .venv/bin/activate
CK="logs/p3_v2/checkpoints/p3_v2_step=<MỐC>.ckpt"; SPK=~/vi-style-tts/matcha_prep/speakers.tsv
python3 tools_vi/gta_mel.py --ckpt "$CK" --speakers $SPK --out ~/gta_v2 \
  --filelist data/da_giong_v2b/filelists/train.txt data/da_giong_v2b/filelists/val.txt 2>&1 | tee ~/gta_v2.log
python3 tools_vi/so_vocoder.py mel --ckpt "$CK" --speakers $SPK --out ~/so_vocoder_v2 --filelist data/da_giong_v2b/filelists/val.txt
```

**Bước 3. Tinh chỉnh tiếp 20 000 bước** (tmux `train`, khoảng 2 giờ):

```bash
python3 tools_vi/train_hifigan.py --gta ~/gta_v2 --out logs/hifigan_ft_v2 --g ~/nen/hifigan/g_00062098 \
  --do ~/nen/hifigan/do_00062098 --mel-nghe ~/so_vocoder_v2/_mel --so-buoc 20000 2>&1 | tee -a ~/hifigan_ft_v2.log
```

Mốc chọn theo luật 1 của mục 3.6, nghe theo luật 2 ở giai đoạn D. Kéo thêm `logs/hifigan_ft_v2` ở 13.9.

### 13.9 Kéo về (WSL) rồi trả máy

Hàm `keo` như 12.8 (8 luồng, mỗi luồng một kết nối riêng):

```bash
ssh -o ControlPath=none -o BatchMode=yes thue 'echo KET_NOI_RIENG_OK'
keo() {
  local src=$1 dst=$2 n=${3:-8} ds=/tmp/keo_$(basename "$1")
  mkdir -p "$dst"
  ssh thue "cd ~/$src && find . -type f -printf '%s %P\n'" | sort -rn | cut -d' ' -f2- > $ds.txt
  echo "$(wc -l < $ds.txt) file -> $dst"
  rm -f $ds.phan_*; split -n r/$n $ds.txt $ds.phan_
  ls $ds.phan_* | xargs -P $n -I{} sh -c 'rsync -ah --partial --files-from="$1" -e "ssh -o ControlPath=none -o BatchMode=yes" "thue:$2/" "$3/" && echo "  xong $(basename $1)" || echo "  LỖI $(basename $1): chạy lại lệnh keo này"' _ {} "$src" "$dst"
}
R=/mnt/e/Research/Final
ssh thue 'du -sh ~/Matcha-TTS/logs/p3_v2 ~/Matcha-TTS/logs/p3_2b ~/Matcha-TTS/do_p3'
keo Matcha-TTS/logs/p3_v2 $R/runs/matcha_p3_v2
keo Matcha-TTS/logs/p3_2b $R/runs/matcha_p3_2b
keo Matcha-TTS/do_p3 $R/do_de_cuong/giai_doan_c
rsync -rcn --itemize-changes thue:~/Matcha-TTS/logs/p3_v2/ $R/runs/matcha_p3_v2/
rsync -rcn --itemize-changes thue:~/Matcha-TTS/logs/p3_2b/ $R/runs/matcha_p3_2b/
rsync -rcn --itemize-changes thue:~/Matcha-TTS/do_p3/ $R/do_de_cuong/giai_doan_c/
```

- Ba lệnh `rsync -rcn` cuối không in file nào thì trả máy.
- In ra file nào thì chạy lại lệnh `keo` tương ứng (file đã đủ được bỏ qua) rồi kiểm lại.
- Nhớ để `keo` thư mục `logs/hifigan_ft_v2` nếu đã làm 13.8.
- Wav của `do_p3` (vài GB) cần cho trang nghe của giai đoạn D.

## 14. Danh sách bước của giai đoạn C (bản để làm theo)

_Ghi 26/11/2026, sửa 27/11/2026. Bước 0 và 0b đã xong. Bước 0 không thêm vocoder zero-shot (luật 2 của Z1 không đạt).
Bước 0b đạt Z1-3b, và nhóm đồng ý train tiếp mô hình nền tới 400k (`docs/KE_HOACH_KHOA_LUAN.md` mục 3.7, Z1: kế hoạch
train tiếp, luật dừng sớm Z1-3c). Chuỗi train: nền 200k → 400k, `pho_nen_c_moi`, `ct_abc_moi` (v1 mới), v2, 2b. Sẵn sàng
thuê từ Bước 1. Chi tiết và giải thích của v2, 2b ở 13.0–13.9; mục này là danh sách làm theo từ đầu đến cuối._

### Bước 0. Đo zero-shot tầng 1 ở máy nhà (trước khi thuê) — xong 26/11/2026

**Mục tiêu:** biết zero-shot đang giống đến đâu theo ECAPA (có sàn là người lạ cùng giới, trần là chính người đó), và việc
nào đáng làm: chỉnh lúc sinh (T, CFG, audio mẫu dài hơn), vocoder, hay train thêm. Chạy trong PowerShell, chỉ dùng CPU.

Sinh, khoảng 1 giờ (8 cách sinh × 25 câu val_zs, cộng 2 file audio của bạn × 5 câu):
```powershell
conda activate matcha_demo
cd E:\Research\Final
python matcha_prep/zs_tang1.py sinh
```
Mỗi cách in `[i/16] xong sau … phút`; dòng cuối phải là `[XONG] sinh`.

Đo, khoảng 30 phút (ECAPA mọi file, ASR PhoWhisper-medium cho 5 cách của `ct_abc` và câu thật):
```powershell
conda activate danh_gia
cd E:\Research\Final
python matcha_prep/zs_tang1.py do
```
ASR in `… file, … phút, còn khoảng … phút`; dòng cuối phải là `[XONG] đo`.

Phân tích, dưới 1 phút:
```powershell
conda activate matcha_demo
cd E:\Research\Final
python matcha_prep/zs_tang1.py phan-tich
```
Kết quả trong `E:\Research\Final\do_zs_tang1\`: `bao_cao_tang1.md` (bảng và kết luận theo luật), `nghe.html` (mở bằng trình
duyệt để nghe), `tom_tat.json`. Lệnh nào bị ngắt thì chạy lại đúng lệnh đó; phần đã xong được bỏ qua.

Kết quả 26/11: web 58 % giống trên val_zs. T 0,667, CFG 2, audio mẫu 6 s và vocoder ft050k đều không đạt. Train thêm đạt
trên giấy nhưng phần tăng dồn vào 2/5 người, nên kiểm thêm ở Bước 0b.

### Bước 0b. Kiểm xu hướng của mô hình nền qua 21 mốc ở máy nhà (trước khi thuê) — xong 27/11/2026

Kết quả: mỗi lần gấp đôi số bước, SECS cặp tăng +0,045 ± 0,018; cả 5/5 người tăng; GPU khớp CPU. Đạt Z1-3b.

**Mục tiêu:** biết mô hình nền còn giống người lạ hơn khi train thêm hay không, trước khi quyết khoảng 30 giờ thuê. Sinh 25
câu val_zs ở 21 mốc (100k–200k, mỗi 5 000 bước), đo SECS cặp, ước lượng mức tăng mỗi lần gấp đôi số bước (luật Z1-3b).

Chạy trong PowerShell trên GPU máy nhà (RTX 2050 4 GB; sinh và ECAPA đều dưới 1 GB VRAM). Nên tắt game và ứng dụng dùng
GPU trước khi chạy. CUDA cho nhiễu khác CPU dù cùng seed, nên sinh lại đủ 21 mốc vào thư mục mới `do_zs_xu_huong_gpu`. Ba
mốc chung với Bước 0 (chạy CPU) dùng để kiểm lệch.

Sinh, khoảng 10–15 phút (ước tính; 21 mốc × 25 câu):
```powershell
conda activate matcha_demo
cd E:\Research\Final
python matcha_prep/zs_tang1.py sinh --xu-huong --gpu --out E:\Research\Final\do_zs_xu_huong_gpu
```
Dòng đầu là `[CÂU] … giữ 125/141 câu`. Mỗi câu in `rtf …`, trên GPU nhỏ hơn nhiều so với 0,5–0,6 của CPU. Mỗi mốc in
`[i/21] xong sau … phút`; dòng cuối phải là `[XONG] sinh`.

Đo, khoảng 2–3 phút (ECAPA cho 525 câu sinh, 25 câu thật, 25 audio mẫu; không cần ASR):
```powershell
conda activate danh_gia
cd E:\Research\Final
python matcha_prep/zs_tang1.py do --gpu --out E:\Research\Final\do_zs_xu_huong_gpu
```
Dòng đầu là `[ĐO] … thiết bị cuda`. Không có dòng `[ASR]`. Dòng cuối phải là `[XONG] đo`.

Phân tích, dưới 1 phút:
```powershell
conda activate matcha_demo
cd E:\Research\Final
python matcha_prep/zs_tang1.py xu-huong --out E:\Research\Final\do_zs_xu_huong_gpu --so-voi E:\Research\Final\do_zs_tang1
```
Kết quả trong `E:\Research\Final\do_zs_xu_huong_gpu\bao_cao_xu_huong.md` và `xu_huong.json`. Báo cáo gồm bảng 21 mốc, mức
tăng mỗi lần gấp đôi, kết luận theo luật, và mục 4 kiểm lệch GPU so với CPU. Báo cáo không được có dòng "Thiếu … mốc".

Nếu báo `CUDA out of memory`, tắt ứng dụng đang dùng GPU rồi chạy lại đúng lệnh đó; phần đã xong được bỏ qua.

### Bước 1. Kiểm thử CPU ở máy nhà
**Mục đích:** bắt lỗi mã và config, gồm cả ba chặng mới, trước khi tốn tiền thuê.
```powershell
conda activate matcha_demo
cd E:\Research\Final\_demo_moi
python tools_vi/kiem_thu_p3.py --ckpt "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" --goc E:/Research/Matcha-TTS
```
Mất khoảng 2 phút. Dòng cuối phải là `[XONG] mọi mục đạt`.

### Bước 2. Tạo máy, cấu hình SSH tên `thue`, đưa khóa lên máy
**Mục đích:** mọi lệnh sau gõ `ssh thue` mà không hỏi mật khẩu, kể cả các luồng song song mở kết nối riêng ở Bước 3 và 14.

Chọn máy RTX 3090 24 GB, ≥ 16 vCPU, RAM ≥ 32 GB, đĩa ≥ 400 GB. Thời gian thuê khoảng 52 giờ. Trong WSL, điền IP và
cổng:
```bash
IP=<ip>; PORT=<port>
mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/config
cat > ~/.ssh/config_thue <<EOF
Host thue
  HostName $IP
  Port $PORT
  User root
  IdentityFile ~/.ssh/id_ed25519
  ServerAliveInterval 30
  ConnectTimeout 15
  ControlMaster auto
  ControlPath ~/.ssh/cm-%C
  ControlPersist 8h
  StrictHostKeyChecking accept-new
EOF
grep -qxF 'Include ~/.ssh/config_thue' ~/.ssh/config || { { echo 'Include ~/.ssh/config_thue'; cat ~/.ssh/config; } > ~/.ssh/config.moi && mv ~/.ssh/config.moi ~/.ssh/config; }
chmod 600 ~/.ssh/config ~/.ssh/config_thue
ssh-keygen -R "[$IP]:$PORT" >/dev/null 2>&1
ssh thue 'echo OK; nvidia-smi -L'
ls ~/.ssh/id_ed25519.pub 2>/dev/null || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
ssh-copy-id -i ~/.ssh/id_ed25519.pub thue
ssh -o ControlPath=none -o BatchMode=yes thue 'echo KET_NOI_RIENG_OK'
```
`ssh thue` vẫn chạy khi máy chưa có khóa của bạn: bạn gõ mật khẩu một lần, rồi kết nối chung (`ControlMaster`) giữ phiên
đó. Các luồng song song mở kết nối riêng (`ControlPath=none`), phải đăng nhập bằng khóa, nên máy chưa có khóa thì báo
`Permission denied` (27/11/2026 gặp đúng lỗi này). `ssh-copy-id` đưa khóa lên qua kết nối chung, không hỏi lại mật khẩu; khóa
có sẵn thì nó báo `All keys were skipped`, vẫn đúng. Khóa cũng giữ cho vòng sao lưu ở Bước 10 không đứng chờ mật khẩu khi kết
nối chung bị rớt.

Lệnh cuối phải in `KET_NOI_RIENG_OK`. Vẫn `Permission denied` thì khóa có passphrase: chạy
`eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519` trong cửa sổ sẽ chạy Bước 3 và 14, rồi chạy lại lệnh cuối.

### Bước 3. Đẩy code, dữ liệu, checkpoint lên
**Mục đích:** máy thuê có đủ thứ để dựng dữ liệu và train.

Ba checkpoint đẩy lên:
- mô hình nền 199 999, gồm cả trạng thái Adam: điểm bắt đầu train tiếp;
- `ct_abc` cũ: dùng cho kiểm thử và cho nhánh dừng sớm;
- HiFi-GAN ft: dùng khi đo.

Chạy trong WSL. Hai thư mục dữ liệu lớn (3,0 GB với 6 424 file và 0,7 GB với 5 100 file) đẩy bằng hàm `day`. Hàm chia file
thành 8 phần đều theo dung lượng, mỗi phần một kết nối riêng, cả 8 chạy song song trong cùng cửa sổ. Bị ngắt thì chạy lại cả
khối: rsync bỏ qua những file đã đủ. Hàm đã thử ở máy nhà với ssh giả (27/11/2026): đẩy lần đầu, chạy lại, sửa file rồi đẩy
tiếp, ít file hơn số luồng, luồng lỗi đăng nhập; cả 5 trường hợp đều đúng.
```bash
cd /mnt/e/Research/Final
ssh thue 'apt-get update -qq && apt-get install -y -qq rsync tmux python3.10-venv; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h ~ | tail -1; nproc; free -g | sed -n 2p'
rsync -avhP --exclude __pycache__ matcha_prep pipeline thue:~/vi-style-tts/
rsync -avhPR data/matcha/val_ngan data/matcha/giai_doan_b/the_2b.tsv data/matcha/giai_doan_b/mas data/matcha/giai_doan_a/cau_tieng_anh.tsv thue:~/vi-style-tts/
rsync -avhP --mkpath data/pho/test_loai_tru.tsv thue:~/pho/
rsync -avhP --mkpath "runs/matcha_pho_nen/checkpoints/pho_nen_step=199999.ckpt" "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" runs/hifigan_ft/g_00050000 thue:~/nen/
rsync -avhP --mkpath /mnt/e/Research/Matcha-TTS/data/p3/ thue:~/p3/

# day <thư mục ở máy nhà> <thư mục trên máy thuê, tính từ ~> [số luồng]: chia file thành N phần đều theo dung lượng
day() {
  local src=${1%/} dst=$2 n=${3:-8} ds=${TMPDIR:-/tmp}/day_$(basename "$2")
  (cd "$src" && find . -type f -printf '%s %P\n') | sort -rn | cut -d' ' -f2- > "$ds.txt"
  (cd "$src" && find . -mindepth 1 -type d -printf '%P\n') | ssh thue "mkdir -p ~/$dst && cd ~/$dst && xargs -r -d '\n' mkdir -p"
  echo "$(wc -l < "$ds.txt") file -> thue:~/$dst"
  rm -f "$ds".phan_*; split -e -n r/$n "$ds.txt" "$ds".phan_
  ls "$ds".phan_* | xargs -P $n -I{} sh -c 'rsync -ah --partial --files-from="$1" -e "ssh -o ControlPath=none -o BatchMode=yes" "$2/" "thue:$3/" && echo "  xong $(basename $1)" || echo "  LỖI $(basename $1): chạy lại lệnh day này"' _ {} "$src" "$dst"
}
# "thue:$3/" không có "~/": với --files-from, rsync 3.2.7 không mở rộng "~" (xem 12.8).
day /mnt/e/Research/Matcha-TTS/data/da_giong_v2b da_giong_v2b 8
day /mnt/e/Research/Matcha-TTS/data/doan_ngan doan_ngan 8
ssh thue 'du -sh ~/da_giong_v2b ~/doan_ngan; find ~/da_giong_v2b -type f | wc -l; find ~/doan_ngan -type f | wc -l'
```
Mỗi lệnh `day` in 8 dòng `xong` và không có dòng `LỖI`. Lệnh cuối in khoảng `3.0G` và `695M`, rồi `6424` và `5100`. Muốn
xem tiến độ thì mở thêm một cửa sổ WSL: `watch -n 30 "ssh thue 'du -sh ~/da_giong_v2b ~/doan_ngan'"`.

### Bước 4. Cài Matcha và môi trường đo
**Mục đích:** có venv của Matcha (kèm parselmouth cho 2b) để train, và env `~/asr` để đo.

Chạy trên máy thuê, mất 20–30 phút.
```bash
ssh thue
tmux -u new -s xu_ly
CHI_CAI=1 bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_cai.log
~/Matcha-TTS/.venv/bin/python3 -c "import parselmouth; print(parselmouth.__version__)"
python3.10 -m venv ~/asr
~/asr/bin/pip install -q torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
~/asr/bin/pip install -q transformers==4.46.3 speechbrain==1.1.1 soundfile==0.12.1 scipy==1.13.1 numpy==1.26.4 PyYAML==6.0.2 packaging praat-parselmouth==0.4.5
```
Lệnh kiểm parselmouth phải in `0.4.5`.

### Bước 5. Tải PhoAudiobook
**Mục đích:** có dữ liệu để train tiếp mô hình nền và để dựng phần trộn.

Chạy trong một cửa sổ tmux mới, song song với Bước 4.
```bash
cd ~ && source ~/Matcha-TTS/.venv/bin/activate
huggingface-cli login
huggingface-cli download thivux/phoaudiobook --repo-type dataset --local-dir ~/PhoAudiobook
ls ~/PhoAudiobook/data/train-*.parquet | wc -l
```
Lệnh cuối phải ra `803`. Nếu tải bị ngắt, chạy lại đúng lệnh download.

### Bước 6. Dựng lại `data/pho_nen` và kiểm md5
**Mục đích:** dữ liệu y hệt lúc train mô hình nền, để train tiếp đúng chỗ đã dừng.

Luôn chạy với 4 tiến trình, mỗi tiến trình 1 luồng (`--nproc 4` và các biến `*_NUM_THREADS=1`). Mặc định, setup dùng mọi
vCPU, và mỗi tiến trình còn tự mở thêm luồng theo số CPU của máy. Cả hai lần thuê, máy chết ngay sau dòng `lượt A 805/805`:
lượt B và C giải mã audio, toàn tính số thực, nên dồn tải lên mọi nhân. Lần thuê trước và 27/11/2026 đều gặp; cấu hình này
là cấu hình duy nhất đã chạy qua. Số tiến trình và số luồng không làm đổi md5: mẫu được sắp lại theo file và dòng, độ to
tính bằng trung vị. Mất khoảng 1–1,5 giờ (lượt C ghi wav dài nhất, khoảng 40 phút).

Ở cửa sổ tmux thứ hai (Ctrl+B rồi C), ghi RAM và tải 10 giây một lần, để còn số liệu nếu máy chết lần nữa:
```bash
while true; do echo "$(date +%T) RAM $(free -m | awk 'NR==2{print $3"/"$2" MB"}') cgroup $(cat /sys/fs/cgroup/memory.current 2>/dev/null) tai $(cut -d' ' -f1-3 /proc/loadavg)"; sleep 10; done | tee -a ~/ram.log
```
Cửa sổ dựng:
```bash
deactivate 2>/dev/null; cd ~
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DS=pho_nen PHO_DIR=~/PhoAudiobook LINK_DATA="da_giong_v2b=$HOME/da_giong_v2b doan_ngan=$HOME/doan_ngan" BUILD_ARGS="--loai-tru-test $HOME/pho/test_loai_tru.tsv --nproc 4" bash ~/vi-style-tts/matcha_prep/setup_rental.sh 2>&1 | tee ~/setup_pho_nen.log
cd ~/Matcha-TTS && md5sum data/pho_nen/filelists/{train,val,train_thu}.txt data/pho_nen/{val_zs,test_pabs,test_pabu}.tsv
```
`--nproc 4` đứng sau `--nproc $(nproc)` mà setup tự thêm, nên giá trị 4 được dùng. Biến luồng chỉ có tác dụng trong lệnh này,
không ảnh hưởng lúc train. Script chết trước khi ghi `train.txt` thì chạy lại sẽ làm lại từ lượt A; lượt C bỏ qua wav đã ghi
đúng.
Phải khớp:

| File | md5 |
|---|---|
| `train.txt` | `076a97de…` |
| `val.txt` | `5a46d0e7…` |
| `train_thu.txt` | `8d6bd37f…` |
| `val_zs.tsv` | `338f843a…` |
| `test_pabs.tsv` | `515b695c…` |
| `test_pabu.tsv` | `77aaf098…` |

Lệch thì dừng lại, chưa train, gửi kết quả.

### Bước 7. Ghép dữ liệu P3 và `data/ct`, kiểm md5
**Mục đích:** có filelist train của `ct_abc_moi` (`data/ct`) và của v2, 2b (`data/p3`), đúng như đã tính ở máy nhà.
```bash
cd ~/Matcha-TTS && cp -r ~/p3 data/p3
cat data/p3/filelists/du_an.txt data/pho_nen/filelists/train_thu.txt > data/p3/filelists/train.txt
mkdir -p data/ct/filelists && V=data/da_giong_v2b/filelists
{ awk -F'|' '$2 != 6' $V/train.txt; awk -F'|' '$2 != 6' $V/train.txt; cat data/pho_nen/filelists/train_thu.txt; } > data/ct/filelists/train.txt
awk -F'|' '$2 != 6' $V/val.txt > data/ct/filelists/val.txt
wc -l data/p3/filelists/{du_an,train,val}.txt data/p3/nhan_2b/nhan.tsv data/ct/filelists/{train,val}.txt
md5sum data/p3/filelists/{du_an,train,val}.txt data/p3/nhan_2b/nhan.tsv data/ct/filelists/{train,val}.txt
```
Phải ra:

| File | Dòng | md5 |
|---|---|---|
| `p3/.../du_an.txt` | 21 990 | `cda73643…` |
| `p3/.../train.txt` | 49 180 | `ac48d98d…` |
| `p3/.../val.txt` | 200 | `5ae29226…` |
| `nhan.tsv` | 11 196 | `08d86b0f…` |
| `ct/.../train.txt` | 38 986 | `9197ffc3…` |
| `ct/.../val.txt` | 200 | `92da758a…` |

### Bước 8. Kiểm thử trên máy thuê
**Mục đích:** chắc chắn mã chạy đúng với dữ liệu và thư viện trên máy thuê trước khi train.
```bash
cd ~/Matcha-TTS && source .venv/bin/activate
git show HEAD:matcha/data/text_mel_datamodule.py > ~/dm_goc.py
CUDA_VISIBLE_DEVICES=-1 python3 tools_vi/kiem_thu_p3.py --ckpt ~/nen/ct_abc_step=019999.ckpt --goc ~/Matcha-TTS --dm-goc ~/dm_goc.py --mas ~/vi-style-tts/data/matcha/giai_doan_b/mas/train.tsv --the-2b ~/vi-style-tts/data/matcha/giai_doan_b/the_2b.tsv
```
Dòng cuối phải là `[XONG] mọi mục đạt`. Có mục `[HỎNG]` thì dừng lại và gửi phần in ra.

### Bước 9. Chạy chuỗi train, khoảng 47,5 giờ
**Mục đích:** năm chặng chạy nối nhau trong một lệnh, nên GPU không nghỉ giữa các chặng, kể cả ban đêm.

| Chặng | Thời gian |
|---|---|
| Mô hình nền 200k → 400k | 30,5 giờ |
| `pho_nen_c_moi` | 4,4 giờ |
| `ct_abc_moi` | 4,2 giờ |
| v2 | 4,2 giờ |
| 2b | 4,2 giờ |

```bash
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
python3 matcha/train.py experiment=pho_nen_tiep && python3 matcha/train.py experiment=pho_nen_c_moi && python3 matcha/train.py experiment=ct_abc_moi && python3 matcha/train.py experiment=p3_v2 && python3 matcha/train.py experiment=p3_2b
```
Kiểm trong khoảng một giờ đầu:
- Log có `Restored all states from the checkpoint at /root/nen/pho_nen_step=199999.ckpt`. Không có thì Ctrl+C và gửi log.
- Validation chạy một lượt ngay đầu, rồi bước đếm tiếp từ 200 000.
- Sau khoảng 45 phút có `logs/pho_nen_tiep/checkpoints/pho_nen_step=204999.ckpt`. Tốc độ khoảng 1,8 bước/s.

Mỗi lần sang chặng mới, đầu log phải có dòng `[InitWeights] đã nạp trọng số từ` kèm đúng file:

| Chặng | File phải nạp | Dòng phải có thêm |
|---|---|---|
| `pho_nen_c_moi` | `logs/pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt` | — |
| `ct_abc_moi` | `logs/pho_nen_c_moi/checkpoints/pho_nen_c_moi_step=049999.ckpt` | — |
| `p3_v2` | `logs/ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt` | `khởi tạo hàng ID: 7 = hàng 1; 8 = hàng 2` |
| `p3_2b` | `logs/ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt` | `2b: checkpoint chưa có 2 tensor lớp chiếu nhãn` |

Nếu chuỗi bị ngắt (máy khởi động lại), chạy lại chặng đang dở với `ckpt_path=logs/<chặng>/checkpoints/last.ckpt` rồi nối
các chặng sau. Mất kết nối tmux thì không sao, chuỗi vẫn chạy. Ví dụ, ngắt ở chặng mô hình nền:
```bash
python3 matcha/train.py experiment=pho_nen_tiep ckpt_path=logs/pho_nen_tiep/checkpoints/last.ckpt && python3 matcha/train.py experiment=pho_nen_c_moi && python3 matcha/train.py experiment=ct_abc_moi && python3 matcha/train.py experiment=p3_v2 && python3 matcha/train.py experiment=p3_2b
```

### Bước 10. Sao lưu định kỳ về máy nhà
**Mục đích:** nếu máy thuê hỏng thì không mất tiến độ; train lại được từ `last.ckpt`.

Chạy trong một cửa sổ WSL riêng, để chạy suốt lần thuê:
```bash
R=/mnt/e/Research/Final
while true; do for r in pho_nen_tiep pho_nen_c_moi ct_abc_moi; do rsync -ahP --partial --mkpath thue:~/Matcha-TTS/logs/$r/checkpoints/last.ckpt $R/runs/matcha_$r/checkpoints/ 2>/dev/null; done; for r in p3_v2 p3_2b; do rsync -ahP --partial --mkpath thue:~/Matcha-TTS/logs/$r/ $R/runs/matcha_$r/ 2>/dev/null; done; date; sleep 1800; done
```

### Bước 11. Đo tự động v1 mới rồi các mốc v2, 2b
**Mục đích:** có số đo để chọn mốc ngay khi train xong, không phải canh. Lệnh tự chờ tới khi `ct_abc_moi` xong (khoảng
39 giờ sau Bước 9), rồi đo v1 mới và từng mốc.

Mở một tmux riêng trên máy thuê, ngay sau Bước 9:
```bash
tmux -u new -s do
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_p3.sh
until [ -d logs/p3_v2 ]; do sleep 600; done; bash $D moc "logs/ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt" && bash $D cho p3_v2 4 && bash $D cho p3_2b 4
```
Mỗi mốc đo mất khoảng 40 phút. Đo đủ 4 mốc của mỗi bản thì lệnh in `[XONG]`.

### Bước 12. Kiểm dừng sớm ở 300k (máy nhà, GPU)
**Mục đích:** nếu mô hình nền ngừng tăng thì dừng sớm, bớt khoảng 24 giờ thuê (luật Z1-3c).

Lần thuê 27/11 chưa đo bước này kịp lúc: mô hình nền đã chạy tới 400k (14:44 ngày 29/11) rồi mới đo. Luật vẫn quyết v2, 2b
khởi tạo từ đâu, nên đo ngay, đo cả 390k–400k (mục 6, chỉ ghi số, không phải luật).

Làm khi máy thuê đã có mốc 299 999, khoảng 16 giờ sau Bước 9. Kiểm:
```bash
ssh thue 'ls ~/Matcha-TTS/logs/pho_nen_tiep/checkpoints/ | tail -3'
```

Kéo các mốc về (WSL, vài phút, khoảng 240 MB mỗi mốc):
```bash
R=/mnt/e/Research/Final
for b in 289999 294999 299999 389999 394999 399999; do rsync -ahP --partial --mkpath "thue:~/Matcha-TTS/logs/pho_nen_tiep/checkpoints/pho_nen_step=$b.ckpt" $R/runs/matcha_pho_nen_tiep/checkpoints/; done
```
Chưa tới 400k thì bỏ ba mốc 3x9999 khỏi cả hai lệnh.

Sinh, đo, phân tích (PowerShell, GPU máy nhà, khoảng 10 phút):
```powershell
conda activate matcha_demo
cd E:\Research\Final
python matcha_prep/zs_tang1.py sinh --xu-huong --gpu --moc 290000 295000 300000 390000 395000 400000 --out E:\Research\Final\do_zs_xu_huong_gpu
conda activate danh_gia
python matcha_prep/zs_tang1.py do --gpu --out E:\Research\Final\do_zs_xu_huong_gpu
conda activate matcha_demo
python matcha_prep/zs_tang1.py xu-huong --out E:\Research\Final\do_zs_xu_huong_gpu
```

Đọc mục 5 của `E:\Research\Final\do_zs_xu_huong_gpu\bao_cao_xu_huong.md` (mục 6 chỉ ghi số):
- **Tiếp:** không làm gì thêm.
- **Dừng:** làm Bước 12b ngay.

### Bước 12b. Chỉ khi mục 5 báo Dừng: quay về kế hoạch ban đầu
**Mục đích:** v2 và 2b khởi tạo từ `ct_abc` cũ, bỏ hai chặng `pho_nen_c_moi` và `ct_abc_moi`.

Chạy từ một cửa sổ `ssh thue` mới, không mở trong tmux:
```bash
tmux kill-session -t train; tmux kill-session -t do; tmux kill-session -t v1cu 2>/dev/null
tmux -u new -s train
cd ~/Matcha-TTS && source .venv/bin/activate
export V1_CKPT=$HOME/nen/ct_abc_step=019999.ckpt
python3 matcha/train.py experiment=p3_v2 && python3 matcha/train.py experiment=p3_2b
```
Log v2 phải có `đã nạp trọng số từ /root/nen/ct_abc_step=019999.ckpt`.

Tách khỏi tmux (Ctrl+B rồi D), rồi chạy:
```bash
tmux -u new -s do
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_p3.sh
bash $D moc ~/nen/ct_abc_step=019999.ckpt && bash $D cho p3_v2 4 && bash $D cho p3_2b 4
```

### Bước 12c. Đo `ct_abc` cũ trên cùng máy, cùng lệnh đo với v1 mới
**Mục đích:** so v1 mới (`ct_abc_moi`) với v1 cũ ở chế độ chọn giọng: tác dụng của nền 400k, và bản nào làm v1 của web khi
P3 trượt. Số đo `ct_abc` cũ ở máy nhà không so được (khác GPU). Đo khoảng 40 phút, chạy chung GPU lúc v2 đang train như các
mốc v2, nên không thêm giờ thuê. Nhánh dừng sớm (12b) đã đo `ct_abc`, khi đó bỏ bước này.

Mở tmux riêng trên máy thuê, lệnh tự chờ tới khi đo xong v1 mới (khóa `.khoa` của `do_p3.sh` xếp lượt với cửa sổ `do`):
```bash
tmux -u new -s v1cu
cd ~/Matcha-TTS && D=~/vi-style-tts/matcha_prep/do_p3.sh
until [ -f do_p3/.xong_ct_abc_moi_step019999 ]; do sleep 120; done; bash $D moc ~/nen/ct_abc_step=019999.ckpt
```
Xong khi in `[XONG MỐC] ct_abc_step019999`. Bảng gộp của Bước 13 có cả hai dòng v1.

### Bước 12d. Train `ct_doi_chung` 10 000 bước sau 2b
**Mục đích:** bậc đầu của bậc thang RQ1 (`ct_doi_chung` → `ct_a` → `ct_abc`, so ở mốc 9 999). Dữ liệu `data/ct` cần
`train_thu` của PhoAudiobook, chỉ có trên máy thuê này. Khoảng 2–2,5 giờ, chạy chung GPU với lúc đo các mốc 2b cuối.

Mở tmux riêng trên máy thuê, lệnh tự chờ 2b train xong:
```bash
tmux -u new -s dc
cd ~/Matcha-TTS && source .venv/bin/activate
until [ -f "logs/p3_2b/checkpoints/p3_2b_step=019999.ckpt" ] && ! pgrep -f "matcha/train.py" > /dev/null; do sleep 300; done; python3 matcha/train.py experiment=ct_doi_chung trainer.max_steps=10000
```
Log phải có `[InitWeights] đã nạp trọng số từ /root/nen/pho_nen_step=199999.ckpt`; xong khi có
`logs/ct_doi_chung/checkpoints/ct_doi_chung_step=009999.ckpt`.

### Bước 12e. Kéo wav `train_thu` về máy nhà
**Mục đích:** mọi lần tinh chỉnh sau (giọng mới, RQ4b) đều trộn `train_thu`. Có sẵn ở nhà thì lần thuê sau đẩy 14 GB, không
phải tải lại 167 GB PhoAudiobook rồi dựng lại. 27 190 file, khoảng 14 GB, chạy lúc nào cũng được trước khi trả máy.

Chạy trong WSL (khóa có passphrase thì `eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519` trước):
```bash
P=/mnt/e/Research/Final/data/matcha/pho_nen
md5sum $P/filelists/train_thu.txt
cut -d'|' -f1 $P/filelists/train_thu.txt | sed 's#^data/pho_nen/##' > /tmp/thu.txt; wc -l /tmp/thu.txt
rm -f /tmp/thu.phan_*; split -e -n r/8 /tmp/thu.txt /tmp/thu.phan_
ls /tmp/thu.phan_* | xargs -P 8 -I{} sh -c 'rsync -ah --partial --files-from="$1" -e "ssh -o ControlPath=none -o BatchMode=yes" thue:Matcha-TTS/data/pho_nen/ "$2/" && echo "  xong $(basename $1)" || echo "  LỖI $(basename $1): chạy lại khối này"' _ {} $P
while read f; do [ -s "$P/$f" ] || echo "$f"; done < /tmp/thu.txt | wc -l
```
md5 phải bắt đầu bằng `8d6bd37f`, `wc -l` in 27190, 8 dòng `xong`, lệnh cuối in `0`.
**Mục đích:** biết chọn mốc v2 nào, mốc 2b nào, và có cần tinh chỉnh HiFi-GAN ngay trên máy thuê không.

Chạy sau khi `cho p3_2b 4` in `[XONG]`:
```bash
cd ~/Matcha-TTS && bash ~/vi-style-tts/matcha_prep/do_p3.sh quyet
cat do_p3/_giai_doan_c/bao_cao_giai_doan_c.md
```
Gửi toàn bộ báo cáo này. Nếu luật P3-5 (vocoder) không đạt, đừng trả máy: tinh chỉnh tiếp HiFi-GAN khoảng 2 giờ theo 13.8,
với mốc v2 đã chọn.

### Bước 14. Kéo kết quả về rồi trả máy
**Mục đích:** có đủ checkpoint và wav ở máy nhà cho giai đoạn D. Chỉ kéo những checkpoint sẽ dùng, vì ổ E: còn khoảng
32 GB.

Chạy trong WSL:
```bash
ssh -o ControlPath=none -o BatchMode=yes thue 'echo KET_NOI_RIENG_OK'
keo() {
  local src=$1 dst=$2 n=${3:-8} ds=/tmp/keo_$(basename "$1")
  mkdir -p "$dst"
  ssh thue "cd ~/$src && find . -type f -printf '%s %P\n'" | sort -rn | cut -d' ' -f2- > $ds.txt
  echo "$(wc -l < $ds.txt) file -> $dst"
  rm -f $ds.phan_*; split -n r/$n $ds.txt $ds.phan_
  ls $ds.phan_* | xargs -P $n -I{} sh -c 'rsync -ah --partial --files-from="$1" -e "ssh -o ControlPath=none -o BatchMode=yes" "thue:$2/" "$3/" && echo "  xong $(basename $1)" || echo "  LỖI $(basename $1): chạy lại lệnh keo này"' _ {} "$src" "$dst"
}
R=/mnt/e/Research/Final
CK="pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt pho_nen_c_moi/checkpoints/pho_nen_c_moi_step=049999.ckpt ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt ct_doi_chung/checkpoints/ct_doi_chung_step=009999.ckpt"
keo Matcha-TTS/logs/p3_v2 $R/runs/matcha_p3_v2
keo Matcha-TTS/logs/p3_2b $R/runs/matcha_p3_2b
keo Matcha-TTS/do_p3 $R/do_de_cuong/giai_doan_c
for r in pho_nen_tiep pho_nen_c_moi ct_abc_moi ct_doi_chung; do rsync -ah --partial --mkpath --exclude 'checkpoints/' thue:~/Matcha-TTS/logs/$r/ $R/runs/matcha_$r/; done
for f in $CK; do rsync -ahP --partial --mkpath "thue:~/Matcha-TTS/logs/$f" "$R/runs/matcha_${f%%/*}/checkpoints/"; done
rsync -rcn --itemize-changes thue:~/Matcha-TTS/logs/p3_v2/ $R/runs/matcha_p3_v2/
rsync -rcn --itemize-changes thue:~/Matcha-TTS/logs/p3_2b/ $R/runs/matcha_p3_2b/
rsync -rcn --itemize-changes thue:~/Matcha-TTS/do_p3/ $R/do_de_cuong/giai_doan_c/
for f in $CK; do rsync -cn --itemize-changes "thue:~/Matcha-TTS/logs/$f" "$R/runs/matcha_${f%%/*}/checkpoints/"; done
```
Các lệnh `rsync -rcn` và `rsync -cn` cuối không in file nào thì trả máy được. In ra file nào thì chạy lại lệnh kéo tương
ứng, rồi kiểm lại. Ở nhánh dừng sớm, ba checkpoint mới không có, nên bỏ qua lỗi "No such file" của các dòng có `$CK`.

Tổng thời gian thuê khoảng 52 giờ (dừng sớm ở 300k thì khoảng 28 giờ). Cộng khoảng 2 giờ nếu P3-5 không đạt (13.8).
Lần thuê 27/11: máy chạy 1,40–1,49 bước/s thay vì 1,83, nên chuỗi khoảng 60–65 giờ, cộng khoảng 2–2,5 giờ cho
`ct_doi_chung` (12d).

**Kết thúc lần thuê 27–30/11/2026.** Đã trả máy ngày 30/11, sau khi các lệnh kiểm `rsync -cn` không in file nào. Nhánh đã
chạy: dừng sớm (12b), vì Z1-3c đo muộn ở 400k. Không cần 13.8, vì P3 không đạt. Kết quả và vị trí file:
`docs/TOM_TAT_THUE_MAY_27-30-11-2026.md`. Lần thuê sau không phải kéo lại `train_thu`, vì wav đã ở
`data/matcha/pho_nen/wavs/`; chỉ train lại mô hình nền đầy đủ mới cần tải lại PhoAudiobook.

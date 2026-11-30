#!/usr/bin/env bash
# =============================================================================
# Dựng Matcha-TTS + bộ đa giọng data/Processed trên máy thuê (Linux x86_64 + GPU NVIDIA) — THUE_MAY.md mục 3.5
#
#   PROCESSED=~/Processed bash setup_rental.sh     # cài đặt -> dựng dữ liệu -> mel stats -> kiểm tra -> chạy thử CPU + GPU
#   DATA_DIR=~/da_giong bash setup_rental.sh       # dùng bộ đã dựng sẵn (rsync lên) thay vì dựng lại
#   SKIP_SMOKE=1 bash setup_rental.sh              # bỏ hai lần chạy thử
#   DS=da_giong_v2 PROCESSED=~/Processed_v2 BUILD_ARGS="--van-ban v3 ..." bash setup_rental.sh   # v2, THUE_MAY.md mục 3.5
#   CHI_CAI=1 bash setup_rental.sh                 # chỉ bước 0-3 (cài Matcha + .venv), ví dụ để khảo sát PhoAudiobook
#   DS=pho_nen PHO_DIR=~/PhoAudiobook LINK_DATA="da_giong_v2b=$HOME/da_giong_v2b" \
#     BUILD_ARGS="--them data/da_giong_v2b --loai-tru-test $HOME/pho/test_loai_tru.tsv" bash setup_rental.sh
#                                                  # mô hình nền lai: build_pho_nen.py, THUE_MAY.md mục 10
#   LINK_DATA="ten=đường_dẫn ..."                  # liên kết thêm data/<ten> (filelist của bộ này trỏ vào bộ khác)
#
# Cần sẵn: git, python3.10 hoặc 3.11 (có venv), nvidia-smi, thư mục project tại $PROJ (matcha_prep/, pipeline/),
# clip tại $PROCESSED và transcript $ASR_FILE (asr_processed.py, THUE_MAY.md mục 3.4).
# Chạy lại được: bước nào đã xong thì bỏ qua hoặc làm lại vô hại.
# =============================================================================
set -euo pipefail

PROJ="${PROJ:-$HOME/vi-style-tts}"
WORK="${WORK:-$HOME/Matcha-TTS}"
PY="${PY:-python3.10}"
COMMIT=bd4d90d93214b37f7a159cf205ae85762c2c10aa
DS="${DS:-da_giong}"                                             # tên config data + experiment, thư mục data/$DS (v2: DS=da_giong_v2)
DATA_DIR="${DATA_DIR:-}"                                         # trống: dựng lại từ $PROCESSED | đường dẫn: bộ đã dựng
PROCESSED="${PROCESSED:-$HOME/Processed}"
ASR_FILE="${ASR_FILE:-$PROCESSED/_asr/PhoWhisper-large.jsonl}"
BUILD_ARGS="${BUILD_ARGS:-}"                                     # tùy chọn thêm cho build_da_giong.py / build_pho_nen.py
PHO_DIR="${PHO_DIR:-$HOME/PhoAudiobook}"                         # DS=pho_nen: thư mục tải PhoAudiobook (data/*.parquet)
LINK_DATA="${LINK_DATA:-}"                                       # "ten=đường_dẫn ..." -> data/<ten>
NPROC="$(nproc)"
NUM_WORKERS="${NUM_WORKERS:-$(( NPROC > 8 ? 8 : NPROC ))}"
export HF_HUB_DOWNLOAD_TIMEOUT=60

step() { echo; echo "===== $* ====="; }
die()  { echo "[LỖI] $*" >&2; exit 1; }

# -----------------------------------------------------------------------------
step "0. Kiểm tra máy"
command -v nvidia-smi >/dev/null || die "không có nvidia-smi — máy không có GPU NVIDIA hoặc thiếu driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
command -v "$PY" >/dev/null || die "không có $PY. Đặt PY=python3.11 nếu máy có 3.11"
"$PY" -c 'import sys; v = sys.version_info[:2]; assert v in ((3, 10), (3, 11)), v' \
  || die "cần Python 3.10/3.11: numpy 1.24.3 dùng để build MAS không có bản cho 3.12+"
# MAS là extension Cython -> cần gcc và header Python; image thuê GPU thường thiếu header
PY_INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
PY_DEV="$("$PY" -c 'import sys; print("python%d.%d-dev" % sys.version_info[:2])')"
if ! command -v gcc >/dev/null || [ ! -f "$PY_INC/Python.h" ]; then
  echo "thiếu gcc hoặc $PY_INC/Python.h -> cài build-essential $PY_DEV"
  command -v apt-get >/dev/null || die "không có apt-get: tự cài gcc và header Python cho $PY rồi chạy lại"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential "$PY_DEV"
  [ -f "$PY_INC/Python.h" ] || die "đã cài $PY_DEV nhưng vẫn không thấy $PY_INC/Python.h"
fi
[ -f "$PROJ/matcha_prep/vi_frontend.py" ] || die "không thấy $PROJ/matcha_prep — upload thư mục project trước"
[ -f "$PROJ/pipeline/p5_build.py" ]        || die "không thấy $PROJ/pipeline/p5_build.py"
echo "vCPU: $NPROC -> num_workers=$NUM_WORKERS | đĩa trống ở \$HOME: $(df -h "$HOME" | awk 'NR==2{print $4}') (cần >= 40G)"

# -----------------------------------------------------------------------------
step "1. Clone Matcha-TTS @ bd4d90d"
[ -d "$WORK/.git" ] || git clone https://github.com/shivammehta25/Matcha-TTS.git "$WORK"
git -C "$WORK" checkout -q "$COMMIT"
cd "$WORK"

# -----------------------------------------------------------------------------
step "2. Môi trường Python (.venv)"
# .venv hỏng từ lần chạy trước (thiếu ensurepip / bị ngắt: Python 3.10 tạo thư mục nhưng chưa ghi bin/activate) -> tạo lại
"$PY" -c "import ensurepip" 2>/dev/null || {
  echo "thiếu ${PY_DEV%-dev}-venv (ensurepip) -> cài"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${PY_DEV%-dev}-venv"
}
[ -f .venv/bin/activate ] || { rm -rf .venv; "$PY" -m venv .venv; }
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip wheel "setuptools<81"   # tensorboard 2.18 cần pkg_resources (bị bỏ từ setuptools 81)
pip install -q torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install -q -r "$PROJ/matcha_prep/requirements_rental.txt"
pip install -e . --no-deps          # không -q: lỗi biên dịch MAS phải hiện đầy đủ
python3 -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"

# -----------------------------------------------------------------------------
step "3. Chép phần tiếng Việt vào Matcha"
git checkout -q -- matcha/text/cleaners.py matcha/text/symbols.py   # về bản gốc trước khi ghi đè, để chạy lại an toàn
cp "$PROJ/matcha_prep/symbols_vi.py" matcha/text/symbols.py
cp -r "$PROJ/matcha_prep/matcha_overlay/." .
rm -rf vi_tts && mkdir vi_tts
cp -r "$PROJ/matcha_prep" "$PROJ/pipeline" vi_tts/
# num_workers, n_spks, batch_size chỉ nằm ở da_giong.yaml; da_giong_v2, thu_A, thu_B kế thừa từ đó
sed -i "s/^num_workers: [0-9]*/num_workers: $NUM_WORKERS/" configs/data/da_giong.yaml
grep -E "^(num_workers|n_spks|batch_size):" configs/data/da_giong.yaml
if [ "${CHI_CAI:-0}" = 1 ]; then
  step "XONG (CHI_CAI=1: chỉ cài, chưa dựng dữ liệu)"
  echo "Môi trường: cd $WORK && source .venv/bin/activate"
  exit 0
fi

# -----------------------------------------------------------------------------
step "4. Dữ liệu -> data/$DS"
mkdir -p data
for muc in $LINK_DATA; do                       # bộ khác mà filelist của data/$DS trỏ vào (pho_nen: data/da_giong_v2b)
  ten="${muc%%=*}"; dich="${muc#*=}"
  [ -f "$dich/filelists/train.txt" ] || die "LINK_DATA: không thấy $dich/filelists/train.txt"
  if [ -e "data/$ten" ] && [ ! -L "data/$ten" ]; then echo "data/$ten đã có (không phải liên kết) — giữ nguyên"
  else ln -sfn "$(realpath "$dich")" "data/$ten"; echo "data/$ten -> $(realpath "$dich")"; fi
done
if [ -f "data/$DS/filelists/train.txt" ]; then
  echo "đã có data/$DS — bỏ qua (xóa thư mục đó để dựng lại, ví dụ sau khi bổ sung ASR)"
elif [ -n "$DATA_DIR" ]; then
  [ -f "$DATA_DIR/filelists/train.txt" ] || die "không thấy $DATA_DIR/filelists/train.txt"
  ln -sfn "$(realpath "$DATA_DIR")" "data/$DS"   # liên kết, không chép thêm vài GB
elif [ "$DS" = pho_nen ]; then
  ls "$PHO_DIR"/data/train-*.parquet >/dev/null 2>&1 || die "không thấy $PHO_DIR/data/train-*.parquet — tải PhoAudiobook trước (THUE_MAY.md mục 10)"
  # -I: parquet tải về là dữ liệu không tin cậy. ID ghi vào speakers_pho.tsv của PROJECT (vi_tts/ bị xóa mỗi lần setup)
  # shellcheck disable=SC2086
  python3 -I vi_tts/matcha_prep/build_pho_nen.py --pho "$PHO_DIR" --out "data/$DS" --wav-prefix "data/$DS/wavs" \
    --speakers-pho "$PROJ/matcha_prep/speakers_pho.tsv" --nproc "$NPROC" $BUILD_ARGS
else
  [ -f "$ASR_FILE" ] || die "không thấy $ASR_FILE — chạy asr_processed.py trước (THUE_MAY.md mục 3.4)"
  # shellcheck disable=SC2086
  python3 vi_tts/matcha_prep/build_da_giong.py --processed "$PROCESSED" --asr "$ASR_FILE" --out "data/$DS" \
    --wav-prefix "data/$DS/wavs" $BUILD_ARGS
fi

# -----------------------------------------------------------------------------
step "5. Thống kê mel (mel_mean / mel_std) -> configs/data/$DS.yaml"
# Train từ đầu nên tính trên chính train.txt, bằng script của Matcha. Lưu kèm bộ dữ liệu (mel_stats.json): chạy lại
# setup (bước 3 chép đè config bằng bản có ???) vẫn ra đúng số cũ. Đã train rồi thì số này CỐ ĐỊNH.
CFG="configs/data/$DS.yaml"
grep -q "^data_statistics:" "$CFG" || CFG=configs/data/da_giong.yaml    # da_giong_v2 kế thừa mel stats cố định của v1
if grep -q "^  mel_mean: ???" "$CFG"; then
  if [ ! -f "data/$DS/mel_stats.json" ]; then
    python3 matcha/utils/generate_data_statistics.py -i "$DS.yaml" -b 64 -f
    mv "$DS.json" "data/$DS/mel_stats.json"
  fi
  read -r MEAN STD < <(python3 -c "import json; d = json.load(open('data/$DS/mel_stats.json')); print(round(d['mel_mean'], 6), round(d['mel_std'], 6))")
  sed -i "s/^  mel_mean: ???.*/  mel_mean: $MEAN/; s/^  mel_std: ???.*/  mel_std: $STD/" "$CFG"
fi
grep -A2 "^data_statistics:" "$CFG"
grep -qE "^  mel_(mean|std): \?\?\?" "$CFG" && die "$CFG vẫn còn ??? ở mel_mean/mel_std sau khi tính mel stats"

# -----------------------------------------------------------------------------
step "6. Kiểm tra dữ liệu, bộ ký hiệu, MAS, frontend"
DS="$DS" python3 - <<'EOF'
import os, random, re, sys
import soundfile as sf
sys.path.insert(0, "vi_tts/matcha_prep")
import symbols_vi, vi_frontend
from matcha.text.symbols import symbols
import matcha.utils.monotonic_align.core  # noqa: F401  (MAS đã build)
from matcha.models.matcha_tts import MatchaTTS  # noqa: F401

ds = os.environ["DS"]
tim = lambda f: re.search(r"^n_spks:\s*(\d+)", open(f).read(), re.M)
n_spks = int((tim(f"configs/data/{ds}.yaml") or tim("configs/data/da_giong.yaml")).group(1))   # v2 kế thừa da_giong
assert symbols == symbols_vi.symbols and len(symbols) == 229, "matcha/text/symbols.py lệch symbols_vi.py"
lines = open(f"data/{ds}/filelists/train.txt", encoding="utf-8").read().splitlines()
val = open(f"data/{ds}/filelists/val.txt", encoding="utf-8").read().splitlines()
spks = sorted({int(l.split("|")[1]) for l in lines + val})
assert spks and spks[-1] < n_spks, f"ID giọng {spks} vượt n_spks={n_spks}"
for line in random.Random(0).sample(lines, min(300, len(lines))):
    path, spk, ipa = line.split("|")
    info = sf.info(path)
    assert info.samplerate == 22050 and info.channels == 1, line
    assert all(c in symbols for c in ipa), line
assert vi_frontend.selftest() == 0, "vi_frontend selftest lỗi"
print(f"\n[OK] symbols, MAS, filelist ({len(lines)} train / {len(val)} val, giọng {spks}, n_spks {n_spks}), wav, frontend")
EOF

# -----------------------------------------------------------------------------
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  step "7. Chạy thử khô trên CPU: 1 batch train + 1 batch val + vẽ ảnh validation"
  python3 matcha/train.py experiment="$DS" debug=fdr run_name="${DS}_debug" trainer.precision=32

  step "8. Chạy thử GPU với 320 câu DÀI NHẤT (bộ nhớ lúc tệ nhất ở batch 32)"
  DS="$DS" python3 - <<'EOF'
import csv, os
from pathlib import Path
import soundfile as sf
ds = os.environ["DS"]
lines = open(f"data/{ds}/filelists/train.txt", encoding="utf-8").read().splitlines()
# Độ dài lấy từ metadata.tsv (cột id = tên file, duration_s): pho_nen có ~280 000 file, sf.info từng file rất lâu
dai = {}
if Path(f"data/{ds}/metadata.tsv").is_file():
    with open(f"data/{ds}/metadata.tsv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if (r.get("duration_s") or "").strip():
                dai[r["id"]] = float(r["duration_s"])
def giay(l):
    p = l.split("|")[0]
    return dai[Path(p).stem] if Path(p).stem in dai else sf.info(p).duration
n_meta = sum(Path(l.split("|")[0]).stem in dai for l in lines)
longest = sorted(lines, key=giay, reverse=True)[:320]
open(f"data/{ds}/filelists/_smoke_longest.txt", "w", encoding="utf-8").write("\n".join(longest) + "\n")
print(f"độ dài từ metadata: {n_meta}/{len(lines)} dòng | câu dài nhất: {giay(longest[0]):.2f}s, câu thứ 320: "
      f"{giay(longest[-1]):.2f}s (sf.info: {sf.info(longest[0].split('|')[0]).duration:.2f}s)")
EOF
  python3 matcha/train.py experiment="$DS" run_name="${DS}_smoke" \
    data.train_filelist_path="data/$DS/filelists/_smoke_longest.txt" \
    trainer.max_epochs=1 trainer.check_val_every_n_epoch=1 trainer.val_check_interval=1.0 \
    +trainer.limit_train_batches=10 +trainer.limit_val_batches=2
  # val_check_interval=1.0: experiment=pho_nen đặt val theo bước (5000) -> Lightning từ chối khi chỉ có 10 batch
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  rm -rf "logs/${DS}_debug" "logs/${DS}_smoke" logs/debug "data/$DS/filelists/_smoke_longest.txt"
fi

step "XONG"
cat <<EOF
Bắt đầu train, trong tmux:
  tmux new -s train
  cd $WORK && source .venv/bin/activate
  python3 matcha/train.py experiment=$DS
Nếu bước 8 báo CUDA out of memory: thêm  data.batch_size=16
EOF

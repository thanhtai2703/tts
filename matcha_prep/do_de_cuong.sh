#!/usr/bin/env bash
# =============================================================================
# Sinh + đo theo đề cương khóa luận (mục "c. Chỉ số đánh giá"; matcha_prep/do_de_cuong.py) cho các checkpoint tinh chỉnh,
# trên val dự án (5 giọng x 40 câu). Mọi cấu hình sinh lại trên CÙNG máy nên RTF so được với nhau; cấu hình nào đã sinh đủ
# câu thì bỏ qua (chạy lại = chỉ đo phần còn thiếu, ASR/ECAPA/UTMOS/căn chỉnh có bộ nhớ đệm).
#   bash matcha_prep/do_de_cuong.sh                     # ct_a 9999, ct_abc 9999, ct_abc 19999; chỉ ID và ID + audio mẫu
#   N=2 OUT=E:/Research/Final/do_de_cuong/thu bash matcha_prep/do_de_cuong.sh    # chạy thử: 2 câu mỗi giọng
#   bash matcha_prep/do_de_cuong.sh --bo-utmos --batch-size 2                    # tham số thêm chuyển cho do_de_cuong.py
# Biến môi trường (mặc định = máy Windows này, chạy trong Git Bash):
#   PY_SINH  python có Matcha (conda env matcha_demo)     PY_DO  python môi trường ASR + parselmouth (conda env danh_gia)
#   CAY      cây mã Matcha dùng để sinh (_demo_moi)       MATCHA thư mục gốc chứa data/da_giong_v2b (đường dẫn trong filelist)
#   OUT      thư mục kết quả                              CKPTS  danh sách checkpoint, cách nhau dấu cách
#   SPK      speakers.tsv có cột audio_mau là đường dẫn tuyệt đối (chế độ ID + audio mẫu)
#   IDS      giọng cần đo (0 1 2 3 4)                     N      số câu mỗi giọng (0 = tất cả)    T  temperature (0.3)
# Tập đo: data/da_giong_v2b/filelists/val.txt, chỉ các giọng IDS = val của lần tinh chỉnh ct_* (data/ct/filelists/val.txt).
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1   # unbuffered: Colab/tmux hiện log ngay
export MPLBACKEND=Agg   # Colab đặt MPLBACKEND=module://matplotlib_inline... mà venv không có -> import matplotlib lỗi
# Đường dẫn cho python Windows: /e/x -> e:/x. Không dùng cygpath: sau "conda activate", cygpath của Anaconda đứng trước
# trong PATH và đổi /e/x thành C:/Users/.../anaconda3/Library/e/x.
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
MATCHA="${MATCHA:-E:/Research/Matcha-TTS}"
DATA="$MATCHA/data/da_giong_v2b"
OUT="${OUT:-$ROOT/do_de_cuong/val_ct}"
SPK="${SPK:-$ROOT/data/matcha/ct/speakers_demo_ct.tsv}"
CKPTS="${CKPTS:-$ROOT/runs/matcha_ct_a/checkpoints/ct_a_step=009999.ckpt $ROOT/runs/matcha_ct_abc/checkpoints/ct_abc_step=009999.ckpt $ROOT/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt}"
IDS="${IDS:-0 1 2 3 4}"
N="${N:-0}"
T="${T:-0.3}"

for f in "$PY_SINH" "$PY_DO" "$DATA/filelists/val.txt" "$DATA/metadata.tsv" "$SPK" "$CAY/tools_vi/synth_checkpoints.py"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
for CK in $CKPTS; do [ -f "$CK" ] || { echo "[LỖI] không thấy checkpoint $CK"; exit 1; }; done
"$PY_DO" -c "import parselmouth" 2>/dev/null || {
  echo "[LỖI] môi trường đo ($PY_DO) thiếu parselmouth. Cài: \"$PY_DO\" -m pip install praat-parselmouth==0.4.5"; exit 1; }

mkdir -p "$OUT"
FL="$OUT/filelist.txt"
awk -F'|' -v R="$MATCHA/" -v N="$N" -v IDS="$IDS" '
  BEGIN { n = split(IDS, a, " "); for (k = 1; k <= n; k++) ok[a[k]] = 1; OFS = "|" }
  ($2 in ok) && (N == 0 || dem[$2]++ < N) { if ($1 !~ /^([A-Za-z]:)?\//) $1 = R $1; print }' \
  "$DATA/filelists/val.txt" > "$FL"
echo "[TẬP ĐO] $(wc -l < "$FL") câu, giọng: $IDS -> $FL"
echo "[CHECKPOINT] $CKPTS"

cd "$CAY"
for CK in $CKPTS; do
  echo; echo "===== SINH chỉ ID: $CK"
  "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist "$FL" --n 100000 --che-do id --temperature "$T" \
    --out "$OUT" --copy-synth
  echo; echo "===== SINH ID + audio mẫu: $CK"
  "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist "$FL" --n 100000 --che-do id_audio --speakers "$SPK" \
    --temperature "$T" --out "$OUT"
done

echo; echo "===== ĐO theo đề cương"
"$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT" --data "$DATA" --speakers "$ROOT/matcha_prep/speakers.tsv" "$@"
echo "[XONG] bảng: $OUT/de_cuong/bao_cao.md"

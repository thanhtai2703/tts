#!/usr/bin/env bash
# =============================================================================
# Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): sinh + đo + phân tích P1 và 2a trên v1 (ct_abc 19999), một lệnh.
# Mọi cấu hình: ID + audio mẫu, T 0,3, 10 bước, seed theo câu, HiFi-GAN tinh chỉnh g_00050000 (cấu hình web).
#   val 200 câu      K0, K1, K2 (+ copy-synth)
#   2a               30 câu có thẻ (data/matcha/giai_doan_a/the_2a.tsv), cho từng cách lấy độ dài
#   hong_nhung       40 câu: audio mẫu 001414; tốc độ 0,9 với cả hai audio mẫu; cho từng cách lấy độ dài
#   val ngắn         100 đoạn (data/matcha/val_ngan): từng cách lấy độ dài, không đệm và có đệm (+ copy-synth)
#   -> do_de_cuong.py (val 200, val ngắn) -> giai_doan_a.py phan-tich
# Kết quả: $OUT/_giai_doan_a/bao_cao_giai_doan_a.md (đọc trước), tom_tat.json, nghe/index.html (tải cả thư mục nghe về máy).
# Chạy lại = chỉ làm phần còn thiếu (wav đã sinh bỏ qua; ASR, ECAPA, UTMOS, căn chỉnh có bộ nhớ đệm).
#
#   bash matcha_prep/do_giai_doan_a.sh
#   N=2 OUT=/tmp/thu bash matcha_prep/do_giai_doan_a.sh            # chạy thử: 2 câu mỗi giọng ở mỗi tập
#   CHI_SINH=1 CPU=1 N=1 bash matcha_prep/do_giai_doan_a.sh         # chỉ sinh, trên CPU (kiểm thử script, không đo)
#   bash matcha_prep/do_giai_doan_a.sh --bo-utmos                   # tham số thêm cho do_de_cuong.py
# Biến môi trường (mặc định = máy Windows này, Git Bash; Colab đặt trong notebook):
#   PY_SINH PY_DO CAY MATCHA  như do_de_cuong.sh          OUT       thư mục kết quả
#   SPK      speakers.tsv có audio_mau (đường dẫn tuyệt đối) SPK_HN   bản có hong_nhung 001414
#   CKPT HIFI THE VAL_NGAN    checkpoint, bộ sinh HiFi-GAN, file thẻ 2a, thư mục val ngắn
#   N        số câu mỗi giọng (0 = tất cả)                 CHI_SINH=1 bỏ đo và phân tích    CPU=1 sinh trên CPU
#   CACH     các cách lấy độ dài cần sinh (mặc định "mau tb chan"; phân tích cần đủ cả ba)
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg   # Colab đặt MPLBACKEND=module://matplotlib_inline... mà venv không có -> import matplotlib lỗi
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
MATCHA="${MATCHA:-E:/Research/Matcha-TTS}"
DATA="$MATCHA/data/da_giong_v2b"
OUT="${OUT:-$ROOT/do_de_cuong/giai_doan_a}"
SPK="${SPK:-$ROOT/data/matcha/ct/speakers_demo_ct.tsv}"
SPK_HN="${SPK_HN:-$ROOT/data/matcha/ct/speakers_hn1414.tsv}"
CKPT="${CKPT:-$ROOT/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt}"
HIFI="${HIFI:-$ROOT/runs/hifigan_ft/g_00050000}"
THE="${THE:-$ROOT/data/matcha/giai_doan_a/the_2a.tsv}"
VAL_NGAN="${VAL_NGAN:-$ROOT/data/matcha/val_ngan}"
N="${N:-0}"
CHI_SINH="${CHI_SINH:-0}"
CPU="${CPU:-0}"
CACH="${CACH:-mau tb chan}"   # các cách lấy độ dài cần sinh (kiểm thử: CACH=mau); phân tích cần đủ cả ba
IDS="0 1 2 3 4"
LS09=1.1111111          # tốc độ 0,9; giai_doan_a.py LS09 dựng lại tên thư mục từ đúng chuỗi này
STEM="$(basename "$CKPT" .ckpt | tr -d '=')"

for f in "$PY_SINH" "$DATA/filelists/val.txt" "$DATA/metadata.tsv" "$SPK" "$SPK_HN" "$CKPT" "$HIFI" "$THE" \
         "$VAL_NGAN/metadata.tsv" "$VAL_NGAN/filelists/val.txt" "$CAY/tools_vi/synth_checkpoints.py"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
grep -q -- '"--cach-do-dai"' "$CAY/tools_vi/synth_checkpoints.py" || {
  echo "[LỖI] $CAY/tools_vi/synth_checkpoints.py là bản cũ (chưa có --cach-do-dai): chép bản mới từ matcha_prep/matcha_overlay"; exit 1; }
if [ "$CHI_SINH" != 1 ]; then
  [ -f "$PY_DO" ] || command -v "$PY_DO" >/dev/null || { echo "[LỖI] không thấy $PY_DO"; exit 1; }
  "$PY_DO" -c "import parselmouth" 2>/dev/null || {
    echo "[LỖI] môi trường đo ($PY_DO) thiếu parselmouth. Cài: \"$PY_DO\" -m pip install praat-parselmouth==0.4.5"; exit 1; }
fi

mkdir -p "$OUT/val200" "$OUT/val_ngan"
FL="$OUT/val200/filelist.txt"
FL_HN="$OUT/val200/filelist_hong_nhung.txt"
FL_THE="$OUT/val200/filelist_the.txt"
FL_N="$OUT/val_ngan/filelist.txt"
chon() {   # chon <filelist nguồn> <tiền tố đường dẫn tương đối> <giọng> [file id cần giữ] > filelist
  awk -F'|' -v R="$2/" -v N="$N" -v IDS="$3" -v GIU="${4:-}" '
    BEGIN { n = split(IDS, a, " "); for (k = 1; k <= n; k++) ok[a[k]] = 1; OFS = "|"
            if (GIU != "") while ((getline l < GIU) > 0) { split(l, c, "\t"); giu[c[1]] = 1 } }
    { id = $1; sub(/^.*\//, "", id); sub(/\.wav$/, "", id) }
    ($2 in ok) && (GIU == "" || (id in giu)) && (N == 0 || dem[$2]++ < N) {
      if ($1 !~ /^([A-Za-z]:)?\//) $1 = R $1; print }' "$1"
}
chon "$DATA/filelists/val.txt" "$MATCHA" "$IDS" > "$FL"
chon "$DATA/filelists/val.txt" "$MATCHA" "1" > "$FL_HN"
chon "$DATA/filelists/val.txt" "$MATCHA" "$IDS" "$THE" > "$FL_THE"
chon "$VAL_NGAN/filelists/val.txt" "$ROOT" "$IDS" > "$FL_N"
echo "[TẬP ĐO] val 200: $(wc -l < "$FL") câu | hong_nhung: $(wc -l < "$FL_HN") | 2a: $(wc -l < "$FL_THE") | val ngắn: $(wc -l < "$FL_N")"
echo "[CHECKPOINT] $CKPT ($STEM) | vocoder $HIFI"

KW=(--ckpt "$CKPT" --n 100000 --che-do id_audio --temperature 0.3 --seed-theo-cau --vocoder hifigan_ft --hifigan-ft "$HIFI")
[ "$CPU" = 1 ] && KW+=(--cpu)
sinh() {   # sinh <nhãn hiển thị> <tham số synth_checkpoints.py...>
  local ten="$1"; shift
  echo; echo "===== SINH $ten"
  "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" "$@"
}

cd "$CAY"
for C in $CACH; do
  CS=(--cach-do-dai "$C")
  CP=()
  [ "$C" = mau ] && CP=(--copy-synth)
  sinh "val 200, $C" --filelist "$FL" --out "$OUT/val200" --speakers "$SPK" "${CS[@]}" "${CP[@]}"
  sinh "2a có thẻ, $C" --filelist "$FL_THE" --out "$OUT/val200" --speakers "$SPK" "${CS[@]}" --the "$THE"
  sinh "hong_nhung audio mẫu 001414, $C" --filelist "$FL_HN" --out "$OUT/val200" --speakers "$SPK_HN" --nhan hn1414 "${CS[@]}"
  sinh "hong_nhung tốc độ 0,9, $C" --filelist "$FL_HN" --out "$OUT/val200" --speakers "$SPK" --length-scale "$LS09" "${CS[@]}"
  sinh "hong_nhung 001414 tốc độ 0,9, $C" --filelist "$FL_HN" --out "$OUT/val200" --speakers "$SPK_HN" --nhan hn1414 \
    --length-scale "$LS09" "${CS[@]}"
  sinh "val ngắn, $C" --filelist "$FL_N" --out "$OUT/val_ngan" --speakers "$SPK" "${CS[@]}" "${CP[@]}"
  sinh "val ngắn có đệm, $C" --filelist "$FL_N" --out "$OUT/val_ngan" --speakers "$SPK" "${CS[@]}" --dem-cau-ngan
done
if [ "$CHI_SINH" = 1 ]; then
  echo; echo "[XONG] chỉ sinh (CHI_SINH=1): $OUT"; exit 0
fi

echo; echo "===== ĐO val 200"
"$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val200" --data "$DATA" --speakers "$ROOT/matcha_prep/speakers.tsv" \
  --chi "${STEM}_*" --bao-cao-dir "$OUT/val200/_bao_cao" "$@"
echo; echo "===== ĐO val ngắn"
"$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val_ngan" --data "$VAL_NGAN" --speakers "$ROOT/matcha_prep/speakers.tsv" \
  --chi "${STEM}_*" --bao-cao-dir "$OUT/val_ngan/_bao_cao" "$@"
echo; echo "===== PHÂN TÍCH, TRANG NGHE"
"$PY_DO" "$ROOT/matcha_prep/giai_doan_a.py" phan-tich --val200 "$OUT/val200" --val-ngan "$OUT/val_ngan" --data200 "$DATA" \
  --data-ngan "$VAL_NGAN" --the "$THE" --out "$OUT/_giai_doan_a"
echo
echo "[XONG] đọc $OUT/_giai_doan_a/bao_cao_giai_doan_a.md; nghe: tải thư mục $OUT/_giai_doan_a/nghe về máy, mở index.html"

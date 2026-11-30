#!/usr/bin/env bash
# =============================================================================
# Chốt phương án suy luận cho web (chất lượng nghe) của MỘT checkpoint (mặc định v1 = ct_abc 19999), trên val dự án
# (5 giọng x 40 câu). Một lệnh chạy hết; chạy lại = chỉ làm phần còn thiếu (wav đã sinh được bỏ qua; ASR, ECAPA, UTMOS,
# căn chỉnh có bộ nhớ đệm trong $OUT/de_cuong/dac_trung.jsonl, dùng chung với do_de_cuong.sh).
#   Giai đoạn 1  sinh mốc (chỉ ID, ID + audio mẫu, T=$T) và từng nút một ở chế độ ID + audio mẫu: DUR_T, temperature,
#                số bước ODE, CFG, khử rè, 2 bộ audio mẫu ứng viên -> đo -> chọn từng nút theo luật định trước
#                (đầu matcha_prep/chot_phuong_an.py)
#   Giai đoạn 2  sinh cấu hình kết hợp ở cả hai chế độ (+ RTF trên CPU) -> đo -> chốt chế độ từng giọng, cấu hình web,
#                trang nghe mù A/B
# Kết quả trong $OUT/_chot/:
#   chot_phuong_an.md   đọc trước: tổng hợp, so với demo hiện tại, chế độ từng giọng, tốc độ, luật quyết định
#   giai_doan_1.md      từng nút một so với mốc;  bao_cao.md  mọi chỉ số đề cương của các cấu hình này
#   cau_hinh_web.json, speakers_web.tsv   cấu hình chốt cho web;  nghe/index.html   nghe mù A/B (tải thư mục nghe/ về máy)
#
#   bash matcha_prep/do_chot_phuong_an.sh
#   N=2 OUT=E:/Research/Final/do_de_cuong/thu bash matcha_prep/do_chot_phuong_an.sh     # chạy thử: 2 câu mỗi giọng
#   bash matcha_prep/do_chot_phuong_an.sh --bo-utmos                                     # tham số thêm cho do_de_cuong.py
# Biến môi trường như do_de_cuong.sh (PY_SINH, PY_DO, CAY, MATCHA, OUT, SPK, IDS, N) và:
#   CKPT          checkpoint cần chốt                    T          temperature của mốc (0.3 = demo hiện tại)
#   SPK_UV1/2     speakers.tsv của 2 bộ audio mẫu ứng viên (chot_phuong_an.py ung-vien; gói Colab có sẵn)
#   DUR_TS  TEMPS  STEPS_LIST  CFG_WS  KHU_RES   các mức thử, cách nhau dấu cách; rỗng = bỏ nút đó
#   RTF_CPU=0     bỏ đo RTF trên CPU                     CAU_NGHE   số cặp nghe A/B mỗi giọng (3)
#   GOC_CUC_BO    thư mục gốc Matcha-TTS trên máy chạy web (đường dẫn audio mẫu trong speakers_web.tsv)
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg   # Colab đặt MPLBACKEND=module://matplotlib_inline... mà venv không có -> import matplotlib lỗi
# Đường dẫn cho python Windows: /e/x -> e:/x (không dùng cygpath của Anaconda, xem do_de_cuong.sh)
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
MATCHA="${MATCHA:-E:/Research/Matcha-TTS}"
DATA="$MATCHA/data/da_giong_v2b"
OUT="${OUT:-$ROOT/do_de_cuong/val_ct}"
SPK="${SPK:-$ROOT/data/matcha/ct/speakers_demo_ct.tsv}"
SPK_UV1="${SPK_UV1:-$ROOT/data/matcha/ct/speakers_uv1.tsv}"
SPK_UV2="${SPK_UV2:-$ROOT/data/matcha/ct/speakers_uv2.tsv}"
CKPT="${CKPT:-$ROOT/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt}"
IDS="${IDS:-0 1 2 3 4}"
N="${N:-0}"
T="${T:-0.3}"
DUR_TS="${DUR_TS-0.7 0.5 0}"
TEMPS="${TEMPS-0.5 0.667}"
STEPS_LIST="${STEPS_LIST-4 20}"
CFG_WS="${CFG_WS-2}"
KHU_RES="${KHU_RES-0.02}"
RTF_CPU="${RTF_CPU:-1}"
CAU_NGHE="${CAU_NGHE:-3}"
GOC_CUC_BO="${GOC_CUC_BO:-E:/Research/Matcha-TTS}"
BC="$OUT/_chot"
STEM="$(basename "$CKPT" .ckpt | tr -d '=')"
CKPT_REL="${CKPT#"$ROOT"/}"

for f in "$PY_SINH" "$PY_DO" "$DATA/filelists/val.txt" "$DATA/metadata.tsv" "$SPK" "$CKPT" "$CAY/tools_vi/synth_checkpoints.py"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
for f in "$SPK_UV1" "$SPK_UV2"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f. Tạo: \"$PY_SINH\" $ROOT/matcha_prep/chot_phuong_an.py ung-vien"; exit 1; }
done
grep -q -- '"--khu-re"' "$CAY/tools_vi/synth_checkpoints.py" || {
  echo "[LỖI] $CAY/tools_vi/synth_checkpoints.py chưa có --khu-re/--nhan (bản cũ): chép bản mới từ matcha_prep/matcha_overlay"; exit 1; }
"$PY_DO" -c "import parselmouth" 2>/dev/null || {
  echo "[LỖI] môi trường đo ($PY_DO) thiếu parselmouth. Cài: \"$PY_DO\" -m pip install praat-parselmouth==0.4.5"; exit 1; }

mkdir -p "$OUT" "$BC"
FL="$OUT/filelist.txt"
awk -F'|' -v R="$MATCHA/" -v N="$N" -v IDS="$IDS" '
  BEGIN { n = split(IDS, a, " "); for (k = 1; k <= n; k++) ok[a[k]] = 1; OFS = "|" }
  ($2 in ok) && (N == 0 || dem[$2]++ < N) { if ($1 !~ /^([A-Za-z]:)?\//) $1 = R $1; print }' \
  "$DATA/filelists/val.txt" > "$FL"
echo "[TẬP ĐO] $(wc -l < "$FL") câu, giọng: $IDS -> $FL"
echo "[CHECKPOINT] $CKPT ($STEM)"
echo "[NÚT] DUR_T: ${DUR_TS:-bỏ} | temperature: ${TEMPS:-bỏ} | số bước: ${STEPS_LIST:-bỏ} | CFG: ${CFG_WS:-bỏ} | khử rè: ${KHU_RES:-bỏ}"

sinh() {   # sinh <nhãn hiển thị> <tham số synth_checkpoints.py...>
  local ten="$1"; shift
  echo; echo "===== SINH $ten"
  "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CKPT" --filelist "$FL" --n 100000 --out "$OUT" "$@"
}
do_chi_so() {
  echo; echo "===== ĐO ($1)"
  "$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT" --data "$DATA" --speakers "$ROOT/matcha_prep/speakers.tsv" \
    --chi "${STEM}_*" --bao-cao-dir "$BC" "${@:2}"
}

cd "$CAY"
# ---------------------------------------------------------------- giai đoạn 1
echo; echo "################ GIAI ĐOẠN 1: từng nút một"
sinh "mốc chỉ ID (T $T)" --che-do id --temperature "$T" --copy-synth
sinh "mốc ID + audio mẫu (T $T)" --che-do id_audio --speakers "$SPK" --temperature "$T"
for x in $KHU_RES; do sinh "khử rè $x" --che-do id_audio --speakers "$SPK" --temperature "$T" --khu-re "$x" --copy-synth; done
for x in $DUR_TS; do sinh "DUR_T $x" --che-do id_audio --speakers "$SPK" --temperature "$T" --dur-temperature "$x"; done
for x in $TEMPS; do sinh "temperature $x" --che-do id_audio --speakers "$SPK" --temperature "$x"; done
for x in $STEPS_LIST; do sinh "$x bước ODE" --che-do id_audio --speakers "$SPK" --temperature "$T" --steps "$x"; done
for x in $CFG_WS; do sinh "CFG $x" --che-do id_audio --speakers "$SPK" --temperature "$T" --cfg-w "$x" --cfg-kieu giong; done
sinh "audio mẫu ứng viên 1" --che-do id_audio --speakers "$SPK_UV1" --temperature "$T" --nhan uv1
sinh "audio mẫu ứng viên 2" --che-do id_audio --speakers "$SPK_UV2" --temperature "$T" --nhan uv2
do_chi_so "giai đoạn 1" "$@"
echo; echo "===== CHỌN TỪNG NÚT"
"$PY_DO" "$ROOT/matcha_prep/chot_phuong_an.py" giai-doan-1 --listen "$OUT" --bao-cao-dir "$BC" --ckpt-ten "$STEM" \
  --t-moc "$T" --speakers-sinh "$SPK"
# shellcheck disable=SC1091
source "$BC/ket_hop.env"

# ---------------------------------------------------------------- giai đoạn 2
echo; echo "################ GIAI ĐOẠN 2: cấu hình kết hợp"
KW=(--temperature "$T_CHOT" --steps "$STEPS_CHOT" --cfg-w "$CFG_W_CHOT" --cfg-kieu "$CFG_KIEU_CHOT" --khu-re "$KHU_RE_CHOT"
    --nhan chot)
[ -n "$DUR_T_CHOT" ] && KW+=(--dur-temperature "$DUR_T_CHOT")
echo "[CHỐT] ${KW[*]} | audio mẫu: $SPK_CHOT"
sinh "chốt, chỉ ID" --che-do id "${KW[@]}"
sinh "chốt, ID + audio mẫu" --che-do id_audio --speakers "$SPK_CHOT" "${KW[@]}"
if [ "$RTF_CPU" = "1" ]; then
  mkdir -p "$OUT/_rtf_cpu"
  awk -F'|' '{ if (dem[$2]++ < 2) print }' "$FL" > "$OUT/_rtf_cpu/filelist.txt"
  echo; echo "===== RTF trên CPU ($(wc -l < "$OUT/_rtf_cpu/filelist.txt") câu, cấu hình chốt ID + audio mẫu)"
  "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CKPT" --filelist "$OUT/_rtf_cpu/filelist.txt" --n 100000 --cpu \
    --out "$OUT/_rtf_cpu" --che-do id_audio --speakers "$SPK_CHOT" "${KW[@]}"
fi
do_chi_so "giai đoạn 2" "$@"
echo; echo "===== CHỐT"
"$PY_DO" "$ROOT/matcha_prep/chot_phuong_an.py" giai-doan-2 --listen "$OUT" --bao-cao-dir "$BC" --ckpt-ten "$STEM" \
  --t-moc "$T" --speakers-sinh "$SPK_CHOT" --ckpt "$CKPT_REL" --goc-cuc-bo "$GOC_CUC_BO" --cau-moi-giong "$CAU_NGHE"
echo
echo "[XONG] đọc $BC/chot_phuong_an.md; nghe A/B: tải thư mục $BC/nghe về máy, mở index.html"

#!/usr/bin/env bash
# =============================================================================
# Đo mô hình nền ở máy nhà, một lệnh, cùng giao thức `do_moc.sh test` (docs/KE_HOACH_KHOA_LUAN.md Phụ lục C.5, mốc 200k)
# để số so được với nhau. Chạy trong Git Bash từ gốc dự án:
#   bash matcha_prep/do_nen.sh
#   N=3 OUT=E:/Research/Final/do_nen_thu bash matcha_prep/do_nen.sh          # chạy thử: 3 câu mỗi tập
#   CKPTS="runs/matcha_pho_nen/checkpoints/pho_nen_step=199999.ckpt" bash matcha_prep/do_nen.sh   # thêm mốc 200k vào bảng
# Checkpoint mặc định:
#   nền 400k            runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt
#   nền 400k + C        runs/matcha_pho_nen_c_moi/checkpoints/last.ckpt (mốc 25 000; liên kết cứng thành
#                       $OUT/_ckpt/pho_nen_c_moi_step=024999.ckpt để tên trong bảng rõ ràng)
# Tập đo (test của PhoAudiobook, đã được tác giả nghe sửa):
#   PAB-U zero-shot    121 câu, 20 người chưa gặp      -> $OUT/listen_test_pabu
#   PAB-S zero-shot    262 câu, 20 người đã gặp        -> $OUT/listen_test_pabs_zs
#   PAB-S chọn giọng   262 câu: chỉ ID, và ID + audio mẫu cố định (câu train đầu tiên của mỗi người) -> $OUT/listen_test_pabs
# Chỉ số: CER (PhoWhisper-large), SECS ECAPA, nhận dạng giọng, độ dài sinh/thật, số ngừng sinh/thật, RTF; UTMOS khi UTMOS=1.
# Sinh: temperature 0,3, không CFG (như C.5); độ dài K1 (trung bình 16 mẫu, cách đã chốt; nền không có C thì như cũ).
# Khác C.5 một điểm: tâm giọng (SECS tâm, nhận dạng) dựng từ 10 câu train_thu mỗi người, vì máy nhà chỉ có WAV train_thu.
# Kết quả: $OUT/bao_cao_nen.md (bảng gộp); chi tiết ở $OUT/listen_*/danh_gia*/bao_cao.md. Chạy lại: cấu hình đã sinh đủ
# thì bỏ qua, phần chấm có bộ nhớ đệm (dac_trung.jsonl).
# Biến môi trường: PY_SINH (env matcha_demo), PY_DO (env danh_gia), CAY (_demo_moi), OUT, CKPTS, N, T, CFG_W, ASR, BATCH, UTMOS.
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
PHO="$ROOT/data/matcha/pho_nen"
OUT="${OUT:-$ROOT/do_nen}"
CKPTS="${CKPTS:-runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt runs/matcha_pho_nen_c_moi/checkpoints/last.ckpt}"
N="${N:-0}"
T="${T:-0.3}"
ASR="${ASR:-vinai/PhoWhisper-large}"
BATCH="${BATCH:-2}"
SINH=(--temperature "$T" --cfg-w "${CFG_W:-1}" --cfg-kieu giong --cach-do-dai tb)
DG_THEM=()
if [ "${UTMOS:-0}" = 1 ]; then DG_THEM+=(--utmos); fi

for f in "$PY_SINH" "$PY_DO" "$CAY/tools_vi/sinh_audio_mau.py" "$CAY/tools_vi/synth_checkpoints.py" \
         "$PHO/metadata.tsv" "$PHO/test_pabs.tsv" "$PHO/test_pabu.tsv" "$PHO/filelists/train.txt" \
         "$PHO/filelists/train_thu.txt"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
"$PY_DO" -c "import speechbrain, transformers" 2>/dev/null || { echo "[LỖI] $PY_DO thiếu speechbrain/transformers"; exit 1; }

mkdir -p "$OUT/_ckpt" "$OUT/_pho/filelists"
# Liên kết (Python _winapi / os.link: không cần quyền admin, không tốn dung lượng):
#   $CAY/data/pho_nen -> data/matcha/pho_nen   để đường dẫn data/pho_nen/... trong tsv và filelist chạy từ $CAY
#   $OUT/_pho = metadata.tsv + filelists/train.txt (= train_thu) + wavs -> data/matcha/pho_nen/wavs: dữ liệu dựng tâm giọng
#   checkpoint -> $OUT/_ckpt/<tên có số bước>
"$PY_DO" - "$CAY" "$PHO" "$OUT" "$ROOT" $CKPTS <<'PY'
import os, sys
from pathlib import Path
cay, pho, out, root = map(Path, sys.argv[1:5])
def junction(dich, lk):
    if lk.exists():
        if lk.resolve() != dich.resolve():
            sys.exit(f"[LỖI] {lk} đã có và không trỏ tới {dich}")
        return
    lk.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(dich), str(lk))
    else:
        lk.symlink_to(dich, target_is_directory=True)
def cung(src, dst):
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        import shutil; shutil.copyfile(src, dst)
junction(pho, cay / "data" / "pho_nen")
junction(pho / "wavs", out / "_pho" / "wavs")
cung(pho / "metadata.tsv", out / "_pho" / "metadata.tsv")
cung(pho / "filelists" / "train_thu.txt", out / "_pho" / "filelists" / "train.txt")
for ck in sys.argv[5:]:
    p = (root / ck) if not Path(ck).is_absolute() else Path(ck)
    if not p.is_file():
        sys.exit(f"[LỖI] không thấy checkpoint {p}")
    ten = "pho_nen_c_moi_step=024999.ckpt" if p.name == "last.ckpt" and p.parent.parent.name == "matcha_pho_nen_c_moi" else p.name
    cung(p, out / "_ckpt" / ten)
    print(f"[CHECKPOINT] {p} -> _ckpt/{ten}")
PY

# Tập đo. N > 0: lấy N câu đầu mỗi tập (chạy thử)
# (awk, không dùng tail | head: head đóng ống sớm thì tail nhận SIGPIPE và set -o pipefail dừng script)
# chạy thử: N câu mỗi người (ít nhất 2: zero-shot lấy audio mẫu từ một câu khác của cùng người), đủ mọi người
awk -F'\t' -v N="$N" 'NR == 1 || N == 0 || dem[$3]++ < (N < 2 ? 2 : N)' "$PHO/test_pabu.tsv" > "$OUT/_pho/test_pabu.tsv"
awk -F'\t' -v N="$N" 'NR == 1 || N == 0 || dem[$3]++ < (N < 2 ? 2 : N)' "$PHO/test_pabs.tsv" > "$OUT/_pho/test_pabs.tsv"
awk -F'\t' 'NR > 1 { print $2 "|" $4 "|" $8 }' "$OUT/_pho/test_pabs.tsv" > "$OUT/_pho/test_pabs.txt"
# audio mẫu cố định của chế độ chọn giọng: câu train đầu tiên của từng người (như do_moc.sh audio_mau_co_dinh)
{ printf 'id\taudio_mau\n'
  awk -F'|' -v OFS='\t' 'NR == FNR { v[$2]; next } ($2 in v) && !($2 in am) { am[$2] = 1; print $2, $1 }' \
    "$OUT/_pho/test_pabs.txt" "$PHO/filelists/train.txt"; } > "$OUT/_pho/audio_mau_pabs.tsv"
echo "[TẬP ĐO] PAB-U $(($(wc -l < "$OUT/_pho/test_pabu.tsv") - 1)) câu · PAB-S $(wc -l < "$OUT/_pho/test_pabs.txt") câu · audio mẫu cố định $(($(wc -l < "$OUT/_pho/audio_mau_pabs.tsv") - 1)) người"

# Mỗi (checkpoint, tập) sinh xong thì ghi dấu $OUT/_xong/...: chạy lại (vd. thêm mốc 200k) không sinh lại phần cũ, nên bộ
# nhớ đệm chấm (khóa theo thời điểm sửa tệp) vẫn dùng được.
mkdir -p "$OUT/_xong"
sinh() {   # $1 tên việc, phần còn lại: lệnh
  local dau="$OUT/_xong/${CKN}__$1__T${T}_W${CFG_W:-1}_N${N}"
  if [ -f "$dau" ]; then echo "[ĐÃ SINH] $CKN · $1"; return; fi
  echo; echo "===== $CKN · $1"
  shift
  "$@"
  touch "$dau"
}
cd "$CAY"
for CK in "$OUT"/_ckpt/*.ckpt; do
  CKN="$(basename "$CK" .ckpt)"
  sinh pabu_zero_shot "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv "$OUT/_pho/test_pabu.tsv" \
    --out "$OUT/listen_test_pabu" "${SINH[@]}"
  sinh pabs_zero_shot "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv "$OUT/_pho/test_pabs.tsv" \
    --out "$OUT/listen_test_pabs_zs" "${SINH[@]}"
  sinh pabs_id_audio_mau "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an "$OUT/_pho/test_pabs.txt" \
    --speakers "$OUT/_pho/audio_mau_pabs.tsv" --out "$OUT/listen_test_pabs" "${SINH[@]}"
  sinh pabs_chi_id "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist "$OUT/_pho/test_pabs.txt" --n 100000 \
    --che-do id --out "$OUT/listen_test_pabs" "${SINH[@]}"
done

echo; echo "===== CHẤM (GPU: $ASR, ECAPA)"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --audio-mau --listen "$OUT/listen_test_pabu" --asr-model "$ASR" --batch-size "$BATCH"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --audio-mau --listen "$OUT/listen_test_pabs_zs" --asr-model "$ASR" --batch-size "$BATCH"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --listen "$OUT/listen_test_pabs" --data "$OUT/_pho" --n-tam 10 --asr-model "$ASR" \
  --batch-size "$BATCH" ${DG_THEM[@]+"${DG_THEM[@]}"}
"$PY_DO" "$ROOT/matcha_prep/tong_hop_nen.py" --out "$OUT"
echo "[XONG] $OUT/bao_cao_nen.md"

#!/usr/bin/env bash
# =============================================================================
# Đo `ct_moi` ở máy nhà, một lệnh: chọn mốc rồi rào zero-shot (luật: docs/KE_HOACH_KHOA_LUAN.md mục 4, phần ghi 19/12/2026,
# "Chọn mốc ct_moi"; matcha_prep/chon_moc_ct_moi.py). Chạy trong Git Bash từ gốc dự án:
#   N=2 OUT=E:/Research/Final/do_ct_moi_thu bash matcha_prep/do_ct_moi.sh    # chạy thử: 2 câu mỗi giọng, 2 câu val_zs
#   bash matcha_prep/do_ct_moi.sh
# Phần 1, chọn mốc: 7 mốc runs/matcha_ct_moi/checkpoints/ct_moi_step=*.ckpt trên val Clean12 (399 câu, 12 giọng), chế độ
#   chọn giọng như web: ID + audio mẫu cố định (cột audio_mau của matcha_prep/speakers.tsv), T 0,3, K1, không CFG, HiFi-GAN
#   universal. Chấm: CER (PhoWhisper-large), SECS cặp, SECS tâm, nhận dạng giọng trong 12 tâm, độ dài, ngừng.
#   -> $OUT/listen_val/danh_gia/bao_cao.md, $OUT/chon_moc.md, $OUT/moc_chon.txt
# Phần 2, rào zero-shot: mốc vừa chọn và ct_abc_step=019999 trên val_zs (141 câu, 5 người chưa gặp), cách sinh zero-shot của
#   web (T 1,0, CFG w 2 mu_tb, K1, seed theo câu, khử rè 0,02). -> $OUT/listen_zs/danh_gia_audio_mau/bao_cao.md
# Bảng gộp: $OUT/bao_cao_ct_moi.md. Chạy lại: phần đã sinh đủ thì bỏ qua (dấu $OUT/_xong), phần chấm có bộ nhớ đệm.
# Biến môi trường: PY_SINH (env matcha_demo), PY_DO (env danh_gia), CAY (_demo_moi), OUT, CKPTS, CT_ABC, N, ASR, BATCH,
#   UTMOS=1 (thêm UTMOS cho phần 1), CHI_ID=1 (thêm chế độ chỉ ID cho mọi mốc, để báo cáo; không vào luật),
#   VIEW (thư mục dữ liệu tạm cho danh_gia.py, có liên kết tới wav; mặc định $OUT/_c12; trên Colab đặt ngoài Drive vì
#   Drive không tạo được liên kết). Colab: gói bằng matcha_prep/dong_goi_colab_ct_moi.py, chạy bằng do_ct_moi_colab.ipynb.
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
C12="$ROOT/data/matcha/clean12"
PHO="$ROOT/data/matcha/pho_nen"
SPK="$ROOT/matcha_prep/speakers.tsv"
OUT="${OUT:-$ROOT/do_ct_moi}"
VIEW="${VIEW:-$OUT/_c12}"
CKPTS="${CKPTS:-$(ls "$ROOT"/runs/matcha_ct_moi/checkpoints/ct_moi_step=*.ckpt 2>/dev/null | tr '\n' ' ')}"
CT_ABC="${CT_ABC:-$ROOT/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt}"
N="${N:-0}"
ASR="${ASR:-vinai/PhoWhisper-large}"
BATCH="${BATCH:-2}"
CHON=(--temperature 0.3 --cfg-w 1 --cfg-kieu giong --cach-do-dai tb)
ZS=(--temperature 1.0 --cfg-w 2 --cfg-kieu mu_tb --cach-do-dai tb --seed-theo-cau --khu-re 0.02 --steps 10)
DG_THEM=()
if [ "${UTMOS:-0}" = 1 ]; then DG_THEM+=(--utmos); fi

for f in "$PY_SINH" "$PY_DO" "$CAY/tools_vi/sinh_audio_mau.py" "$CAY/tools_vi/synth_checkpoints.py" "$SPK" "$CT_ABC" \
         "$C12/metadata.tsv" "$C12/filelists/val.txt" "$C12/filelists/du_an.txt" "$PHO/val_zs.tsv"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
[ -n "$CKPTS" ] || { echo "[LỖI] không thấy checkpoint ct_moi nào trong runs/matcha_ct_moi/checkpoints"; exit 1; }
for CK in $CKPTS; do [ -f "$CK" ] || { echo "[LỖI] không thấy checkpoint $CK"; exit 1; }; done
"$PY_DO" -c "import speechbrain, transformers" 2>/dev/null || { echo "[LỖI] $PY_DO thiếu speechbrain/transformers"; exit 1; }
"$PY_DO" "$ROOT/matcha_prep/chon_moc_ct_moi.py" tu_kiem

mkdir -p "$VIEW/filelists" "$OUT/_zs" "$OUT/_xong"
# Liên kết (không cần quyền admin, không tốn dung lượng):
#   $CAY/data/clean12 -> data/matcha/clean12, $CAY/data/pho_nen -> data/matcha/pho_nen: đường dẫn data/... trong filelist,
#   val_zs.tsv và cột audio_mau của speakers.tsv tính từ $CAY
#   $VIEW = dữ liệu cho danh_gia.py: metadata.tsv (id, spk, ten, phong_cach, text_norm = lời có dấu câu),
#   filelists/train.txt (30 câu train cố định mỗi giọng của du_an.txt: dựng tâm giọng, chon_moc_ct_moi.cau_tam),
#   wavs -> data/matcha/clean12/wavs
"$PY_DO" - "$CAY" "$C12" "$PHO" "$VIEW" "$ROOT/matcha_prep" <<'PY'
import csv, os, sys
from pathlib import Path
cay, c12, pho, out, mp = map(Path, sys.argv[1:6])
sys.path.insert(0, str(mp))
from chon_moc_ct_moi import cau_tam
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
junction(c12, cay / "data" / "clean12")
junction(pho, cay / "data" / "pho_nen")
junction(c12 / "wavs", out / "wavs")
with open(c12 / "metadata.tsv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
with open(out / "metadata.tsv", "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
    wr.writerow(["id", "spk", "ten", "phong_cach", "split", "text_norm"])
    for r in rows:
        wr.writerow([r["id"], r["spk"], r["ten"], r["phong_cach"], r["split"], r["text_dau"]])
tam = cau_tam((c12 / "filelists" / "du_an.txt").read_text(encoding="utf-8").splitlines())
thieu = [d for d in tam if not (c12 / "wavs" / d.split("|", 1)[0].split("/wavs/", 1)[1]).is_file()]
if thieu:
    sys.exit(f"[LỖI] thiếu {len(thieu)} wav dựng tâm giọng, ví dụ {thieu[0]}")
(out / "filelists" / "train.txt").write_text("\n".join(tam) + "\n", encoding="utf-8")
print(f"[DỮ LIỆU] {len(rows)} dòng metadata, {len(tam)} câu dựng tâm giọng")
PY

# Tập đo. N > 0: N câu đầu mỗi giọng (val Clean12) và N câu đầu val_zs (chạy thử)
# (awk, không dùng tail | head: head đóng ống sớm thì tail nhận SIGPIPE và set -o pipefail dừng script)
awk -F'|' -v N="$N" 'N == 0 || dem[$2]++ < N' "$C12/filelists/val.txt" > "$OUT/val_c12.txt"
# val_zs chạy thử: N câu mỗi người (ít nhất 2: audio mẫu lấy từ một câu khác của cùng người), đủ 5 người
awk -F'\t' -v N="$N" 'NR == 1 || N == 0 || dem[$3]++ < (N < 2 ? 2 : N)' "$PHO/val_zs.tsv" > "$OUT/_zs/val_zs.tsv"
echo "[TẬP ĐO] val Clean12 $(wc -l < "$OUT/val_c12.txt") câu, $(cut -d'|' -f2 "$OUT/val_c12.txt" | sort -u | wc -l) giọng · val_zs $(($(wc -l < "$OUT/_zs/val_zs.tsv") - 1)) câu"
echo "[CHECKPOINT] $(for CK in $CKPTS; do basename "$CK"; done | tr '\n' ' ')"

sinh() {   # $1 khóa việc, phần còn lại: lệnh. Xong thì ghi dấu để chạy lại không sinh lại
  local dau="$OUT/_xong/$1__N${N}"
  if [ -f "$dau" ]; then echo "[ĐÃ SINH] $1"; return; fi
  echo; echo "===== SINH $1"
  shift
  "$@"
  touch "$dau"
}
cd "$CAY"

# ---- Phần 1: chọn mốc
for CK in $CKPTS; do
  CKN="$(basename "$CK" .ckpt)"
  sinh "${CKN}__id_audio_mau" "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an "$OUT/val_c12.txt" \
    --speakers "$SPK" --out "$OUT/listen_val" "${CHON[@]}"
  if [ "${CHI_ID:-0}" = 1 ]; then
    sinh "${CKN}__chi_id" "$PY_SINH" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist "$OUT/val_c12.txt" --n 100000 \
      --che-do id --out "$OUT/listen_val" "${CHON[@]}"
  fi
done
echo; echo "===== CHẤM phần 1 (GPU: $ASR, ECAPA)"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --listen "$OUT/listen_val" --data "$VIEW" --speakers "$SPK" \
  --asr-model "$ASR" --batch-size "$BATCH" ${DG_THEM[@]+"${DG_THEM[@]}"}
echo; echo "===== CHỌN MỐC (luật 1)"
"$PY_DO" "$ROOT/matcha_prep/chon_moc_ct_moi.py" chon --out "$OUT"
MOC="$(tr -d '\r\n' < "$OUT/moc_chon.txt")"
CK_CHON=""
for CK in $CKPTS; do [ "$(basename "$CK" .ckpt | tr -d '=')" = "$MOC" ] && CK_CHON="$CK"; done
[ -n "$CK_CHON" ] || { echo "[LỖI] không tìm thấy checkpoint của mốc $MOC trong CKPTS"; exit 1; }
echo "[MỐC CHỌN] $CK_CHON"

# ---- Phần 2: rào zero-shot, mốc chọn so với ct_abc 20k
for CK in "$CK_CHON" "$CT_ABC"; do
  CKN="$(basename "$CK" .ckpt)"
  sinh "${CKN}__zero_shot" "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv "$OUT/_zs/val_zs.tsv" \
    --out "$OUT/listen_zs" "${ZS[@]}"
done
echo; echo "===== CHẤM phần 2 (GPU: $ASR, ECAPA)"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --audio-mau --listen "$OUT/listen_zs" --asr-model "$ASR" --batch-size "$BATCH"
"$PY_DO" "$ROOT/matcha_prep/chon_moc_ct_moi.py" bao_cao --out "$OUT"
echo "[XONG] $OUT/bao_cao_ct_moi.md"

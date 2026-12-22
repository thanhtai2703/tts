#!/usr/bin/env bash
# =============================================================================
# Đo đối chứng Clean12, chế độ chọn giọng (câu hỏi nghiên cứu 1; luật: docs/KE_HOACH_KHOA_LUAN.md mục 3.4 và mục 4,
# "Đối chứng Clean12"; matcha_prep/so_doi_chung.py). Chạy trong Git Bash từ gốc dự án, hoặc trên Colab qua
# do_doi_chung_colab.ipynb (gói bằng matcha_prep/dong_goi_colab_doi_chung.py):
#   N=1 OUT=E:/Research/Final/do_doi_chung_thu bash matcha_prep/do_doi_chung.sh    # chạy thử: 1 câu mỗi giọng
#   bash matcha_prep/do_doi_chung.sh
# Ba checkpoint ở mốc 29 999: ct_moi_doi_chung (Matcha gốc), ct_moi_a (chỉ A), ct_moi (A + C). Val Clean12 (399 câu,
#   12 giọng), như phần 1 của do_ct_moi.sh: ID + audio mẫu cố định (cột audio_mau của matcha_prep/speakers.tsv), T 0,3,
#   K1, không CFG, 10 bước, HiFi-GAN universal khử rè 0,00025. Lời: cột text_dau của metadata.tsv (transcript
#   PhoWhisper-large, chưa kiểm tay). Chấm: CER, WER (= SER), SECS cặp, SECS tâm, nhận dạng giọng trong 12 tâm, độ dài,
#   khoảng ngừng (danh_gia.py).
#   -> $OUT/listen_val/danh_gia/bao_cao.md, $OUT/bao_cao_doi_chung.md (bảng chính, so theo cặp câu, luật, theo giọng)
# Chạy lại: phần đã sinh đủ thì bỏ qua (dấu $OUT/_xong), phần chấm có bộ nhớ đệm.
# Biến môi trường: PY_SINH (env matcha_demo), PY_DO (env danh_gia), CAY (_demo_moi), OUT, CKPTS, N, ASR, BATCH,
#   VIEW (thư mục dữ liệu tạm cho danh_gia.py, có liên kết tới wav; mặc định $OUT/_c12; trên Colab đặt ngoài Drive vì
#   Drive không tạo được liên kết).
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
C12="$ROOT/data/matcha/clean12"
SPK="$ROOT/matcha_prep/speakers.tsv"
OUT="${OUT:-$ROOT/do_doi_chung}"
VIEW="${VIEW:-$OUT/_c12}"
CKPTS="${CKPTS:-$ROOT/runs/matcha_ct_moi_doi_chung/checkpoints/ct_moi_doi_chung_step=029999.ckpt $ROOT/runs/matcha_ct_moi_a/checkpoints/ct_moi_a_step=029999.ckpt $ROOT/runs/matcha_ct_moi/checkpoints/ct_moi_step=029999.ckpt}"
N="${N:-0}"
ASR="${ASR:-vinai/PhoWhisper-large}"
BATCH="${BATCH:-2}"
CHON=(--temperature 0.3 --cfg-w 1 --cfg-kieu giong --cach-do-dai tb)

for f in "$PY_SINH" "$PY_DO" "$CAY/tools_vi/sinh_audio_mau.py" "$SPK" "$C12/metadata.tsv" "$C12/filelists/val.txt" \
         "$C12/filelists/du_an.txt"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }
done
for CK in $CKPTS; do [ -f "$CK" ] || { echo "[LỖI] không thấy checkpoint $CK"; exit 1; }; done
"$PY_DO" -c "import speechbrain, transformers, scipy" 2>/dev/null || { echo "[LỖI] $PY_DO thiếu speechbrain/transformers/scipy"; exit 1; }
"$PY_DO" "$ROOT/matcha_prep/so_doi_chung.py" tu_kiem

mkdir -p "$VIEW/filelists" "$OUT/_xong"
# Liên kết (không cần quyền admin, không tốn dung lượng):
#   $CAY/data/clean12 -> data/matcha/clean12: đường dẫn data/... trong filelist và cột audio_mau của speakers.tsv tính từ $CAY
#   $VIEW = dữ liệu cho danh_gia.py: metadata.tsv (id, spk, ten, phong_cach, text_norm = lời có dấu câu),
#   filelists/train.txt (30 câu train cố định mỗi giọng của du_an.txt: dựng tâm giọng, chon_moc_ct_moi.cau_tam),
#   wavs -> data/matcha/clean12/wavs
"$PY_DO" - "$CAY" "$C12" "$VIEW" "$ROOT/matcha_prep" <<'PY'
import csv, os, sys
from pathlib import Path
cay, c12, out, mp = map(Path, sys.argv[1:5])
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

# Tập đo. N > 0: N câu đầu mỗi giọng (chạy thử). awk, không dùng tail | head (SIGPIPE với set -o pipefail)
awk -F'|' -v N="$N" 'N == 0 || dem[$2]++ < N' "$C12/filelists/val.txt" > "$OUT/val_c12.txt"
echo "[TẬP ĐO] val Clean12 $(wc -l < "$OUT/val_c12.txt") câu, $(cut -d'|' -f2 "$OUT/val_c12.txt" | sort -u | wc -l) giọng"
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
for CK in $CKPTS; do
  CKN="$(basename "$CK" .ckpt)"
  sinh "${CKN}__id_audio_mau" "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an "$OUT/val_c12.txt" \
    --speakers "$SPK" --out "$OUT/listen_val" "${CHON[@]}"
done
echo; echo "===== CHẤM (GPU: $ASR, ECAPA)"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --listen "$OUT/listen_val" --data "$VIEW" --speakers "$SPK" \
  --asr-model "$ASR" --batch-size "$BATCH"
echo; echo "===== BẢNG ĐỐI CHỨNG"
"$PY_DO" "$ROOT/matcha_prep/so_doi_chung.py" bao_cao --out "$OUT" --speakers "$SPK"
echo "[XONG] $OUT/bao_cao_doi_chung.md"

#!/usr/bin/env bash
# =============================================================================
# Đo đầy đủ chỉ số đề cương, chế độ chọn giọng (chưa gồm zero-shot), cho ba bản đối chứng và bản demo
# (docs/KE_HOACH_KHOA_LUAN.md mục 4, "Đối chứng Clean12" và "Đo đầy đủ theo đề cương"). Chạy trong Git Bash từ gốc dự án
# hoặc trên Colab qua do_day_du_colab.ipynb (gói bằng matcha_prep/dong_goi_colab_day_du.py):
#   N=1 OUT=E:/Research/Final/do_day_du_thu bash matcha_prep/do_day_du.sh      # chạy thử: 1 câu mỗi giọng
#   bash matcha_prep/do_day_du.sh                                                # LOI=whisper: lời transcript hiện có
#   LOI=kiem bash matcha_prep/do_day_du.sh                                       # sau khi kiểm lời tay
# Hệ thống (mốc 29 999, ID + audio mẫu chính thức, T 0,3, K1, không CFG, 10 bước):
#   ct_moi_doi_chung (Matcha gốc), ct_moi_a (+ A), ct_moi (+ A + C): HiFi-GAN universal khử rè 0,00025
#   demo: ct_moi + HiFi-GAN tinh chỉnh ft020k (runs/hifigan_c12/g_00020000), không khử rè, như web
# Lời (LOI):
#   whisper  filelist data/matcha/clean12/filelists/val.txt, tham chiếu cột text_dau (PhoWhisper-large, chưa kiểm tay)
#   kiem     filelist data/matcha/clean12_kiem/filelists/val_kiem.txt (matcha_prep/dung_val_kiem.py), tham chiếu text_kiem;
#            câu bị loại không sinh, không đo. OUT mặc định khác để không lẫn với lần đo bằng lời cũ.
# Các bước: sinh (bỏ qua phần đã sinh) -> danh_gia.py (CER, WER, SECS cặp và tâm, nhận dạng, độ dài, khoảng ngừng, RTF GPU)
#   -> so_doi_chung.py bao_cao (so theo cặp câu, luật A/C) -> do_de_cuong.py --pc-hoc (F0-RMSE, UTMOS, tốc độ đọc, phân
#   loại phong cách học trên câu train thật) -> so_doi_chung.py bang_de_cuong (bảng gộp; thêm RTF CPU nếu có RTF_CPU).
# Kết quả: $OUT/bao_cao_doi_chung.md, $OUT/bao_cao_de_cuong.md, $OUT/listen_val/danh_gia/, $OUT/listen_val/de_cuong/
# Biến môi trường: PY_SINH, PY_DO, CAY, OUT, LOI, N, ASR, BATCH, VIEW (dữ liệu tạm cho bước chấm, có liên kết tới wav;
#   trên Colab đặt ngoài Drive), RTF_CPU (rtf_cpu.tsv của do_rtf_cpu.py, mặc định $ROOT/do_rtf_cpu/rtf_cpu.tsv nếu có).
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
PY_SINH="${PY_SINH:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DO="${PY_DO:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
CAY="${CAY:-$ROOT/_demo_moi}"
C12="$ROOT/data/matcha/clean12"
KIEM="$ROOT/data/matcha/clean12_kiem"
SPK="$ROOT/matcha_prep/speakers.tsv"
LOI="${LOI:-whisper}"
case "$LOI" in
  whisper) FL="$C12/filelists/val.txt"; OUT="${OUT:-$ROOT/do_doi_chung}" ;;
  kiem)    FL="$KIEM/filelists/val_kiem.txt"; OUT="${OUT:-$ROOT/do_day_du_kiem}" ;;
  *) echo "[LỖI] LOI phải là whisper hoặc kiem, có '$LOI'"; exit 1 ;;
esac
VIEW="${VIEW:-$OUT/_c12}"
N="${N:-0}"
ASR="${ASR:-vinai/PhoWhisper-large}"
BATCH="${BATCH:-2}"
VOC_FT="$ROOT/runs/hifigan_c12/g_00020000"
RTF_CPU="${RTF_CPU:-$ROOT/do_rtf_cpu/rtf_cpu.tsv}"
CK_DC="$ROOT/runs/matcha_ct_moi_doi_chung/checkpoints/ct_moi_doi_chung_step=029999.ckpt"
CK_A="$ROOT/runs/matcha_ct_moi_a/checkpoints/ct_moi_a_step=029999.ckpt"
CK_MOI="$ROOT/runs/matcha_ct_moi/checkpoints/ct_moi_step=029999.ckpt"
CHON=(--temperature 0.3 --cfg-w 1 --cfg-kieu giong --cach-do-dai tb)
DEMO=(--vocoder hifigan_ft --hifigan-ft "$VOC_FT" --khu-re 0)

for f in "$PY_SINH" "$PY_DO" "$CAY/tools_vi/sinh_audio_mau.py" "$SPK" "$C12/metadata.tsv" "$FL" "$C12/filelists/du_an.txt" \
         "$CK_DC" "$CK_A" "$CK_MOI" "$VOC_FT"; do
  [ -f "$f" ] || { echo "[LỖI] không thấy $f"; [ "$LOI" = kiem ] && echo "  (LOI=kiem: chạy matcha_prep/kiem_loi_val.py ap_dung rồi matcha_prep/dung_val_kiem.py trước)"; exit 1; }
done
[ "$LOI" = kiem ] && { [ -f "$KIEM/metadata.tsv" ] || { echo "[LỖI] không thấy $KIEM/metadata.tsv"; exit 1; }; }
"$PY_DO" -c "import speechbrain, transformers, scipy, parselmouth" 2>/dev/null \
  || { echo "[LỖI] $PY_DO thiếu speechbrain/transformers/scipy/parselmouth (pip install praat-parselmouth==0.4.5)"; exit 1; }
"$PY_DO" "$ROOT/matcha_prep/so_doi_chung.py" tu_kiem
"$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --tu-kiem

mkdir -p "$VIEW/filelists" "$OUT/_xong"
# $VIEW = dữ liệu cho bước chấm: metadata.tsv (id, spk, ten, phong_cach, split, text_norm = lời tham chiếu: text_dau, hoặc
#   text_kiem cho câu val khi LOI=kiem, câu val bị loại để trống), filelists/train.txt (30 câu train mỗi giọng: tâm giọng),
#   filelists/pc_hoc.txt (60 câu train mỗi giọng: học bộ phân loại phong cách), wavs -> data/matcha/clean12/wavs
"$PY_DO" - "$CAY" "$C12" "$KIEM" "$VIEW" "$ROOT/matcha_prep" "$LOI" <<'PY'
import csv, os, sys
from pathlib import Path
cay, c12, kiem, out, mp = map(Path, sys.argv[1:6])
loi = sys.argv[6]
sys.path.insert(0, str(mp))
from chon_moc_ct_moi import cau_pc, cau_tam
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
nguon = (kiem if loi == "kiem" else c12) / "metadata.tsv"
with open(nguon, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
n_val = 0
with open(out / "metadata.tsv", "w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
    wr.writerow(["id", "spk", "ten", "phong_cach", "split", "text_norm"])
    for r in rows:
        txt = r["text_dau"]
        if loi == "kiem" and r["split"] == "val":
            txt = r["text_kiem"] if r.get("kiem") in ("dung", "sua") else ""
            n_val += bool(txt.strip())
        wr.writerow([r["id"], r["spk"], r["ten"], r["phong_cach"], r["split"], txt])
du_an = (c12 / "filelists" / "du_an.txt").read_text(encoding="utf-8").splitlines()
for ten, ds in (("train.txt", cau_tam(du_an)), ("pc_hoc.txt", cau_pc(du_an))):
    thieu = [d for d in ds if not (c12 / "wavs" / d.split("|", 1)[0].split("/wavs/", 1)[1]).is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} wav cho {ten}, ví dụ {thieu[0]}")
    (out / "filelists" / ten).write_text("\n".join(ds) + "\n", encoding="utf-8")
print(f"[DỮ LIỆU] lời {loi} ({nguon}): {len(rows)} dòng" + (f", {n_val} câu val có lời đã kiểm" if loi == "kiem" else "")
      + f"; tâm giọng {len(cau_tam(du_an))} câu, học phong cách {len(cau_pc(du_an))} câu")
PY

awk -F'|' -v N="$N" 'N == 0 || dem[$2]++ < N' "$FL" > "$OUT/val_c12.txt"
echo "[TẬP ĐO] $(wc -l < "$OUT/val_c12.txt") câu, $(cut -d'|' -f2 "$OUT/val_c12.txt" | sort -u | wc -l) giọng ($FL)"

sinh() {   # $1 khóa việc (cùng khóa với do_doi_chung.sh: chạy trên cùng OUT thì không sinh lại), phần còn lại: lệnh
  local dau="$OUT/_xong/$1__N${N}"
  if [ -f "$dau" ]; then echo "[ĐÃ SINH] $1"; return; fi
  echo; echo "===== SINH $1"
  shift
  "$@"
  touch "$dau"
}
cd "$CAY"
for CK in "$CK_DC" "$CK_A" "$CK_MOI"; do
  sinh "$(basename "$CK" .ckpt)__id_audio_mau" "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an "$OUT/val_c12.txt" \
    --speakers "$SPK" --out "$OUT/listen_val" "${CHON[@]}"
done
sinh "$(basename "$CK_MOI" .ckpt)__id_audio_mau_ft020k" "$PY_SINH" tools_vi/sinh_audio_mau.py --ckpt "$CK_MOI" \
  --du-an "$OUT/val_c12.txt" --speakers "$SPK" --out "$OUT/listen_val" "${CHON[@]}" "${DEMO[@]}"

echo; echo "===== CHẤM danh_gia.py (GPU: $ASR, ECAPA)"
"$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --listen "$OUT/listen_val" --data "$VIEW" --speakers "$SPK" \
  --asr-model "$ASR" --batch-size "$BATCH"
echo; echo "===== BẢNG ĐỐI CHỨNG (so theo cặp câu)"
"$PY_DO" "$ROOT/matcha_prep/so_doi_chung.py" bao_cao --out "$OUT" --speakers "$SPK" --loi "$LOI"
echo; echo "===== CHẤM do_de_cuong.py (F0-RMSE, UTMOS, tốc độ đọc, phân loại phong cách)"
"$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/listen_val" --data "$VIEW" --speakers "$SPK" --cot-van text_norm \
  --asr-model "$ASR" --batch-size "$BATCH" --pc-hoc "$VIEW/filelists/pc_hoc.txt"
echo; echo "===== BẢNG ĐỀ CƯƠNG"
RC=(); [ -f "$RTF_CPU" ] && RC=(--rtf-cpu "$RTF_CPU")
"$PY_DO" "$ROOT/matcha_prep/so_doi_chung.py" bang_de_cuong --out "$OUT" --loi "$LOI" ${RC[@]+"${RC[@]}"}
echo "[XONG] $OUT/bao_cao_de_cuong.md, $OUT/bao_cao_doi_chung.md, $OUT/listen_val/de_cuong/bao_cao.md"

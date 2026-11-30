#!/usr/bin/env bash
# =============================================================================
# Giai đoạn C (docs/KE_HOACH_KHOA_LUAN.md mục 3.7; THUE_MAY.md mục 13): sinh + đo v1, các mốc v2 (P3) và 2b trên máy thuê.
#   bash ~/vi-style-tts/matcha_prep/do_p3.sh moc "logs/ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt"   # v1: mốc so
#        sánh, một lần (v2 khởi tạo từ đây; không train tiếp mô hình nền thì v1 = ~/nen/ct_abc_step=019999.ckpt)
#   bash ~/vi-style-tts/matcha_prep/do_p3.sh moc "logs/p3_v2/checkpoints/p3_v2_step=004999.ckpt"
#   bash ~/vi-style-tts/matcha_prep/do_p3.sh cho p3_v2 4      # chờ và đo lần lượt mốc mới của logs/p3_v2 tới khi đủ 4 mốc
#   bash ~/vi-style-tts/matcha_prep/do_p3.sh quyet            # bảng gộp mọi mốc (bộ nhớ đệm) + giai_doan_c.py phan-tich
# Mỗi mốc, cấu hình web (ID + audio mẫu của speakers.tsv, T 0,3, 10 bước, K1, seed theo câu, HiFi-GAN ft g_00050000):
#   val 200 (ID gốc 0–4)   + copy-synth (một lần); v2: thêm HiFi-GAN universal + 0,00025 trên cùng mel (P3-5)
#   val ngắn               không đệm và có đệm (P3-2, P3-4); v1 và v2
#   val_zs                 zero-shot: ID rỗng, audio mẫu câu khác cùng người, K1, universal + khử rè 0,02 (P3-6)
#   2b                     hai lượt trên 168 câu val 200, mỗi câu một [nhấn] (the_2b.tsv): khớp điều khiển, lỗi ở từ nhấn
# rồi đo: do_de_cuong.py (chỉ cấu hình của mốc này: bảng _bao_cao_<mốc>) và danh_gia.py --audio-mau.
# Chạy lại = chỉ làm phần thiếu (wav có rồi bỏ qua; ASR, ECAPA, UTMOS, căn chỉnh có bộ nhớ đệm). Hai lệnh đo không chạy chồng
# lên nhau: khóa $OUT/.khoa (flock), lệnh sau đợi lệnh trước.
# Biến môi trường (mặc định = máy thuê):
#   CAY      cây mã chạy sinh (~/Matcha-TTS)          MATCHA  thư mục dữ liệu (data/da_giong_v2b, data/pho_nen, data/p3) = CAY
#   OUT      thư mục kết quả ($MATCHA/do_p3)            PY_SINH, PY_DO  python sinh (.venv của Matcha) và đo (~/asr)
#   HIFI     bộ sinh HiFi-GAN ft (~/nen/g_00050000)     SPK     speakers.tsv có cột audio_mau (matcha_prep/speakers.tsv)
#   VAL_ZS   val_zs.tsv (data/pho_nen)                  VAL_NGAN, THE2B, BO_CAU, THONG_KE_2B: như dưới
#   N        số câu mỗi giọng (0 = tất cả; chạy thử)     CPU=1 sinh trên CPU     CHI_SINH=1 chỉ sinh, không đo
#   DO_THEM  tham số thêm cho do_de_cuong.py (vd. --bo-utmos)
# Chạy thử ở máy nhà (Git Bash): xem THUE_MAY.md mục 13.0.
# =============================================================================
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
w() { case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) printf '%s\n' "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#' ;; *) printf '%s\n' "$1" ;; esac; }
LENH="${1:?cần: moc <checkpoint> | cho <bản> <số mốc> | quyet}"
ROOT="$(w "$(cd "$(dirname "$0")/.." && pwd)")"
CAY="${CAY:-$HOME/Matcha-TTS}"
MATCHA="${MATCHA:-$CAY}"
OUT="${OUT:-$MATCHA/do_p3}"
PY_SINH="${PY_SINH:-$CAY/.venv/bin/python3}"
PY_DO="${PY_DO:-$HOME/asr/bin/python3}"
HIFI="${HIFI:-$HOME/nen/g_00050000}"
SPK="${SPK:-$ROOT/matcha_prep/speakers.tsv}"
DATA="$MATCHA/data/da_giong_v2b"
VAL_ZS="${VAL_ZS:-$MATCHA/data/pho_nen/val_zs.tsv}"
VAL_NGAN="${VAL_NGAN:-$ROOT/data/matcha/val_ngan}"
THE2B="${THE2B:-$ROOT/data/matcha/giai_doan_b/the_2b.tsv}"
BO_CAU="${BO_CAU:-$ROOT/data/matcha/giai_doan_a/cau_tieng_anh.tsv}"
THONG_KE_2B="${THONG_KE_2B:-$MATCHA/data/p3/nhan_2b/thong_tin.json}"
N="${N:-0}"
CPU="${CPU:-0}"
CHI_SINH="${CHI_SINH:-0}"
read -r -a DO_THEM <<< "${DO_THEM:-}"
IDS="0 1 2 3 4"
mkdir -p "$OUT/val200" "$OUT/val_ngan" "$OUT/val_zs"

kiem_file() { for f in "$@"; do [ -e "$f" ] || { echo "[LỖI] không thấy $f"; exit 1; }; done; }
kiem_file "$PY_SINH" "$DATA/filelists/val.txt" "$DATA/metadata.tsv" "$SPK" "$HIFI" "$VAL_NGAN/filelists/val.txt" \
  "$VAL_NGAN/metadata.tsv" "$THE2B" "$BO_CAU" "$CAY/tools_vi/hai_luot.py"
grep -q -- '"--hai-luot"' "$CAY/tools_vi/synth_checkpoints.py" || {
  echo "[LỖI] $CAY/tools_vi/synth_checkpoints.py là bản cũ (chưa có --hai-luot): chép tools_vi từ matcha_prep/matcha_overlay"; exit 1; }

chon() {   # chon <filelist nguồn> <tiền tố đường dẫn tương đối> <giọng> [tsv có cột id cần giữ] > filelist (N câu mỗi giọng)
  awk -F'|' -v R="$2/" -v N="$N" -v IDS="$3" -v GIU="${4:-}" '
    BEGIN { n = split(IDS, a, " "); for (k = 1; k <= n; k++) ok[a[k]] = 1; OFS = "|"
            if (GIU != "") while ((getline l < GIU) > 0) { split(l, c, "\t"); giu[c[1]] = 1 } }
    { id = $1; sub(/^.*\//, "", id); sub(/\.wav$/, "", id) }
    ($2 in ok) && (GIU == "" || (id in giu)) && (N == 0 || dem[$2]++ < N) {
      if ($1 !~ /^([A-Za-z]:)?\//) $1 = R $1; print $1, $2, $3 }' "$1"
}
FL="$OUT/val200/filelist.txt"
FL_2B="$OUT/val200/filelist_2b.txt"
FL_N="$OUT/val_ngan/filelist.txt"
chon "$DATA/filelists/val.txt" "$MATCHA" "$IDS" > "$FL"
chon "$DATA/filelists/val.txt" "$MATCHA" "$IDS" "$THE2B" > "$FL_2B"
chon "$VAL_NGAN/filelists/val.txt" "$ROOT" "$IDS" > "$FL_N"
N_ZS=0
[ "$N" != 0 ] && N_ZS=$((N * 2))

khoa() {   # giữ khóa $OUT/.khoa tới hết tiến trình (flock có trên Linux; máy nhà không có thì bỏ qua)
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$OUT/.khoa"
    flock -n 9 || { echo "[CHỜ] một lệnh đo khác đang chạy, đợi..."; flock 9; }
  fi
}

do_moc() {   # do_moc <checkpoint>
  local CK="$1" STEM LOAI=v1
  kiem_file "$CK"
  STEM="$(basename "$CK" .ckpt | tr -d '=')"
  case "$STEM" in p3_v2_step*) LOAI=v2 ;; p3_2b_step*) LOAI=2b ;; ct_abc_moi_step019999|ct_abc_step019999) LOAI=v1 ;;
    *) echo "[LỖI] $STEM: chỉ đo ct_abc_moi_step=019999 hoặc ct_abc_step=019999 (v1), p3_v2_step=*, p3_2b_step=*"; exit 1 ;;
  esac
  local KW=(--ckpt "$CK" --n 100000 --che-do id_audio --temperature 0.3 --seed-theo-cau --cach-do-dai tb --speakers "$SPK")
  local FT=(--vocoder hifigan_ft --hifigan-ft "$HIFI")
  local ZS=(--ckpt "$CK" --tsv "$VAL_ZS" --out "$OUT/val_zs" --temperature 0.3 --cach-do-dai tb --seed-theo-cau --khu-re 0.02
            --n "$N_ZS")
  [ "$CPU" = 1 ] && { KW+=(--cpu); ZS+=(--cpu); }
  echo; echo "########## MỐC $STEM ($LOAI) — $(date '+%F %T')"
  ( cd "$CAY"
    echo "===== SINH val 200 ($(wc -l < "$FL") câu)"
    "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" "${FT[@]}" --filelist "$FL" --out "$OUT/val200" --copy-synth
    if [ "$LOAI" = 2b ]; then
      echo "===== SINH 2b hai lượt ($(wc -l < "$FL_2B") câu)"
      "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" "${FT[@]}" --filelist "$FL_2B" --out "$OUT/val200" \
        --the "$THE2B" --hai-luot --thong-ke-2b "$THONG_KE_2B"
    else
      echo "===== SINH val ngắn ($(wc -l < "$FL_N") đoạn), không đệm và có đệm"
      "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" "${FT[@]}" --filelist "$FL_N" --out "$OUT/val_ngan" --copy-synth
      "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" "${FT[@]}" --filelist "$FL_N" --out "$OUT/val_ngan" --dem-cau-ngan
    fi
    if [ "$LOAI" = v2 ]; then
      echo "===== SINH val 200, HiFi-GAN universal + 0,00025 (P3-5)"
      "$PY_SINH" tools_vi/synth_checkpoints.py "${KW[@]}" --filelist "$FL" --out "$OUT/val200"
    fi
    if [ -f "$VAL_ZS" ]; then
      echo "===== SINH val_zs (zero-shot)"
      "$PY_SINH" tools_vi/sinh_audio_mau.py "${ZS[@]}"
    else
      echo "[CHÚ Ý] không thấy $VAL_ZS: bỏ zero-shot (chỉ được khi chạy thử)"
    fi )
  if [ "$CHI_SINH" = 1 ]; then echo "[XONG] chỉ sinh (CHI_SINH=1)"; return; fi
  echo "===== ĐO val 200"
  "$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val200" --data "$DATA" --speakers "$ROOT/matcha_prep/speakers.tsv" \
    --chi "${STEM}_*" --bao-cao-dir "$OUT/val200/_bao_cao_$STEM" "${DO_THEM[@]}"
  if [ "$LOAI" != 2b ]; then
    echo "===== ĐO val ngắn"
    "$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val_ngan" --data "$VAL_NGAN" \
      --speakers "$ROOT/matcha_prep/speakers.tsv" --chi "${STEM}_*" --bao-cao-dir "$OUT/val_ngan/_bao_cao_$STEM" "${DO_THEM[@]}"
  fi
  if [ -s "$OUT/val_zs/cap.tsv" ]; then
    echo "===== ĐO val_zs"
    "$PY_DO" "$ROOT/matcha_prep/danh_gia.py" --audio-mau --listen "$OUT/val_zs"
  fi
  touch "$OUT/.xong_$STEM"
  echo "[XONG MỐC] $STEM — $(date '+%F %T'): $OUT/val200/_bao_cao_$STEM/bao_cao.md"
}

on_dinh() {   # checkpoint đã ghi xong: kích thước không đổi sau 60 giây
  local a b
  a=$(stat -c %s "$1" 2>/dev/null || echo 0); sleep 60; b=$(stat -c %s "$1" 2>/dev/null || echo 1)
  [ "$a" = "$b" ] && [ "$a" != 0 ]
}

case "$LENH" in
  moc)
    khoa
    do_moc "${2:?cần đường dẫn checkpoint}"
    ;;
  cho)
    BAN="${2:?cần bản: p3_v2 hoặc p3_2b}"; CAN="${3:-4}"
    while true; do
      DA=0
      for ck in $(ls "$CAY/logs/$BAN/checkpoints/${BAN}_step="*.ckpt 2>/dev/null | sort); do
        STEM="$(basename "$ck" .ckpt | tr -d '=')"
        if [ -f "$OUT/.xong_$STEM" ]; then DA=$((DA + 1)); continue; fi
        on_dinh "$ck" || continue
        ( khoa; do_moc "$ck" )
        DA=$((DA + 1))
      done
      [ "$DA" -ge "$CAN" ] && { echo "[XONG] đã đo $DA mốc của $BAN"; break; }
      echo "[CHỜ] $BAN: đã đo $DA/$CAN mốc — $(date '+%T'); kiểm lại sau 5 phút"
      sleep 300
    done
    ;;
  quyet)
    khoa
    echo "===== BẢNG GỘP val 200, val ngắn (mọi mốc; phần đã đo lấy từ bộ nhớ đệm)"
    "$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val200" --data "$DATA" --speakers "$ROOT/matcha_prep/speakers.tsv" \
      --bao-cao-dir "$OUT/val200/_bao_cao" "${DO_THEM[@]}"
    "$PY_DO" "$ROOT/matcha_prep/do_de_cuong.py" --listen "$OUT/val_ngan" --data "$VAL_NGAN" \
      --speakers "$ROOT/matcha_prep/speakers.tsv" --bao-cao-dir "$OUT/val_ngan/_bao_cao" "${DO_THEM[@]}"
    "$PY_DO" "$ROOT/matcha_prep/giai_doan_c.py" phan-tich --do "$OUT" --bo-cau "$BO_CAU" --the-2b "$THE2B"
    ;;
  *)
    echo "[LỖI] lệnh phải là moc, cho hoặc quyet; có: $LENH"; exit 1
    ;;
esac

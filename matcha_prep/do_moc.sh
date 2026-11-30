#!/usr/bin/env bash
# =============================================================================
# Đo mô hình nền lai ID + audio mẫu trên máy thuê (THUE_MAY.md 10.6–10.7). Sinh bằng ~/Matcha-TTS/.venv, chấm bằng ~/asr.
#   bash ~/vi-style-tts/matcha_prep/do_moc.sh val  "<glob checkpoint>"    # Cổng 1, mỗi 25 000 bước, Cổng 2
#   bash ~/vi-style-tts/matcha_prep/do_moc.sh test "<checkpoint đã chọn>"  # test PAB-U, PAB-S: MỘT lần, sau Cổng 2
#   bash ~/vi-style-tts/matcha_prep/do_moc.sh ct   "<checkpoint tinh chỉnh>" # Cổng 3 (THUE_MAY.md 11.7)
# Đường dẫn checkpoint tính từ ~/Matcha-TTS; glob đặt trong ngoặc kép. Mỗi lần chỉ đưa các mốc MỚI: kết quả cộng dồn vào
# cùng thư mục, bảng gồm mọi mốc đã đo, phần chấm của mốc cũ lấy từ bộ nhớ đệm (dac_trung.jsonl).
#   val : listen_nen_zs/danh_gia_audio_mau/bao_cao.md  zero-shot, val_zs: 5 người chưa gặp, 141 câu x 2 bản (Cổng 1 điều 3)
#         listen_nen_val/danh_gia/bao_cao.md           chọn giọng (_idaudio) và chỉ ID, val: 200 người đã gặp (điều 2)
#   test: listen_test_pabu/danh_gia_audio_mau/          zero-shot, PAB-U: 20 người chưa gặp (so với viXTTS, mục 5.4)
#         listen_test_pabs_zs/danh_gia_audio_mau/       zero-shot, PAB-S: 20 người đã gặp
#         listen_test_pabs/danh_gia/                    chọn giọng và chỉ ID, cùng câu PAB-S: đủ ba chế độ cho RQ4
#   ct  : listen_ct_val/danh_gia/bao_cao.md            chọn giọng và chỉ ID, 5 giọng dự án, data/ct/filelists/val.txt
#                                                      (200 câu); audio mẫu cố định = cột audio_mau của speakers.tsv
#         listen_ct_zs/danh_gia_audio_mau/bao_cao.md   zero-shot, val_zs như chế độ val (nhánh audio mẫu có quên không)
# Audio mẫu cố định của chế độ chọn giọng: PhoAudiobook = câu train đầu tiên (train.txt đã sắp xếp) của từng người; dự án
# (ct) = cột audio_mau của speakers.tsv, chọn bằng tai 11/11/2026.
# ASR cho CER: PhoWhisper-large (đổi bằng ASR=...), như bài PhoAudiobook (arXiv 2506.01322) để so được với số đã công bố.
# Transcript train/val của PhoAudiobook chỉ giữ câu mà Whisper-large-v3 và PhoWhisper-large ra GIỐNG HỆT nhau, nên CER của
# _goc trên val bị kéo thấp (đo 10/11/2026, mốc 199999: 1,2 %, không phải 0 vì khác chuẩn hóa văn bản); test PAB-U/PAB-S
# đã được tác giả nghe sửa tay nên không bị ảnh hưởng.
# Bộ nhớ đệm dac_trung.jsonl không ghi tên mô hình ASR: đổi ASR thì xóa danh_gia*/dac_trung.jsonl của thư mục đã chấm.
# CFG khi sinh (sửa đổi B): CFG_W=2 CFG_KIEU=giong bash do_moc.sh val "..." ; thư mục kết quả thêm hậu tố _cfg2-giong nên
# cùng bảng so được với bản không CFG (CFG_W=1, mặc định: như trước).
# Temperature độ dài (sửa đổi C, chỉ checkpoint có bộ độ dài flow): DUR_T=0.5 bash do_moc.sh val "..." ; hậu tố _dt0.5;
# không đặt = theo checkpoint (1,0).
# =============================================================================
set -euo pipefail
CHE_DO="${1:?cần: val, test hoặc ct}"
CK="${2:?cần glob checkpoint, trong ngoặc kép}"
M="${MATCHA:-$HOME/Matcha-TTS}"
P="$(cd "$(dirname "$0")" && pwd)"
PY="$M/.venv/bin/python3"
PY_DG="$HOME/asr/bin/python3"
T="${TEMPERATURE:-0.3}"
ASR="${ASR:-vinai/PhoWhisper-large}"
CFG=(--cfg-w "${CFG_W:-1}" --cfg-kieu "${CFG_KIEU:-giong}")   # tham số sinh chung cho mọi lệnh sinh bên dưới
if [ -n "${DUR_T:-}" ]; then CFG+=(--dur-temperature "$DUR_T"); fi
cd "$M"
[ -x "$PY_DG" ] || { echo "[LỖI] chưa có môi trường ~/asr (THUE_MAY.md mục 2)"; exit 1; }
# shellcheck disable=SC2086
ls $CK >/dev/null 2>&1 || { echo "[LỖI] không checkpoint nào khớp $CK (đường dẫn tính từ $M)"; exit 1; }
echo "[ĐO] $CHE_DO: $(ls $CK | tr '\n' ' ')"

audio_mau_co_dinh() {   # $1 filelist, $2 tsv ra (id, audio_mau)
  { printf 'id\taudio_mau\n'
    awk -F'|' -v OFS='\t' 'NR == FNR { v[$2]; next } ($2 in v) && !($2 in am) { am[$2] = 1; print $2, $1 }' \
      "$1" data/pho_nen/filelists/train.txt; } > "$2"
  local nv na
  nv=$(cut -d'|' -f2 "$1" | sort -u | wc -l)
  na=$(($(wc -l < "$2") - 1))
  [ "$nv" -eq "$na" ] || { echo "[LỖI] $2 có $na người, $1 có $nv"; exit 1; }
}

zero_shot() {   # $1 tsv của build_pho_nen.py, $2 thư mục ra
  "$PY" tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv "$1" --out "$2" --temperature "$T" "${CFG[@]}"
  "$PY_DG" "$P/danh_gia.py" --audio-mau --listen "$M/$2" --asr-model "$ASR"
}

chon_giong() {   # $1 filelist, $2 tsv audio mẫu cố định (id, audio_mau), $3 thư mục ra, $4 dữ liệu dựng tâm giọng
  "$PY" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an "$1" --speakers "$2" --out "$3" --temperature "$T" "${CFG[@]}"
  "$PY" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist "$1" --n 100000 --che-do id --temperature "$T" --out "$3" \
    "${CFG[@]}"
  "$PY_DG" "$P/danh_gia.py" --listen "$M/$3" --data "$M/$4" --n-tam 10 --asr-model "$ASR"
}

case "$CHE_DO" in
  val)
    zero_shot data/pho_nen/val_zs.tsv listen_nen_zs
    audio_mau_co_dinh data/pho_nen/filelists/val.txt data/pho_nen/audio_mau_val.tsv
    chon_giong data/pho_nen/filelists/val.txt data/pho_nen/audio_mau_val.tsv listen_nen_val data/pho_nen
    ;;
  test)
    # test_pabs.tsv: id wav speaker spk duration text_raw text_norm ipa -> filelist wav|spk|ipa
    awk -F'\t' 'NR > 1 { print $2 "|" $4 "|" $8 }' data/pho_nen/test_pabs.tsv > data/pho_nen/filelists/test_pabs.txt
    zero_shot data/pho_nen/test_pabu.tsv listen_test_pabu
    zero_shot data/pho_nen/test_pabs.tsv listen_test_pabs_zs
    audio_mau_co_dinh data/pho_nen/filelists/test_pabs.txt data/pho_nen/audio_mau_pabs.tsv
    chon_giong data/pho_nen/filelists/test_pabs.txt data/pho_nen/audio_mau_pabs.tsv listen_test_pabs data/pho_nen
    ;;
  ct)
    [ -s data/ct/filelists/val.txt ] || { echo "[LỖI] chưa dựng data/ct (THUE_MAY.md 11.7)"; exit 1; }
    zero_shot data/pho_nen/val_zs.tsv listen_ct_zs
    chon_giong data/ct/filelists/val.txt "$P/speakers.tsv" listen_ct_val data/da_giong_v2b
    ;;
  *)
    echo "[LỖI] chế độ phải là val, test hoặc ct, có: $CHE_DO"; exit 1
    ;;
esac
echo "[XONG] $CHE_DO. Bảng: $M/listen_*/danh_gia*/bao_cao.md"

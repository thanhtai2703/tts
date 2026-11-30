#!/usr/bin/env bash
# =============================================================================
# Chạy thử đầu cuối trên CPU (matcha_prep/CODE_MO_HINH_LAI.md bước 10): không GPU, không tải gì, không đụng bản clone.
#   parquet PhoAudiobook giả -> build_pho_nen.py -> filelist -> datamodule thật (experiment=pho_nen)
#   -> 1 bước train qua Lightning (MAS numpy) -> checkpoint -> sinh ba chế độ (synth_checkpoints.py)
#   -> Cổng 1 (sinh_audio_mau.py) -> danh_gia.py (--audio-mau và chế độ chọn giọng)
#
# Git Bash, từ E:\Research\Final:
#   bash matcha_prep/chay_thu_dau_cuoi.sh [thư mục làm việc, mặc định thư mục tạm mới]      # ~5 phút
# Ba môi trường (đổi bằng biến môi trường nếu khác máy): PY_DUNG có pyarrow/soxr/pyloudnorm/phonemizer (dựng dữ liệu),
# PY_MATCHA = matcha_demo (mô hình), PY_DG = danh_gia (transformers, speechbrain; mô hình ASR/WavLM/ECAPA đã có trong
# cache Hugging Face, chạy offline). Dữ liệu dự án: 2 câu train + 1 câu val mỗi giọng chép từ DU_AN (chỉ đọc), gồm cả
# câu làm audio mẫu cố định trong speakers.tsv. data/pho_nen dựng KHÔNG có --them, như máy thuê (chốt 8/11/2026: huấn
# luyện trước chỉ dùng PhoAudiobook); dữ liệu dự án chỉ dùng để chạy thử đường tinh chỉnh (bước 6, 7, 8).
# =============================================================================
set -euo pipefail
W="$(realpath -m "${1:-$(mktemp -d)}")"
PY_DUNG="${PY_DUNG:-/c/Users/taith/anaconda3/python.exe}"
PY_MATCHA="${PY_MATCHA:-/c/Users/taith/anaconda3/envs/matcha_demo/python.exe}"
PY_DG="${PY_DG:-/c/Users/taith/anaconda3/envs/danh_gia/python.exe}"
DU_AN="${DU_AN:-E:/Research/Matcha-TTS/data/da_giong_v2b}"
ASR="${ASR:-vinai/PhoWhisper-small}"        # nhỏ cho nhanh; đường chạy giống PhoWhisper-medium mặc định
HERE="$(cd "$(dirname "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
G="$W/Matcha-TTS"
CK="$W/ckpt/dau_cuoi.ckpt"
step() { echo; echo "===== $* ====="; }
loc() { grep -v -i -E "warn|WeightNorm|load_state_dict\(|removing weight norm|^\s*$" || true; }   # lọc, luôn 0
chon() { grep -E "$1" || true; }                  # với pipefail: lệnh Python lỗi thì cả dòng vẫn lỗi

step "1. Cây Matcha như máy thuê: bd4d90d + symbols_vi + overlay + vi_tts -> $G"
"$PY_MATCHA" "$HERE/dung_cay_thu.py" --out "$G" --vi-tts

step "2. Dữ liệu dự án thu nhỏ -> $G/data/da_giong_v2b"
"$PY_DUNG" -I - "$DU_AN" "$G/data/da_giong_v2b" "$G/vi_tts/matcha_prep/speakers.tsv" <<'EOF'
import csv, shutil, sys
from collections import defaultdict
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # -I bỏ qua PYTHONUTF8
src, dst, spk_tsv = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with open(spk_tsv, encoding="utf-8", newline="") as fh:
    am = {r["audio_mau"].strip() for r in csv.DictReader(fh, delimiter="\t") if (r.get("audio_mau") or "").strip()}
chon = {}
for ph, n in (("train", 2), ("val", 1)):
    theo = defaultdict(list)
    for l in (src / "filelists" / f"{ph}.txt").read_text(encoding="utf-8").splitlines():
        if l.strip():
            theo[l.split("|")[1]].append(l)
    chon[ph] = []
    for s, ls in sorted(theo.items()):
        uu = [l for l in ls if l.split("|")[0] in am]          # câu audio mẫu cố định của giọng phải có mặt
        chon[ph] += (uu + [l for l in ls if l not in uu])[:n]
(dst / "filelists").mkdir(parents=True, exist_ok=True)
ids = set()
for ph, ls in chon.items():
    (dst / "filelists" / f"{ph}.txt").write_text("\n".join(ls) + "\n", encoding="utf-8", newline="\n")
    for l in ls:
        rel = l.split("|")[0].split("/wavs/", 1)[1]
        (dst / "wavs" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "wavs" / rel, dst / "wavs" / rel)
        ids.add(Path(rel).stem)
lines = (src / "metadata.tsv").read_text(encoding="utf-8").splitlines()
giu = [lines[0]] + [l for l in lines[1:] if l.split("\t", 1)[0] in ids]
(dst / "metadata.tsv").write_text("\n".join(giu) + "\n", encoding="utf-8", newline="\n")
print(f"[DỰ ÁN] train {len(chon['train'])} / val {len(chon['val'])} câu, {len(ids)} wav, metadata {len(giu) - 1} dòng")
EOF

step "3. PhoAudiobook giả -> $W/PhoAudiobook"
"$PY_DUNG" "$HERE/tao_pho_gia.py" --out "$W/PhoAudiobook"

cd "$G"
step "4. build_pho_nen.py như setup_rental.sh bước 4 (khảo sát rồi dựng; ID ghi vào $W/speakers_pho.tsv)"
"$PY_DUNG" -I vi_tts/matcha_prep/build_pho_nen.py --khao-sat --pho "$W/PhoAudiobook" --out "$W/pho_khao_sat" --nproc 4 \
  | chon "^=====|cửa sổ|tổng chỗ ngừng"
"$PY_DUNG" -I vi_tts/matcha_prep/build_pho_nen.py --pho "$W/PhoAudiobook" --out data/pho_nen --wav-prefix data/pho_nen/wavs \
  --speakers-pho "$W/speakers_pho.tsv" --loai-tru-test "$W/PhoAudiobook/test_loai_tru.tsv" \
  --n-val-giong 5 --phut-thu 0.5 --nproc 4 | chon "^\[|người train|filelist:|val_zs|test_pabs|md5 filelist"

step "5. Datamodule thật (experiment=pho_nen) + 1 bước train Lightning trên CPU (MAS numpy) + checkpoint"
"$PY_MATCHA" tools_vi/kiem_thu_lai.py dau_cuoi --goc . --ckpt-out "$CK" 2>&1 | chon "^\[|Error|Traceback"
[ -f "$CK" ] || { echo "[LỖI] bước 5 không ra checkpoint"; exit 1; }

step "6. Sinh ba chế độ từ checkpoint vừa train (synth_checkpoints.py)"
for M in "--che-do id" "--che-do id_audio --speakers vi_tts/matcha_prep/speakers.tsv" \
         "--che-do audio --audio-mau data/pho_nen/wavs/val_zs/validation-00000-of-00001_000000.wav"; do
  # shellcheck disable=SC2086
  "$PY_MATCHA" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist data/da_giong_v2b/filelists/val.txt --n 3 --steps 2 \
    --temperature 0.3 --cpu --out "$W/listen_3_che_do" $M 2>&1 | loc
done

n=$(find "$W/listen_3_che_do" -mindepth 2 -name "*.wav" -not -path "*/_goc/*" | wc -l)
[ "$n" -eq 9 ] || { echo "[LỖI] ba chế độ phải ra 9 wav, có $n"; exit 1; }
echo "[OK] ba chế độ: $n wav"

step "7. Cổng 1: sinh_audio_mau.py (val_zs hai bản mỗi câu; val dự án ở chế độ id_audio)"
"$PY_MATCHA" tools_vi/sinh_audio_mau.py --ckpt "$CK" --tsv data/pho_nen/val_zs.tsv --n 4 --steps 2 --cpu --out "$W/listen_zs" 2>&1 | loc
"$PY_MATCHA" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an data/da_giong_v2b/filelists/val.txt \
  --speakers vi_tts/matcha_prep/speakers.tsv --steps 2 --cpu --out "$W/listen_val" 2>&1 | loc

step "7b. Chế độ chọn giọng trên val PhoAudiobook, đúng lệnh THUE_MAY.md 10.6 (id_audio và id)"
# audio mẫu cố định của mỗi người val = câu train đầu tiên của người đó (train.txt đã sắp xếp; câu val không có trong train)
{ printf 'id\taudio_mau\n'
  awk -F'|' -v OFS='\t' 'NR == FNR { v[$2]; next } ($2 in v) && !($2 in am) { am[$2] = 1; print $2, $1 }' \
    data/pho_nen/filelists/val.txt data/pho_nen/filelists/train.txt; } > data/pho_nen/audio_mau_val.tsv
nv=$(cut -d'|' -f2 data/pho_nen/filelists/val.txt | sort -u | wc -l)
na=$(($(wc -l < data/pho_nen/audio_mau_val.tsv) - 1))
[ "$nv" -eq "$na" ] || { echo "[LỖI] audio_mau_val.tsv có $na người, val có $nv"; exit 1; }
echo "[OK] audio_mau_val.tsv: $na người"
"$PY_MATCHA" tools_vi/sinh_audio_mau.py --ckpt "$CK" --du-an data/pho_nen/filelists/val.txt \
  --speakers data/pho_nen/audio_mau_val.tsv --steps 2 --cpu --out "$W/listen_pho_val" 2>&1 | loc
"$PY_MATCHA" tools_vi/synth_checkpoints.py --ckpt "$CK" --filelist data/pho_nen/filelists/val.txt --n 100000 --steps 2 \
  --temperature 0.3 --che-do id --cpu --out "$W/listen_pho_val" 2>&1 | loc

step "8. danh_gia.py: bảng Cổng 1 (--audio-mau), chế độ chọn giọng trên val dự án và trên val PhoAudiobook"
"$PY_DG" vi_tts/matcha_prep/danh_gia.py --audio-mau --listen "$W/listen_zs" --asr-model "$ASR" --batch-size 4 --cpu 2>&1 \
  | chon "^\||^\[|SECS-WavLM:"
"$PY_DG" vi_tts/matcha_prep/danh_gia.py --listen "$W/listen_val" --data data/da_giong_v2b --asr-model "$ASR" --batch-size 4 \
  --n-tam 2 --cpu 2>&1 | chon "^\||^\["
"$PY_DG" vi_tts/matcha_prep/danh_gia.py --listen "$W/listen_pho_val" --data data/pho_nen --asr-model "$ASR" --batch-size 4 \
  --n-tam 2 --cpu 2>&1 | chon "^\||^\[|Ma trận"
for f in "$W/listen_zs/danh_gia_audio_mau/bao_cao.md" "$W/listen_val/danh_gia/bao_cao.md" \
         "$W/listen_pho_val/danh_gia/bao_cao.md"; do
  [ -f "$f" ] || { echo "[LỖI] thiếu $f"; exit 1; }
done

step "XONG: không lỗi. Kết quả trong $W"

#!/usr/bin/env bash
# Chạy nối ba thử nghiệm của bước 2 (THUE_MAY.md mục 17; luật: docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4). GPU không ngồi chờ
# và không phải canh giờ:
#   A  pho_nen_h1_buoc  tới 20 000 bước rồi tự dừng (trainer.max_steps=20000); ghi pho_nen_h1_buoc_step=019999.ckpt
#   B  pho_nen_sv       chờ x-vector (data/pho_nen/xvector/chi_muc.tsv) xong, rồi tới 20 000 bước và tự dừng
#   C  pho_nen_am_dai   chạy tiếp qua 20k (max_steps 100 000 của config) trong lúc đo; dừng tay ở Bước 12 nếu C không thắng
# Chạy lại được bất cứ lúc nào, kể cả sau khi máy khởi động lại:
#   - thử nghiệm đã có mốc 20k thì bỏ qua;
#   - thử nghiệm đang dở thì chạy tiếp từ last.ckpt.
# A còn đang chạy bằng lệnh cũ (không có trainer.max_steps=20000, sẽ chạy tới 100k): script để A chạy tiếp tới khi có CẢ mốc
# 20k của A VÀ x-vector cho B, đợi 5 phút, rồi dừng A như bấm Ctrl+C và chạy B. Như vậy GPU không ngồi chờ x-vector.
# Không chạy khi đã có một bản script khác đang chạy (khóa ~/noi_buoc2.log.khoa), hoặc khi đang có một lần train khác.
# Dừng bằng max_steps rồi resume với max_steps của config vẫn chạy tiếp từ 20k (đã thử với Lightning 2.4.0, 08/12/2026).
# Chỉ dùng TRƯỚC khi quyết ở Bước 12. Sau khi quyết, lần chạy thắng chạy tiếp bằng lệnh riêng (ckpt_path=.../last.ckpt).
#   tmux -u new -s noi
#   bash ~/vi-style-tts/matcha_prep/noi_buoc2.sh
# Các dòng [noi] (giờ bắt đầu, kết thúc từng thử nghiệm) ghi thêm vào ~/noi_buoc2.log. Mã thoát: 0 xong; khác 0 khi một lần
# train dừng vì lỗi hay Ctrl+C (thử nghiệm sau không chạy); 3 train thoát mà thiếu mốc 20k; 4 không chạy vì trùng.
set -u
GOC=${MATCHA_DIR:-$HOME/Matcha-TTS}
NHAT_KY=${NOI_LOG:-$HOME/noi_buoc2.log}
CHO=${NOI_CHO:-60}            # giây giữa hai lần kiểm file
DOI_GHI=${NOI_DOI_GHI:-300}   # giây chờ trước khi dừng A chạy bằng lệnh cũ (cho chắc last.ckpt đã ghi xong)
MOC=019999                    # mốc 20k: Matcha ghi số bước trước khi optimizer bước, nên file 20 000 bước mang số 019999
XV=data/pho_nen/xvector/chi_muc.tsv
A_CU="experiment=pho_nen_h1_buoc"

ghi() { echo "[noi] $(date +'%d/%m %T') $*" | tee -a "$NHAT_KY"; }

exec 9>>"$NHAT_KY.khoa"
if ! flock -n 9; then
  echo "[noi] KHÔNG CHẠY: đã có một bản noi_buoc2.sh đang chạy (xem: pgrep -af noi_buoc2)"; exit 4
fi

cd "$GOC" || { echo "[LỖI] không có thư mục $GOC"; exit 2; }
# shellcheck disable=SC1091
source .venv/bin/activate || { echo "[LỖI] không có $GOC/.venv"; exit 2; }

chay() {   # $1 = run; $2 = "20k" (dừng ở mốc 20k) hoặc "" (theo max_steps của config)
  local run=$1 d=logs/$1/checkpoints ma
  local them=()
  if [ "$2" = 20k ]; then
    if [ -f "$d/${run}_step=$MOC.ckpt" ]; then ghi "$run đã có mốc 20k, bỏ qua"; return 0; fi
    them+=(trainer.max_steps=20000)
  fi
  [ -f "$d/last.ckpt" ] && them+=("ckpt_path=$d/last.ckpt")
  ghi "bắt đầu $run ${them[*]+${them[*]}}"
  python3 matcha/train.py "experiment=$run" ${them[@]+"${them[@]}"}
  ma=$?
  if [ "$ma" -ne 0 ]; then ghi "$run DỪNG, mã thoát $ma (Ctrl+C hoặc lỗi: xem log phía trên)"; exit "$ma"; fi
  if [ "$2" = 20k ] && [ ! -f "$d/${run}_step=$MOC.ckpt" ]; then
    ghi "[LỖI] $run đã thoát nhưng không có $d/${run}_step=$MOC.ckpt"; exit 3
  fi
  ghi "xong $run"
}

F_A="logs/pho_nen_h1_buoc/checkpoints/pho_nen_h1_buoc_step=$MOC.ckpt"
if pgrep -f "$A_CU" >/dev/null; then
  ghi "A đang chạy bằng lệnh cũ (tới 100k): chờ có mốc 20k của A và x-vector, rồi dừng A"
  n=0
  until { [ -f "$F_A" ] && [ -f "$XV" ]; } || ! pgrep -f "$A_CU" >/dev/null; do
    [ -f "$F_A" ] && [ $((n % 10)) -eq 0 ] && ghi "A đã qua 20k, chờ x-vector (Bước 8): chưa có $XV; A vẫn train tiếp"
    n=$((n + 1))
    sleep "$CHO"
  done
  if [ ! -f "$F_A" ]; then        # thoát trước mốc 20k (lỗi, hoặc lần chạy thử của Bước 6): chạy A như bình thường ở dưới
    ghi "tiến trình có $A_CU đã thoát trước mốc 20k"
  elif pgrep -f "$A_CU" >/dev/null; then
    sleep "$DOI_GHI"
    pkill -INT -f "$A_CU"
    while pgrep -f "$A_CU" >/dev/null; do sleep 5; done
    ghi "A đã dừng"
  fi
fi

if pgrep -f "matcha/train.py" >/dev/null; then
  ghi "KHÔNG CHẠY: đang có một lần train khác: $(pgrep -af 'matcha/train.py' | head -1)"; exit 4
fi

chay pho_nen_h1_buoc 20k

n=0
until [ -f "$XV" ]; do
  [ $((n % 10)) -eq 0 ] && ghi "chờ x-vector (Bước 8): chưa có $XV"
  n=$((n + 1))
  sleep "$CHO"
done

chay pho_nen_sv 20k
chay pho_nen_am_dai ""
ghi "C đã tới max_steps của config"

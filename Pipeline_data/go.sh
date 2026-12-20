#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
umask 077
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}" HF_HUB_ETAG_TIMEOUT=30
export PIP_DISABLE_PIP_VERSION_CHECK=1 UV_HTTP_TIMEOUT=240 UV_HTTP_RETRIES=4
export PATH="$PWD/.tools/bin:$HOME/.deno/bin:$PATH"
action="${1:---help}"
need_token=0
online=0
full=0
runtime=cu128
case "$action" in
  run|pilot) full=1; need_token=1 ;;
  test) full=1 ;;
  status|pull|doctor) need_token=1 ;;
esac
for arg in "$@"; do
  case "$arg" in
    --push) need_token=1 ;;
    --online) need_token=1; online=1 ;;
    cpu|--device=cpu) runtime=cpu ;;
  esac
done
if [[ "$action" == test ]]; then runtime=cpu; fi
if (( full )); then
  for tool in ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || { echo "Thiếu $tool. Trên Ubuntu chạy apt-get update && apt-get install -y ffmpeg"; exit 1; }
  done
fi
if [[ -z "${CLEAN12_PYTHON:-}" && "$runtime" == cu128 && -x "$HOME/Clean12/.venv-cu128/bin/python" ]]; then
  CLEAN12_PYTHON="$HOME/Clean12/.venv-cu128/bin/python"
fi
if [[ -n "${CLEAN12_PYTHON:-}" ]]; then
  py="$CLEAN12_PYTHON"
else
  if ! command -v uv >/dev/null; then
    python3 -m pip install --target "$PWD/.tools" 'uv==0.9.18' || { echo 'Cần python3-pip hoặc uv.'; exit 1; }
  fi
  venv=".venv-$runtime"
  py="$PWD/$venv/bin/python"
  if [[ ! -x "$py" ]]; then
    uv venv --python 3.12 "$venv" || uv venv --python 3.11 "$venv"
  fi
  if (( full )); then
    target="$(sha256sum requirements.txt | cut -d' ' -f1)"
    if [[ ! -f "$venv/$target.ok" ]]; then
      uv pip install --python "$py" torch==2.8.0 torchaudio==2.8.0 --index-url "https://download.pytorch.org/whl/$runtime" || [[ "$runtime" == cu128 ]]
      uv pip install --python "$py" -r requirements.txt
      uv pip check --python "$py"
      "$py" -c 'import torch,torchaudio,onnx,silero_vad,speechbrain; from transformers import pipeline; print("Torch",torch.__version__)'
      touch "$venv/$target.ok"
    fi
  elif ! "$py" -c 'import huggingface_hub' 2>/dev/null; then
    uv pip install --python "$py" 'huggingface-hub==0.36.2' 'requests>=2.32,<3'
  fi
fi
if [[ "$action" == test ]]; then exec "$py" -m unittest discover -s tests; fi
install_deno() {
  [[ "$(uname -m)" == x86_64 ]] || return 1
  mkdir -p .tools/bin || return 1
  local z=".tools/deno.zip"
  curl -fsSL --retry 2 --max-time 150 -o "$z" https://github.com/denoland/deno/releases/download/v2.5.6/deno-x86_64-unknown-linux-gnu.zip || return 1
  echo "fd4f6abc1b6a134fa9a4dba56519f1631f44c88e04e4e3e9a8ff5975dfa66e1a  $z" | sha256sum -c - || return 1
  unzip -oq "$z" deno -d .tools/bin || return 1
  chmod +x .tools/bin/deno || return 1
  rm -f "$z"
}
if (( online )) && ! command -v deno >/dev/null; then
  install_deno || echo "Chưa có Deno. Nếu YouTube lỗi, cài Deno mới hoặc dùng extra/."
fi
if (( need_token )) && [[ -z "${HF_TOKEN:-}" ]]; then
  read -rsp 'HF_TOKEN (nhập ẩn, không lưu vào file): ' HF_TOKEN </dev/tty || { echo 'Dùng terminal hoặc secret HF_TOKEN trên máy thuê.'; exit 1; }
  echo
  [[ -n "$HF_TOKEN" ]] || { echo 'Token trống.'; exit 1; }
  export HF_TOKEN
fi
exec "$py" main.py "$@"

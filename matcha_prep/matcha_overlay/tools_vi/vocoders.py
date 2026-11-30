# -*- coding: utf-8 -*-
"""
Vocoder: mel log mà Matcha sinh ra (output["mel"], đã denormalize) -> sóng âm 22 050 Hz.

  bigvgan : nvidia/bigvgan_v2_22khz_80band_fmax8k_256x — 112M tham số, license MIT.
            Cấu hình mel TRÙNG KHỚP Matcha (đã so config.json và meldataset.py với matcha/utils/audio.py, 2026-09-14):
            22 050 Hz, 80 dải, n_fft 1024, hop 256, win 1024, 0-8000 Hz, mel slaney của librosa, pad reflect (n_fft-hop)/2,
            center=False, sqrt(|X|^2 + 1e-9), log(clamp(., 1e-5)) -> đưa thẳng mel Matcha vào, không train lại gì.
            Code: git clone https://github.com/NVIDIA/BigVGAN.git third_party/BigVGAN && git -C third_party/BigVGAN checkout 7d2b454
  hifigan : hifigan_univ_v1 + denoiser như Matcha gốc (~14M tham số, train trên tiếng Anh).
  hifigan_ft : HiFi-GAN tinh chỉnh cho 5 giọng dự án (tools_vi/train_hifigan.py, file g_<bước>), cùng kiến trúc và
            denoiser; truyền đường dẫn qua hifigan_ft=... (app.py --hifigan-ft).
"""
import sys
from pathlib import Path

import numpy as np
import torch

BIGVGAN_REPO = "nvidia/bigvgan_v2_22khz_80band_fmax8k_256x"
BIGVGAN_COMMIT = "7d2b454"
LABELS = {"bigvgan": "BigVGAN v2 (112M)", "hifigan": "HiFi-GAN universal (Matcha gốc)",
          "hifigan_ft": "HiFi-GAN tinh chỉnh (5 giọng dự án)"}


def load(name, device, bigvgan_dir="third_party/BigVGAN", hifigan_ft=None):
    """Trả về hàm: mel tensor [1, 80, T] -> np.float32 [N] trong [-1, 1]."""
    if name in ("hifigan", "hifigan_ft"):
        from matcha.cli import VOCODER_URLS, load_hifigan, load_vocoder, to_waveform
        from matcha.hifigan.denoiser import Denoiser
        from matcha.utils.utils import assert_model_downloaded, get_user_data_dir

        if name == "hifigan":
            path = get_user_data_dir() / "hifigan_univ_v1"
            assert_model_downloaded(path, VOCODER_URLS["hifigan_univ_v1"])
            vocoder, denoiser = load_vocoder("hifigan_univ_v1", path, device)
        else:
            if not hifigan_ft or not Path(hifigan_ft).is_file():
                raise FileNotFoundError(f"hifigan_ft: không thấy file bộ sinh {hifigan_ft!r} (g_<bước> của train_hifigan.py)")
            vocoder = load_hifigan(hifigan_ft, device)
            denoiser = Denoiser(vocoder, mode="zeros")

        def run_hifigan(mel, khu_re=0.00025):
            """khu_re: hệ số denoiser của Matcha (trừ phổ "thiên lệch" của HiFi-GAN); 0,00025 = mặc định Matcha."""
            with torch.inference_mode():
                return to_waveform(mel, vocoder, denoiser, denoiser_strength=float(khu_re)).numpy().astype(np.float32)
        return run_hifigan

    if name == "bigvgan":
        root = Path(bigvgan_dir).resolve()
        if not (root / "bigvgan.py").is_file():
            raise FileNotFoundError(
                f"không thấy {root / 'bigvgan.py'}. Cài: git clone https://github.com/NVIDIA/BigVGAN.git {bigvgan_dir} "
                f"&& git -C {bigvgan_dir} checkout {BIGVGAN_COMMIT}")
        sys.path.insert(0, str(root))   # code BigVGAN import dạng phẳng: activations, utils, env, alias_free_activation
        import bigvgan

        model = bigvgan.BigVGAN.from_pretrained(BIGVGAN_REPO, use_cuda_kernel=False)
        model.remove_weight_norm()
        model = model.eval().to(device)

        def run_bigvgan(mel, khu_re=None):    # khu_re: chỉ HiFi-GAN có denoiser, BigVGAN bỏ qua
            with torch.inference_mode():
                return model(mel.to(device)).clamp(-1, 1).squeeze().float().cpu().numpy()
        return run_bigvgan

    raise ValueError(f"vocoder không hỗ trợ: {name} (chọn: {', '.join(LABELS)})")

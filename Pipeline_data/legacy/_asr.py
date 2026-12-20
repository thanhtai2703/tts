"""
Phần dùng chung của p3_transcribe.py và p4_filter.py: đọc audio và tạo pipeline ASR.

Audio được đọc bằng soundfile và đổi về 16 kHz bằng scipy rồi đưa thẳng mảng numpy cho pipeline,
thay vì đưa đường dẫn file. Đưa đường dẫn thì transformers phải gọi ffmpeg cho từng file, còn đưa
mảng ở tần số khác 16 kHz thì nó cần torchaudio/torchcodec — cả hai đều hay vỡ khi Colab nâng phiên bản.
"""

import gc
from math import gcd

import numpy as np
import soundfile as sf

SR_ASR = 16000


def pth(p: str) -> str:
    """Manifest cũ lưu đường dẫn kiểu Windows; trên Linux/Colab phải đổi dấu."""
    return p.replace("\\", "/")


def resample(x: np.ndarray, sr: int, sr_moi: int = SR_ASR, khuc_s: float = 60.0) -> np.ndarray:
    """Đổi tần số lấy mẫu theo từng khúc, giữ float32.

    Chia khúc để file dài vài giờ không phải chuyển cả mảng sang float64 (resample_poly làm vậy).
    Mỗi khúc dài bội số của `down` mẫu nên độ dài đầu ra khớp đúng với xử lý cả mảng một lần.
    Mép khúc có sai lệch rất nhỏ của bộ lọc, không ảnh hưởng VAD hay ASR.
    """
    if sr == sr_moi:
        return x.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    g = gcd(sr, sr_moi)
    up, down = sr_moi // g, sr // g
    n = max(down, int(khuc_s * sr) // down * down)
    phan = [resample_poly(x[i : i + n], up, down).astype(np.float32) for i in range(0, len(x), n)]
    return np.concatenate(phan) if phan else np.zeros(0, dtype=np.float32)


def doc_16k(path: str) -> np.ndarray:
    x, sr = sf.read(pth(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample(x, sr)


def tao_asr(model_name: str):
    """Pipeline ASR trên GPU nếu có (fp16), không thì CPU (fp32)."""
    import os

    import torch
    import transformers
    from packaging.version import Version
    from transformers import pipeline as hf_pipeline

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    print(
        f"[ASR] tải {model_name} (device={'cuda' if cuda else 'cpu'}, {dtype}, "
        f"transformers {transformers.__version__})"
    )
    # transformers 4.56 đổi torch_dtype -> dtype; bản cũ hơn không nhận dtype.
    # Xét phiên bản thay vì thử-bắt-lỗi: thử sai thì mô hình đã nạp lên GPU một lần rồi mới báo lỗi.
    ten = "dtype" if Version(transformers.__version__) >= Version("4.56.0.dev0") else "torch_dtype"
    p = hf_pipeline(
        task="automatic-speech-recognition",
        model=model_name,
        token=os.getenv("HF_TOKEN") or None,
        device=0 if cuda else -1,
        **{ten: dtype},
    )
    m = p.model
    vram = f", VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB" if cuda else ""
    print(
        f"[ASR] đã nạp: {m.dtype}, attention {getattr(m.config, '_attn_implementation', '?')}{vram}"
    )
    if m.dtype != dtype:
        print(
            f"[CẢNH BÁO] mô hình đang ở {m.dtype}, không phải {dtype} như yêu cầu -> tốn gấp đôi VRAM"
        )
    return p


def giai_phong_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LoThichNghi:
    """Gọi pipeline ASR theo lô; hết VRAM thì dọn bộ nhớ, chia đôi lô và giữ cỡ lô nhỏ hơn cho các lô sau.

    Phải dọn bộ nhớ SAU khi ra khỏi khối except: trong khối except, traceback còn tham chiếu tới tensor
    của lô vừa hỏng nên empty_cache() không trả lại được gì. Bản trước chạy lại từng đoạn ngay trong
    khối except, nên đoạn 20 MB cũng báo hết VRAM vì 14 GB của lô hỏng vẫn còn bị giữ.
    """

    def __init__(self, asr, batch_size: int, **kw):
        self.asr, self.bs, self.kw = asr, max(1, batch_size), kw
        self.da_bao = False

    def __call__(self, xs: list) -> list:
        out, i = [], 0
        while i < len(xs):
            phan = xs[i : i + self.bs]
            res = self._thu(phan)
            if res is None:
                if self.bs == 1:
                    raise RuntimeError("hết VRAM ngay cả khi chạy từng đoạn một")
                self.bs = max(1, self.bs // 2)
                print(
                    f"  [CHÚ Ý] hết VRAM, giảm cỡ lô xuống {self.bs} cho phần còn lại", flush=True
                )
                continue
            out.extend(res)
            i += len(phan)
        return out

    def _thu(self, phan: list):
        import torch

        het_vram = False
        try:
            res = self.asr(phan, batch_size=len(phan), **self.kw)
        except torch.cuda.OutOfMemoryError:
            het_vram = True
        if het_vram:
            giai_phong_vram()
            return None
        if isinstance(res, dict):
            res = [res]
        if not self.da_bao and torch.cuda.is_available():
            self.da_bao = True
            print(
                f"  [ASR] lô {len(phan)} đoạn: VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.1f} GB "
                f"/ {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB",
                flush=True,
            )
        return [r.get("text") for r in res]

import numpy as np
import torch

# Bản sửa từ Matcha-TTS @ bd4d90d: import extension Cython có điều kiện.
# MAS chỉ dùng lúc TRAIN; máy chỉ chạy demo (vd. Windows không có trình biên dịch C) không build được core,
# nhưng vẫn cần import matcha.models.matcha_tts. Lúc train mà thiếu core thì báo lỗi rõ ở lần gọi đầu.
try:
    from matcha.utils.monotonic_align.core import maximum_path_c
except ImportError:  # pragma: no cover
    maximum_path_c = None


def maximum_path(value, mask):
    """Cython optimised version.
    value: [b, t_x, t_y]
    mask: [b, t_x, t_y]
    """
    if maximum_path_c is None:
        raise ImportError("monotonic_align.core chưa được build (pip install -e .) — cần cho train, không cần cho suy luận")
    value = value * mask
    device = value.device
    dtype = value.dtype
    value = value.data.cpu().numpy().astype(np.float32)
    path = np.zeros_like(value).astype(np.int32)
    mask = mask.data.cpu().numpy()

    t_x_max = mask.sum(1)[:, 0].astype(np.int32)
    t_y_max = mask.sum(2)[:, 0].astype(np.int32)
    maximum_path_c(path, value, t_x_max, t_y_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)

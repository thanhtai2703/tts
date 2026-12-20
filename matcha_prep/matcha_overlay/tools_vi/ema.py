# -*- coding: utf-8 -*-
"""
Callback Lightning: giữ trung bình trượt mũ (EMA) của trọng số khi train (H3, docs/KE_HOACH_KHOA_LUAN.md mục 3.8).

    bong <- decay * bong + (1 - decay) * trọng số      sau mỗi bước optimizer

Lần train mô hình nền trước dùng tốc độ học cố định, không có EMA, nên các mốc dao động (Z1-3b). Bản EMA mượt hơn, dùng để
đo và sinh. Khai báo trong experiment:
    callbacks:
      ema:
        _target_: tools_vi.ema.EMA
        decay: 0.9999          # cửa sổ hiệu dụng khoảng 1 / (1 - decay) = 10 000 bước
Bản EMA nằm trong checkpoint (checkpoint["callbacks"]["EMA"]), resume thì khôi phục. Xuất checkpoint dùng trọng số EMA:
    python3 tools_vi/xuat_ema.py logs/pho_nen_h1/checkpoints/pho_nen_h1_step=099999.ckpt
Bắt đầu từ trọng số SAU bước train đầu tiên (đã qua InitWeights, vì on_fit_start của mọi callback chạy trước). Chỉ các
tensor cần gradient; mô hình đóng băng một phần (do_dai.chi_train) thì phần đóng băng giữ nguyên, không cần EMA.
"""
import torch
from lightning.pytorch.callbacks import Callback


class EMA(Callback):
    def __init__(self, decay: float = 0.9999):
        super().__init__()
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"[EMA] decay = {decay} phải trong (0, 1)")
        self.decay = float(decay)
        self.bong = None            # tên tham số -> tensor EMA
        self.so_buoc = 0            # số lần đã cập nhật
        self._buoc_cuoi = None      # global_step lần cập nhật cuối: chỉ cập nhật khi optimizer thật sự bước

    @property
    def state_key(self) -> str:
        return "EMA"

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self._buoc_cuoi:     # cộng dồn gradient: batch chưa làm optimizer bước
            return
        self._buoc_cuoi = trainer.global_step
        ts = {k: p for k, p in pl_module.named_parameters() if p.requires_grad}
        if self.bong is None:
            self.bong = {k: p.detach().clone() for k, p in ts.items()}
            return
        if set(self.bong) != set(ts):
            raise RuntimeError(f"[EMA] tham số đổi giữa chừng: thiếu {sorted(set(ts) - set(self.bong))[:3]}, thừa "
                               f"{sorted(set(self.bong) - set(ts))[:3]}")
        for k, p in ts.items():
            b = self.bong[k]
            if b.device != p.device or b.dtype != p.dtype:      # vừa khôi phục từ checkpoint (CPU)
                b = self.bong[k] = b.to(device=p.device, dtype=p.dtype)
            b.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        self.so_buoc += 1

    def state_dict(self):
        return {"decay": self.decay, "so_buoc": self.so_buoc,
                "bong": None if self.bong is None else {k: v.detach().cpu().clone() for k, v in self.bong.items()}}

    def load_state_dict(self, state_dict):
        self.decay = float(state_dict["decay"])
        self.so_buoc = int(state_dict["so_buoc"])
        self.bong = state_dict["bong"]

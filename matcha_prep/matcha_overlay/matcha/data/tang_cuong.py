# -*- coding: utf-8 -*-
"""
Overlay dự án, H3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): tăng cường CHỈ trên audio mẫu khi train H1, để mô hình không chép
đặc điểm phòng thu của audio mẫu và chịu được audio thu ở nhà. Câu đích (phần tính loss) giữ sạch: datamodule chỉ dùng bản
tăng cường cho vùng mel cho sẵn (y_tt), còn y vẫn là mel sạch.

Ba phép, mỗi phép có xác suất riêng, áp trên sóng âm trước khi tính mel:
  - tiếng vang: chập với một đáp ứng xung phòng mô phỏng (RIRS_NOISES/simulated_rirs, Ko và cộng sự 2017);
  - nhiễu: cộng một đoạn nhiễu (MUSAN, phần noise; Snyder và cộng sự 2015) ở SNR ngẫu nhiên trong khoảng snr (dB);
  - lọc tần số: thông cao 80–300 Hz và/hoặc thông thấp 3,5–7,5 kHz, giả micro rẻ.
Sau đó đưa độ to (RMS) về như audio gốc và chặn đỉnh 0,99, để thống kê mel không lệch vì tăng cường.

Nguồn nên chuyển trước về đúng tần số lấy mẫu, mono, bằng tools_vi/chuan_bi_tang_cuong.py; file khác tần số thì đổi ngay khi
đọc (đúng nhưng chậm hơn). Lấy ngẫu nhiên bằng module random như datamodule (mỗi worker được PyTorch seed riêng), không
đụng RNG của torch.
"""
import math
import random
from pathlib import Path

import torch
import torchaudio as ta
import torchaudio.functional as taf

KHOA_HOP_LE = ("bat", "thu_muc_nhieu", "thu_muc_vang", "p", "snr", "p_vang", "p_loc")


def _rms(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x.double() ** 2)))


class TangCuong:
    def __init__(self, sample_rate, thu_muc_nhieu=None, thu_muc_vang=None, p=0.5, snr=(10.0, 30.0), p_vang=0.5,
                 p_loc=0.3):
        """sample_rate: tần số của audio train. p: xác suất một audio mẫu được tăng cường (không thì __call__ trả None).
        Khi đã tăng cường: tiếng vang với xác suất p_vang (nếu có thư mục), nhiễu luôn (nếu có thư mục), lọc với p_loc."""
        self.sr = int(sample_rate)
        self.p, self.p_vang, self.p_loc = float(p), float(p_vang), float(p_loc)
        self.snr = tuple(float(v) for v in snr)
        for ten, v in (("p", self.p), ("p_vang", self.p_vang), ("p_loc", self.p_loc)):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"data.tang_cuong.{ten} = {v} phải trong [0, 1]")
        if len(self.snr) != 2 or self.snr[0] > self.snr[1]:
            raise ValueError(f"data.tang_cuong.snr {snr}: cần [thấp, cao] (dB)")
        self.nhieu = self._liet_ke(thu_muc_nhieu, "thu_muc_nhieu")
        self.vang = self._liet_ke(thu_muc_vang, "thu_muc_vang")
        if not self.nhieu and not self.vang and self.p_loc <= 0:
            raise ValueError("data.tang_cuong bật nhưng không có nhiễu, tiếng vang hay lọc tần số")
        self._thong_tin = {}          # đường dẫn -> (số mẫu, tần số): đọc một lần mỗi file

    @staticmethod
    def _liet_ke(thu_muc, ten):
        if not thu_muc:
            return []
        p = Path(thu_muc).expanduser()
        ds = sorted(p.rglob("*.wav")) if p.is_dir() else []
        if not ds:
            raise FileNotFoundError(f"data.tang_cuong.{ten}: không thấy file .wav trong {p} (chạy tools_vi/chuan_bi_tang_cuong.py)")
        return ds

    @classmethod
    def tu(cls, cfg, sample_rate):
        """Từ khối data.tang_cuong (dict/DictConfig); None hoặc bat: false -> None."""
        if cfg is None:
            return None
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - set(KHOA_HOP_LE))
        if la:
            raise ValueError(f"data.tang_cuong: khóa không biết {la}")
        if not d.pop("bat", False):
            return None
        if "snr" in d:
            d["snr"] = tuple(float(v) for v in d["snr"])
        return cls(sample_rate, **d)

    def _doc(self, path, so_mau=None):
        """Đọc mono ở self.sr. so_mau: chỉ đọc một đoạn ngẫu nhiên đủ so_mau mẫu (sau khi đổi tần số), lặp nếu file ngắn."""
        if path not in self._thong_tin:
            info = ta.info(str(path))
            self._thong_tin[path] = (int(info.num_frames), int(info.sample_rate))
        n_file, sr = self._thong_tin[path]
        if so_mau is None:
            a, sr = ta.load(str(path))
        else:
            can = int(math.ceil(so_mau * sr / self.sr)) + 16
            bd = random.randrange(max(1, n_file - can + 1)) if n_file > can else 0
            a, sr = ta.load(str(path), frame_offset=bd, num_frames=min(can, n_file))
        a = a.mean(0, keepdim=True)
        if sr != self.sr:
            a = taf.resample(a, sr, self.sr)
        if so_mau is not None:
            if a.shape[-1] < so_mau:
                a = a.repeat(1, int(math.ceil(so_mau / max(1, a.shape[-1]))))
            a = a[:, :so_mau]
        return a

    def _them_vang(self, x):
        rir = self._doc(random.choice(self.vang))
        rir = rir / rir.norm().clamp_min(1e-8)
        dinh = int(rir.abs().argmax())                      # giữ đúng thời điểm của âm trực tiếp
        y = taf.fftconvolve(x, rir.to(x.dtype))
        return y[:, dinh: dinh + x.shape[-1]]

    def _them_nhieu(self, x):
        n = self._doc(random.choice(self.nhieu), x.shape[-1]).to(x.dtype)
        p_n = float(torch.mean(n.double() ** 2))
        p_s = float(torch.mean(x.double() ** 2))
        if p_n <= 0 or p_s <= 0:
            return x
        snr = random.uniform(*self.snr)
        return x + n * math.sqrt(p_s / (p_n * 10.0 ** (snr / 10.0)))

    def _loc(self, x):
        cao, thap = random.random() < 0.5, random.random() < 0.7
        if not cao and not thap:
            thap = True
        if cao:
            x = taf.highpass_biquad(x, self.sr, random.uniform(80.0, 300.0))
        if thap:
            x = taf.lowpass_biquad(x, self.sr, random.uniform(3500.0, 7500.0))
        return x

    def __call__(self, audio: torch.Tensor):
        """audio [1, N] float (sóng âm sạch). Trả bản tăng cường cùng kích thước, hoặc None khi lần này không tăng cường."""
        if random.random() >= self.p:
            return None
        x = audio.float()
        rms0 = _rms(x)
        if self.vang and random.random() < self.p_vang:
            x = self._them_vang(x)
        if self.nhieu:
            x = self._them_nhieu(x)
        if self.p_loc > 0 and random.random() < self.p_loc:
            x = self._loc(x)
        r = _rms(x)
        if r > 0 and rms0 > 0:
            x = x * (rms0 / r)
        dinh = float(x.abs().max())
        if dinh > 0.99:
            x = x * (0.99 / dinh)
        return x.to(audio.dtype)

# Overlay dự án (matcha_prep/CODE_MO_HINH_LAI.md bước 13): sửa đổi C, bộ độ dài flow matching (docs/KE_HOACH_KHOA_LUAN.md
# mục 3.2). Bộ tất định của Matcha học MSE trên log độ dài nên dự đoán gần trung vị: nếu sai số log có độ lệch chuẩn σ
# thì độ dài trung bình bị nhân exp(-σ²/2), câu sinh ngắn đi. Ở đây OT-CFM (như decoder) trên log độ dài từng ký hiệu:
# train học cả phân bố, khi sinh lấy mẫu bằng Euler. Chỉ được dùng khi model.do_dai.kieu = flow (TextEncoder nhập file này).
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from matcha.models.components.decoder import SinusoidalPosEmb
from matcha.models.components.flow_matching import BASECFM
from matcha.models.components.text_encoder import LayerNorm


class DurationEstimator(torch.nn.Module):
    """Trường vận tốc của bộ độ dài flow, cỡ DurationPredictor của Matcha: 2 lớp conv (kernel_size), ReLU, LayerNorm,
    dropout, rồi chiếu về 1 kênh. Đầu vào [z_t ; h] (1 + in_channels kênh); bước thời gian t qua embedding sin và MLP,
    cộng vào đặc trưng ẩn sau mỗi lớp conv. Lớp chiếu cuối khởi tạo 0: lúc đầu vận tốc = 0, mẫu chỉ là nhiễu ban đầu
    (log độ dài quanh 0, tức quanh 1 khung), không nổ độ dài khi sinh thử mô hình chưa train."""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, t_kenh=64):
        super().__init__()
        self.time_embeddings = SinusoidalPosEmb(t_kenh)
        self.time_mlp = torch.nn.Sequential(
            torch.nn.Linear(t_kenh, filter_channels), torch.nn.SiLU(), torch.nn.Linear(filter_channels, filter_channels)
        )
        self.conv_1 = torch.nn.Conv1d(in_channels + 1, filter_channels, kernel_size, padding=kernel_size // 2)
        self.t_1 = torch.nn.Linear(filter_channels, filter_channels)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = torch.nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.t_2 = torch.nn.Linear(filter_channels, filter_channels)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = torch.nn.Conv1d(filter_channels, 1, 1)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)
        self.drop = torch.nn.Dropout(p_dropout)

    def forward(self, x, mask, mu, t, spks=None, cond=None, giong=None):
        """x: z_t [B, 1, T_x]; mask: x_mask [B, 1, T_x]; mu: h = đầu ra encoder đã tách gradient [B, in_channels, T_x];
        t: [B] hoặc số. spks, cond, giong chỉ để khớp giao diện estimator của BASECFM: giọng đã nằm sẵn trong h."""
        if spks is not None or cond is not None or giong is not None:
            raise ValueError("bộ độ dài flow không nhận spks / cond / giong: thông tin giọng đã nằm trong h")
        te = F.silu(self.time_mlp(self.time_embeddings(t)))  # [B | 1, filter_channels]
        h = self.conv_1(torch.cat([x, mu], dim=1) * mask)
        h = self.drop(self.norm_1(torch.relu(h + self.t_1(te).unsqueeze(-1))))
        h = self.conv_2(h * mask)
        h = self.drop(self.norm_2(torch.relu(h + self.t_2(te).unsqueeze(-1))))
        return self.proj(h * mask) * mask


class FlowDurationPredictor(BASECFM):
    """Sửa đổi C: OT-CFM với n_feats = 1 trên log độ dài. Đích như bộ tất định: logw_ = log(1e-8 + độ dài MAS), nên chỉ
    khác ở chỗ học phân bố thay vì một giá trị. Train: BASECFM.compute_loss(x1=logw_, mask=x_mask, mu=h,
    loss_mask=x_mask), loss chỉ trên các ký hiệu thật. Sinh: sample() (BASECFM.forward rút nhiễu theo kích thước mu, mà
    h có in_channels kênh, nên không dùng)."""

    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, sigma_min=1e-4):
        super().__init__(n_feats=1, cfm_params=SimpleNamespace(solver="euler", sigma_min=sigma_min))
        self.estimator = DurationEstimator(in_channels, filter_channels, kernel_size, p_dropout)

    def forward(self, *args, **kwargs):  # pylint: disable=unused-argument
        raise NotImplementedError("FlowDurationPredictor: dùng sample() khi sinh, compute_loss() khi train")

    @torch.no_grad()
    def sample(self, h, x_mask, so_buoc, temperature):
        """h [B, in_channels, T_x], x_mask [B, 1, T_x] -> log độ dài [B, 1, T_x] (0 ở phần đệm): Euler so_buoc bước từ
        nhiễu N(0, temperature²). Mỗi lần gọi rút nhiễu mới, nên mỗi lần sinh một nhịp hơi khác (temperature 0: tất định)."""
        z = torch.randn(h.shape[0], 1, h.shape[-1], device=h.device, dtype=h.dtype) * temperature
        t_span = torch.linspace(0, 1, int(so_buoc) + 1, device=h.device)
        return self.solve_euler(z, t_span=t_span, mu=h, mask=x_mask, spks=None, cond=None) * x_mask

from abc import ABC

import torch
import torch.nn.functional as F

from matcha.models.components.decoder import Decoder
from matcha.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class BASECFM(torch.nn.Module, ABC):
    def __init__(
        self,
        n_feats,
        cfm_params,
        n_spks=1,
        spk_emb_dim=128,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.n_spks = n_spks
        self.spk_emb_dim = spk_emb_dim
        self.solver = cfm_params.solver
        if hasattr(cfm_params, "sigma_min"):
            self.sigma_min = cfm_params.sigma_min
        else:
            self.sigma_min = 1e-4

        self.estimator = None

    @torch.inference_mode()
    def forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, cfg_w=1.0, mu_khong=None,
                spks_khong=None, giong=None, giong_khong=None):
        """Forward diffusion

        Args:
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            n_timesteps (int): number of diffusion steps
            temperature (float, optional): temperature for scaling noise. Defaults to 1.0.
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes
            cfg_w, mu_khong, spks_khong: overlay dự án, classifier-free guidance khi sinh (sửa đổi B,
                docs/KE_HOACH_KHOA_LUAN.md mục 3.2). Mỗi bước ODE: v = v_khong + cfg_w * (v_co - v_khong), với v_khong là
                dự đoán của estimator trên đầu vào nhánh không điều kiện mu_khong [batch_size, n_feats, mel_timesteps],
                spks_khong [batch_size, spk_emb_dim] (MatchaTTS.nhanh_khong_dieu_kien). cfg_w = 1 (mặc định): không gọi
                nhánh không điều kiện, kết quả y hệt mã gốc từng bit.
            giong, giong_khong: overlay dự án, sửa đổi A: vector giọng [batch_size, giong_kenh] của nhánh có điều kiện
                và của nhánh không điều kiện (MatchaTTS.vector_giong, nhanh_khong_dieu_kien). None khi tắt cờ.

        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        z = torch.randn_like(mu) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond, cfg_w=cfg_w,
                                mu_khong=mu_khong, spks_khong=spks_khong, giong=giong, giong_khong=giong_khong)

    def solve_euler(self, x, t_span, mu, mask, spks, cond, cfg_w=1.0, mu_khong=None, spks_khong=None, giong=None,
                    giong_khong=None):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): random noise
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes
            cfg_w, mu_khong, spks_khong: overlay dự án, CFG (xem forward)
            giong, giong_khong: overlay dự án, sửa đổi A (xem forward)
        """
        co_cfg = cfg_w != 1.0
        if co_cfg and (mu_khong is None or mu_khong.shape != mu.shape):
            raise ValueError(f"cfg_w = {cfg_w} cần mu_khong cùng kích thước với mu {tuple(mu.shape)}, có "
                             f"{None if mu_khong is None else tuple(mu_khong.shape)}")
        if co_cfg and (giong is None) != (giong_khong is None):
            raise ValueError("CFG với sửa đổi A cần vector giọng của cả hai nhánh (giong và giong_khong)")
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        # I am storing this because I can later plot it by putting a debugger here and saving it to a file
        # Or in future might add like a return_all_steps flag
        sol = []

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(x, mask, mu, t, spks, cond, giong=giong)
            if co_cfg:  # overlay dự án: CFG, gọi estimator lần hai trên nhánh không điều kiện (cùng x, t, mask)
                dphi_khong = self.estimator(x, mask, mu_khong, t, spks_khong, cond, giong=giong_khong)
                dphi_dt = dphi_khong + cfg_w * (dphi_dt - dphi_khong)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return sol[-1]

    def compute_loss(self, x1, mask, mu, spks=None, cond=None, loss_mask=None, giong=None):
        """Computes diffusion loss

        Args:
            x1 (torch.Tensor): Target
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): target mask
                shape: (batch_size, 1, mel_timesteps)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            spks (torch.Tensor, optional): speaker embedding. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            loss_mask (torch.Tensor, optional): overlay dự án (CODE_MO_HINH_LAI.md mục 3 ý 4). Mask chỉ cho phần tính
                loss, khác `mask` của đầu vào estimator: estimator vẫn thấy cả câu, loss bỏ đoạn đã làm audio mẫu.
                None = như mã gốc (một `mask` cho cả hai). Có loss_mask thì cả dự đoán lẫn đích đều nhân mask, nên khung
                đệm cũng không cộng hằng số vào loss như ở mã gốc (gradient không đổi, chỉ giá trị loss).
                shape: (batch_size, 1, mel_timesteps)
            giong (torch.Tensor, optional): overlay dự án, sửa đổi A: vector giọng (MatchaTTS.vector_giong), None khi
                tắt cờ. shape: (batch_size, giong_kenh)

        Returns:
            loss: conditional flow matching loss
            y: conditional flow
                shape: (batch_size, n_feats, mel_timesteps)
        """
        b, _, t = mu.shape

        # random timestep
        t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
        # sample noise p(x_0)
        z = torch.randn_like(x1)

        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z

        if loss_mask is None:
            loss = F.mse_loss(self.estimator(y, mask, mu, t.squeeze(), spks, giong=giong), u, reduction="sum") / (
                torch.sum(mask) * u.shape[1]
            )
        else:
            loss = F.mse_loss(self.estimator(y, mask, mu, t.squeeze(), spks, giong=giong) * loss_mask, u * loss_mask,
                              reduction="sum") / (torch.sum(loss_mask) * u.shape[1])
        return loss, y


class CFM(BASECFM):
    def __init__(self, in_channels, out_channel, cfm_params, decoder_params, n_spks=1, spk_emb_dim=64, giong_kenh=None,
                 giong_an=256):
        """giong_kenh, giong_an: overlay dự án, sửa đổi A (Decoder); giong_kenh=None = tắt, như mã gốc."""
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
        )

        in_channels = in_channels + (spk_emb_dim if n_spks > 1 else 0)
        # Just change the architecture of the estimator here
        self.estimator = Decoder(in_channels=in_channels, out_channels=out_channel, giong_kenh=giong_kenh,
                                 giong_an=giong_an, **decoder_params)

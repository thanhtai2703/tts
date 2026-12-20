import math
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
                spks_khong=None, giong=None, giong_khong=None, cfg_khoang=None, cond_khong=None, thay_dau=None,
                sway=0.0):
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
            cfg_khoang: overlay dự án (zero-shot mức 1, mục 3.7 "Z2"): (từ, đến), chỉ áp CFG ở các bước Euler có thời
                điểm bắt đầu t trong [từ, đến), t = 0 là nhiễu, t = 1 là mel; các bước khác chỉ dùng nhánh có điều kiện.
                None (mặc định): áp CFG ở mọi bước như cũ.
            cond: overlay dự án, H1 (mục 3.8): mel cho sẵn của nhánh có điều kiện (Decoder.forward); cond_khong: của nhánh
                không điều kiện khi CFG (None = không có mel cho sẵn, tức bỏ cả audio mẫu đặt trước).
            thay_dau: overlay dự án, H1 (mục 3.8.4 "G1 lần 2"): mel thật [batch_size, n_feats, K] của K khung đầu (vùng mel
                cho sẵn). Trước mỗi lần gọi estimator ở thời điểm t, K khung đầu của x được đặt lại thành
                (1 - (1 - sigma_min) t) z + t * thay_dau, với z là nhiễu ban đầu: đúng dạng x_t vùng đó có lúc train (loss
                không tính ở vùng đó nên vận tốc mô hình đoán ở đó không được học; để tự trôi thì decoder thấy một đầu vào
                lúc train chưa gặp). None (mặc định): như cũ.
            sway: overlay dự án (mục 3.8.4 "Bước Z3", Z3-0): hệ số s của sway sampling (F5-TTS, arXiv 2410.06885): lưới
                thời gian t' = t + s (cos(pi t / 2) - 1 + t), s trong [-1, 2 / (pi - 2)]; s < 0 dồn bước vào đầu (gần
                nhiễu). 0 (mặc định): lưới đều như mã gốc, kết quả y hệt từng bit.

        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        z = torch.randn_like(mu) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        if sway:
            if not -1.0 <= float(sway) <= 2.0 / (math.pi - 2.0):
                raise ValueError(f"sway {sway}: cần trong [-1, {2.0 / (math.pi - 2.0):.4f}] (lưới đơn điệu)")
            t_span = t_span + float(sway) * (torch.cos(math.pi / 2 * t_span) - 1 + t_span)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond, cfg_w=cfg_w,
                                mu_khong=mu_khong, spks_khong=spks_khong, giong=giong, giong_khong=giong_khong,
                                cfg_khoang=cfg_khoang, cond_khong=cond_khong, thay_dau=thay_dau)

    def solve_euler(self, x, t_span, mu, mask, spks, cond, cfg_w=1.0, mu_khong=None, spks_khong=None, giong=None,
                    giong_khong=None, cfg_khoang=None, cond_khong=None, thay_dau=None):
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
            cfg_khoang: overlay dự án, CFG chỉ ở một khoảng t (xem forward)
            cond_khong: overlay dự án, H1: mel cho sẵn của nhánh không điều kiện (xem forward)
            thay_dau: overlay dự án, H1: đặt lại vùng mel cho sẵn của x trước mỗi bước (xem forward); x lúc gọi là nhiễu
                ban đầu z.
        """
        if thay_dau is not None:
            if thay_dau.dim() != 3 or thay_dau.shape[0] != x.shape[0] or thay_dau.shape[1] != x.shape[1] \
                    or not 0 < thay_dau.shape[-1] <= x.shape[-1]:
                raise ValueError(f"thay_dau {tuple(thay_dau.shape)}: cần [{x.shape[0]}, {x.shape[1]}, K] với 0 < K <= "
                                 f"{x.shape[-1]}")
            k_dau, z_dau = thay_dau.shape[-1], x[:, :, : thay_dau.shape[-1]]
            thay_dau = thay_dau.to(dtype=x.dtype, device=x.device)
        co_cfg = cfg_w != 1.0
        if co_cfg and (mu_khong is None or mu_khong.shape != mu.shape):
            raise ValueError(f"cfg_w = {cfg_w} cần mu_khong cùng kích thước với mu {tuple(mu.shape)}, có "
                             f"{None if mu_khong is None else tuple(mu_khong.shape)}")
        if co_cfg and (giong is None) != (giong_khong is None):
            raise ValueError("CFG với sửa đổi A cần vector giọng của cả hai nhánh (giong và giong_khong)")
        t_tu, t_den = 0.0, 2.0                      # mặc định: mọi bước (t < 1 < 2)
        if cfg_khoang is not None:
            if not co_cfg:
                raise ValueError("cfg_khoang chỉ dùng khi cfg_w khác 1")
            t_tu, t_den = (float(v) for v in cfg_khoang)
            if not 0.0 <= t_tu < t_den <= 1.0:
                raise ValueError(f"cfg_khoang {tuple(cfg_khoang)}: cần 0 <= từ < đến <= 1")
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        # I am storing this because I can later plot it by putting a debugger here and saving it to a file
        # Or in future might add like a return_all_steps flag
        sol = []

        for step in range(1, len(t_span)):
            if thay_dau is not None:  # overlay dự án, H1: vùng mel cho sẵn của x_t đúng như lúc train (xem forward)
                x = torch.cat([(1 - (1 - self.sigma_min) * t) * z_dau + t * thay_dau, x[:, :, k_dau:]], dim=2)
            dphi_dt = self.estimator(x, mask, mu, t, spks, cond, giong=giong)
            # overlay dự án: CFG, gọi estimator lần hai trên nhánh không điều kiện (cùng x, t, mask); cfg_khoang: chỉ các
            # bước có t bắt đầu trong [từ, đến) (dung sai 1e-6 cho t cộng dồn từ linspace)
            if co_cfg and t_tu - 1e-6 <= float(t) < t_den - 1e-6:
                dphi_khong = self.estimator(x, mask, mu_khong, t, spks_khong, cond_khong, giong=giong_khong)
                dphi_dt = dphi_khong + cfg_w * (dphi_dt - dphi_khong)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return sol[-1]

    def compute_loss(self, x1, mask, mu, spks=None, cond=None, loss_mask=None, giong=None, gom=False):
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
            cond (torch.Tensor, optional): overlay dự án, H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): mel cho sẵn đưa vào
                estimator (mã gốc nhận tham số này nhưng không dùng). Vùng cho sẵn phải bị loại khỏi loss_mask (MatchaTTS
                làm việc đó). None = như mã gốc. shape: (batch_size, n_feats, mel_timesteps)
            gom (bool): overlay dự án, bước Z3 (mục 3.8.4, loss căn chỉnh giọng TLA-SA): bật Decoder.gom_giong cho lần gọi
                estimator này, lấy trung bình trên vùng tính loss (loss_mask, hoặc mask khi không có). False (mặc định):
                như cũ.

        Returns:
            loss: conditional flow matching loss
            y: conditional flow
                shape: (batch_size, n_feats, mel_timesteps)
            Khi gom: thêm dac_trung (danh sách [batch_size, C] theo nhóm khối transformer) và t [batch_size].
        """
        b, _, t = mu.shape

        # random timestep
        t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
        # sample noise p(x_0)
        z = torch.randn_like(x1)

        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z

        kw_gom = {}
        if gom:  # overlay dự án, bước Z3: thu đặc trưng giọng của decoder trong đúng lần gọi này
            self.estimator.gom_giong = True
            kw_gom = {"mask_gom": mask if loss_mask is None else loss_mask}
        try:
            v = self.estimator(y, mask, mu, t.squeeze(), spks, cond, giong=giong, **kw_gom)
        finally:
            if gom:
                self.estimator.gom_giong = False
        if loss_mask is None:
            loss = F.mse_loss(v, u, reduction="sum") / (torch.sum(mask) * u.shape[1])
        else:
            loss = F.mse_loss(v * loss_mask, u * loss_mask, reduction="sum") / (torch.sum(loss_mask) * u.shape[1])
        if gom:
            dac_trung, self.estimator.dac_trung_giong = self.estimator.dac_trung_giong, []
            return loss, y, dac_trung, t.reshape(b)
        return loss, y


class CFM(BASECFM):
    def __init__(self, in_channels, out_channel, cfm_params, decoder_params, n_spks=1, spk_emb_dim=64, giong_kenh=None,
                 giong_an=256, tien_to_kenh=0):
        """giong_kenh, giong_an: overlay dự án, sửa đổi A (Decoder); giong_kenh=None = tắt, như mã gốc.
        tien_to_kenh: overlay dự án, H1 (Decoder); 0 = tắt, như mã gốc."""
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
        )

        in_channels = in_channels + (spk_emb_dim if n_spks > 1 else 0)
        # Just change the architecture of the estimator here
        self.estimator = Decoder(in_channels=in_channels, out_channels=out_channel, giong_kenh=giong_kenh,
                                 giong_an=giong_an, tien_to_kenh=tien_to_kenh, **decoder_params)

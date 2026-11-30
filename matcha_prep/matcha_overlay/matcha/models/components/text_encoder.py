""" from https://github.com/jaywalnut310/glow-tts """

import math

import torch
import torch.nn as nn  # pylint: disable=consider-using-from-import
from einops import rearrange

import matcha.utils as utils  # pylint: disable=consider-using-from-import
from matcha.utils.model import sequence_mask

log = utils.get_pylogger(__name__)

SO_KENH_2B = 4  # overlay dự án, 2b: mức, dải, năng lượng, cờ có nhãn (MatchaTTS.dau_vao_2b)


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        n_dims = len(x.shape)
        mean = torch.mean(x, 1, keepdim=True)
        variance = torch.mean((x - mean) ** 2, 1, keepdim=True)

        x = (x - mean) * torch.rsqrt(variance + self.eps)

        shape = [1, -1] + [1] * (n_dims - 2)
        x = x * self.gamma.view(*shape) + self.beta.view(*shape)
        return x


class ConvReluNorm(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size, n_layers, p_dropout):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.p_dropout = p_dropout

        self.conv_layers = torch.nn.ModuleList()
        self.norm_layers = torch.nn.ModuleList()
        self.conv_layers.append(torch.nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2))
        self.norm_layers.append(LayerNorm(hidden_channels))
        self.relu_drop = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Dropout(p_dropout))
        for _ in range(n_layers - 1):
            self.conv_layers.append(
                torch.nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=kernel_size // 2)
            )
            self.norm_layers.append(LayerNorm(hidden_channels))
        self.proj = torch.nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask):
        x_org = x
        for i in range(self.n_layers):
            x = self.conv_layers[i](x * x_mask)
            x = self.norm_layers[i](x)
            x = self.relu_drop(x)
        x = x_org + self.proj(x)
        return x * x_mask


class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout):
        super().__init__()
        self.in_channels = in_channels
        self.filter_channels = filter_channels
        self.p_dropout = p_dropout

        self.drop = torch.nn.Dropout(p_dropout)
        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = torch.nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = torch.nn.Conv1d(filter_channels, 1, 1)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        x = self.proj(x * x_mask)
        return x * x_mask


class RotaryPositionalEmbeddings(nn.Module):
    """
    ## RoPE module

    Rotary encoding transforms pairs of features by rotating in the 2D plane.
    That is, it organizes the $d$ features as $\frac{d}{2}$ pairs.
    Each pair can be considered a coordinate in a 2D plane, and the encoding will rotate it
    by an angle depending on the position of the token.
    """

    def __init__(self, d: int, base: int = 10_000):
        r"""
        * `d` is the number of features $d$
        * `base` is the constant used for calculating $\Theta$
        """
        super().__init__()

        self.base = base
        self.d = int(d)
        self.cos_cached = None
        self.sin_cached = None

    def _build_cache(self, x: torch.Tensor):
        r"""
        Cache $\cos$ and $\sin$ values
        """
        # Return if cache is already built
        if self.cos_cached is not None and x.shape[0] <= self.cos_cached.shape[0]:
            return

        # Get sequence length
        seq_len = x.shape[0]

        # $\Theta = {\theta_i = 10000^{-\frac{2(i-1)}{d}}, i \in [1, 2, ..., \frac{d}{2}]}$
        theta = 1.0 / (self.base ** (torch.arange(0, self.d, 2).float() / self.d)).to(x.device)

        # Create position indexes `[0, 1, ..., seq_len - 1]`
        seq_idx = torch.arange(seq_len, device=x.device).float().to(x.device)

        # Calculate the product of position index and $\theta_i$
        idx_theta = torch.einsum("n,d->nd", seq_idx, theta)

        # Concatenate so that for row $m$ we have
        # $[m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}, m \theta_0, m \theta_1, ..., m \theta_{\frac{d}{2}}]$
        idx_theta2 = torch.cat([idx_theta, idx_theta], dim=1)

        # Cache them
        self.cos_cached = idx_theta2.cos()[:, None, None, :]
        self.sin_cached = idx_theta2.sin()[:, None, None, :]

    def _neg_half(self, x: torch.Tensor):
        # $\frac{d}{2}$
        d_2 = self.d // 2

        # Calculate $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        return torch.cat([-x[:, :, :, d_2:], x[:, :, :, :d_2]], dim=-1)

    def forward(self, x: torch.Tensor):
        """
        * `x` is the Tensor at the head of a key or a query with shape `[seq_len, batch_size, n_heads, d]`
        """
        # Cache $\cos$ and $\sin$ values
        x = rearrange(x, "b h t d -> t b h d")

        self._build_cache(x)

        # Split the features, we can choose to apply rotary embeddings only to a partial set of features.
        x_rope, x_pass = x[..., : self.d], x[..., self.d :]

        # Calculate
        # $[-x^{(\frac{d}{2} + 1)}, -x^{(\frac{d}{2} + 2)}, ..., -x^{(d)}, x^{(1)}, x^{(2)}, ..., x^{(\frac{d}{2})}]$
        neg_half_x = self._neg_half(x_rope)

        x_rope = (x_rope * self.cos_cached[: x.shape[0]]) + (neg_half_x * self.sin_cached[: x.shape[0]])

        return rearrange(torch.cat((x_rope, x_pass), dim=-1), "t b h d -> b h t d")


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels,
        out_channels,
        n_heads,
        heads_share=True,
        p_dropout=0.0,
        proximal_bias=False,
        proximal_init=False,
    ):
        super().__init__()
        assert channels % n_heads == 0

        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.heads_share = heads_share
        self.proximal_bias = proximal_bias
        self.p_dropout = p_dropout
        self.attn = None

        self.k_channels = channels // n_heads
        self.conv_q = torch.nn.Conv1d(channels, channels, 1)
        self.conv_k = torch.nn.Conv1d(channels, channels, 1)
        self.conv_v = torch.nn.Conv1d(channels, channels, 1)

        # from https://nn.labml.ai/transformers/rope/index.html
        self.query_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)
        self.key_rotary_pe = RotaryPositionalEmbeddings(self.k_channels * 0.5)

        self.conv_o = torch.nn.Conv1d(channels, out_channels, 1)
        self.drop = torch.nn.Dropout(p_dropout)

        torch.nn.init.xavier_uniform_(self.conv_q.weight)
        torch.nn.init.xavier_uniform_(self.conv_k.weight)
        if proximal_init:
            self.conv_k.weight.data.copy_(self.conv_q.weight.data)
            self.conv_k.bias.data.copy_(self.conv_q.bias.data)
        torch.nn.init.xavier_uniform_(self.conv_v.weight)

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        x, self.attn = self.attention(q, k, v, mask=attn_mask)

        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = rearrange(query, "b (h c) t-> b h t c", h=self.n_heads)
        key = rearrange(key, "b (h c) t-> b h t c", h=self.n_heads)
        value = rearrange(value, "b (h c) t-> b h t c", h=self.n_heads)

        query = self.query_rotary_pe(query)
        key = self.key_rotary_pe(key)

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.k_channels)

        if self.proximal_bias:
            assert t_s == t_t, "Proximal bias is only available for self-attention."
            scores = scores + self._attention_bias_proximal(t_s).to(device=scores.device, dtype=scores.dtype)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = torch.nn.functional.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    @staticmethod
    def _attention_bias_proximal(length):
        r = torch.arange(length, dtype=torch.float32)
        diff = torch.unsqueeze(r, 0) - torch.unsqueeze(r, 1)
        return torch.unsqueeze(torch.unsqueeze(-torch.log1p(torch.abs(diff)), 0), 0)


class FFN(nn.Module):
    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = torch.nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = torch.nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size=1,
        p_dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.drop = torch.nn.Dropout(p_dropout)
        self.attn_layers = torch.nn.ModuleList()
        self.norm_layers_1 = torch.nn.ModuleList()
        self.ffn_layers = torch.nn.ModuleList()
        self.norm_layers_2 = torch.nn.ModuleList()
        for _ in range(self.n_layers):
            self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout))
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(
                FFN(
                    hidden_channels,
                    hidden_channels,
                    filter_channels,
                    kernel_size,
                    p_dropout=p_dropout,
                )
            )
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x, x_mask):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        for i in range(self.n_layers):
            x = x * x_mask
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        x = x * x_mask
        return x


class TextEncoder(nn.Module):
    def __init__(
        self,
        encoder_type,
        encoder_params,
        duration_predictor_params,
        n_vocab,
        n_spks=1,
        spk_emb_dim=128,
        audio_mau=False,
        do_dai_flow=False,
        nhan_2b=False,
    ):
        """audio_mau, do_dai_flow, nhan_2b: overlay dự án (nhánh audio mẫu; sửa đổi C: bộ độ dài flow thay bộ tất định;
        2b của docs/KE_HOACH_KHOA_LUAN.md mục 3.7: điều kiện mức, dải, năng lượng theo âm tiết)."""
        super().__init__()
        self.encoder_type = encoder_type
        self.n_vocab = n_vocab
        self.n_feats = encoder_params.n_feats
        self.n_channels = encoder_params.n_channels
        self.spk_emb_dim = spk_emb_dim
        self.n_spks = n_spks

        self.emb = torch.nn.Embedding(n_vocab, self.n_channels)
        torch.nn.init.normal_(self.emb.weight, 0.0, self.n_channels**-0.5)

        if encoder_params.prenet:
            self.prenet = ConvReluNorm(
                self.n_channels,
                self.n_channels,
                self.n_channels,
                kernel_size=5,
                n_layers=3,
                p_dropout=0.5,
            )
        else:
            self.prenet = lambda x, x_mask: x

        self.encoder = Encoder(
            encoder_params.n_channels + (spk_emb_dim if n_spks > 1 else 0),
            encoder_params.filter_channels,
            encoder_params.n_heads,
            encoder_params.n_layers,
            encoder_params.kernel_size,
            encoder_params.p_dropout,
        )

        self.proj_m = torch.nn.Conv1d(self.n_channels + (spk_emb_dim if n_spks > 1 else 0), self.n_feats, 1)
        # Overlay dự án, sửa đổi C (CODE_MO_HINH_LAI.md bước 13): do_dai_flow thì bộ độ dài flow matching cùng cỡ
        # (proj_w_flow) THAY bộ tất định proj_w; tắt cờ thì đúng mã gốc.
        self.do_dai_flow = bool(do_dai_flow)
        if self.do_dai_flow:
            from matcha.models.components.duration_flow import FlowDurationPredictor  # nhập trễ: tránh vòng nhập

            self.proj_w_flow = FlowDurationPredictor(
                self.n_channels + (spk_emb_dim if n_spks > 1 else 0),
                duration_predictor_params.filter_channels_dp,
                duration_predictor_params.kernel_size,
                duration_predictor_params.p_dropout,
            )
        else:
            self.proj_w = DurationPredictor(
                self.n_channels + (spk_emb_dim if n_spks > 1 else 0),
                duration_predictor_params.filter_channels_dp,
                duration_predictor_params.kernel_size,
                duration_predictor_params.p_dropout,
            )

        # Overlay dự án (CODE_MO_HINH_LAI.md mục 3 ý 2-3): nhánh audio mẫu kiểu P-Flow. Các lớp mới tạo SAU mọi lớp gốc
        # và chỉ khi bật cờ, nên tắt cờ thì state_dict và cách khởi tạo y hệt Matcha gốc.
        self.co_audio_mau = bool(audio_mau)
        if self.co_audio_mau:
            self.audio_mau_proj = torch.nn.Conv1d(self.n_feats, self.n_channels, 1)  # mel 80 -> 192
            self.doan_emb = torch.nn.Embedding(2, self.n_channels)  # embedding đoạn: 0 = audio mẫu, 1 = âm vị
            torch.nn.init.normal_(self.doan_emb.weight, 0.0, self.n_channels**-0.5)

        # Overlay dự án, 2b: [mức, dải, năng lượng (đã chia thang), cờ có nhãn] của từng ký hiệu qua conv 1x1 khởi tạo 0,
        # cộng vào đầu ra encoder trước proj_m, SAU chỗ lấy đầu vào bộ độ dài (nhãn không lọt vào bộ độ dài). Tạo bằng
        # skip_init rồi gán 0: không tiêu RNG, nên mọi lớp khác khởi tạo như khi tắt cờ; mới khởi tạo thì mu y hệt khi tắt.
        self.co_nhan_2b = bool(nhan_2b)
        if self.co_nhan_2b:
            self.nhan_2b_proj = torch.nn.utils.skip_init(
                torch.nn.Conv1d, SO_KENH_2B, self.n_channels + (spk_emb_dim if n_spks > 1 else 0), 1
            )
            torch.nn.init.zeros_(self.nhan_2b_proj.weight)
            torch.nn.init.zeros_(self.nhan_2b_proj.bias)

    def _ghep_audio_mau(self, x, x_mask, audio_mau, audio_mau_mask):
        """[audio mẫu ; âm vị] theo thời gian, trước khi ghép ID. x: âm vị sau prenet [B, C, T].
        Audio mẫu: chiếu 80 -> C, qua CHÍNH prenet của âm vị nhưng chạy riêng (conv không trượt qua chỗ nối), cộng
        embedding đoạn. Khung bị che (audio_mau_mask = 0) bị nhân 0 ở mọi bước và bị chặn trong attention của Encoder
        (masked_fill), nên nội dung của chúng không ảnh hưởng tới phần âm vị."""
        x = x + self.doan_emb.weight[1].view(1, -1, 1)
        if audio_mau is None:
            return x, x_mask, 0
        if audio_mau_mask is None:
            audio_mau_mask = torch.ones_like(audio_mau[:, :1, :])
        audio_mau_mask = audio_mau_mask.to(x_mask.dtype)
        a = self.audio_mau_proj(audio_mau * audio_mau_mask) * audio_mau_mask
        a = self.prenet(a, audio_mau_mask)
        a = a + self.doan_emb.weight[0].view(1, -1, 1)
        return torch.cat([a, x], dim=2), torch.cat([audio_mau_mask, x_mask], dim=2), audio_mau.shape[-1]

    def forward(self, x, x_lengths, spks=None, audio_mau=None, audio_mau_mask=None, nhan_2b=None):
        """Run forward pass to the transformer based encoder and duration predictor

        Args:
            x (torch.Tensor): text input
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): text input lengths
                shape: (batch_size,)
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size,)
            audio_mau (torch.Tensor, optional): audio mẫu, mel đã chuẩn hóa bằng mel_mean/mel_std (overlay dự án).
                shape: (batch_size, n_feats, prompt_length). Chỉ dùng khi tạo với audio_mau=True.
            audio_mau_mask (torch.Tensor, optional): 1 = khung dùng, 0 = che (bỏ audio mẫu, câu quá ngắn).
                shape: (batch_size, 1, prompt_length). None = dùng hết.
            nhan_2b (torch.Tensor, optional): overlay dự án, 2b: đầu vào đã dựng của MatchaTTS.dau_vao_2b, 0 ở ký hiệu không
                có điều kiện. shape: (batch_size, SO_KENH_2B, max_text_length). None = toàn 0 (không điều kiện).

        Returns:
            mu (torch.Tensor): average output of the encoder
                shape: (batch_size, n_feats, max_text_length)
            logw (torch.Tensor): log duration predicted by the duration predictor
                shape: (batch_size, 1, max_text_length)
                Overlay dự án, sửa đổi C (do_dai_flow): thay vào đó là h, đầu vào của bộ độ dài flow = đầu ra encoder đã
                tách gradient, shape (batch_size, C, max_text_length); MatchaTTS.du_doan_logw lấy mẫu log độ dài từ h.
            x_mask (torch.Tensor): mask for the text input
                shape: (batch_size, 1, max_text_length)
            ra_audio_mau (tuple | None): (đầu ra encoder trên đoạn audio mẫu [batch_size, C, prompt_length],
                mask của đoạn đó [batch_size, 1, prompt_length]); None khi không đưa audio mẫu. Để sẵn cho sửa đổi A.
        """
        x = self.emb(x) * math.sqrt(self.n_channels)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)

        x = self.prenet(x, x_mask)
        h_mask, n_am = x_mask, 0
        if self.co_audio_mau:
            x, h_mask, n_am = self._ghep_audio_mau(x, x_mask, audio_mau, audio_mau_mask)
        elif audio_mau is not None:
            raise ValueError("mô hình không có nhánh audio mẫu (model.audio_mau.bat: false)")
        if self.n_spks > 1:
            x = torch.cat([x, spks.unsqueeze(-1).repeat(1, 1, x.shape[-1])], dim=1)
        x = self.encoder(x, h_mask)
        ra_audio_mau = None
        if n_am:
            ra_audio_mau = (x[:, :, :n_am], h_mask[:, :, :n_am])
            x = x[:, :, n_am:]
        x_mu = x
        if self.co_nhan_2b:  # overlay dự án, 2b: chỉ vào mu; x_dp bên dưới vẫn lấy x chưa cộng
            if nhan_2b is None:
                nhan_2b = x.new_zeros(x.shape[0], SO_KENH_2B, x.shape[-1])
            if nhan_2b.shape[1:] != (SO_KENH_2B, x.shape[-1]):
                raise ValueError(f"nhan_2b {tuple(nhan_2b.shape)}: cần [batch_size, {SO_KENH_2B}, {x.shape[-1]}]")
            x_mu = x + self.nhan_2b_proj(nhan_2b.to(x.dtype)) * x_mask
        elif nhan_2b is not None:
            raise ValueError("mô hình không có điều kiện 2b (model.nhan_2b.bat: false)")
        mu = self.proj_m(x_mu) * x_mask

        x_dp = torch.detach(x)
        if self.do_dai_flow:  # overlay dự án, sửa đổi C: trả h cho bộ độ dài flow thay cho logw
            return mu, x_dp, x_mask, ra_audio_mau
        logw = self.proj_w(x_dp, x_mask)

        return mu, logw, x_mask, ra_audio_mau

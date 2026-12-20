# Overlay dự án (matcha_prep/CODE_MO_HINH_LAI.md), sửa từ Matcha-TTS @ bd4d90d: nhánh audio mẫu (đoạn mel ~3 s của
# giọng cần bắt chước, đặt trước âm vị trong text encoder như P-Flow) và bỏ ngẫu nhiên ID / audio mẫu / mu khi train.
# Cờ model.audio_mau.bat = false (mặc định, cũng là trường hợp checkpoint cũ không có khóa này): mọi hàm đi đúng đường
# mã gốc, kết quả y hệt từng bit (tools_vi/kiem_thu_lai.py so). Sau huấn luyện trước (CODE_MO_HINH_LAI.md đợt 2): CFG khi
# sinh (sửa đổi B) và vector giọng vào mọi khối decoder (sửa đổi A, cờ model.giong_moi_khoi.bat, mặc định tắt).
# H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8, cờ model.tien_to.bat, mặc định tắt): decoder nhận "mel cho sẵn" của audio mẫu đặt
# trước phần cần sinh; khi train datamodule gửi tt_khung, y_tt (data.tien_to). Tắt cờ thì y hệt bản trước.
import datetime as dt
import math
import random
from dataclasses import dataclass, fields

import torch

import matcha.utils.monotonic_align as monotonic_align  # pylint: disable=consider-using-from-import
from matcha import utils
from matcha.models.baselightningmodule import BaseLightningClass
from matcha.models.components.flow_matching import CFM
from matcha.models.components.text_encoder import SO_KENH_2B, TextEncoder
from matcha.utils.model import (
    denormalize,
    duration_loss,
    fix_len_compatibility,
    generate_path,
    sequence_mask,
)

log = utils.get_pylogger(__name__)


@dataclass(frozen=True)
class CauHinhAudioMau:
    """Khối model.audio_mau của configs/model/matcha.yaml (ý nghĩa từng khóa ghi ở đó)."""

    bat: bool = False
    so_khung: int = 259
    khung_ngoai_toi_thieu: int = 86
    p_bo_id: float = 0.5
    p_bo_audio_mau: float = 0.2
    p_bo_mu: float = 0.1
    id_rong: int = 1023

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.audio_mau: khóa không biết {la}")
        c = cls(**d)
        for k in ("p_bo_id", "p_bo_audio_mau", "p_bo_mu"):
            if not 0.0 <= getattr(c, k) <= 1.0:
                raise ValueError(f"model.audio_mau.{k} = {getattr(c, k)} phải trong [0, 1]")
        if c.so_khung < 1 or c.khung_ngoai_toi_thieu < 1:  # >= 1 khung ngoài audio mẫu: loss_mask không bao giờ toàn 0
            raise ValueError(f"model.audio_mau: so_khung {c.so_khung}, khung_ngoai_toi_thieu {c.khung_ngoai_toi_thieu}")
        return c


@dataclass(frozen=True)
class CauHinhGiongMoiKhoi:
    """Khối model.giong_moi_khoi (sửa đổi A) của configs/model/matcha.yaml (ý nghĩa từng khóa ghi ở đó)."""

    bat: bool = False
    an: int = 256

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.giong_moi_khoi: khóa không biết {la}")
        c = cls(**d)
        if c.an < 1:
            raise ValueError(f"model.giong_moi_khoi.an = {c.an} phải >= 1")
        return c


DO_DAI_KIEU = ("tat_dinh", "flow")  # sửa đổi C: bộ độ dài tất định của Matcha gốc, hoặc flow matching


@dataclass(frozen=True)
class CauHinhDoDai:
    """Khối model.do_dai (sửa đổi C) của configs/model/matcha.yaml (ý nghĩa từng khóa ghi ở đó)."""

    kieu: str = "tat_dinh"
    so_buoc: int = 10
    temperature: float = 1.0
    trong_so: float = 1.0
    chi_train: bool = False

    @property
    def flow(self):
        return self.kieu == "flow"

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.do_dai: khóa không biết {la}")
        c = cls(**d)
        if c.kieu not in DO_DAI_KIEU:
            raise ValueError(f"model.do_dai.kieu {c.kieu!r}: chọn một trong {DO_DAI_KIEU}")
        if c.so_buoc < 1 or c.temperature < 0 or c.trong_so <= 0:
            raise ValueError(f"model.do_dai: so_buoc {c.so_buoc} phải >= 1, temperature {c.temperature} >= 0, "
                             f"trong_so {c.trong_so} > 0")
        if c.chi_train and not c.flow:
            raise ValueError("model.do_dai.chi_train (chỉ train bộ độ dài) cần model.do_dai.kieu: flow")
        return c


@dataclass(frozen=True)
class CauHinhNhan2b:
    """Khối model.nhan_2b (2b, docs/KE_HOACH_KHOA_LUAN.md mục 3.7) của configs/model/matcha.yaml (ý nghĩa từng khóa ghi ở
    đó)."""

    bat: bool = False
    thang: tuple = (4.0, 4.0, 6.0)
    p_bo_am_tiet: float = 0.5
    p_bo_cau: float = 0.2

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.nhan_2b: khóa không biết {la}")
        if "thang" in d:
            d["thang"] = tuple(float(v) for v in d["thang"])
        c = cls(**d)
        if len(c.thang) != SO_KENH_2B - 1 or min(c.thang) <= 0:
            raise ValueError(f"model.nhan_2b.thang {c.thang}: cần {SO_KENH_2B - 1} số dương (mức, dải, năng lượng)")
        for k in ("p_bo_am_tiet", "p_bo_cau"):
            if not 0.0 <= getattr(c, k) <= 1.0:
                raise ValueError(f"model.nhan_2b.{k} = {getattr(c, k)} phải trong [0, 1]")
        return c


@dataclass(frozen=True)
class CauHinhTienTo:
    """Khối model.tien_to (H1, docs/KE_HOACH_KHOA_LUAN.md mục 3.8) của configs/model/matcha.yaml (ý nghĩa ghi ở đó). Phía
    mô hình chỉ có cờ bật: mẫu nào có mel cho sẵn, dài bao nhiêu, có tăng cường không do datamodule quyết (data.tien_to,
    data.tang_cuong).
    bo_giong_khi_co (H1 buộc, mục 3.8.4 "G1 lần 2"): mẫu có mel cho sẵn thì encoder KHÔNG nhận audio mẫu và dùng ID rỗng,
    để giọng chỉ còn ở mel cho sẵn và decoder buộc phải học lấy giọng từ đó (như CosyVoice, nơi mu chỉ mang nội dung). Mẫu
    không có mel cho sẵn giữ nguyên. Khi sinh có mel cho sẵn, synthesise_rounded bỏ audio mẫu và ID ở encoder cho khớp."""

    bat: bool = False
    bo_giong_khi_co: bool = False

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.tien_to: khóa không biết {la}")
        c = cls(**d)
        if c.bo_giong_khi_co and not c.bat:
            raise ValueError("model.tien_to.bo_giong_khi_co cần model.tien_to.bat: true")
        return c


@dataclass(frozen=True)
class CauHinhVectorNgoai:
    """Khối model.vector_ngoai (bước 2 của lộ trình 07/12/2026, thử nghiệm "vector người nói"; docs/KE_HOACH_KHOA_LUAN.md
    mục 3.8.4) của configs/model/matcha.yaml (ý nghĩa ghi ở đó): vector giọng của một mô hình nhận dạng người nói học ngoài
    (x-vector speechbrain, khoảng 7 000 người), chiếu bằng một lớp tuyến tính khởi tạo 0 rồi cộng vào embedding ID (spks của
    encoder và decoder), nên lúc đầu y hệt mô hình nền."""

    bat: bool = False
    kenh: int = 512
    p_bo: float = 0.2

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}  # dict hoặc DictConfig của Hydra
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.vector_ngoai: khóa không biết {la}")
        c = cls(**d)
        if c.kenh < 1 or not 0.0 <= c.p_bo <= 1.0:
            raise ValueError(f"model.vector_ngoai: kenh {c.kenh} phải >= 1, p_bo {c.p_bo} phải trong [0, 1]")
        return c


@dataclass(frozen=True)
class CauHinhTLASA:
    """Khối model.tla_sa (bước Z3, docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4; TLA-SA, Li và cộng sự, arXiv 2511.09995): loss căn
    chỉnh giọng khi train. Đầu ra trung bình theo thời gian của từng nhóm khối transformer trong decoder (trên vùng tính loss)
    qua một MLP riêng (kenh_lop -> an -> kenh), so cos với vector giọng của chính câu (data.muc_tieu_giong, kenh chiều); trọng
    số giữa các nhóm = softmax của MLP theo thời điểm t của flow (nhúng sinusoid kenh_t chiều), cộng phạt -entropy * alpha.
    Loss thêm vào tổng = he_so * loss đó (tên tla_loss). Lúc sinh không dùng."""

    bat: bool = False
    he_so: float = 0.5
    alpha: float = 0.01
    kenh: int = 256
    an: int = 512
    kenh_t: int = 64

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return cls()
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"model.tla_sa: khóa không biết {la}")
        c = cls(**d)
        if c.he_so < 0 or c.alpha < 0 or min(c.kenh, c.an, c.kenh_t) < 1 or c.kenh_t % 2:
            raise ValueError(f"model.tla_sa: he_so, alpha >= 0; kenh, an, kenh_t >= 1 và kenh_t chẵn (có {c})")
        return c


class CanChinhGiong(torch.nn.Module):
    """Bước Z3, TLA-SA: MLP chiếu từng nhóm đặc trưng decoder, MLP trọng số theo t. forward trả loss chưa nhân he_so."""

    def __init__(self, kenh_lop, kenh, an, kenh_t):
        super().__init__()
        from matcha.models.components.decoder import SinusoidalPosEmb

        self.thich_lop = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(int(c), an), torch.nn.SiLU(), torch.nn.Linear(an, kenh)) for c in kenh_lop)
        self.nhung_t = SinusoidalPosEmb(kenh_t)
        self.thich_t = torch.nn.Sequential(torch.nn.Linear(kenh_t, an), torch.nn.SiLU(),
                                           torch.nn.Linear(an, len(kenh_lop)))

    def forward(self, dac_trung, t, muc_tieu, alpha):
        """dac_trung: danh sách [B, C_i] (đủ số nhóm); t [B]; muc_tieu [B, kenh]. Trả (loss, trọng số trung bình [N])."""
        if len(dac_trung) != len(self.thich_lop):
            raise ValueError(f"TLA-SA: {len(dac_trung)} nhóm đặc trưng, cần {len(self.thich_lop)}")
        muc_tieu = muc_tieu.to(torch.float32)
        lop = torch.stack([1.0 - torch.nn.functional.cosine_similarity(f(d.to(torch.float32)), muc_tieu, dim=-1)
                           for f, d in zip(self.thich_lop, dac_trung)], dim=1)                  # [B, N]
        w = torch.softmax(self.thich_t(self.nhung_t(t.to(torch.float32)).to(torch.float32)), dim=-1)   # [B, N]
        entropy = -(w * torch.log(w.clamp_min(1e-8))).sum(-1)
        return (w * lop).sum(-1).mean() - alpha * entropy.mean(), w.mean(0).detach()


SEED_2B = 20261126  # seed của generator riêng cho phần bỏ ngẫu nhiên của 2b (MatchaTTS.dau_vao_2b)

# Nhánh không điều kiện của CFG khi sinh (sửa đổi B, docs/KE_HOACH_KHOA_LUAN.md mục 3.2): MatchaTTS.nhanh_khong_dieu_kien
CFG_KIEU = ("giong", "tat_ca", "mu_tb")


class MatchaTTS(BaseLightningClass):  # 🍵
    def __init__(
        self,
        n_vocab,
        n_spks,
        spk_emb_dim,
        n_feats,
        encoder,
        decoder,
        cfm,
        data_statistics,
        out_size,
        optimizer=None,
        scheduler=None,
        prior_loss=True,
        use_precomputed_durations=False,
        audio_mau=None,
        giong_moi_khoi=None,
        do_dai=None,
        nhan_2b=None,
        tien_to=None,
        vector_ngoai=None,
        tla_sa=None,
    ):
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.n_vocab = n_vocab
        self.n_spks = n_spks
        self.spk_emb_dim = spk_emb_dim
        self.n_feats = n_feats
        self.out_size = out_size
        self.prior_loss = prior_loss
        self.use_precomputed_durations = use_precomputed_durations
        self.audio_mau_cfg = CauHinhAudioMau.tu(audio_mau)
        if self.audio_mau_cfg.bat:
            if n_spks <= self.audio_mau_cfg.id_rong:
                raise ValueError(f"audio_mau.bat cần n_spks > id_rong ({self.audio_mau_cfg.id_rong}), có n_spks={n_spks}")
            if out_size is not None:
                raise ValueError("audio_mau.bat chưa hỗ trợ out_size (cắt đoạn mel cho decoder): đặt model.out_size=null")
        self.giong_cfg = CauHinhGiongMoiKhoi.tu(giong_moi_khoi)
        if self.giong_cfg.bat and not self.audio_mau_cfg.bat:
            raise ValueError("model.giong_moi_khoi.bat (sửa đổi A) cần model.audio_mau.bat: vector giọng gồm ID và audio mẫu")
        self.do_dai_cfg = CauHinhDoDai.tu(do_dai)
        self.nhan_2b_cfg = CauHinhNhan2b.tu(nhan_2b)
        self.tien_to_cfg = CauHinhTienTo.tu(tien_to)
        if self.tien_to_cfg.bat and out_size is not None:
            raise ValueError("model.tien_to.bat (H1) chưa hỗ trợ out_size (cắt đoạn mel cho decoder): đặt model.out_size=null")
        if self.tien_to_cfg.bo_giong_khi_co and not self.audio_mau_cfg.bat:
            raise ValueError("model.tien_to.bo_giong_khi_co (H1 buộc) cần model.audio_mau.bat: true (có ID rỗng để thay)")

        if n_spks > 1:
            self.spk_emb = torch.nn.Embedding(n_spks, spk_emb_dim)

        self.encoder = TextEncoder(
            encoder.encoder_type,
            encoder.encoder_params,
            encoder.duration_predictor_params,
            n_vocab,
            n_spks,
            spk_emb_dim,
            audio_mau=self.audio_mau_cfg.bat,
            do_dai_flow=self.do_dai_cfg.flow,
            nhan_2b=self.nhan_2b_cfg.bat,
        )

        # Sửa đổi A: vector giọng = [embedding ID (spk_emb_dim) ; tóm tắt audio mẫu (số kênh encoder, gồm cả ID ghép vào)]
        giong_kenh = spk_emb_dim + self.encoder.encoder.hidden_channels if self.giong_cfg.bat else None
        self.decoder = CFM(
            in_channels=2 * encoder.encoder_params.n_feats,
            out_channel=encoder.encoder_params.n_feats,
            cfm_params=cfm,
            decoder_params=decoder,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
            giong_kenh=giong_kenh,
            giong_an=self.giong_cfg.an,
            tien_to_kenh=n_feats if self.tien_to_cfg.bat else 0,  # H1: mel cho sẵn cùng số kênh với mel
        )

        self.update_data_statistics(data_statistics)

        # Overlay dự án, bước 2 (vector người nói): tạo SAU mọi lớp khác nên các lớp gốc rút số ngẫu nhiên như khi tắt cờ;
        # lớp chiếu bằng 0 nên lúc đầu đầu ra y hệt mô hình nền.
        self.vector_ngoai_cfg = CauHinhVectorNgoai.tu(vector_ngoai)
        self.vector_ngoai_proj = None
        if self.vector_ngoai_cfg.bat:
            if n_spks <= 1:
                raise ValueError("model.vector_ngoai cần mô hình nhiều giọng (cộng vào embedding ID)")
            self.vector_ngoai_proj = torch.nn.Linear(self.vector_ngoai_cfg.kenh, spk_emb_dim, bias=False)
            torch.nn.init.zeros_(self.vector_ngoai_proj.weight)

        # Overlay dự án, bước Z3 (loss căn chỉnh giọng TLA-SA): tạo SAU mọi lớp khác (các lớp gốc rút số ngẫu nhiên như khi
        # tắt cờ); không đi vào đường sinh nên không đổi đầu ra, chỉ thêm tla_loss khi train có data.muc_tieu_giong.
        self.tla_sa_cfg = CauHinhTLASA.tu(tla_sa)
        self.tla = None
        self.tla_trong_so_lan_cuoi = None
        if self.tla_sa_cfg.bat:
            if not self.audio_mau_cfg.bat:
                raise ValueError("model.tla_sa.bat cần model.audio_mau.bat (loss tính trên vùng ngoài audio mẫu)")
            c = self.tla_sa_cfg
            self.tla = CanChinhGiong(self.decoder.estimator.kenh_gom, c.kenh, c.an, c.kenh_t)

        if self.do_dai_cfg.chi_train:
            # Sửa đổi C trên mô hình nền đóng băng: chỉ bộ độ dài flow cần gradient (configure_optimizers chỉ đưa các
            # tensor này cho optimizer). Phần còn lại vẫn ở chế độ train (dropout, bỏ ngẫu nhiên, cắt audio mẫu) như lúc
            # bộ tất định của mô hình nền học, để hai bộ độ dài học trong cùng điều kiện.
            for k, p in self.named_parameters():
                p.requires_grad_(k.startswith("encoder.proj_w_flow."))

    def them_vector_ngoai(self, spks_e, sv, bo=None):
        """Bước 2: spks_e [B, spk_emb_dim] (embedding ID đã tra) + chiếu của vector người nói sv [B, kenh] hoặc [kenh]; bo [B]
        bool = mẫu bỏ vector (cộng 0). Mô hình không bật model.vector_ngoai thì từ chối."""
        if self.vector_ngoai_proj is None:
            raise ValueError("có vector người nói nhưng mô hình không bật model.vector_ngoai")
        sv = sv.to(device=spks_e.device, dtype=self.vector_ngoai_proj.weight.dtype)
        if sv.dim() == 1:
            sv = sv[None].expand(spks_e.shape[0], -1)
        if sv.shape != (spks_e.shape[0], self.vector_ngoai_cfg.kenh):
            raise ValueError(f"vector người nói {tuple(sv.shape)}: cần [{spks_e.shape[0]}, {self.vector_ngoai_cfg.kenh}]")
        if bo is not None:
            sv = sv * (~bo).to(sv.dtype)[:, None]
        return spks_e + self.vector_ngoai_proj(sv).to(spks_e.dtype)

    # ---- Overlay dự án: audio mẫu và bỏ ngẫu nhiên (CODE_MO_HINH_LAI.md mục 3) ----------------------------------------
    def chuan_bi_sinh(self, x, spks=None, audio_mau=None):
        """Chuẩn hóa đầu vào giọng của ba chế độ sinh (dùng chung cho synthesise và tools_vi/synth_checkpoints.py):
            id_audio: spks = ID, audio_mau = audio mẫu cố định của giọng
            id:       spks = ID, audio_mau = None
            audio:    spks = None (thành ID rỗng) hoặc ID rỗng, audio_mau = 3 s của người bất kỳ
        audio_mau: mel đã chuẩn hóa bằng mel_mean/mel_std của mô hình, [n_feats, P] hoặc [1 | batch_size, n_feats, P].
        Trả về (spks [batch_size] long | None, audio_mau [batch_size, n_feats, P] | None)."""
        c = self.audio_mau_cfg
        if audio_mau is not None:
            if not c.bat:
                raise ValueError("mô hình không có nhánh audio mẫu (model.audio_mau.bat: false)")
            if audio_mau.dim() == 2:
                audio_mau = audio_mau.unsqueeze(0)
            if audio_mau.shape[0] == 1 and x.shape[0] > 1:
                audio_mau = audio_mau.expand(x.shape[0], -1, -1)
            if audio_mau.shape[0] != x.shape[0] or audio_mau.shape[1] != self.n_feats:
                raise ValueError(f"audio_mau {tuple(audio_mau.shape)}: cần [batch_size, {self.n_feats}, số khung]")
            audio_mau = audio_mau.to(device=x.device, dtype=self.encoder.audio_mau_proj.weight.dtype)
        if c.bat and spks is None:
            spks = torch.full((x.shape[0],), c.id_rong, dtype=torch.long, device=x.device)
        return spks, audio_mau

    def _cat_audio_mau(self, y, y_lengths):
        """Cắt ngẫu nhiên so_khung khung trong CHÍNH câu đó làm audio mẫu (cả lúc validation). Câu ngắn hơn
        so_khung + khung_ngoai_toi_thieu không có audio mẫu. Trả về (audio_mau [B, n_feats, so_khung] (0 khi không
        có), du_dai [B] bool, bat_dau [B] long)."""
        c = self.audio_mau_cfg
        du_dai = y_lengths >= c.so_khung + c.khung_ngoai_toi_thieu
        so_vi_tri = (y_lengths - c.so_khung + 1).clamp_min(1)
        bat_dau = torch.minimum((torch.rand(y_lengths.shape, device=y.device) * so_vi_tri).long(), so_vi_tri - 1)
        bat_dau = bat_dau * du_dai
        idx = (bat_dau[:, None] + torch.arange(c.so_khung, device=y.device)[None]).clamp_max(y.shape[-1] - 1)
        audio_mau = torch.gather(y, 2, idx[:, None, :].expand(-1, y.shape[1], -1)) * du_dai[:, None, None]
        return audio_mau, du_dai, bat_dau

    def _rut_bo(self, n, device):
        """Bỏ ngẫu nhiên, độc lập từng mẫu, CHỈ khi self.training: (bỏ ID, bỏ audio mẫu, bỏ mu), mỗi cái [n] bool."""
        c = self.audio_mau_cfg
        if not self.training:
            khong = torch.zeros(n, dtype=torch.bool, device=device)
            return khong, khong, khong
        r = torch.rand(3, n, device=device)
        return r[0] < c.p_bo_id, r[1] < c.p_bo_audio_mau, r[2] < c.p_bo_mu

    def _mel_cho_san(self, y, y_lengths, tt_khung, y_tt, audio_mau_ngoai, co_ngoai):
        """H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8), khi train. tt_khung [B]: số khung ĐẦU của y là "mel cho sẵn" (0 = mẫu
        không có); y_tt [B, n_feats, T]: mel dùng cho vùng đó (bản đã tăng cường của datamodule, hoặc chính y).
        Trả về (cond [B, n_feats, T] = y_tt ở vùng cho sẵn, 0 ở vùng cần sinh; trong_tt [B, T] bool; audio_mau_ngoai,
        co_ngoai). Audio mẫu của encoder (so_khung khung) cắt ngẫu nhiên TRONG vùng cho sẵn, như lúc sinh encoder nhận một
        cửa sổ của chính audio mẫu đặt trước decoder; đi qua đường audio mẫu ngoài của P3 (forward không che loss đoạn đó, vì
        cả vùng cho sẵn đã bị loại khỏi loss). Mẫu có vùng cho sẵn ngắn hơn so_khung (không xảy ra khi data.tien_to.
        khung_toi_thieu >= so_khung) hoặc không có vùng cho sẵn thì giữ cách cắt trong câu như cũ."""
        if not self.tien_to_cfg.bat:
            raise ValueError("có mel cho sẵn (tt_khung, y_tt) nhưng mô hình không có H1 (model.tien_to.bat: false)")
        if tt_khung is None or y_tt is None or tuple(y_tt.shape) != tuple(y.shape):
            raise ValueError(f"H1 cần đủ tt_khung [B] và y_tt cùng kích thước y {tuple(y.shape)}, có "
                             f"{None if y_tt is None else tuple(y_tt.shape)}")
        if audio_mau_ngoai is not None:
            raise ValueError("H1 (mel cho sẵn) không dùng chung với audio mẫu ngoài của P3")
        tt_khung = tt_khung.to(device=y.device, dtype=torch.long)
        y_len = y_lengths.to(device=y.device, dtype=torch.long)
        if tt_khung.shape != y_len.shape or bool(((tt_khung < 0) | ((tt_khung > 0) & (tt_khung >= y_len))).any()):
            raise ValueError(f"tt_khung {tt_khung.tolist()} phải trong [0, độ dài câu) (y_lengths {y_len.tolist()}): phần "
                             f"cần sinh phải còn ít nhất 1 khung")
        y_tt = y_tt.to(y.dtype)
        trong_tt = torch.arange(y.shape[-1], device=y.device)[None] < tt_khung[:, None]
        cond = y_tt * trong_tt[:, None, :].to(y.dtype)
        c = self.audio_mau_cfg
        co = tt_khung >= c.so_khung
        if c.bat and bool(co.any()):
            so_vi_tri = (tt_khung - c.so_khung + 1).clamp_min(1)
            bat_dau = torch.minimum((torch.rand(tt_khung.shape, device=y.device) * so_vi_tri).long(), so_vi_tri - 1) * co
            idx = (bat_dau[:, None] + torch.arange(c.so_khung, device=y.device)[None]).clamp_max(y.shape[-1] - 1)
            audio_mau_ngoai = torch.gather(y_tt, 2, idx[:, None, :].expand(-1, y.shape[1], -1)) * co[:, None, None].to(y.dtype)
            co_ngoai = co
        return cond, trong_tt, audio_mau_ngoai, co_ngoai

    def dau_vao_2b(self, nhan=None, co_nhan=None, tu=None):
        """2b (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): đầu vào [B, SO_KENH_2B, T_x] của encoder = [mức, dải, năng lượng (chia
        model.nhan_2b.thang) ; cờ có nhãn], bằng 0 ở ký hiệu không có điều kiện. nhan [B, 3, T_x] (nửa cung, nửa cung,
        dB, như tools_vi/nhan_2b.py), co_nhan [B, T_x]. nhan None -> None: encoder dùng 0 (không điều kiện: lượt 1 khi
        sinh, batch không có nhãn). Chỉ khi self.training: bỏ từng âm tiết (tu [B, T_x] = chỉ số từ, -1 ngoài từ) với xác
        suất p_bo_am_tiet và cả câu với p_bo_cau; bị bỏ giống hệt không có nhãn. Rút bằng generator riêng (SEED_2B), không
        đụng RNG chung: cùng seed thì 2b và v2 có cùng thứ tự dữ liệu, cùng đoạn audio mẫu, cùng quyết định bỏ ID / audio
        mẫu / mu ở mọi bước, chỉ khác điều kiện 2b."""
        if nhan is None:
            return None
        if not self.nhan_2b_cfg.bat:
            raise ValueError("có nhãn 2b nhưng mô hình không có điều kiện 2b (model.nhan_2b.bat: false)")
        c = self.nhan_2b_cfg
        co = co_nhan.to(nhan.dtype)
        if self.training:
            if tu is None:
                raise ValueError("train 2b cần tu (chỉ số âm tiết của từng ký hiệu) để bỏ theo âm tiết")
            g = getattr(self, "_rng_2b", None)
            if g is None or g.device != co.device:
                g = self._rng_2b = torch.Generator(device=co.device)
                g.manual_seed(SEED_2B)
            so_tu = max(int(tu.max().item()) + 1, 1)
            bo_tu = torch.rand(co.shape[0], so_tu, device=co.device, generator=g) < c.p_bo_am_tiet
            bo_cau = torch.rand(co.shape[0], device=co.device, generator=g) < c.p_bo_cau
            bo = torch.gather(bo_tu, 1, tu.clamp_min(0)) | bo_cau[:, None]
            co = co * (~bo).to(co.dtype)
        thang = nhan.new_tensor(c.thang).view(1, -1, 1)
        return torch.cat([nhan / thang, co[:, None]], dim=1) * co[:, None]

    def vector_giong(self, spks, ra_audio_mau, bo_mu=None):
        """Sửa đổi A (docs/KE_HOACH_KHOA_LUAN.md mục 3.2): vector giọng cho mọi khối decoder, [B, spk_emb_dim + C] =
        [embedding ID đã tra ; trung bình đầu ra encoder trên các khung audio mẫu được dùng (C kênh)]. Theo đúng các quyết
        định bỏ khi train: ID bị bỏ và chế độ audio thì phần ID là hàng ID rỗng (spks đã tra như vậy); phần audio mẫu = 0
        khi không đưa audio mẫu (ra_audio_mau None, chế độ id), khi bị che (bỏ audio mẫu, câu ngắn) và khi bỏ mu (bo_mu
        [B] bool: bỏ mu là decoder không nhận gì từ encoder, nên nhánh tat_ca của CFG có mặt khi train). None khi tắt cờ.
        spks: embedding ĐÃ TRA [B, spk_emb_dim]; ra_audio_mau: đầu ra thứ tư của TextEncoder."""
        if not self.giong_cfg.bat:
            return None
        if ra_audio_mau is None:
            tom_tat = spks.new_zeros(spks.shape[0], self.encoder.encoder.hidden_channels)
        else:
            h, m = ra_audio_mau
            tom_tat = (h * m).sum(-1) / m.sum(-1).clamp_min(1)
        if bo_mu is not None:
            tom_tat = tom_tat * (~bo_mu).to(tom_tat.dtype)[:, None]
        return torch.cat([spks, tom_tat], dim=1)

    def du_doan_logw(self, logw, x_mask, so_buoc=None, temperature=None):
        """Sửa đổi C: log độ dài từng ký hiệu khi sinh. Bộ tất định: đúng logw của encoder (so_buoc, temperature không có
        tác dụng). Bộ flow: encoder trả h thay cho logw, lấy mẫu bằng Euler; so_buoc, temperature None = giá trị của
        model.do_dai. Dùng chung cho synthesise và tools_vi/synth_checkpoints.py (synthesise_rounded)."""
        c = self.do_dai_cfg
        if not c.flow:
            return logw
        return self.encoder.proj_w_flow.sample(logw, x_mask, c.so_buoc if so_buoc is None else int(so_buoc),
                                               c.temperature if temperature is None else float(temperature))

    def nhanh_khong_dieu_kien(self, kieu, x, x_lengths, attn, y_mask, mu_y, spks, giong=None):
        """CFG khi sinh (sửa đổi B, docs/KE_HOACH_KHOA_LUAN.md mục 3.2): đầu vào decoder của nhánh không điều kiện. Dùng
        chung alignment `attn` (độ dài) của nhánh có điều kiện, nên hai nhánh có cùng số khung và cùng nhiễu ban đầu.
          giong : bỏ thông tin giọng: ID rỗng và không audio mẫu; mu tính lại bằng encoder rồi trải theo cùng attn. Khi
                  train điều kiện này chiếm 0,5 x 0,2 = 10 % mẫu (bỏ ID, bỏ audio mẫu). Ép mạnh hơn theo giọng.
          tat_ca: bỏ cả mu (= 0) lẫn ID (ID rỗng). Khi train: bỏ mu và bỏ ID, 0,1 x 0,5 = 5 % mẫu (decoder không thấy
                  audio mẫu trực tiếp, nên bỏ audio mẫu hay không như nhau). Ép theo cả văn bản lẫn giọng.
          mu_tb : cách của P-Flow, không cần train: mu thay bằng trung bình theo thời gian của chính nó trên các khung
                  trong y_mask, giữ nguyên giọng. Dùng được cả với mô hình không có nhánh audio mẫu. gamma = 1 của P-Flow
                  ứng với cfg_w = 2.
        x, x_lengths: âm vị; attn [B, 1, T_x, T_y], y_mask [B, 1, T_y], mu_y [B, n_feats, T_y] của nhánh có điều kiện;
        spks: embedding giọng ĐÃ TRA của nhánh có điều kiện, hoặc None khi n_spks = 1; giong: vector giọng của nhánh có
        điều kiện (sửa đổi A, vector_giong), None khi tắt cờ.
        Trả về (mu_khong [B, n_feats, T_y], spks_khong [B, spk_emb_dim] | None, giong_khong [B, giong_kenh] | None). Sửa
        đổi A: giong và tat_ca dùng [ID rỗng ; 0] (khi train: bỏ ID cùng bỏ audio mẫu, hoặc bỏ ID cùng bỏ mu); mu_tb giữ
        nguyên giong."""
        if kieu not in CFG_KIEU:
            raise ValueError(f"cfg_kieu {kieu!r}: chọn một trong {CFG_KIEU}")
        if kieu == "mu_tb":
            tb = (mu_y * y_mask).sum(-1, keepdim=True) / y_mask.sum(-1, keepdim=True).clamp_min(1)
            return tb * y_mask, spks, giong
        c = self.audio_mau_cfg
        if not c.bat:
            raise ValueError(f"cfg_kieu {kieu!r} cần mô hình có nhánh audio mẫu và ID rỗng (train có bỏ ID, audio mẫu, "
                             f"mu); mô hình này chỉ dùng được cfg_kieu 'mu_tb'")
        spks_khong = self.spk_emb(torch.full((x.shape[0],), c.id_rong, dtype=torch.long, device=x.device))
        giong_khong = self.vector_giong(spks_khong, None)
        if kieu == "tat_ca":
            return torch.zeros_like(mu_y), spks_khong, giong_khong
        mu_x, _, _, _ = self.encoder(x, x_lengths, spks_khong, None)
        mu_khong = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
        return mu_khong, spks_khong, giong_khong

    @torch.inference_mode()
    def synthesise(self, x, x_lengths, n_timesteps, temperature=1.0, spks=None, length_scale=1.0, audio_mau=None,
                   cfg_w=1.0, cfg_kieu="giong", dur_so_buoc=None, dur_temperature=None, nhan=None, co_nhan=None,
                   sway=0.0):
        """
        Generates mel-spectrogram from text. Returns:
            1. encoder outputs
            2. decoder outputs
            3. generated alignment

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            n_timesteps (int): number of steps to use for reverse diffusion in decoder.
            temperature (float, optional): controls variance of terminal distribution.
            spks (bool, optional): speaker ids.
                shape: (batch_size,)
                Overlay dự án: None ở mô hình có nhánh audio mẫu = ID rỗng (chế độ audio).
            length_scale (float, optional): controls speech pace.
                Increase value to slow down generated speech and vice versa.
            audio_mau (torch.Tensor, optional): overlay dự án, audio mẫu đã chuẩn hóa (xem chuan_bi_sinh).
                shape: (batch_size, n_feats, prompt_length)
            cfg_w (float, optional): overlay dự án, hệ số CFG (sửa đổi B). 1 = tắt, y hệt mã gốc; > 1 ép mạnh hơn theo
                điều kiện; mỗi bước ODE gọi decoder hai lần.
            cfg_kieu (str, optional): nhánh không điều kiện của CFG: "giong", "tat_ca" hoặc "mu_tb"
                (xem nhanh_khong_dieu_kien).
            Sửa đổi A (model.giong_moi_khoi.bat): decoder nhận thêm vector giọng (vector_giong), không thêm tham số.
            dur_so_buoc, dur_temperature (optional): overlay dự án, sửa đổi C: số bước Euler và temperature khi lấy mẫu
                độ dài bằng bộ flow (None = giá trị của model.do_dai); bộ tất định bỏ qua (du_doan_logw).
            nhan, co_nhan (optional): overlay dự án, 2b: nhãn theo ký hiệu (dau_vao_2b); None = không điều kiện. Nhãn không
                vào bộ độ dài, nên cùng seed thì cùng độ dài với lượt không điều kiện.

        Returns:
            dict: {
                "encoder_outputs": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Average mel spectrogram generated by the encoder
                "decoder_outputs": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Refined mel spectrogram improved by the CFM
                "attn": torch.Tensor, shape: (batch_size, max_text_length, max_mel_length),
                # Alignment map between text and mel spectrogram
                "mel": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Denormalized mel spectrogram
                "mel_lengths": torch.Tensor, shape: (batch_size,),
                # Lengths of mel spectrograms
                "rtf": float,
                # Real-time factor
            }
        """
        # For RTF computation
        t = dt.datetime.now()

        if self.audio_mau_cfg.bat or audio_mau is not None:
            spks, audio_mau = self.chuan_bi_sinh(x, spks, audio_mau)

        if self.n_spks > 1:
            # Get speaker embedding
            spks = self.spk_emb(spks.long())

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw`
        mu_x, logw, x_mask, ra_audio_mau = self.encoder(x, x_lengths, spks, audio_mau,
                                                        nhan_2b=self.dau_vao_2b(nhan, co_nhan))  # overlay dự án, 2b
        logw = self.du_doan_logw(logw, x_mask, dur_so_buoc, dur_temperature)  # overlay dự án, sửa đổi C
        giong = self.vector_giong(spks, ra_audio_mau)  # overlay dự án, sửa đổi A; None khi tắt cờ

        w = torch.exp(logw) * x_mask
        w_ceil = torch.ceil(w) * length_scale
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_max_length = y_lengths.max()
        y_max_length_ = fix_len_compatibility(y_max_length)

        # Using obtained durations `w` construct alignment map `attn`
        y_mask = sequence_mask(y_lengths, y_max_length_).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        attn = generate_path(w_ceil.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)

        # Align encoded text and get mu_y
        mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2))
        mu_y = mu_y.transpose(1, 2)
        encoder_outputs = mu_y[:, :, :y_max_length]

        # Generate sample tracing the probability flow
        kw_sway = {"sway": float(sway)} if sway else {}  # overlay dự án, Z3-0: sway sampling (CFM.forward); 0 = như cũ
        if cfg_w == 1.0:
            decoder_outputs = self.decoder(mu_y, y_mask, n_timesteps, temperature, spks, giong=giong, **kw_sway)
        else:  # overlay dự án: CFG (sửa đổi B), nhánh không điều kiện dùng cùng attn
            mu_khong, spks_khong, giong_khong = self.nhanh_khong_dieu_kien(cfg_kieu, x, x_lengths, attn, y_mask, mu_y,
                                                                           spks, giong)
            decoder_outputs = self.decoder(mu_y, y_mask, n_timesteps, temperature, spks, cfg_w=cfg_w,
                                           mu_khong=mu_khong, spks_khong=spks_khong, giong=giong,
                                           giong_khong=giong_khong, **kw_sway)
        decoder_outputs = decoder_outputs[:, :, :y_max_length]

        t = (dt.datetime.now() - t).total_seconds()
        rtf = t * 22050 / (decoder_outputs.shape[-1] * 256)

        return {
            "encoder_outputs": encoder_outputs,
            "decoder_outputs": decoder_outputs,
            "attn": attn[:, :, :y_max_length],
            "mel": denormalize(decoder_outputs, self.mel_mean, self.mel_std),
            "mel_lengths": y_lengths,
            "rtf": rtf,
        }

    def forward(self, x, x_lengths, y, y_lengths, spks=None, out_size=None, cond=None, durations=None,
                audio_mau_ngoai=None, co_ngoai=None, nhan=None, co_nhan=None, tu=None, tt_khung=None, y_tt=None, sv=None,
                am_ngoai_len=None, muc_tieu_giong=None):
        """
        Computes 3 losses:
            1. duration loss: loss between predicted token durations and those extracted by Monotonic Alignment Search (MAS).
            2. prior loss: loss between mel-spectrogram and encoder outputs.
            3. flow matching loss: loss between mel-spectrogram and decoder outputs.

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            y (torch.Tensor): batch of corresponding mel-spectrograms.
                shape: (batch_size, n_feats, max_mel_length)
            y_lengths (torch.Tensor): lengths of mel-spectrograms in batch.
                shape: (batch_size,)
            out_size (int, optional): length (in mel's sampling rate) of segment to cut, on which decoder will be trained.
                Should be divisible by 2^{num of UNet downsamplings}. Needed to increase batch size.
            spks (torch.Tensor, optional): speaker ids.
                shape: (batch_size,)

        Overlay dự án, khi model.audio_mau.bat (CODE_MO_HINH_LAI.md mục 3):
            - audio mẫu = so_khung khung cắt ngẫu nhiên trong chính câu (câu đủ dài), đặt trước âm vị trong encoder;
            - khi train, bỏ độc lập từng mẫu: ID (-> id_rong), audio mẫu (che bằng mask), mu của decoder (-> 0);
            - prior loss và loss decoder không tính trên đoạn đã làm audio mẫu, ở các câu có dùng audio mẫu;
            - MAS, loss độ dài, đầu vào decoder (cả câu) giữ nguyên. self.audio_mau_lan_cuoi ghi lại các quyết định.
            - P3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): mẫu có co_ngoai thì audio mẫu là audio_mau_ngoai [B, n_feats,
              so_khung] (datamodule cắt trong phần còn lại của clip gốc), không che loss; mẫu khác như trên. Không truyền
              audio_mau_ngoai thì y hệt bản trước, kể cả RNG.
        2b (model.nhan_2b.bat): nhan, co_nhan, tu của datamodule qua dau_vao_2b (bỏ ngẫu nhiên theo âm tiết, theo câu) vào
        encoder, chỉ vào mu (không vào bộ độ dài). Tắt cờ thì không có lớp mới, y hệt bản trước.
        Sửa đổi A (model.giong_moi_khoi.bat): decoder nhận thêm vector giọng theo cùng các quyết định bỏ (vector_giong).
        Sửa đổi C (model.do_dai.kieu = flow): loss độ dài là loss OT-CFM của bộ flow trên logw_ (MAS), nhân trong_so;
        model.do_dai.chi_train: trả loss độ dài, prior loss và loss decoder = 0 (không chạy decoder).
        H1 (model.tien_to.bat; docs/KE_HOACH_KHOA_LUAN.md mục 3.8): tt_khung [B], y_tt [B, n_feats, T] của datamodule
        (data.tien_to). Decoder nhận y_tt ở tt_khung khung đầu làm mel cho sẵn (_mel_cho_san), audio mẫu của encoder cắt
        trong vùng đó; loss decoder và prior loss không tính trên vùng đó. MAS, loss độ dài vẫn trên cả câu. Không truyền
        tt_khung, y_tt (val, mô hình cũ) thì y hệt bản trước; mô hình có H1 khi đó nhận mel cho sẵn bằng 0.
        Bước Z3 (model.tla_sa.bat): khi có muc_tieu_giong [B, kenh] (data.muc_tieu_giong, chỉ tập train), trả thêm phần tử
        thứ năm tla_loss = he_so * loss căn chỉnh giọng (CanChinhGiong); không có thì trả 4 phần tử như cũ.
        """
        c = self.audio_mau_cfg
        trong_tt = None
        if tt_khung is not None or y_tt is not None:  # overlay dự án, H1: mel cho sẵn
            cond, trong_tt, audio_mau_ngoai, co_ngoai = self._mel_cho_san(y, y_lengths, tt_khung, y_tt, audio_mau_ngoai,
                                                                          co_ngoai)
        audio_mau = audio_mau_mask = ngoai = None
        if c.bat:
            if out_size is not None:
                raise ValueError("audio_mau.bat chưa hỗ trợ out_size")
            audio_mau, du_dai, bat_dau = self._cat_audio_mau(y, y_lengths)
            dai_am = None  # overlay dự án, bước 2 (audio mẫu dài): số khung dùng của từng mẫu; None = mọi mẫu so_khung
            if audio_mau_ngoai is not None:  # overlay dự án, P3: audio mẫu ngoài thay đoạn cắt trong câu
                if co_ngoai is None or audio_mau_ngoai.shape[1] != self.n_feats or (
                        am_ngoai_len is None and audio_mau_ngoai.shape[-1] != c.so_khung):
                    raise ValueError(f"audio_mau_ngoai {tuple(audio_mau_ngoai.shape)}: cần [B, {self.n_feats}, "
                                     f"{c.so_khung}] kèm co_ngoai [B] (hoặc độ dài bất kỳ kèm am_ngoai_len [B])")
                ngoai = co_ngoai.to(device=y.device, dtype=torch.bool)
                if am_ngoai_len is not None:  # bước 2: độ dài thay đổi, đệm 0 tới dài nhất; mặt nạ theo độ dài từng mẫu
                    dai = max(int(audio_mau_ngoai.shape[-1]), c.so_khung)
                    audio_mau = torch.nn.functional.pad(audio_mau, (0, dai - audio_mau.shape[-1]))
                    audio_mau_ngoai = torch.nn.functional.pad(audio_mau_ngoai, (0, dai - audio_mau_ngoai.shape[-1]))
                    dai_am = torch.where(ngoai, am_ngoai_len.to(device=y.device, dtype=torch.long).clamp(1, dai),
                                         torch.full_like(ngoai, c.so_khung, dtype=torch.long))
                audio_mau = torch.where(ngoai[:, None, None], audio_mau_ngoai.to(audio_mau.dtype), audio_mau)
                du_dai = du_dai | ngoai
            bo_id, bo_am, bo_mu = self._rut_bo(y.shape[0], y.device)
            if trong_tt is not None and self.tien_to_cfg.bo_giong_khi_co:  # overlay dự án, H1 buộc (mục 3.8.4)
                # Mẫu có mel cho sẵn: bỏ ID và audio mẫu ở encoder (giọng chỉ còn ở mel cho sẵn). Ghi đè SAU khi rút số
                # ngẫu nhiên, nên thứ tự rút số như khi tắt cờ.
                co_tt = trong_tt.any(dim=1)
                bo_id, bo_am = bo_id | co_tt, bo_am | co_tt
            dung_am = du_dai & ~bo_am
            if dai_am is None:
                audio_mau_mask = dung_am[:, None, None].to(y.dtype).expand(-1, 1, c.so_khung)
            else:
                khung_am = torch.arange(audio_mau.shape[-1], device=y.device)[None]
                audio_mau_mask = ((khung_am < dai_am[:, None]) & dung_am[:, None]).to(y.dtype)[:, None, :]
            spks = torch.where(bo_id, torch.full_like(spks, c.id_rong), spks)
        elif audio_mau_ngoai is not None:
            raise ValueError("audio mẫu ngoài cần model.audio_mau.bat: true")

        if self.n_spks > 1:
            # Get speaker embedding
            spks = self.spk_emb(spks)
        bo_sv = None
        if sv is not None:  # overlay dự án, bước 2: vector người nói (bỏ ngẫu nhiên p_bo khi train)
            n = y.shape[0]
            bo_sv = (torch.rand(n, device=y.device) < self.vector_ngoai_cfg.p_bo) if self.training else \
                torch.zeros(n, dtype=torch.bool, device=y.device)
            spks = self.them_vector_ngoai(spks, sv, bo_sv)

        # Get encoder_outputs `mu_x` and log-scaled token durations `logw`
        mu_x, logw, x_mask, ra_audio_mau = self.encoder(x, x_lengths, spks, audio_mau, audio_mau_mask,
                                                        nhan_2b=self.dau_vao_2b(nhan, co_nhan, tu))  # overlay dự án, 2b
        y_max_length = y.shape[-1]

        y_mask = sequence_mask(y_lengths, y_max_length).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
        loss_mask = None
        if c.bat:
            khung = torch.arange(y_max_length, device=y.device)[None]
            che = dung_am if ngoai is None else dung_am & ~ngoai  # audio mẫu ngoài không nằm trong câu: không che loss
            trong_doan = (khung >= bat_dau[:, None]) & (khung < bat_dau[:, None] + c.so_khung) & che[:, None]
            loss_mask = y_mask * (~trong_doan).unsqueeze(1).to(y_mask)
            self.audio_mau_lan_cuoi = {
                "du_dai": du_dai, "bat_dau": bat_dau, "dung_audio_mau": dung_am,
                "bo_id": bo_id, "bo_audio_mau": bo_am, "bo_mu": bo_mu, "loss_mask": loss_mask.detach(),
                "ngoai": ngoai if ngoai is not None else torch.zeros_like(du_dai),
            }
        if c.bat and bo_sv is not None:
            self.audio_mau_lan_cuoi["bo_sv"] = bo_sv
        if c.bat and dai_am is not None:
            self.audio_mau_lan_cuoi["dai_am"] = dai_am
        if trong_tt is not None:  # overlay dự án, H1: không tính loss decoder, prior trên vùng mel cho sẵn
            loss_mask = (y_mask if loss_mask is None else loss_mask) * (~trong_tt).unsqueeze(1).to(y_mask.dtype)
            if c.bat:
                self.audio_mau_lan_cuoi.update(loss_mask=loss_mask.detach(), trong_tt=trong_tt)

        if self.use_precomputed_durations:
            attn = generate_path(durations.squeeze(1), attn_mask.squeeze(1))
        else:
            # Use MAS to find most likely alignment `attn` between text and mel-spectrogram
            with torch.no_grad():
                const = -0.5 * math.log(2 * math.pi) * self.n_feats
                factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
                y_square = torch.matmul(factor.transpose(1, 2), y**2)
                y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
                mu_square = torch.sum(factor * (mu_x**2), 1).unsqueeze(-1)
                log_prior = y_square - y_mu_double + mu_square + const

                attn = monotonic_align.maximum_path(log_prior, attn_mask.squeeze(1))
                attn = attn.detach()  # b, t_text, T_mel

        # Compute loss between predicted log-scaled durations and those obtained from MAS
        # refered to as prior loss in the paper
        logw_ = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * x_mask
        if self.do_dai_cfg.flow:  # overlay dự án, sửa đổi C: logw là h (encoder đã tách gradient) của bộ độ dài flow
            dur_loss = self.encoder.proj_w_flow.compute_loss(x1=logw_, mask=x_mask, mu=logw, loss_mask=x_mask)[0]
            dur_loss = dur_loss * self.do_dai_cfg.trong_so
            if self.do_dai_cfg.chi_train:  # mô hình nền đóng băng: không cần decoder, prior loss
                khong = torch.zeros((), device=dur_loss.device, dtype=dur_loss.dtype)
                return dur_loss, khong, khong, attn
        else:
            dur_loss = duration_loss(logw, logw_, x_lengths)

        # Cut a small segment of mel-spectrogram in order to increase batch size
        #   - "Hack" taken from Grad-TTS, in case of Grad-TTS, we cannot train batch size 32 on a 24GB GPU without it
        #   - Do not need this hack for Matcha-TTS, but it works with it as well
        if not isinstance(out_size, type(None)):
            max_offset = (y_lengths - out_size).clamp(0)
            offset_ranges = list(zip([0] * max_offset.shape[0], max_offset.cpu().numpy()))
            out_offset = torch.LongTensor(
                [torch.tensor(random.choice(range(start, end)) if end > start else 0) for start, end in offset_ranges]
            ).to(y_lengths)
            attn_cut = torch.zeros(attn.shape[0], attn.shape[1], out_size, dtype=attn.dtype, device=attn.device)
            y_cut = torch.zeros(y.shape[0], self.n_feats, out_size, dtype=y.dtype, device=y.device)

            y_cut_lengths = []
            for i, (y_, out_offset_) in enumerate(zip(y, out_offset)):
                y_cut_length = out_size + (y_lengths[i] - out_size).clamp(None, 0)
                y_cut_lengths.append(y_cut_length)
                cut_lower, cut_upper = out_offset_, out_offset_ + y_cut_length
                y_cut[i, :, :y_cut_length] = y_[:, cut_lower:cut_upper]
                attn_cut[i, :, :y_cut_length] = attn[i, :, cut_lower:cut_upper]

            y_cut_lengths = torch.LongTensor(y_cut_lengths)
            y_cut_mask = sequence_mask(y_cut_lengths).unsqueeze(1).to(y_mask)

            attn = attn_cut
            y = y_cut
            y_mask = y_cut_mask

        # Align encoded text with mel-spectrogram and get mu_y segment
        mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2))
        mu_y = mu_y.transpose(1, 2)

        # Compute loss of the decoder
        gom = muc_tieu_giong is not None  # overlay dự án, bước Z3: loss căn chỉnh giọng
        if gom and (self.tla is None or not c.bat):
            raise ValueError("có muc_tieu_giong nhưng mô hình không bật model.tla_sa (cần cả model.audio_mau.bat)")
        if c.bat:
            mu_dec = mu_y * (~bo_mu).to(mu_y.dtype)[:, None, None]  # bỏ mu: đầu vào mu của decoder thành 0
            giong = self.vector_giong(spks, ra_audio_mau, bo_mu)  # sửa đổi A; None khi tắt cờ
            ra_dec = self.decoder.compute_loss(
                x1=y, mask=y_mask, mu=mu_dec, spks=spks, cond=cond, loss_mask=loss_mask, giong=giong,
                **({"gom": True} if gom else {})
            )
            diff_loss = ra_dec[0]
        else:
            kw_tt = {} if loss_mask is None else {"loss_mask": loss_mask}  # H1 không có nhánh audio mẫu; None: như mã gốc
            diff_loss, _ = self.decoder.compute_loss(x1=y, mask=y_mask, mu=mu_y, spks=spks, cond=cond, **kw_tt)

        if self.prior_loss:
            m = y_mask if loss_mask is None else loss_mask  # prior loss dùng mu thật, kể cả khi decoder bị bỏ mu
            prior_loss = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * m)
            prior_loss = prior_loss / (torch.sum(m) * self.n_feats)
        else:
            prior_loss = 0

        if gom:  # bước Z3: đặc trưng của đúng lần gọi decoder ở trên, đích là vector giọng của chính câu
            if tuple(muc_tieu_giong.shape) != (y.shape[0], self.tla_sa_cfg.kenh):
                raise ValueError(f"muc_tieu_giong {tuple(muc_tieu_giong.shape)}: cần [{y.shape[0]}, {self.tla_sa_cfg.kenh}]")
            tla_loss, self.tla_trong_so_lan_cuoi = self.tla(ra_dec[2], ra_dec[3], muc_tieu_giong.to(y.device),
                                                            self.tla_sa_cfg.alpha)
            return dur_loss, prior_loss, diff_loss, attn, self.tla_sa_cfg.he_so * tla_loss
        return dur_loss, prior_loss, diff_loss, attn

# Overlay dự án (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, P3 và 2b), sửa từ Matcha-TTS @ bd4d90d. Hai phần thêm, mặc định tắt:
#   so_khung_audio_mau: dòng filelist có cột 4 "<wav gốc>#<mẫu đầu>-<mẫu cuối>" (đoạn ngắn của P3,
#     matcha_prep/cat_doan_ngan.py) thì audio mẫu là so_khung khung cắt ngẫu nhiên trong vùng đó của clip gốc (batch:
#     audio_mau_ngoai, co_ngoai). MatchaTTS.forward dùng đoạn này thay cho đoạn cắt trong chính câu và không che loss.
#   nhan_2b: nhan.tsv của tools_vi/nhan_2b.py. Mỗi ký hiệu (sau intersperse) nằm trong phần âm của từ IPA thứ k nhận nhãn
#     của từ k (batch: nhan [B, 3, T_x] = mức, dải, năng lượng; co_nhan [B, T_x]; tu [B, T_x] = k, -1 ngoài từ). Dấu cách,
#     dấu câu và hai ký hiệu trống ở hai đầu từ không có nhãn. Dòng không có trong nhan.tsv (PhoAudiobook) và âm tiết bị để
#     trống ("nan"): co_nhan = 0.
# Không đặt hai khóa này (mọi config cũ): đọc dữ liệu và batch y hệt mã gốc (cột 4 bị bỏ qua như mã gốc). Lấy ngẫu nhiên
# bằng module random (mỗi worker được PyTorch seed riêng), không đụng RNG của torch.
# H1 và H3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8), chỉ ở tập train, mặc định tắt:
#   tien_to: mỗi mẫu một trong ba chế độ — không có mel cho sẵn (p_khong); ghép hai câu của CÙNG người, câu đầu là mel cho
#     sẵn (p_cap trong phần còn lại; cần nhãn người nói); đoạn đầu của chính câu (còn lại, hoặc khi không ghép được). Batch
#     thêm tt_khung [B] (số khung đầu là mel cho sẵn, 0 = không) và y_tt [B, n_feats, T] (mel dùng cho vùng đó).
#   tang_cuong: tăng cường audio của vùng cho sẵn (matcha/data/tang_cuong.py); y vẫn là mel sạch.
# Bước 2 của lộ trình 07/12/2026 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4), chỉ ở tập train, mặc định tắt, cần nhãn người nói:
#   vector_ngoai: mỗi mẫu kèm vector người nói (x-vector, tools_vi/trich_xvector.py) của một câu KHÁC của cùng người, như
#     lúc dùng thật (audio mẫu là câu khác). Batch thêm sv [B, kenh].
#   audio_mau_dai: với xác suất p, audio mẫu của encoder là một đoạn dài ngẫu nhiên khung_min..khung_max (3–10 s) cắt trong
#     một câu KHÁC của cùng người, thay cho đoạn 3 s trong chính câu (batch: audio_mau_ngoai [B, n_feats, dài nhất],
#     co_ngoai, am_ngoai_len [B]); MatchaTTS.forward không che loss khi dùng đoạn ngoài.
# Bước Z3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4, loss căn chỉnh giọng TLA-SA), chỉ ở tập train, mặc định tắt:
#   muc_tieu_giong: mỗi mẫu kèm vector giọng của CHÍNH câu đó (tools_vi/trich_xvector.py --nguon ...), làm đích của loss
#     căn chỉnh giọng (không vào mô hình như đầu vào). Batch thêm muc_tieu_giong [B, kenh].
import csv
import os
import random
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torchaudio as ta
from lightning import LightningDataModule
from torch.utils.data.dataloader import DataLoader

from matcha.data.tang_cuong import TangCuong
from matcha.text import text_to_sequence
from matcha.utils.audio import mel_spectrogram
from matcha.utils.model import fix_len_compatibility, normalize
from matcha.utils.utils import intersperse

# = tools_vi/synth_checkpoints.KHONG_PHAI_AM (DAU_KET | DAU_PHAY | ...): ký tự ở hai đầu từ IPA không phải âm. Viết lại ở đây
# để datamodule không nhập tools_vi; tools_vi/kiem_thu_p3.py kiểm vung_am trùng tu_ipa trên mọi dòng có nhãn.
KHONG_PHAI_AM = frozenset(".!?…") | frozenset(",;:—") | frozenset(" \"«»“”¡¿")
COT_2B = ("muc", "dai", "nang_luong")


@dataclass(frozen=True)
class CauHinhTienToDuLieu:
    """Khối data.tien_to (H1, docs/KE_HOACH_KHOA_LUAN.md mục 3.8). Số khung ở 22 050 Hz, hop 256 (86 khung = 1 s)."""

    bat: bool = False
    p_khong: float = 0.5            # mẫu không có mel cho sẵn (mô hình vẫn chạy không audio mẫu; CFG dùng được)
    p_cap: float = 0.5              # trong các mẫu còn lại: ghép hai câu cùng người (giống lúc dùng: audio mẫu là câu khác)
    ti_le: tuple = (0.2, 0.5)       # chế độ đoạn đầu: độ dài vùng cho sẵn = tỉ lệ ngẫu nhiên này của câu
    khung_toi_thieu: int = 259      # vùng cho sẵn >= 3 s (= model.audio_mau.so_khung: encoder cắt audio mẫu trong vùng này)
    khung_dich_toi_thieu: int = 172  # phần cần sinh (tính loss) >= 2 s
    khung_toi_da: int = 2154        # chế độ ghép: tổng hai câu <= 25 s (câu PhoAudiobook dài 10–15 s, nên 20 s không ghép được)
    so_lan_thu_cap: int = 8         # số lần thử tìm câu ghép trước khi chuyển sang chế độ đoạn đầu

    @classmethod
    def tu(cls, cfg):
        """dict/DictConfig -> cấu hình; None hoặc bat: false -> None (tắt)."""
        if cfg is None:
            return None
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"data.tien_to: khóa không biết {la}")
        if "ti_le" in d:
            d["ti_le"] = tuple(float(v) for v in d["ti_le"])
        c = cls(**d)
        if not c.bat:
            return None
        if not (0.0 <= c.p_khong <= 1.0 and 0.0 <= c.p_cap <= 1.0):
            raise ValueError(f"data.tien_to: p_khong {c.p_khong}, p_cap {c.p_cap} phải trong [0, 1]")
        if len(c.ti_le) != 2 or not 0.0 < c.ti_le[0] <= c.ti_le[1] < 1.0:
            raise ValueError(f"data.tien_to.ti_le {c.ti_le}: cần 0 < thấp <= cao < 1")
        if c.khung_toi_thieu < 1 or c.khung_dich_toi_thieu < 1 or c.so_lan_thu_cap < 1:
            raise ValueError("data.tien_to: khung_toi_thieu, khung_dich_toi_thieu, so_lan_thu_cap phải >= 1")
        if c.khung_toi_da < c.khung_toi_thieu + c.khung_dich_toi_thieu:
            raise ValueError(f"data.tien_to.khung_toi_da {c.khung_toi_da} < khung_toi_thieu + khung_dich_toi_thieu")
        return c


@dataclass(frozen=True)
class CauHinhVectorNgoaiDuLieu:
    """Khối data.vector_ngoai (bước 2): tep = ma trận vector [N, kenh] (.npy), chi_muc = TSV cột wav, hang (đường dẫn wav
    đúng như cột 1 của filelist)."""

    bat: bool = False
    tep: str = ""
    chi_muc: str = ""

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return None
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"data.vector_ngoai: khóa không biết {la}")
        c = cls(**d)
        if not c.bat:
            return None
        if not c.tep or not c.chi_muc:
            raise ValueError("data.vector_ngoai: cần tep (.npy) và chi_muc (.tsv)")
        return c


@dataclass(frozen=True)
class CauHinhMucTieuGiong:
    """Khối data.muc_tieu_giong (bước Z3): tep = ma trận vector [N, kenh] (.npy), chi_muc = TSV cột wav, hang (đường dẫn
    wav đúng như cột 1 của filelist), như data.vector_ngoai; nhưng mỗi mẫu nhận vector của chính câu đó."""

    bat: bool = False
    tep: str = ""
    chi_muc: str = ""

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return None
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"data.muc_tieu_giong: khóa không biết {la}")
        c = cls(**d)
        if not c.bat:
            return None
        if not c.tep or not c.chi_muc:
            raise ValueError("data.muc_tieu_giong: cần tep (.npy) và chi_muc (.tsv)")
        return c


@dataclass(frozen=True)
class CauHinhAudioMauDai:
    """Khối data.audio_mau_dai (bước 2): p = xác suất dùng đoạn dài cắt từ câu khác cùng người; khung_min..khung_max = độ dài
    đoạn (86 khung = 1 s; 259..861 = 3–10 s). Câu khác ngắn hơn khung_min thì lấy cả câu."""

    bat: bool = False
    p: float = 0.5
    khung_min: int = 259
    khung_max: int = 861

    @classmethod
    def tu(cls, cfg):
        if cfg is None:
            return None
        d = {k: cfg[k] for k in cfg}
        la = sorted(set(d) - {f.name for f in fields(cls)})
        if la:
            raise ValueError(f"data.audio_mau_dai: khóa không biết {la}")
        c = cls(**d)
        if not c.bat:
            return None
        if not 0.0 <= c.p <= 1.0 or not 1 <= c.khung_min <= c.khung_max:
            raise ValueError(f"data.audio_mau_dai: p {c.p} phải trong [0, 1], cần 1 <= khung_min {c.khung_min} <= khung_max "
                             f"{c.khung_max}")
        return c


def parse_filelist(filelist_path, split_char="|"):
    with open(filelist_path, encoding="utf-8") as f:
        filepaths_and_text = [line.strip().split(split_char) for line in f]
    return filepaths_and_text


def vung_am(ipa: str) -> list[tuple[int, int]]:
    """[(p0, p1)) phần âm của từng từ IPA (các từ cách nhau MỘT dấu cách), như tools_vi/synth_checkpoints.tu_ipa."""
    out, i = [], 0
    for w in ipa.split(" "):
        p0, p1 = i, i + len(w)
        while p0 < p1 and ipa[p0] in KHONG_PHAI_AM:
            p0 += 1
        while p1 > p0 and ipa[p1 - 1] in KHONG_PHAI_AM:
            p1 -= 1
        out.append((p0, p1))
        i += len(w) + 1
    return out


def doc_nhan_2b(path) -> dict[str, np.ndarray]:
    """nhan.tsv -> {wav: float32 [3, số từ]} (NaN = âm tiết để trống)."""
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            a = np.array([[float(v) for v in r[k].split()] for k in COT_2B], dtype=np.float32)
            if a.shape[1] != int(r["so_tu"]):
                raise ValueError(f"{path}: {r['wav']} có {a.shape[1]} giá trị, so_tu {r['so_tu']}")
            out[r["wav"]] = a
    return out


def nhan_ky_hieu(ipa: str, gia_tri: np.ndarray, so_ky_hieu: int):
    """Nhãn theo từ -> theo ký hiệu đã intersperse (ký tự IPA thứ p là ký hiệu 2p + 1). Trả (nhan [3, T] 0 khi trống,
    co_nhan [T], tu [T] long)."""
    vung = vung_am(ipa)
    if len(vung) != gia_tri.shape[1]:
        raise ValueError(f"{len(vung)} từ IPA nhưng {gia_tri.shape[1]} nhãn: {ipa[:80]!r}")
    if so_ky_hieu != 2 * len(ipa) + 1:
        raise ValueError(f"{so_ky_hieu} ký hiệu, cần 2 x {len(ipa)} + 1 (cleaner phải giữ nguyên IPA, add_blank: True)")
    nhan = torch.zeros(3, so_ky_hieu)
    co = torch.zeros(so_ky_hieu)
    tu = torch.full((so_ky_hieu,), -1, dtype=torch.long)
    for k, (p0, p1) in enumerate(vung):
        if p1 <= p0:
            continue
        tu[2 * p0 + 1: 2 * p1] = k
        if not np.isnan(gia_tri[:, k]).any():
            nhan[:, 2 * p0 + 1: 2 * p1] = torch.from_numpy(gia_tri[:, k]).view(3, 1)
            co[2 * p0 + 1: 2 * p1] = 1.0
    return nhan, co, tu


class TextMelDataModule(LightningDataModule):
    def __init__(  # pylint: disable=unused-argument
        self,
        name,
        train_filelist_path,
        valid_filelist_path,
        batch_size,
        num_workers,
        pin_memory,
        cleaners,
        add_blank,
        n_spks,
        n_fft,
        n_feats,
        sample_rate,
        hop_length,
        win_length,
        f_min,
        f_max,
        data_statistics,
        seed,
        load_durations,
        so_khung_audio_mau=None,
        nhan_2b=None,
        tien_to=None,
        tang_cuong=None,
        vector_ngoai=None,
        audio_mau_dai=None,
        muc_tieu_giong=None,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

    def _tao(self, filelist_path, train=False):
        # overlay dự án, H1/H3: mel cho sẵn và tăng cường chỉ ở tập train; val giữ như cũ để loss val so được với lần trước
        kw = {"tien_to": self.hparams.tien_to, "tang_cuong": self.hparams.tang_cuong,
              "vector_ngoai": self.hparams.vector_ngoai, "audio_mau_dai": self.hparams.audio_mau_dai,
              "muc_tieu_giong": self.hparams.muc_tieu_giong} if train else {}
        return TextMelDataset(
            filelist_path,
            self.hparams.n_spks,
            self.hparams.cleaners,
            self.hparams.add_blank,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.load_durations,
            so_khung_audio_mau=self.hparams.so_khung_audio_mau,
            nhan_2b=self.hparams.nhan_2b,
            **kw,
        )

    def setup(self, stage: Optional[str] = None):  # pylint: disable=unused-argument
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning with both `trainer.fit()` and `trainer.test()`, so be
        careful not to execute things like random split twice!
        """
        # load and split datasets only if not loaded already

        self.trainset = self._tao(self.hparams.train_filelist_path, train=True)  # pylint: disable=attribute-defined-outside-init
        self.validset = self._tao(self.hparams.valid_filelist_path)  # pylint: disable=attribute-defined-outside-init

    def train_dataloader(self):
        return DataLoader(
            dataset=self.trainset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=TextMelBatchCollate(self.hparams.n_spks),
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.validset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=TextMelBatchCollate(self.hparams.n_spks),
        )

    def teardown(self, stage: Optional[str] = None):
        """Clean up after fit or test."""
        pass  # pylint: disable=unnecessary-pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass  # pylint: disable=unnecessary-pass


class TextMelDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        filelist_path,
        n_spks,
        cleaners,
        add_blank=True,
        n_fft=1024,
        n_mels=80,
        sample_rate=22050,
        hop_length=256,
        win_length=1024,
        f_min=0.0,
        f_max=8000,
        data_parameters=None,
        seed=None,
        load_durations=False,
        so_khung_audio_mau=None,
        nhan_2b=None,
        tien_to=None,
        tang_cuong=None,
        vector_ngoai=None,
        audio_mau_dai=None,
        muc_tieu_giong=None,
    ):
        self.filepaths_and_text = parse_filelist(filelist_path)
        self.n_spks = n_spks
        self.cleaners = cleaners
        self.add_blank = add_blank
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.load_durations = load_durations
        # overlay dự án: audio mẫu ngoài (P3) và nhãn 2b; None = tắt, y hệt mã gốc
        self.so_khung_audio_mau = int(so_khung_audio_mau) if so_khung_audio_mau else None
        self.nhan_2b = doc_nhan_2b(nhan_2b) if nhan_2b else None
        if self.nhan_2b is not None and not add_blank:
            raise ValueError("nhan_2b cần add_blank: True (ký tự IPA thứ p là ký hiệu 2p + 1)")
        if self.so_khung_audio_mau is not None and n_fft - hop_length < 0:
            raise ValueError("so_khung_audio_mau cần n_fft >= hop_length")

        # overlay dự án, H1/H3: mel cho sẵn và tăng cường; None = tắt, y hệt mã gốc
        self.tien_to = CauHinhTienToDuLieu.tu(tien_to)
        self.tang_cuong = TangCuong.tu(tang_cuong, sample_rate)
        if self.tang_cuong is not None and self.tien_to is None:
            raise ValueError("data.tang_cuong chỉ dùng cùng data.tien_to (tăng cường chỉ trên audio mẫu đặt trước)")
        if self.tien_to is not None and (load_durations or self.so_khung_audio_mau is not None or self.nhan_2b is not None):
            raise ValueError("data.tien_to không dùng chung với load_durations, so_khung_audio_mau (P3) hay nhan_2b")
        # overlay dự án, bước 2: vector người nói, audio mẫu dài (đầu file); None = tắt, y hệt mã gốc
        self.vector_ngoai = CauHinhVectorNgoaiDuLieu.tu(vector_ngoai)
        self.audio_mau_dai = CauHinhAudioMauDai.tu(audio_mau_dai)
        if (self.vector_ngoai is not None or self.audio_mau_dai is not None) and (n_spks <= 1 or self.tien_to is not None):
            raise ValueError("data.vector_ngoai, data.audio_mau_dai cần nhãn người nói và không dùng chung với data.tien_to")
        if self.audio_mau_dai is not None and self.so_khung_audio_mau is not None:
            raise ValueError("data.audio_mau_dai không dùng chung với so_khung_audio_mau (P3)")
        # overlay dự án, bước Z3: vector giọng của chính câu (đích của loss căn chỉnh giọng); None = tắt, y hệt mã gốc
        self.muc_tieu_giong = CauHinhMucTieuGiong.tu(muc_tieu_giong)
        if self.muc_tieu_giong is not None and self.tien_to is not None:
            raise ValueError("data.muc_tieu_giong không dùng chung với data.tien_to")

        if data_parameters is not None:
            self.data_parameters = data_parameters
        else:
            self.data_parameters = {"mel_mean": 0, "mel_std": 1}
        random.seed(seed)
        random.shuffle(self.filepaths_and_text)
        self._theo_nguoi = self._khung_uoc = None
        if self.tien_to is not None and self.tien_to.p_cap > 0:
            if self.n_spks <= 1:
                raise ValueError("data.tien_to.p_cap > 0 (ghép hai câu cùng người) cần nhãn người nói (n_spks > 1)")
            self._theo_nguoi, self._khung_uoc = self._lap_chi_muc()
        self._sv_bang = self._sv_hang = None
        if self.vector_ngoai is not None or self.audio_mau_dai is not None:  # bước 2: chỉ số câu theo người
            self._theo_nguoi = defaultdict(list)
            for i, r in enumerate(self.filepaths_and_text):
                self._theo_nguoi[int(r[1])].append(i)
            self._theo_nguoi = dict(self._theo_nguoi)
        if self.vector_ngoai is not None:
            self._sv_bang = np.load(self.vector_ngoai.tep, mmap_mode="r")
            with open(self.vector_ngoai.chi_muc, encoding="utf-8", newline="") as fh:
                self._sv_hang = {r["wav"]: int(r["hang"]) for r in csv.DictReader(fh, delimiter="\t")}
            thieu = [r[0] for r in self.filepaths_and_text if r[0] not in self._sv_hang]
            if thieu:
                raise ValueError(f"data.vector_ngoai: {len(thieu)} câu không có vector trong {self.vector_ngoai.chi_muc}, ví "
                                 f"dụ {thieu[:2]} (chạy tools_vi/trich_xvector.py trên đúng filelist)")
        self._mt_bang = self._mt_hang = None
        if self.muc_tieu_giong is not None:  # bước Z3
            self._mt_bang = np.load(self.muc_tieu_giong.tep, mmap_mode="r")
            with open(self.muc_tieu_giong.chi_muc, encoding="utf-8", newline="") as fh:
                self._mt_hang = {r["wav"]: int(r["hang"]) for r in csv.DictReader(fh, delimiter="\t")}
            thieu = [r[0] for r in self.filepaths_and_text if r[0] not in self._mt_hang]
            if thieu:
                raise ValueError(f"data.muc_tieu_giong: {len(thieu)} câu không có vector trong {self.muc_tieu_giong.chi_muc}, "
                                 f"ví dụ {thieu[:2]} (chạy tools_vi/trich_xvector.py trên đúng filelist)")

    def _lap_chi_muc(self):
        """H1: chỉ số các câu của từng người, và số khung ƯỚC của từng câu từ cỡ file (không đọc audio: hàng trăm nghìn
        file). Số byte mỗi mẫu và cỡ phần đầu file lấy từ file đầu tiên (dữ liệu dựng bằng cùng một script, PCM cùng kiểu);
        sai số vài khung không quan trọng vì đây chỉ để chọn câu ghép, độ dài thật được kiểm lại sau khi đọc."""
        theo = defaultdict(list)
        f0 = self.filepaths_and_text[0][0]
        info = ta.info(f0)
        byte_mau = max(1, int(info.bits_per_sample) // 8) * int(info.num_channels)
        dau_file = os.path.getsize(f0) - int(info.num_frames) * byte_mau
        khung = []
        for i, r in enumerate(self.filepaths_and_text):
            theo[int(r[1])].append(i)
            khung.append(max(0, os.path.getsize(r[0]) - dau_file) // byte_mau // self.hop_length)
        return dict(theo), khung

    def get_datapoint(self, filepath_and_text, index=None):
        if self.tien_to is not None:  # overlay dự án, H1: đường riêng; tắt thì đi đúng đường mã gốc bên dưới
            return self._diem_tien_to(filepath_and_text, index)
        if self.n_spks > 1:
            filepath, spk, text = (
                filepath_and_text[0],
                int(filepath_and_text[1]),
                filepath_and_text[2],
            )
        else:
            filepath, text = filepath_and_text[0], filepath_and_text[1]
            spk = None

        text, cleaned_text = self.get_text(text, add_blank=self.add_blank)
        mel = self.get_mel(filepath)

        durations = self.get_durations(filepath, text) if self.load_durations else None

        out = {"x": text, "y": mel, "spk": spk, "filepath": filepath, "x_text": cleaned_text, "durations": durations}
        # overlay dự án: cột sau văn bản (cột 4 khi nhiều giọng) có dạng <wav gốc>#<a>-<b>
        i_ngoai = 3 if self.n_spks > 1 else 2
        cot_ngoai = filepath_and_text[i_ngoai] if len(filepath_and_text) > i_ngoai else ""
        if self.so_khung_audio_mau is not None and cot_ngoai:
            out["audio_mau_ngoai"] = self.get_audio_mau_ngoai(cot_ngoai)
        if self.nhan_2b is not None and filepath in self.nhan_2b:
            out["nhan"], out["co_nhan"], out["tu"] = nhan_ky_hieu(cleaned_text, self.nhan_2b[filepath], len(text))
        if self.muc_tieu_giong is not None:  # bước Z3: vector giọng của chính câu này (đích của loss căn chỉnh giọng)
            out["muc_tieu_giong"] = torch.from_numpy(np.asarray(self._mt_bang[self._mt_hang[filepath]], dtype=np.float32))
        if index is not None and self.vector_ngoai is not None:  # bước 2: vector của một câu khác cùng người
            j = self._cau_khac(index, spk)
            out["sv"] = torch.from_numpy(np.asarray(self._sv_bang[self._sv_hang[self.filepaths_and_text[j][0]]],
                                                    dtype=np.float32))
        if index is not None and self.audio_mau_dai is not None and random.random() < self.audio_mau_dai.p:
            j = self._cau_khac(index, spk)
            if j != index:                                     # bước 2: đoạn dài trong một câu khác cùng người
                mel_j = self.get_mel(self.filepaths_and_text[j][0])
                n, c = mel_j.shape[-1], self.audio_mau_dai
                dai = n if n < c.khung_min else random.randint(c.khung_min, min(c.khung_max, n))
                s0 = random.randint(0, n - dai)
                out["audio_mau_ngoai"], out["am_ngoai_len"] = mel_j[:, s0: s0 + dai], dai
        return out

    def _cau_khac(self, index, spk):
        """Bước 2: chỉ số một câu KHÁC của cùng người (chính câu đó nếu người chỉ có một câu)."""
        ds = self._theo_nguoi.get(int(spk), [index])
        if len(ds) < 2:
            return index
        j = index
        while j == index:
            j = random.choice(ds)
        return j

    def _diem_tien_to(self, r, index):
        """H1: một mẫu kèm chế độ mel cho sẵn (đầu file). Thêm khóa tt_khung (int, 0 = không) và y_tt (mel tăng cường của vùng
        cho sẵn, None = dùng chính y). Chế độ ghép: x, y là của [câu A ; câu đích] (văn bản nối bằng một dấu cách), vùng cho
        sẵn là toàn bộ câu A; câu A là câu khác của cùng người, khung_toi_thieu <= độ dài A <= khung_toi_da - độ dài câu đích."""
        c = self.tien_to
        filepath = r[0]
        spk, text = (int(r[1]), r[2]) if self.n_spks > 1 else (None, r[1])
        audio = self._doc_audio(filepath)
        mel = self._mel(audio)
        dai = mel.shape[-1]
        x, x_text = self.get_text(text, add_blank=self.add_blank)
        out = {"x": x, "y": mel, "spk": spk, "filepath": filepath, "x_text": x_text, "durations": None, "tt_khung": 0,
               "y_tt": None}
        if random.random() < c.p_khong:
            return out
        if self._theo_nguoi is not None and random.random() < c.p_cap:
            j = self._chon_cau_ghep(index, spk, dai)
            if j is not None:
                rj = self.filepaths_and_text[j]
                audio_a = self._doc_audio(rj[0])
                mel_a = self._mel(audio_a)
                dai_a = mel_a.shape[-1]
                if c.khung_toi_thieu <= dai_a and dai_a + dai <= c.khung_toi_da:
                    x, x_text = self.get_text(rj[2] + " " + text, add_blank=self.add_blank)
                    y_tt = None
                    if self.tang_cuong is not None:
                        a_tc = self.tang_cuong(audio_a)
                        if a_tc is not None:
                            y_tt = torch.cat([self._mel(a_tc), mel], dim=-1)
                    out.update(x=x, x_text=x_text, y=torch.cat([mel_a, mel], dim=-1), tt_khung=dai_a, y_tt=y_tt,
                               cau_ghep=rj[0])
                    return out
        k_min, k_max = c.khung_toi_thieu, dai - c.khung_dich_toi_thieu
        if k_max < k_min:                                   # câu quá ngắn: không có mel cho sẵn
            return out
        k = min(max(int(round(random.uniform(*c.ti_le) * dai)), k_min), k_max)
        y_tt = None
        if self.tang_cuong is not None:
            a_tc = self.tang_cuong(audio)
            if a_tc is not None:
                y_tt = self._mel(a_tc)
        out.update(tt_khung=k, y_tt=y_tt)
        return out

    def _chon_cau_ghep(self, index, spk, dai):
        """Một câu khác của cùng người có độ dài ước nằm trong [khung_toi_thieu, khung_toi_da - dai]; None nếu sau
        so_lan_thu_cap lần chưa thấy."""
        c = self.tien_to
        ds = self._theo_nguoi.get(spk, [])
        if len(ds) < 2:
            return None
        for _ in range(c.so_lan_thu_cap):
            j = ds[random.randrange(len(ds))]
            if j != index and c.khung_toi_thieu <= self._khung_uoc[j] <= c.khung_toi_da - dai:
                return j
        return None

    def _doc_audio(self, filepath):
        audio, sr = ta.load(filepath)
        assert sr == self.sample_rate
        return audio

    def get_audio_mau_ngoai(self, cot: str):
        """so_khung khung mel đã chuẩn hóa, cắt ngẫu nhiên trong vùng [a, b) mẫu của wav gốc; None khi vùng quá ngắn. Chỉ
        đọc đúng phần cần: so_khung x hop mẫu, mel tính như get_mel (đệm phản xạ ở hai đầu đoạn đọc, như audio mẫu lúc
        sinh tính từ một đoạn 3 s)."""
        nguon, vung = cot.rsplit("#", 1)
        a, b = (int(v) for v in vung.split("-"))
        k = self.so_khung_audio_mau
        so_vi_tri = (b - a) // self.hop_length - k + 1
        if so_vi_tri < 1:
            return None
        bat_dau = a + random.randrange(so_vi_tri) * self.hop_length
        audio, sr = ta.load(nguon, frame_offset=bat_dau, num_frames=k * self.hop_length)
        assert sr == self.sample_rate
        if audio.shape[-1] != k * self.hop_length:
            raise ValueError(f"{nguon}: đọc được {audio.shape[-1]} mẫu từ {bat_dau}, cần {k * self.hop_length} (vùng {vung})")
        mel = self._mel(audio)
        if mel.shape[-1] != k:
            raise ValueError(f"audio mẫu ngoài {mel.shape[-1]} khung, cần {k}")
        return mel

    def get_durations(self, filepath, text):
        filepath = Path(filepath)
        data_dir, name = filepath.parent.parent, filepath.stem

        try:
            dur_loc = data_dir / "durations" / f"{name}.npy"
            durs = torch.from_numpy(np.load(dur_loc).astype(int))

        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Tried loading the durations but durations didn't exist at {dur_loc}, make sure you've generate the durations first using: python matcha/utils/get_durations_from_trained_model.py \n"
            ) from e

        assert len(durs) == len(text), f"Length of durations {len(durs)} and text {len(text)} do not match"

        return durs

    def _mel(self, audio):
        mel = mel_spectrogram(
            audio,
            self.n_fft,
            self.n_mels,
            self.sample_rate,
            self.hop_length,
            self.win_length,
            self.f_min,
            self.f_max,
            center=False,
        ).squeeze()
        return normalize(mel, self.data_parameters["mel_mean"], self.data_parameters["mel_std"])

    def get_mel(self, filepath):
        audio, sr = ta.load(filepath)
        assert sr == self.sample_rate
        return self._mel(audio)

    def get_text(self, text, add_blank=True):
        text_norm, cleaned_text = text_to_sequence(text, self.cleaners)
        if self.add_blank:
            text_norm = intersperse(text_norm, 0)
        text_norm = torch.IntTensor(text_norm)
        return text_norm, cleaned_text

    def __getitem__(self, index):
        datapoint = self.get_datapoint(self.filepaths_and_text[index], index)
        return datapoint

    def __len__(self):
        return len(self.filepaths_and_text)


class TextMelBatchCollate:
    def __init__(self, n_spks):
        self.n_spks = n_spks

    def __call__(self, batch):
        B = len(batch)
        y_max_length = max([item["y"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        y_max_length = fix_len_compatibility(y_max_length)
        x_max_length = max([item["x"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        n_feats = batch[0]["y"].shape[-2]

        y = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
        x = torch.zeros((B, x_max_length), dtype=torch.long)
        durations = torch.zeros((B, x_max_length), dtype=torch.long)

        y_lengths, x_lengths = [], []
        spks = []
        filepaths, x_texts = [], []
        for i, item in enumerate(batch):
            y_, x_ = item["y"], item["x"]
            y_lengths.append(y_.shape[-1])
            x_lengths.append(x_.shape[-1])
            y[i, :, : y_.shape[-1]] = y_
            x[i, : x_.shape[-1]] = x_
            spks.append(item["spk"])
            filepaths.append(item["filepath"])
            x_texts.append(item["x_text"])
            if item["durations"] is not None:
                durations[i, : item["durations"].shape[-1]] = item["durations"]

        y_lengths = torch.tensor(y_lengths, dtype=torch.long)
        x_lengths = torch.tensor(x_lengths, dtype=torch.long)
        spks = torch.tensor(spks, dtype=torch.long) if self.n_spks > 1 else None

        out = {
            "x": x,
            "x_lengths": x_lengths,
            "y": y,
            "y_lengths": y_lengths,
            "spks": spks,
            "filepaths": filepaths,
            "x_texts": x_texts,
            "durations": durations if not torch.eq(durations, 0).all() else None,
        }
        # overlay dự án: chỉ thêm khóa khi có mẫu dùng tới, nên batch của dữ liệu cũ y hệt mã gốc
        ngoai = [item.get("audio_mau_ngoai") for item in batch]
        if any(a is not None for a in ngoai):
            bien_dai = any("am_ngoai_len" in item for item in batch)    # bước 2: audio mẫu dài, độ dài thay đổi
            k = max(a.shape[-1] for a in ngoai if a is not None) if bien_dai else \
                next(a for a in ngoai if a is not None).shape[-1]
            out["audio_mau_ngoai"] = torch.zeros((B, n_feats, k), dtype=torch.float32)
            out["co_ngoai"] = torch.zeros(B, dtype=torch.bool)
            if bien_dai:
                out["am_ngoai_len"] = torch.zeros(B, dtype=torch.long)
            for i, a in enumerate(ngoai):
                if a is not None:
                    out["audio_mau_ngoai"][i, :, : a.shape[-1]] = a
                    out["co_ngoai"][i] = True
                    if bien_dai:
                        out["am_ngoai_len"][i] = a.shape[-1]
        if any(item.get("muc_tieu_giong") is not None for item in batch):  # bước Z3: mọi mẫu train đều có
            out["muc_tieu_giong"] = torch.stack([item["muc_tieu_giong"] for item in batch])
        if any(item.get("sv") is not None for item in batch):         # bước 2: vector người nói
            d = next(item["sv"] for item in batch if item.get("sv") is not None).shape[-1]
            out["sv"] = torch.stack([item["sv"] if item.get("sv") is not None else torch.zeros(d) for item in batch])
        if any(item.get("nhan") is not None for item in batch):
            out["nhan"] = torch.zeros((B, 3, x_max_length), dtype=torch.float32)
            out["co_nhan"] = torch.zeros((B, x_max_length), dtype=torch.float32)
            out["tu"] = torch.full((B, x_max_length), -1, dtype=torch.long)
            for i, item in enumerate(batch):
                if item.get("nhan") is not None:
                    n = item["nhan"].shape[-1]
                    out["nhan"][i, :, :n] = item["nhan"]
                    out["co_nhan"][i, :n] = item["co_nhan"]
                    out["tu"][i, :n] = item["tu"]
        if any("tt_khung" in item for item in batch):  # H1: mọi mẫu của tập train có data.tien_to đều có khóa này
            out["tt_khung"] = torch.tensor([int(item.get("tt_khung", 0)) for item in batch], dtype=torch.long)
            out["y_tt"] = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
            for i, item in enumerate(batch):
                if int(item.get("tt_khung", 0)) > 0:
                    nguon = item["y_tt"] if item.get("y_tt") is not None else item["y"]
                    out["y_tt"][i, :, : nguon.shape[-1]] = nguon
        return out

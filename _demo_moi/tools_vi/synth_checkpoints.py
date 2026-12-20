#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sinh câu test từ một hoặc nhiều checkpoint để NGHE SO SÁNH. Chạy từ thư mục gốc Matcha-TTS.

  # 5 câu test MỖI giọng ở mọi checkpoint đã có, mỗi câu đọc bằng đúng giọng ghi trong filelist
  python3 tools_vi/synth_checkpoints.py --ckpt "logs/da_giong/checkpoints/checkpoint_epoch=*.ckpt" \
      --n-moi-giong 5 --out listen_da_giong

  # tập đo cho báo cáo: 20 câu/giọng + mốc trần vocoder (_vocoder/), rồi chạy matcha_prep/danh_gia.py
  python3 tools_vi/synth_checkpoints.py --ckpt "logs/da_giong/checkpoints/checkpoint_epoch=*.ckpt" \
      --n-moi-giong 20 --copy-synth --out listen_eval

  # cùng một câu tự gõ, đọc bằng nhiều giọng (tên file text_NN_spkNN.wav; cần espeakng-loader + phonemizer)
  python3 tools_vi/synth_checkpoints.py --ckpt logs/da_giong/checkpoints/last.ckpt --chi-dau-cham \
      --text "Ngày xửa ngày xưa ở một làng nọ có hai anh em mồ côi." --spk 0 1 2 3 4 6 --out listen_cung_cau

Kết quả: <out>/<checkpoint>/<id>.wav, <out>/_goc/<id>.wav (audio thật để so), <out>/index.tsv.
Câu test lấy từ data/da_giong/filelists/test.txt — model chưa từng thấy khi train.
Giọng: không truyền --spk thì dùng ID ghi trong từng dòng filelist (câu --text: giọng 0). Truyền một ID thì mọi câu
đọc bằng giọng đó (tên file <id>.wav); truyền nhiều ID thì mỗi câu đọc bằng từng giọng (<id>_spkNN.wav).

Mô hình lai ID + audio mẫu (CODE_MO_HINH_LAI.md; audio mẫu = đoạn audio ~3 s của giọng cần bắt chước), --che-do:
  id        chỉ ID (mặc định; mô hình cũ chỉ có chế độ này)
  id_audio  ID + audio mẫu cố định của giọng: cột audio_mau của --speakers (đường dẫn tính từ thư mục gốc Matcha-TTS),
            hoặc --audio-mau cho mọi giọng. Thư mục kết quả thêm hậu tố _idaudio
  audio     zero-shot: ID rỗng + --audio-mau (bắt buộc). Thư mục kết quả thêm hậu tố _audio-<tên file audio mẫu>
  python3 tools_vi/synth_checkpoints.py --ckpt logs/pho_nen/checkpoints/last.ckpt --filelist data/pho_nen/filelists/val.txt \
      --n-moi-giong 3 --temperature 0.3 --che-do id_audio --speakers vi_tts/matcha_prep/speakers.tsv --out listen_pho_nen
Audio mẫu đã dùng ghi ở <out>/<thư mục>/audio_mau.tsv. Đo hàng loạt với audio mẫu riêng từng câu: tools_vi/sinh_audio_mau.py.

CFG khi sinh (sửa đổi B, docs/KE_HOACH_KHOA_LUAN.md mục 3.2): --cfg-w <w> (1 = tắt) --cfg-kieu giong|tat_ca|mu_tb; thư mục
kết quả thêm hậu tố _cfg<w>-<kiểu>, nên nhiều giá trị w nằm chung một --out để danh_gia.py so trong một bảng:
  for w in 1.5 2 3; do python3 tools_vi/synth_checkpoints.py --ckpt <checkpoint> --filelist <val> --n-moi-giong 3 \
      --temperature 0.3 --che-do id_audio --speakers <tsv> --cfg-w $w --cfg-kieu giong --out listen_cfg; done

Bộ độ dài flow (sửa đổi C, checkpoint có model.do_dai.kieu = flow): độ dài được lấy mẫu, mỗi lần sinh một nhịp hơi khác.
--dur-temperature, --dur-so-buoc ghi đè giá trị của checkpoint; thư mục kết quả thêm hậu tố _dt<t>, _ds<n>.

Khử rè HiFi-GAN: --khu-re <v> (mặc định 0,00025 như Matcha; app demo 0,02) -> hậu tố _kr<v>, copy-synth vào _vocoder_kr<v>/.
HiFi-GAN tinh chỉnh (vocoder của web, docs/KE_HOACH_KHOA_LUAN.md mục 3.6): --vocoder hifigan_ft --hifigan-ft <g_...>
-> hậu tố _hifigan_ft, copy-synth vào _vocoder_hifigan_ft/.
--nhan <nhãn>: thêm _<nhãn> vào cuối tên thư mục (vd. hai bộ audio mẫu khác nhau qua hai file --speakers).

Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), chỉ với --durations round (mặc định):
  --cach-do-dai mau|tb|chan   P1: mau = K0, một mẫu độ dài như cũ; tb = K1, --so-mau mẫu (16), mỗi ký hiệu lấy trung bình
                              theo giây; chan = K2, một mẫu rồi chặn nhóm ngừng (dấu phẩy 0,15–1,0 s, dấu kết câu
                              <= 1,5 s, ranh giới từ không dấu câu <= 0,15 s). Hậu tố _k1, _k2
  --seed-theo-cau             seed cố định theo tên câu (seed_cua): cùng câu cùng seed ở mọi cấu hình. Hậu tố _sc
  --dem-cau-ngan              mỗi câu sinh kèm câu đệm IPA_DEM phía sau rồi cắt ở giữa khoảng ngừng sau câu. Hậu tố _dem
  --the <tsv>                 thẻ 2a (cột id, the: JSON theo chỉ số từ IPA, xem ap_the); chỉ sinh các câu có trong tsv.
                              Hậu tố _the
Đường sinh chung với app: sinh_ipa. Không dùng tùy chọn nào ở trên thì mel y hệt bản trước (tools_vi/kiem_thu_giai_doan_a.py).
"""
import argparse
import csv
import glob
import json
import math
import re
import shutil
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch

# "python3 tools_vi/synth_checkpoints.py" chỉ đưa tools_vi/ vào sys.path; máy demo không pip install -e Matcha nên cần
# thư mục gốc Matcha-TTS để import matcha (như app.py). Máy thuê đã pip install -e: dòng này vô hại.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.text.symbols import symbols  # noqa: E402
from matcha.utils.audio import mel_spectrogram  # noqa: E402
from matcha.utils.model import denormalize, fix_len_compatibility, generate_path, sequence_mask  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402
from tools_vi.audio_mau import doc_audio_mau_cho  # noqa: E402
from tools_vi.vocoders import load as load_vocoder  # noqa: E402  (cùng module với app.py)

SAMPLE_RATE = 22050
KHU_RE_MAC_DINH = 0.00025     # = mặc định của tools_vi/vocoders.py và Matcha gốc (denoiser_strength)
# = matcha.models.matcha_tts.CFG_KIEU; ghi lại ở đây vì cây --goc của dung_cay_thu.py (mã mô hình gốc) không có hằng đó
CFG_KIEU = ("giong", "tat_ca", "mu_tb")

# ---- Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): cách lấy độ dài (P1), seed theo câu, đệm câu ngắn, thẻ 2a ----------
KHUNG_GIAY = 256 / SAMPLE_RATE            # 1 khung mel = 11,6 ms
CACH_DO_DAI = ("mau", "tb", "chan")       # K0 | K1 | K2
SO_MAU_K1 = 16
# Không cắt tỉa: thử CPU 23/11/2026 trên v1, cắt 10 % mỗi đầu làm tổng độ dài ngắn đi ~10 % (phân bố độ dài lệch phải),
# trái với mục đích giữ tổng độ dài kỳ vọng. 0 = trung bình thường (int(0 x số mẫu) = 0 mẫu bị bỏ ở mỗi đầu).
TI_LE_CAT_K1 = 0.0
DAU_KET = frozenset(".!?…")
DAU_PHAY = frozenset(",;:—")
KHONG_PHAI_AM = DAU_KET | DAU_PHAY | frozenset(" \"«»“”¡¿")    # '-' và "'" có thể nằm trong từ IPA (kˈe-ɜɲ): coi là âm
# K2: tổng độ dài mỗi nhóm ngừng (ký hiệu không phải âm vị nằm giữa hai âm vị), giây (thấp nhất, cao nhất)
CHAN_K2 = {"phay": (0.15, 1.0), "ket": (0.0, 1.5), "tu": (0.0, 0.15)}
# Thẻ 2a: hệ số độ dài; [nhấn] còn cộng dB vào mel trước vocoder. [ngắt] không ghi giây: độ dài ngừng thật trung bình ở dấu
# phẩy của phong cách (val 200, do_de_cuong/val_ct/de_cuong/phan_tich_sau.md)
THE_2A = {"nhan": {"he_so": 1.2, "db": 3.0}, "cham": {"he_so": 1.25}, "nhanh": {"he_so": 0.8}}
NGAT_MAC_DINH = {"Audiobook": 0.71, "News": 0.32}
NGAT_KHAC = 0.5
# Đệm câu ngắn: đoạn được sinh kèm câu này phía sau, rồi cắt ở giữa khoảng ngừng ngay sau từ cuối của đoạn
CAU_DEM = "Sau đó mọi người lại tiếp tục công việc của mình như những ngày bình thường khác."
IPA_DEM = ("sˈaw ɗˈɔɜ mˌɔ6j ŋˈy͡ə2j lˈaː6j t̪ˈi͡ɛɜp t̪ˈu6c kˈoŋ vˈi͡ɛ6c kˌu͡ə4 mˈi2ɲ ɲˌy ɲˌy5ŋ ŋˈa2j bˈi2ɲ tˈy͡ə2ŋ "
           "xˈaːɜc.")                     # = vi_frontend.text_to_ipa(CAU_DEM) với espeak-ng 1.52.0 (kiem_thu_giai_doan_a.py)
DEM_DUOI_KY_TU = 60                       # app: đoạn (sau khi gộp câu) ngắn hơn chừng này ký tự thì đệm


def seed_cua(uid: str) -> int:
    """Seed cố định theo câu (P1): cùng tên câu thì cùng seed ở mọi cấu hình."""
    return zlib.crc32(uid.encode("utf-8")) & 0x7FFFFFFF


def nhom_ngung(ky: list[str]) -> list[tuple[int, int, str]]:
    """ky: ký tự của từng ký hiệu đã intersperse ('_' = ký hiệu trống). Các nhóm ký hiệu liên tiếp không phải âm vị:
    [(đầu, cuối, loại)], loại = 'ket' (có dấu kết câu), 'phay' (có , ; : —), 'tu' (chỉ có dấu cách: ranh giới từ không
    dấu câu), 'trong' (chỉ ký hiệu trống: bên trong một từ)."""
    out, i, n = [], 0, len(ky)
    khong_am = [c == "_" or c in KHONG_PHAI_AM for c in ky]
    while i < n:
        if not khong_am[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and khong_am[j + 1]:
            j += 1
        cs = set(ky[i:j + 1])
        loai = "ket" if cs & DAU_KET else "phay" if cs & DAU_PHAY else "tu" if " " in cs else "trong"
        out.append((i, j, loai))
        i = j + 1
    return out


def _dat_tong(w, i0: int, i1: int, dich: float, ky: list[str]):
    """Đặt tổng w[0, 0, i0..i1] = dich khung, giữ tỉ lệ giữa các ký hiệu; nhóm đang gần 0 thì dồn hết vào dấu câu đầu tiên
    trong nhóm (không có thì ký hiệu giữa nhóm)."""
    tong = float(w[0, 0, i0:i1 + 1].sum())
    if tong > 1e-3:
        w[0, 0, i0:i1 + 1] *= dich / tong
    else:
        k = next((i for i in range(i0, i1 + 1) if ky[i] in DAU_PHAY or ky[i] in DAU_KET), (i0 + i1) // 2)
        w[0, 0, i0:i1 + 1] = 0
        w[0, 0, k] = dich
    return w


def chan_ngung(w, ky: list[str]):
    """K2: tổng độ dài mỗi nhóm ngừng nằm trong CHAN_K2 (giây). Bên trong một từ không chặn."""
    for i0, i1, loai in nhom_ngung(ky):
        if loai not in CHAN_K2:
            continue
        lo, hi = (v / KHUNG_GIAY for v in CHAN_K2[loai])
        tong = float(w[0, 0, i0:i1 + 1].sum())
        if tong > hi:
            _dat_tong(w, i0, i1, hi, ky)
        elif tong < lo:
            _dat_tong(w, i0, i1, lo, ky)
    return w


def do_dai_tb(model, h, x_mask, so_mau, dur_so_buoc, dur_temperature):
    """K1: so_mau mẫu độ dài (khung) của bộ flow, mỗi ký hiệu lấy trung bình (bỏ TI_LE_CAT_K1 ở mỗi đầu, hiện là 0). Lấy
    trung bình theo giây chứ không theo log: giữ tổng độ dài kỳ vọng (trung vị theo log = DUR_T 0, đã loại 18/11)."""
    if h.shape[0] != 1:
        raise ValueError("cach_do_dai tb chỉ cho batch 1")
    n = int(so_mau)
    lw = model.du_doan_logw(h.repeat(n, 1, 1), x_mask.repeat(n, 1, 1), dur_so_buoc, dur_temperature)
    d = torch.sort(torch.exp(lw) * x_mask, dim=0).values
    k = int(n * TI_LE_CAT_K1)
    return d[k:n - k].mean(dim=0, keepdim=True)


def ap_dieu_khien(w, ky: list[str], dieu_khien: list[dict]):
    """Thẻ (2a) theo chỉ số ký hiệu đã intersperse: 'he_so' nhân độ dài [tu, den]; sau đó 'ngung' đặt tổng nhóm ngừng
    [tu, den] = giay. 'db' xử lý sau decoder (ap_nang_luong)."""
    for d in dieu_khien:
        if d["loai"] == "he_so":
            w[0, 0, d["tu"]:d["den"] + 1] *= float(d["he_so"])
    for d in dieu_khien:
        if d["loai"] == "ngung":
            _dat_tong(w, d["tu"], d["den"], float(d["giay"]) / KHUNG_GIAY, ky)
    return w


def ap_nang_luong(mel, w_int, dieu_khien: list[dict]):
    """[nhấn] của 2a: cộng db vào mel log (đã denormalize; biên độ nhân 10^(db/20)) trên các khung của khoảng ký hiệu
    [tu, den], dốc tuyến tính 3 khung ở hai đầu để không lộ chỗ nối."""
    cum = torch.cumsum(w_int[0, 0], 0).long()
    for d in dieu_khien:
        if d["loai"] != "db":
            continue
        a = int(cum[d["tu"] - 1]) if d["tu"] > 0 else 0
        b = min(int(cum[d["den"]]), mel.shape[-1])
        if b <= a:
            continue
        g = torch.full((b - a,), float(d["db"]) / 20 * math.log(10), device=mel.device, dtype=mel.dtype)
        r = min(3, (b - a) // 2)
        if r:
            doc = torch.arange(1, r + 1, device=mel.device, dtype=mel.dtype) / (r + 1)
            g[:r] *= doc
            g[-r:] *= doc.flip(0)
        mel[0, :, a:b] += g
    return mel


def mas_tien_to(model, mu, mel):
    """H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): số khung của từng ký hiệu khi căn mel (đã chuẩn hóa) với đầu ra encoder,
    bằng MAS như MatchaTTS.forward lúc train. mu [1, n_feats, T_x], mel [1, n_feats, T_y] với T_y >= T_x. Trả [1, T_x] long,
    tổng = T_y. MAS bản Cython nếu đã build (máy thuê), không thì bản numpy cùng kết quả (tools_vi/gta_mel.py)."""
    from tools_vi.gta_mel import maximum_path

    if mu.shape[0] != 1 or mel.shape[0] != 1 or mel.shape[-1] < mu.shape[-1]:
        raise ValueError(f"MAS cho phần audio mẫu: mu {tuple(mu.shape)}, mel {tuple(mel.shape)} (cần batch 1, số khung >= "
                         f"số ký hiệu)")
    mu, mel = mu.float(), mel.float()
    const = -0.5 * math.log(2 * math.pi) * model.n_feats
    factor = -0.5 * torch.ones_like(mu)
    y_square = torch.matmul(factor.transpose(1, 2), mel ** 2)
    y_mu_double = torch.matmul(2.0 * (factor * mu).transpose(1, 2), mel)
    mu_square = torch.sum(factor * (mu ** 2), 1).unsqueeze(-1)
    log_prior = y_square - y_mu_double + mu_square + const
    attn = maximum_path(log_prior, torch.ones_like(log_prior))
    return attn.sum(-1).long()


def ghep_tien_to(ipa_am: str, ipa: str):
    """H1: chuỗi ký hiệu [lời audio mẫu ; câu cần đọc] nối bằng một dấu cách, như datamodule ghép hai câu lúc train
    (data.tien_to). Trả (x [1, T_x] long, n_am): n_am ký hiệu đầu (đến hết ký hiệu trống sau ký tự cuối của lời audio mẫu)
    thuộc phần audio mẫu."""
    seq_am = text_to_sequence(ipa_am, ["ipa_passthrough"])[0]
    seq = intersperse(text_to_sequence(ipa_am + " " + ipa, ["ipa_passthrough"])[0], 0)
    n_am = 2 * len(seq_am) + 1
    if seq[:n_am] != intersperse(seq_am, 0):
        raise ValueError(f"ghép lời audio mẫu lệch ký hiệu: {ipa_am[:40]!r}")
    return torch.tensor(seq, dtype=torch.long)[None], n_am


@torch.inference_mode()
def tien_to_cua_so(model, ipa_cau: str, mel_cau, audio_mau, bat_dau: int, so_khung: int, spks=None):
    """H1, chế độ "cửa sổ": từ một câu có lời (ipa_cau, mel_cau [n_feats, T] đã chuẩn hóa), lấy dãy TỪ liền nhau dài nhất
    nằm trọn trong cửa sổ [bat_dau, bat_dau + so_khung) khung (cửa sổ audio mẫu của encoder), cắt đúng ranh giới từ theo MAS.
    Dùng để so "mel cho sẵn 3 s" với "cả câu" mà lời của phần cho sẵn không bị đứt giữa từ. Encoder chạy với cùng điều kiện
    giọng như lúc sinh (spks None = ID rỗng, audio_mau = cửa sổ đó). Trả (mel [n_feats, f1 - f0], ipa của các từ đó, f0, f1)."""
    x = torch.tensor(intersperse(text_to_sequence(ipa_cau, ["ipa_passthrough"])[0], 0), dtype=torch.long,
                     device=mel_cau.device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=x.device)
    am = audio_mau if audio_mau is None or audio_mau.dim() == 3 else audio_mau[None]
    sp, am = model.chuan_bi_sinh(x, spks, am)
    e = model.spk_emb(sp.long()) if model.n_spks > 1 else None
    mu_x = model.encoder(x, x_lengths, e, am)[0]
    cum = torch.cumsum(mas_tien_to(model, mu_x, mel_cau[None])[0], 0).tolist()

    def khung(i):                                    # khung bắt đầu của ký hiệu i
        return 0 if i <= 0 else int(cum[i - 1])

    tu = tu_ipa(ipa_cau)
    bien = [(khung(2 * a), int(cum[min(2 * b, len(cum) - 1)])) for a, b, _, _ in tu]   # từ: trống trước .. trống sau
    tot = None
    for i0 in range(len(tu)):
        if bien[i0][0] < bat_dau:
            continue
        i1 = i0
        while i1 + 1 < len(tu) and bien[i1 + 1][1] <= bat_dau + so_khung:
            i1 += 1
        if bien[i1][1] <= bat_dau + so_khung and (tot is None or bien[i1][1] - bien[i0][0] > tot[3] - tot[2]):
            tot = (i0, i1, bien[i0][0], bien[i1][1])
    if tot is None:
        raise ValueError(f"không có từ nào nằm trọn trong cửa sổ [{bat_dau}, {bat_dau + so_khung}) của {ipa_cau[:40]!r}")
    i0, i1, f0, f1 = tot
    return mel_cau[:, f0:f1], " ".join(ipa_cau.split(" ")[i0: i1 + 1]), f0, f1


@torch.inference_mode()
def synthesise_rounded(model, x, x_lengths, n_timesteps, temperature, spks, length_scale, audio_mau=None, cfg_w=1.0,
                       cfg_kieu="giong", dur_so_buoc=None, dur_temperature=None, cach_do_dai="mau", so_mau=SO_MAU_K1,
                       seed=None, dieu_khien=None, nhan=None, co_nhan=None, cfg_khoang=None, tien_to=None, thay_dau=False,
                       vector_ngoai=None, sway=0.0):
    """Giống MatchaTTS.synthesise (matcha_tts.py:114-151), chỉ khác cách đổi độ dài dự đoán ra số frame nguyên.

    Bản gốc: ceil(exp(logw)) cho TỪNG ký hiệu -> mỗi ký hiệu dư trung bình ~0,5 frame, ký hiệu trống lẽ ra 0 frame
    thành 1 frame. Với ~250 ký hiệu/câu (IPA + ký hiệu trống) audio dài hơn thật ~20% (đo trên InfoRe epoch 9-39:
    tỉ lệ 1,19-1,21, dư trung bình 1,25 s/câu). Ở đây làm tròn TỔNG TÍCH LŨY: tổng độ dài giữ đúng như model dự đoán.
    Chỉ ảnh hưởng suy luận; lúc train Matcha dùng độ dài MAS nên không cần train lại.

    audio_mau (mô hình lai, CODE_MO_HINH_LAI.md): mel đã chuẩn hóa (tools_vi/audio_mau.py). Ba chế độ như
    MatchaTTS.chuan_bi_sinh: id_audio = (ID, audio mẫu), id = (ID, None), audio = (None hoặc ID rỗng, audio mẫu).
    Lớp MatchaTTS gốc (cây --goc của dung_cay_thu.py, mốc kiểm thử 1) không có audio_mau_cfg và encoder trả 3 giá trị.

    cfg_w, cfg_kieu: CFG khi sinh (sửa đổi B) như MatchaTTS.synthesise; nhánh không điều kiện lấy từ
    MatchaTTS.nhanh_khong_dieu_kien với cùng độ dài đã làm tròn. cfg_w = 1: đúng đường cũ, không gọi gì thêm.
    cfg_khoang (zero-shot mức 1, mục 3.7 "Z2"): (từ, đến), chỉ áp CFG ở các bước Euler có t bắt đầu trong [từ, đến)
    (CFM.solve_euler); None = mọi bước như cũ. Cần cfg_w khác 1.
    Sửa đổi A (model.giong_moi_khoi.bat): vector giọng tính bằng MatchaTTS.vector_giong như synthesise; mô hình tắt cờ (và
    lớp gốc) không nhận thêm tham số nào.
    dur_so_buoc, dur_temperature: sửa đổi C, lấy mẫu log độ dài bằng MatchaTTS.du_doan_logw như synthesise (cùng thứ tự rút
    số ngẫu nhiên: độ dài trước, nhiễu decoder sau); None = giá trị của model.do_dai; bộ tất định bỏ qua.

    Giai đoạn A (mục 3.7), mặc định = đường cũ: cach_do_dai mau (K0) | tb (K1: do_dai_tb) | chan (K2: chan_ngung); seed:
    torch.manual_seed(seed) trước khi lấy độ dài và seed + 7919 trước decoder, nên nhiễu decoder không phụ thuộc số mẫu độ
    dài đã rút; dieu_khien: thẻ theo chỉ số ký hiệu (ap_dieu_khien, ap_nang_luong). K2 và thẻ chỉ cho batch 1.
    Trả thêm "do_dai": số khung nguyên của từng ký hiệu [B, T_x] (đệm câu ngắn cắt theo đó).
    nhan, co_nhan: 2b (mục 3.7), điều kiện theo ký hiệu [B, 3, T_x], [B, T_x] qua MatchaTTS.dau_vao_2b (tools_vi/hai_luot.py);
    None = không điều kiện, đúng đường cũ. Nhãn không vào bộ độ dài: cùng seed thì cùng độ dài.
    tien_to (H1, mục 3.8): (mel_am [1, n_feats, T_am] đã chuẩn hóa, n_am). x phải bắt đầu bằng n_am ký hiệu là lời của audio
    mẫu (ghep_tien_to). Độ dài phần đó lấy bằng MAS trên mel_am (mas_tien_to), phần sau lấy như thường; decoder nhận mel_am ở
    T_am khung đầu làm mel cho sẵn, rồi cắt bỏ T_am khung đó khỏi đầu ra. CFG: nhánh không điều kiện bỏ cả mel cho sẵn,
    trừ cfg_kieu mu_tb (giữ giọng). Batch 1; không dùng chung với thẻ 2a, nhãn 2b. None = đường cũ.
    Mô hình H1 buộc (model.tien_to.bo_giong_khi_co, mục 3.8.4 "G1 lần 2"): khi có tien_to, encoder không nhận audio mẫu
    và dùng ID rỗng (spks, audio_mau truyền vào bị bỏ qua), đúng như lúc train mẫu có mel cho sẵn.
    thay_dau (cần tien_to): trước mỗi bước Euler, vùng mel cho sẵn của x_t đặt lại đúng dạng lúc train (CFM.forward,
    thay_dau); False = vùng đó tự trôi theo vận tốc mô hình đoán (như G1).
    vector_ngoai (bước 2, model.vector_ngoai): vector người nói [kenh] hoặc [1, kenh] của audio mẫu (x-vector, chuẩn hóa L2),
    cộng qua lớp chiếu vào embedding ID như lúc train; None = không có (như mẫu bị bỏ vector lúc train).
    sway (mục 3.8.4 "Bước Z3", Z3-0): hệ số sway sampling của bộ giải (CFM.forward); 0 = lưới đều, không truyền gì thêm
    (đúng đường cũ, cả với lớp MatchaTTS gốc)."""
    if cach_do_dai not in CACH_DO_DAI:
        raise ValueError(f"cach_do_dai {cach_do_dai!r}: chọn một trong {CACH_DO_DAI}")
    if cfg_khoang is not None and cfg_w == 1.0:
        raise ValueError("cfg_khoang chỉ dùng khi cfg_w khác 1")
    if thay_dau and tien_to is None:
        raise ValueError("thay_dau cần tien_to (mel cho sẵn)")
    if tien_to is not None:
        if not getattr(getattr(model, "tien_to_cfg", None), "bat", False):
            raise ValueError("tien_to cần checkpoint có H1 (model.tien_to.bat)")
        if x.shape[0] != 1 or dieu_khien or nhan is not None:
            raise ValueError("tien_to chỉ cho batch 1, không dùng chung với thẻ 2a hay nhãn 2b")
        mel_am, n_am = tien_to
        if not 0 < int(n_am) < int(x_lengths[0]) or mel_am.dim() != 3 or mel_am.shape[0] != 1:
            raise ValueError(f"tien_to: n_am {n_am} phải trong (0, {int(x_lengths[0])}), mel_am [1, n_feats, T_am], có "
                             f"{tuple(mel_am.shape)}")
    if (cach_do_dai == "chan" or dieu_khien) and x.shape[0] != 1:
        raise ValueError("cach_do_dai chan và thẻ chỉ cho batch 1")
    if seed is not None:
        torch.manual_seed(int(seed))
    if tien_to is not None and getattr(model.tien_to_cfg, "bo_giong_khi_co", False):
        spks, audio_mau = None, None  # H1 buộc: encoder không nhận giọng khi có mel cho sẵn, như lúc train
    cfg = getattr(model, "audio_mau_cfg", None)
    if cfg is not None and (cfg.bat or audio_mau is not None):
        spks, audio_mau = model.chuan_bi_sinh(x, spks, audio_mau)
    if model.n_spks > 1:
        spks = model.spk_emb(spks.long())
    if vector_ngoai is not None:  # bước 2: vector người nói của audio mẫu
        spks = model.them_vector_ngoai(spks, torch.as_tensor(vector_ngoai))
    kw_2b = {}
    if nhan is not None:
        if not getattr(getattr(model, "nhan_2b_cfg", None), "bat", False):
            raise ValueError("có điều kiện 2b nhưng checkpoint không có model.nhan_2b")
        kw_2b["nhan_2b"] = model.dau_vao_2b(nhan, co_nhan)
    ra = model.encoder(x, x_lengths, spks) if cfg is None else model.encoder(x, x_lengths, spks, audio_mau, **kw_2b)
    mu_x, logw, x_mask = ra[:3]
    co_flow = getattr(getattr(model, "do_dai_cfg", None), "flow", False)
    if cach_do_dai == "tb" and co_flow:                   # K1 (bộ tất định thì mọi mẫu như nhau: đi đường K0)
        w = do_dai_tb(model, logw, x_mask, so_mau, dur_so_buoc, dur_temperature) * x_mask * length_scale
    else:
        if hasattr(model, "du_doan_logw"):                # sửa đổi C: bộ flow lấy mẫu; bộ tất định giữ nguyên logw
            logw = model.du_doan_logw(logw, x_mask, dur_so_buoc, dur_temperature)
        w = torch.exp(logw) * x_mask * length_scale
    giong = model.vector_giong(spks, ra[3]) if hasattr(model, "vector_giong") else None   # sửa đổi A; None khi tắt
    kw_a = {} if giong is None else {"giong": giong}
    if cach_do_dai == "chan" or dieu_khien:
        ky = [symbols[i] for i in x[0].tolist()]
        if cach_do_dai == "chan":
            w = chan_ngung(w, ky)
        if dieu_khien:
            w = ap_dieu_khien(w, ky, dieu_khien)
    if tien_to is None:
        cum = torch.round(torch.cumsum(w, dim=-1))
        w_int = torch.diff(cum, dim=-1, prepend=torch.zeros_like(cum[..., :1]))
    else:  # H1: phần audio mẫu theo MAS trên chính mel của nó, phần sau làm tròn cộng dồn như thường
        n_am = int(n_am)
        d_am = mas_tien_to(model, mu_x[:, :, :n_am], mel_am.to(device=mu_x.device))
        cum = torch.round(torch.cumsum(w[..., n_am:], dim=-1))
        w_sau = torch.diff(cum, dim=-1, prepend=torch.zeros_like(cum[..., :1]))
        w_int = torch.cat([d_am[:, None, :].to(w_sau.dtype), w_sau], dim=-1)
    y_lengths = torch.clamp_min(torch.sum(w_int, [1, 2]), 1).long()
    y_max_length = y_lengths.max()
    y_max_length_ = fix_len_compatibility(y_max_length)
    y_mask = sequence_mask(y_lengths, y_max_length_).unsqueeze(1).to(x_mask.dtype)
    attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
    attn = generate_path(w_int.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)
    mu_y = torch.matmul(attn.squeeze(1).transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)
    kw_tt, kw_tt_khong, t_am = {}, {}, 0
    if tien_to is not None:  # H1: mel cho sẵn ở T_am khung đầu, 0 ở phần cần sinh
        t_am = int(mel_am.shape[-1])
        cond = torch.zeros_like(mu_y)
        cond[:, :, :t_am] = mel_am.to(device=mu_y.device, dtype=mu_y.dtype)
        kw_tt = {"cond": cond}
        if thay_dau:
            kw_tt["thay_dau"] = mel_am.to(device=mu_y.device, dtype=mu_y.dtype)
        if cfg_kieu == "mu_tb":
            kw_tt_khong = {"cond_khong": cond}
    if seed is not None:
        torch.manual_seed(int(seed) + 7919)
    kw_sway = {"sway": float(sway)} if sway else {}
    if cfg_w == 1.0:
        decoder_outputs = model.decoder(mu_y, y_mask, n_timesteps, temperature, spks, **kw_a, **kw_tt, **kw_sway)
    else:  # CFG (sửa đổi B): nhánh không điều kiện dùng cùng attn
        if not hasattr(model, "nhanh_khong_dieu_kien"):
            raise ValueError("cfg_w khác 1 cần mã mô hình của overlay (MatchaTTS.nhanh_khong_dieu_kien)")
        mu_khong, spks_khong, giong_khong = model.nhanh_khong_dieu_kien(cfg_kieu, x, x_lengths, attn, y_mask, mu_y,
                                                                        spks, giong)
        kw_khoang = {} if cfg_khoang is None else {"cfg_khoang": cfg_khoang}
        decoder_outputs = model.decoder(mu_y, y_mask, n_timesteps, temperature, spks, cfg_w=cfg_w, mu_khong=mu_khong,
                                        spks_khong=spks_khong, giong=giong, giong_khong=giong_khong, **kw_khoang,
                                        **kw_tt, **kw_tt_khong, **kw_sway)
    decoder_outputs = decoder_outputs[:, :, t_am:y_max_length]   # H1: bỏ phần audio mẫu đặt trước (t_am = 0: như cũ)
    mel = denormalize(decoder_outputs, model.mel_mean, model.mel_std)
    if dieu_khien:
        mel = ap_nang_luong(mel, w_int, dieu_khien)
    if tien_to is not None:
        return {"mel": mel, "mel_lengths": y_lengths - t_am, "do_dai": w_int[:, 0, int(n_am):].long(), "tien_to_khung": t_am}
    return {"mel": mel, "mel_lengths": y_lengths, "do_dai": w_int[:, 0].long()}


def tu_ipa(ipa: str) -> list[tuple[int, int, int, int]]:
    """Từng từ IPA (cách nhau MỘT dấu cách, như vi_frontend.to_ipa): (đầu, cuối, p0, p1) theo vị trí ký tự; [đầu, cuối) là
    cả từ, [p0, p1) là phần âm (bỏ dấu câu, ngoặc kép ở hai đầu). Ký tự thứ k là ký hiệu 2k+1 sau intersperse."""
    out, i = [], 0
    for w in ipa.split(" "):
        a, b = i, i + len(w)
        p0, p1 = a, b
        while p0 < p1 and ipa[p0] in KHONG_PHAI_AM:
            p0 += 1
        while p1 > p0 and ipa[p1 - 1] in KHONG_PHAI_AM:
            p1 -= 1
        out.append((a, b, p0, p1))
        i = b + 1
    return out


def ap_the(ipa: str, the, ngat_mac_dinh: float = NGAT_KHAC) -> tuple[str, list[dict]]:
    """Thẻ 2a theo chỉ số từ IPA (tính từ 0) -> (IPA sau khi chèn dấu phẩy ẩn, dieu_khien theo chỉ số ký hiệu đã intersperse).
      {"loai": "nhan" | "cham" | "nhanh", "a": a, "b": b [, "he_so": f] [, "db": g]}   các từ a..b (gồm cả b)
      {"loai": "ngat", "sau": k [, "giay": s]}   ngừng sau từ k (k < số từ - 1); từ k chưa có dấu câu thì chèn dấu phẩy
    nhan: độ dài x 1,2 và +3 dB; cham x 1,25; nhanh x 0,8 (THE_2A). ngat không ghi giay: ngat_mac_dinh."""
    if not the:
        return ipa, []
    tu = ipa.split(" ")
    n = len(tu)
    for t in the:
        if t["loai"] == "ngat":
            k = int(t["sau"])
            if not 0 <= k < n - 1:
                raise ValueError(f"thẻ ngắt sau từ {k}: cần 0 <= k < {n - 1} (không ngắt sau từ cuối)")
            if tu[k][-1] not in DAU_PHAY and tu[k][-1] not in DAU_KET:
                tu[k] += ","
    ipa2 = " ".join(tu)
    sp = tu_ipa(ipa2)
    dk = []
    for t in the:
        loai = t["loai"]
        if loai in THE_2A:
            a, b = int(t["a"]), int(t["b"])
            if not 0 <= a <= b < n or sp[a][2] >= sp[a][3] or sp[b][2] >= sp[b][3]:
                raise ValueError(f"thẻ {loai} từ {a}..{b}: ngoài câu ({n} từ) hoặc từ không có âm")
            t0, t1 = 2 * sp[a][2] + 1, 2 * (sp[b][3] - 1) + 1
            dk.append({"loai": "he_so", "tu": t0, "den": t1, "he_so": float(t.get("he_so", THE_2A[loai]["he_so"]))})
            if loai == "nhan":
                dk.append({"loai": "db", "tu": t0, "den": t1, "db": float(t.get("db", THE_2A["nhan"]["db"]))})
        elif loai == "ngat":
            k = int(t["sau"])
            dk.append({"loai": "ngung", "tu": 2 * sp[k][3], "den": 2 * sp[k + 1][2],
                       "giay": float(t.get("giay") or ngat_mac_dinh)})
        else:
            raise ValueError(f"thẻ {loai!r} chưa hỗ trợ (2a: nhan, cham, nhanh, ngat)")
    return ipa2, dk


def sinh_ipa(model, ipa: str, spk, n_timesteps, temperature, length_scale, audio_mau=None, cfg_w=1.0, cfg_kieu="giong",
             dur_so_buoc=None, dur_temperature=None, cach_do_dai="mau", so_mau=SO_MAU_K1, seed=None, the=None, dem=False,
             ngat_mac_dinh=NGAT_KHAC, nhan_2b=None) -> dict:
    """Một đoạn IPA -> {"mel", "mel_lengths", "do_dai", "ipa"}: đường sinh chung của app (doc_van_ban) và của main().
    spk: ID (int) hoặc None (ID rỗng, chế độ audio). the: thẻ 2a (ap_the). dem: đệm câu ngắn: sinh "<đoạn> IPA_DEM" rồi
    cắt mel ở giữa nhóm ngừng ngay sau từ cuối của đoạn (thêm "khung_cat"). Không thẻ, không đệm, cach_do_dai mau, seed
    None: đúng y đường cũ (cùng x, cùng synthesise_rounded). nhan_2b: (nhan, co_nhan) theo ký hiệu của chuỗi IPA SAU ap_the
    (tools_vi/hai_luot.py), không dùng với dem."""
    device = next(model.parameters()).device
    if nhan_2b is not None and dem:
        raise ValueError("nhan_2b không dùng chung với đệm câu ngắn")
    ipa2, dk = ap_the(ipa, the, ngat_mac_dinh)
    so_tu = len(ipa2.split(" "))
    ipa_sinh = f"{ipa2} {IPA_DEM}" if dem else ipa2
    seq = intersperse(text_to_sequence(ipa_sinh, ["ipa_passthrough"])[0], 0)
    x = torch.tensor(seq, dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    spk_t = None if spk is None else torch.tensor([spk], device=device)
    out = synthesise_rounded(model, x, x_lengths, n_timesteps, temperature, spk_t, length_scale, audio_mau=audio_mau,
                             cfg_w=cfg_w, cfg_kieu=cfg_kieu, dur_so_buoc=dur_so_buoc, dur_temperature=dur_temperature,
                             cach_do_dai=cach_do_dai, so_mau=so_mau, seed=seed, dieu_khien=dk or None,
                             **({} if nhan_2b is None else {"nhan": nhan_2b[0], "co_nhan": nhan_2b[1]}))
    if dem:
        sp = tu_ipa(ipa_sinh)
        i0, i1 = 2 * sp[so_tu - 1][3], 2 * sp[so_tu][2]       # nhóm ngừng giữa từ cuối của đoạn và từ đầu câu đệm
        cum = torch.cumsum(out["do_dai"][0], 0)
        a = int(cum[i0 - 1]) if i0 > 0 else 0
        cat = max(1, (a + int(cum[i1])) // 2)
        out["mel"] = out["mel"][:, :, :cat]
        out["mel_lengths"] = torch.clamp(out["mel_lengths"], max=cat)
        out["khung_cat"] = cat
    out["ipa"] = ipa2
    return out


def hau_to_do_dai(args):
    """Sửa đổi C: hậu tố thư mục khi ghi đè tham số lấy mẫu độ dài (dùng chung với sinh_audio_mau.py)."""
    return ((f"_ds{args.dur_so_buoc}" if args.dur_so_buoc is not None else "") +
            (f"_dt{args.dur_temperature:g}" if args.dur_temperature is not None else ""))


def kw_do_dai(args):
    """Sửa đổi C: tham số lấy mẫu độ dài cho synthesise / synthesise_rounded (None = theo checkpoint)."""
    return {"dur_so_buoc": args.dur_so_buoc, "dur_temperature": args.dur_temperature}


def hau_to_giai_doan_a(args) -> str:
    """Giai đoạn A: hậu tố thư mục của cách lấy độ dài, seed theo câu, đệm, thẻ (chot/giai_doan_a.py dựng lại tên này)."""
    s = ""
    cach = getattr(args, "cach_do_dai", "mau")
    if cach == "tb":
        s += "_k1" + ("" if args.so_mau == SO_MAU_K1 else f"-n{args.so_mau}")
    elif cach == "chan":
        s += "_k2"
    if getattr(args, "seed_theo_cau", False):
        s += "_sc"
    if getattr(args, "dem_cau_ngan", False):
        s += "_dem"
    if getattr(args, "the", None):
        s += "_the"
    if getattr(args, "hai_luot", False):
        s += "_2b"
    return s


def doc_the(path) -> dict:
    """tsv cột id, the (JSON: danh sách thẻ theo chỉ số từ IPA, xem ap_the) -> {id: thẻ}."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["id"]: json.loads(r["the"]) for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}


def kiem_do_dai(model, ckpt, args):
    """--dur-* chỉ có nghĩa với mô hình có bộ độ dài flow; dừng thay vì ghi một thư mục mang hậu tố sai."""
    co_c = getattr(getattr(model, "do_dai_cfg", None), "flow", False)
    if (args.dur_so_buoc is not None or args.dur_temperature is not None) and not co_c:
        sys.exit(f"[LỖI] {ckpt} dùng bộ độ dài tất định (model.do_dai.kieu khác flow): bỏ --dur-so-buoc, --dur-temperature")
    if args.dur_so_buoc is not None and args.dur_so_buoc < 1 or args.dur_temperature is not None and args.dur_temperature < 0:
        sys.exit("[LỖI] --dur-so-buoc phải >= 1, --dur-temperature >= 0")


def ipa_items(args):
    """[(id, ipa, đường dẫn wav thật hoặc None, ID giọng ghi trong filelist hoặc None)]"""
    if args.text:
        sys.path.insert(0, str(Path(args.frontend_dir).resolve()))
        import vi_frontend  # noqa: E402

        items = []
        for i, raw in enumerate(args.text, 1):
            normalized, ipa = vi_frontend.text_to_ipa(raw)
            if args.chi_dau_cham:
                ipa = vi_frontend.chi_giu_dau_cham(ipa)
            unknown = vi_frontend.unknown_symbols(ipa)
            if unknown:
                sys.exit(f"[LỖI] ký hiệu ngoài bảng {dict(unknown)} trong: {raw}")
            print(f"[TEXT] {normalized}\n       {ipa}")
            items.append((f"text_{i:02d}", ipa, None, None))
        return items
    rows = [line.split("|", 2) for line in Path(args.filelist).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.chi_dau_cham:
        sys.path.insert(0, str(Path(args.frontend_dir).resolve()))
        import vi_frontend  # noqa: E402

        rows = [(p, spk, vi_frontend.chi_giu_dau_cham(ipa)) for p, spk, ipa in rows]
    if args.n_moi_giong:
        dem, chon = Counter(), []
        for p, spk, ipa in rows:          # filelist sắp theo tên file -> lấy k câu đầu của mỗi giọng
            if dem[spk] < args.n_moi_giong:
                dem[spk] += 1
                chon.append((p, spk, ipa))
        rows = chon
    else:
        rows = rows[: args.n]
    return [(Path(p).stem, ipa, p, int(spk)) for p, spk, ipa in rows]


@torch.inference_mode()
def main():
    for s in (sys.stdout, sys.stderr):    # Windows: ống dẫn (| tee, | grep) mặc định cp1252, không in được tiếng Việt
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, nargs="+", help="Đường dẫn hoặc glob (đặt trong ngoặc kép)")
    ap.add_argument("--filelist", default="data/da_giong/filelists/test.txt")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-moi-giong", type=int, default=0, help="Lấy k câu đầu của MỖI giọng trong filelist (thay --n)")
    ap.add_argument("--text", nargs="+", default=None, help="Câu tự gõ thay cho filelist")
    ap.add_argument("--chi-dau-cham", action="store_true",
                    help="Bỏ , ; : và đổi ! ? thành . trong IPA, cả câu --text lẫn câu filelist (checkpoint train trên "
                         "transcript không dấu câu: v1, nhánh A). Với filelist, thư mục kết quả thêm hậu tố _cham")
    ap.add_argument("--frontend-dir", default="vi_tts/matcha_prep", help="Thư mục chứa vi_frontend.py")
    ap.add_argument("--spk", type=int, nargs="+", default=None,
                    help="Bỏ trống: giọng ghi trong filelist. Một ID: mọi câu đọc bằng giọng đó. Nhiều ID: mỗi câu x mỗi giọng")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.667)
    ap.add_argument("--length-scale", type=float, default=1.0, help=">1 chậm hơn")
    ap.add_argument("--length-scale-theo-giong", default=None, metavar="SPEAKERS_TSV",
                    help="Lấy length_scale riêng từng giọng từ cột length_scale của speakers.tsv (ô trống = --length-scale)")
    ap.add_argument("--durations", choices=["round", "ceil"], default="round",
                    help="round: làm tròn tích lũy (đúng tổng độ dài); ceil: như Matcha gốc (dài hơn ~20%%). "
                         "Bản round ghi vào thư mục có hậu tố _round")
    ap.add_argument("--out", default="listen")
    ap.add_argument("--copy-synth", action="store_true",
                    help="Thêm _vocoder/: mel audio thật -> vocoder (mốc trần để đánh giá, xem danh_gia.py)")
    ap.add_argument("--vocoder", choices=["hifigan", "bigvgan", "hifigan_ft"], default="hifigan",
                    help="hifigan: HiFi-GAN universal của Matcha gốc. bigvgan: BigVGAN v2 22 kHz (tools_vi/vocoders.py); "
                         "thư mục kết quả thêm hậu tố _bigvgan, copy-synth ghi vào _vocoder_bigvgan/. hifigan_ft: HiFi-GAN "
                         "tinh chỉnh (cần --hifigan-ft), hậu tố _hifigan_ft")
    ap.add_argument("--hifigan-ft", default=None, metavar="G_FILE",
                    help="Bộ sinh HiFi-GAN tinh chỉnh (g_<bước> của tools_vi/train_hifigan.py) cho --vocoder hifigan_ft")
    ap.add_argument("--cach-do-dai", choices=CACH_DO_DAI, default="mau",
                    help="Giai đoạn A, P1: mau = K0 (một mẫu, như cũ); tb = K1 (trung bình của --so-mau mẫu, theo "
                         "giây); chan = K2 (một mẫu, chặn nhóm ngừng). Hậu tố _k1, _k2")
    ap.add_argument("--so-mau", type=int, default=SO_MAU_K1, help="Số mẫu độ dài của K1 (16)")
    ap.add_argument("--seed-theo-cau", action="store_true",
                    help="Seed cố định theo tên câu: cùng câu cùng seed ở mọi cấu hình (giai đoạn A). Hậu tố _sc")
    ap.add_argument("--dem-cau-ngan", action="store_true",
                    help="Đệm câu ngắn: sinh kèm câu đệm cố định phía sau rồi cắt ở khoảng ngừng sau câu. Hậu tố _dem")
    ap.add_argument("--the", default=None, metavar="TSV",
                    help="Thẻ 2a (cột id, the = JSON theo chỉ số từ IPA); chỉ sinh các câu có trong file. Hậu tố _the")
    ap.add_argument("--hai-luot", action="store_true",
                    help="2b (mục 3.7): thẻ [nhấn], [cao], [thấp] của --the qua mô hình bằng hai lượt (tools_vi/hai_luot.py); "
                         "cần checkpoint có model.nhan_2b và --thong-ke-2b. Ghi thêm <thư mục>/hai_luot.tsv. Hậu tố _2b")
    ap.add_argument("--thong-ke-2b", default="data/p3/nhan_2b/thong_tin.json",
                    help="thong_tin.json của tools_vi/nhan_2b.py (sàn/trần F0, mức giọng, Δ theo ID và thanh)")
    ap.add_argument("--ngat-giay", type=float, default=NGAT_KHAC,
                    help="Độ dài thẻ [ngắt] không ghi giây (giây; mặc định 0,5)")
    ap.add_argument("--bigvgan-dir", default=str(Path(__file__).resolve().parents[1] / "third_party" / "BigVGAN"),
                    help="Thư mục code BigVGAN (git clone NVIDIA/BigVGAN @ 7d2b454)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--che-do", choices=["id", "id_audio", "audio"], default="id",
                    help="Mô hình lai: id = chỉ ID; id_audio = ID + audio mẫu cố định của giọng; audio = ID rỗng + "
                         "--audio-mau (zero-shot)")
    ap.add_argument("--audio-mau", default=None, metavar="WAV",
                    help="Audio mẫu (3–10 s giọng cần bắt chước) cho mọi câu: bắt buộc với --che-do audio; với id_audio "
                         "thì thay cho cột audio_mau của --speakers")
    ap.add_argument("--speakers", default="vi_tts/matcha_prep/speakers.tsv",
                    help="speakers.tsv có cột audio_mau (chế độ id_audio)")
    ap.add_argument("--cfg-w", type=float, default=1.0,
                    help="CFG khi sinh (sửa đổi B): mỗi bước v = v_không + w (v_có − v_không). 1 = tắt (mặc định); lớn "
                         "hơn: ép theo điều kiện mạnh hơn, decoder chạy gấp đôi. Thư mục kết quả thêm hậu tố _cfg<w>-<kiểu>")
    ap.add_argument("--cfg-kieu", choices=CFG_KIEU, default="giong",
                    help="Nhánh không điều kiện: giong = bỏ ID và audio mẫu (mặc định, ép giống giọng); tat_ca = bỏ cả mu "
                         "lẫn ID; mu_tb = mu trung bình theo thời gian (P-Flow; dùng được cả với mô hình cũ)")
    ap.add_argument("--dur-so-buoc", type=int, default=None,
                    help="Sửa đổi C (mô hình có bộ độ dài flow): số bước Euler khi lấy mẫu độ dài; mặc định theo "
                         "model.do_dai của checkpoint. Thư mục kết quả thêm hậu tố _ds<n>")
    ap.add_argument("--dur-temperature", type=float, default=None,
                    help="Sửa đổi C: temperature khi lấy mẫu độ dài (1 = đúng phân bố đã học); mặc định theo checkpoint. "
                         "Thư mục kết quả thêm hậu tố _dt<t>")
    ap.add_argument("--khu-re", type=float, default=KHU_RE_MAC_DINH,
                    help="Hệ số denoiser của HiFi-GAN (0,00025 = mặc định Matcha; app demo dùng 0,02). Khác mặc định: thư "
                         "mục kết quả thêm hậu tố _kr<v>, copy-synth ghi vào _vocoder_kr<v>/")
    ap.add_argument("--nhan", default=None, metavar="NHÃN",
                    help="Nhãn thêm vào cuối tên thư mục kết quả (_<nhãn>), vd. phân biệt các bộ audio mẫu của --speakers")
    args = ap.parse_args()
    if args.che_do == "audio" and not args.audio_mau:
        ap.error("--che-do audio cần --audio-mau <wav>")
    if args.nhan is not None and not re.fullmatch(r"[A-Za-z0-9.-]+", args.nhan):
        ap.error("--nhan chỉ gồm chữ không dấu, số, '.' và '-'")
    if args.khu_re < 0:
        ap.error("--khu-re phải >= 0")
    if args.vocoder == "hifigan_ft" and not args.hifigan_ft:
        ap.error("--vocoder hifigan_ft cần --hifigan-ft <g_...>")
    giai_doan_a = (args.cach_do_dai != "mau" or args.seed_theo_cau or args.dem_cau_ngan or args.the)
    if giai_doan_a and args.durations != "round":
        ap.error("--cach-do-dai, --seed-theo-cau, --dem-cau-ngan, --the chỉ dùng với --durations round")
    if args.so_mau < 3:
        ap.error("--so-mau phải >= 3")
    the_cau = doc_the(args.the) if args.the else {}
    if args.the and args.chi_dau_cham:
        ap.error("--the không dùng chung với --chi-dau-cham (bỏ dấu câu làm lệch chỉ số từ)")
    tk_2b = None
    if args.hai_luot:
        if not args.the or args.dem_cau_ngan or args.durations != "round" or args.che_do == "audio":
            ap.error("--hai-luot cần --the, --durations round, không --dem-cau-ngan, chế độ id hoặc id_audio")
        from tools_vi import hai_luot

        tk_2b = hai_luot.ThongKe2b(args.thong_ke_2b)

    ckpts = sorted({p for pattern in args.ckpt for p in glob.glob(pattern)})
    if not ckpts:
        folder = Path(args.ckpt[0]).parent
        have = sorted(p.name for p in folder.glob("*.ckpt")) if folder.is_dir() else []
        # Không phải lỗi: checkpoint mốc chỉ có sau mỗi 10 epoch. Thoát mã 0 để chuỗi lệnh (rsync phía sau) vẫn chạy.
        print(f"[CHƯA CÓ] không checkpoint nào khớp {args.ckpt}\n"
              f"  trong {folder}: {have or 'trống'}\n"
              f"  checkpoint mốc lưu sau mỗi 10 epoch, last.ckpt sau mỗi 5 epoch;\n"
              f"  nghe tạm bản mới nhất: --ckpt {folder}/last.ckpt")
        return

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    chay_vocoder = load_vocoder(args.vocoder, device, args.bigvgan_dir, hifigan_ft=args.hifigan_ft)  # mel -> np.float32 [N]
    hau_to = "" if args.vocoder == "hifigan" else f"_{args.vocoder}"
    if args.vocoder == "hifigan" and args.khu_re != KHU_RE_MAC_DINH:      # BigVGAN không có denoiser: bỏ qua --khu-re
        hau_to += f"_kr{args.khu_re:g}"

    def vocoder(mel):
        return chay_vocoder(mel, khu_re=args.khu_re)

    items = ipa_items(args)
    if args.the:
        items = [it for it in items if it[0] in the_cau]
        if not items:
            sys.exit(f"[LỖI] không câu nào của {args.filelist} có trong {args.the}")
    out = Path(args.out)
    (out / "_goc").mkdir(parents=True, exist_ok=True)
    jobs = []                             # (tên file ra, ipa, giọng, tên câu trong filelist)
    for uid, ipa, _real, spk_file in items:
        spks = args.spk or [spk_file if spk_file is not None else 0]
        if args.che_do == "audio":
            spks = [None]                 # ID rỗng của mô hình (audio_mau.id_rong); giọng do audio mẫu quyết định
        jobs += [(uid if len(spks) == 1 else f"{uid}_spk{s:02d}", ipa, s, uid) for s in spks]

    am_giong = {}                         # ID giọng của các câu cần sinh -> audio mẫu (chế độ id_audio, audio)
    can = {j[2] for j in jobs}
    if args.che_do == "id_audio" and not args.audio_mau:
        with open(args.speakers, encoding="utf-8", newline="") as fh:
            cot = {int(r["id"]): (r.get("audio_mau") or "").strip() for r in csv.DictReader(fh, delimiter="\t")}
        thieu = sorted(s for s in can if not cot.get(s))
        if thieu:
            sys.exit(f"[LỖI] {args.speakers}: giọng {thieu} chưa có cột audio_mau (chế độ id_audio)")
        am_giong = {s: cot[s] for s in can}
    elif args.che_do != "id":
        am_giong = {s: args.audio_mau for s in can}
    for s, p in am_giong.items():
        if not Path(p).is_file():
            sys.exit(f"[LỖI] không thấy audio mẫu {p} (giọng {s}); đường dẫn tương đối tính từ thư mục đang chạy")
    for uid, _ipa, real, _spk in items:
        if real and Path(real).is_file() and not (out / "_goc" / f"{uid}.wav").exists():
            shutil.copy2(real, out / "_goc" / f"{uid}.wav")
    if args.copy_synth:
        # Mốc trần của vocoder: mel của audio THẬT (đúng hàm và tham số mel lúc train, text_mel_datamodule.get_mel)
        # -> cùng vocoder. Khoảng cách _goc -> _vocoder là lỗi vocoder; _vocoder -> checkpoint là lỗi Matcha.
        vdir = out / f"_vocoder{hau_to}"
        vdir.mkdir(exist_ok=True)
        for uid, _ipa, real, _spk in items:
            if not real or not Path(real).is_file() or (vdir / f"{uid}.wav").exists():
                continue
            y, sr = sf.read(real, dtype="float32", always_2d=False)
            if sr != SAMPLE_RATE or y.ndim != 1:
                sys.exit(f"[LỖI] {real}: cần {SAMPLE_RATE} Hz mono, có {sr} Hz {y.shape}")
            mel = mel_spectrogram(torch.from_numpy(y)[None].to(device), 1024, 80, SAMPLE_RATE, 256, 1024, 0, 8000,
                                  center=False)
            sf.write(vdir / f"{uid}.wav", vocoder(mel), SAMPLE_RATE, subtype="PCM_16")
        print(f"[VOCODER] {vdir}: {len(list(vdir.glob('*.wav')))} câu")

    ls_giong = {}
    if args.length_scale_theo_giong:
        with open(args.length_scale_theo_giong, encoding="utf-8", newline="") as fh:
            ls_giong = {int(r["id"]): float(r["length_scale"]) for r in csv.DictReader(fh, delimiter="\t")
                        if (r.get("length_scale") or "").strip()}
        print(f"[LENGTH_SCALE] theo giọng: {ls_giong}")

    new_index = not (out / "index.tsv").exists()
    with (out / "index.tsv").open("a", encoding="utf-8") as index:
        if new_index:
            index.write("checkpoint\tid\tspk\tsteps\ttemperature\tlength_scale\tseconds\trtf\tipa\n")
        for ckpt in ckpts:
            tag = Path(ckpt).stem.replace("=", "")
            if tag == "last":
                # last.ckpt bị ghi đè mỗi 5 epoch -> đặt tên thư mục theo epoch thật để các lần nghe không đè nhau
                tag = f"last_epoch{torch.load(ckpt, map_location='cpu', weights_only=False)['epoch']:03d}"
            if args.durations == "round":
                tag += "_round"
            # Cấu hình suy luận khác mặc định ghi vào tên thư mục: nhiều cấu hình nằm chung một --out, không đè nhau,
            # và danh_gia.py so chúng trong cùng một bảng (thí nghiệm chỉ suy luận, không train lại)
            if args.steps != 10:
                tag += f"_s{args.steps}"
            if args.temperature != 0.667:
                tag += f"_t{args.temperature:g}"
            if args.length_scale_theo_giong:
                tag += "_lsgiong"
            elif args.length_scale != 1.0:
                tag += f"_ls{args.length_scale:g}"
            if args.chi_dau_cham and not args.text:
                tag += "_cham"
            if args.cfg_w != 1.0:
                tag += f"_cfg{args.cfg_w:g}-{args.cfg_kieu}"
            tag += hau_to_do_dai(args)
            tag += hau_to_giai_doan_a(args)
            tag += hau_to
            if args.che_do == "id_audio":
                tag += "_idaudio" + (f"-{Path(args.audio_mau).stem}" if args.audio_mau else "")
            elif args.che_do == "audio":
                tag += f"_audio-{Path(args.audio_mau).stem}"
            if args.nhan:
                tag += f"_{args.nhan}"
            if all((out / tag / f"{j[0]}.wav").exists() for j in jobs):
                print(f"[BỎ QUA] {tag}: đã sinh đủ {len(jobs)} câu")
                continue
            model = MatchaTTS.load_from_checkpoint(ckpt, map_location=device).eval()
            ngoai = sorted({j[2] for j in jobs if j[2] is not None and j[2] >= max(model.n_spks, 1)})
            if ngoai:
                sys.exit(f"[LỖI] {ckpt} có n_spks={model.n_spks}, không có giọng {ngoai}")
            if args.hai_luot and not getattr(getattr(model, "nhan_2b_cfg", None), "bat", False):
                sys.exit(f"[LỖI] {ckpt} không có điều kiện 2b (model.nhan_2b.bat): bỏ --hai-luot")
            if args.che_do != "id" and not model.audio_mau_cfg.bat:
                sys.exit(f"[LỖI] {ckpt} không có nhánh audio mẫu (model.audio_mau.bat: false): chỉ dùng --che-do id")
            if args.cfg_w != 1.0 and args.cfg_kieu != "mu_tb" and not model.audio_mau_cfg.bat:
                sys.exit(f"[LỖI] {ckpt} không có nhánh audio mẫu nên không có nhánh không điều kiện đã train: chỉ dùng "
                         f"--cfg-kieu mu_tb")
            kiem_do_dai(model, ckpt, args)
            am_mel = {}                   # đường dẫn -> (mel đã chuẩn hóa theo mel stats của checkpoint này, thông tin)
            for p in sorted(set(am_giong.values())):
                mel, tt = doc_audio_mau_cho(model, p)
                am_mel[p] = (mel.to(device)[None], tt)
            (out / tag).mkdir(parents=True, exist_ok=True)
            if am_mel:
                with (out / tag / "audio_mau.tsv").open("w", encoding="utf-8", newline="\n") as fh:
                    fh.write("spk\taudio_mau\tbat_dau_giay\tso_khung\tti_le_tieng_noi\n")
                    for s, p in sorted(am_giong.items(), key=lambda kv: str(kv[0])):
                        tt = am_mel[p][1]
                        fh.write(f"{model.audio_mau_cfg.id_rong if s is None else s}\t{p}\t{tt['bat_dau_giay']}\t"
                                 f"{tt['so_khung']}\t{tt['ti_le_tieng_noi']}\n")
            print(f"\n=== {ckpt} -> {out / tag}" + (f" (chế độ {args.che_do})" if args.che_do != "id" else "")
                  + (f" (CFG w {args.cfg_w:g}, nhánh {args.cfg_kieu})" if args.cfg_w != 1.0 else ""))
            for uid, ipa, spk_id, goc in jobs:
                t0 = time.perf_counter()
                am = am_mel[am_giong[spk_id]][0] if am_giong else None
                spk_goc = spk_id
                if spk_id is None:
                    spk_id = model.audio_mau_cfg.id_rong
                ls = ls_giong.get(spk_id, args.length_scale)
                kw_c = kw_do_dai(args)
                if args.hai_luot:             # 2b: hai lượt, ghi lượt 2; số đo từng từ có thẻ vào hai_luot.tsv
                    kq = hai_luot.sinh_hai_luot(
                        model, ipa, spk_goc, the_cau.get(goc), vocoder, tk_2b.cua(spk_id), n_timesteps=args.steps,
                        temperature=args.temperature, length_scale=ls, audio_mau=am, cach_do_dai=args.cach_do_dai,
                        so_mau=args.so_mau, seed=seed_cua(goc) if args.seed_theo_cau else None,
                        ngat_mac_dinh=args.ngat_giay, **kw_c)
                    hai_luot.ghi_dong(out / tag / "hai_luot.tsv", hai_luot.dong_do(uid, spk_id, kq))
                    output, ipa = kq["luot_2"], kq["ipa"]
                elif args.durations == "round":
                    output = sinh_ipa(model, ipa, spk_goc, args.steps, args.temperature, ls, audio_mau=am,
                                      cfg_w=args.cfg_w, cfg_kieu=args.cfg_kieu, cach_do_dai=args.cach_do_dai,
                                      so_mau=args.so_mau, seed=seed_cua(goc) if args.seed_theo_cau else None,
                                      the=the_cau.get(goc), dem=args.dem_cau_ngan, ngat_mac_dinh=args.ngat_giay, **kw_c)
                    ipa = output["ipa"]
                else:
                    seq = intersperse(text_to_sequence(ipa, ["ipa_passthrough"])[0], 0)
                    x = torch.tensor(seq, dtype=torch.long, device=device)[None]
                    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
                    spk = None if spk_goc is None else torch.tensor([spk_goc], device=device)
                    output = model.synthesise(x, x_lengths, n_timesteps=args.steps, temperature=args.temperature,
                                              spks=spk, length_scale=ls, audio_mau=am, cfg_w=args.cfg_w,
                                              cfg_kieu=args.cfg_kieu, **kw_c)
                wav = kq["wav_2"] if args.hai_luot else vocoder(output["mel"])
                elapsed = time.perf_counter() - t0
                seconds = wav.shape[-1] / SAMPLE_RATE
                sf.write(out / tag / f"{uid}.wav", wav, SAMPLE_RATE, subtype="PCM_16")
                index.write(f"{tag}\t{uid}\t{spk_id}\t{args.steps}\t{args.temperature}\t{ls}\t"
                            f"{seconds:.2f}\t{elapsed / max(seconds, 1e-6):.3f}\t{ipa}\n")
                print(f"  {uid}  spk {spk_id}  {seconds:5.2f}s  rtf {elapsed / max(seconds, 1e-6):.3f}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

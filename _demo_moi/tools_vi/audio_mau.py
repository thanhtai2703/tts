# -*- coding: utf-8 -*-
"""
Audio mẫu (speech prompt) cho mô hình lai ID + audio mẫu: đoạn mel khoảng 3 s của giọng cần bắt chước. Đây là audio,
không phải đoạn mô tả bằng chữ. Không cần văn bản của audio mẫu.

  doc_audio_mau(nguon, mel_mean, mel_std)   -> (mel đã chuẩn hóa [80, so_khung], thông tin)
  doc_audio_mau_cho(model, nguon)           -> như trên, lấy mel stats và so_khung từ mô hình

Các bước (CODE_MO_HINH_LAI.md bước 5):
  1. Đọc wav (hoặc (sr, mảng) của Gradio), trộn về mono, đưa về 22 050 Hz bằng soxr VHQ như build_da_giong.py.
  2. Tùy chọn lufs: đưa độ to về mức đó (pyloudnorm, chặn đỉnh -1 dBFS), dùng cho audio người dùng tải lên. Dữ liệu đã
     dựng bằng build_da_giong.py / build_pho_nen.py đã ở -20 LUFS theo giọng, nên mặc định không đổi độ to.
  3. Mel đúng như text_mel_datamodule.get_mel: matcha.utils.audio.mel_spectrogram, n_fft 1024, 80 kênh, hop 256,
     win 1024, 0–8 kHz, center=False.
  4. Khung có tiếng nói: năng lượng khung (tính từ mel) cao hơn phân vị 95 % của chính đoạn đó trừ nguong_db dB.
     Cửa sổ so_khung khung có nhiều khung tiếng nói nhất; hòa nhau thì lấy cửa sổ gần giữa vùng có tiếng nhất (vùng
     có tiếng = từ khung có tiếng đầu tiên tới cuối cùng, tức đã bỏ lặng đầu cuối).
  5. Chuẩn hóa (mel - mel_mean) / mel_std, đúng như dữ liệu train.
Audio ngắn hơn so_khung khung: dùng cả đoạn (ít khung hơn lúc train) và ghi "ngan" trong thông tin.
"""
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 22050
N_FFT, N_MELS, HOP, WIN, FMIN, FMAX = 1024, 80, 256, 1024, 0, 8000


def doc_wav(nguon, sr_dich=SR):
    """Đường dẫn wav hoặc (sr, mảng numpy) -> np.float32 mono ở sr_dich."""
    if isinstance(nguon, (str, Path)):
        x, sr = sf.read(str(nguon), dtype="float32", always_2d=False)
    else:
        sr, x = nguon
        x = np.asarray(x)
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
        elif x.dtype.kind == "u":
            x = x.astype(np.float32) / float(np.iinfo(x.dtype).max) * 2.0 - 1.0
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        # soundfile và Gradio trả [mẫu, kênh]
        x = x.mean(axis=1 if x.shape[0] >= x.shape[1] else 0)
    if sr != sr_dich:
        import soxr

        x = soxr.resample(x, sr, sr_dich, quality="VHQ").astype(np.float32)
    return x


def chinh_do_to(x, lufs, sr=SR):
    """Đưa độ to tích hợp về `lufs` LUFS, chặn để đỉnh không vượt -1 dBFS (cùng cách build_da_giong.py)."""
    import pyloudnorm

    l_hien = pyloudnorm.Meter(sr).integrated_loudness(x.astype(np.float64))
    if not np.isfinite(l_hien):
        return x, 0.0
    dinh = 20 * np.log10(np.abs(x).max() + 1e-12)
    g = min(lufs - l_hien, -1.0 - dinh)
    return (x * np.float32(10 ** (g / 20))).astype(np.float32), float(g)


def mel_log(x):
    """np.float32 [N] ở 22 050 Hz -> log-mel torch [80, T] (chưa chuẩn hóa), như text_mel_datamodule.get_mel."""
    from matcha.utils.audio import mel_spectrogram

    y = torch.from_numpy(np.clip(x, -1.0, 1.0).astype(np.float32))[None]
    return mel_spectrogram(y, N_FFT, N_MELS, SR, HOP, WIN, FMIN, FMAX, center=False).squeeze(0)


def khung_tieng_noi(mel, nguong_db=35.0):
    """bool [T]: năng lượng khung (10 log10 tổng |X|^2 trên các dải mel) > phân vị 95 % - nguong_db."""
    db = 10.0 * torch.logsumexp(2.0 * mel.double(), dim=0) / math.log(10.0)
    return db > torch.quantile(db, 0.95) - nguong_db


def chon_cua_so(tieng, so_khung, thu_hang=0):
    """(khung bắt đầu, số khung) của cửa sổ có nhiều khung tiếng nói nhất.

    thu_hang > 0 (zero-shot mức 1, mục 3.7 "Z2", cách chọn 1 trong nhiều bản): cửa sổ tốt thứ thu_hang + 1, chọn lần lượt
    như trên, mỗi cửa sổ bắt đầu cách các cửa sổ đã chọn ít nhất nửa cửa sổ; hết chỗ (audio ngắn) thì trả cửa sổ cuối cùng
    chọn được. thu_hang = 0: y hệt cách cũ."""
    n = int(tieng.numel())
    if n <= so_khung:
        return 0, n
    co = tieng.nonzero().squeeze(-1)
    if co.numel() == 0:
        return (n - so_khung) // 2, so_khung
    tam = (int(co[0]) + int(co[-1]) + 1) / 2
    c = torch.nn.functional.pad(torch.cumsum(tieng.long(), 0), (1, 0))
    dem = c[so_khung:] - c[:-so_khung]                       # dem[s] = số khung tiếng nói trong [s, s + so_khung)
    vi_tri = torch.arange(dem.numel())
    con = torch.ones(dem.numel(), dtype=torch.bool)          # vị trí còn được chọn
    s = None
    for _ in range(int(thu_hang) + 1):
        if not bool(con.any()):
            break
        d = dem.masked_fill(~con, -1)
        ung_vien = (d == d.max()).nonzero().squeeze(-1)
        s = int(ung_vien[torch.argmin((ung_vien.double() + so_khung / 2 - tam).abs())])
        con &= (vi_tri - s).abs() >= so_khung // 2
    return s, so_khung


def doc_audio_mau(nguon, mel_mean, mel_std, so_khung=259, lufs=None, nguong_db=35.0, thu_hang=0):
    x = doc_wav(nguon)
    g = 0.0
    if lufs is not None:
        x, g = chinh_do_to(x, lufs)
    mel = mel_log(x)
    tieng = khung_tieng_noi(mel, nguong_db)
    s, n = chon_cua_so(tieng, so_khung, thu_hang)
    doan = mel[:, s: s + n]
    thong_tin = {"giay_goc": round(len(x) / SR, 3), "bat_dau_giay": round(s * HOP / SR, 3), "bat_dau_khung": s, "so_khung": n,
                 "ti_le_tieng_noi": round(float(tieng[s: s + n].float().mean()), 3), "ngan": n < so_khung,
                 "gain_db": round(g, 2)}
    return ((doan - float(mel_mean)) / float(mel_std)).float(), thong_tin


def doc_mel_day_du(nguon, mel_mean, mel_std, lufs=None):
    """H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8): TOÀN BỘ audio mẫu thành mel đã chuẩn hóa [80, T], không cắt cửa sổ, để đặt
    trước phần cần sinh ở decoder (mel cho sẵn). Đọc, đổi tần số, chỉnh độ to (lufs) như doc_audio_mau. Trả (mel, thông
    tin: giay_goc, so_khung, gain_db)."""
    x = doc_wav(nguon)
    g = 0.0
    if lufs is not None:
        x, g = chinh_do_to(x, lufs)
    mel = mel_log(x)
    return (((mel - float(mel_mean)) / float(mel_std)).float(),
            {"giay_goc": round(len(x) / SR, 3), "so_khung": int(mel.shape[-1]), "gain_db": round(g, 2)})


def cat_wav(nguon, thong_tin):
    """Đoạn sóng âm 22 050 Hz ứng với cửa sổ mel đã chọn (khung k ~ mẫu [k*HOP, (k+1)*HOP)): để nghe lại và để đo
    SECS giữa câu sinh và đúng 3 s audio mẫu mô hình đã nhận."""
    x = doc_wav(nguon)
    s = thong_tin["bat_dau_khung"] * HOP
    return x[s: s + thong_tin["so_khung"] * HOP]


def doc_audio_mau_cho(model, nguon, lufs=None, nguong_db=35.0):
    if not model.audio_mau_cfg.bat:
        raise ValueError("mô hình không có nhánh audio mẫu (model.audio_mau.bat: false)")
    return doc_audio_mau(nguon, model.mel_mean, model.mel_std, model.audio_mau_cfg.so_khung, lufs, nguong_db)

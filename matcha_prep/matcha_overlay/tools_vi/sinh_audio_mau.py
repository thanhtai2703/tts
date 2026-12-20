#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sinh hàng loạt để đo Cổng 1 (docs/KE_HOACH_KHOA_LUAN.md mục 6.5; matcha_prep/CODE_MO_HINH_LAI.md bước 8). Chạy từ thư
mục gốc Matcha-TTS. "Audio mẫu" = đoạn audio ~3 s của giọng cần bắt chước (không phải mô tả bằng chữ).

  # Chế độ audio mẫu (zero-shot) trên val PhoAudiobook (người chưa gặp): mỗi câu hai bản, cùng seed
  #   <id>.wav       audio mẫu = 3 s có tiếng nói nhiều nhất của một câu KHÁC của cùng người
  #   <id>_khac.wav  audio mẫu của NGƯỜI KHÁC (đối chứng: mô hình có dùng audio mẫu thì bản này phải khác giọng)
  python3 tools_vi/sinh_audio_mau.py --ckpt "logs/pho_nen_thu/checkpoints/pho_nen_thu_step=*.ckpt" \
      --tsv data/pho_nen/val_zs.tsv --out listen_zs --temperature 0.3
  # Chế độ chọn giọng (ID + audio mẫu cố định của giọng, cột audio_mau của --speakers) trên một filelist val: gọi
  # synth_checkpoints.py --che-do id_audio. Huấn luyện trước: val PhoAudiobook (200 người đã có trong train), audio mẫu
  # cố định = câu train đầu tiên của từng người (audio_mau_val.tsv, THUE_MAY.md 10.6). Tinh chỉnh: val dự án + speakers.tsv
  python3 tools_vi/sinh_audio_mau.py --ckpt "..." --du-an data/pho_nen/filelists/val.txt \
      --speakers data/pho_nen/audio_mau_val.tsv --out listen_val --temperature 0.3
Rồi đo: matcha_prep/danh_gia.py --audio-mau --listen listen_zs (bảng Cổng 1) và danh_gia.py --listen listen_val --data
data/pho_nen (chế độ chọn giọng; val dự án thì --data data/da_giong_v2b).

Kết quả (--tsv): <out>/<checkpoint>/<id>.wav và <id>_khac.wav, <out>/_goc/<id>.wav (audio thật),
<out>/_audio_mau/<id câu nguồn>.wav (đúng 3 s audio mẫu mô hình nhận), <out>/cap.tsv (file -> audio mẫu, loại, văn bản),
<out>/index.tsv (RTF). Chọn câu nguồn audio mẫu bằng seed cố định (--seed), độc lập với checkpoint.
CFG khi sinh (sửa đổi B): --cfg-w <w> --cfg-kieu giong|tat_ca|mu_tb như synth_checkpoints.py; thư mục thêm hậu tố
_cfg<w>-<kiểu>, cùng seed nên các giá trị w so được theo cặp câu.
Cách sinh zero-shot của web (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, P3 luật 6): --cach-do-dai tb (K1, hậu tố _k1),
--seed-theo-cau (seed của từng câu đưa vào synthesise_rounded như giai đoạn A, hậu tố _sc), --khu-re 0.02 (hậu tố _kr0.02).
Đo zero-shot tầng 1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, Z1; matcha_prep/zs_tang1.py gọi script này):
  --vocoder hifigan_ft --hifigan-ft <g_...>   vocoder tinh chỉnh của 5 giọng dự án (hậu tố _hifigan_ft)
  --giay-audio-mau 6                          audio mẫu dài 6 s thay cho so_khung của mô hình (3 s), hậu tố _am6s; file
                                              _audio_mau/<id>_am6s.wav
  --audio-mau-rieng a.wav b.wav               audio mẫu của người dùng, đọc như tab zero-shot của web (-20 LUFS, cửa sổ có
                                              nhiều tiếng nói nhất). Chỉ sinh các dòng này: mỗi file x --n câu đích đầu của
                                              --tsv (chỉ lấy văn bản); bản _khac dùng audio mẫu của người trong --tsv. id =
                                              <tên file>__<id câu>; _goc/<id>.wav chỉ là bản chép của file người dùng (không
                                              có câu thật) để danh_gia.py chạy được: đừng đọc các cột so với audio thật.
  --khong-khac                                bỏ bản _khac (nhanh gấp đôi trên CPU); đo bằng zs_tang1.py do, vì
                                              danh_gia.py --audio-mau cần đủ hai bản
Đo zero-shot mức 1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, Z2; matcha_prep/zs_muc1.py gọi script này), chỉ chỉnh lúc sinh:
  --gan-nhat gan_nhat.tsv --k-gan-nhat K      thay ID rỗng bằng ID trộn của K người train gần audio mẫu nhất (bảng của
                                              zs_muc1.py gan-nhat, WavLM-SV); vector ghi vào hàng tạm id_rong - 1 của bảng
                                              ID, trọng số theo độ giống, giữ độ dài trung bình của các hàng; hậu tố _knn<K>
  --cfg-khoang TU DEN                         CFG chỉ ở các bước Euler có t trong [TU, DEN); hậu tố -ck<TU>-<DEN> sau _cfg
  --ung-vien W S                              mỗi câu W x S bản: cửa sổ audio mẫu tốt thứ 1..W (audio_mau.chon_cua_so
                                              thu_hang), seed thứ 1..S (seed 1 = seed của câu); file <id>__w<r>s<s>.wav, loai
                                              ung_vien; bản w1s1 trùng cách thường. Chọn bản bằng zs_muc1.py do. Hậu tố
                                              _uv<W>x<S>; cần --khong-khac
Bước Z3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4; matcha_prep/zs_z3.py gọi script này):
  --sway S                                    sway sampling của F5 cho bộ giải Euler (CFM.forward), s trong
                                              [-1, 0,876]; 0 = lưới đều như cũ. Hậu tố _sw<S> sau _cfg
  --nhan-vocoder TÊN                          nhãn của bộ sinh --hifigan-ft trong tên thư mục: hậu tố
                                              _hifigan_ft-<TÊN> thay cho _hifigan_ft (so nhiều mốc vocoder)
H1 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8; matcha_prep/zs_h1.py gọi script này), checkpoint có model.tien_to.bat:
  --tien-to cau                               decoder nhận cả câu nguồn audio mẫu (lời: cột ipa của --tsv) làm mel cho sẵn;
                                              encoder vẫn nhận cửa sổ 3 s như thường. Hậu tố _tt-cau
  --tien-to cua_so                            chỉ các từ nằm trọn trong cửa sổ 3 s của encoder (cắt theo MAS, tien_to_cua_so),
                                              file _audio_mau/<id>_tt-cs.wav là đúng đoạn đó. Hậu tố _tt-cs
  --loi-audio-mau loi.tsv                     lời (IPA) của audio mẫu riêng: cột nguon_id (rieng_<tên file>), ipa; cần cho
                                              --audio-mau-rieng khi có --tien-to
  --thay-dau                                  (cần --tien-to) trước mỗi bước Euler đặt lại vùng mel cho sẵn của x_t đúng dạng
                                              lúc train (synthesise_rounded thay_dau, mục 3.8.4 "G1 lần 2"). Hậu tố -td sau
                                              _tt-cau / _tt-cs
  Mô hình H1 buộc (model.tien_to.bo_giong_khi_co): khi có --tien-to, encoder không nhận audio mẫu, dùng ID rỗng (như lúc
  train); cửa sổ 3 s vẫn được chọn (để ghi _audio_mau và cho --tien-to cua_so).
Bước 2, thử nghiệm vector người nói (model.vector_ngoai; docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4):
  --vector-ngoai DIR                          DIR có xvector.npy và chi_muc.tsv (tools_vi/trich_xvector.py) chứa vector của
                                              cả câu nguồn audio mẫu (cột wav trùng cột wav của --tsv); hậu tố _vn
Vòng chẩn đoán sau bước 3 (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4; matcha_prep/zs_chan_doan.py gọi script này):
  --chi-dich ids.txt                          chỉ các câu có id trong file (mỗi dòng một id) làm câu đích; mọi câu của --tsv
                                              vẫn làm được nguồn audio mẫu (người đã gặp: câu val làm đích, audio mẫu cắt
                                              trong câu train của cùng người). Seed của từng câu không đổi
  --che-do id | id_audio                      chọn giọng cho người có ID trong bảng (cột spk của --tsv): id = chỉ ID, không
                                              audio mẫu; id_audio = ID + audio mẫu. Mặc định audio = zero-shot (ID rỗng +
                                              audio mẫu) như cũ. Hậu tố _cdid / _cdidam
  --chep-lai                                  không sinh: mel của câu thật (hàm mel lúc train) qua vocoder đã chọn, cùng khử rè
                                              (mốc của riêng vocoder); thư mục chep_lai[_<vocoder>][_kr<v>]; không cần --ckpt.
                                              Chạy sau một cách sinh có audio mẫu trong cùng --out để cột audio_mau_wav có file
"""
import argparse
import csv
import glob
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from matcha.text import text_to_sequence  # noqa: E402
from matcha.utils.utils import intersperse  # noqa: E402
from tools_vi.audio_mau import HOP, SR, cat_wav, doc_audio_mau, doc_mel_day_du, doc_wav  # noqa: E402
from tools_vi.synth_checkpoints import (  # noqa: E402
    CACH_DO_DAI,
    CFG_KIEU,
    KHU_RE_MAC_DINH,
    SO_MAU_K1,
    ghep_tien_to,
    hau_to_do_dai,
    hau_to_giai_doan_a,
    kiem_do_dai,
    kw_do_dai,
    synthesise_rounded,
    tien_to_cua_so,
)
from tools_vi.vocoders import load as load_vocoder  # noqa: E402

COT_CAP = ["dieu_kien", "file", "id", "loai", "speaker", "audio_mau_id", "audio_mau_speaker", "audio_mau_wav",
           "am_bat_dau_giay", "am_so_khung", "text_norm"]
LUFS_TAI_LEN = -20.0      # = tools_vi/app.py lufs_tai_len(): audio người dùng tải lên được đưa về mức này


def doc_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def chon_cau(rows, n, seed, chi=None):
    """Câu đích: lần lượt từng người (vòng tròn) để n câu đầu đã phủ đủ người; mỗi câu một câu nguồn audio mẫu cùng
    người (khác câu) và một câu của người khác, chọn bằng seed riêng từng câu.
    chi (--chi-dich): tập id được làm câu đích (lọc trước khi lấy n câu đầu); mọi câu vẫn làm được nguồn audio mẫu, và
    seed của từng câu chỉ phụ thuộc id nên không đổi. None = mọi câu, như cũ."""
    theo = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["speaker"], r["id"])):
        theo[r["speaker"]].append(r)
    thieu = sorted(s for s, rs in theo.items() if len(rs) < 2)
    if thieu or len(theo) < 2:
        sys.exit(f"[LỖI] cần >= 2 người và >= 2 câu mỗi người (người có 1 câu: {thieu})")
    hang = [list(rs) for _, rs in sorted(theo.items())]
    dich = []
    while any(hang):
        for rs in hang:
            if rs:
                dich.append(rs.pop(0))
    if chi is not None:
        la = sorted(set(chi) - {r["id"] for r in rows})
        if la:
            sys.exit(f"[LỖI] --chi-dich có id không có trong --tsv: {la[:5]}")
        dich = [r for r in dich if r["id"] in chi]
    dich = dich[:n] if n else dich
    cap = []
    for r in dich:
        g = random.Random(f"{seed}/{r['id']}")
        dung = g.choice([c for c in theo[r["speaker"]] if c["id"] != r["id"]])
        khac = g.choice([c for s, rs in sorted(theo.items()) if s != r["speaker"] for c in rs])
        cap.append((r, dung, khac, g.randrange(2**31)))
    return cap


def ten_thu_muc(ckpt, args):
    tag = Path(ckpt).stem.replace("=", "")
    if tag == "last":
        tag = f"last_epoch{torch.load(ckpt, map_location='cpu', weights_only=False)['epoch']:03d}"
    tag += "_round" if args.durations == "round" else ""
    tag += f"_s{args.steps}" if args.steps != 10 else ""
    tag += f"_t{args.temperature:g}"
    if args.cfg_w != 1.0:
        tag += f"_cfg{args.cfg_w:g}-{args.cfg_kieu}"
        if args.cfg_khoang:
            tag += f"-ck{args.cfg_khoang[0]:g}-{args.cfg_khoang[1]:g}"
    tag += f"_sw{args.sway:g}" if getattr(args, "sway", 0.0) else ""
    tag += hau_to_do_dai(args)
    tag += hau_to_giai_doan_a(args)                       # _k1 / _k2, _sc (như synth_checkpoints.py)
    tag += {"id": "_cdid", "id_audio": "_cdidam"}.get(getattr(args, "che_do", "audio"), "")
    tag += hau_to_am(args)
    tag += {"cau": "_tt-cau", "cua_so": "_tt-cs"}.get(args.tien_to, "")
    tag += "-td" if getattr(args, "thay_dau", False) else ""
    tag += "_vn" if getattr(args, "vector_ngoai", None) else ""
    tag += f"_knn{args.k_gan_nhat}" if args.gan_nhat else ""
    tag += f"_uv{args.ung_vien[0]}x{args.ung_vien[1]}" if args.ung_vien else ""
    return tag + (f"_kr{args.khu_re:g}" if args.vocoder in ("hifigan", "hifigan_ft") and args.khu_re != KHU_RE_MAC_DINH
                  else "")


def hau_to_vocoder(args) -> str:
    """Hậu tố vocoder của tên thư mục: "" (HiFi-GAN universal), _bigvgan, _hifigan_ft, hoặc _hifigan_ft-<nhãn> khi có
    --nhan-vocoder (Z3: so nhiều mốc bộ sinh tinh chỉnh trong cùng thư mục kết quả)."""
    if args.vocoder == "hifigan":
        return ""
    nhan = getattr(args, "nhan_vocoder", None)
    return f"_{args.vocoder}" + (f"-{nhan}" if nhan and args.vocoder == "hifigan_ft" else "")


def hau_to_am(args) -> str:
    """Hậu tố của --giay-audio-mau, dùng cho cả tên thư mục và tên file _audio_mau."""
    return f"_am{args.giay_audio_mau:g}s" if args.giay_audio_mau is not None else ""


def doc_am(model, nguon, args, lufs=None, thu_hang=0):
    """Audio mẫu như web (tools_vi/audio_mau.py): cửa sổ có nhiều tiếng nói nhất, dài so_khung của mô hình (3 s) hoặc
    --giay-audio-mau. lufs: -20 cho audio người dùng (như tab zero-shot của app), None cho dữ liệu đã chuẩn hóa.
    thu_hang: cửa sổ tốt thứ thu_hang + 1 (--ung-vien); 0 = cửa sổ của web."""
    so_khung = model.audio_mau_cfg.so_khung if args.giay_audio_mau is None else round(args.giay_audio_mau * SR / HOP)
    return doc_audio_mau(nguon, model.mel_mean, model.mel_std, so_khung, lufs, thu_hang=thu_hang)


def ten_am(i, args, thu_hang=0):
    """Tên file _audio_mau của nguồn i: cửa sổ thứ hạng 0 giữ tên cũ, thứ hạng r > 0 thêm _w<r + 1>."""
    return f"{i}{hau_to_am(args)}" + (f"_w{thu_hang + 1}" if thu_hang else "")


def doc_gan_nhat(path, k):
    """Bảng của matcha_prep/zs_muc1.py gan-nhat: nguon_id -> [(ID người train, độ giống WavLM-SV)] k người đầu."""
    out = {}
    for r in doc_tsv(path):
        ids = [int(v) for v in r["ids"].split(",") if v]
        sims = [float(v) for v in r["sims"].split(",") if v]
        if len(ids) < k or len(ids) != len(sims):
            sys.exit(f"[LỖI] {path}: dòng {r['nguon_id']} có {len(ids)} người, cần >= {k}")
        out[r["nguon_id"]] = list(zip(ids, sims))[:k]
    return out


def vector_tron(bang, lan_can):
    """ID trộn của các người gần nhất: trung bình các hàng của bảng ID, trọng số tỉ lệ độ giống (âm thì 0), rồi đưa độ dài
    về trung bình có trọng số độ dài các hàng (trung bình nhiều vector làm ngắn vector). k = 1: đúng hàng của người đó."""
    ids = torch.tensor([i for i, _ in lan_can], dtype=torch.long, device=bang.device)
    w = torch.tensor([max(s, 0.0) for _, s in lan_can], dtype=bang.dtype, device=bang.device)
    if float(w.sum()) <= 0.0:
        w = torch.ones_like(w)
    w = w / w.sum()
    v = bang[ids]
    tron = (w[:, None] * v).sum(0)
    return tron * ((w * v.norm(dim=-1)).sum() / tron.norm().clamp_min(1e-8))


def nguon_cua(c, lufs=None):
    return {"id": c["id"], "wav": c["wav"], "speaker": c["speaker"], "lufs": lufs, "ipa": c.get("ipa")}


def doc_loi(path) -> dict:
    """--loi-audio-mau: nguon_id -> IPA lời của audio mẫu riêng (H1)."""
    return {r["nguon_id"]: r["ipa"] for r in doc_tsv(path)}


def doc_vector_ngoai(thu_muc):
    """Bước 2: thư mục của tools_vi/trich_xvector.py -> {đường dẫn wav: vector float32 [kenh]}."""
    import numpy as np

    d = Path(thu_muc)
    bang = np.load(d / "xvector.npy").astype(np.float32)
    return {r["wav"]: bang[int(r["hang"])] for r in doc_tsv(d / "chi_muc.tsv")}


def ghi_cap(out, moi, dieu_kien):
    path = out / "cap.tsv"
    cu = [r for r in doc_tsv(path) if r["dieu_kien"] not in dieu_kien] if path.is_file() else []
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(COT_CAP) + "\n")
        for r in cu + moi:
            fh.write("\t".join(str(r[k]) for k in COT_CAP) + "\n")


def ten_chep_lai(args) -> str:
    """Thư mục của --chep-lai: chep_lai, thêm _<vocoder> nếu không phải HiFi-GAN universal, _kr<v> nếu khử rè khác mặc định."""
    return ("chep_lai" + ("" if args.vocoder == "hifigan" else f"_{args.vocoder}")
            + (f"_kr{args.khu_re:g}" if args.vocoder in ("hifigan", "hifigan_ft") and args.khu_re != KHU_RE_MAC_DINH else ""))


def chep_lai(args, out, viec, device):
    """--chep-lai (vòng chẩn đoán, mục 3.8.4): mốc của riêng vocoder trên đúng các câu đích. Mel của câu thật (đúng hàm và
    tham số mel lúc train, như synth_checkpoints.py --copy-synth) qua vocoder đã chọn, cùng hệ số khử rè. Dòng cap.tsv giữ
    nguồn audio mẫu của câu (cùng chon_cau) cho đúng định dạng; audio mẫu không được dùng."""
    from matcha.utils.audio import mel_spectrogram

    vocoder = load_vocoder(args.vocoder, device, args.bigvgan_dir, hifigan_ft=args.hifigan_ft)
    tag = ten_chep_lai(args)
    (out / tag).mkdir(parents=True, exist_ok=True)
    moi = []
    print(f"\n=== chép lại (mel thật -> {args.vocoder}, khử rè {args.khu_re:g}) -> {out / tag}")
    for i_dich, r, dung, _khac, _hat in viec:
        y, sr = sf.read(r["wav"], dtype="float32", always_2d=False)
        if sr != SR or y.ndim != 1:
            sys.exit(f"[LỖI] {r['wav']}: cần {SR} Hz mono, có {sr} Hz {y.shape}")
        with torch.inference_mode():
            mel = mel_spectrogram(torch.from_numpy(y)[None].to(device), 1024, 80, SR, HOP, 1024, 0, 8000, center=False)
            wav = vocoder(mel, khu_re=args.khu_re)
        sf.write(out / tag / f"{i_dich}.wav", wav, SR, subtype="PCM_16")
        moi.append({"dieu_kien": tag, "file": f"{tag}/{i_dich}.wav", "id": i_dich, "loai": "cung_nguoi",
                    "speaker": dung["speaker"], "audio_mau_id": dung["id"], "audio_mau_speaker": dung["speaker"],
                    "audio_mau_wav": f"_audio_mau/{ten_am(dung['id'], args)}.wav", "am_bat_dau_giay": "",
                    "am_so_khung": "", "text_norm": r["text_norm"]})
        print(f"  {i_dich:40s} chép lại  {wav.shape[-1] / SR:5.2f}s")
    ghi_cap(out, moi, {tag})
    print(f"\n[XONG] {out}/cap.tsv ({len(moi)} file chép lại trong {tag}/)")


@torch.inference_mode()
def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, nargs="+", help="Đường dẫn hoặc glob (trong ngoặc kép); không cần với --chep-lai")
    ap.add_argument("--tsv", default=None, help="val_zs.tsv / test_pabu.tsv của build_pho_nen.py: chế độ audio mẫu")
    ap.add_argument("--du-an", default=None, metavar="FILELIST",
                    help="Filelist val (PhoAudiobook hoặc dự án): chế độ id_audio qua synth_checkpoints.py (cần --speakers "
                         "có cột id, audio_mau)")
    ap.add_argument("--speakers", default="vi_tts/matcha_prep/speakers.tsv")
    ap.add_argument("--n", type=int, default=0, help="Chỉ n câu đích (0 = tất cả)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--durations", choices=["round", "ceil"], default="round")
    ap.add_argument("--vocoder", choices=["hifigan", "bigvgan", "hifigan_ft"], default="hifigan")
    ap.add_argument("--hifigan-ft", default=None,
                    help="Bộ sinh HiFi-GAN tinh chỉnh (g_<bước> của tools_vi/train_hifigan.py) cho --vocoder hifigan_ft")
    ap.add_argument("--bigvgan-dir", default=str(Path(__file__).resolve().parents[1] / "third_party" / "BigVGAN"))
    ap.add_argument("--giay-audio-mau", type=float, default=None,
                    help="Độ dài audio mẫu (giây) thay cho so_khung của mô hình (3 s); hậu tố _am<giây>s")
    ap.add_argument("--audio-mau-rieng", nargs="+", default=None, metavar="WAV",
                    help="Audio mẫu của người dùng (đọc như tab zero-shot của web, -20 LUFS): chỉ sinh các dòng này, mỗi "
                         "file x --n câu đích đầu của --tsv (xem đầu file)")
    ap.add_argument("--khong-khac", action="store_true",
                    help="Không sinh bản _khac (audio mẫu người khác), nhanh gấp đôi. Khi đó đo bằng matcha_prep/zs_tang1.py "
                         "do (danh_gia.py --audio-mau cần đủ hai bản)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cfg-w", type=float, default=1.0,
                    help="CFG khi sinh (sửa đổi B), như synth_checkpoints.py; 1 = tắt. Thư mục thêm hậu tố _cfg<w>-<kiểu>")
    ap.add_argument("--cfg-kieu", choices=CFG_KIEU, default="giong",
                    help="Nhánh không điều kiện: giong (bỏ ID và audio mẫu), tat_ca (bỏ cả mu lẫn ID), mu_tb (P-Flow)")
    ap.add_argument("--dur-so-buoc", type=int, default=None,
                    help="Sửa đổi C (bộ độ dài flow): số bước Euler khi lấy mẫu độ dài, như synth_checkpoints.py; hậu tố _ds<n>")
    ap.add_argument("--dur-temperature", type=float, default=None,
                    help="Sửa đổi C: temperature khi lấy mẫu độ dài, như synth_checkpoints.py; hậu tố _dt<t>")
    ap.add_argument("--cach-do-dai", choices=CACH_DO_DAI, default="mau",
                    help="Như synth_checkpoints.py: mau = K0, tb = K1 (cách của web), chan = K2. Hậu tố _k1, _k2")
    ap.add_argument("--so-mau", type=int, default=SO_MAU_K1, help="Số mẫu độ dài của K1")
    ap.add_argument("--seed-theo-cau", action="store_true",
                    help="Seed riêng từng câu (đã có, chọn bằng --seed) đưa vào synthesise_rounded như giai đoạn A: độ dài "
                         "và nhiễu decoder rút từ seed riêng. Hậu tố _sc")
    ap.add_argument("--khu-re", type=float, default=KHU_RE_MAC_DINH,
                    help="Hệ số denoiser của HiFi-GAN (web zero-shot: 0,02). Khác mặc định: hậu tố _kr<v>")
    ap.add_argument("--gan-nhat", default=None, metavar="TSV",
                    help="Zero-shot mức 1: bảng người train gần audio mẫu nhất (matcha_prep/zs_muc1.py gan-nhat); thay ID "
                         "rỗng bằng ID trộn của --k-gan-nhat người đầu. Hậu tố _knn<k>")
    ap.add_argument("--k-gan-nhat", type=int, default=1, help="Số người gần nhất trộn vào ID (--gan-nhat)")
    ap.add_argument("--cfg-khoang", type=float, nargs=2, default=None, metavar=("TU", "DEN"),
                    help="CFG chỉ ở các bước Euler có t (0 = nhiễu, 1 = mel) trong [TU, DEN); cần --cfg-w khác 1. Hậu tố "
                         "-ck<TU>-<DEN> sau _cfg")
    ap.add_argument("--sway", type=float, default=0.0,
                    help="Sway sampling (F5) cho bộ giải Euler, s trong [-1, 0,876]; 0 = lưới đều như cũ. Hậu tố _sw<S>")
    ap.add_argument("--nhan-vocoder", default=None, metavar="TEN",
                    help="Nhãn của bộ sinh --hifigan-ft trong tên thư mục (hậu tố _hifigan_ft-<TEN>)")
    ap.add_argument("--ung-vien", type=int, nargs=2, default=None, metavar=("CUA_SO", "SEED"),
                    help="Mỗi câu CUA_SO x SEED bản ứng viên (cửa sổ audio mẫu tốt thứ 1..CUA_SO, seed thứ 1..SEED), file "
                         "<id>__w<r>s<s>.wav, loai ung_vien; cần --khong-khac. Hậu tố _uv<CUA_SO>x<SEED>")
    ap.add_argument("--tien-to", choices=["cau", "cua_so"], default=None,
                    help="H1: mel cho sẵn ở decoder = cả câu nguồn audio mẫu (cau) hoặc các từ trong cửa sổ 3 s (cua_so)")
    ap.add_argument("--loi-audio-mau", default=None, metavar="TSV",
                    help="H1: lời (IPA) của audio mẫu riêng, cột nguon_id, ipa (cần khi --tien-to với --audio-mau-rieng)")
    ap.add_argument("--vector-ngoai", default=None, metavar="DIR",
                    help="Bước 2: thư mục xvector.npy + chi_muc.tsv (tools_vi/trich_xvector.py) của câu nguồn audio mẫu; "
                         "cần checkpoint có model.vector_ngoai. Hậu tố _vn")
    ap.add_argument("--thay-dau", action="store_true",
                    help="H1: trước mỗi bước Euler đặt lại vùng mel cho sẵn của x_t đúng dạng lúc train; cần --tien-to. "
                         "Hậu tố -td")
    ap.add_argument("--chi-dich", default=None, metavar="FILE",
                    help="Vòng chẩn đoán: chỉ các id trong file (mỗi dòng một id) làm câu đích; mọi câu của --tsv vẫn làm "
                         "được nguồn audio mẫu")
    ap.add_argument("--che-do", choices=["audio", "id", "id_audio"], default="audio",
                    help="Vòng chẩn đoán: audio = zero-shot (ID rỗng + audio mẫu, mặc định); id = chỉ ID của người (cột spk "
                         "của --tsv); id_audio = ID + audio mẫu. Hậu tố _cdid / _cdidam")
    ap.add_argument("--chep-lai", action="store_true",
                    help="Vòng chẩn đoán: không sinh, mel của câu thật qua vocoder (mốc của vocoder); không cần --ckpt")
    args = ap.parse_args()
    if not args.chep_lai and not args.ckpt:
        ap.error("cần --ckpt (trừ khi --chep-lai)")
    if args.chep_lai and (not args.tsv or args.audio_mau_rieng or args.tien_to or args.gan_nhat or args.ung_vien
                          or args.vector_ngoai or args.che_do != "audio"):
        ap.error("--chep-lai cần --tsv, không dùng chung với --audio-mau-rieng, --tien-to, --gan-nhat, --ung-vien, "
                 "--vector-ngoai, --che-do")
    if args.che_do != "audio" and (not args.tsv or args.audio_mau_rieng or args.tien_to or args.gan_nhat
                                   or args.ung_vien or args.vector_ngoai or args.durations != "round"):
        ap.error("--che-do id / id_audio cần --tsv và --durations round, không dùng chung với --audio-mau-rieng, "
                 "--tien-to, --gan-nhat, --ung-vien, --vector-ngoai")
    if args.chi_dich and (not args.tsv or not Path(args.chi_dich).is_file() or args.audio_mau_rieng):
        ap.error("--chi-dich cần --tsv, file id có thật, và không dùng với --audio-mau-rieng")
    if args.tien_to and (not args.tsv or args.durations != "round" or args.ung_vien or args.gan_nhat):
        ap.error("--tien-to cần --tsv và --durations round, không dùng chung với --ung-vien, --gan-nhat")
    if args.thay_dau and not args.tien_to:
        ap.error("--thay-dau cần --tien-to")
    if args.vector_ngoai and not (Path(args.vector_ngoai) / "xvector.npy").is_file():
        ap.error(f"--vector-ngoai {args.vector_ngoai}: không thấy xvector.npy")
    if args.loi_audio_mau and not Path(args.loi_audio_mau).is_file():
        ap.error(f"không thấy --loi-audio-mau {args.loi_audio_mau}")
    if args.gan_nhat and (not args.tsv or not Path(args.gan_nhat).is_file() or args.k_gan_nhat < 1):
        ap.error("--gan-nhat cần --tsv, file bảng có thật và --k-gan-nhat >= 1")
    if args.cfg_khoang is not None and (args.cfg_w == 1.0 or not 0.0 <= args.cfg_khoang[0] < args.cfg_khoang[1] <= 1.0):
        ap.error("--cfg-khoang TU DEN cần --cfg-w khác 1 và 0 <= TU < DEN <= 1")
    if args.cfg_khoang is not None and args.durations != "round":
        ap.error("--cfg-khoang chỉ dùng với --durations round")
    if args.sway and not -1.0 <= args.sway <= 2.0 / (math.pi - 2.0):
        ap.error(f"--sway {args.sway:g}: cần trong [-1, {2.0 / (math.pi - 2.0):.3f}]")
    if args.sway and (args.durations != "round" or args.du_an or args.chep_lai):
        ap.error("--sway chỉ dùng với --durations round, không dùng với --du-an hay --chep-lai")
    if args.nhan_vocoder and args.vocoder != "hifigan_ft":
        ap.error("--nhan-vocoder chỉ dùng với --vocoder hifigan_ft")
    if args.ung_vien is not None and (min(args.ung_vien) < 1 or not args.khong_khac or not args.tsv):
        ap.error("--ung-vien CUA_SO SEED cần hai số >= 1, --khong-khac và --tsv")
    if (args.cach_do_dai != "mau" or args.seed_theo_cau) and args.durations != "round":
        ap.error("--cach-do-dai, --seed-theo-cau chỉ dùng với --durations round")
    if args.khu_re < 0:
        ap.error("--khu-re phải >= 0")
    if bool(args.tsv) == bool(args.du_an):
        ap.error("cần đúng một trong --tsv (audio mẫu, zero-shot) hoặc --du-an (chọn giọng trên val dự án)")
    if args.vocoder == "hifigan_ft" and not args.hifigan_ft:
        ap.error("--vocoder hifigan_ft cần --hifigan-ft <g_...>")
    if args.giay_audio_mau is not None and not 0.5 <= args.giay_audio_mau <= 30:
        ap.error("--giay-audio-mau phải trong [0,5; 30] giây")
    if args.du_an and (args.giay_audio_mau is not None or args.audio_mau_rieng):
        ap.error("--giay-audio-mau, --audio-mau-rieng chỉ dùng với --tsv")
    if args.audio_mau_rieng:
        thieu = [p for p in args.audio_mau_rieng if not Path(p).is_file()]
        if thieu:
            ap.error(f"không thấy file audio mẫu riêng: {thieu}")
        if len({Path(p).stem for p in args.audio_mau_rieng}) != len(args.audio_mau_rieng):
            ap.error("--audio-mau-rieng: tên file (bỏ đuôi) phải khác nhau")
        import importlib.util
        if importlib.util.find_spec("pyloudnorm") is None:
            sys.exit("[LỖI] --audio-mau-rieng cần pyloudnorm (pip install pyloudnorm), như tab zero-shot của app")

    if args.du_an:
        from tools_vi import synth_checkpoints

        sys.argv = [sys.argv[0], "--ckpt", *args.ckpt, "--filelist", args.du_an, "--n", "100000", "--che-do", "id_audio",
                    "--speakers", args.speakers, "--steps", str(args.steps), "--temperature", str(args.temperature),
                    "--durations", args.durations, "--vocoder", args.vocoder, "--bigvgan-dir", args.bigvgan_dir,
                    "--out", args.out, "--copy-synth", "--cfg-w", str(args.cfg_w), "--cfg-kieu", args.cfg_kieu,
                    *(["--hifigan-ft", args.hifigan_ft] if args.hifigan_ft else []),
                    *(["--dur-so-buoc", str(args.dur_so_buoc)] if args.dur_so_buoc is not None else []),
                    *(["--dur-temperature", str(args.dur_temperature)] if args.dur_temperature is not None else []),
                    "--cach-do-dai", args.cach_do_dai, "--so-mau", str(args.so_mau), "--khu-re", str(args.khu_re),
                    *(["--seed-theo-cau"] if args.seed_theo_cau else []), *(["--cpu"] if args.cpu else [])]
        print(f"[DỰ ÁN] synth_checkpoints.py {' '.join(sys.argv[1:])}")
        return synth_checkpoints.main()

    ckpts = [] if args.chep_lai else sorted({p for pattern in args.ckpt for p in glob.glob(pattern)})
    if not ckpts and not args.chep_lai:
        sys.exit(f"[CHƯA CÓ] không checkpoint nào khớp {args.ckpt}")
    out = Path(args.out)
    for d in ("_goc", "_audio_mau"):
        (out / d).mkdir(parents=True, exist_ok=True)
    chi = None
    if args.chi_dich:
        chi = {s.strip() for s in Path(args.chi_dich).read_text(encoding="utf-8").splitlines() if s.strip()}
        if not chi:
            sys.exit(f"[LỖI] --chi-dich {args.chi_dich} rỗng")
    cap = chon_cau(doc_tsv(args.tsv), args.n, args.seed, chi)
    viec = []                         # (id đích, dòng câu, nguồn audio mẫu đúng người, nguồn người khác, seed của câu)
    loi = doc_loi(args.loi_audio_mau) if args.loi_audio_mau else {}
    vn = doc_vector_ngoai(args.vector_ngoai) if args.vector_ngoai else None
    if args.audio_mau_rieng:
        for p in map(Path, args.audio_mau_rieng):
            rieng = {"id": f"rieng_{p.stem}", "wav": str(p), "speaker": f"rieng:{p.stem}", "lufs": LUFS_TAI_LEN,
                     "ipa": loi.get(f"rieng_{p.stem}")}
            for r, dung, _, hat in cap:
                i = f"{p.stem}__{r['id']}"
                viec.append((i, r, rieng, nguon_cua(dung), hat))
                if not args.khong_khac and not (out / "_goc" / f"{i}.wav").exists():
                    shutil.copy2(p, out / "_goc" / f"{i}.wav")     # chỉ để danh_gia.py chạy được, không phải câu thật
    else:
        for r, dung, khac, hat in cap:
            viec.append((r["id"], r, nguon_cua(dung), nguon_cua(khac), hat))
            if not (out / "_goc" / f"{r['id']}.wav").exists():
                shutil.copy2(r["wav"], out / "_goc" / f"{r['id']}.wav")
    nguon = {s["id"]: s for _, _, d, k, _ in viec for s in ((d,) if args.khong_khac else (d, k))}
    print(f"[AUDIO MẪU] {len(viec)} câu đích, {len({d['speaker'] for _, _, d, _, _ in viec})} người, {len(nguon)} nguồn "
          f"audio mẫu ({args.tsv}, seed {args.seed}" + (f", audio mẫu riêng {args.audio_mau_rieng})" if args.audio_mau_rieng
                                                      else ")"))

    gan = doc_gan_nhat(args.gan_nhat, args.k_gan_nhat) if args.gan_nhat else None
    if gan is not None:
        thieu = sorted(i for i in nguon if i not in gan)
        if thieu:
            sys.exit(f"[LỖI] {args.gan_nhat} thiếu nguồn audio mẫu {thieu[:5]}: chạy lại zs_muc1.py gan-nhat (env danh_gia)")
    so_hang = args.ung_vien[0] if args.ung_vien else 1     # số cửa sổ audio mẫu mỗi nguồn (--ung-vien)
    if args.tien_to:
        thieu = sorted(i for i, s in nguon.items() if not s.get("ipa"))
        if thieu:
            sys.exit(f"[LỖI] --tien-to cần lời (IPA) của mọi audio mẫu; thiếu {thieu[:5]} (audio mẫu riêng: --loi-audio-mau)")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.chep_lai:
        return chep_lai(args, out, viec, device)
    if args.che_do != "audio":            # chọn giọng: mọi câu đích phải có ID của người trong bảng (cột spk)
        sai = sorted({r["id"] for _, r, _, _, _ in viec if not str(r.get("spk", "")).strip().isdigit()})
        if sai:
            sys.exit(f"[LỖI] --che-do {args.che_do}: câu đích không có ID (cột spk) {sai[:5]}")
    vocoder = load_vocoder(args.vocoder, device, args.bigvgan_dir, hifigan_ft=args.hifigan_ft)
    new_index = not (out / "index.tsv").exists()
    moi, dieu_kien = [], set()
    with (out / "index.tsv").open("a", encoding="utf-8") as index:
        if new_index:
            index.write("checkpoint\tid\tspk\tsteps\ttemperature\tlength_scale\tseconds\trtf\tipa\n")
        for ckpt in ckpts:
            tag = ten_thu_muc(ckpt, args) + hau_to_vocoder(args)
            model = MatchaTTS.load_from_checkpoint(ckpt, map_location=device).eval()
            if not model.audio_mau_cfg.bat:
                sys.exit(f"[LỖI] {ckpt} không có nhánh audio mẫu (model.audio_mau.bat: false)")
            if args.che_do != "audio":
                sai = sorted({int(r["spk"]) for _, r, _, _, _ in viec
                              if not 0 <= int(r["spk"]) < model.n_spks or int(r["spk"]) == model.audio_mau_cfg.id_rong})
                if sai:
                    sys.exit(f"[LỖI] --che-do {args.che_do}: ID ngoài bảng của {ckpt} (n_spks {model.n_spks}): {sai[:5]}")
            kiem_do_dai(model, ckpt, args)
            am = {}
            for i, s in nguon.items():
                for h in range(so_hang):
                    mel, tt = doc_am(model, s["wav"], args, lufs=s["lufs"], thu_hang=h)
                    am[(i, h)] = (mel.to(device)[None], tt)
                    dst = out / "_audio_mau" / f"{ten_am(i, args, h)}.wav"
                    if not dst.exists():      # đúng đoạn mô hình nhận, kể cả mức chỉnh độ to của audio người dùng
                        sf.write(dst, cat_wav(s["wav"], tt) * 10.0 ** (tt["gain_db"] / 20.0), SR, subtype="PCM_16")
            tien_to = {}                      # H1: nguồn -> (mel cho sẵn [1, n_feats, T_am], lời IPA của đoạn đó)
            if args.tien_to:
                if not getattr(getattr(model, "tien_to_cfg", None), "bat", False):
                    sys.exit(f"[LỖI] --tien-to cần checkpoint có H1 (model.tien_to.bat); {ckpt} không có")
                for i, s in nguon.items():
                    mel_cau, tt_cau = doc_mel_day_du(s["wav"], model.mel_mean, model.mel_std, s["lufs"])
                    mel_cau = mel_cau.to(device)
                    if args.tien_to == "cau":
                        tien_to[i] = (mel_cau[None], s["ipa"])
                        continue
                    am_mel, am_tt = am[(i, 0)]
                    mel_am, ipa_am, f0, f1 = tien_to_cua_so(model, s["ipa"], mel_cau, am_mel, am_tt["bat_dau_khung"],
                                                            am_tt["so_khung"])
                    tien_to[i] = (mel_am[None], ipa_am)
                    dst = out / "_audio_mau" / f"{i}_tt-cs.wav"
                    if not dst.exists():      # đúng đoạn làm mel cho sẵn (khung f0..f1), kể cả mức chỉnh độ to
                        x_wav = doc_wav(s["wav"]) * 10.0 ** (tt_cau["gain_db"] / 20.0)
                        sf.write(dst, x_wav[f0 * HOP: f1 * HOP], SR, subtype="PCM_16")
            bang, hang_tam, goc_hang = None, None, None
            if gan is not None:               # ID trộn ghi vào hàng tạm id_rong - 1 (không phải ID của giọng nào)
                c_am = model.audio_mau_cfg
                hang_tam = c_am.id_rong - 1
                sai = sorted({j for v in gan.values() for j, _ in v
                              if not 0 <= j < model.n_spks or j in (hang_tam, c_am.id_rong)})
                if model.n_spks <= c_am.id_rong or hang_tam < 1 or sai:
                    sys.exit(f"[LỖI] --gan-nhat: n_spks {model.n_spks}, id_rong {c_am.id_rong}, ID không hợp lệ {sai[:5]}")
                bang = model.spk_emb.weight.data
                goc_hang = bang[hang_tam].clone()
            (out / tag).mkdir(parents=True, exist_ok=True)
            dieu_kien.add(tag)
            print(f"\n=== {ckpt} -> {out / tag}")
            for i_dich, r, dung, khac, hat in viec:
                seq = intersperse(text_to_sequence(r["ipa"], ["ipa_passthrough"])[0], 0)
                x = torch.tensor(seq, dtype=torch.long, device=device)[None]
                x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
                if args.ung_vien:             # (loại, nguồn audio mẫu, tên file, thứ hạng cửa sổ, seed); bản w1s1 = cách thường
                    ban = [("ung_vien", dung, f"{i_dich}__w{h + 1}s{k + 1}", h, hat if k == 0 else (hat + 1000003 * k) % 2**31)
                           for h in range(args.ung_vien[0]) for k in range(args.ung_vien[1])]
                else:
                    ban = [("cung_nguoi", dung, i_dich, 0, hat), ("nguoi_khac", khac, f"{i_dich}_khac", 0, hat)]
                    ban = ban[:1] if args.khong_khac else ban
                for loai, c, ten, h, hat_b in ban:
                    spks, ghi_chu = None, ""
                    am_vao = am[(c["id"], h)][0]
                    if args.che_do != "audio":      # chọn giọng: ID của người của câu đích; "id" bỏ audio mẫu
                        spks = torch.tensor([int(r["spk"])], dtype=torch.long, device=device)
                        am_vao = None if args.che_do == "id" else am_vao
                        ghi_chu = f"  ID {int(r['spk'])}" + (" (không audio mẫu)" if am_vao is None else "")
                    if gan is not None:
                        bang[hang_tam] = vector_tron(bang, gan[c["id"]])
                        spks = torch.tensor([hang_tam], dtype=torch.long, device=device)
                        ghi_chu = "  ID " + ",".join(str(j) for j, _ in gan[c["id"]][:3]) + ("…" if len(gan[c["id"]]) > 3
                                                                                           else "")
                    x_b, x_lengths_b, kw_tt = x, x_lengths, {}
                    if args.tien_to:                # H1: [lời audio mẫu ; câu cần đọc], mel cho sẵn của đúng nguồn
                        mel_am, ipa_am = tien_to[c["id"]]
                        x_b, n_am = ghep_tien_to(ipa_am, r["ipa"])
                        x_b = x_b.to(device)
                        x_lengths_b = torch.tensor([x_b.shape[-1]], dtype=torch.long, device=device)
                        kw_tt = {"tien_to": (mel_am, n_am), "thay_dau": args.thay_dau}
                    if vn is not None:              # bước 2: vector người nói của cả câu nguồn audio mẫu
                        if str(c["wav"]) not in vn:
                            sys.exit(f"[LỖI] --vector-ngoai không có vector của {c['wav']} (trích bằng tools_vi/"
                                     f"trich_xvector.py trên đúng --tsv)")
                        kw_tt = {**kw_tt, "vector_ngoai": torch.from_numpy(vn[str(c["wav"])])}
                    torch.manual_seed(hat_b)        # cùng nhiễu cho hai bản: chỉ khác audio mẫu
                    t0 = time.perf_counter()
                    if args.durations == "round":
                        o = synthesise_rounded(model, x_b, x_lengths_b, args.steps, args.temperature, spks, 1.0,
                                               audio_mau=am_vao, cfg_w=args.cfg_w, cfg_kieu=args.cfg_kieu,
                                               cach_do_dai=args.cach_do_dai, so_mau=args.so_mau,
                                               seed=hat_b if args.seed_theo_cau else None, cfg_khoang=args.cfg_khoang,
                                               sway=args.sway, **kw_do_dai(args), **kw_tt)
                    else:
                        o = model.synthesise(x, x_lengths, n_timesteps=args.steps, temperature=args.temperature,
                                             spks=spks, audio_mau=am[(c["id"], h)][0], cfg_w=args.cfg_w,
                                             cfg_kieu=args.cfg_kieu, **kw_do_dai(args))
                    wav = vocoder(o["mel"], khu_re=args.khu_re)
                    giay, rtf = wav.shape[-1] / SR, (time.perf_counter() - t0) / max(wav.shape[-1] / SR, 1e-6)
                    sf.write(out / tag / f"{ten}.wav", wav, SR, subtype="PCM_16")
                    index.write(f"{tag}\t{ten}\t{model.audio_mau_cfg.id_rong if spks is None else int(spks[0])}\t"
                                f"{args.steps}\t{args.temperature}\t1.0\t{giay:.2f}\t{rtf:.3f}\t{r['ipa']}\n")
                    tt = am[(c["id"], h)][1]
                    # speaker = người của audio mẫu đúng: người của câu (val_zs) hoặc rieng:<tên file> (audio người dùng)
                    moi.append({"dieu_kien": tag, "file": f"{tag}/{ten}.wav", "id": i_dich, "loai": loai,
                                "speaker": dung["speaker"], "audio_mau_id": c["id"], "audio_mau_speaker": c["speaker"],
                                "audio_mau_wav": f"_audio_mau/{ten_am(c['id'], args, h)}.wav",
                                "am_bat_dau_giay": tt["bat_dau_giay"], "am_so_khung": tt["so_khung"],
                                "text_norm": r["text_norm"]})
                    print(f"  {ten:40s} {loai:10s} audio mẫu {c['id']} ({c['speaker']})  {giay:5.2f}s  rtf {rtf:.3f}"
                          + ghi_chu)
            if goc_hang is not None:
                bang[hang_tam] = goc_hang
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    ghi_cap(out, moi, dieu_kien)
    do = "matcha_prep/zs_tang1.py do" if args.khong_khac else f"python3 matcha_prep/danh_gia.py --audio-mau --listen {out}"
    print(f"\n[XONG] {out}/cap.tsv ({len(moi)} file mới). Đo: {do}")


if __name__ == "__main__":
    main()

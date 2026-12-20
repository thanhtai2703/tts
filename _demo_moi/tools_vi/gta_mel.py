#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mel khớp nhịp (GTA, ground-truth aligned) cho tinh chỉnh HiFi-GAN (THUE_MAY.md mục 12). Chạy từ thư mục gốc Matcha-TTS.

Matcha sinh mel với độ dài từng âm vị lấy từ MAS trên mel của audio THẬT (đúng cách căn chỉnh lúc train), nên mel sinh ra
dài bằng mel thật và thẳng hàng từng khung với audio thật (khung i <-> mẫu [256 i, 256 (i + 1))). Vocoder học biến CHÍNH
loại mel Matcha sinh ra (mượt hơn mel thật, lệch phân bố) thành audio thật. Bộ giải mã chạy y như khi sinh trên web: cùng
temperature, số bước, chế độ ID + audio mẫu cố định của giọng.

  python3 tools_vi/gta_mel.py --ckpt ~/ct/ct_abc_step=019999.ckpt \
      --filelist data/da_giong_v2b/filelists/train.txt data/da_giong_v2b/filelists/val.txt \
      --speakers ~/vi-style-tts/data/matcha/ct/speakers_demo_ct.tsv --out ~/gta
  python3 tools_vi/gta_mel.py --tu-kiem          # kiểm MAS bản numpy (vét cạn câu ngắn; so với bản Cython nếu đã build)

Bước Z3, Z3-A (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4): mel GTA ở chế độ zero-shot cho vocoder zero-shot, đúng cách sinh của
web zero-shot: ID rỗng, audio mẫu 3 s (cửa sổ như web, tools_vi/audio_mau.py) lấy trong một câu KHÁC của cùng người (chọn
bằng seed theo id câu, câu nguồn phải đủ 3 s), CFG w 2 kiểu mu_tb, T 1,0; độ dài vẫn từ MAS trên mel thật.
  python3 tools_vi/gta_mel.py --ckpt ~/nen/ct_abc_step=019999.ckpt --che-do audio --temperature 1.0 --cfg-w 2 \
      --cfg-kieu mu_tb --filelist data/pho_nen/filelists/train_thu.txt data/pho_nen/filelists/val.txt \
      --ten-tsv train val --moi-nguoi 20 --out ~/gta_zs
  (chế độ audio: mọi người trong filelist trừ ID rỗng, --ids không dùng; --moi-nguoi N: tối đa N câu đầu mỗi người, 0 = tất
  cả; audio_mau_nguon.tsv ghi câu nguồn audio mẫu của từng câu)

Kết quả trong --out:
  mel/<id>.npy     float32 [80, T], T = số mẫu // 256: log-mel đã bỏ chuẩn hóa = đúng đầu vào của vocoder
  <filelist>.tsv   id, wav, mel, so_khung, spk, l1, tuong_quan (train.tsv, val.tsv theo tên filelist)
                   l1: trung bình |mel GTA - mel thật| (log); tuong_quan: tương quan năng lượng từng khung GTA với thật
                   (thấp = nghi lệch nhịp, xem bảng cuối)
  cau_hinh.json    checkpoint, temperature, số bước, chế độ, audio mẫu, seed
Chạy lại = bỏ qua câu đã có mel (thống kê đọc lại từ thong_ke.jsonl).
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # như synth_checkpoints.py: import matcha từ cây đang chạy

SR, HOP, N_FFT, WIN, N_MELS, FMIN, FMAX = 22050, 256, 1024, 1024, 80, 0, 8000
NEG = np.float32(-1e9)


# ------------------------------------------------------------------ MAS
def mas_mot(value, t_x, t_y):
    """Một câu, y hệt maximum_path_each trong matcha/utils/monotonic_align/core.pyx (float32). value [>= t_x, >= t_y]."""
    v = np.array(value[:t_x, :t_y], dtype=np.float32)
    for y in range(1, t_y):                       # y = 0: chỉ ô (0, 0), cộng max(NEG, 0) = 0
        lo, hi = max(0, t_x + y - t_y), min(t_x, y + 1)
        if lo >= hi:
            continue
        xs = np.arange(lo, hi)
        cur = v[xs, y - 1].copy()
        cur[xs == y] = NEG
        prev = np.where(xs == 0, NEG, v[np.maximum(xs - 1, 0), y - 1])
        v[xs, y] = np.maximum(cur, prev) + v[xs, y]
    path = np.zeros(np.shape(value), dtype=np.int32)
    idx = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[idx, y] = 1
        if idx != 0 and (idx == y or v[idx, y - 1] < v[idx - 1, y - 1]):
            idx -= 1
    return path


def maximum_path(value, mask):
    """Như matcha.utils.monotonic_align.maximum_path: bản Cython nếu đã build (máy thuê), không thì bản numpy ở trên."""
    try:
        from matcha.utils.monotonic_align.core import maximum_path_c
    except ImportError:
        maximum_path_c = None
    value = value * mask
    device, dtype = value.device, value.dtype
    v = value.data.cpu().numpy().astype(np.float32)
    m = mask.data.cpu().numpy()
    t_x = m.sum(1)[:, 0].astype(np.int32)
    t_y = m.sum(2)[:, 0].astype(np.int32)
    if maximum_path_c is not None:
        path = np.zeros_like(v).astype(np.int32)
        maximum_path_c(path, v, t_x, t_y)
    else:
        path = np.stack([mas_mot(v[b], t_x[b], t_y[b]) for b in range(v.shape[0])])
    return torch.from_numpy(path).to(device=device, dtype=dtype)


def tu_kiem():
    import itertools
    rng = np.random.default_rng(0)

    def vet_can(val, t_x, t_y):              # mọi đường đơn điệu: mỗi x ít nhất 1 khung, bắt đầu x=0, kết thúc x=t_x-1
        tot, best = -np.inf, None
        for cut in itertools.combinations(range(1, t_y), t_x - 1):
            b = (0,) + cut + (t_y,)
            s = sum(val[x, b[x]:b[x + 1]].sum() for x in range(t_x))
            if s > tot + 1e-6:
                tot, best = s, b
        return tot

    n = 0
    for t_x, t_y in [(1, 4), (2, 5), (3, 6), (4, 8), (5, 9), (3, 3)]:
        for _ in range(20):
            val = rng.normal(size=(t_x, t_y)).astype(np.float32)
            p = mas_mot(val, t_x, t_y)
            assert (p.sum(0) == 1).all() and (p.sum(1) >= 1).all(), p
            assert np.all(np.diff(p.argmax(0)) >= 0) and np.all(np.diff(p.argmax(0)) <= 1), p
            assert abs((val * p).sum() - vet_can(val, t_x, t_y)) < 1e-4
            n += 1
    print(f"[ĐẠT] MAS numpy = vét cạn trên {n} ma trận nhỏ")
    try:
        from matcha.utils.monotonic_align.core import maximum_path_c
    except ImportError:
        print("[BỎ QUA] chưa build monotonic_align.core (máy này không train): không so với bản Cython")
        return
    for _ in range(30):
        b, t_x, t_y = 3, int(rng.integers(5, 60)), int(rng.integers(60, 300))
        val = rng.normal(size=(b, t_x, t_y)).astype(np.float32)
        tx = np.array([t_x, t_x - 2, t_x // 2 + 1], dtype=np.int32)
        ty = np.array([t_y, t_y - 7, t_y // 2 + 3], dtype=np.int32)
        pc = np.zeros_like(val, dtype=np.int32)
        maximum_path_c(pc, val.copy(), tx, ty)
        pn = np.stack([mas_mot(val[i], tx[i], ty[i]) for i in range(b)])
        assert (pc == pn).all(), "MAS numpy khác Cython"
    print("[ĐẠT] MAS numpy = Cython trên 30 lô ngẫu nhiên")


# ------------------------------------------------------------------ sinh mel
def tim_duong_dan(p, goc):
    """Đường dẫn trong filelist / speakers.tsv: có sẵn thì dùng; không thì lấy từ 'data/' trở đi, tính từ --goc
    (speakers_demo_ct.tsv ghi đường dẫn E:/... của máy bạn)."""
    q = Path(p)
    if not q.is_absolute():
        q = Path(goc) / q
    if q.is_file():
        return q
    s = str(p).replace("\\", "/")
    if "data/" in s and (Path(goc) / s[s.find("data/"):]).is_file():
        return Path(goc) / s[s.find("data/"):]
    raise FileNotFoundError(f"không thấy {p} (thử cả {Path(goc) / s[s.find('data/'):] if 'data/' in s else q})")


def mel_that(path, device):
    from matcha.utils.audio import mel_spectrogram
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != SR or y.ndim != 1:
        raise ValueError(f"{path}: cần {SR} Hz mono, có {sr} Hz {y.shape}")
    return mel_spectrogram(torch.from_numpy(y)[None].to(device), N_FFT, N_MELS, SR, HOP, WIN, FMIN, FMAX,
                           center=False)[0], len(y)


@torch.inference_mode()
def sinh_lo(model, lo, am_mel, args, device):
    """lo: [(uid, wav, spk, ipa)] -> [(mel GTA [80, T] np.float32, mel thật [80, T] tensor)]
    am_mel: {spk: mel [1, 80, P]} (id_audio), {uid: mel [1, 80, P]} (audio, zero-shot: ID rỗng) hoặc {} (id).
    args.cfg_w khác 1: CFG kiểu mu_tb như MatchaTTS.nhanh_khong_dieu_kien (bước Z3)."""
    from matcha.text import text_to_sequence
    from matcha.utils.model import denormalize, fix_len_compatibility, normalize, sequence_mask
    from matcha.utils.utils import intersperse

    seqs = [intersperse(text_to_sequence(ipa, ["ipa_passthrough"])[0], 0) for _, _, _, ipa in lo]
    x = torch.zeros(len(lo), max(map(len, seqs)), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, device=device)
    x_lengths = torch.tensor([len(s) for s in seqs], device=device)
    thats = []
    for _, wav, _, _ in lo:
        m, n = mel_that(wav, device)
        if m.shape[-1] != n // HOP:
            raise AssertionError(f"{wav}: {m.shape[-1]} khung, cần {n // HOP}")
        thats.append(m)
    y_lengths = torch.tensor([m.shape[-1] for m in thats], device=device)
    t_max = int(y_lengths.max())
    y = torch.zeros(len(lo), N_MELS, t_max, device=device)
    for i, m in enumerate(thats):
        y[i, :, :m.shape[-1]] = normalize(m, model.mel_mean, model.mel_std)

    zs = getattr(args, "che_do", "") == "audio"         # bước Z3: zero-shot, audio mẫu theo câu, ID rỗng
    spks = None if zs else torch.tensor([s for _, _, s, _ in lo], device=device)
    am = torch.cat([am_mel[u if zs else s] for u, _, s, _ in lo]) if am_mel else None
    if model.audio_mau_cfg.bat or am is not None:
        spks, am = model.chuan_bi_sinh(x, spks, am)
    spk_emb = model.spk_emb(spks.long()) if model.n_spks > 1 else None
    mu_x, _logw, x_mask, ra = model.encoder(x, x_lengths, spk_emb, am)
    giong = model.vector_giong(spk_emb, ra) if hasattr(model, "vector_giong") else None

    # MAS như MatchaTTS.forward (matcha_tts.py), trên mel thật đã chuẩn hóa
    y_mask = sequence_mask(y_lengths, t_max).unsqueeze(1).to(x_mask.dtype)
    attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
    const = -0.5 * math.log(2 * math.pi) * model.n_feats
    factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
    y_square = torch.matmul(factor.transpose(1, 2), y ** 2)
    y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
    mu_square = torch.sum(factor * (mu_x ** 2), 1).unsqueeze(-1)
    attn = maximum_path(y_square - y_mu_double + mu_square + const, attn_mask.squeeze(1))
    mu_y = torch.matmul(attn.transpose(1, 2), mu_x.transpose(1, 2)).transpose(1, 2)

    t_pad = fix_len_compatibility(t_max)
    mu_y = torch.nn.functional.pad(mu_y, (0, t_pad - t_max))
    y_mask_pad = sequence_mask(y_lengths, t_pad).unsqueeze(1).to(x_mask.dtype)
    kw = {} if giong is None else {"giong": giong}
    cfg_w = float(getattr(args, "cfg_w", 1.0))
    if cfg_w != 1.0:  # bước Z3: CFG kiểu mu_tb (P-Flow), nhánh không điều kiện giữ nguyên giọng
        mu_khong, spks_khong, giong_khong = model.nhanh_khong_dieu_kien("mu_tb", x, x_lengths, None, y_mask_pad, mu_y,
                                                                        spk_emb, giong)
        kw = {**kw, "cfg_w": cfg_w, "mu_khong": mu_khong, "spks_khong": spks_khong,
              **({} if giong is None else {"giong_khong": giong_khong})}
    dec = model.decoder(mu_y, y_mask_pad, args.steps, args.temperature, spk_emb, **kw)[:, :, :t_max]
    mel = denormalize(dec, model.mel_mean, model.mel_std)
    return [(mel[i, :, :int(y_lengths[i])].float().cpu().numpy(), thats[i]) for i in range(len(lo))]


def thong_ke(gta, that):
    t = that.float().cpu().numpy()
    l1 = float(np.mean(np.abs(gta - t)))
    a, b = gta.mean(0), t.mean(0)
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return round(l1, 4), round(r, 4)


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--filelist", nargs="+", help="wav|spk|ipa (như data/da_giong_v2b/filelists/*.txt)")
    ap.add_argument("--ids", type=int, nargs="+", default=None,
                    help="Chỉ các giọng này (mặc định 5 giọng web 0-4; chế độ audio: mọi người trừ ID rỗng)")
    ap.add_argument("--goc", default=".", help="Gốc của đường dẫn tương đối trong filelist (thư mục Matcha-TTS)")
    ap.add_argument("--speakers", help="speakers.tsv có cột audio_mau (chế độ id_audio)")
    ap.add_argument("--che-do", choices=["id_audio", "id", "audio"], default="id_audio",
                    help="audio = zero-shot (bước Z3): ID rỗng, audio mẫu trong câu khác của cùng người")
    ap.add_argument("--cfg-w", type=float, default=1.0, help="CFG khi sinh mel (1 = tắt); chỉ kiểu mu_tb")
    ap.add_argument("--cfg-kieu", choices=["mu_tb"], default="mu_tb")
    ap.add_argument("--moi-nguoi", type=int, default=0, help="Tối đa N câu đầu (theo id) mỗi người của mỗi filelist; 0 = tất cả")
    ap.add_argument("--ten-tsv", nargs="+", default=None,
                    help="Tên bảng ra cho từng filelist (mặc định tên filelist), vd train val như train_hifigan.py cần")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gioi-han", type=int, default=0, help="Chỉ N câu đầu mỗi filelist (chạy thử)")
    ap.add_argument("--out")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tu-kiem", action="store_true")
    args = ap.parse_args()
    if args.tu_kiem:
        tu_kiem()
        return
    if not (args.ckpt and args.filelist and args.out):
        ap.error("cần --ckpt, --filelist, --out (hoặc --tu-kiem)")
    if args.che_do == "id_audio" and not args.speakers:
        ap.error("--che-do id_audio cần --speakers (cột audio_mau)")
    if args.ten_tsv is not None and len(args.ten_tsv) != len(args.filelist):
        ap.error("--ten-tsv cần đúng một tên cho mỗi --filelist")
    if args.che_do == "audio" and args.ids is not None:
        ap.error("--che-do audio dùng mọi người trong filelist (trừ ID rỗng): bỏ --ids")
    if args.ids is None and args.che_do != "audio":
        args.ids = [0, 1, 2, 3, 4]

    from matcha.models.matcha_tts import MatchaTTS
    from tools_vi.audio_mau import doc_audio_mau_cho

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out = Path(args.out)
    (out / "mel").mkdir(parents=True, exist_ok=True)
    model = MatchaTTS.load_from_checkpoint(args.ckpt, map_location=device).eval()
    if args.che_do in ("id_audio", "audio") and not model.audio_mau_cfg.bat:
        sys.exit(f"[LỖI] {args.ckpt} không có nhánh audio mẫu: dùng --che-do id")

    am_mel, am_duong = {}, {}
    if args.che_do == "id_audio":
        with open(args.speakers, encoding="utf-8", newline="") as fh:
            cot = {int(r["id"]): (r.get("audio_mau") or "").strip() for r in csv.DictReader(fh, delimiter="\t")}
        for s in args.ids:
            if not cot.get(s):
                sys.exit(f"[LỖI] {args.speakers}: giọng {s} chưa có audio_mau")
            p = tim_duong_dan(cot[s], args.goc)
            mel, _tt = doc_audio_mau_cho(model, str(p))
            am_mel[s], am_duong[s] = mel.to(device)[None], str(p)
    cfg = {"ckpt": str(args.ckpt), "temperature": args.temperature, "steps": args.steps, "che_do": args.che_do,
           "audio_mau": am_duong, "seed": args.seed, "ids": args.ids,
           **({"cfg_w": args.cfg_w, "cfg_kieu": args.cfg_kieu} if args.cfg_w != 1.0 else {}),
           **({"moi_nguoi": args.moi_nguoi} if args.moi_nguoi else {})}
    p_cfg = out / "cau_hinh.json"
    if p_cfg.is_file():
        cu = json.loads(p_cfg.read_text(encoding="utf-8"))
        khac = {k: (cu.get(k), v) for k, v in cfg.items() if k != "audio_mau" and cu.get(k) != v}
        if khac:
            sys.exit(f"[LỖI] {out} đã có mel sinh với cấu hình khác {khac}: chọn --out khác hoặc xóa thư mục đó")
    p_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    p_tk = out / "thong_ke.jsonl"
    tk = {}
    if p_tk.is_file():
        for line in p_tk.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                tk[r["id"]] = r
    print(f"[MÔ HÌNH] {args.ckpt} | {device} | T {args.temperature} | {args.steps} bước | {args.che_do}"
          + (f" | CFG w {args.cfg_w:g} {args.cfg_kieu}" if args.cfg_w != 1.0 else ""))
    id_rong = model.audio_mau_cfg.id_rong if model.audio_mau_cfg.bat else None
    so_khung = model.audio_mau_cfg.so_khung if model.audio_mau_cfg.bat else 0
    p_nguon = out / "audio_mau_nguon.tsv"
    nguon_am = {}
    if args.che_do == "audio" and p_nguon.is_file():
        with p_nguon.open(encoding="utf-8", newline="") as fh:
            nguon_am = {r["id"]: r["nguon"] for r in csv.DictReader(fh, delimiter="\t")}
    for ten, p in am_duong.items():
        print(f"  audio mẫu giọng {ten}: {p}")

    theo_nguoi = {}  # bước Z3, chế độ audio: nguồn audio mẫu lấy trong MỌI filelist đưa vào (val chỉ 1 câu mỗi người)
    if args.che_do == "audio":
        for fl in args.filelist:
            for line in Path(fl).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    wav, spk, _ipa = line.split("|", 2)
                    if int(spk) != id_rong:
                        theo_nguoi.setdefault(int(spk), []).append((Path(wav).stem, str(tim_duong_dan(wav, args.goc))))
    for k_fl, fl in enumerate(args.filelist):
        rows = []
        for line in Path(fl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            wav, spk, ipa = line.split("|", 2)
            if (int(spk) != id_rong) if args.che_do == "audio" else (int(spk) in args.ids):
                rows.append((Path(wav).stem, str(tim_duong_dan(wav, args.goc)), int(spk), ipa, wav))
        if args.moi_nguoi:
            dem, giu = {}, []
            for r in sorted(rows, key=lambda r: (r[2], r[0])):
                if dem.get(r[2], 0) < args.moi_nguoi:
                    dem[r[2]] = dem.get(r[2], 0) + 1
                    giu.append(r)
            rows = giu
        if args.gioi_han:
            rows = rows[:args.gioi_han]
        if args.che_do == "audio":  # bước Z3: audio mẫu 3 s trong một câu khác của cùng người (seed theo id câu)
            for uid, _w, spk, _i, _wg in rows:
                if uid in am_mel:
                    continue
                if uid in nguon_am:
                    ung = [nguon_am[uid]]
                else:
                    ds = sorted({w for u, w in theo_nguoi[spk] if u != uid})
                    random.Random(f"{args.seed}/{uid}").shuffle(ds)
                    ung = ds
                for w_am in ung:
                    mel, tt = doc_audio_mau_cho(model, w_am)
                    if not tt["ngan"] and mel.shape[-1] == so_khung:
                        am_mel[uid], nguon_am[uid] = mel.to(device)[None], w_am
                        break
                else:
                    sys.exit(f"[LỖI] câu {uid} (người {spk}): không có câu khác đủ {so_khung} khung làm audio mẫu")
            with p_nguon.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write("id\tnguon\n" + "".join(f"{u}\t{w}\n" for u, w in sorted(nguon_am.items())))
        can = [r for r in rows if not ((out / "mel" / f"{r[0]}.npy").is_file() and r[0] in tk)]
        can.sort(key=lambda r: sf.info(r[1]).frames)              # lô gồm câu dài gần nhau: ít đệm
        print(f"\n[{Path(fl).name}] {len(rows)} câu, cần sinh {len(can)}")
        t0, xong = time.time(), 0
        with p_tk.open("a", encoding="utf-8") as fh:
            for b in range(0, len(can), args.batch):
                lo = can[b:b + args.batch]
                torch.manual_seed(args.seed + b)
                kq = sinh_lo(model, [(u, w, s, i) for u, w, s, i, _ in lo], am_mel, args, device)
                for (uid, w, spk, _i, _wg), (gta, that) in zip(lo, kq):
                    np.save(out / "mel" / f"{uid}.npy", gta)
                    l1, r = thong_ke(gta, that)
                    tk[uid] = {"id": uid, "wav": w, "so_khung": int(gta.shape[-1]), "spk": spk, "l1": l1,
                               "tuong_quan": r}
                    fh.write(json.dumps(tk[uid], ensure_ascii=False) + "\n")
                fh.flush()
                xong += len(lo)
                tg = time.time() - t0
                print(f"  {xong}/{len(can)} câu | {tg:.0f} s | còn ~{tg / xong * (len(can) - xong) / 60:.1f} phút",
                      flush=True)
        ten = args.ten_tsv[k_fl] if args.ten_tsv else Path(fl).stem
        with (out / f"{ten}.tsv").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("id\twav\tmel\tso_khung\tspk\tl1\ttuong_quan\n")
            for uid, _w, _s, _i, _wg in rows:
                r = tk[uid]
                fh.write(f"{uid}\t{r['wav']}\tmel/{uid}.npy\t{r['so_khung']}\t{r['spk']}\t{r['l1']}\t{r['tuong_quan']}\n")
        l1s = np.array([tk[u]["l1"] for u, *_ in rows])
        rs = np.array([tk[u]["tuong_quan"] for u, *_ in rows], dtype=float)
        gio = sum(tk[u]["so_khung"] for u, *_ in rows) * HOP / SR / 3600
        print(f"[{ten}.tsv] {len(rows)} câu, {gio:.2f} giờ | L1 log-mel TB {l1s.mean():.3f} | tương quan năng lượng: "
              f"trung vị {np.nanmedian(rs):.3f}, {int(np.sum(rs < 0.8))} câu < 0,8")
        xau = sorted(rows, key=lambda r: tk[r[0]]["tuong_quan"] if not math.isnan(tk[r[0]]["tuong_quan"]) else -1)[:5]
        for uid, *_ in xau:
            print(f"    thấp nhất: {uid} tương quan {tk[uid]['tuong_quan']} L1 {tk[uid]['l1']}")
    print(f"\n[XONG] {out}")


if __name__ == "__main__":
    main()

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
"""
import argparse
import csv
import glob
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
from tools_vi.audio_mau import HOP, SR, cat_wav, doc_audio_mau  # noqa: E402
from tools_vi.synth_checkpoints import (  # noqa: E402
    CACH_DO_DAI,
    CFG_KIEU,
    KHU_RE_MAC_DINH,
    SO_MAU_K1,
    hau_to_do_dai,
    hau_to_giai_doan_a,
    kiem_do_dai,
    kw_do_dai,
    synthesise_rounded,
)
from tools_vi.vocoders import load as load_vocoder  # noqa: E402

COT_CAP = ["dieu_kien", "file", "id", "loai", "speaker", "audio_mau_id", "audio_mau_speaker", "audio_mau_wav",
           "am_bat_dau_giay", "am_so_khung", "text_norm"]
LUFS_TAI_LEN = -20.0      # = tools_vi/app.py lufs_tai_len(): audio người dùng tải lên được đưa về mức này


def doc_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def chon_cau(rows, n, seed):
    """Câu đích: lần lượt từng người (vòng tròn) để n câu đầu đã phủ đủ người; mỗi câu một câu nguồn audio mẫu cùng
    người (khác câu) và một câu của người khác, chọn bằng seed riêng từng câu."""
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
    tag += (f"_cfg{args.cfg_w:g}-{args.cfg_kieu}" if args.cfg_w != 1.0 else "") + hau_to_do_dai(args)
    tag += hau_to_giai_doan_a(args)                       # _k1 / _k2, _sc (như synth_checkpoints.py)
    tag += hau_to_am(args)
    return tag + (f"_kr{args.khu_re:g}" if args.vocoder in ("hifigan", "hifigan_ft") and args.khu_re != KHU_RE_MAC_DINH
                  else "")


def hau_to_am(args) -> str:
    """Hậu tố của --giay-audio-mau, dùng cho cả tên thư mục và tên file _audio_mau."""
    return f"_am{args.giay_audio_mau:g}s" if args.giay_audio_mau is not None else ""


def doc_am(model, nguon, args, lufs=None):
    """Audio mẫu như web (tools_vi/audio_mau.py): cửa sổ có nhiều tiếng nói nhất, dài so_khung của mô hình (3 s) hoặc
    --giay-audio-mau. lufs: -20 cho audio người dùng (như tab zero-shot của app), None cho dữ liệu đã chuẩn hóa."""
    so_khung = model.audio_mau_cfg.so_khung if args.giay_audio_mau is None else round(args.giay_audio_mau * SR / HOP)
    return doc_audio_mau(nguon, model.mel_mean, model.mel_std, so_khung, lufs)


def nguon_cua(c, lufs=None):
    return {"id": c["id"], "wav": c["wav"], "speaker": c["speaker"], "lufs": lufs}


def ghi_cap(out, moi, dieu_kien):
    path = out / "cap.tsv"
    cu = [r for r in doc_tsv(path) if r["dieu_kien"] not in dieu_kien] if path.is_file() else []
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(COT_CAP) + "\n")
        for r in cu + moi:
            fh.write("\t".join(str(r[k]) for k in COT_CAP) + "\n")


@torch.inference_mode()
def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+", help="Đường dẫn hoặc glob (trong ngoặc kép)")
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
    args = ap.parse_args()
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

    ckpts = sorted({p for pattern in args.ckpt for p in glob.glob(pattern)})
    if not ckpts:
        sys.exit(f"[CHƯA CÓ] không checkpoint nào khớp {args.ckpt}")
    out = Path(args.out)
    for d in ("_goc", "_audio_mau"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cap = chon_cau(doc_tsv(args.tsv), args.n, args.seed)
    viec = []                         # (id đích, dòng câu, nguồn audio mẫu đúng người, nguồn người khác, seed của câu)
    if args.audio_mau_rieng:
        for p in map(Path, args.audio_mau_rieng):
            rieng = {"id": f"rieng_{p.stem}", "wav": str(p), "speaker": f"rieng:{p.stem}", "lufs": LUFS_TAI_LEN}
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

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    vocoder = load_vocoder(args.vocoder, device, args.bigvgan_dir, hifigan_ft=args.hifigan_ft)
    new_index = not (out / "index.tsv").exists()
    moi, dieu_kien = [], set()
    with (out / "index.tsv").open("a", encoding="utf-8") as index:
        if new_index:
            index.write("checkpoint\tid\tspk\tsteps\ttemperature\tlength_scale\tseconds\trtf\tipa\n")
        for ckpt in ckpts:
            tag = ten_thu_muc(ckpt, args) + ("" if args.vocoder == "hifigan" else f"_{args.vocoder}")
            model = MatchaTTS.load_from_checkpoint(ckpt, map_location=device).eval()
            if not model.audio_mau_cfg.bat:
                sys.exit(f"[LỖI] {ckpt} không có nhánh audio mẫu (model.audio_mau.bat: false)")
            kiem_do_dai(model, ckpt, args)
            am = {}
            for i, s in nguon.items():
                mel, tt = doc_am(model, s["wav"], args, lufs=s["lufs"])
                am[i] = (mel.to(device)[None], tt)
                dst = out / "_audio_mau" / f"{i}{hau_to_am(args)}.wav"
                if not dst.exists():          # đúng đoạn mô hình nhận, kể cả mức chỉnh độ to của audio người dùng
                    sf.write(dst, cat_wav(s["wav"], tt) * 10.0 ** (tt["gain_db"] / 20.0), SR, subtype="PCM_16")
            (out / tag).mkdir(parents=True, exist_ok=True)
            dieu_kien.add(tag)
            print(f"\n=== {ckpt} -> {out / tag}")
            for i_dich, r, dung, khac, hat in viec:
                seq = intersperse(text_to_sequence(r["ipa"], ["ipa_passthrough"])[0], 0)
                x = torch.tensor(seq, dtype=torch.long, device=device)[None]
                x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
                ban = (("cung_nguoi", dung, i_dich), ("nguoi_khac", khac, f"{i_dich}_khac"))
                for loai, c, ten in ban[:1] if args.khong_khac else ban:
                    torch.manual_seed(hat)          # cùng nhiễu cho hai bản: chỉ khác audio mẫu
                    t0 = time.perf_counter()
                    if args.durations == "round":
                        o = synthesise_rounded(model, x, x_lengths, args.steps, args.temperature, None, 1.0,
                                               audio_mau=am[c["id"]][0], cfg_w=args.cfg_w, cfg_kieu=args.cfg_kieu,
                                               cach_do_dai=args.cach_do_dai, so_mau=args.so_mau,
                                               seed=hat if args.seed_theo_cau else None, **kw_do_dai(args))
                    else:
                        o = model.synthesise(x, x_lengths, n_timesteps=args.steps, temperature=args.temperature,
                                             spks=None, audio_mau=am[c["id"]][0], cfg_w=args.cfg_w,
                                             cfg_kieu=args.cfg_kieu, **kw_do_dai(args))
                    wav = vocoder(o["mel"], khu_re=args.khu_re)
                    giay, rtf = wav.shape[-1] / SR, (time.perf_counter() - t0) / max(wav.shape[-1] / SR, 1e-6)
                    sf.write(out / tag / f"{ten}.wav", wav, SR, subtype="PCM_16")
                    index.write(f"{tag}\t{ten}\t{model.audio_mau_cfg.id_rong}\t{args.steps}\t{args.temperature}\t1.0\t"
                                f"{giay:.2f}\t{rtf:.3f}\t{r['ipa']}\n")
                    tt = am[c["id"]][1]
                    # speaker = người của audio mẫu đúng: người của câu (val_zs) hoặc rieng:<tên file> (audio người dùng)
                    moi.append({"dieu_kien": tag, "file": f"{tag}/{ten}.wav", "id": i_dich, "loai": loai,
                                "speaker": dung["speaker"], "audio_mau_id": c["id"], "audio_mau_speaker": c["speaker"],
                                "audio_mau_wav": f"_audio_mau/{c['id']}{hau_to_am(args)}.wav",
                                "am_bat_dau_giay": tt["bat_dau_giay"], "am_so_khung": tt["so_khung"],
                                "text_norm": r["text_norm"]})
                    print(f"  {ten:40s} {loai:10s} audio mẫu {c['id']} ({c['speaker']})  {giay:5.2f}s  rtf {rtf:.3f}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    ghi_cap(out, moi, dieu_kien)
    do = "matcha_prep/zs_tang1.py do" if args.khong_khac else f"python3 matcha_prep/danh_gia.py --audio-mau --listen {out}"
    print(f"\n[XONG] {out}/cap.tsv ({len(moi)} file mới). Đo: {do}")


if __name__ == "__main__":
    main()

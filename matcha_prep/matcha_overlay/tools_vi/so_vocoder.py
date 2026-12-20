#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
So vocoder trên CÙNG một bộ mel suy luận của Matcha (THUE_MAY.md mục 12). Chạy từ thư mục gốc Matcha-TTS.

Matcha lấy mẫu ngẫu nhiên (độ dài, nhiễu bộ giải mã): sinh lại là ra câu khác, nên so vocoder bằng cách sinh lại từng lần sẽ
lẫn độ dao động của Matcha vào. Ở đây sinh mel MỘT lần (cấu hình demo web), lưu lại, rồi mọi vocoder đọc đúng các mel đó:
khác biệt giữa các thư mục chỉ do vocoder.

  # 1. mel suy luận cho 200 câu val (5 giọng), cấu hình demo: T 0,3, 10 bước, ID + audio mẫu, độ dài làm tròn tích lũy
  #    (từ 25/11 web dùng K1 cho chọn giọng: thêm --cach-do-dai tb, như THUE_MAY mục 20 Phần 2 cho 12 giọng Clean12)
  python3 tools_vi/so_vocoder.py mel --ckpt ~/ct/ct_abc_step=019999.ckpt --filelist data/da_giong_v2b/filelists/val.txt \
      --speakers ~/vi-style-tts/data/matcha/ct/speakers_demo_ct.tsv --out ~/so_vocoder
  # 2. mel -> audio bằng từng vocoder: <tên thư mục>=<univ | đường dẫn g_...>[:<khử rè>] (khử rè mặc định 0,00025; 0 = tắt)
  python3 tools_vi/so_vocoder.py wav --out ~/so_vocoder --copy-synth --vocoder \
      univ_kr0.02_idaudio=univ:0.02 univ_idaudio=univ ft050k_idaudio=logs/hifigan_ft/g_00050000
Kết quả: <out>/_mel/<id>.npy, <out>/_goc/<id>.wav (audio thật), <out>/<tên>/<id>.wav, và với --copy-synth
<out>/_vocoder_<tên bỏ _idaudio>/<id>.wav (mel của audio thật -> vocoder đó: trần của vocoder). Đo bằng matcha_prep/do_de_cuong.py
--listen <out>; nghe mù A/B bằng matcha_prep/nghe_ab.py. Đặt tên thư mục có _idaudio để báo cáo ghi đúng chế độ.
Chạy lại = bỏ qua file đã có.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SR = 22050


def lenh_mel(a):
    from matcha.models.matcha_tts import MatchaTTS
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    from tools_vi.audio_mau import doc_audio_mau_cho
    from tools_vi.gta_mel import tim_duong_dan
    from tools_vi.synth_checkpoints import synthesise_rounded

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    out = Path(a.out)
    (out / "_mel").mkdir(parents=True, exist_ok=True)
    (out / "_goc").mkdir(exist_ok=True)
    cfg = {"ckpt": str(a.ckpt), "temperature": a.temperature, "steps": a.steps, "che_do": a.che_do, "seed": a.seed,
           "length_scale": 1.0, "durations": "round",
           **({"cach_do_dai": a.cach_do_dai} if a.cach_do_dai != "mau" else {})}   # mau: giữ khóa cũ (_mel đã có)
    p_cfg = out / "_mel" / "cau_hinh.json"
    if p_cfg.is_file():
        cu = json.loads(p_cfg.read_text(encoding="utf-8"))
        khac = {k: (cu.get(k), cfg.get(k)) for k in set(cfg) | set(cu) if k != "audio_mau" and cu.get(k) != cfg.get(k)}
        if khac:
            sys.exit(f"[LỖI] {out}/_mel đã sinh với cấu hình khác {khac}: chọn --out khác")
    model = MatchaTTS.load_from_checkpoint(a.ckpt, map_location=device).eval()
    am = {}
    if a.che_do == "id_audio":
        with open(a.speakers, encoding="utf-8", newline="") as fh:
            cot = {int(r["id"]): (r.get("audio_mau") or "").strip() for r in csv.DictReader(fh, delimiter="\t")}
        for s in a.ids:
            p = tim_duong_dan(cot[s], a.goc)
            am[s] = (doc_audio_mau_cho(model, str(p))[0].to(device)[None], str(p))
    cfg["audio_mau"] = {s: p for s, (_, p) in am.items()}
    p_cfg.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = []
    for line in Path(a.filelist).read_text(encoding="utf-8").splitlines():
        if line.strip():
            wav, spk, ipa = line.split("|", 2)
            if int(spk) in a.ids:
                rows.append((Path(wav).stem, tim_duong_dan(wav, a.goc), int(spk), ipa))
    if a.gioi_han:
        rows = rows[:a.gioi_han]
    print(f"[MEL] {len(rows)} câu | {a.ckpt} | {device} | T {a.temperature} | {a.steps} bước | {a.che_do} | "
          f"độ dài {'K1 (trung bình 16 mẫu)' if a.cach_do_dai == 'tb' else 'một mẫu'}")
    with torch.inference_mode():
        for k, (uid, wav, spk, ipa) in enumerate(rows):
            if not (out / "_goc" / f"{uid}.wav").exists():
                shutil.copy2(wav, out / "_goc" / f"{uid}.wav")
            if (out / "_mel" / f"{uid}.npy").exists():
                continue
            torch.manual_seed(a.seed + k)
            seq = intersperse(text_to_sequence(ipa, ["ipa_passthrough"])[0], 0)
            x = torch.tensor(seq, dtype=torch.long, device=device)[None]
            xl = torch.tensor([x.shape[-1]], device=device)
            o = synthesise_rounded(model, x, xl, a.steps, a.temperature, torch.tensor([spk], device=device), 1.0,
                                   audio_mau=am[spk][0] if am else None, cach_do_dai=a.cach_do_dai)
            np.save(out / "_mel" / f"{uid}.npy", o["mel"][0].float().cpu().numpy())
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(rows)}", flush=True)
    print(f"[XONG] {out / '_mel'}: {len(list((out / '_mel').glob('*.npy')))} mel")


def nap_vocoder(nguon, device):
    from matcha.cli import load_hifigan
    from matcha.hifigan.denoiser import Denoiser
    if nguon == "univ":
        from tools_vi.train_hifigan import tai_univ
        nguon = tai_univ()
    G = load_hifigan(nguon, device)
    return G, Denoiser(G, mode="zeros")


def lenh_wav(a):
    from matcha.utils.audio import mel_spectrogram
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    out = Path(a.out)
    mels = sorted((out / "_mel").glob("*.npy"))
    if not mels:
        sys.exit(f"[LỖI] {out}/_mel trống: chạy lệnh mel trước")
    for spec in a.vocoder:
        if "=" not in spec:
            sys.exit(f"[LỖI] --vocoder {spec}: cần <tên>=<univ | g_...>[:<khử rè>]")
        ten, nguon = spec.split("=", 1)
        kr = 0.00025
        if ":" in nguon and not Path(nguon).exists():
            nguon, kr = nguon.rsplit(":", 1)
            kr = float(kr)
        if nguon != "univ" and not Path(nguon).is_file():
            sys.exit(f"[LỖI] không thấy vocoder {nguon}")
        G, dn = nap_vocoder(nguon, device)

        def chay(m):
            with torch.inference_mode():
                y = G(m).clamp(-1, 1)
                if kr > 0:
                    y = dn(y.squeeze(1), strength=kr)
                return y.squeeze().float().cpu().numpy()

        dich = [(out / ten, [(p.stem, lambda p=p: torch.from_numpy(np.load(p))[None]) for p in mels])]
        if a.copy_synth:
            def mel_goc(uid):
                y, sr = sf.read(out / "_goc" / f"{uid}.wav", dtype="float32", always_2d=False)
                return mel_spectrogram(torch.from_numpy(y)[None], 1024, 80, SR, 256, 1024, 0, 8000, center=False)
            dich.append((out / f"_vocoder_{ten.replace('_idaudio', '')}", [(p.stem, lambda u=p.stem: mel_goc(u)) for p in mels]))
        for thu_muc, viec in dich:
            thu_muc.mkdir(exist_ok=True)
            n = 0
            for uid, lay in viec:
                if (thu_muc / f"{uid}.wav").exists():
                    continue
                sf.write(thu_muc / f"{uid}.wav", chay(lay().to(device)), SR, subtype="PCM_16")
                n += 1
            print(f"[WAV] {thu_muc.name}: +{n} câu (vocoder {nguon}, khử rè {kr:g})", flush=True)
        del G, dn
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    m = sub.add_parser("mel", help="Sinh mel suy luận (một lần)")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--filelist", required=True)
    m.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    m.add_argument("--goc", default=".")
    m.add_argument("--speakers", help="Cột audio_mau (chế độ id_audio)")
    m.add_argument("--che-do", choices=["id_audio", "id"], default="id_audio")
    m.add_argument("--temperature", type=float, default=0.3)
    m.add_argument("--steps", type=int, default=10)
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--cach-do-dai", choices=["mau", "tb"], default="mau",
                   help="mau: một mẫu độ dài (như 19/11); tb: K1, trung bình 16 mẫu như web chọn giọng từ 25/11")
    m.add_argument("--gioi-han", type=int, default=0)
    m.add_argument("--out", required=True)
    m.add_argument("--cpu", action="store_true")
    w = sub.add_parser("wav", help="Mel -> audio bằng từng vocoder")
    w.add_argument("--out", required=True)
    w.add_argument("--vocoder", nargs="+", required=True, metavar="TÊN=NGUỒN[:KHỬ_RÈ]")
    w.add_argument("--copy-synth", action="store_true", help="Thêm _vocoder_<tên>/: mel audio thật -> vocoder")
    w.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.lenh == "mel":
        if a.che_do == "id_audio" and not a.speakers:
            ap.error("--che-do id_audio cần --speakers")
        lenh_mel(a)
    else:
        lenh_wav(a)


if __name__ == "__main__":
    main()

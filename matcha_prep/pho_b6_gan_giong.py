#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhoAudiobook bước 6: lọc mẫu nhiều người nói — gán mỗi đoạn Whisper (bước 3) cho một giọng bằng ECAPA, hoặc bỏ.
Cần GPU (máy thuê, môi trường ~/asr).

  python3 matcha_prep/pho_b6_gan_giong.py --raw ~/Raw --pho ~/pho

Khác PhoAudiobook: sách nói của họ một người đọc nên lọc SAU khi ghép; tin tức của dự án có nhiều người dẫn trong cùng
video, nên gán giọng cho từng đoạn TRƯỚC khi ghép, và bước ghép (pho_b4_ghep.py) chỉ nối các đoạn liền nhau cùng giọng.

Cách gán:
  - Tâm giọng theo bộ thu: clip mẫu pho/mau_giong/<giọng>/ (pho_chuan_bi.py) chia theo bộ thu khai báo trong
    matcha_prep/bo_thu.tsv (manh_tuan: Đàn Hương / Chiến tranh; hong_nhung: tập 1–4 / Người hàng xóm; giọng khác: một bộ
    thu). Tâm = trung bình embedding ECAPA đã chuẩn hóa, bỏ 10 % clip xa nhất rồi tính lại. Đoạn của một file gốc chỉ so
    với tâm của bộ thu chứa file đó.
  - Clip mẫu nghe xác nhận: mau_giong/_nghe.csv, ket_qua = khac (không phải người của giọng đó) -> bỏ khỏi tâm và dùng
    làm mẫu "người khác" của giọng đó (thuyminh: clip mẫu lấy từ v1 lẫn giọng một người nữ khác).
  - Ngưỡng theo độ dài đoạn: clip mẫu cắt thành mẩu 1 / 1,5 / 2 / 3 / 5 s. Với mỗi độ dài L, ngưỡng(L) = max(p5 độ giống
    các mẩu của chính bộ thu đó với tâm, p99 độ giống các mẩu cùng độ dài của người khác với tâm đó). Người khác = clip mẫu
    của mọi giọng khác + clip khac của giọng đó. Đoạn dài d dùng ngưỡng của L lớn nhất ≤ d. Lý do: embedding của đoạn ngắn
    dao động hơn, nên một ngưỡng tính trên clip 5–11 s loại oan phần lớn đoạn 1–2 s (lần chạy đầu 2026-10-18: anh_khoi chỉ
    gán 36 % đoạn 1–2 s, nghe xác nhận đúng người); vế p99 giữ an toàn ở độ dài mà đúng người và người khác chồng lấn.
    --nguong đặt một ngưỡng chung thay cho mọi ngưỡng tự tính.
  - Đoạn thuộc giọng g khi: g là ứng viên của file (manifest), giống tâm bộ thu của g ≥ ngưỡng(g, bộ thu, độ dài đoạn), và
    hơn ứng viên thứ hai ít nhất --le. Đoạn ngắn hơn --min-giay: để trống (bước ghép sẽ cắt chuỗi ở đó).
Kết quả: pho/gan_giong/<file_id>.jsonl (đoạn + "giong" + "sim" + "nguong"), pho/gan_giong/_bao_cao.txt.
Chạy lại được: file đã gán thì bỏ qua; đổi ngưỡng, clip mẫu hay bảng nghe thì xóa pho/gan_giong rồi chạy lại.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from _asr import doc_16k, giai_phong_vram  # noqa: E402
from pho_chuan_bi import bo_thu_cua, doc_bo_thu  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

SR = 16000
ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
DO_DAI = (1.0, 1.5, 2.0, 3.0, 5.0)      # độ dài mẩu (giây) để tính ngưỡng theo độ dài đoạn
MAU_MOI_CLIP = 3                        # số mẩu không chồng nhau tối đa lấy từ mỗi clip ở mỗi độ dài
MIN_MAU = 30                            # ít mẩu hơn thì dùng ngưỡng của độ dài ngắn hơn liền trước


class Ecapa:
    def __init__(self, device: str, bs: int):
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:          # speechbrain < 1.0
            from speechbrain.pretrained import EncoderClassifier
        self.torch, self.device, self.bs = torch, device, bs
        self.clf = EncoderClassifier.from_hparams(source=ECAPA, savedir=str(Path.home() / ".cache" / "spkrec-ecapa-voxceleb"),
                                                  run_opts={"device": device})

    def __call__(self, xs: list[np.ndarray]) -> np.ndarray:
        """Danh sách mảng 16 kHz -> embedding đã chuẩn hóa [N, 192]; gom lô theo độ dài cho ít phải đệm."""
        torch = self.torch
        out = np.zeros((len(xs), 192), dtype=np.float32)
        thu_tu = sorted(range(len(xs)), key=lambda i: len(xs[i]))
        for k in range(0, len(thu_tu), self.bs):
            idx = thu_tu[k:k + self.bs]
            n = max(len(xs[i]) for i in idx)
            batch = torch.zeros(len(idx), n)
            for j, i in enumerate(idx):
                batch[j, :len(xs[i])] = torch.from_numpy(xs[i])
            lens = torch.tensor([len(xs[i]) / n for i in idx])
            with torch.inference_mode():
                e = self.clf.encode_batch(batch.to(self.device), lens.to(self.device)).squeeze(1)
            out[idx] = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        return out


def tam_giong(e: np.ndarray, bo: float = 0.1) -> np.ndarray:
    """Tâm tính lại sau khi bỏ phần `bo` clip xa nhất (clip mẫu có thể lẫn người khác)."""
    c = e.mean(0); c /= np.linalg.norm(c)
    s = e @ c
    c = e[s >= np.quantile(s, bo)].mean(0)
    return c / np.linalg.norm(c)


def cat_mau(x: np.ndarray, L: float, n: int, rng: random.Random) -> list[np.ndarray]:
    """Tối đa n mẩu dài L giây không chồng nhau: chia clip thành k ô bằng nhau, mỗi ô một mẩu ở vị trí ngẫu nhiên."""
    m = int(L * SR)
    k = min(n, len(x) // m)
    if k == 0:
        return []
    o = len(x) // k
    return [x[i * o + s:i * o + s + m] for i in range(k) for s in [rng.randint(0, o - m)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/Raw")
    ap.add_argument("--pho", default="data/pho")
    ap.add_argument("--bo-thu", default=str(HERE / "bo_thu.tsv"))
    ap.add_argument("--nguong", type=float, default=None, help="Ngưỡng chung thay cho mọi ngưỡng tự tính")
    ap.add_argument("--le", type=float, default=0.10, help="Hơn ứng viên thứ hai ít nhất bao nhiêu (file nhiều giọng)")
    ap.add_argument("--min-giay", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    raw, pho = Path(args.raw), Path(args.pho)
    out_dir = pho / "gan_giong"
    luat = doc_bo_thu(args.bo_thu)
    with (pho / "manifest.tsv").open(encoding="utf-8", newline="") as fh:
        files = [r for r in csv.DictReader(fh, delimiter="\t")]
    co_asr = [r for r in files if (pho / "asr_v3" / f"{r['file_id']}.jsonl").exists()]
    print(f"[GÁN] {len(files)} file trong manifest, {len(co_asr)} file đã có đoạn Whisper (bước 3)")

    # ---- clip mẫu: bộ thu (_nguon.tsv) + nghe xác nhận (_nghe.csv) ----
    nghe = {}
    if (pho / "mau_giong" / "_nghe.csv").is_file():
        with (pho / "mau_giong" / "_nghe.csv").open(encoding="utf-8-sig", newline="") as fh:
            nghe = {(r["giong"], r["file"]): r["ket_qua"].strip().lower() for r in csv.DictReader(fh)}
    mau = []                                        # {giong, bo, khac, x}
    for d in sorted(p for p in (pho / "mau_giong").iterdir() if p.is_dir()):
        nguon = {}
        if (d / "_nguon.tsv").is_file():
            with (d / "_nguon.tsv").open(encoding="utf-8", newline="") as fh:
                nguon = {r["file"]: r["bo_thu"] for r in csv.DictReader(fh, delimiter="\t")}
        for p in sorted(d.glob("*.wav")):
            if d.name in luat and p.name not in nguon:
                sys.exit(f"[LỖI] {p}: giọng có nhiều bộ thu nhưng clip không có trong {d}/_nguon.tsv — chạy lại pho_chuan_bi.py")
            mau.append({"giong": d.name, "bo": nguon.get(p.name, ""), "khac": nghe.get((d.name, p.name)) == "khac",
                        "x": doc_16k(str(p))})
    ecapa = Ecapa(device, args.batch_size)
    t0 = time.time()
    e_clip = ecapa([m["x"] for m in mau])
    rng = random.Random(0)
    e_mau, chu = {}, {}                             # độ dài -> embedding các mẩu, chỉ số clip của từng mẩu
    for L in DO_DAI:
        cat = [(i, y) for i, m in enumerate(mau) for y in cat_mau(m["x"], L, MAU_MOI_CLIP, rng)]
        chu[L] = np.array([i for i, _ in cat], dtype=int)
        e_mau[L] = ecapa([y for _, y in cat])
    print(f"[GÁN] embedding {len(mau)} clip mẫu + {sum(len(v) for v in chu.values())} mẩu cắt ({time.time() - t0:.0f}s)")

    # ---- tâm mỗi (giọng, bộ thu) + ngưỡng theo độ dài ----
    khoa = sorted({(m["giong"], m["bo"]) for m in mau})
    giong_cua = np.array([m["giong"] for m in mau])
    bo_cua = np.array([m["bo"] for m in mau])
    khac_cua = np.array([m["khac"] for m in mau])
    tam, nguong, bang = {}, {}, []
    for g, b in khoa:
        cua_minh = (giong_cua == g) & (bo_cua == b) & ~khac_cua
        nguoi_khac = (giong_cua != g) | ((giong_cua == g) & khac_cua)
        ten_k = g + (f"/{b}" if b else "")
        if cua_minh.sum() < 20:
            sys.exit(f"[LỖI] {ten_k}: chỉ còn {cua_minh.sum()} clip mẫu sau khi bỏ clip khac — cần thêm clip mẫu (pho_chuan_bi.py --n-mau)")
        tam[(g, b)] = c = tam_giong(e_clip[cua_minh])
        nguong[(g, b)] = {}
        p5c, p99c = float(np.quantile(e_clip[cua_minh] @ c, 0.05)), float(np.quantile(e_clip[nguoi_khac] @ c, 0.99))
        nguong_clip = args.nguong if args.nguong is not None else max(p5c, p99c)
        bang.append(f"{ten_k:26s} {cua_minh.sum():4d} clip (bỏ {((giong_cua == g) & (bo_cua == b) & khac_cua).sum()} clip khac)"
                    f" | clip nguyên: của mình p5 {p5c:.3f} p50 {np.median(e_clip[cua_minh] @ c):.3f},"
                    f" người khác p99 {p99c:.3f}")
        truoc = None
        for L in DO_DAI:
            minh, khac = cua_minh[chu[L]], nguoi_khac[chu[L]]
            s_minh, s_khac = e_mau[L][minh] @ c, e_mau[L][khac] @ c
            if minh.sum() < MIN_MAU or khac.sum() < MIN_MAU:
                nguong[(g, b)][L] = truoc if truoc is not None else nguong_clip
                bang.append(f"    {L:3.1f} s: {minh.sum()} mẩu, quá ít -> dùng ngưỡng {nguong[(g, b)][L]:.3f}")
                continue
            p5, p99 = float(np.quantile(s_minh, 0.05)), float(np.quantile(s_khac, 0.99))
            nguong[(g, b)][L] = truoc = args.nguong if args.nguong is not None else max(p5, p99)
            bang.append(f"    {L:3.1f} s: của mình p5 {p5:.3f} ({minh.sum()} mẩu) | người khác p99 {p99:.3f}"
                        f" ({khac.sum()} mẩu) | ngưỡng {nguong[(g, b)][L]:.3f}"
                        + ("  <- theo người khác: ở độ dài này đúng người và người khác chồng lấn" if p99 > p5 and args.nguong is None else ""))
    print("\n".join(["[GÁN] tâm giọng theo bộ thu, ngưỡng theo độ dài đoạn:"] + ["  " + x for x in bang]))

    def nguong_doan(k, dai):
        L = max((l for l in DO_DAI if l <= dai + 1e-9), default=DO_DAI[0])
        return nguong[k][L]

    # ---- gán từng đoạn ----
    out_dir.mkdir(parents=True, exist_ok=True)
    tong, dem = defaultdict(float), defaultdict(int)
    tong_bo = defaultdict(lambda: [0.0, 0.0])       # (giọng, bộ thu) -> [giờ được gán, giờ của file thuộc bộ thu đó]
    t0 = time.time()
    for k, r in enumerate(co_asr, 1):
        fid = r["file_id"]
        dst = out_dir / f"{fid}.jsonl"
        doan = [json.loads(l) for l in (pho / "asr_v3" / f"{fid}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ung_vien = [g for g in r["ung_vien"].split(",") if any(kk[0] == g for kk in tam)]
        bo_file = {g: bo_thu_cua(luat, g, fid) for g in ung_vien}
        if not dst.exists():
            x = doc_16k(str(next(raw.glob(f"{fid}.*"))))
            dai = [d for d in doan if d["end"] - d["start"] >= args.min_giay]
            emb = ecapa([x[int(d["start"] * SR):int(d["end"] * SR)] for d in dai]) if dai else np.zeros((0, 192))
            for d, e in zip(dai, emb):
                d["sim"] = {g: round(float(e @ tam[(g, bo_file[g])]), 4) for g in ung_vien}
                xep = sorted(d["sim"].items(), key=lambda kv: -kv[1])
                tot, s1 = xep[0]
                s2 = xep[1][1] if len(xep) > 1 else -1.0
                d["nguong"] = round(nguong_doan((tot, bo_file[tot]), d["end"] - d["start"]), 4)
                d["giong"] = tot if s1 >= d["nguong"] and s1 - s2 >= args.le else ""
            for d in doan:
                d.setdefault("giong", "")
                d.setdefault("sim", {})
            tmp = dst.with_name(dst.name + ".tmp")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in doan), encoding="utf-8")
            tmp.replace(dst)
        else:
            doan = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()]
        for d in doan:
            g = d["giong"] or ("(ngắn)" if d["end"] - d["start"] < args.min_giay else "(không gán)")
            tong[g] += d["end"] - d["start"]
            dem[g] += 1
        if len(ung_vien) == 1:                      # file một giọng: tỉ lệ được gán theo bộ thu
            g = ung_vien[0]
            tb = tong_bo[(g, bo_file[g])]
            tb[0] += sum(d["end"] - d["start"] for d in doan if d["giong"] == g) / 3600
            tb[1] += sum(d["end"] - d["start"] for d in doan if d["end"] - d["start"] >= args.min_giay) / 3600
        print(f"  [{k}/{len(co_asr)}] {fid}: {len(doan)} đoạn, gán {sum(1 for d in doan if d['giong'])}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    del ecapa
    giai_phong_vram()

    dong = ["giọng / nhãn       số đoạn   giờ"] + [f"{g:18s} {dem[g]:7d} {tong[g] / 3600:6.2f}" for g in sorted(tong)]
    dong += ["", "file một giọng — giờ được gán / giờ đoạn ≥ --min-giay, theo bộ thu:"] + [
        f"  {g + (f'/{b}' if b else ''):26s} {a:6.2f} / {t:6.2f} ({a / max(t, 1e-9):4.0%})" for (g, b), (a, t) in sorted(tong_bo.items())]
    bao_cao = "\n".join(bang + [""] + dong) + "\n"
    (out_dir / "_bao_cao.txt").write_text(bao_cao, encoding="utf-8")
    print("\n" + "\n".join(dong) + f"\n\n[XONG] {out_dir}")


if __name__ == "__main__":
    main()

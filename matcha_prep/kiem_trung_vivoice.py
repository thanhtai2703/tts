#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bước 3 của lộ trình 07/12/2026, H2 thử nhỏ (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4): bỏ phần viVoice trùng giọng với người của
tập đo zero-shot, rồi ghép filelist train của lần V.

Vì sao: viVoice và PhoAudiobook đều lấy từ YouTube. Nếu một người đọc của tập đo (val_zs 5 người, PAB-U 20 người, đều chưa
gặp khi train) cũng có giọng trong viVoice, lần V sẽ được học chính giọng đó và phép đo zero-shot mất giá trị. Đây không phải
lọc lại dữ liệu: chỉ bỏ phần trùng giọng với tập đo.

Cách kiểm, dựa trên TỪNG CÂU (ECAPA speechbrain/spkrec-ecapa-voxceleb, cùng mô hình của thước đo SECS; 16 kHz, cả câu, chuẩn
hóa L2; tâm = trung bình embedding rồi chuẩn hóa):
  - mức câu: câu viVoice giống tâm một người đo >= ngưỡng câu thì bỏ câu đó. Ngưỡng câu mặc định = min(p5 cùng người, p99,9
    khác người), tính trên 25 người đo: "cùng người" = câu thật với tâm các câu còn lại của chính người đó (bỏ-một-ra),
    "khác người" = câu thật với tâm người đo khác. Lấy min để bắt được gần hết câu của một người đo (ưu tiên phép đo đúng),
    đổi lại bỏ nhầm một phần nhỏ câu;
  - mức kênh: kênh có từ --ti-le-kenh (mặc định 10 %) số câu bị bỏ ở mức câu trở lên thì bỏ cả kênh. Kênh một người đọc mà
    giọng trùng một người đo nhưng thu ở chỗ khác có thể chỉ một phần câu vượt ngưỡng câu; bỏ cả kênh để phần còn lại không
    lọt vào train. Chạy thử 09/12/2026 trên 3 file thật: @betterversionvn có 11/58 câu (19 %) giống William_Whitehead, sát
    mức 20 % ban đầu; nên hạ xuống 10 % (thận trọng: thà bỏ nhầm vài kênh giọng na ná còn hơn để lọt giọng người đo).
Không dùng tâm cả kênh để quyết: chạy thử 09/12/2026 trên 3 file viVoice thật, tâm của kênh nhiều người đọc (@FonosVietnam,
@VoizFM) gần như là "giọng trung bình" nên giống mọi người đo (trung vị 0,61, cao hơn mức khác người giữa các người đo, p95
0,59); ngưỡng 0,70 theo tâm kênh bỏ nhầm 14 kênh, trong đó có cả hai kênh đông giọng nhất. Báo cáo vẫn in độ giống tâm kênh để
xem.

  # máy thuê, từ ~/Matcha-TTS, sau build_pho_nen.py và build_vivoice.py. Chạy được cùng lúc với lần train K (ECAPA nhỏ)
  python3 ~/vi-style-tts/matcha_prep/kiem_trung_vivoice.py --pho data/pho_nen --vv data/vivoice

Kết quả:
  <vv>/kenh_trung.tsv             mọi kênh: số câu, số câu bị bỏ, độ giống tâm kênh (chỉ để xem), người đo gần nhất, bỏ cả kênh
  <vv>/cau_trung.tsv              các câu bị bỏ ở mức câu: wav, kênh, độ giống, người đo
  <vv>/kiem_trung.txt             báo cáo: các mốc để đọc ngưỡng, số câu bị bỏ theo kênh và theo người đo
  <vv>/nhung_ecapa.npz            embedding đã tính: chạy lại (đổi ngưỡng) không phải nhúng lại nếu danh sách wav không đổi
  <vv>/filelists/train_h2.txt     filelist train PhoAudiobook + câu viVoice còn lại (lần V dùng file này)
Đường dẫn wav trong tsv và filelist tính từ --goc (gốc Matcha-TTS); không thấy thì thử <pho>/wavs/<phần sau "/wavs/">.
"""
import argparse
import csv
import hashlib
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SR_SV = 16000
NGUON = "speechbrain/spkrec-ecapa-voxceleb"


def utf8():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")


def doc_tsv(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def tim_wav(p, goc, pho):
    for c in (Path(p), goc / p):
        if c.is_file():
            return c
    if "/wavs/" in p:
        c = pho / "wavs" / p.split("/wavs/", 1)[1]
        if c.is_file():
            return c
    raise FileNotFoundError(f"không thấy wav {p} (thử --goc)")


def nap_ecapa(cpu):
    import torch

    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:          # speechbrain < 1.0
        from speechbrain.pretrained import EncoderClassifier
    kw = {}
    try:                         # Windows chưa bật Developer Mode không tạo được symlink (WinError 1314)
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except ImportError:
        pass
    dev = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
    clf = EncoderClassifier.from_hparams(source=NGUON, savedir=str(Path.home() / ".cache" / "spkrec-ecapa-voxceleb"),
                                         run_opts={"device": dev}, **kw)
    return clf, dev


class DuLieu:
    """wav -> tensor 16 kHz mono (đọc và đổi tần số trong worker của DataLoader)."""

    def __init__(self, wavs):
        self.wavs = wavs

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, i):
        import torch
        import torchaudio.functional as taf

        x, sr = sf.read(str(self.wavs[i]), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        t = torch.from_numpy(np.ascontiguousarray(x))
        if sr != SR_SV:
            t = taf.resample(t, sr, SR_SV)
        return i, t


def gom(lo):
    import torch

    idx = torch.tensor([i for i, _ in lo])
    n = max(t.numel() for _, t in lo)
    x = torch.zeros(len(lo), n)
    for k, (_, t) in enumerate(lo):
        x[k, : t.numel()] = t
    lens = torch.tensor([t.numel() / n for _, t in lo])
    return idx, x, lens


def nhung(clf, dev, wavs, batch=32, worker=8, nhan=""):
    """Embedding ECAPA đã chuẩn hóa [n, 192], cùng thứ tự với wavs. Batch gồm các câu gần dài nhau."""
    import torch

    thu_tu = sorted(range(len(wavs)), key=lambda i: Path(wavs[i]).stat().st_size)
    ds = torch.utils.data.Subset(DuLieu(wavs), thu_tu)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=0 if dev == "cpu" else worker, collate_fn=gom)
    E = np.zeros((len(wavs), 192), dtype=np.float32)
    t0, xong = time.time(), 0
    with torch.inference_mode():
        for idx, x, lens in dl:
            e = clf.encode_batch(x.to(dev), lens.to(dev)).reshape(len(idx), -1).float()
            E[idx.numpy()] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            xong += len(idx)
            if nhan and (xong % (batch * 500) < batch or xong == len(wavs)):
                print(f"  {nhan}: {xong}/{len(wavs)} câu, {time.time() - t0:.0f} s", flush=True)
    return E


def tam(E):
    m = E.mean(axis=0)
    return m / (np.linalg.norm(m) + 1e-12)


def main():
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pho", required=True, help="Thư mục build_pho_nen.py (val_zs.tsv, test_pabu.tsv, filelists/train.txt)")
    ap.add_argument("--vv", required=True, help="Thư mục build_vivoice.py (filelists/train.txt, kenh.tsv)")
    ap.add_argument("--goc", default=".", help="Gốc Matcha-TTS: đường dẫn wav trong tsv/filelist tính từ đây")
    ap.add_argument("--nguong-cau", type=float, default=None,
                    help="Mức câu: bỏ câu giống tâm một người đo >= ngưỡng (mặc định min(p5 cùng người, p99,9 khác người))")
    ap.add_argument("--ti-le-kenh", type=float, default=0.1,
                    help="Mức kênh: bỏ cả kênh khi tỉ lệ câu bị bỏ ở mức câu >= giá trị này")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--worker", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tinh-lai", action="store_true", help="Nhúng lại dù đã có nhung_ecapa.npz khớp danh sách wav")
    a = ap.parse_args()
    goc, pho, vv = Path(a.goc), Path(a.pho), Path(a.vv)
    t0 = time.time()

    # người của tập đo
    theo_nguoi = defaultdict(list)
    for ten in ("val_zs.tsv", "test_pabu.tsv"):
        for r in doc_tsv(pho / ten):
            theo_nguoi[(ten.split(".")[0], r["speaker"])].append(tim_wav(r["wav"], goc, pho))
    nguoi = sorted(theo_nguoi)
    wav_do = [w for n in nguoi for w in theo_nguoi[n]]
    cua_do = np.array([k for k, n in enumerate(nguoi) for _ in theo_nguoi[n]])
    # câu viVoice
    dong_vv = [l for l in (vv / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    id_vv = np.array([int(l.split("|")[1]) for l in dong_vv])
    ten_kenh = {int(r["id"]): r["kenh"] for r in doc_tsv(vv / "kenh.tsv")}
    print(f"[TRÙNG] {len(nguoi)} người đo ({len(wav_do)} câu) | viVoice {len(dong_vv)} câu, {len(set(id_vv))} kênh",
          flush=True)

    # embedding (dùng lại nếu danh sách wav không đổi)
    khoa_do = [str(Path(w).as_posix()) for w in wav_do]
    khoa_vv = [l.split("|")[0] for l in dong_vv]
    luu = vv / "nhung_ecapa.npz"
    E_do = E_vv = None
    if luu.is_file() and not a.tinh_lai:
        z = np.load(luu, allow_pickle=False)
        if list(z["khoa_do"]) == khoa_do and list(z["khoa_vv"]) == khoa_vv:
            E_do, E_vv = z["E_do"].astype(np.float32), z["E_vv"].astype(np.float32)
            print(f"  dùng lại embedding trong {luu}", flush=True)
    dev = "—"
    if E_do is None:
        clf, dev = nap_ecapa(a.cpu)
        E_do = nhung(clf, dev, wav_do, a.batch, a.worker)
        E_vv = nhung(clf, dev, [tim_wav(w, goc, pho) for w in khoa_vv], a.batch, a.worker, "viVoice")
        np.savez(luu, E_do=E_do.astype(np.float16), E_vv=E_vv.astype(np.float16), khoa_do=np.array(khoa_do),
                 khoa_vv=np.array(khoa_vv))
        print(f"  nhúng xong sau {time.time() - t0:.0f} s ({dev}) -> {luu}", flush=True)
    T = np.stack([tam(E_do[cua_do == k]) for k in range(len(nguoi))])            # tâm người đo

    # mốc để đọc ngưỡng
    cung_tam, cung_cau, khac_cau = [], [], []
    for k in range(len(nguoi)):
        E = E_do[cua_do == k]
        if len(E) >= 4:
            cung_tam.append(float(tam(E[0::2]) @ tam(E[1::2])))
        if len(E) >= 3:
            for i in range(len(E)):
                cung_cau.append(float(E[i] @ tam(np.delete(E, i, axis=0))))
        khac_cau += list((E @ np.delete(T, k, axis=0).T).ravel())
    cung_cau, khac_cau = np.array(cung_cau), np.array(khac_cau)
    S_tam = T @ T.T
    khac_tam = S_tam[~np.eye(len(nguoi), dtype=bool)]
    p5_cung, p999_khac = float(np.percentile(cung_cau, 5)), float(np.percentile(khac_cau, 99.9))
    t_cau = a.nguong_cau if a.nguong_cau is not None else min(p5_cung, p999_khac)

    # mức câu
    S = E_vv @ T.T                                    # [câu viVoice, người đo]
    j_cau = S.argmax(axis=1)
    g_cau = S[np.arange(len(dong_vv)), j_cau]
    bo_cau = g_cau >= t_cau
    # mức kênh: theo tỉ lệ câu bị bỏ; tâm kênh chỉ để xem
    kenh = sorted(set(id_vv.tolist()))
    so_cau = Counter(id_vv.tolist())
    so_bo = Counter(id_vv[bo_cau].tolist())
    bo_kenh = {k for k in kenh if so_bo[k] / so_cau[k] >= a.ti_le_kenh}
    T_kenh = np.stack([tam(E_vv[id_vv == k]) for k in kenh])
    M = T_kenh @ T.T
    j_k = M.argmax(axis=1)
    g_k = M[np.arange(len(kenh)), j_k]
    giu = [l for l, k, b in zip(dong_vv, id_vv, bo_cau) if k not in bo_kenh and not b]

    thu_tu = sorted(range(len(kenh)), key=lambda i: (-so_bo[kenh[i]] / so_cau[kenh[i]], -so_bo[kenh[i]], -g_k[i]))
    with (vv / "kenh_trung.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tkenh\tso_cau\tso_cau_bo\tti_le_bo\tdo_giong_tam_chi_xem\tnguoi_do_gan_tam\tbo_ca_kenh\n")
        for i in thu_tu:
            k = kenh[i]
            fh.write(f"{k}\t{ten_kenh.get(k, '')}\t{so_cau[k]}\t{so_bo[k]}\t{so_bo[k] / so_cau[k]:.3f}\t{g_k[i]:.3f}\t"
                     f"{nguoi[j_k[i]][1]}\t{int(k in bo_kenh)}\n")
    with (vv / "cau_trung.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("wav\tid\tkenh\tdo_giong\tnguoi_do\n")
        for i in np.flatnonzero(bo_cau)[np.argsort(-g_cau[bo_cau])]:
            fh.write(f"{dong_vv[i].split('|')[0]}\t{id_vv[i]}\t{ten_kenh.get(int(id_vv[i]), '')}\t{g_cau[i]:.3f}\t"
                     f"{nguoi[j_cau[i]][1]}\n")

    # filelist train của lần V
    dong_pho = [l for l in (pho / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    ra = vv / "filelists" / "train_h2.txt"
    ra.write_text("\n".join(dong_pho + giu) + "\n", encoding="utf-8", newline="\n")
    md5 = hashlib.md5(ra.read_bytes()).hexdigest()

    theo_nd = defaultdict(Counter)                   # người đo -> kênh -> số câu bị bỏ
    for i in np.flatnonzero(bo_cau):
        theo_nd[nguoi[j_cau[i]][1]][ten_kenh.get(int(id_vv[i]), str(id_vv[i]))] += 1
    so_bo_tong = len(dong_vv) - len(giu)
    L = [f"kiem_trung_vivoice.py {time.strftime('%Y-%m-%d %H:%M')} ({time.time() - t0:.0f} s, {dev})",
         f"người đo: {len(nguoi)} (val_zs {sum(n[0] == 'val_zs' for n in nguoi)}, PAB-U {sum(n[0] == 'test_pabu' for n in nguoi)}),"
         f" {len(wav_do)} câu | viVoice: {len(dong_vv)} câu, {len(kenh)} kênh",
         "",
         "mốc để đọc ngưỡng (ECAPA, 25 người đo):",
         f"  câu, cùng người (câu với tâm các câu còn lại): p1 {np.percentile(cung_cau, 1):.3f} | p5 {p5_cung:.3f} | "
         f"trung vị {np.median(cung_cau):.3f}",
         f"  câu, khác người (câu với tâm người đo khác): p99 {np.percentile(khac_cau, 99):.3f} | p99,9 {p999_khac:.3f} | "
         f"max {khac_cau.max():.3f} | tỉ lệ >= ngưỡng câu {100 * np.mean(khac_cau >= t_cau):.2f} %",
         (f"  tâm, cùng người (hai nửa số câu): min {min(cung_tam):.3f} | trung vị {np.median(cung_tam):.3f}" if cung_tam
          else "  tâm, cùng người: —") + f" | tâm, khác người: max {khac_tam.max():.3f} | p95 {np.percentile(khac_tam, 95):.3f}",
         f"ngưỡng câu {t_cau:.3f}" + (" (đặt tay)" if a.nguong_cau is not None else
                                     f" = min(p5 cùng người {p5_cung:.3f}, p99,9 khác người {p999_khac:.3f})")
         + f" | bỏ cả kênh khi >= {100 * a.ti_le_kenh:g} % số câu của kênh bị bỏ",
         "",
         f"mức câu: bỏ {int(bo_cau.sum())} câu ({100 * bo_cau.mean():.2f} %) ở {len(so_bo)} kênh | câu viVoice so với người "
         f"đo: p99 {np.percentile(g_cau, 99):.3f} | max {g_cau.max():.3f}",
         f"mức kênh: bỏ {len(bo_kenh)} kênh {sorted(bo_kenh)}",
         f"tâm kênh so với người đo (chỉ để xem, không dùng để quyết): trung vị {np.median(g_k):.3f} | max {g_k.max():.3f}",
         "kênh có tỉ lệ câu bị bỏ cao nhất (ID, câu bị bỏ / tổng, độ giống tâm kênh, kênh):",
         *[f"  {kenh[i]}  {so_bo[kenh[i]]} / {so_cau[kenh[i]]}  {g_k[i]:.3f}  {ten_kenh.get(kenh[i], '')}"
           + ("   <- BỎ CẢ KÊNH" if kenh[i] in bo_kenh else "") for i in thu_tu[:10]],
         "người đo có câu viVoice giống (người: số câu, theo kênh) — nhiều câu dồn vào một kênh là dấu hiệu trùng người thật:",
         *([f"  {n}: {sum(c.values())} câu | " + ", ".join(f"{k} {v}" for k, v in c.most_common(3))
            for n, c in sorted(theo_nd.items(), key=lambda kv: -sum(kv[1].values()))[:10]] or ["  không có"]),
         "",
         f"train_h2.txt: PhoAudiobook {len(dong_pho)} câu + viVoice {len(giu)} câu (bỏ {so_bo_tong}, "
         f"{100 * so_bo_tong / max(len(dong_vv), 1):.2f} %) = {len(dong_pho) + len(giu)} | md5 {md5}"]
    (vv / "kiem_trung.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[XONG] {vv / 'kenh_trung.tsv'}, {vv / 'cau_trung.tsv'}, {vv / 'kiem_trung.txt'}, {ra}")


if __name__ == "__main__":
    main()

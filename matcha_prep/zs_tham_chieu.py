#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mốc tham chiếu zero-shot (Bước 1 của lộ trình 07/12/2026; luật ghi trước khi đo ở docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4,
phần "Mốc tham chiếu"). Đo một mô hình zero-shot tiếng Việt mạnh có sẵn, F5-TTS tiếng Việt của hynt
(huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice, giấy phép CC-BY-NC-SA-4.0), CHỈ để biết trên thước đo của ta mức giống
giọng nào là đạt được; không đưa vào sản phẩm. Cùng 125 câu val_zs, cùng câu nguồn audio mẫu của lần đo G1, cùng thước đo
(SECS cặp ECAPA, % giống, CER PhoWhisper-medium), thêm SECS cặp WavLM-SV làm thước thứ hai. Mô hình nền 400k và web được đo
lại (dùng file đã sinh ở G1) trong cùng lần chạy.

Audio mẫu của F5 cắt từ câu nguồn theo ranh giới từ (MAS của mô hình nền trên chính câu đó), kèm đúng lời của đoạn cắt:
  3s    các từ nằm trọn trong cửa sổ 3 s mà encoder của mô hình ta nhận (như cách "cs" của G1): cùng lượng thông tin
  10s   đoạn dài nhất của câu nguồn, tối đa 10 s (tác giả khuyên audio mẫu dưới 10 s), bắt đầu ở đầu câu hoặc ngay sau một
        dấu câu và kết thúc tại dấu câu hoặc cuối câu: điểm cắt rơi vào chỗ người đọc ngừng, nên MAS lệch vài khung cũng không
        cắt vào từ bên cạnh. Trong các đoạn dài gần bằng nhau (kém dưới 1 s) ưu tiên đoạn không bắt đầu ở đầu câu (lời của
        dữ liệu đôi khi thiếu chữ ở đầu câu), rồi đoạn chứa nhiều từ của đoạn 3s hơn. Không có đoạn như vậy dài từ 4 s thì
        lấy đoạn liền các từ chứa đoạn 3s, mở rộng xen kẽ hai phía tới 10 s.
Điểm cắt: đầu âm đầu tiên và cuối âm cuối cùng của từ theo MAS (không lấy khoảng trống quanh từ), rồi dời tới khung nhỏ
tiếng nhất trong ±6 khung (70 ms), để không cắt giữa âm khi MAS lệch vài khung.
Hai checkpoint: 1000h (model_last.pt, vocab là file config.json) và 6000h (model_last_6000h.pt, vocab config_6000h.json).
Sinh: cả câu trong MỘT lượt. Không dùng infer_process/F5TTS.infer của F5: chúng chia câu dài thành nhiều đoạn sinh song song
(số ngẫu nhiên lẫn thứ tự) và F5TTS.infer bỏ qua seed truyền vào. NFE 32, CFG 2, sway -1, tốc độ 1 (mặc định của F5); seed
theo câu. Audio mẫu được xử lý như preprocess_ref_audio_text của F5: bỏ lặng hai đầu (ngưỡng -42 dBFS), thêm 50 ms lặng, lời
thêm ". ".

Lệnh, theo thứ tự:
  conda activate matcha_demo
  python matcha_prep/zs_tham_chieu.py chuan-bi          # máy nhà, CPU: dựng do_zs_tham_chieu, cắt audio mẫu
  python matcha_prep/dong_goi_colab_zs.py --kq E:/Research/Final/do_zs_tham_chieu --out "G:/My Drive/colab_zs_tham_chieu" --trinh zs_tham_chieu.py
  # Colab (notebook tự chạy): sinh (venv F5) -> do --gpu -> phan-tich -> bao_cao_tham_chieu.md, tom_tat.json, nghe.html
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEN400 = "runs/matcha_pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt"
CT = "runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt"
TAG_NEN = "pho_nen_step399999_round_t0.3_k1_sc_kr0.02"
TAG_WEB = "ct_abc_step019999_round_t0.3_k1_sc_kr0.02"
F5_REPO = "hynt/F5-TTS-Vietnamese-ViVoice"
F5_BAN = {"1000h": ("model_last.pt", "config.json"), "6000h": ("model_last_6000h.pt", "config_6000h.json")}
KIEU = ("10s", "3s")
SR, HOP = 22050, 256
TOI_DA_GIAY = 10.0
NFE, CFG, SWAY, TOC_DO = 32, 2.0, -1.0, 1.0
NGUONG_HA, NGUONG_DU = 75.0, 80.0          # luật mốc tham chiếu (KE_HOACH 3.8.4), % giống ECAPA
COT_CAP = ["dieu_kien", "file", "id", "loai", "speaker", "audio_mau_id", "audio_mau_speaker", "audio_mau_wav",
           "am_bat_dau_giay", "am_so_khung", "text_norm"]
COT_GOI_Y = ["nguon_id", "kieu", "file", "giay", "text", "tu_dau", "tu_cuoi", "khung_dau", "khung_cuoi"]
DAU_CAU = ",.!?;:…"


def doc_tsv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def ghi_tsv(p: Path, cot: list[str], dong: list[dict]):
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(cot) + "\n")
        for r in dong:
            fh.write("\t".join(str(r[k]) for k in cot) + "\n")


def lap_cach() -> list:
    """[(nhãn, mô tả, nguồn, kiểu audio mẫu, vai trò, thư mục)]; vai trò: doi_chung, tham_chieu, moc (xét luật), phu."""
    cs = [("nen400", "Mô hình nền 400k, audio mẫu 3 s (đối chứng)", NEN400, "3s_encoder", "doi_chung", TAG_NEN),
          ("web", "Web hiện tại (ct_abc), audio mẫu 3 s", CT, "3s_encoder", "tham_chieu", TAG_WEB)]
    for kieu in KIEU:                  # thứ tự sinh: cả hai checkpoint với 10s (cách của luật) trước, rồi 3s
        for ban, (ck, _) in F5_BAN.items():
            cs.append((f"f5_{ban}_{kieu}", f"F5 tiếng Việt {ban}, audio mẫu {'≤ 10 s' if kieu == '10s' else '3 s'}",
                       f"{F5_REPO}/{ck}", kieu, "moc" if kieu == "10s" else "phu", f"f5vi_{ban}_tt{kieu}"))
    return cs


def doc_cach(out: Path) -> list:
    p = out / "dieu_kien.json"
    if not p.is_file():
        sys.exit(f"[LỖI] chưa có {p}: chạy python matcha_prep/zs_tham_chieu.py chuan-bi trước")
    return [tuple(c) for c in json.loads(p.read_text(encoding="utf-8"))]


def hat(i: str) -> int:
    return int(hashlib.md5(i.encode("utf-8")).hexdigest()[:8], 16)


# ------------------------------------------------------------------ chuan-bi (máy nhà, CPU)

def cmd_chuan_bi(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(a.goc).resolve()))
    import soundfile as sf
    import torch

    from matcha.models.matcha_tts import MatchaTTS
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse
    from tools_vi.audio_mau import doc_audio_mau, doc_mel_day_du, doc_wav
    from tools_vi.synth_checkpoints import mas_tien_to, tu_ipa

    out, g1 = Path(a.out), Path(a.g1)
    cap_g1 = [r for r in doc_tsv(g1 / "val_zs" / "cap.tsv") if r["loai"] == "cung_nguoi" and r["dieu_kien"] in
              (TAG_NEN, TAG_WEB)]
    nha = {r["id"]: r for r in doc_tsv(g1 / "val_zs_nha.tsv")}
    ids = sorted({r["id"] for r in cap_g1 if r["dieu_kien"] == TAG_NEN})
    if len(ids) != 125 or {r["id"] for r in cap_g1 if r["dieu_kien"] == TAG_WEB} != set(ids):
        sys.exit(f"[LỖI] {g1}/val_zs/cap.tsv: cần 125 câu của nen400 và web (G1), có {len(ids)}")
    (out / "val_zs" / "_goc").mkdir(parents=True, exist_ok=True)
    (out / "val_zs" / "_audio_mau").mkdir(parents=True, exist_ok=True)
    (out / "val_zs" / "_audio_mau_f5").mkdir(parents=True, exist_ok=True)
    shutil.copy2(g1 / "val_zs_nha.tsv", out / "val_zs_nha.tsv")
    n_chep = 0
    for r in cap_g1:
        for src, dst in ((g1 / "val_zs" / r["file"], out / "val_zs" / r["file"]),
                         (g1 / "val_zs" / r["audio_mau_wav"], out / "val_zs" / r["audio_mau_wav"]),
                         (g1 / "val_zs" / "_goc" / f"{r['id']}.wav", out / "val_zs" / "_goc" / f"{r['id']}.wav")):
            if not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n_chep += 1
    ghi_tsv(out / "val_zs" / "cap.tsv", COT_CAP, cap_g1)
    print(f"[G1] {len(ids)} câu, {len(cap_g1)} dòng nen400 + web; chép {n_chep} file (câu sinh, audio mẫu 3 s, câu thật)")

    model = MatchaTTS.load_from_checkpoint(str(ROOT / NEN400), map_location="cpu").eval()
    so = model.audio_mau_cfg.so_khung
    toi_da = int(round(TOI_DA_GIAY * SR / HOP))
    nguon = sorted({r["audio_mau_id"] for r in cap_g1})
    bd_g1 = {r["audio_mau_id"]: float(r["am_bat_dau_giay"]) for r in cap_g1 if r["dieu_kien"] == TAG_NEN}
    goi_y, lech_cs, theo_cau = [], [], 0
    t0 = time.time()
    for k, sid in enumerate(nguon, 1):
        s = nha[sid]
        tu_chu, tu_am = s["text_norm"].split(), s["ipa"].split(" ")
        if len(tu_chu) != len(tu_am):
            sys.exit(f"[LỖI] {sid}: {len(tu_chu)} từ chữ, {len(tu_am)} từ IPA, không cắt theo từ được")
        mel_cau = doc_mel_day_du(s["wav"], model.mel_mean, model.mel_std)[0]
        am, tt = doc_audio_mau(s["wav"], model.mel_mean, model.mel_std, so)
        bd, sk = tt["bat_dau_khung"], tt["so_khung"]
        if sid in bd_g1 and abs(bd * HOP / SR - bd_g1[sid]) > 0.006:
            lech_cs.append(sid)        # cửa sổ 3 s phải trùng cửa sổ encoder đã nhận ở G1
        with torch.inference_mode():
            x = torch.tensor(intersperse(text_to_sequence(s["ipa"], ["ipa_passthrough"])[0], 0), dtype=torch.long)[None]
            sp, am_b = model.chuan_bi_sinh(x, None, am[None])
            mu_x = model.encoder(x, torch.tensor([x.shape[-1]]), model.spk_emb(sp.long()), am_b)[0]
            cum = torch.cumsum(mas_tien_to(model, mu_x, mel_cau[None])[0], 0).tolist()

        def khung(i):
            return 0 if i <= 0 else int(cum[i - 1])

        tu = tu_ipa(s["ipa"])
        bien = [(khung(2 * a_), int(cum[min(2 * b_, len(cum) - 1)])) for a_, b_, _, _ in tu]
        dau_am = [khung(2 * p0 + 1) for _, _, p0, _ in tu]                         # đầu âm đầu tiên của từ
        cuoi_am = [int(cum[min(2 * p1 - 1, len(cum) - 1)]) for _, _, _, p1 in tu]  # cuối âm cuối cùng của từ
        nang = mel_cau.mean(0).numpy()                                              # độ to theo khung (log-mel TB)

        def doi(f, w=6):               # dời điểm cắt tới khung nhỏ tiếng nhất trong ±w khung
            lo, hi = max(0, f - w), min(len(nang) - 1, f + w)
            return lo + int(nang[lo: hi + 1].argmin())
        tot = None                     # 3s: dãy từ liền nhau dài nhất nằm trọn trong cửa sổ (như tien_to_cua_so)
        for i0 in range(len(tu)):
            if bien[i0][0] < bd:
                continue
            i1 = i0
            while i1 + 1 < len(tu) and bien[i1 + 1][1] <= bd + sk:
                i1 += 1
            if bien[i1][1] <= bd + sk and (tot is None or bien[i1][1] - bien[i0][0] > tot[1] - tot[0]):
                tot = (bien[i0][0], bien[i1][1], i0, i1)
        if tot is None:
            sys.exit(f"[LỖI] {sid}: không có từ nào nằm trọn trong cửa sổ 3 s [{bd}, {bd + sk})")
        i0, i1 = tot[2], tot[3]
        j0, j1 = i0, i1                # 10s: mở rộng xen kẽ hai phía, từ trọn vẹn, tổng <= 10 s
        while True:
            them = False
            if j0 > 0 and cuoi_am[j1] - dau_am[j0 - 1] <= toi_da:
                j0, them = j0 - 1, True
            if j1 + 1 < len(tu) and cuoi_am[j1 + 1] - dau_am[j0] <= toi_da:
                j1, them = j1 + 1, True
            if not them:
                break
        n_tu = len(tu)                 # 10s ưu tiên đoạn giới hạn bởi dấu câu ở hai đầu (xem đầu file)
        dau_ok = [k for k in range(n_tu) if k == 0 or tu_chu[k - 1][-1] in DAU_CAU]
        cuoi_ok = [k for k in range(n_tu) if k == n_tu - 1 or tu_chu[k][-1] in DAU_CAU]
        ung = [(cuoi_am[e] - dau_am[b0], b0, e) for b0 in dau_ok for e in cuoi_ok
               if e >= b0 and cuoi_am[e] - dau_am[b0] <= toi_da]
        dai_nhat = max((d for d, _, _ in ung), default=0)
        if dai_nhat >= int(round(4.0 * SR / HOP)):
            gan = [u for u in ung if u[0] >= dai_nhat - int(round(1.0 * SR / HOP))]
            _, j0, j1 = max(gan, key=lambda u: (u[1] != 0, len(set(range(u[1], u[2] + 1)) & set(range(i0, i1 + 1))),
                                                u[0]))
            theo_cau += 1
        x_wav = doc_wav(s["wav"])
        for kieu, (u0, u1) in (("3s", (i0, i1)), ("10s", (j0, j1))):
            f0, f1 = doi(dau_am[u0]), doi(cuoi_am[u1])
            ten = f"_audio_mau_f5/{sid}_{kieu}.wav"
            sf.write(out / "val_zs" / ten, x_wav[f0 * HOP: f1 * HOP], SR, subtype="PCM_16")
            goi_y.append({"nguon_id": sid, "kieu": kieu, "file": ten, "giay": round((f1 - f0) * HOP / SR, 2),
                          "text": " ".join(tu_chu[u0: u1 + 1]), "tu_dau": u0, "tu_cuoi": u1, "khung_dau": f0,
                          "khung_cuoi": f1})
        if k % 20 == 0 or k == len(nguon):
            print(f"  {k}/{len(nguon)} câu nguồn, {time.time() - t0:.0f} s", flush=True)
    if lech_cs:
        sys.exit(f"[LỖI] cửa sổ 3 s lệch với G1 ở {len(lech_cs)} câu nguồn ({lech_cs[:3]}): kiểm doc_audio_mau")
    ghi_tsv(out / "goi_y_f5.tsv", COT_GOI_Y, goi_y)
    (out / "dieu_kien.json").write_text(json.dumps(lap_cach(), ensure_ascii=False, indent=1), encoding="utf-8")
    for kieu in KIEU:
        g = [float(r["giay"]) for r in goi_y if r["kieu"] == kieu]
        print(f"[AUDIO MẪU F5] {kieu}: {len(g)} đoạn, {min(g):.1f}–{max(g):.1f} s, trung bình {sum(g) / len(g):.1f} s"
              + (f"; {theo_cau}/{len(nguon)} đoạn giới hạn bởi dấu câu ở hai đầu" if kieu == "10s" else ""))
    print(f"[XONG] {out}: dieu_kien.json, goi_y_f5.tsv, val_zs/. Bước sau: python matcha_prep/dong_goi_colab_zs.py --kq "
          f"{out} --out \"G:/My Drive/colab_zs_tham_chieu\" --trinh zs_tham_chieu.py")


# ------------------------------------------------------------------ sinh (Colab, venv F5)

def cat_lang_hai_dau(x, sr, nguong_db=-42.0, buoc_ms=10, them_ms=50):
    """Như remove_silence_edges của F5 (pydub detect_leading_silence, ngưỡng -42 dBFS, bước 10 ms) rồi thêm 50 ms lặng."""
    import numpy as np

    n = max(1, int(sr * buoc_ms / 1000))

    def dau(v):
        i = 0
        while i + n <= len(v):
            rms = float(np.sqrt(np.mean(np.square(v[i: i + n], dtype=np.float64))))
            if rms > 0 and 20 * np.log10(rms) >= nguong_db:
                break
            i += n
        return i

    a0 = dau(x)
    a1 = len(x) - dau(x[::-1])
    y = x[a0: a1] if a1 > a0 else x
    return np.concatenate([y, np.zeros(int(sr * them_ms / 1000), dtype=y.dtype)])


def loi_goi_y(t: str) -> str:
    """Như preprocess_ref_audio_text của F5: lời phải kết thúc bằng ". "."""
    if not t.endswith(". ") and not t.endswith("。"):
        t = t + " " if t.endswith(".") else t + ". "
    return t


def cmd_sinh(a):
    # Colab đặt MPLBACKEND = backend inline của notebook; venv F5 không có gói đó nên matplotlib (F5 nạp khi import) báo
    # lỗi. Sinh không vẽ gì: dùng Agg.
    os.environ["MPLBACKEND"] = "Agg"
    import numpy as np
    import soundfile as sf
    import torch
    from importlib.resources import files
    from omegaconf import OmegaConf

    from f5_tts.infer.utils_infer import infer_batch_process, load_model, load_vocoder
    from f5_tts.model import DiT
    from f5_tts.model.utils import seed_everything

    out = Path(a.out)
    cs = [c for c in doc_cach(out) if c[0].startswith("f5_") and (not a.chi or c[0] in a.chi)]
    goi_y = {(r["nguon_id"], r["kieu"]): r for r in doc_tsv(out / "goi_y_f5.tsv")}
    nha = {r["id"]: r for r in doc_tsv(out / "val_zs_nha.tsv")}
    cap = doc_tsv(out / "val_zs" / "cap.tsv")
    cap_nen = sorted([r for r in cap if r["dieu_kien"] == TAG_NEN], key=lambda r: r["id"])[: a.n]
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    arch = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_Base.yaml"))).model.arch
    vocoder = load_vocoder("vocos", False, "", device)
    f5_dir = Path(a.f5_dir)
    moi, hong = [], []
    t_bd = time.time()
    ban_da_nap, model, ban_hong = None, None, set()
    # cách của luật (audio mẫu <= 10 s, cả hai checkpoint) sinh trước: phiên Colab bị ngắt thì vẫn đủ để kết luận
    for nhan, mo_ta, _, kieu, _, tag in sorted(cs, key=lambda c: (c[3] != "10s", c[0])):
        ban = nhan.split("_")[1]
        if ban in ban_hong:
            continue
        ck, voc = (f5_dir / f for f in F5_BAN[ban])
        if ban != ban_da_nap:
            model = None
            if device == "cuda":
                torch.cuda.empty_cache()
            try:
                if not ck.is_file() or not voc.is_file():
                    raise FileNotFoundError(str(ck if not ck.is_file() else voc))
                try:
                    model = load_model(DiT, arch, str(ck), mel_spec_type="vocos", vocab_file=str(voc), device=device)
                except KeyError:       # checkpoint không có ema_model_state_dict
                    model = load_model(DiT, arch, str(ck), mel_spec_type="vocos", vocab_file=str(voc), use_ema=False,
                                       device=device)
            except Exception as e:     # noqa: BLE001  thiếu file, hoặc không khớp kiến trúc F5TTS_Base: bỏ bản này
                ban_hong.add(ban)
                hong.append(f"{ban}: {type(e).__name__}: {str(e)[:200]}")
                print(f"[BỎ] {hong[-1]}", flush=True)
                continue
            ban_da_nap = ban
        d = out / "val_zs" / tag
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n=== {nhan}: {mo_ta} -> {d}", flush=True)
        for k, r in enumerate(cap_nen, 1):
            g = goi_y[(r["audio_mau_id"], kieu)]
            dst = d / f"{r['id']}.wav"
            if not dst.is_file():
                x, sr = sf.read(str(out / "val_zs" / g["file"]), dtype="float32", always_2d=False)
                x = cat_lang_hai_dau(x if x.ndim == 1 else x.mean(axis=1), sr)
                seed_everything(hat(r["id"]))
                wav, sr_ra, _ = next(infer_batch_process(
                    (torch.from_numpy(np.ascontiguousarray(x))[None], sr), loi_goi_y(g["text"]),
                    [nha[r["id"]]["text_norm"]], model, vocoder, mel_spec_type="vocos", progress=None, nfe_step=a.nfe,
                    cfg_strength=CFG, sway_sampling_coef=SWAY, speed=TOC_DO, device=device))
                sf.write(str(dst), wav, sr_ra, subtype="PCM_16")
            moi.append({**{c: r[c] for c in COT_CAP}, "dieu_kien": tag, "file": f"{tag}/{r['id']}.wav",
                        "audio_mau_wav": g["file"], "am_bat_dau_giay": round(int(g["khung_dau"]) * HOP / SR, 3),
                        "am_so_khung": int(g["khung_cuoi"]) - int(g["khung_dau"])})
            if k % 25 == 0 or k == len(cap_nen):
                print(f"  {k}/{len(cap_nen)} câu, {(time.time() - t0) / 60:.1f} phút; đã chạy {(time.time() - t_bd) / 60:.1f} "
                      f"phút", flush=True)
    tags = {m["dieu_kien"] for m in moi}
    giu = [r for r in cap if r["dieu_kien"] not in tags]
    ghi_tsv(out / "val_zs" / "cap.tsv", COT_CAP, giu + moi)
    (out / "sinh_f5.json").write_text(json.dumps({"nfe": a.nfe, "cfg": CFG, "sway": SWAY, "toc_do": TOC_DO,
                                                  "thiet_bi": device, "so_cau": len(cap_nen), "hong": hong,
                                                  "cach": sorted(tags)}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(f"\n[XONG] sinh F5: {len(moi)} câu ({', '.join(sorted(tags))})" + (f"; BỎ: {hong}" if hong else ""))
    if not tags:
        sys.exit("[LỖI] không sinh được cách F5 nào")


# ------------------------------------------------------------------ do (Colab, venv đo)

def cmd_do(a):
    sys.path.insert(0, str(HERE))
    import zs_muc1 as zm

    out = Path(a.out)
    sinh = {r["dieu_kien"] for r in doc_tsv(out / "val_zs" / "cap.tsv")}
    cach = [(c[0], c[1], [], c[5]) for c in doc_cach(out) if c[5] in sinh]
    zm.cmd_do(a, cach=cach, wavlm_tat_ca=True)


# ------------------------------------------------------------------ phan-tich

def cmd_phan_tich(a):
    import numpy as np

    sys.path.insert(0, str(HERE))
    import zs_tang1 as zs

    out = Path(a.out)
    cs = doc_cach(out)
    mo_ta = {c[0]: c[1] for c in cs}
    vai = {c[0]: c[4] for c in cs}
    nhan_cua = {c[5]: c[0] for c in cs}
    cap = [r for r in zs.doc_cap(out) if r["dieu_kien"] in nhan_cua and r["loai"] == "cung_nguoi" and r["phan"] == "val_zs"]
    co = [c[0] for c in cs if any(nhan_cua[r["dieu_kien"]] == c[0] for r in cap)]
    cache = zs.doc_cache(out / "do" / "dac_trung.jsonl")
    if "nen400" not in co or not cache:
        sys.exit("[LỖI] chưa sinh hoặc chưa đo: chạy zs_tham_chieu.py sinh (venv F5) rồi zs_tham_chieu.py do")

    def V(p: Path, k: str):
        c = cache.get(zs.khoa(p))
        if c is None or k not in c:
            sys.exit(f"[LỖI] chưa đo {p} ({k}), hoặc file đã sinh lại sau khi đo: chạy lại bước đo")
        v = np.asarray(c[k], dtype=np.float64)
        return v / np.linalg.norm(v)

    def cer_cua(p: Path) -> float:
        c = cache.get(zs.khoa(p), {})
        return c["cer"] * 100 if "cer" in c else float("nan")

    ids = sorted({r["id"] for r in cap})
    nguoi = {r["id"]: r["speaker"] for r in cap}
    goc = {i: out / "val_zs" / "_goc" / f"{i}.wav" for i in ids}
    theo_nguoi = {}
    for i in ids:
        theo_nguoi.setdefault(nguoi[i], []).append(i)
    f0 = {s: zs.trung_vi_f0([goc[i] for i in ii]) for s, ii in theo_nguoi.items()}
    gioi = {s: ("nam" if f < zs.NGUONG_NAM_HZ else "nữ") for s, f in f0.items()}
    m = {n: {} for n in co}
    tran_tb, san_tb = {}, {}
    for k in ("ecapa", "wavlm"):
        Eg = {i: V(goc[i], k) for i in ids}
        tran, san, ok = {}, {}, {}
        for i in ids:
            cung = [j for j in theo_nguoi[nguoi[i]] if j != i]
            la = [j for j in ids if nguoi[j] != nguoi[i] and gioi[nguoi[j]] == gioi[nguoi[i]]]
            ok[i] = bool(la) and bool(cung)
            la = la or [j for j in ids if nguoi[j] != nguoi[i]]
            tran[i] = float(np.mean([Eg[i] @ Eg[j] for j in cung])) if cung else float("nan")
            san[i] = float(np.mean([Eg[i] @ Eg[j] for j in la]))
            ok[i] = ok[i] and tran[i] > san[i]
        tran_tb[k] = float(np.nanmean(list(tran.values())))
        san_tb[k] = float(np.mean(list(san.values())))
        for r in cap:
            n, i = nhan_cua[r["dieu_kien"]], r["id"]
            s = float(V(out / "val_zs" / r["file"], k) @ Eg[i])
            m[n].setdefault(i, {})[f"secs_{k}"] = s
            m[n][i][f"giong_{k}"] = (s - san[i]) / (tran[i] - san[i]) * 100 if ok[i] else float("nan")
            m[n][i]["cer"] = cer_cua(out / "val_zs" / r["file"])
    cot = ("secs_ecapa", "giong_ecapa", "secs_wavlm", "giong_wavlm", "cer")
    tong = {n: {c: zs.tb_ci(x[c] for x in m[n].values()) for c in cot} for n in co}
    cer_that = zs.tb_ci([cer_cua(goc[i]) for i in ids])

    def hieu(n1, n0, c):
        chung = [i for i in ids if i in m[n1] and i in m[n0]]
        return zs.tb_ci(m[n1][i][c] - m[n0][i][c] for i in chung)

    moc = [n for n in co if vai[n] == "moc"]
    quyet = None
    if moc:
        tot = max(moc, key=lambda n: tong[n]["giong_ecapa"][0])
        g = tong[tot]["giong_ecapa"][0]
        nhanh = "ha_dich" if g < NGUONG_HA else ("phan_re" if g < NGUONG_DU else "buoc2")
        de, dw = hieu(tot, "nen400", "secs_ecapa"), hieu(tot, "nen400", "secs_wavlm")
        lech = (de[0] - de[1] > 0 and dw[0] + dw[1] < 0) or (de[0] + de[1] < 0 and dw[0] - dw[1] > 0)
        quyet = {"moc": tot, "giong_ecapa": tong[tot]["giong_ecapa"], "nhanh": nhanh, "dsecs_ecapa": de,
                 "dsecs_wavlm": dw, "hai_thuoc_nguoc_chieu": bool(lech)}

    md = ["# Mốc tham chiếu zero-shot: F5-TTS tiếng Việt trên val_zs", "",
          f"- Ngày {time.strftime('%Y-%m-%d %H:%M')}; luật trong docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4 (phần \"Mốc tham "
          "chiếu\"), viết trước khi đo.",
          f"- {len(ids)} câu val_zs của {len(theo_nguoi)} người chưa gặp, cùng câu nguồn audio mẫu như G1; ± là khoảng tin "
          "cậy 95 % (t, theo câu).",
          "- SECS cặp = cos giữa câu sinh và câu thật cùng câu của đúng người; % giống = (SECS cặp − sàn) / (trần − sàn), trần "
          "và sàn tính riêng cho từng thước đo.",
          f"- ECAPA: trần {zs.so(tran_tb['ecapa'])}, sàn {zs.so(san_tb['ecapa'])}. WavLM-SV: trần {zs.so(tran_tb['wavlm'])}, "
          f"sàn {zs.so(san_tb['wavlm'])}. CER audio thật {zs.f_ci(cer_that, 1)} %.",
          "- F5 tiếng Việt (hynt, CC-BY-NC-SA-4.0) chỉ dùng để đo mốc, không vào sản phẩm.", "",
          "## 1. Từng cách sinh", "",
          "| Cách sinh | n | SECS ECAPA | % giống ECAPA | SECS WavLM | % giống WavLM | CER % | Δ SECS ECAPA so với nền | "
          "Δ SECS WavLM so với nền |", "|---|---|---|---|---|---|---|---|---|"]
    for n in co:
        t = tong[n]
        de = zs.f_ci(hieu(n, "nen400", "secs_ecapa"), 3, dau=True) if n != "nen400" else "—"
        dw = zs.f_ci(hieu(n, "nen400", "secs_wavlm"), 3, dau=True) if n != "nen400" else "—"
        md.append(f"| {mo_ta[n]} | {t['secs_ecapa'][2]} | {zs.f_ci(t['secs_ecapa'])} | {zs.f_ci(t['giong_ecapa'], 0)} | "
                  f"{zs.f_ci(t['secs_wavlm'])} | {zs.f_ci(t['giong_wavlm'], 0)} | {zs.f_ci(t['cer'], 1)} | {de} | {dw} |")
    md += ["", "## 2. Luật mốc tham chiếu", "",
           f"Mốc = % giống ECAPA của cách tốt hơn trong hai checkpoint F5 với audio mẫu ≤ 10 s. Dưới {zs.so(NGUONG_HA, 0)} %: "
           f"hạ đích zero-shot, dừng chi tiền thuê cho zero-shot. Từ {zs.so(NGUONG_HA, 0)} đến dưới {zs.so(NGUONG_DU, 0)} %: "
           f"chỉ làm phần rẻ của bước 2. Từ {zs.so(NGUONG_DU, 0)} % trở lên: làm bước 2 đầy đủ.", ""]
    if quyet:
        ten = {"ha_dich": "**hạ đích zero-shot**, dừng chi tiền thuê cho zero-shot",
               "phan_re": "**chỉ làm phần rẻ của bước 2** (H1 buộc, vector người nói; chưa làm H2)",
               "buoc2": "**làm bước 2 đầy đủ** (ba thử nghiệm ngắn có cổng sớm); H2 tùy kết quả bước 2"}[quyet["nhanh"]]
        md += ["| Mốc | % giống ECAPA | Δ SECS ECAPA so với nền | Δ SECS WavLM so với nền | Kết quả |", "|---|---|---|---|---|",
               f"| {mo_ta[quyet['moc']]} | {zs.f_ci(quyet['giong_ecapa'], 0)} | {zs.f_ci(quyet['dsecs_ecapa'], 3, dau=True)} | "
               f"{zs.f_ci(quyet['dsecs_wavlm'], 3, dau=True)} | {ten} |", ""]
        if quyet["hai_thuoc_nguoc_chieu"]:
            md += ["- **Chú ý:** ECAPA và WavLM-SV cho Δ ngược chiều nhau, cả hai đều ngoài khoảng tin cậy. Không kết luận "
                   "chỉ bằng ECAPA; cần nghe trước khi quyết.", ""]
    else:
        md += ["- Chưa có cách F5 nào với audio mẫu ≤ 10 s để xét luật.", ""]
    if moc:
        tot = quyet["moc"]
        md += [f"## 3. Theo người: % giống ECAPA ({mo_ta[tot]} so với nền 400k)", "",
               "| Người | Giới | Nền 400k | F5 (mốc) |", "|---|---|---|---|"]
        for sp in sorted(theo_nguoi):
            ii = theo_nguoi[sp]
            a0 = np.nanmean([m["nen400"][i]["giong_ecapa"] for i in ii if i in m["nen400"]])
            a1 = np.nanmean([m[tot][i]["giong_ecapa"] for i in ii if i in m[tot]])
            md.append(f"| {sp} | {gioi[sp]} | {zs.so(float(a0), 0)} | {zs.so(float(a1), 0)} |")
        md.append("")
    sinh_f5 = out / "sinh_f5.json"
    if sinh_f5.is_file():
        tt = json.loads(sinh_f5.read_text(encoding="utf-8"))
        md += [f"- Sinh F5: NFE {tt['nfe']}, CFG {tt['cfg']}, sway {tt['sway']}, tốc độ {tt['toc_do']}, {tt['thiet_bi']}"
               + (f"; bỏ: {tt['hong']}" if tt["hong"] else "") + ".", ""]
    md += ["Nghe: mở nghe.html trong cùng thư mục (cần thư mục val_zs/ cạnh nó)."]
    (out / "bao_cao_tham_chieu.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def js(x):
        if isinstance(x, tuple):
            return list(x)
        if isinstance(x, dict):
            return {k: js(v) for k, v in x.items()}
        return x

    (out / "tom_tat.json").write_text(json.dumps({"tong": js(tong), "quyet": js(quyet), "tran": tran_tb, "san": san_tb,
                                                  "f0": f0, "gioi": gioi, "n_cau": len(ids)}, ensure_ascii=False,
                                                 indent=1), encoding="utf-8")
    vz = [r for r in cap]
    zs.trang_nghe(out, vz, [], {c[5]: c[0] for c in cs}, mo_ta, co, ids, goc, {})
    p = out / "nghe.html"
    if p.is_file():
        p.write_text(p.read_text(encoding="utf-8").replace("zero-shot tầng 1", "mốc tham chiếu F5"), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out / 'bao_cao_tham_chieu.md'}, {out / 'tom_tat.json'}, {out / 'nghe.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lenh", choices=["chuan-bi", "sinh", "do", "phan-tich"])
    ap.add_argument("--out", default=str(ROOT / "do_zs_tham_chieu"))
    ap.add_argument("--g1", default=str(ROOT / "do_zs_h1"), help="Thư mục đo G1 (cặp câu, file đã sinh, câu thật)")
    ap.add_argument("--goc", default=str(ROOT / "_demo_moi"), help="Cây Matcha của máy nhà (chuan-bi)")
    ap.add_argument("--f5-dir", default="/content/f5vi", help="sinh: thư mục có model_last.pt, config.json, ...")
    ap.add_argument("--n", type=int, default=125, help="sinh: số câu (125 = cả val_zs; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--nfe", type=int, default=NFE, help="sinh: số bước ODE (luật dùng 32; nhỏ hơn chỉ để chạy thử)")
    ap.add_argument("--chi", nargs="*", default=None, help="sinh: chỉ các cách này (nhãn f5_...)")
    ap.add_argument("--cpu", action="store_true", help="sinh: chạy trên CPU (chỉ để chạy thử)")
    ap.add_argument("--gpu", action="store_true", help="do: cho dùng GPU")
    ap.add_argument("--rieng", nargs="*", default=[], help="do: audio thu ở nhà (mốc tham chiếu không dùng)")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    {"chuan-bi": cmd_chuan_bi, "sinh": cmd_sinh, "do": cmd_do, "phan-tich": cmd_phan_tich}[a.lenh](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm thử CPU cho mã train của giai đoạn B (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, P3 và 2b): datamodule (audio mẫu ngoài,
nhãn 2b), MatchaTTS (audio mẫu ngoài, điều kiện 2b), InitWeights (2b, hang_id), config p3_v2 và p3_2b. Nạp checkpoint thật
trên CPU, vài phút. Chạy từ thư mục gốc Matcha-TTS của máy nhà (_demo_moi), conda env matcha_demo:

  python tools_vi/kiem_thu_p3.py --ckpt E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt \
      --goc E:/Research/Matcha-TTS

--goc: thư mục Matcha-TTS có data/p3, data/doan_ngan, data/da_giong_v2b (đường dẫn trong filelist tính từ đây) và
matcha/data/text_mel_datamodule.py bản gốc (bd4d90d) làm mốc cho mục 1 (hoặc --dm-goc). Máy thuê: THUE_MAY.md 13.4.

Các mục (dừng ở mục hỏng đầu tiên):
  1. Datamodule không đặt khóa mới = mã gốc: từng mẫu và batch y hệt, kể cả dòng có cột 4; bật khóa mới nhưng dòng không có
     cột 4, không có nhãn (như PhoAudiobook) cũng y hệt.
  2. Audio mẫu ngoài: mọi đoạn ngắn có vùng đủ so_khung khung và vùng không chồng lên đoạn; đoạn cắt nằm trong vùng, kể cả vị
     trí cuối cùng; cột 4 khớp metadata của data/doan_ngan.
  3. Nhãn 2b: vung_am trùng synth_checkpoints.tu_ipa trên mọi dòng có nhãn; số từ = so_tu; mỗi ký tự IPA một ký hiệu; ký hiệu
     nhận đúng nhãn của từ; dấu cách, dấu câu và trống ở hai đầu từ không có nhãn.
  4. InitWeights: v2 và 2b nạp v1; 2b thiếu đúng lớp chiếu nhãn và lớp đó bằng 0; hàng 7, 8 = hàng 1, 2; tensor khác y hệt.
  5. Sinh: 2b mới khởi tạo cho mel y hệt v2 cùng seed, có nhãn hay không.
  6. Train: 2b mới khởi tạo cho loss y hệt v2 cùng seed (bỏ ngẫu nhiên của 2b không đụng RNG chung); audio mẫu ngoài với
     co_ngoai toàn 0 y hệt không truyền; co_ngoai = 1 thì encoder nhận đúng đoạn ngoài và không che loss.
  7. Nhãn không vào bộ độ dài: lớp chiếu khác 0 thì đổi nhãn làm mu đổi, đầu vào bộ độ dài y hệt; gradient của loss độ dài tới
     lớp chiếu 2b bằng 0. Bỏ ngẫu nhiên giữ khoảng 0,5 x 0,8 số ký hiệu có nhãn, cả từ cùng một quyết định.
  8. Vài bước train trên CPU (datamodule -> DataLoader -> get_losses -> Adam) cho v2 và 2b: loss hữu hạn; lớp chiếu 2b khác 0
     sau bước đầu.
  9. Config: compose experiment=p3_v2 và p3_2b bằng Hydra; các khóa đúng, phần còn lại như ct_abc; instantiate datamodule,
     model, InitWeights.
 10. Đo lúc sinh (tools_vi/hai_luot.py) trên audio thật với độ dài MAS cho đúng nhãn train nhan.tsv.
 11. Sinh hai lượt: từ được nhấn kéo dài đúng tỉ lệ, ký hiệu khác giữ độ dài; điều kiện lượt 2 = số đo lượt 1 + Δ.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from pathlib import Path

import torch

GOC_DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DEMO))

from matcha.data.text_mel_datamodule import (  # noqa: E402
    TextMelBatchCollate,
    TextMelDataModule,
    TextMelDataset,
    doc_nhan_2b,
    nhan_ky_hieu,
    vung_am,
)
from matcha.models.matcha_tts import MatchaTTS  # noqa: E402
from tools_vi.init_weights import InitWeights  # noqa: E402
from tools_vi.synth_checkpoints import tu_ipa  # noqa: E402

SO_KHUNG = 259
HANG_ID = {7: [1], 8: [2]}
NHAN = "data/p3/nhan_2b/nhan.tsv"
# Chuỗi train tiếp mô hình nền (KE_HOACH mục 3.7, Z1-3b): pho_nen_tiep -> pho_nen_c_moi -> ct_abc_moi = v1 mới của v2, 2b
V1_MOI = "logs/ct_abc_moi/checkpoints/ct_abc_moi_step=019999.ckpt"
CHUOI_MOI = {   # bản: (bản gốc, run_name, tên checkpoint, khởi tạo InitWeights hoặc None, max_steps)
    "pho_nen_tiep": ("pho_nen", "pho_nen_tiep", "pho_nen_{step:06d}", None, 400000),
    "pho_nen_c_moi": ("pho_nen_c", "pho_nen_c_moi", "pho_nen_c_moi_{step:06d}",
                      "logs/pho_nen_tiep/checkpoints/pho_nen_step=399999.ckpt", 50000),
    "ct_abc_moi": ("ct_abc", "ct_abc_moi", "ct_abc_moi_{step:06d}",
                   "logs/pho_nen_c_moi/checkpoints/pho_nen_c_moi_step=049999.ckpt", 20000),
}
KHOA_MOI = ("audio_mau_ngoai", "co_ngoai", "nhan", "co_nhan", "tu")


def dat(dieu_kien, ten):
    if not dieu_kien:
        raise SystemExit(f"[HỎNG] {ten}")
    print(f"  [OK] {ten}")


def giong_het(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(giong_het(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(giong_het(u, v) for u, v in zip(a, b))
    return a == b


def nap_dm_goc(f: Path):
    spec = importlib.util.spec_from_file_location("text_mel_datamodule_goc", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if hasattr(m, "vung_am"):
        raise SystemExit(f"[LỖI] {f} không phải bản gốc (đã có overlay): dùng --dm-goc (máy thuê: git show HEAD:...)")
    return m


def doc_filelist(p) -> list[list[str]]:
    with open(p, encoding="utf-8") as fh:
        return [line.strip().split("|") for line in fh if line.strip()]


def ghi_filelist(dong: list[list[str]], thu_muc: str, ten: str) -> str:
    p = os.path.join(thu_muc, ten)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("".join("|".join(r) + "\n" for r in dong))
    return p


def rai(ds: list, k: int) -> list:
    return [ds[int(i * len(ds) / k)] for i in range(k)] if len(ds) > k else list(ds)


def bo_khoa(batch: dict, khoa) -> dict:
    return {k: v for k, v in batch.items() if k not in khoa}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--goc", required=True, help="Thư mục Matcha-TTS có data/ và datamodule bản gốc")
    ap.add_argument("--bo-train", action="store_true", help="Bỏ mục 8 (vài bước train, chậm nhất)")
    ap.add_argument("--dm-goc", default=None, help="matcha/data/text_mel_datamodule.py bản gốc bd4d90d (mặc định: trong "
                    "--goc; máy thuê: git -C ~/Matcha-TTS show HEAD:matcha/data/text_mel_datamodule.py > ~/dm_goc.py)")
    ap.add_argument("--mas", default=str(GOC_DEMO.parent / "data/matcha/giai_doan_b/mas/train.tsv"),
                    help="train.tsv của can_chinh_mas.py (mục 10)")
    ap.add_argument("--the-2b", default=str(GOC_DEMO.parent / "data/matcha/giai_doan_b/the_2b.tsv"),
                    help="the_2b.tsv của giai_doan_c.py tao-the-2b (mục 11)")
    a = ap.parse_args()
    a.mas = str(Path(a.mas).resolve())
    global THE_CAU
    with open(a.the_2b, encoding="utf-8", newline="") as fh:
        THE_CAU = {r["id"]: json.loads(r["the"]) for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    t0 = time.time()
    ckpt = str(Path(a.ckpt).resolve())
    goc = Path(a.goc).resolve()
    os.chdir(goc)                       # đường dẫn wav trong filelist tính từ thư mục Matcha-TTS
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 2) - 2)))
    import matcha.utils.monotonic_align as ma
    if ma.maximum_path_c is None:       # máy nhà không build Cython: MAS numpy của gta_mel (cùng kết quả, chậm hơn)
        from tools_vi.gta_mel import maximum_path as mas_numpy
        ma.maximum_path = mas_numpy
        print("[CHÚ Ý] chưa build monotonic_align.core: forward lúc train dùng MAS numpy của tools_vi/gta_mel.py")

    v1 = MatchaTTS.load_from_checkpoint(ckpt, map_location="cpu").eval()
    hp = dict(v1.hparams)
    tk = dict(hp["data_statistics"])
    ts = dict(n_spks=hp["n_spks"], cleaners=["ipa_passthrough"], add_blank=True, n_fft=1024, n_mels=80, sample_rate=22050,
              hop_length=256, win_length=1024, f_min=0, f_max=8000, data_parameters=tk, seed=1234, load_durations=False)
    print(f"[NẠP] {ckpt} (CPU), n_spks {hp['n_spks']}, mel {tk}")

    du_an = doc_filelist("data/p3/filelists/du_an.txt")
    val = doc_filelist("data/p3/filelists/val.txt")
    ba_cot = [r for r in du_an[: len(du_an) // 2] if len(r) == 3]
    bon_cot = [r for r in du_an[: len(du_an) // 2] if len(r) == 4]
    print(f"[DỮ LIỆU] du_an.txt {len(du_an)} dòng (nửa đầu: {len(ba_cot)} clip, {len(bon_cot)} đoạn), val {len(val)}")
    tmp = tempfile.mkdtemp(prefix="kiem_thu_p3_")

    # ---- 1. datamodule mặc định = mã gốc ----
    print("1. Datamodule không đặt khóa mới = mã gốc")
    dm_goc = nap_dm_goc(Path(a.dm_goc).resolve() if a.dm_goc else goc / "matcha/data/text_mel_datamodule.py")
    mau = rai(ba_cot, 8) + rai(bon_cot, 8) + rai(val, 4)
    fl = ghi_filelist(mau, tmp, "mau.txt")
    ds_goc, ds_moi = dm_goc.TextMelDataset(fl, **ts), TextMelDataset(fl, **ts)
    dat(giong_het(ds_goc.filepaths_and_text, ds_moi.filepaths_and_text), "cùng thứ tự sau khi xáo (random.seed)")
    it_goc = [ds_goc.get_datapoint(r) for r in mau]
    it_moi = [ds_moi.get_datapoint(r) for r in mau]
    dat(all(giong_het(u, v) for u, v in zip(it_goc, it_moi)), f"{len(mau)} mẫu y hệt (có {sum(len(r) == 4 for r in mau)} "
        f"dòng cột 4)")
    for i in range(0, len(mau), 4):
        if not giong_het(dm_goc.TextMelBatchCollate(ts["n_spks"])(it_goc[i:i + 4]),
                         TextMelBatchCollate(ts["n_spks"])(it_moi[i:i + 4])):
            dat(False, f"batch {i // 4} y hệt")
    dat(True, "batch y hệt (5 batch 4 mẫu)")
    ds_bat = TextMelDataset(fl, **ts, so_khung_audio_mau=SO_KHUNG, nhan_2b=NHAN)
    ds_bat.nhan_2b = {}                                         # như dòng PhoAudiobook: không có nhãn
    ba = [r for r in mau if len(r) == 3]
    dat(all(giong_het(ds_goc.get_datapoint(r), ds_bat.get_datapoint(r)) for r in ba),
        f"bật khóa mới, dòng không cột 4 và không nhãn: {len(ba)} mẫu y hệt")

    # ---- 2. audio mẫu ngoài ----
    print("2. Audio mẫu ngoài")
    with open("data/doan_ngan/metadata.tsv", encoding="utf-8", newline="") as fh:
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    loi, ngan = [], 0
    for r in bon_cot:
        uid = Path(r[0]).stem
        m = meta.get(uid)
        nguon, vung = r[3].rsplit("#", 1)
        a0, b0 = (int(v) for v in vung.split("-"))
        if m is None or m["audio_mau"] != r[3] or not Path(nguon).is_file():
            loi.append(uid)
            continue
        ngan += (b0 - a0) // 256 < SO_KHUNG
        if not (b0 <= int(m["mau_dau"]) or a0 >= int(m["mau_cuoi"])):
            loi.append(uid)
    dat(not loi, f"{len(bon_cot)} đoạn: cột 4 khớp metadata, wav gốc có, vùng không chồng lên đoạn (lỗi: {loi[:3]})")
    dat(ngan == 0, f"mọi vùng đủ {SO_KHUNG} khung ({ngan} vùng ngắn)")
    ds_ng = TextMelDataset(fl, **ts, so_khung_audio_mau=SO_KHUNG)
    goc_rr = random.randrange
    try:
        for r in rai(bon_cot, 40):
            a0, b0 = (int(v) for v in r[3].rsplit("#", 1)[1].split("-"))
            for chon in ("dau", "cuoi", "ngau_nhien"):
                ghi = {}

                def rr(n, chon=chon, ghi=ghi):
                    ghi["n"] = n
                    ghi["k"] = 0 if chon == "dau" else n - 1 if chon == "cuoi" else goc_rr(n)
                    return ghi["k"]
                random.randrange = rr
                mel = ds_ng.get_audio_mau_ngoai(r[3])
                s = a0 + ghi["k"] * 256
                if mel is None or tuple(mel.shape) != (80, SO_KHUNG) or not torch.isfinite(mel).all() \
                        or not (a0 <= s and s + SO_KHUNG * 256 <= b0):
                    dat(False, f"đoạn cắt {r[0]} ({chon})")
    finally:
        random.randrange = goc_rr
    dat(True, "40 đoạn x (vị trí đầu, cuối, ngẫu nhiên): [80, 259], hữu hạn, nằm trong vùng")
    it = ds_ng.get_datapoint(bon_cot[0])
    dat("audio_mau_ngoai" in it and "nhan" not in it, "get_datapoint thêm audio_mau_ngoai khi có cột 4")

    # ---- 3. nhãn 2b ----
    print("3. Nhãn 2b")
    nhan = doc_nhan_2b(NHAN)
    ipa_cua = {r[0]: r[2] for r in du_an + val}
    thieu = [w for w in nhan if w not in ipa_cua]
    dat(not thieu, f"{len(nhan)} dòng nhan.tsv đều có trong du_an.txt / val.txt (thiếu {len(thieu)})")
    dat(all(w in nhan for w in ipa_cua), f"mọi dòng của du_an.txt / val.txt ({len(ipa_cua)} wav) đều có nhãn")
    sai_vung = sai_kh = 0
    tong = co_tong = 0
    for w, gt in nhan.items():
        ipa = ipa_cua[w]
        vung = vung_am(ipa)
        if vung != [(p0, p1) for _a, _b, p0, p1 in tu_ipa(ipa)] or len(vung) != gt.shape[1]:
            sai_vung += 1
            continue
        so = len(ds_moi.get_text(ipa)[0])
        n, co, tu = nhan_ky_hieu(ipa, gt, so)
        ok = so == 2 * len(ipa) + 1
        mong = torch.full((so,), -1, dtype=torch.long)
        for k, (p0, p1) in enumerate(vung):
            if p1 > p0:
                mong[2 * p0 + 1: 2 * p1] = k
                ok &= bool(co[2 * p0 + 1] == (0.0 if math.isnan(float(gt[0, k])) else 1.0))
                if co[2 * p0 + 1] == 1:
                    ok &= bool(torch.allclose(n[:, 2 * p0 + 1], torch.from_numpy(gt[:, k])))
        ok &= torch.equal(tu, mong) and bool(((co == 1) <= (tu >= 0)).all()) and bool((n[:, co == 0] == 0).all())
        ok &= all(tu[2 * p + 1].item() == -1 for p, ch in enumerate(ipa) if ch == " ")
        sai_kh += not ok
        tong += int((tu >= 0).sum())
        co_tong += int(co.sum())
    dat(sai_vung == 0, f"vung_am trùng tu_ipa, số từ = so_tu ở {len(nhan)} dòng")
    dat(sai_kh == 0, f"nhãn theo ký hiệu đúng ở mọi dòng ({co_tong / max(tong, 1):.1%} ký hiệu trong từ có nhãn)")
    ds_2b = TextMelDataset(fl, **ts, so_khung_audio_mau=SO_KHUNG, nhan_2b=NHAN)
    it = ds_2b.get_datapoint(bon_cot[0])
    dat(all(k in it for k in ("nhan", "co_nhan", "tu", "audio_mau_ngoai")), "get_datapoint thêm nhãn khi có trong nhan.tsv")

    # ---- 4. InitWeights ----
    print("4. InitWeights")
    sd_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]

    def tao(nhan_2b):
        torch.manual_seed(0)
        m = MatchaTTS(**{**hp, "nhan_2b": nhan_2b})
        InitWeights(ckpt, hang_id=HANG_ID).on_fit_start(types.SimpleNamespace(ckpt_path=None), m)
        return m.eval()

    v2, b2 = tao(None), tao({"bat": True})
    for ten, m in (("v2", v2), ("2b", b2)):
        sd = m.state_dict()
        thua = sorted(set(sd) - set(sd_ckpt))
        dat(thua == ([] if m is v2 else ["encoder.nhan_2b_proj.bias", "encoder.nhan_2b_proj.weight"]),
            f"{ten}: khóa thừa so với v1 {thua}")
        dat(set(sd_ckpt) <= set(sd), f"{ten}: có đủ khóa của v1")
        khac = [k for k in sd_ckpt if k != "spk_emb.weight" and not torch.equal(sd[k], sd_ckpt[k])]
        dat(not khac, f"{ten}: mọi tensor ngoài spk_emb y hệt v1 ({khac[:3]})")
        e, e0 = sd["spk_emb.weight"], sd_ckpt["spk_emb.weight"]
        hang = [i for i in range(e.shape[0]) if not torch.equal(e[i], e0[i])]
        dat(hang == [7, 8] and torch.equal(e[7], e0[1]) and torch.equal(e[8], e0[2]), f"{ten}: chỉ hàng {hang} đổi, 7 = 1, 8 = 2")
    dat(float(b2.encoder.nhan_2b_proj.weight.abs().max()) == 0 and float(b2.encoder.nhan_2b_proj.bias.abs().max()) == 0,
        "2b: lớp chiếu nhãn bằng 0")

    # ---- 5. sinh ----
    print("5. Sinh: 2b mới khởi tạo = v2")
    r7 = next(r for r in val if r[1] == "7")
    x = ds_moi.get_text(r7[2])[0].long()[None]
    xl = torch.tensor([x.shape[1]])
    am = ds_moi.get_mel(r7[0])[:, :SO_KHUNG]
    spk = torch.tensor([7])
    ra = {}
    for ten, m, kw in (("v2", v2, {}), ("2b", b2, {}),
                       ("2b có nhãn", b2, {"nhan": torch.randn(1, 3, x.shape[1]), "co_nhan": torch.ones(1, x.shape[1])})):
        torch.manual_seed(11)
        ra[ten] = m.synthesise(x, xl, 4, temperature=0.3, spks=spk, audio_mau=am, **kw)["mel"]
    dat(torch.equal(ra["v2"], ra["2b"]) and torch.equal(ra["v2"], ra["2b có nhãn"]),
        f"mel y hệt v2 cùng seed, có nhãn hay không ({tuple(ra['v2'].shape)})")

    # ---- 6. train: loss ----
    print("6. Train: loss")
    lo = [r for r in mau if len(r) == 3][:2] + [r for r in mau if len(r) == 4][:2]
    batch = TextMelBatchCollate(ts["n_spks"])([ds_2b.get_datapoint(r) for r in lo])
    dat(all(k in batch for k in KHOA_MOI) and batch["co_ngoai"].tolist() == [False, False, True, True],
        "batch 2 clip + 2 đoạn có đủ khóa mới, co_ngoai đúng")
    v2.train()
    b2.train()

    def loss(m, b, seed=5):
        torch.manual_seed(seed)
        out = m.get_losses(b)
        return {k: v.detach().clone() for k, v in out.items()}, {k: v.clone() for k, v in m.audio_mau_lan_cuoi.items()}

    l_v2, g_v2 = loss(v2, bo_khoa(batch, ("nhan", "co_nhan", "tu")))
    l_b2, g_b2 = loss(b2, batch)
    dat(giong_het(l_v2, l_b2) and giong_het(g_v2, g_b2), f"2b mới khởi tạo: loss và quyết định bỏ y hệt v2 cùng seed "
        f"({ {k: round(float(v), 4) for k, v in l_v2.items()} })")
    b_tat = dict(bo_khoa(batch, ("nhan", "co_nhan", "tu")), co_ngoai=torch.zeros(4, dtype=torch.bool))
    l_tat, g_tat = loss(v2, b_tat)
    l_khong, g_khong = loss(v2, bo_khoa(batch, KHOA_MOI))
    dat(giong_het(l_tat, l_khong) and all(giong_het(g_tat[k], g_khong[k]) for k in g_khong),
        "co_ngoai toàn 0: y hệt không truyền audio mẫu ngoài")
    bat_duoc = {}
    h = v2.encoder.register_forward_pre_hook(lambda mod, args, kw: bat_duoc.update(am=args[3].detach().clone()),
                                             with_kwargs=True)
    try:
        _, g = loss(v2, bo_khoa(batch, ("nhan", "co_nhan", "tu")))
    finally:
        h.remove()
    ok = torch.equal(bat_duoc["am"][2:], batch["audio_mau_ngoai"][2:]) and g["ngoai"].tolist() == [False, False, True, True]
    ok &= all(int(g["loss_mask"][i].sum()) == int(batch["y_lengths"][i]) for i in (2, 3))
    ok &= bool(g["du_dai"][2:].all())
    dat(ok, "co_ngoai = 1: encoder nhận đúng đoạn ngoài, không che loss, coi là đủ dài")
    i_dai = max(range(2), key=lambda i: int(batch["y_lengths"][i]))
    if bool(g["du_dai"][i_dai]) and bool(g["dung_audio_mau"][i_dai]):
        dat(int(g["loss_mask"][i_dai].sum()) == int(batch["y_lengths"][i_dai]) - SO_KHUNG,
            "clip thường vẫn cắt audio mẫu trong câu và che đúng so_khung khung")

    # ---- 7. nhãn không vào bộ độ dài; bỏ ngẫu nhiên ----
    print("7. Nhãn không vào bộ độ dài; bỏ ngẫu nhiên")
    b3 = tao({"bat": True})              # bản riêng (deepcopy không chép được mô hình đã chạy forward có gradient)
    with torch.no_grad():
        b3.encoder.nhan_2b_proj.weight.normal_(0, 0.1)
        b3.encoder.nhan_2b_proj.bias.normal_(0, 0.1)
        e7 = b3.spk_emb(spk)
        am3 = am[None]
        mu0, w0, *_ = b3.encoder(x, xl, e7, am3)
        mu1, w1, *_ = b3.encoder(x, xl, e7, am3, nhan_2b=b3.dau_vao_2b(torch.randn(1, 3, x.shape[1]),
                                                                        torch.ones(1, x.shape[1])))
    dat(torch.equal(w0, w1) and not torch.equal(mu0, mu1), "lớp chiếu khác 0: đổi nhãn làm mu đổi, đầu vào bộ độ dài y hệt")
    b3.train()
    b3.zero_grad()
    dur_loss = b3(x=batch["x"], x_lengths=batch["x_lengths"], y=batch["y"], y_lengths=batch["y_lengths"],
                  spks=batch["spks"], **{k: batch[k] for k in KHOA_MOI})[0]
    dur_loss.backward()
    gw = b3.encoder.nhan_2b_proj.weight.grad
    dat(gw is None or float(gw.abs().max()) == 0, "gradient của loss độ dài tới lớp chiếu 2b bằng 0")
    giu = co_nhan_ = 0.0
    tu_b = batch["tu"]
    sai_tu = 0
    with torch.no_grad():
        for _ in range(300):
            co = b2.dau_vao_2b(batch["nhan"], batch["co_nhan"], tu_b)[:, 3]
            giu += float(co.sum())
            co_nhan_ += float(batch["co_nhan"].sum())
            for i in range(tu_b.shape[0]):
                for k in tu_b[i].unique().tolist():
                    if k >= 0:
                        v = co[i][(tu_b[i] == k) & (batch["co_nhan"][i] == 1)]
                        sai_tu += v.numel() > 0 and not bool((v == v[0]).all())
    dat(abs(giu / co_nhan_ - 0.4) < 0.03 and sai_tu == 0,
        f"bỏ ngẫu nhiên giữ {giu / co_nhan_:.3f} ký hiệu có nhãn (kỳ vọng 0,4), cả từ cùng quyết định")
    b2.eval()
    with torch.no_grad():
        dat(torch.equal(b2.dau_vao_2b(batch["nhan"], batch["co_nhan"], tu_b)[:, 3], batch["co_nhan"]),
            "eval: không bỏ gì")

    # ---- 8. vài bước train ----
    if a.bo_train:
        print("8. (bỏ qua: --bo-train)")
    else:
        print("8. Vài bước train trên CPU (batch 4, 2 bước mỗi mô hình)")
        fl_tr = ghi_filelist(rai(ba_cot, 4) + rai(bon_cot, 4), tmp, "train.txt")
        for ten, m, nhan_2b in (("v2", v2, None), ("2b", b2, NHAN)):
            dm = TextMelDataModule(name="thu", train_filelist_path=fl_tr, valid_filelist_path=fl_tr, batch_size=4,
                                   num_workers=0, pin_memory=False, cleaners=["ipa_passthrough"], add_blank=True,
                                   n_spks=ts["n_spks"], n_fft=1024, n_feats=80, sample_rate=22050, hop_length=256,
                                   win_length=1024, f_min=0, f_max=8000, data_statistics=tk, seed=1234,
                                   load_durations=False, so_khung_audio_mau=SO_KHUNG, nhan_2b=nhan_2b)
            dm.setup()
            m.train()
            opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-4)
            for buoc, b in enumerate(dm.train_dataloader()):
                t1 = time.time()
                opt.zero_grad()
                out = m.get_losses(b)
                tong_loss = sum(out.values())
                tong_loss.backward()
                opt.step()
                co_khoa = sorted(k for k in KHOA_MOI if k in b)
                dat(bool(torch.isfinite(tong_loss)), f"{ten} bước {buoc + 1}: loss {float(tong_loss):.4f} "
                    f"({ {k: round(float(v), 3) for k, v in out.items()} }), khóa mới {co_khoa}, {time.time() - t1:.0f}s")
                if ten == "2b" and buoc == 0:
                    dat(float(m.encoder.nhan_2b_proj.weight.abs().max()) > 0, "2b: lớp chiếu nhãn khác 0 sau bước đầu")
                if buoc == 1:
                    break

    # ---- 9. config ----
    print("9. Config Hydra")
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(GOC_DEMO / "configs"), version_base="1.3"):
        ct = compose(config_name="train.yaml", overrides=["experiment=ct_abc"])
        for exp in ("p3_v2", "p3_2b"):
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp}"])
            la_2b = exp == "p3_2b"
            d = cfg.data
            ok = (d.train_filelist_path == "data/p3/filelists/train.txt"
                  and d.valid_filelist_path == "data/p3/filelists/val.txt" and d.so_khung_audio_mau == SO_KHUNG
                  and d.get("nhan_2b") == (NHAN if la_2b else None) and d.n_spks == 1024)
            dat(ok, f"{exp}: data (filelist, so_khung_audio_mau {d.so_khung_audio_mau}, nhan_2b {d.get('nhan_2b')})")
            iw = cfg.callbacks.init_weights
            dat(iw.ckpt_path == V1_MOI and OmegaConf.to_container(iw.hang_id) == HANG_ID
                and cfg.callbacks.model_checkpoint.filename == f"{exp}_{{step:06d}}" and cfg.run_name == exp,
                f"{exp}: init_weights {iw.ckpt_path} hang_id {OmegaConf.to_container(iw.hang_id)}, run_name, checkpoint")
            dat(bool(cfg.model.nhan_2b.bat) == la_2b, f"{exp}: model.nhan_2b.bat = {cfg.model.nhan_2b.bat}")
            m_ct = OmegaConf.to_container(ct.model, resolve=True)
            m_ex = OmegaConf.to_container(cfg.model, resolve=True)
            m_ex.pop("nhan_2b")
            m_ct.pop("nhan_2b")
            khoa_tr = ("max_steps", "max_epochs", "val_check_interval", "check_val_every_n_epoch", "precision",
                       "gradient_clip_val", "accumulate_grad_batches")
            khac = [k for k in khoa_tr if ct.trainer.get(k) != cfg.trainer.get(k)]
            dat(m_ct == m_ex and ct.seed == cfg.seed and cfg.trainer.max_steps == 20000 and not khac
                and ct.data.batch_size == d.batch_size and ct.data.num_workers == d.num_workers,
                f"{exp}: model (trừ nhan_2b), trainer ({', '.join(khoa_tr)}), seed, batch_size như ct_abc (khác: {khac})")
            dm = instantiate(cfg.data)
            mdl = instantiate(cfg.model)
            cb = instantiate(iw)
            dat(dm.hparams.so_khung_audio_mau == SO_KHUNG and hasattr(mdl.encoder, "nhan_2b_proj") == la_2b
                and cb.hang_id == HANG_ID, f"{exp}: instantiate datamodule, model, InitWeights")
        os.environ["V1_CKPT"] = "/root/nen/ct_abc_step=019999.ckpt"
        try:
            iw_cu = compose(config_name="train.yaml", overrides=["experiment=p3_2b"]).callbacks.init_weights.ckpt_path
        finally:
            del os.environ["V1_CKPT"]
        dat(iw_cu == "/root/nen/ct_abc_step=019999.ckpt", f"p3_2b: biến V1_CKPT chọn được v1 cũ ({iw_cu})")
        U = lambda n: OmegaConf.to_container(n, resolve=False)                       # noqa: E731
        for exp, (goc_exp, run, ten_ck, khoi_tao, buoc) in CHUOI_MOI.items():
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp}"])
            g = compose(config_name="train.yaml", overrides=[f"experiment={goc_exp}"])
            iw = cfg.callbacks.get("init_weights")
            tr_khac = sorted(k for k in set(U(g.trainer)) | set(U(cfg.trainer)) if U(g.trainer).get(k) != U(cfg.trainer).get(k))
            ok = (cfg.run_name == run and cfg.callbacks.model_checkpoint.filename == ten_ck
                  and cfg.trainer.max_steps == buoc and (iw.ckpt_path if iw is not None else None) == khoi_tao
                  and OmegaConf.to_container(cfg.model, resolve=True) == OmegaConf.to_container(g.model, resolve=True)
                  and U(cfg.data) == U(g.data) and cfg.seed == g.seed and tr_khac in ([], ["max_steps"]))
            if exp == "pho_nen_tiep":
                ok = ok and str(cfg.ckpt_path).replace("\\", "/").endswith("/nen/pho_nen_step=199999.ckpt")
            dat(ok, f"{exp}: như {goc_exp} (model, data, seed, trainer trừ max_steps {buoc}); run_name, checkpoint, "
                    f"khởi tạo {khoi_tao or cfg.ckpt_path}")

    # ---- 10. đo lúc sinh = nhãn train ----
    print("10. Đo lúc sinh (hai_luot.do_luot) = nhãn train (nhan_2b.py): audio thật, độ dài MAS")
    import numpy as np
    import soundfile as sf

    from tools_vi import hai_luot
    from tools_vi.gta_mel import mel_that

    tk = hai_luot.ThongKe2b("data/p3/nhan_2b/thong_tin.json")
    with open(a.mas, encoding="utf-8", newline="") as fh:
        mas = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    with open(NHAN, encoding="utf-8", newline="") as fh:
        hang = [r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
                if r["wav"].startswith("data/da_giong_v2b/") and r["id"] in mas]
    sai, id_da = [], set()
    for r in rai(hang, 20):
        id_da.add(int(r["spk"]))
        m, t = mas[r["id"]], tk.cua(int(r["spk"]))
        mel, _ = mel_that(r["wav"], "cpu")
        x, _sr = sf.read(r["wav"], dtype="float64")
        do, spans = hai_luot.do_luot(mel, x, [int(v) for v in m["do_dai"].split()], m["ipa"], t["san_tran_hz"],
                                     t["muc_giong_nua_cung"])
        ok = spans == [tuple(int(v) for v in s.split("-")) for s in m["am_tiet"].split()]
        for q in ("muc", "dai", "nang_luong"):
            ky_vong = np.array([float(v) for v in r[q].split()])
            ok &= bool(np.array_equal(np.isnan(ky_vong), np.isnan(do[q])))
            # nhan.tsv làm tròn hai lần (tho.tsv 3 chữ số, nhãn 2 chữ số): cho lệch một đơn vị chữ số cuối
            ok &= bool(np.allclose(np.round(do[q][~np.isnan(do[q])], 2), ky_vong[~np.isnan(ky_vong)], atol=0.0101))
        if not ok:
            sai.append(r["id"])
    dat(not sai, f"20 clip rải đều (ID {sorted(id_da)}): ranh giới, mức, dải, năng lượng, ô trống trùng nhan.tsv "
        f"(lệch: {sai[:3]})")

    # ---- 11. sinh hai lượt ----
    print("11. Sinh hai lượt (2b mới khởi tạo, CPU)")
    b2.eval()
    r_the = next(r for r in val if Path(r[0]).stem in THE_CAU)
    uid = Path(r_the[0]).stem
    the = THE_CAU[uid]
    voc = lambda mel: np.zeros(int(mel.shape[-1]) * 256, dtype=np.float32) + 1e-4 * np.sin(  # noqa: E731
        np.arange(int(mel.shape[-1]) * 256) * 2 * np.pi * 150 / 22050).astype(np.float32)
    kq = hai_luot.sinh_hai_luot(b2, r_the[2], int(r_the[1]), the, voc, tk.cua(int(r_the[1])), n_timesteps=2,
                                temperature=0.3, length_scale=1.0, audio_mau=am[None], cach_do_dai="tb", seed=7)
    k = the[0]["a"]
    y = kq["yeu_cau"][0]
    tu = kq["ipa"].split(" ")
    d1, d2 = kq["luot_1"]["do_dai"][0], kq["luot_2"]["do_dai"][0]
    sp = tu_ipa(kq["ipa"])
    t0_, t1_ = 2 * sp[k][2] + 1, 2 * sp[k][3] - 1
    ngoai = torch.ones_like(d1, dtype=torch.bool)
    ngoai[t0_:t1_ + 1] = False
    lech_ngoai = int((d1[ngoai] - d2[ngoai]).abs().max())
    ty = float(d2[t0_:t1_ + 1].sum()) / max(float(d1[t0_:t1_ + 1].sum()), 1.0)
    dat(kq["ipa"] == r_the[2] and len(kq["yeu_cau"]) == 1 and y["tu"] == k and lech_ngoai <= 1
        and abs(ty - y["he_so_do_dai"]) < 0.15,
        f"{uid}: từ {k} ({tu[k]}, {y['thanh']}) dài x{ty:.2f} (yêu cầu x{y['he_so_do_dai']:.2f}), ký hiệu khác lệch <= "
        f"{lech_ngoai} khung (làm tròn tích lũy)")
    th = tk.cua(int(r_the[1]))
    dl, ch = th["delta_nhan"][y["thanh"]], th["chan"][y["thanh"]]
    dat(abs(y["yc_muc"] - hai_luot.chan(dl["muc"], ch["muc"])) < 1e-9 and y["he_so_do_dai"] > 1,
        f"Δ yêu cầu lấy đúng thống kê ID {r_the[1]}, thanh {y['thanh']}: mức {y['yc_muc']:+.2f}, dải {y['yc_dai']:+.2f}, "
        f"năng lượng {y['yc_nang_luong']:+.2f}")
    v, do1 = kq["gia_tri"], kq["do_1"]
    khac = [j for j in range(len(tu)) if j != k and not np.array_equal(np.isnan(v[:, j]), np.isnan(do1["muc"][[j] * 3]))]
    ok = not khac and all(np.allclose(v[:, j], [do1["muc"][j], do1["dai"][j], do1["nang_luong"][j]], equal_nan=True)
                          for j in range(len(tu)) if j != k)
    if y["co_l1"]:
        ok &= bool(np.allclose(v[:, k], [do1["muc"][k] + y["yc_muc"], max(do1["dai"][k] + y["yc_dai"], 0.0),
                                         do1["nang_luong"][k] + y["yc_nang_luong"]]))
    dat(ok, "điều kiện lượt 2: từ khác giữ đúng số đo lượt 1 (ô trống giữ trống), từ được nhấn = số đo + Δ")
    print(f"\n[XONG] mọi mục đạt ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

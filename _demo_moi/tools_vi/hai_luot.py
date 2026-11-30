# -*- coding: utf-8 -*-
"""
2b khi sinh (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): sinh hai lượt, không cần bộ dự đoán cao độ.

  Lượt 1: không điều kiện 2b (chính là đầu ra khi không có thẻ), chỉ áp thẻ nhịp của 2a ([ngắt], [chậm], [nhanh]).
  Đo:     mức, dải, năng lượng từng âm tiết trên đầu ra lượt 1, ĐÚNG như nhãn train (tools_vi/nhan_2b.py): ranh giới âm tiết
          theo số khung từng ký hiệu (khung_am_tiet) bỏ khung lặng hai đầu (cat_lang); F0 Praat trên audio của vocoder với
          sàn, trần của ID; năng lượng từ mel; mức trừ mức giọng của ID; năng lượng so với trung bình câu.
  Lượt 2: cùng seed, cùng độ dài (trừ từ được nhấn kéo dài theo tỉ lệ của dữ liệu), mọi âm tiết đo được giữ số đo làm điều
          kiện; từ có thẻ cộng thêm Δ:
            [nhấn]      mức, dải, năng lượng + Δ của ID và thanh (thong_tin.json của nhan_2b.py: delta_nhan), độ dài x tỉ lệ;
            [cao x]     mức + x nửa cung (mặc định 2); [thấp x] mức − x.
          Mọi Δ bị chặn ở p95 độ lệch của ID và thanh trong dữ liệu (chan). Từ không đo được ở lượt 1 (không nhãn) không có
          điều kiện mức, dải, năng lượng; [nhấn] vẫn kéo dài. Từ có nhiều ký hiệu thanh (từ nước ngoài) không nhận Δ.

Dùng chung cho tools_vi/synth_checkpoints.py (--hai-luot, đo khớp điều khiển trên máy thuê) và app. Thẻ theo chỉ số từ IPA
như synth_checkpoints.ap_the: {"loai": "nhan" | "cao" | "thap", "a": a, "b": b [, "nua_cung": x]}.
"""
import json
import math
from pathlib import Path

import numpy as np

from tools_vi import nhan_2b

THE_2B = ("nhan", "cao", "thap")
THE_NHIP = ("cham", "nhanh", "ngat")       # thẻ 2a chỉ đổi độ dài: giữ nguyên ở cả hai lượt
CAO_MAC_DINH = 2.0                        # nửa cung của [cao], [thấp] không ghi số
COT_DO = ["id", "spk", "tu", "am_tiet", "thanh", "loai", "co_l1", "he_so_do_dai", "yc_muc", "yc_dai", "yc_nang_luong",
          "l1_muc", "l1_dai", "l1_nang_luong", "l2_muc", "l2_dai", "l2_nang_luong", "co_l2"]


class ThongKe2b:
    """Thống kê theo ID của nhan_2b.py (thong_tin.json, khóa theo_id): sàn/trần F0, mức giọng, Δ và mức chặn theo thanh."""

    def __init__(self, path):
        self.path = Path(path)
        d = json.loads(self.path.read_text(encoding="utf-8"))
        if d.get("tao_boi") != nhan_2b.TAO_BOI or "theo_id" not in d:
            raise ValueError(f"{path}: không phải thong_tin.json của {nhan_2b.TAO_BOI}")
        self.theo_id = {int(k): v for k, v in d["theo_id"].items()}
        self.md5_nhan = d.get("md5_nhan")

    def cua(self, spk: int) -> dict:
        if spk not in self.theo_id:
            raise ValueError(f"ID {spk} không có thống kê 2b ({self.path}; có {sorted(self.theo_id)}): thẻ 2b chỉ cho giọng "
                             f"đã gắn nhãn")
        return self.theo_id[spk]


def chan(x: float, c: float) -> float:
    return math.copysign(min(abs(x), c), x)


def do_luot(mel, wav: np.ndarray, do_dai, ipa: str, san_tran, muc_giong: float) -> tuple[dict, list]:
    """Nhãn từng từ IPA của một lượt sinh, như nhan_2b.nhan_cau: {muc, dai, nang_luong (NaN = không nhãn), khung, co}.
    mel: mel log đã denormalize [1, 80, T] hoặc [80, T]; wav: audio của vocoder (nhan_2b.SR); do_dai: số khung nguyên từng
    ký hiệu [T_x]; ipa: đúng chuỗi IPA đã sinh (sau ap_the). Trả thêm ranh giới âm tiết (khung mel, đã bỏ lặng)."""
    from tools_vi.can_chinh_mas import cat_lang, khung_am_tiet, khung_lang

    m = mel[0] if mel.dim() == 3 else mel
    dd = do_dai.tolist() if hasattr(do_dai, "tolist") else list(do_dai)
    spans = cat_lang(khung_am_tiet(ipa, dd), khung_lang(m))
    t, st = nhan_2b.f0_praat(np.asarray(wav, dtype=np.float64), nhan_2b.SR, *san_tran)
    return nhan_2b.nhan_cau(nhan_2b.do_am_tiet(t, st, nhan_2b.db_khung(m), spans), muc_giong), spans


def muc_tieu(do: dict, tu: list[str], the_2b: list[dict], tk: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Điều kiện lượt 2 theo từ: (gia_tri [3, số từ] = mức, dải, năng lượng, NaN = không điều kiện; he_so [số từ] độ dài;
    yeu_cau: một dòng mỗi từ có thẻ). do: nhãn lượt 1 (do_luot); tu: các từ IPA; tk: thống kê của ID (ThongKe2b.cua)."""
    n = len(tu)
    v = np.stack([do["muc"], do["dai"], do["nang_luong"]]).astype(np.float64)
    if v.shape[1] != n:
        raise ValueError(f"{v.shape[1]} số đo nhưng {n} từ")
    he_so = np.ones(n)
    yeu_cau = []
    for t in the_2b:
        loai, a, b = t["loai"], int(t["a"]), int(t["b"])
        if loai not in THE_2B:
            raise ValueError(f"thẻ {loai!r} không phải thẻ 2b {THE_2B}")
        if not 0 <= a <= b < n:
            raise ValueError(f"thẻ {loai} từ {a}..{b}: ngoài câu ({n} từ)")
        for k in range(a, b + 1):
            th = nhan_2b.thanh_ipa(tu[k])
            d, hs = np.zeros(3), 1.0
            if th != "khac":
                dl, ch = tk["delta_nhan"][th], tk["chan"][th]
                if loai == "nhan":
                    d = np.array([chan(dl["muc"], ch["muc"]), chan(dl["dai"], ch["dai"]),
                                  chan(dl["nang_luong"], ch["nang_luong"])])
                    hs = math.exp(chan(dl["do_dai"], ch["do_dai"]))
                else:
                    x = float(t.get("nua_cung") or CAO_MAC_DINH)
                    d = np.array([chan(x if loai == "cao" else -x, ch["muc"]), 0.0, 0.0])
            co_l1 = bool(not math.isnan(v[0, k]))
            if co_l1:
                v[:, k] += d
                v[1, k] = max(v[1, k], 0.0)               # dải không âm
            he_so[k] *= hs
            yeu_cau.append({"tu": k, "loai": loai, "thanh": th, "co_l1": int(co_l1), "he_so_do_dai": hs,
                            "yc_muc": d[0], "yc_dai": d[1], "yc_nang_luong": d[2]})
    return v, he_so, yeu_cau


def nhan_ky_hieu_2b(ipa: str, gia_tri: np.ndarray, device):
    """Điều kiện theo từ -> theo ký hiệu đã intersperse (như datamodule lúc train): (nhan [1, 3, T], co_nhan [1, T])."""
    from matcha.data.text_mel_datamodule import nhan_ky_hieu

    nhan, co, _tu = nhan_ky_hieu(ipa, gia_tri.astype(np.float32), 2 * len(ipa) + 1)
    return nhan[None].to(device), co[None].to(device)


def sinh_hai_luot(model, ipa: str, spk: int, the: list[dict], vocoder, tk: dict, *, n_timesteps, temperature,
                  length_scale, audio_mau=None, seed=None, cach_do_dai="mau", so_mau=None, ngat_mac_dinh=None,
                  dur_so_buoc=None, dur_temperature=None) -> dict:
    """Hai lượt cho một câu IPA có thẻ. vocoder: mel [1, 80, T] -> np.float32 (cùng vocoder với đầu ra). Trả {luot_1,
    luot_2 (như synth_checkpoints.sinh_ipa), wav_1, wav_2, do_1, do_2 (do_luot), gia_tri (điều kiện lượt 2 theo từ),
    yeu_cau, ipa}. Câu không có thẻ 2b: lượt 2 = lượt 1 (không sinh lại)."""
    from tools_vi import synth_checkpoints as sc

    if not getattr(getattr(model, "nhan_2b_cfg", None), "bat", False):
        raise ValueError("sinh hai lượt cần checkpoint có điều kiện 2b (model.nhan_2b.bat)")
    the = list(the or [])
    la = [t["loai"] for t in the if t["loai"] not in THE_2B + THE_NHIP]
    if la:
        raise ValueError(f"thẻ không biết {la}")
    the_nhip = [t for t in the if t["loai"] in THE_NHIP]
    the_2b = [t for t in the if t["loai"] in THE_2B]
    kw = dict(audio_mau=audio_mau, cach_do_dai=cach_do_dai, seed=seed, dur_so_buoc=dur_so_buoc,
              dur_temperature=dur_temperature)
    if so_mau is not None:
        kw["so_mau"] = so_mau
    if ngat_mac_dinh is not None:
        kw["ngat_mac_dinh"] = ngat_mac_dinh
    o1 = sc.sinh_ipa(model, ipa, spk, n_timesteps, temperature, length_scale, the=the_nhip or None, **kw)
    w1 = vocoder(o1["mel"])
    san_tran, muc_giong = tk["san_tran_hz"], tk["muc_giong_nua_cung"]
    do1, _ = do_luot(o1["mel"], w1, o1["do_dai"][0], o1["ipa"], san_tran, muc_giong)
    if not the_2b:
        return {"luot_1": o1, "luot_2": o1, "wav_1": w1, "wav_2": w1, "do_1": do1, "do_2": do1, "gia_tri": None,
                "yeu_cau": [], "ipa": o1["ipa"]}
    v, he_so, yc = muc_tieu(do1, o1["ipa"].split(" "), the_2b, tk)
    the_l2 = the_nhip + [{"loai": "nhan", "a": k, "b": k, "he_so": float(he_so[k]), "db": 0.0}
                         for k in np.flatnonzero(he_so != 1.0).tolist()]
    device = next(model.parameters()).device
    nhan_t = nhan_ky_hieu_2b(o1["ipa"], v, device)
    o2 = sc.sinh_ipa(model, ipa, spk, n_timesteps, temperature, length_scale, the=the_l2 or None, nhan_2b=nhan_t, **kw)
    if o2["ipa"] != o1["ipa"]:
        raise AssertionError("IPA hai lượt khác nhau")
    w2 = vocoder(o2["mel"])
    do2, _ = do_luot(o2["mel"], w2, o2["do_dai"][0], o2["ipa"], san_tran, muc_giong)
    return {"luot_1": o1, "luot_2": o2, "wav_1": w1, "wav_2": w2, "do_1": do1, "do_2": do2, "gia_tri": v, "yeu_cau": yc,
            "ipa": o1["ipa"]}


def dong_do(uid: str, spk: int, kq: dict) -> list[dict]:
    """Dòng cho hai_luot.tsv: mỗi từ có thẻ một dòng (yêu cầu, số đo lượt 1, lượt 2)."""
    tu = kq["ipa"].split(" ")
    out = []
    for y in kq["yeu_cau"]:
        k = y["tu"]
        r = {"id": uid, "spk": spk, "am_tiet": tu[k], **y, "co_l2": int(bool(kq["do_2"]["co"][k]))}
        for luot in ("1", "2"):
            for q in ("muc", "dai", "nang_luong"):
                r[f"l{luot}_{q}"] = float(kq[f"do_{luot}"][q][k])
        out.append(r)
    return out


def ghi_dong(path: Path, dong: list[dict]) -> None:
    moi = not path.exists()
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if moi:
            fh.write("\t".join(COT_DO) + "\n")
        for r in dong:
            fh.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in COT_DO) + "\n")

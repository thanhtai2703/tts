#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiểm thử dung_clean12.py trên dữ liệu giả (CPU, không mạng, không nạp mô hình). Chạy từ gốc dự án:

  python -I matcha_prep/kiem_thu_clean12.py
"""
import csv
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dung_clean12 as dc  # noqa: E402

AM = ["ba", "bé", "cá", "dê", "đi", "gà", "hè", "kê", "lá", "mẹ", "nụ", "ổi", "phở", "quê", "rổ", "sữa", "tôm", "vở",
      "xe", "yêu", "khế", "nhà", "ngõ", "trăng", "thơ", "chè", "giỏ", "lúa", "mưa", "nắng"]


def cau(rng, n=14):
    return " ".join(rng.choice(AM) for _ in range(n)) + "."


class VanBan(unittest.TestCase):
    def test_chen_dau(self):
        t = "hôm nay trời mưa nên tôi ở nhà."
        out, ph, ch = dc.chen_dau(t, [0, 0, 0, 0.35, 0, 0, 0], 0.2, 0.6)
        self.assertEqual((out, ph, ch), ("hôm nay trời mưa, nên tôi ở nhà.", 1, 0))
        out, ph, ch = dc.chen_dau(t, [0, 0, 0, 0.9, 0, 0.25, 0], 0.2, 0.6)
        self.assertEqual((out, ph, ch), ("hôm nay trời mưa. nên tôi, ở nhà.", 1, 1))
        # dấu có sẵn giữ nguyên, không thêm chồng
        out, _, _ = dc.chen_dau("một, hai ba.", [0.5, 0.5], 0.2, 0.6)
        self.assertEqual(out, "một, hai, ba.")
        with self.assertRaises(ValueError):
            dc.chen_dau(t, [0.3], 0.2, 0.6)

    def test_tach_tu(self):
        self.assertEqual(dc.tach_tu("xăng-ti-mét , ba."), [("xăng-ti-mét", ["xăng", "ti", "mét"], ","), ("ba.", ["ba"], ".")])
        self.assertEqual([dc.nhan_ranh_gioi(p) for p in ["", ",", ";", ".", "?", ":"]],
                         ["khong", "phay", "phay", "cham", "cham", "phay"])

    def test_giong_cong_cu_cu(self):
        import build_da_giong
        import do_de_cuong
        for s in ["Xin chào, video này có podcast và vision!", "Đường về nhà, ổi chín.", "mc tp gram jun"]:
            self.assertEqual(dc.am_tiet(s), do_de_cuong.am_tiet(s))
            self.assertEqual([dc.bo_dau(w) for w in dc.am_tiet(s)], [do_de_cuong.bo_dau(w) for w in do_de_cuong.am_tiet(s)])
            self.assertEqual(dc.tu_la(s), build_da_giong.tu_la(re.sub(r"[^\w\s]", " ", s.lower())))

    def test_so_buoc(self):
        self.assertEqual(dc.so_buoc(9500, 27190, 1), 40000)       # 33 × 36 690 / 32 = 37 836 -> 40 000
        self.assertEqual(dc.so_buoc(5898, 27190, 2), 20000)       # ct_abc cũ: 33 × 38 986 / 64 = 20 102 -> 20 000
        self.assertEqual(dc.so_buoc(10, 10, 1), 5000)


class AmThanh(unittest.TestCase):
    def test_khoang_lang(self):
        sr = 22050
        t = np.arange(int(0.5 * sr)) / sr
        tone = 0.3 * np.sin(2 * np.pi * 220 * t)
        x = np.concatenate([tone, np.zeros(int(0.4 * sr)), tone, np.zeros(int(0.05 * sr)), tone]).astype(np.float32)
        lang, khung = dc.mat_lang_khung(x, sr)
        # CTC: từ 1 kết thúc sớm 0,1 s (cắt đuôi), từ 2 bắt đầu đúng; giữa từ 2 và 3 chỉ lặng 50 ms
        spans = [(0.0, 0.4), (0.9, 1.35), (1.45, 1.9)]
        g = dc.khoang_giua_tu(spans, lang, khung)
        self.assertAlmostEqual(g[0], 0.4, delta=0.03)
        self.assertLess(g[1], 0.08)
        self.assertEqual(dc.khoang_giua_tu([(0.0, 0.5), (0.4, 0.8)], lang, khung), [0.0])

    def test_chon_nguong(self):
        luoi = np.round(np.arange(0.05, 1.505, 0.01), 3)
        # tách hẳn: không dấu < 0,1; phẩy 0,25–0,4; chấm >= 0,7 -> F1 = 1, ngưỡng nhỏ nhất đạt được
        lab = {"khong": [0.0] * 50 + [0.09] * 5, "phay": [0.25, 0.3, 0.4] * 5, "cham": [0.7, 0.9, 1.2] * 5}
        c = dc.chon_nguong(lab, luoi)
        self.assertEqual((c["t1"], c["t2"], c["f1_tb"]), (0.1, 0.41, 1.0))
        # nhiều ranh giới không dấu có lặng 0,15 s: Youden sẽ lấy ~0,12; F1 phải đẩy T1 lên trên 0,15
        lab = {"khong": [0.0] * 400 + [0.15] * 40, "phay": [0.12] * 5 + [0.3] * 40, "cham": [0.8] * 30}
        c = dc.chon_nguong(lab, luoi)
        self.assertGreater(c["t1"], 0.15)
        self.assertLessEqual(c["t1"], 0.3)
        self.assertEqual(c["chinh_xac_phay"], 1.0)


def row(i, spk, split, src, text, score, dur=5.0):
    return dict(id=f"{i:024x}", spk=spk, split=split, source_sha=src, text=text, score=score, duration=dur)


class LamSach(unittest.TestCase):
    def test_luat(self):
        rng = random.Random(3)
        rows, i = [], 0
        for s in ["s1", "s2", "s3", "s4"]:
            for k in range(30 if s != "s4" else 25):
                i += 1
                rows.append(row(i, 50, "train", s, cau(rng), 0.5 + 0.001 * k))
        chung = "trăng thơ chè giỏ lúa mưa nắng ba bé cá dê đi"          # 12 âm tiết
        rows[0]["text"] = chung + " gà hè."
        rows[30]["text"] = "kê " + chung + "."                           # s2, điểm thấp hơn -> bỏ
        rows[0]["score"], rows[30]["score"] = 0.9, 0.1
        val = [row(1000 + k, 50, "val", "v1", cau(rng), 0.5) for k in range(6)]
        val[0]["text"] = " ".join(rows[5]["text"].split()[2:12]) + "."   # chung 10 âm tiết với train -> rò rỉ
        val[1]["text"] = "video " + val[1]["text"]                       # từ lạ trong val -> bỏ
        rows += val
        rows.append(row(2000, 50, "train", "s1", "podcast video vision link " + cau(rng), 0.99))   # 4 từ lạ -> bỏ
        giu, loai = dc.lam_sach(rows, {rows[1]["id"]: "duplicate_wave"})
        self.assertEqual(loai[rows[1]["id"]], "duplicate_wave")
        self.assertEqual(loai[rows[30]["id"]], "trung_noi_dung")
        self.assertNotIn(rows[0]["id"], loai)
        self.assertEqual(loai[val[0]["id"]], "val_trung_train")
        self.assertEqual(loai[val[1]["id"]], "tu_la")
        self.assertEqual(loai[f"{2000:024x}"], "tu_la")
        va = [r for r in giu if r["split"] == "val"]
        tr = [r for r in giu if r["split"] == "train"]
        # 4 val còn lại < 20 -> chuyển trọn bản ghi nhỏ nhất đủ câu (s4, 25 câu) sang val, tối đa 40
        self.assertEqual({r["source_sha"] for r in va}, {"v1", "s4"})
        self.assertNotIn("s4", {r["source_sha"] for r in tr})
        self.assertLessEqual(len(va), dc.VAL_TOI_DA)
        self.assertGreaterEqual(len(va), dc.VAL_TOI_THIEU)
        self.assertTrue(all(r.get("chuyen_val") for r in va if r["source_sha"] == "s4"))
        self.assertEqual(len({r["id"] for r in giu}), len(giu))
        self.assertTrue(set(r["id"] for r in giu).isdisjoint(loai))

    def test_gioi_han_gio(self):
        rng = random.Random(5)
        rows = [row(k, 51, "train", f"s{k % 3}", cau(rng), 1 - k / 1000, 1000.0) for k in range(20)]
        rows += [row(100 + k, 51, "val", "v", cau(rng), 0.5) for k in range(25)]
        giu, loai = dc.lam_sach(rows, {})
        self.assertLessEqual(sum(r["duration"] for r in giu if r["split"] == "train"), dc.TOI_DA_GIO * 3600)
        self.assertEqual(Counter_(loai.values())["gioi_han_gio"], 20 - 10)

    def test_dedup_pipeline_data(self):
        sys.path.insert(0, str(HERE.parent / "Pipeline_data"))
        import dedup
        with tempfile.TemporaryDirectory() as d:
            x = (0.1 * np.random.default_rng(1).standard_normal(22050 * 2)).astype(np.float32)
            p = []
            for k in range(2):
                q = Path(d) / f"{k}.wav"
                sf.write(q, x, 22050, subtype="PCM_16")
                p.append(q)
            rs = [dict(id=f"{k:024x}", wav=str(p[k]), text="một hai ba bốn", split="train", source_sha=f"s{k}",
                       audio_sha="a" * 64, speaker_id=50, cer=0.0, similarity=0.9) for k in range(2)]
            self.assertEqual(list(dedup.deduplicate(rs).values()), ["duplicate_hash"])


def Counter_(xs):
    from collections import Counter
    return Counter(xs)


class HubVaTep(unittest.TestCase):
    def _tar(self, d, members):
        p = Path(d) / "u.tar"
        with tarfile.open(p, "w") as t:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return p

    def test_giai_nen(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.BytesIO()
            sf.write(buf, np.zeros(2205, np.int16), 22050, format="WAV", subtype="PCM_16")
            wav = buf.getvalue()
            uid, cid = "a" * 24, "b" * 24
            unit = {"details": {"unit": uid, "speaker_id": 13, "signature": "s", "count": 1},
                    "rows": [{"id": cid, "wav_path": f"wavs/13/{cid}.wav", "output_sha": hashlib.sha256(wav).hexdigest()}]}
            tar = self._tar(d, [("unit.json", json.dumps(unit).encode()), (f"wavs/13/{cid}.wav", wav)])
            dest = Path(d) / "out"
            dc.giai_nen_unit(tar, dest, 13)
            self.assertEqual(dc.kiem_unit(dest, uid, 13, "s")["details"]["count"], 1)
            with self.assertRaises(ValueError):
                dc.kiem_unit(dest, uid, 13, "khac")
            for bad in ["../x.wav", "wavs/14/" + cid + ".wav", "khac.txt"]:
                with self.assertRaises(ValueError):
                    dc.giai_nen_unit(self._tar(d, [(bad, b"x")]), Path(d) / "bad", 13)
            (dest / f"wavs/13/{cid}.wav").write_bytes(wav[:-2] + b"\x01\x01")
            with self.assertRaises(ValueError):
                dc.kiem_unit(dest, uid, 13, "s")


class CauHinh(unittest.TestCase):
    def test_id(self):
        ids = [g["id"] for g in dc.GIONG]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len({g["ten"] for g in dc.GIONG}), len(ids))
        self.assertEqual(len({g["nguon"] for g in dc.GIONG}), len(ids))
        self.assertTrue(all(0 <= i <= 99 for i in ids))
        self.assertTrue(set(ids).isdisjoint({g["nguon"] for g in dc.GIONG}), "ID dự án trùng số với ID nguồn dễ nhầm")
        with open(HERE / "speakers.tsv", encoding="utf-8", newline="") as f:
            co = {int(r["id"]): r["ten"] for r in csv.DictReader(f, delimiter="\t")}
        for g in dc.GIONG:
            self.assertIn(co.get(g["id"], g["ten"]), (g["ten"],), f"ID {g['id']} đã cấp cho người khác")
        mac_dinh = [g for g in dc.GIONG if not g.get("tuy_chon")]
        self.assertEqual(len(mac_dinh), 12)
        from collections import Counter
        self.assertEqual(set(Counter(g["phong_cach"] for g in mac_dinh).values()), {2})

    def test_config(self):
        import yaml
        cfg = (dc.CONFIG_CT_MOI.replace("__NHAN__", "1").replace("__DU_AN__", "9500").replace("__GIO_DU_AN__", "16.9")
               .replace("__THU__", "27190").replace("__GIO_THU__", "86.80").replace("__VAL__", "450")
               .replace("__BUOC__", "40000").replace("__LUOT__", "33").replace("__FL__", dc.FILELIST_PREFIX)
               .replace("__INIT__", dc.INIT_CKPT))
        self.assertNotIn("__", cfg)
        y = yaml.safe_load(cfg)
        self.assertEqual(y["defaults"], ["ct_abc", "_self_"])
        self.assertEqual(y["trainer"]["max_steps"], 40000)
        self.assertEqual(y["data"]["train_filelist_path"], "data/clean12/filelists/train.txt")
        self.assertEqual(y["callbacks"]["init_weights"]["ckpt_path"], "logs/pho_nen_c_moi/checkpoints/last.ckpt")
        self.assertEqual(y["callbacks"]["model_checkpoint"]["filename"], "ct_moi_{step:06d}")
        self.assertTrue((HERE / "matcha_overlay" / "configs" / "experiment" / "ct_abc.yaml").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

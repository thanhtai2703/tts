#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiểm thử day_hub.py với Hub giả (không mạng). Chạy trong env danh_gia (huggingface_hub 0.36), từ gốc dự án:

  python -I matcha_prep/kiem_thu_day_hub.py
"""
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import day_hub as dh  # noqa: E402
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError  # noqa: E402


class HubGia:
    """Giữ tệp trong bộ nhớ như một kho Dataset. loi_commit: số lần create_commit báo lỗi (lần đầu ghi xong rồi mới lỗi)."""

    def __init__(self, private=True, co_san=True, loi_commit=0):
        self.files, self.private, self.co_san, self.loi = {}, private, co_san, loi_commit
        self.commits = 0
        self.tmp = tempfile.TemporaryDirectory()

    def repo_info(self, repo, repo_type):
        if not self.co_san:
            raise RepositoryNotFoundError("không có")
        return SimpleNamespace(private=self.private)

    def create_repo(self, repo, repo_type, private, exist_ok):
        assert private is True
        self.co_san = True

    def hf_hub_download(self, repo, name, repo_type, force_download):
        if name not in self.files:
            raise EntryNotFoundError("không có")
        p = Path(self.tmp.name) / name.replace("/", "_")
        p.write_bytes(self.files[name])
        return str(p)

    def create_commit(self, repo, repo_type, commit_message, operations):
        for op in operations:
            src = op.path_or_fileobj
            self.files[op.path_in_repo] = Path(src).read_bytes() if isinstance(src, str) else bytes(src)
        self.commits += 1
        if self.loi:
            self.loi -= 1
            raise ConnectionError("mất phản hồi sau khi commit")


class DocGia:
    def __init__(self, hub):
        self.hub = hub

    def revision(self):
        return "rev"

    def manifest(self, rev):
        return json.loads(self.hub.files["manifest.json"])

    def tai(self, rev, path, dest, sha, size):
        b = self.hub.files[path]
        assert hashlib.sha256(b).hexdigest() == sha and len(b) == size
        dest.write_bytes(b)


def tao_goc(d: Path, so_thu=7):
    c = d / "data/matcha/clean12"
    for k in range(5):
        p = c / f"wavs/podcast/chi_nguyen/{k:024x}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([k]) * (300 + 10 * k))
    (c / "filelists").mkdir(parents=True)
    lines = [f"data/clean12/wavs/podcast/chi_nguyen/{k:024x}.wav|50|a." for k in range(4)]
    thu = [f"data/pho_nen/wavs/{100 + k % 2}/train-00001-of-00803_{k:06d}.wav|{100 + k % 2}|b." for k in range(so_thu)]
    (c / "filelists/du_an.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (c / "filelists/train.txt").write_text("\n".join(lines + thu) + "\n", encoding="utf-8")
    (c / "filelists/val.txt").write_text(f"data/clean12/wavs/podcast/chi_nguyen/{4:024x}.wav|50|c.\n", encoding="utf-8")
    for n in ("metadata.tsv", "nguong.json", "nguong_chi_tiet.tsv", "bao_cao_chon.md"):
        (c / n).write_text(n, encoding="utf-8")
    pn = d / "data/matcha/pho_nen"
    (pn / "filelists").mkdir(parents=True)
    (pn / "filelists/train_thu.txt").write_text("\n".join(thu) + "\n", encoding="utf-8")
    for l in thu:
        p = pn / l.split("|")[0][len("data/pho_nen/"):]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 500)
    ck = d / "runs/matcha_pho_nen_c_moi/checkpoints/last.ckpt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"ckpt" * 100)


def tham_so(d: Path, **kw):
    a = dict(repo="u/thu", nhom=list(dh.NHOM), root=d, tam=d / "tam", dich=d / "matcha", gioi_han=1200)
    a.update(kw)
    return SimpleNamespace(**a)


class Test(unittest.TestCase):
    def test_vong_tron(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            hub = HubGia(co_san=False)
            dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=hub))
            man = json.loads(hub.files["manifest.json"])
            self.assertEqual(man["nhom"]["train_thu"]["so_tar"], len(man["nhom"]["train_thu"]["tar"]))
            self.assertGreater(len(man["nhom"]["train_thu"]["tar"]), 1)          # bị chia vì gioi_han 1 200 byte
            n0 = hub.commits
            dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=hub))               # chạy lại: không đẩy gì
            self.assertEqual(hub.commits, n0)
            self.assertFalse(any((d / "tam").iterdir()))                         # TAR tạm đã xóa
            # tải về máy thuê
            dh.buoc_tai(tham_so(d), DocGia(hub))
            for src, arc in dh.danh_sach("clean12", d) + dh.danh_sach("train_thu", d) + dh.danh_sach("mo_hinh", d):
                self.assertEqual((d / "matcha" / arc).read_bytes(), src.read_bytes(), arc)
            dh.buoc_tai(tham_so(d), DocGia(hub))                                 # chạy lại: bỏ qua

    def test_chi_tai_clean12(self):
        """Phần 2 (vocoder) chỉ tải clean12: không đòi WAV train_thu của train.txt, vẫn bắt thiếu WAV của du_an/val."""
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            hub = HubGia()
            dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=hub))
            dh.buoc_tai(tham_so(d, nhom=["clean12"]), DocGia(hub))
            self.assertFalse((d / "matcha/data/pho_nen").exists())
            (d / f"matcha/data/clean12/wavs/podcast/chi_nguyen/{0:024x}.wav").unlink()
            with self.assertRaises(SystemExit):
                dh.buoc_tai(tham_so(d, nhom=["clean12"]), DocGia(hub))

    def test_doi_tep_thi_day_lai_mot_tar(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            hub = HubGia()
            dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=hub))
            n0 = hub.commits
            p = d / "data/matcha/clean12/nguong.json"
            p.write_text("ngưỡng mới", encoding="utf-8")
            dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=hub))
            self.assertEqual(hub.commits, n0 + 1)

    def test_loi_mang_sau_commit(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            hub = HubGia(loi_commit=1)
            dh.time.sleep = lambda s: None
            dh.buoc_day(tham_so(d, nhom=["mo_hinh"]), dh.KhoGhi("u/thu", api=hub))
            self.assertEqual(hub.commits, 1)                                     # nhận ra commit đã vào, không đẩy lại

    def test_tu_choi(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            with self.assertRaises(SystemExit):
                dh.buoc_day(tham_so(d), dh.KhoGhi("u/thu", api=HubGia(private=False)))
            hub = HubGia()
            dh.buoc_day(tham_so(d, nhom=["clean12"]), dh.KhoGhi("u/thu", api=hub))
            with self.assertRaises(SystemExit):                                  # train_thu chưa lên Hub
                dh.buoc_tai(tham_so(d), DocGia(hub))
            (d / "data/matcha/pho_nen/wavs/100/train-00001-of-00803_000000.wav").unlink()
            with self.assertRaises(SystemExit):
                dh.danh_sach("train_thu", d)

    def test_tar_tat_dinh_va_giai_nen_an_toan(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            tao_goc(d)
            tep = dh.danh_sach("clean12", d)
            dh.dong_tar(tep, d / "a.tar")
            dh.dong_tar(tep, d / "b.tar")
            self.assertEqual(dh.sha_tep(d / "a.tar"), dh.sha_tep(d / "b.tar"))
            for bad in ["../x.wav", "/etc/x", "data/khac/x.wav", "data/clean12/../../x"]:
                p = d / "bad.tar"
                with tarfile.open(p, "w") as tf:
                    ti = tarfile.TarInfo(bad)
                    ti.size = 1
                    tf.addfile(ti, io.BytesIO(b"x"))
                with self.assertRaises(ValueError):
                    dh.giai_nen(p, d / "out")


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đẩy dữ liệu train ct_moi lên Hugging Face (Dataset Private) và tải về máy thuê. Dữ liệu được đóng thành các TAR khoảng
2 GB, mỗi TAR một commit kèm manifest.json (SHA-256, dung lượng, danh sách tệp). Bị ngắt thì chạy lại đúng lệnh: TAR đã
lên Hub được bỏ qua.

Đường dẫn trong TAR tính từ thư mục gốc Matcha-TTS, nên trên máy thuê chỉ cần giải nén vào ~/Matcha-TTS:
  clean12    data/matcha/clean12/{wavs,filelists,metadata.tsv,nguong*,bao_cao_*}   -> data/clean12/...
  train_thu  WAV của data/matcha/pho_nen/filelists/train_thu.txt (27 190 câu PhoAudiobook) + filelist -> data/pho_nen/...
  mo_hinh    runs/matcha_pho_nen_c_moi/checkpoints/last.ckpt (mốc 25 000) -> logs/pho_nen_c_moi/checkpoints/last.ckpt

Máy nhà (env danh_gia: huggingface_hub 0.36; env gốc có huggingface_hub 2.5 tải lỗi), chạy từ gốc dự án:
  conda activate danh_gia
  python matcha_prep/day_hub.py day                    # đẩy cả ba nhóm (hoặc --nhom clean12 mo_hinh)
  python matcha_prep/day_hub.py kiem                   # so phần đã lên Hub với dữ liệu ở nhà
Máy thuê (requests, mọi phiên bản huggingface_hub), từ thư mục code dự án:
  python3 matcha_prep/day_hub.py tai --dich ~/Matcha-TTS

Kho mặc định là Dataset riêng thanhtai111/MatchaVN-Train (tự tạo ở chế độ Private), tách khỏi MatchaVN-Clean12: Pipeline_data
khóa ghi theo commit cha, nên commit lạ vào kho đó làm pipeline đang chạy ở máy khác dừng. Kho không Private thì dừng.
Token: HF_TOKEN, token đã đăng nhập (huggingface-cli login), hoặc hỏi ẩn; không in, không ghi ra tệp.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = "thanhtai111/MatchaVN-Train"
HUB = "https://huggingface.co"
GIOI_HAN = 2_000_000_000          # byte dữ liệu mỗi TAR
NHOM = ("clean12", "train_thu", "mo_hinh")
CHO_PHEP = re.compile(r"(data/clean12|data/pho_nen|logs/pho_nen_c_moi)/[A-Za-z0-9_.+/-]+")


# ------------------------------------------------------------------ tệp

def sha_tep(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def danh_sach(nhom: str, root: Path = ROOT) -> list[tuple[Path, str]]:
    """[(tệp ở nhà, đường dẫn trong TAR)] của một nhóm, sắp theo đường dẫn trong TAR."""
    out: list[tuple[Path, str]] = []
    if nhom == "clean12":
        b = root / "data" / "matcha" / "clean12"
        tep = sorted((b / "wavs").rglob("*.wav")) + sorted((b / "filelists").glob("*.txt"))
        tep += [b / n for n in ("metadata.tsv", "nguong.json", "nguong_chi_tiet.tsv")]
        tep += sorted(b.glob("bao_cao_*.md"))
        out = [(p, "data/clean12/" + p.relative_to(b).as_posix()) for p in tep]
    elif nhom == "train_thu":
        b = root / "data" / "matcha" / "pho_nen"
        fl = b / "filelists" / "train_thu.txt"
        for line in fl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel = line.split("|", 1)[0]
            if not rel.startswith("data/pho_nen/wavs/"):
                raise SystemExit(f"Dòng train_thu lạ: {line[:80]}")
            out.append((b / rel[len("data/pho_nen/"):], rel))
        out.append((fl, "data/pho_nen/filelists/train_thu.txt"))
    elif nhom == "mo_hinh":
        out = [(root / "runs" / "matcha_pho_nen_c_moi" / "checkpoints" / "last.ckpt",
                "logs/pho_nen_c_moi/checkpoints/last.ckpt")]
    else:
        raise ValueError(nhom)
    thieu = [str(p) for p, _ in out if not p.is_file()]
    if thieu:
        raise SystemExit(f"Nhóm {nhom} thiếu {len(thieu)} tệp, ví dụ {thieu[0]}")
    arcs = [a for _, a in out]
    if len(set(arcs)) != len(arcs) or not all(CHO_PHEP.fullmatch(a) and ".." not in a.split("/") for a in arcs):
        raise SystemExit(f"Nhóm {nhom} có đường dẫn trùng hoặc lạ")
    return sorted(out, key=lambda x: x[1])


def chia_tar(nhom: str, tep: list[tuple[Path, str]], gioi_han: int = GIOI_HAN) -> list[dict]:
    """Chia tệp (đã sắp) thành các TAR liên tiếp <= gioi_han byte dữ liệu; một tệp lớn hơn gioi_han đứng riêng.
    'ke_hoach' = SHA-256 của (đường dẫn, dung lượng, thời điểm sửa) từng tệp: đổi tệp thì TAR đó được đẩy lại."""
    phan, cur, size = [], [], 0
    for p, a in tep:
        n = p.stat().st_size
        if cur and size + n > gioi_han:
            phan.append(cur)
            cur, size = [], 0
        cur.append((p, a))
        size += n
    if cur:
        phan.append(cur)
    out = []
    for i, m in enumerate(phan):
        h = hashlib.sha256()
        for p, a in m:
            st = p.stat()
            h.update(f"{a}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
        out.append(dict(path=f"{nhom}/{nhom}-{i:05d}.tar", ke_hoach=h.hexdigest(), n=len(m),
                        du_lieu=sum(p.stat().st_size for p, _ in m), tep=m))
    return out


def dong_tar(tep: list[tuple[Path, str]], dest: Path) -> None:
    """TAR tất định: cùng tệp thì cùng byte (mtime 0, quyền 644, không tên người dùng)."""
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as f, tarfile.open(fileobj=f, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for p, a in tep:
            ti = tarfile.TarInfo(a)
            ti.size = p.stat().st_size
            ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0o644, 0, 0, "", ""
            with open(p, "rb") as s:
                t.addfile(ti, s)
    tmp.replace(dest)


def giai_nen(tar: Path, dich: Path) -> int:
    """Chỉ tệp thường, đường dẫn trong CHO_PHEP; ghi qua tệp tạm rồi thay, nên chạy lại không để tệp dở."""
    n = 0
    with tarfile.open(tar, "r:") as t:
        for m in t:
            if not (m.isfile() and CHO_PHEP.fullmatch(m.name) and ".." not in m.name.split("/")):
                raise ValueError(f"TAR có thành phần lạ {m.name!r}")
            p = dich / m.name
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            with t.extractfile(m) as a, open(tmp, "wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
            tmp.replace(p)
            n += 1
    return n


# ------------------------------------------------------------------ Hub (máy nhà, huggingface_hub)

class KhoGhi:
    def __init__(self, repo: str, api=None):
        self.repo = repo
        if api is None:
            from huggingface_hub import HfApi, get_token
            tok = os.environ.get("HF_TOKEN") or get_token()
            if not tok:
                tok = getpass.getpass("HF token có quyền ghi (nhập ẩn, không lưu): ").strip()
            api = HfApi(token=tok)
        self.api = api

    def chuan_bi(self) -> None:
        from huggingface_hub.errors import RepositoryNotFoundError
        try:
            info = self.api.repo_info(self.repo, repo_type="dataset")
        except RepositoryNotFoundError:
            print(f"Tạo Dataset Private {self.repo}", flush=True)
            self.api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
            info = self.api.repo_info(self.repo, repo_type="dataset")
        if info.private is not True:
            raise SystemExit(f"{self.repo} đang công khai. Chuyển sang Private rồi chạy lại.")

    def manifest(self) -> dict:
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
        try:
            p = self.api.hf_hub_download(self.repo, "manifest.json", repo_type="dataset", force_download=True)
        except (EntryNotFoundError, RepositoryNotFoundError):     # chưa có kho hoặc chưa đẩy lần nào
            return {"schema": 1, "nhom": {}}
        return json.loads(Path(p).read_text(encoding="utf-8"))

    def day(self, tar: Path, path: str, manifest: dict, msg: str) -> None:
        from huggingface_hub import CommitOperationAdd
        body = (json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
        self.api.create_commit(self.repo, repo_type="dataset", commit_message=msg,
                               operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(tar)),
                                           CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=body)])


def ban_ghi(s: dict, sha: str, size: int) -> dict:
    return dict(path=s["path"], ke_hoach=s["ke_hoach"], sha256=sha, bytes=size, n=s["n"], du_lieu=s["du_lieu"],
                tep=[a for _, a in s["tep"]], ngay=time.strftime("%Y-%m-%d %H:%M"))


def buoc_day(a, kho: KhoGhi | None = None) -> None:
    kho = kho or KhoGhi(a.repo)
    kho.chuan_bi()
    man = kho.manifest()
    tam = a.tam
    tam.mkdir(parents=True, exist_ok=True)
    for nhom in a.nhom:
        ke = chia_tar(nhom, danh_sach(nhom, a.root), a.gioi_han)
        cu = {x["path"]: x for x in man.get("nhom", {}).get(nhom, {}).get("tar", [])}
        print(f"\n== {nhom}: {sum(s['n'] for s in ke)} tệp, {sum(s['du_lieu'] for s in ke) / 1e9:.2f} GB, {len(ke)} TAR",
              flush=True)
        for i, s in enumerate(ke, 1):
            if s["path"] in cu and cu[s["path"]]["ke_hoach"] == s["ke_hoach"]:
                print(f"  [{i}/{len(ke)}] {s['path']} đã có trên Hub, bỏ qua", flush=True)
                continue
            tar = tam / Path(s["path"]).name
            t0 = time.time()
            dong_tar(s["tep"], tar)
            sha, size = sha_tep(tar), tar.stat().st_size
            print(f"  [{i}/{len(ke)}] {s['path']} · {s['n']} tệp · {size / 1e9:.2f} GB · đóng {time.time() - t0:.0f} s · "
                  f"đang đẩy…", flush=True)
            rec = ban_ghi(s, sha, size)
            for lan in range(3):
                moi = json.loads(json.dumps(man))
                g = moi.setdefault("nhom", {}).setdefault(nhom, {"tar": []})
                g["tar"] = [x for x in g["tar"] if x["path"] != s["path"]] + [rec]
                g["tar"].sort(key=lambda x: x["path"])
                g["so_tar"] = len(ke)
                try:
                    t1 = time.time()
                    kho.day(tar, s["path"], moi, f"{nhom} {i}/{len(ke)}")
                    man = moi
                    print(f"      xong trong {(time.time() - t1) / 60:.1f} phút "
                          f"({size / 1e6 / max(1.0, time.time() - t1):.1f} MB/s)", flush=True)
                    break
                except Exception as e:                    # không in token; lỗi mạng thì thử lại
                    print(f"      [THỬ LẠI {lan + 1}/3] {type(e).__name__}: {str(e)[:200]}", flush=True)
                    time.sleep(10 * (lan + 1))
                    hub = kho.manifest()
                    x = {y["path"]: y for y in hub.get("nhom", {}).get(nhom, {}).get("tar", [])}.get(s["path"])
                    if x and x["sha256"] == sha:      # commit đã vào dù phản hồi lỗi
                        man = hub
                        break
            else:
                raise SystemExit(f"Không đẩy được {s['path']}. Chạy lại lệnh để tiếp tục.")
            tar.unlink()
        g = man.get("nhom", {}).get(nhom, {})
        thua = [x["path"] for x in g.get("tar", []) if x["path"] not in {s["path"] for s in ke}]
        if thua:
            print(f"  [CHÚ Ý] Hub còn TAR cũ không thuộc kế hoạch hiện tại: {thua}", flush=True)
    print(f"\nXONG · {a.repo}: " + ", ".join(
        f"{n} {len(man['nhom'].get(n, {}).get('tar', []))} TAR" for n in a.nhom))


def buoc_kiem(a, kho: KhoGhi | None = None) -> None:
    kho = kho or KhoGhi(a.repo)
    man = kho.manifest()
    for nhom in NHOM:
        ke = chia_tar(nhom, danh_sach(nhom, a.root), a.gioi_han)
        cu = {x["path"]: x for x in man.get("nhom", {}).get(nhom, {}).get("tar", [])}
        ok = [s for s in ke if s["path"] in cu and cu[s["path"]]["ke_hoach"] == s["ke_hoach"]]
        con = sum(s["du_lieu"] for s in ke if s not in ok)
        print(f"{nhom:10} {len(ok)}/{len(ke)} TAR trên Hub khớp dữ liệu ở nhà · còn {con / 1e9:.2f} GB")


# ------------------------------------------------------------------ máy thuê (requests)

def _token() -> str | None:
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip() or None
    return None


class KhoDoc:
    def __init__(self, repo: str):
        import requests
        self.repo, self.s, self.tok = repo, requests.Session(), _token()

    def get(self, url: str, stream: bool = False):
        for lan in range(2):
            h = {"Authorization": f"Bearer {self.tok}"} if self.tok else {}
            r = self.s.get(url, headers=h, stream=stream, timeout=(15, 300), allow_redirects=True)
            if r.status_code in (401, 403, 404) and lan == 0 and not self.tok:
                r.close()
                self.tok = getpass.getpass("HF token (nhập ẩn, không lưu): ").strip() or None
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("không đọc được kho")

    def revision(self) -> str:
        return self.get(f"{HUB}/api/datasets/{self.repo}/revision/main").json()["sha"]

    def manifest(self, rev: str) -> dict:
        return self.get(f"{HUB}/datasets/{self.repo}/resolve/{rev}/manifest.json").json()

    def tai(self, rev: str, path: str, dest: Path, sha: str, size: int) -> None:
        part = dest.with_name(dest.name + ".part")
        for lan in range(3):
            h, n = hashlib.sha256(), 0
            try:
                with self.get(f"{HUB}/datasets/{self.repo}/resolve/{rev}/{path}", stream=True) as r, \
                        part.open("wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
                        h.update(b)
                        n += len(b)
            except Exception as e:
                print(f"  [THỬ LẠI {lan + 1}/3] {path}: {type(e).__name__}", flush=True)
                time.sleep(5 * (lan + 1))
                continue
            if n == size and h.hexdigest() == sha:
                part.replace(dest)
                return
            print(f"  [SAI SHA {lan + 1}/3] {path}", flush=True)
        part.unlink(missing_ok=True)
        raise SystemExit(f"Tải hỏng {path}. Chạy lại lệnh.")


def buoc_tai(a, kho: KhoDoc | None = None) -> None:
    kho = kho or KhoDoc(a.repo)
    dich = a.dich.expanduser().resolve()
    so = dich / ".tai_hub"
    so.mkdir(parents=True, exist_ok=True)
    done_p = so / "da_giai_nen.json"
    done = json.loads(done_p.read_text(encoding="utf-8")) if done_p.is_file() else {}
    rev = kho.revision()
    man = kho.manifest(rev)
    for nhom in a.nhom:
        g = man.get("nhom", {}).get(nhom)
        if not g or len(g.get("tar", [])) != g.get("so_tar"):
            raise SystemExit(f"Hub chưa đủ nhóm {nhom} ({len((g or {}).get('tar', []))}/{(g or {}).get('so_tar')} TAR): "
                             "chạy xong day ở máy nhà trước.")
        print(f"== {nhom}: {len(g['tar'])} TAR, {sum(x['bytes'] for x in g['tar']) / 1e9:.2f} GB", flush=True)
        for i, x in enumerate(g["tar"], 1):
            if done.get(x["path"]) == x["sha256"]:
                continue
            tar = so / Path(x["path"]).name
            t0 = time.time()
            kho.tai(rev, x["path"], tar, x["sha256"], x["bytes"])
            n = giai_nen(tar, dich)
            if n != x["n"]:
                raise SystemExit(f"{x['path']}: giải nén {n} tệp, manifest ghi {x['n']}")
            tar.unlink()
            done[x["path"]] = x["sha256"]
            done_p.write_text(json.dumps(done, indent=1), encoding="utf-8")
            print(f"  [{i}/{len(g['tar'])}] {x['path']} · {n} tệp · {(time.time() - t0) / 60:.1f} phút", flush=True)
    # kiểm: mọi WAV trong filelist có mặt. train.txt của ct_moi gồm cả câu train_thu, nên chỉ kiểm khi đã tải nhóm đó;
    # chỉ tải clean12 (vocoder, THUE_MAY mục 20 Phần 2) thì kiểm du_an.txt (câu train của 12 giọng) và val.txt
    fls = ["data/clean12/filelists/du_an.txt", "data/clean12/filelists/val.txt"]
    if "train_thu" in a.nhom or (dich / "data/pho_nen/filelists/train_thu.txt").is_file():
        fls.insert(0, "data/clean12/filelists/train.txt")
    for fl in fls:
        p = dich / fl
        if p.is_file():
            dong = [l.split("|", 1)[0] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            thieu = [d for d in dong if not (dich / d).is_file()]
            print(f"{fl}: {len(dong)} dòng, thiếu WAV {len(thieu)}" + (f" (ví dụ {thieu[0]})" if thieu else ""))
            if thieu:
                raise SystemExit("Thiếu WAV: tải thêm nhóm còn thiếu (--nhom ...)")
    print(f"XONG · {a.repo} @ {rev[:12]} -> {dich}")


# ------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("buoc", choices=["day", "kiem", "tai"])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--nhom", nargs="+", choices=NHOM, default=list(NHOM))
    ap.add_argument("--root", type=Path, default=ROOT, help="gốc dự án ở máy nhà")
    ap.add_argument("--tam", type=Path, default=ROOT / "data" / "matcha" / "_day_hub_tam", help="nơi đóng TAR tạm")
    ap.add_argument("--dich", type=Path, default=Path("~/Matcha-TTS"), help="bước tai: thư mục gốc Matcha-TTS")
    ap.add_argument("--gioi-han", type=int, default=GIOI_HAN)
    a = ap.parse_args(argv)
    t0 = time.time()
    {"day": buoc_day, "kiem": buoc_kiem, "tai": buoc_tai}[a.buoc](a)
    print(f"({(time.time() - t0) / 60:.1f} phút)")


if __name__ == "__main__":
    main()

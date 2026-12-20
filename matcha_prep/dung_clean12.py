#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dựng bộ dữ liệu fine-tune Matcha từ checkpoint Clean12 trên Hub (Pipeline_data, phiên first1), không chạy lại pipeline.

Đọc thẳng checkpoint từng bản ghi (objects/<ID>/<chữ ký>/<unit>.tar: unit.json + WAV đã qua mọi bộ lọc của Pipeline_data),
không dùng bản xuất releases/, vì bản xuất đã loại oan Phi Tùng, Tuấn Anh, Nguyễn Huy (luật "cùng giọng" 0,70; đo lại
18/12/2026: cùng người qua hai bản ghi 0,90–0,94, còn 13–15 chỉ 0,73, 14–15 0,71). Chạy từ thư mục gốc dự án, môi trường
python gốc của máy (torch + torchaudio CUDA, speechbrain, espeakng-loader 0.2.4 / phonemizer 3.4.0):

  python matcha_prep/dung_clean12.py tai      # 1. tải checkpoint các giọng, kiểm SHA-256, giải nén vào <out>/_goc
  python matcha_prep/dung_clean12.py chon     # 2. kiểm trùng người (ECAPA), khử trùng, lọc từ lạ, sửa val
  python matcha_prep/dung_clean12.py nguong   # 3. đo ngưỡng khoảng lặng -> dấu câu trên PhoAudiobook, chốt một lần
  python matcha_prep/dung_clean12.py chen     # 4. căn từng âm tiết (MMS_FA) và chèn dấu phẩy / dấu chấm theo chỗ ngừng
  python matcha_prep/dung_clean12.py xuat     # 5. IPA, WAV, filelist Matcha, speakers.tsv, config ct_moi
  python matcha_prep/kiem_thu_clean12.py      # kiểm thử các luật trên dữ liệu giả (CPU, không tải gì)

Luật (cố định trước khi xem kết quả train):
  Giọng         12 giọng mặc định (6 phong cách × 2), ID dự án 50–61; --them 32 33 thêm Trần Vân (62), Duy Ly (63).
  Cùng người    tâm ECAPA (30 câu train giống giọng nhất mỗi giọng) giữa hai giọng >= 0,85 thì dừng, không tự loại.
  Trùng         (a) luật của Pipeline_data/dedup.py (hash, dạng sóng, val trùng nguồn hoặc trùng lời với train);
                (b) cùng giọng, hai bản ghi khác nhau chung một chuỗi 10 âm tiết: giữ câu điểm cao hơn;
                (c) câu val chung một chuỗi 8 âm tiết với train cùng giọng: bỏ câu val.
  Từ lạ         luật tu_la của build_da_giong.py: train tối đa 2 từ, val 0 từ (câu đo không có từ nước ngoài).
  Val           giọng còn dưới 20 câu val thì chuyển trọn một bản ghi train sang val (bản ghi nhỏ nhất đủ câu), tối đa 40.
  Giới hạn      train tối đa 3 giờ mỗi giọng, ưu tiên điểm `score` của Pipeline_data.
  Dấu câu       khoảng lặng giữa hai từ (khung 10 ms dưới p99 − 25 dB, như do_de_cuong.py) >= T1 -> ",", >= T2 -> ".".
                T1, T2 chọn trên PhoAudiobook (nơi mô hình nền học dấu câu): cặp cho F1 trung bình của phẩy và chấm lớn
                nhất so với dấu câu có sẵn (bộ gán dấu giống PhoAudiobook nhất); chốt ở nguong.json.
  Số bước       mỗi câu dự án được xem ~33 lần như ct_abc: bước = 33 × số dòng train / 32, làm tròn bội 5 000.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

REPO = "thanhtai111/MatchaVN-Clean12"
PHIEN = "first1"
HUB = "https://huggingface.co"
WAV_PREFIX = "data/clean12/wavs"          # đường dẫn trong filelist, tính từ gốc Matcha-TTS
FILELIST_PREFIX = "data/clean12/filelists"
INIT_CKPT = "logs/pho_nen_c_moi/checkpoints/last.ckpt"   # pho_nen_c_moi mốc 25 000

# nguồn (ID Pipeline_data) -> ID dự án (QUY_UOC.md: 0–99, cấp một lần), tên thư mục, tên đầy đủ, phong cách
GIONG = [
    dict(nguon=7, id=50, ten="chi_nguyen", ten_day="Chi Nguyễn", phong_cach="podcast"),
    dict(nguon=8, id=51, ten="hieu_nguyen", ten_day="Hieu Nguyen", phong_cach="podcast"),
    dict(nguon=13, id=52, ten="phi_tung", ten_day="Phi Tùng", phong_cach="xianxia"),
    dict(nguon=14, id=53, ten="tuan_anh", ten_day="Tuấn Anh", phong_cach="xianxia"),
    dict(nguon=15, id=54, ten="nguyen_huy", ten_day="Nguyễn Huy", phong_cach="horror"),
    dict(nguon=16, id=55, ten="dinh_soan", ten_day="Đình Soạn", phong_cach="horror"),
    dict(nguon=17, id=56, ten="thanh_mai", ten_day="Thanh Mai", phong_cach="social_fiction"),
    dict(nguon=18, id=57, ten="tam_an", ten_day="Tâm An", phong_cach="social_fiction"),
    dict(nguon=19, id=58, ten="minh_niem", ten_day="Minh Niệm", phong_cach="meditation"),
    dict(nguon=35, id=59, ten="thanh_nam", ten_day="Thành Nam", phong_cach="meditation"),
    dict(nguon=26, id=60, ten="co_ba_binh_duong", ten_day="Cô Ba Bình Dương", phong_cach="cooking"),
    dict(nguon=25, id=61, ten="vanh_khuyen_le", ten_day="Vành Khuyên Lê", phong_cach="cooking"),
    dict(nguon=32, id=62, ten="tran_van", ten_day="Trần Vân", phong_cach="xianxia", tuy_chon=True),
    dict(nguon=33, id=63, ten="duy_ly", ten_day="Duy Ly", phong_cach="horror", tuy_chon=True),
]
THEO_NGUON = {g["nguon"]: g for g in GIONG}

NGUONG_CUNG_NGUOI = 0.85   # tâm ECAPA: cùng người qua hai bản ghi 0,90–0,94; khác người lớn nhất đo được 0,73
SO_CAU_TAM = 30
N_TRUNG = 10               # chuỗi âm tiết chung giữa hai bản ghi -> trùng nội dung
N_RO_RI = 8                # chuỗi âm tiết chung giữa val và train -> rò rỉ
TU_LA_TRAIN, TU_LA_VAL = 2, 0
VAL_TOI_THIEU, VAL_TOI_DA = 20, 40
TOI_DA_GIO = 3.0
LANG_DB = 25.0             # như do_de_cuong.py --ngung-db
LUOT_XEM, BATCH, BOI_BUOC = 33, 32, 5000
SR = 22050

_V = "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ"
_AM_TIET = re.compile(rf"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?[{_V}]+(ch|nh|ng|[cmnpt])?$")


# ------------------------------------------------------------------ văn bản (CPU)

def am_tiet(text: str) -> list[str]:
    """Âm tiết (bỏ dấu câu), như do_de_cuong.am_tiet."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.lower()))


def bo_dau(s: str) -> str:
    """Chữ cho bộ căn MMS (a–z và '), như do_de_cuong.bo_dau."""
    d = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return re.sub(r"[^a-z']", "", "".join(c for c in d if unicodedata.category(c) != "Mn"))


def tu_la(text: str) -> list[str]:
    """Như build_da_giong.tu_la trên văn bản bỏ dấu câu: từ không theo cấu trúc âm tiết tiếng Việt."""
    return [w for w in re.sub(r"[^\w\s]", " ", text.lower()).split() if not _AM_TIET.match(w) or re.search(r"[fjwz]", w)]


def ngram(text: str, n: int) -> set[tuple]:
    w = am_tiet(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def tach_tu(text: str) -> list[tuple[str, list[str], str]]:
    """[(từ gốc, âm tiết, dấu câu cuối)] theo khoảng trắng; từ chỉ có dấu câu gộp vào từ trước."""
    out: list[list] = []
    for tok in text.split():
        sy = am_tiet(tok)
        tail = re.search(r"[,.;:!?]+$", tok)
        p = tail.group(0)[-1] if tail else ""
        if not sy:
            if out and p:
                out[-1][2] = out[-1][2] or p
            continue
        out.append([tok, sy, p])
    return [tuple(x) for x in out]


def nhan_ranh_gioi(p: str) -> str:
    if not p:
        return "khong"
    return "cham" if p in ".!?" else "phay"


def chen_dau(text: str, khoang: list[float], t1: float, t2: float) -> tuple[str, int, int]:
    """Chèn dấu sau từ j khi khoảng lặng khoang[j] (giữa từ j và j+1) >= t1 (",") hoặc >= t2 ("."). Từ đã có dấu và
    từ cuối giữ nguyên. Trả (văn bản, số phẩy thêm, số chấm thêm)."""
    words = tach_tu(text)
    if len(khoang) != max(0, len(words) - 1):
        raise ValueError("số khoảng lặng khác số ranh giới từ")
    toks = [w[0] for w in words]
    phay = cham = 0
    for j, g in enumerate(khoang):
        if words[j][2]:
            continue
        if g >= t2:
            toks[j] += "."
            cham += 1
        elif g >= t1:
            toks[j] += ","
            phay += 1
    return " ".join(toks), phay, cham


# ------------------------------------------------------------------ khoảng lặng (CPU)

def mat_lang_khung(x, sr: int):
    """(mặt nạ lặng theo khung, độ dài khung giây): khung 10 ms, lặng = dưới p99 − LANG_DB (như do_de_cuong)."""
    import numpy as np
    hop = int(0.01 * sr)
    n = len(x) // hop
    if not n:
        return np.zeros(0, bool), hop / sr
    db = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)) + 1e-9)
    return db < np.percentile(db, 99) - LANG_DB, hop / sr


def khoang_giua_tu(spans_tu: list[tuple[float, float]], lang, khung: float) -> list[float]:
    """Khoảng lặng liền mạch dài nhất (giây) giữa điểm kết thúc từ j và điểm bắt đầu từ j+1 theo CTC. CTC hay cắt đuôi
    âm tiết sớm, nên chỉ đếm khung lặng thật trong đoạn đó, không lấy hiệu hai mốc."""
    out = []
    for (a0, e0), (a1, _e1) in zip(spans_tu, spans_tu[1:]):
        j0, j1 = int(e0 / khung), min(int(math.ceil(a1 / khung)), len(lang))
        best = run = 0
        for j in range(j0, j1):
            run = run + 1 if lang[j] else 0
            best = max(best, run)
        out.append(round(best * khung, 3))
    return out


def chon_nguong(lab: dict[str, list[float]], luoi) -> dict:
    """Bộ gán dấu theo khoảng lặng g: "." nếu g >= T2, "," nếu T1 <= g < T2, không dấu nếu g < T1. Chọn (T1 < T2) trên
    lưới cho F1 trung bình của hai lớp phẩy và chấm lớn nhất so với dấu câu thật (PhoAudiobook), bằng nhau thì lấy T1
    rồi T2 nhỏ hơn. Không dùng Youden: ranh giới không dấu nhiều gấp ~10 lần, Youden chọn ngưỡng thấp khiến gần nửa
    số dấu chèn rơi vào chỗ không có dấu."""
    import numpy as np
    g = {k: np.sort(np.asarray(lab.get(k, []), float)) for k in ("khong", "phay", "cham")}

    def tu(k, t):                         # số ranh giới lớp k có khoảng >= t
        return len(g[k]) - np.searchsorted(g[k], t, side="left")

    luoi = [round(float(t), 3) for t in luoi]
    best = None
    for i, t1 in enumerate(luoi):
        for t2 in luoi[i + 1:]:
            tp_p = tu("phay", t1) - tu("phay", t2)
            du_p = sum(tu(k, t1) - tu(k, t2) for k in g)
            tp_c = tu("cham", t2)
            du_c = sum(tu(k, t2) for k in g)
            f_p = 2 * tp_p / (du_p + len(g["phay"])) if du_p + len(g["phay"]) else 0.0
            f_c = 2 * tp_c / (du_c + len(g["cham"])) if du_c + len(g["cham"]) else 0.0
            m = (f_p + f_c) / 2
            if best is None or m > best["f1_tb"] + 1e-12:
                best = dict(t1=t1, t2=t2, f1_tb=round(m, 4), f1_phay=round(f_p, 4), f1_cham=round(f_c, 4),
                            chinh_xac_phay=round(tp_p / du_p, 4) if du_p else 0.0,
                            phu_phay=round(tp_p / len(g["phay"]), 4) if len(g["phay"]) else 0.0,
                            chinh_xac_cham=round(tp_c / du_c, 4) if du_c else 0.0,
                            phu_cham=round(tp_c / len(g["cham"]), 4) if len(g["cham"]) else 0.0,
                            du_doan_phay=int(du_p), du_doan_cham=int(du_c))
    return best


# ------------------------------------------------------------------ Hub

def _token() -> str | None:
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text(encoding="utf-8").strip() or None
    return None


class Hub:
    """Đọc kho Dataset bằng HTTP; token lấy từ HF_TOKEN, ~/.cache/huggingface/token hoặc hỏi ẩn khi bị từ chối."""

    def __init__(self, repo: str):
        import requests
        self.repo = repo
        self.s = requests.Session()
        self.tok = _token()

    def get(self, url: str, stream: bool = False):
        for lan in range(2):
            h = {"Authorization": f"Bearer {self.tok}"} if self.tok else {}
            r = self.s.get(url, headers=h, stream=stream, timeout=(15, 180), allow_redirects=True)
            if r.status_code in (401, 403) and lan == 0:
                r.close()
                self.tok = getpass.getpass("HF token (nhập ẩn, không lưu): ").strip() or None
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("không đọc được kho")

    def revision(self, rev: str) -> str:
        return self.get(f"{HUB}/api/datasets/{self.repo}/revision/{rev}").json()["sha"]

    def url(self, rev: str, path: str) -> str:
        return f"{HUB}/datasets/{self.repo}/resolve/{rev}/{path}"

    def tai(self, rev: str, path: str, dest: Path, sha: str, size: int) -> None:
        part = dest.with_name(dest.name + ".part")
        for lan in range(3):
            h, n = hashlib.sha256(), 0
            try:
                with self.get(self.url(rev, path), stream=True) as r, part.open("wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
                        h.update(b)
                        n += len(b)
            except Exception as e:                      # mạng chập chờn: thử lại, không in URL có chữ ký
                print(f"  [THỬ LẠI {lan + 1}] {path}: {type(e).__name__}", flush=True)
                time.sleep(3 * (lan + 1))
                continue
            if n == size and h.hexdigest() == sha:
                part.replace(dest)
                return
            print(f"  [SAI SHA/DUNG LƯỢNG {lan + 1}] {path}", flush=True)
        part.unlink(missing_ok=True)
        raise RuntimeError(f"tải hỏng {path}")


def sha_file(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def giai_nen_unit(tar: Path, dest: Path, sid: int) -> None:
    """Chỉ unit.json và wavs/<sid>/<24 hex>.wav, tệp thường, không liên kết, không đường dẫn lạ."""
    mau = re.compile(rf"unit\.json|wavs/{sid}/[0-9a-f]{{24}}\.wav")
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(tar, "r:") as t:
        for m in t:
            if not (m.isfile() and mau.fullmatch(m.name)):
                raise ValueError(f"TAR có thành phần lạ {m.name!r}")
            p = tmp / m.name
            p.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as a, open(p, "xb") as b:
                shutil.copyfileobj(a, b)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)


def kiem_unit(folder: Path, uid: str, sid: int, sig: str) -> dict:
    rec = json.loads((folder / "unit.json").read_text(encoding="utf-8"))
    d = rec["details"]
    if not (d["unit"] == uid and d["speaker_id"] == sid and d["signature"] == sig and d["count"] == len(rec["rows"])):
        raise ValueError(f"unit.json không khớp {sid}/{uid}")
    for r in rec["rows"]:
        if r["wav_path"] != f"wavs/{sid}/{r['id']}.wav" or sha_file(folder / r["wav_path"]) != r["output_sha"]:
            raise ValueError(f"WAV sai checksum {sid}/{r['id']}")
    return rec


# ------------------------------------------------------------------ bước 1: tải

def buoc_tai(a) -> None:
    out = a.out / "_goc"
    out.mkdir(parents=True, exist_ok=True)
    hub = Hub(a.repo)
    rev = hub.revision(a.revision)
    prog_p = out / "progress.json"
    tmp = out / "progress.json.part"
    with hub.get(hub.url(rev, f"clean12/{a.phien}/progress.json")) as r:
        tmp.write_bytes(r.content)
    tmp.replace(prog_p)
    prog = json.loads(prog_p.read_text(encoding="utf-8"))
    ids = a.ids or [g["nguon"] for g in GIONG]
    units, tong = [], 0
    for sid in ids:
        if sid not in THEO_NGUON:
            raise SystemExit(f"ID nguồn {sid} không có trong GIONG")
        g = prog["groups"].get(str(sid))
        if not g:
            raise SystemExit(f"Kho không có checkpoint của ID {sid}")
        sigs = {u["signature"] for u in g.values()}
        if len(sigs) != 1:
            raise SystemExit(f"ID {sid} có {len(sigs)} chữ ký checkpoint (bản code khác nhau): kiểm tra trước khi gộp")
        for uid, u in sorted(g.items(), key=lambda x: (x[1].get("seq", 0), x[0])):
            units.append(dict(sid=sid, unit=uid, signature=u["signature"], path=u["path"], sha256=u["sha256"],
                              bytes=u["bytes"], kind=u["kind"], split=u.get("split"), count=u["count"],
                              title=u.get("title") or "", url=u.get("url") or ""))
            tong += u["bytes"]
    print(f"Kho {a.repo} @ {rev[:12]} · {len(ids)} giọng · {len(units)} checkpoint · {tong / 1e9:.2f} GB", flush=True)
    tar_dir = out / "_tar"
    tar_dir.mkdir(exist_ok=True)
    for i, u in enumerate(units, 1):
        dest = out / str(u["sid"]) / u["unit"]
        ok = dest / "ok.json"
        if ok.is_file() and json.loads(ok.read_text(encoding="utf-8")).get("sha256") == u["sha256"]:
            continue
        tar = tar_dir / f"{u['unit']}.tar"
        if not (tar.is_file() and tar.stat().st_size == u["bytes"] and sha_file(tar) == u["sha256"]):
            print(f"[{i}/{len(units)}] ID {u['sid']} · {u['kind']} · {u['count']} đoạn · {u['bytes'] / 1e6:.0f} MB",
                  flush=True)
            hub.tai(rev, u["path"], tar, u["sha256"], u["bytes"])
        giai_nen_unit(tar, dest, u["sid"])
        kiem_unit(dest, u["unit"], u["sid"], u["signature"])
        (dest / "ok.json").write_text(json.dumps({"unit": u["unit"], "sha256": u["sha256"]}), encoding="utf-8")
        if not a.giu_tar:
            tar.unlink()
    (out / "nguon.json").write_text(json.dumps(dict(repo=a.repo, revision=rev, phien=a.phien, units=units),
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"XONG bước 1 · {len(units)} checkpoint đã kiểm SHA-256 tại {out}")


# ------------------------------------------------------------------ bước 2: chọn

def doc_goc(out: Path, nguon_ids: set[int]) -> tuple[list[dict], dict]:
    meta = json.loads((out / "_goc" / "nguon.json").read_text(encoding="utf-8"))
    rows = []
    for u in meta["units"]:
        if u["sid"] not in nguon_ids:
            continue
        folder = out / "_goc" / str(u["sid"]) / u["unit"]
        if not (folder / "ok.json").is_file():
            raise SystemExit(f"Thiếu checkpoint {u['sid']}/{u['unit']}: chạy lại bước tai")
        rec = json.loads((folder / "unit.json").read_text(encoding="utf-8"))
        g = THEO_NGUON[u["sid"]]
        for r in rec["rows"]:
            rows.append(dict(r, wav=str(folder / r["wav_path"]), nguon_id=u["sid"], spk=g["id"], ten=g["ten"],
                             phong_cach=g["phong_cach"], unit=u["unit"], kind=u["kind"]))
    missing = nguon_ids - {r["nguon_id"] for r in rows}
    if missing:
        raise SystemExit(f"Chưa tải giọng {sorted(missing)}: chạy bước tai với các ID này")
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("ID đoạn bị lặp giữa các checkpoint")
    return rows, meta


def tam_ecapa(nhom: dict[int, list[str]], device: str, savedir: Path) -> dict[int, "np.ndarray"]:
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=str(savedir),
                                         run_opts={"device": device}, local_strategy=LocalStrategy.COPY)
    tam = {}
    for k, paths in nhom.items():
        e = []
        for p in paths:
            x, sr = sf.read(p, dtype="float32")
            g = math.gcd(sr, 16000)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
            with torch.inference_mode():
                v = enc.encode_batch(torch.from_numpy(x)[None].to(device)).squeeze().float().cpu().numpy()
            e.append(v / np.linalg.norm(v))
        c = np.mean(e, axis=0)
        tam[k] = c / np.linalg.norm(c)
    del enc
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return tam


def xep_hang(r: dict) -> tuple:
    return (r["split"] != "train", -float(r["score"]), r["id"])


def lam_sach(rows: list[dict], dedup_ly_do: dict[str, str]) -> tuple[list[dict], dict[str, str]]:
    """Các luật trùng, từ lạ, val, giới hạn giờ (docstring đầu tệp). Trả (đoạn giữ, {id: lý do loại})."""
    loai = dict(dedup_ly_do)
    giu = [r for r in rows if r["id"] not in loai]
    for r in giu:
        n = len(tu_la(r["text"]))
        if n > (TU_LA_TRAIN if r["split"] == "train" else TU_LA_VAL):
            loai[r["id"]] = "tu_la"
    giu = [r for r in giu if r["id"] not in loai]
    out = []
    for spk in sorted({r["spk"] for r in giu}):
        sub = [r for r in giu if r["spk"] == spk]
        tr = [r for r in sub if r["split"] == "train"]
        va = [r for r in sub if r["split"] == "val"]
        # (b) trùng nội dung giữa hai bản ghi train
        chu: dict[tuple, set] = defaultdict(set)
        tr_giu = []
        for r in sorted(tr, key=xep_hang):
            gs = ngram(r["text"], N_TRUNG)
            if any(src != r["source_sha"] for g in gs for src in chu.get(g, ())):
                loai[r["id"]] = "trung_noi_dung"
                continue
            tr_giu.append(r)
            for g in gs:
                chu[g].add(r["source_sha"])
        tr = tr_giu

        def ro_ri(vals, train):
            tg = set().union(*(ngram(r["text"], N_RO_RI) for r in train)) if train else set()
            ok = []
            for r in vals:
                if ngram(r["text"], N_RO_RI) & tg:
                    loai[r["id"]] = "val_trung_train"
                else:
                    ok.append(r)
            return ok

        va = ro_ri(va, tr)
        # sửa val: chuyển trọn một bản ghi train
        if len(va) < VAL_TOI_THIEU:
            nhom = defaultdict(list)
            for r in tr:
                nhom[r["source_sha"]].append(r)
            if len(nhom) >= 3:
                can = VAL_TOI_THIEU - len(va)
                du = [s for s, rs in nhom.items() if sum(not tu_la(r["text"]) for r in rs) >= can]
                src = (min(du, key=lambda s: (sum(r["duration"] for r in nhom[s]), s)) if du else
                       max(nhom, key=lambda s: (sum(not tu_la(r["text"]) for r in nhom[s]), s)))
                tr = [r for r in tr if r["source_sha"] != src]
                moi = sorted((r for r in nhom[src] if not tu_la(r["text"])), key=lambda r: (-float(r["score"]), r["id"]))
                for r in nhom[src]:
                    if tu_la(r["text"]):
                        loai[r["id"]] = "val_tu_la"
                cho = VAL_TOI_DA - len(va)
                for r in moi[cho:]:
                    loai[r["id"]] = "val_thua"
                moi = [dict(r, split="val", chuyen_val=True) for r in moi[:cho]]
                va = va + ro_ri(moi, tr)
        # giới hạn
        tr_out, tong = [], 0.0
        for r in sorted(tr, key=xep_hang):
            if tong + r["duration"] > TOI_DA_GIO * 3600:
                loai[r["id"]] = "gioi_han_gio"
                continue
            tong += r["duration"]
            tr_out.append(r)
        va_out = sorted(va, key=xep_hang)
        for r in va_out[VAL_TOI_DA:]:
            loai[r["id"]] = "gioi_han_val"
        out += tr_out + va_out[:VAL_TOI_DA]
    return out, loai


def bang_giong(rows: list[dict]) -> list[str]:
    L = ["| ID | Giọng | Phong cách | Giờ train | Câu train | Câu val | Bản ghi train | Bản ghi val |",
         "|---|---|---|---|---|---|---|---|"]
    for g in GIONG:
        sub = [r for r in rows if r["spk"] == g["id"]]
        if not sub:
            continue
        tr = [r for r in sub if r["split"] == "train"]
        va = [r for r in sub if r["split"] == "val"]
        L.append(f"| {g['id']} | {g['ten_day']} | {g['phong_cach']} | {sum(r['duration'] for r in tr) / 3600:.2f} | "
                 f"{len(tr)} | {len(va)} | {len({r['source_sha'] for r in tr})} | {len({r['source_sha'] for r in va})} |")
    return L


def buoc_chon(a) -> None:
    import numpy as np
    nguon_ids = {g["nguon"] for g in GIONG if not g.get("tuy_chon")} | set(a.them or [])
    rows, meta = doc_goc(a.out, nguon_ids)
    print(f"{len(rows)} đoạn của {len(nguon_ids)} giọng từ {len(meta['units'])} checkpoint", flush=True)
    # kiểm trùng người
    nhom = {}
    for spk in sorted({r["spk"] for r in rows}):
        tr = sorted((r for r in rows if r["spk"] == spk and r["split"] == "train"),
                    key=lambda r: (r["duration"] < 4, -float(r["similarity"]), r["id"]))
        nhom[spk] = [r["wav"] for r in tr[:SO_CAU_TAM]]
    tam = tam_ecapa(nhom, a.device, a.out / "_mo_hinh" / "ecapa")
    ks = sorted(tam)
    cap = sorted(((float(tam[x] @ tam[y]), x, y) for i, x in enumerate(ks) for y in ks[i + 1:]), reverse=True)
    trung = [c for c in cap if c[0] >= NGUONG_CUNG_NGUOI]
    # khử trùng theo Pipeline_data/dedup.py
    sys.path.insert(0, str(ROOT / "Pipeline_data"))
    import dedup as pd_dedup
    print("Khử trùng theo Pipeline_data/dedup.py (hash, dạng sóng, val trùng nguồn/lời)…", flush=True)
    ly_do = pd_dedup.deduplicate(rows)
    giu, loai = lam_sach(rows, ly_do)
    ten = {g["id"]: g["ten_day"] for g in GIONG}
    L = [f"# Bước 2 · chọn và làm sạch ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Nguồn: {meta['repo']} @ {meta['revision'][:12]}, phiên {meta['phien']}. "
         f"Pipeline_data/dedup.py sha256 {sha_file(ROOT / 'Pipeline_data' / 'dedup.py')[:12]}.", "",
         f"## Kiểm trùng người (tâm ECAPA {SO_CAU_TAM} câu, dừng nếu >= {NGUONG_CUNG_NGUOI})", "",
         "| Cặp | Cosine |", "|---|---|"]
    L += [f"| {ten[x]} – {ten[y]} | {s:.3f} |" for s, x, y in cap[:8]]
    L += ["", "## Kết quả", ""] + bang_giong(giu) + ["", "## Đoạn bị loại theo lý do", "",
                                                    "| Giọng | " + " | ".join(sorted(set(loai.values()))) + " |",
                                                    "|---|" + "---|" * len(set(loai.values()))]
    by = defaultdict(Counter)
    spk_of = {r["id"]: r["spk"] for r in rows}
    for k, v in loai.items():
        by[spk_of[k]][v] += 1
    for g in GIONG:
        if g["id"] in by:
            L.append(f"| {g['ten_day']} | " + " | ".join(str(by[g['id']][k]) for k in sorted(set(loai.values()))) + " |")
    chuyen = Counter(r["spk"] for r in giu if r.get("chuyen_val"))
    if chuyen:
        L += ["", "Chuyển trọn một bản ghi train sang val: " + ", ".join(f"{ten[k]} ({v} câu)" for k, v in chuyen.items())]
    (a.out / "bao_cao_chon.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if trung:
        raise SystemExit("DỪNG: có cặp giọng có thể là cùng người: "
                         + ", ".join(f"{ten[x]}–{ten[y]} {s:.3f}" for s, x, y in trung)
                         + ". Nghe kiểm rồi bỏ một giọng khỏi GIONG trước khi chạy lại.")
    keys = ["id", "spk", "nguon_id", "ten", "phong_cach", "split", "text", "duration", "wav", "output_sha",
            "source_sha", "unit", "kind", "score", "similarity", "mos_ovr", "cer", "chuyen_val"]
    with open(a.out / "chon.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(giu, key=lambda r: (r["spk"], r["split"], r["id"])):
            f.write(json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False) + "\n")
    with open(a.out / "chon_loai.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "spk", "ly_do"])
        for k, v in sorted(loai.items()):
            w.writerow([k, spk_of[k], v])
    print(f"\nXONG bước 2 · {len(giu)} đoạn giữ, {len(loai)} loại · {a.out / 'bao_cao_chon.md'}")


# ------------------------------------------------------------------ căn chỉnh MMS (GPU)

class CanMMS:
    """torchaudio MMS_FA, chữ bỏ dấu, cùng công cụ với do_de_cuong.py. Trả mốc [bắt đầu, kết thúc] (giây) mỗi âm tiết."""

    def __init__(self, device: str):
        import torch
        import torchaudio
        self.torch = torch
        b = torchaudio.pipelines.MMS_FA
        self.model = b.get_model(with_star=False).to(device).eval()
        self.tok, self.aligner, self.device = b.get_tokenizer(), b.get_aligner(), device

    def __call__(self, x, sr: int, syl: list[str]):
        import numpy as np
        from scipy.signal import resample_poly
        chu = [bo_dau(s) for s in syl]
        if not chu or any(not c for c in chu):
            return None
        g = math.gcd(sr, 16000)
        y = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        t = self.torch.from_numpy(y)[None].to(self.device)
        try:
            with self.torch.inference_mode():
                em, _ = self.model(t)
                em = self.torch.log_softmax(em, dim=-1)
                spans = self.aligner(em[0], self.tok(chu))
        except Exception:
            return None
        r = t.shape[1] / em.shape[1] / 16000
        return [[round(s[0].start * r, 3), round(s[-1].end * r, 3)] for s in spans]


def spans_theo_tu(words, spans_am_tiet):
    out, k = [], 0
    for _tok, sy, _p in words:
        out.append((spans_am_tiet[k][0], spans_am_tiet[k + len(sy) - 1][1]))
        k += len(sy)
    return out


def do_khoang(can: CanMMS, wav: str, text: str):
    """(từ, khoảng lặng giữa các từ) hoặc (từ, None) khi căn hỏng."""
    import soundfile as sf
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    words = tach_tu(text)
    syl = [s for w in words for s in w[1]]
    sp = can(x, sr, syl)
    if sp is None or len(sp) != len(syl):
        return words, None
    lang, khung = mat_lang_khung(x, sr)
    return words, khoang_giua_tu(spans_theo_tu(words, sp), lang, khung)


# ------------------------------------------------------------------ bước 3: ngưỡng

def buoc_nguong(a) -> None:
    import numpy as np
    dich = a.out / "nguong.json"
    if dich.is_file() and not a.lam_lai:
        print(dich.read_text(encoding="utf-8"))
        print("Ngưỡng đã chốt; không đo lại (thêm --lam-lai nếu thật sự cần, trước khi train).")
        return
    theo_nguoi = defaultdict(list)
    with open(a.pho / "metadata.tsv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "train" and r["thu"] == "1":
                theo_nguoi[r["spk"]].append(r)
    rng = random.Random(0)
    mau = []
    for spk in sorted(theo_nguoi, key=int):
        rs = sorted(theo_nguoi[spk], key=lambda r: r["id"])
        mau += rng.sample(rs, min(a.moi_nguoi, len(rs)))
    rng.shuffle(mau)
    mau = mau[: a.so_mau]
    print(f"PhoAudiobook: {len(mau)} đoạn của {len({r['spk'] for r in mau})} người (train_thu, seed 0)", flush=True)
    can = CanMMS(a.device)
    lab = defaultdict(list)
    hong = 0
    ct = a.out / "nguong_chi_tiet.tsv"
    a.out.mkdir(parents=True, exist_ok=True)
    with open(ct, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "spk", "vi_tri", "nhan", "khoang_s"])
        for i, r in enumerate(mau, 1):
            wav = a.pho / r["wav"].replace("data/pho_nen/", "", 1)
            words, kh = do_khoang(can, str(wav), r["text_norm"])
            if kh is None:
                hong += 1
                continue
            for j, g in enumerate(kh):
                n = nhan_ranh_gioi(words[j][2])
                lab[n].append(g)
                w.writerow([r["id"], r["spk"], j, n, g])
            if i % 200 == 0:
                print(f"  căn {i}/{len(mau)}", flush=True)
    luoi = np.round(np.arange(0.05, 1.505, 0.01), 3)
    if min(len(lab["phay"]), len(lab["cham"]), len(lab["khong"])) < 50:
        raise SystemExit(f"Quá ít ranh giới để chọn ngưỡng: { {k: len(v) for k, v in lab.items()} }")
    ch = chon_nguong(lab, luoi)
    t1, t2 = ch["t1"], ch["t2"]

    def tk(v):
        v = np.asarray(v, float)
        return {"n": int(len(v)), "p10": round(float(np.percentile(v, 10)), 3), "p50": round(float(np.median(v)), 3),
                "p90": round(float(np.percentile(v, 90)), 3), ">=T1": round(float((v >= t1).mean()), 3)}

    tong_am_tiet = sum(len(lab[k]) for k in lab) + len(mau) - hong
    kq = dict(ch, luat="F1 trung bình phẩy/chấm lớn nhất (chon_nguong)", doan=len(mau), can_hong=hong,
              khoang=dict((k, tk(v)) for k, v in sorted(lab.items())),
              phay_moi_10_am_tiet=round(10 * len(lab["phay"]) / max(1, tong_am_tiet), 3),
              cham_trong_cau_moi_10_am_tiet=round(10 * len(lab["cham"]) / max(1, tong_am_tiet), 3),
              phay_gan_moi_10_am_tiet=round(10 * ch["du_doan_phay"] / max(1, tong_am_tiet), 3),
              cham_gan_moi_10_am_tiet=round(10 * ch["du_doan_cham"] / max(1, tong_am_tiet), 3),
              lang_db=LANG_DB, cong_cu="torchaudio MMS_FA (chữ bỏ dấu), khung 10 ms", ngay=time.strftime("%Y-%m-%d %H:%M"))
    dich.write_text(json.dumps(kq, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(kq, ensure_ascii=False, indent=1))
    print(f"\nXONG bước 3 · T1 = {t1} s (phẩy), T2 = {t2} s (chấm) · đã chốt tại {dich}")


# ------------------------------------------------------------------ bước 4: chèn dấu

def buoc_chen(a) -> None:
    ng = json.loads((a.out / "nguong.json").read_text(encoding="utf-8"))
    t1, t2 = ng["t1"], ng["t2"]
    rows = [json.loads(l) for l in (a.out / "chon.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cache_p = a.out / "_can_chinh.jsonl"
    cache = {}
    if cache_p.is_file():
        for l in cache_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                c = json.loads(l)
                cache[c["k"]] = c["kh"]
    todo = [r for r in rows if f"{r['id']}:{r['output_sha']}" not in cache]
    print(f"{len(rows)} đoạn · {len(todo)} cần căn · T1 {t1} s, T2 {t2} s", flush=True)
    if todo:
        can = CanMMS(a.device)
        with open(cache_p, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo, 1):
                _w, kh = do_khoang(can, r["wav"], r["text"])
                k = f"{r['id']}:{r['output_sha']}"
                cache[k] = kh
                f.write(json.dumps({"k": k, "kh": kh}) + "\n")
                if i % 200 == 0 or i == len(todo):
                    f.flush()
                    print(f"  căn {i}/{len(todo)}", flush=True)
    thong = defaultdict(lambda: Counter())
    with open(a.out / "chen.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            kh = cache[f"{r['id']}:{r['output_sha']}"]
            c = thong[r["spk"]]
            c["doan"] += 1
            c["am_tiet"] += len(am_tiet(r["text"]))
            if kh is None:
                c["can_hong"] += 1
                text, ph, ch = r["text"], 0, 0
            else:
                text, ph, ch = chen_dau(r["text"], kh, t1, t2)
            c["phay"] += ph
            c["cham"] += ch
            c["co_dau"] += bool(ph or ch)
            f.write(json.dumps(dict(r, text_dau=text, them_phay=ph, them_cham=ch, can_ok=kh is not None),
                               ensure_ascii=False) + "\n")
    ten = {g["id"]: g["ten_day"] for g in GIONG}
    L = [f"# Bước 4 · chèn dấu câu ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"T1 = {t1} s (phẩy), T2 = {t2} s (chấm), chốt ở nguong.json (F1 phẩy {ng['f1_phay']}, chấm {ng['f1_cham']} "
         f"trên PhoAudiobook). PhoAudiobook có {ng['phay_moi_10_am_tiet']} phẩy và {ng['cham_trong_cau_moi_10_am_tiet']} "
         f"chấm giữa câu mỗi 10 âm tiết; bộ gán dấu cho {ng['phay_gan_moi_10_am_tiet']} và {ng['cham_gan_moi_10_am_tiet']}.", "",
         "| Giọng | Đoạn | Căn hỏng | Đoạn có thêm dấu | Phẩy / 10 âm tiết | Chấm / 10 âm tiết |", "|---|---|---|---|---|---|"]
    for spk, c in sorted(thong.items()):
        L.append(f"| {ten[spk]} | {c['doan']} | {c['can_hong']} | {100 * c['co_dau'] / c['doan']:.0f} % | "
                 f"{10 * c['phay'] / c['am_tiet']:.2f} | {10 * c['cham'] / c['am_tiet']:.2f} |")
    hong = sum(c["can_hong"] for c in thong.values())
    L += ["", f"Căn hỏng {hong}/{len(rows)} đoạn: giữ nguyên lời (không thêm dấu)."]
    (a.out / "bao_cao_chen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nXONG bước 4 · {a.out / 'chen.jsonl'}")


# ------------------------------------------------------------------ bước 5: xuất

def so_buoc(du_an: int, thu: int, nhan: int = 1) -> int:
    """Số bước để mỗi câu dự án được xem ~LUOT_XEM lần (như ct_abc), làm tròn bội BOI_BUOC."""
    dong = nhan * du_an + thu
    b = LUOT_XEM * dong / (BATCH * nhan)
    return max(BOI_BUOC, int(round(b / BOI_BUOC)) * BOI_BUOC)


CONFIG_CT_MOI = """# @package _global_

# Tinh chỉnh các giọng Clean12 (6 phong cách × 2, matcha_prep/dung_clean12.py) theo công thức ct_abc (A + C, B lúc sinh),
# khởi tạo từ pho_nen_c_moi mốc 25 000 (last.ckpt: loss val của bộ độ dài C phẳng từ 5k, docs/KE_HOACH_KHOA_LUAN.md mục 4).
# Dữ liệu data/clean12 (sinh bởi dung_clean12.py xuat, đừng sửa tay):
#   train = câu dự án x __NHAN__ (__DU_AN__ dòng, __GIO_DU_AN__ giờ) + train_thu PhoAudiobook (__THU__ dòng, __GIO_THU__ giờ)
#   val   = val dự án (__VAL__ câu)
# Số bước __BUOC__: mỗi câu dự án được xem ~__LUOT__ lần như ct_abc (33 x số dòng / 32 / hệ số nhân, làm tròn bội 5 000).
#   python3 matcha/train.py experiment=ct_moi
#   python3 matcha/train.py experiment=ct_moi ckpt_path=logs/ct_moi/checkpoints/last.ckpt   # bị ngắt

defaults:
  - ct_abc
  - _self_

tags: ["ct", "vi", "ipa", "audio_mau", "a", "do_dai_flow", "clean12"]
run_name: ct_moi

data:
  train_filelist_path: __FL__/train.txt
  valid_filelist_path: __FL__/val.txt

trainer:
  max_steps: __BUOC__

callbacks:
  model_checkpoint:
    filename: ct_moi_{step:06d}
  init_weights:
    ckpt_path: __INIT__
"""


def chon_audio_mau(tr: list[dict]) -> dict | None:
    cand = [r for r in tr if 6.0 <= r["duration"] <= 11.0 and not r.get("chuyen_val")] or tr
    return max(cand, key=lambda r: (float(r["similarity"]), float(r.get("mos_ovr") or 0), r["id"])) if cand else None


def buoc_xuat(a) -> None:
    import vi_frontend
    rows = [json.loads(l) for l in (a.out / "chen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"espeak-ng {vi_frontend.espeak_version()} · {len(rows)} đoạn", flush=True)
    by_id = {g["id"]: g for g in GIONG}
    loai = Counter()
    giu = []
    for r in rows:
        norm = vi_frontend.normalize(r["text_dau"])
        if am_tiet(norm) != am_tiet(r["text_dau"]):
            loai["chuan_hoa_doi_chu"] += 1
            continue
        ipa = vi_frontend.to_ipa(norm)
        if not ipa or vi_frontend.unknown_symbols(ipa):
            loai["ipa_loi"] += 1
            continue
        g = by_id[r["spk"]]
        rel = f"{g['phong_cach']}/{g['ten']}/{r['id']}.wav"
        giu.append(dict(r, normalized=norm, ipa=ipa, rel=rel))
    wdir = a.out / "wavs"
    for i, r in enumerate(giu, 1):
        d = wdir / r["rel"]
        if d.is_file() and d.stat().st_size == Path(r["wav"]).stat().st_size:
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        d.unlink(missing_ok=True)
        try:
            os.link(r["wav"], d)                      # cùng ổ: liên kết cứng, không tốn thêm dung lượng
        except OSError:
            shutil.copyfile(r["wav"], d)
        if i % 2000 == 0:
            print(f"  WAV {i}/{len(giu)}", flush=True)
    for r in giu:
        if sha_file(wdir / r["rel"]) != r["output_sha"]:
            raise SystemExit(f"WAV sai checksum sau khi chép: {r['rel']}")
    fl = a.out / "filelists"
    fl.mkdir(parents=True, exist_ok=True)

    def dong(r):
        return f"{WAV_PREFIX}/{r['rel']}|{r['spk']}|{r['ipa']}\n"

    tr = [r for r in giu if r["split"] == "train"]
    va = [r for r in giu if r["split"] == "val"]
    thu = [l if l.endswith("\n") else l + "\n" for l in a.train_thu.read_text(encoding="utf-8").splitlines() if l.strip()]
    for l in thu:
        p, spk, _ = l.split("|", 2)
        if not (p.startswith("data/pho_nen/wavs/") and 100 <= int(spk) <= 809):
            raise SystemExit(f"Dòng train_thu lạ: {l[:80]}")
    (fl / "du_an.txt").write_text("".join(dong(r) for r in tr), encoding="utf-8")
    (fl / "val.txt").write_text("".join(dong(r) for r in va), encoding="utf-8")
    (fl / "train.txt").write_text("".join(dong(r) for r in tr) * a.nhan + "".join(thu), encoding="utf-8")
    keys = ["id", "spk", "ten", "phong_cach", "split", "duration", "rel", "text", "text_dau", "them_phay", "them_cham",
            "can_ok", "ipa", "nguon_id", "source_sha", "unit", "kind", "score", "similarity", "mos_ovr", "cer"]
    with open(a.out / "metadata.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(keys)
        for r in sorted(giu, key=lambda r: (r["spk"], r["split"], r["id"])):
            w.writerow([r.get(k) for k in keys])
    # speakers.tsv (QUY_UOC.md): thêm dòng cho ID mới, không sửa dòng cũ
    sp_p = HERE / "speakers.tsv"
    with open(sp_p, encoding="utf-8", newline="") as f:
        sp_rows = list(csv.DictReader(f, delimiter="\t"))
    cot = list(sp_rows[0].keys())
    co = {int(r["id"]): r for r in sp_rows}
    them = []
    for spk in sorted({r["spk"] for r in giu}):
        g = by_id[spk]
        trs = [r for r in tr if r["spk"] == spk]
        am = chon_audio_mau(trs)
        if spk in co:
            if co[spk]["ten"] != g["ten"]:
                raise SystemExit(f"speakers.tsv: ID {spk} đã cấp cho {co[spk]['ten']}, không phải {g['ten']}")
            continue
        them.append({**{k: "" for k in cot}, "id": str(spk), "ten": g["ten"], "phong_cach": g["phong_cach"],
                     "so_gio": f"{sum(r['duration'] for r in trs) / 3600:.2f}", "ngay_them": time.strftime("%Y-%m-%d"),
                     "trang_thai": "chuan_bi",
                     "nguon": f"Clean12 ID {g['nguon']} ({g['ten_day']}), YouTube/podcast, chỉ dùng nghiên cứu",
                     "ghi_chu": "chưa xác nhận quyền sử dụng; audio mẫu tạm = câu train giống giọng nhất 6–11 s",
                     "audio_mau": f"{WAV_PREFIX}/{am['rel']}" if am else ""})
    if them:
        cuoi_xuong_dong = sp_p.read_bytes().endswith(b"\n")
        with open(sp_p, "a", encoding="utf-8", newline="") as f:
            if not cuoi_xuong_dong:
                f.write("\n")
            csv.DictWriter(f, cot, delimiter="\t", lineterminator="\n").writerows(them)
    # config ct_moi
    gio_da = sum(r["duration"] for r in tr) / 3600
    dai = {}
    with open(a.pho / "metadata.tsv", encoding="utf-8", newline="") as f:
        for m in csv.DictReader(f, delimiter="\t"):
            dai[m["wav"]] = float(m["duration_s"])
    thieu = [l for l in thu if l.split("|", 1)[0] not in dai]
    if thieu:
        raise SystemExit(f"{len(thieu)} dòng train_thu không có trong {a.pho / 'metadata.tsv'}")
    gio_thu = sum(dai[l.split("|", 1)[0]] for l in thu) / 3600
    buoc = so_buoc(len(tr), len(thu), a.nhan)
    cfg = (CONFIG_CT_MOI.replace("__NHAN__", str(a.nhan)).replace("__DU_AN__", str(len(tr)))
           .replace("__GIO_DU_AN__", f"{gio_da:.2f}").replace("__THU__", str(len(thu)))
           .replace("__GIO_THU__", f"{gio_thu:.2f}").replace("__VAL__", str(len(va))).replace("__BUOC__", str(buoc))
           .replace("__LUOT__", str(LUOT_XEM)).replace("__FL__", FILELIST_PREFIX).replace("__INIT__", INIT_CKPT))
    cfg_p = HERE / "matcha_overlay" / "configs" / "experiment" / "ct_moi.yaml"
    if cfg_p.is_file() and cfg_p.read_text(encoding="utf-8") != cfg and not a.ghi_de_config:
        raise SystemExit(f"{cfg_p} đã có và khác bản mới; thêm --ghi-de-config nếu dữ liệu đã đổi trước khi train")
    cfg_p.write_text(cfg, encoding="utf-8")
    ty_le = gio_da * a.nhan / (gio_da * a.nhan + gio_thu)
    L = [f"# Bước 5 · xuất cho Matcha ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"espeak-ng {vi_frontend.espeak_version()} · loại thêm {dict(loai)}", "", *bang_giong(giu), "",
         f"- Filelist: {fl}/train.txt = du_an × {a.nhan} ({len(tr)} dòng, {gio_da:.2f} giờ) + train_thu ({len(thu)} dòng); "
         f"val.txt {len(va)} câu.",
         f"- Tỉ lệ giờ dự án trong train: {100 * ty_le:.1f} % (ct_abc cũ 30 %, ngưỡng zero-shot đã qua ở 44 %).",
         f"- ct_moi: {buoc} bước (mỗi câu dự án ~{LUOT_XEM} lượt), khởi tạo {INIT_CKPT}; config {cfg_p}.",
         f"- speakers.tsv: thêm {len(them)} dòng (ID {', '.join(t['id'] for t in them) or 'không'}).",
         f"- Dung lượng WAV dự án: {sum(Path(r['wav']).stat().st_size for r in giu) / 1e9:.2f} GB."]
    (a.out / "bao_cao_xuat.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nXONG bước 5 · dữ liệu tại {a.out} (trên máy thuê đặt ở <Matcha-TTS>/data/clean12)")


# ------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("buoc", choices=["tai", "chon", "nguong", "chen", "xuat"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "matcha" / "clean12")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--phien", default=PHIEN)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--ids", type=int, nargs="+", help="bước tai: chỉ tải các ID nguồn này (mặc định cả 14 giọng)")
    ap.add_argument("--giu-tar", action="store_true", help="bước tai: giữ TAR sau khi giải nén")
    ap.add_argument("--them", type=int, nargs="+", choices=[32, 33], help="bước chon: thêm Trần Vân (32), Duy Ly (33)")
    ap.add_argument("--device", default=None, help="cuda hoặc cpu (mặc định cuda nếu có)")
    ap.add_argument("--pho", type=Path, default=ROOT / "data" / "matcha" / "pho_nen")
    ap.add_argument("--so-mau", type=int, default=1500)
    ap.add_argument("--moi-nguoi", type=int, default=3)
    ap.add_argument("--lam-lai", action="store_true", help="bước nguong: đo lại dù đã chốt")
    ap.add_argument("--train-thu", type=Path, default=ROOT / "data" / "matcha" / "pho_nen" / "filelists" / "train_thu.txt")
    ap.add_argument("--nhan", type=int, default=1, help="bước xuat: số lần lặp câu dự án trong train.txt")
    ap.add_argument("--ghi-de-config", action="store_true")
    a = ap.parse_args(argv)
    if a.device is None:
        try:
            import torch
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            a.device = "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {"tai": buoc_tai, "chon": buoc_chon, "nguong": buoc_nguong, "chen": buoc_chen, "xuat": buoc_xuat}[a.buoc](a)
    print(f"({(time.time() - t0) / 60:.1f} phút)")


if __name__ == "__main__":
    main()

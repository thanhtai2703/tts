#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filelist dự án cho P3 và 2b (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, giai đoạn B, bước B5): tách ID theo bộ thu và ghép phần dự
án của dữ liệu trộn. Chạy ở máy nhà, chỉ đọc filelist và metadata, vài giây.

  python matcha_prep/dung_filelist_p3.py

Tách ID (P3, "Tách ID theo bộ thu"; bộ thu theo matcha_prep/bo_thu.tsv, khớp tên tập ở cột episode của metadata):
  hong_nhung tập 1–4 -> ID 7 (hàng embedding chép từ ID 1), manh_tuan Đàn Hương -> ID 8 (chép từ ID 2); các clip khác giữ
  ID cũ. Không lọc clip. Hàng embedding chép lúc train bằng InitWeights (hang_id: {7: [1], 8: [2]}).

Kết quả trong --out (mặc định E:/Research/Matcha-TTS/data/p3, đẩy lên máy thuê thành ~/Matcha-TTS/data/p3):
  filelists/du_an.txt  phần dự án của dữ liệu train, đã nhân 2 như ct_abc: (5 898 clip cũ + 5 097 đoạn ngắn) x 2. Dòng clip
                       cũ 3 cột như da_giong_v2b; dòng đoạn ngắn 4 cột (cột 4 = vùng audio mẫu ngoài, cat_doan_ngan.py)
  filelists/val.txt    val 200 của da_giong_v2b (5 giọng), ID đã tách: valid loss lúc train
  tach_id.tsv          từng clip / đoạn: wav, id, ten, episode, bo_thu, spk_cu, spk, loai (clip | doan | val), giay
  thong_tin.json       luật tách, số dòng và số giờ theo ID, md5 đầu vào và đầu ra, md5 dự kiến của file trộn
Trên máy thuê, file trộn = du_an.txt nối train_thu.txt của PhoAudiobook (dựng lại theo THUE_MAY.md 11.3–11.4):
  cat data/p3/filelists/du_an.txt data/pho_nen/filelists/train_thu.txt > data/p3/filelists/train.txt
md5 phải bằng md5_train_tron trong thong_tin.json (tính ở máy nhà từ bản train_thu.txt cùng md5).
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAO_BOI = "matcha_prep/dung_filelist_p3.py"
# (giọng, bộ thu) -> ID mới; ID gốc của giọng phải đúng như ghi, hàng embedding chép từ ID gốc
TACH = {("hong_nhung", "tap_1_4"): (1, 7), ("manh_tuan", "dan_huong"): (2, 8)}
MD5_TRAIN_THU = "8d6bd37fafb697376ef27c238ab5498d"      # THUE_MAY.md 11.3: train_thu.txt dựng lại trên máy thuê
COT = ["wav", "id", "ten", "episode", "bo_thu", "spk_cu", "spk", "loai", "giay"]


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for khoi in iter(lambda: fh.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def doc_tsv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t", quoting=csv.QUOTE_NONE))


def doc_bo_thu(p: Path) -> dict[str, list[tuple[str, re.Pattern]]]:
    out = defaultdict(list)
    for r in doc_tsv(p):
        out[r["ten"]].append((r["bo_thu"], re.compile(unicodedata.normalize("NFC", r["mau_file"]))))
    return out


def bo_thu_cua(bo: dict, ten: str, episode: str) -> str:
    """Bộ thu của một tập; giọng không có trong bo_thu.tsv = một bộ thu ("chung"). Phải khớp đúng một dòng."""
    if ten not in bo:
        return "chung"
    ep = unicodedata.normalize("NFC", episode)
    khop = [b for b, m in bo[ten] if m.search(ep)]
    if len(khop) != 1:
        raise ValueError(f"{ten} / {episode!r}: khớp {len(khop)} dòng bo_thu.tsv ({khop}), cần đúng 1")
    return khop[0]


def doc_filelist(p: Path, ids: set[int]) -> list[list[str]]:
    out = []
    for so, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        c = l.split("|")
        if len(c) not in (3, 4):
            raise ValueError(f"{p}:{so}: {len(c)} cột")
        if int(c[1]) in ids:
            out.append(c)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2b", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    ap.add_argument("--doan", default="E:/Research/Matcha-TTS/data/doan_ngan")
    ap.add_argument("--bo-thu", default=str(ROOT / "matcha_prep/bo_thu.tsv"))
    ap.add_argument("--train-thu", default=str(ROOT / "data/matcha/pho_nen/filelists/train_thu.txt"),
                    help="bản máy nhà của train_thu.txt PhoAudiobook, chỉ để tính md5 file trộn")
    ap.add_argument("--out", default="E:/Research/Matcha-TTS/data/p3")
    ap.add_argument("--ids", default="0-4", help="giọng dự án giữ lại (như ct_abc: bỏ thuyminh spk 6)")
    ap.add_argument("--nhan", type=int, default=2, help="số lần nhân phần dự án (ct_abc: 2)")
    ap.add_argument("--ghi-de", action="store_true", help="xóa --out cũ (chỉ khi do script này tạo)")
    args = ap.parse_args()

    a, b = (int(v) for v in args.ids.split("-"))
    ids = set(range(a, b + 1))
    v2b, doan, out = Path(args.v2b), Path(args.doan), Path(args.out)
    if out.exists():
        tt = out / "thong_tin.json"
        if not args.ghi_de:
            sys.exit(f"[LỖI] {out} đã có; thêm --ghi-de để dựng lại")
        if not tt.is_file() or json.loads(tt.read_text(encoding="utf-8")).get("tao_boi") != TAO_BOI:
            sys.exit(f"[LỖI] {out} không do {TAO_BOI} tạo, không xóa")
        shutil.rmtree(out)

    bo = doc_bo_thu(Path(args.bo_thu))
    meta = {r["id"]: r for r in doc_tsv(v2b / "metadata.tsv")}
    meta_doan = {r["id"]: r for r in doc_tsv(doan / "metadata.tsv")}
    vao = {"clip": v2b / "filelists/train.txt", "val": v2b / "filelists/val.txt", "doan": doan / "filelists/train.txt"}

    hang, dong = [], {}
    for loai, p in vao.items():
        md = meta_doan if loai == "doan" else meta
        dong[loai] = []
        for c in doc_filelist(p, ids):
            uid = Path(c[0]).stem
            r = md[uid]
            spk_cu = int(c[1])
            if int(r["spk"]) != spk_cu:
                raise ValueError(f"{uid}: filelist ID {spk_cu}, metadata ID {r['spk']}")
            bt = bo_thu_cua(bo, r["ten"], r["episode"])
            goc_moi = TACH.get((r["ten"], bt))
            if goc_moi and goc_moi[0] != spk_cu:
                raise ValueError(f"{uid}: {r['ten']} có ID {spk_cu}, luật tách ghi ID gốc {goc_moi[0]}")
            spk = goc_moi[1] if goc_moi else spk_cu
            dong[loai].append("|".join([c[0], str(spk), *c[2:]]))
            hang.append({"wav": c[0], "id": uid, "ten": r["ten"], "episode": r["episode"], "bo_thu": bt,
                         "spk_cu": spk_cu, "spk": spk, "loai": loai, "giay": f"{float(r['duration_s']):.3f}"})

    trung = [k for k, v in Counter((h["loai"] == "val", h["wav"]) for h in hang).items() if v > 1]
    if trung:
        raise ValueError(f"wav lặp trong cùng nhóm: {trung[:3]}")
    if {h["wav"] for h in hang if h["loai"] == "val"} & {h["wav"] for h in hang if h["loai"] != "val"}:
        raise ValueError("val trùng train")

    (out / "filelists").mkdir(parents=True)
    du_an = (dong["clip"] + dong["doan"]) * args.nhan
    p_du_an, p_val = out / "filelists/du_an.txt", out / "filelists/val.txt"
    p_du_an.write_text("".join(l + "\n" for l in du_an), encoding="utf-8", newline="\n")
    p_val.write_text("".join(l + "\n" for l in dong["val"]), encoding="utf-8", newline="\n")
    with (out / "tach_id.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COT, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\", lineterminator="\n")
        w.writeheader()
        w.writerows(hang)

    # file trộn dự kiến (máy thuê): du_an.txt + train_thu.txt
    tron = {}
    p_thu = Path(args.train_thu)
    if p_thu.is_file():
        h_thu = md5_file(p_thu)
        if h_thu != MD5_TRAIN_THU:
            sys.exit(f"[LỖI] {p_thu} md5 {h_thu}, cần {MD5_TRAIN_THU} (THUE_MAY.md 11.3)")
        h = hashlib.md5()
        for p in (p_du_an, p_thu):
            h.update(p.read_bytes())
        n_thu = len(p_thu.read_text(encoding="utf-8").splitlines())
        tron = {"md5_train_tron": h.hexdigest(), "dong_train_tron": len(du_an) + n_thu, "dong_train_thu": n_thu,
                "ty_le_du_an": round(len(du_an) / (len(du_an) + n_thu), 4)}
    else:
        print(f"[CHÚ Ý] không thấy {p_thu}: chưa tính md5 file trộn")

    theo_id = defaultdict(lambda: Counter())
    for h_ in hang:
        k = (h_["spk"], h_["ten"], h_["bo_thu"])
        theo_id[k][h_["loai"]] += 1
        theo_id[k][h_["loai"] + "_giay"] += float(h_["giay"])
    tt = {
        "tao_boi": TAO_BOI, "luat": "hong_nhung tập 1–4 -> 7 (chép hàng 1), manh_tuan Đàn Hương -> 8 (chép hàng 2); "
                                    "theo bo_thu.tsv trên cột episode; không lọc clip",
        "hang_id": {str(m): [g] for (g, m) in TACH.values()}, "ids_giu": sorted(ids), "nhan_du_an": args.nhan,
        "dau_vao": {k: {"duong_dan": str(p), "md5": md5_file(p)} for k, p in
                    {**vao, "meta_v2b": v2b / "metadata.tsv", "meta_doan": doan / "metadata.tsv",
                     "bo_thu": Path(args.bo_thu)}.items()},
        "md5": {"du_an.txt": md5_file(p_du_an), "val.txt": md5_file(p_val), "tach_id.tsv": md5_file(out / "tach_id.tsv")},
        "dong": {"du_an.txt": len(du_an), "val.txt": len(dong["val"]), "clip": len(dong["clip"]), "doan": len(dong["doan"])},
        **tron,
        "theo_id": [{"spk": k[0], "ten": k[1], "bo_thu": k[2], "clip": c["clip"], "doan": c["doan"], "val": c["val"],
                     "gio_clip": round(c["clip_giay"] / 3600, 3), "gio_doan": round(c["doan_giay"] / 3600, 3)}
                    for k, c in sorted(theo_id.items())],
    }
    (out / "thong_tin.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'ID':>3}  {'giọng':<11} {'bộ thu':<15} {'clip':>5} {'giờ':>6} {'đoạn':>5} {'giờ':>6} {'val':>4}")
    for r in tt["theo_id"]:
        print(f"{r['spk']:>3}  {r['ten']:<11} {r['bo_thu']:<15} {r['clip']:>5} {r['gio_clip']:>6.2f} {r['doan']:>5} "
              f"{r['gio_doan']:>6.2f} {r['val']:>4}")
    print(f"du_an.txt {len(du_an)} dòng = ({len(dong['clip'])} clip + {len(dong['doan'])} đoạn) x {args.nhan}; "
          f"val.txt {len(dong['val'])} dòng")
    if tron:
        print(f"file trộn dự kiến: {tron['dong_train_tron']} dòng (dự án {100 * tron['ty_le_du_an']:.1f} %), "
              f"md5 {tron['md5_train_tron']}")
    print(f"md5 du_an.txt {tt['md5']['du_an.txt']}  val.txt {tt['md5']['val.txt']}  -> {out}")


if __name__ == "__main__":
    main()

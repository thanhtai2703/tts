#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kiểm tay lời 399 câu val Clean12, dùng val làm tập báo cáo (docs/KE_HOACH_KHOA_LUAN.md mục 4, "Tập báo cáo Clean12").
Lời val hiện là bản PhoWhisper-large, mà CER cũng đo bằng PhoWhisper-large, nên phải có lời kiểm tay thì CER mới có nghĩa.

Hai người chia 12 giọng (mỗi người một giọng của mỗi phong cách), và cùng nghe độc lập thêm 4 câu chung mỗi giọng (48 câu),
để tính độ đồng thuận giữa hai người kiểm. Câu chung không được đánh dấu trên trang.

  python matcha_prep/kiem_loi_val.py trang --nguoi A B
      -> kiem_loi_val/A.html, kiem_loi_val/B.html, kiem_loi_val/wav/ (399 câu), kiem_loi_val/phan_cong.json
      Gửi nguyên thư mục kiem_loi_val/ cho người kia (khoảng 110 MB). Mở trang bằng Chrome hoặc Edge.
      Trang tự lưu trên trình duyệt; làm xong bấm "Tải kết quả" -> ket_qua_<người>.json, đặt vào kiem_loi_val/.
  python matcha_prep/kiem_loi_val.py ap_dung
      -> data/matcha/clean12_kiem/metadata.tsv (metadata gốc + cột text_kiem, kiem), kiem_loi_val/bao_cao_kiem.md,
         kiem_loi_val/xung_dot.tsv (câu chung hai người kiểm khác nhau)
  python matcha_prep/kiem_loi_val.py ap_dung --chot kiem_loi_val/xung_dot.tsv
      sau khi hai người cùng nghe lại và điền cột chot của xung_dot.tsv: 1 hoặc 2 (lấy bản của người 1/2), loai, hoặc lời đúng
  python matcha_prep/kiem_loi_val.py --tu-kiem       # kiểm thử trên dữ liệu giả, không đụng dữ liệu thật

Đo về sau: do_de_cuong.py --data data/matcha/clean12_kiem --cot-van text_kiem. Câu bị loại hoặc còn xung đột có text_kiem
trống và bị do_de_cuong bỏ ra khỏi phép đo. Không sửa data/matcha/clean12 (do dung_clean12.py sinh).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import html
import json
import random
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))
from pipeline.p4_filter import cer, norm_for_cer  # noqa: E402

DATA = ROOT / "data" / "matcha" / "clean12"
OUT = ROOT / "kiem_loi_val"
DICH = ROOT / "data" / "matcha" / "clean12_kiem"
COT_LOI = "text_dau"          # lời đang dùng làm tham chiếu CER (dung_clean12.py: lời PhoWhisper + dấu câu chèn thêm)
SO_CHUNG = 4                  # câu chung mỗi giọng
SEED = 2026
TRANG_THAI = ("dung", "sua", "loai")


def ten_day() -> dict[int, str]:
    try:
        import dung_clean12 as dc
        return {g["id"]: g["ten_day"] for g in dc.GIONG}
    except Exception:  # noqa: BLE001 - chỉ để hiển thị tên
        return {}


def doc_meta(data: Path) -> tuple[list[str], list[dict]]:
    with (data / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        return list(r.fieldnames or []), list(r)


def sach(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


# ---------------------------------------------------------------- trang
def lenh_trang(a) -> None:
    data, out = Path(a.data), Path(a.out)
    if len(a.nguoi) != 2 or len(set(a.nguoi)) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in a.nguoi):
        sys.exit("[LỖI] --nguoi: đúng hai tên khác nhau, chỉ chữ không dấu / số / _ (dùng làm tên file)")
    _, rows = doc_meta(data)
    val = [r for r in rows if r.get("split") == "val"]
    if not val:
        sys.exit(f"[LỖI] {data}/metadata.tsv không có câu split = val")
    ten = ten_day()
    theo_giong = defaultdict(list)
    for r in val:
        theo_giong[int(r["spk"])].append(r)
    # mỗi phong cách có hai giọng: giọng ID nhỏ cho người 1, giọng còn lại cho người 2
    theo_pc = defaultdict(list)
    for s, rs in theo_giong.items():
        theo_pc[rs[0]["phong_cach"]].append(s)
    giao = {n: [] for n in a.nguoi}
    for pc, ss in sorted(theo_pc.items()):
        for k, s in enumerate(sorted(ss)):
            giao[a.nguoi[k % 2]].append(s)
    rng = random.Random(a.seed)
    chung = sorted(i for s in sorted(theo_giong) for i in
                   rng.sample(sorted(r["id"] for r in theo_giong[s]), min(SO_CHUNG, len(theo_giong[s]))))
    (out / "wav").mkdir(parents=True, exist_ok=True)
    for r in val:
        src, dst = data / "wavs" / r["rel"], out / "wav" / f"{r['id']}.wav"
        if not src.is_file():
            sys.exit(f"[LỖI] thiếu {src}")
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    phan = {"tao_luc": datetime.datetime.now().isoformat(timespec="seconds"), "data": str(data), "cot_loi": a.cot_loi,
            "nguoi": a.nguoi, "giong": {n: sorted(giao[n]) for n in a.nguoi}, "chung": chung, "cau": {}}
    for n in a.nguoi:
        cua_minh = set(giao[n])
        ds = sorted((r for r in val if int(r["spk"]) in cua_minh or r["id"] in set(chung)),
                    key=lambda r: (int(r["spk"]), r["id"]))
        phan["cau"][n] = [r["id"] for r in ds]
        muc = [{"id": r["id"], "giong": ten.get(int(r["spk"]), r["ten"]), "pc": r["phong_cach"],
                "text": sach(r[a.cot_loi])} for r in ds]
        (out / f"{n}.html").write_text(TRANG.replace("__NGUOI__", html.escape(n))
                                       .replace("__DATA__", json.dumps(muc, ensure_ascii=False).replace("</", "<\\/")),
                                       encoding="utf-8")
        print(f"[TRANG] {out / (n + '.html')}: {len(ds)} câu, giọng "
              f"{', '.join(ten.get(s, str(s)) for s in sorted(giao[n]))}")
    (out / "phan_cong.json").write_text(json.dumps(phan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[XONG] {len(val)} câu val, {len(chung)} câu chung ({SO_CHUNG} mỗi giọng), wav ở {out / 'wav'}. "
          f"Mỗi người mở trang của mình, làm xong bấm 'Tải kết quả', đặt ket_qua_<người>.json vào {out}.")


# ---------------------------------------------------------------- ap_dung
def doc_ket_qua(out: Path, nguoi: list[str], tep: list[str] | None) -> dict[str, dict]:
    cac = [Path(t) for t in tep] if tep else sorted(out.glob("ket_qua_*.json"))
    kq = {}
    for p in cac:
        d = json.loads(p.read_text(encoding="utf-8"))
        n = d.get("nguoi")
        if n not in nguoi:
            sys.exit(f"[LỖI] {p}: người {n!r} không có trong phan_cong.json ({nguoi})")
        if n in kq:
            sys.exit(f"[LỖI] hai file kết quả của {n}")
        kq[n] = {i: v for i, v in d.get("ket_qua", {}).items() if v.get("tt") in TRANG_THAI}
    thieu = [n for n in nguoi if n not in kq]
    if thieu:
        sys.exit(f"[LỖI] chưa có kết quả của {thieu} (ket_qua_<người>.json trong {out})")
    return kq


def giong_nhau(x: dict, y: dict) -> bool:
    if (x["tt"] == "loai") or (y["tt"] == "loai"):
        return x["tt"] == y["tt"] == "loai"
    return norm_for_cer(x["text"]) == norm_for_cer(y["text"])


def lenh_ap_dung(a) -> None:
    out = Path(a.out)
    phan = json.loads((out / "phan_cong.json").read_text(encoding="utf-8"))
    nguoi, chung = phan["nguoi"], set(phan["chung"])
    data = Path(a.data or phan["data"])
    cot, rows = doc_meta(data)
    meta = {r["id"]: r for r in rows}
    kq = doc_ket_qua(out, nguoi, a.ket_qua)
    loi = []
    for n in nguoi:
        thieu = [i for i in phan["cau"][n] if i not in kq[n]]
        if thieu:
            loi.append(f"{n} còn {len(thieu)} câu chưa làm (vd {thieu[:3]})")
    if loi and not a.cho_phep_thieu:
        sys.exit("[LỖI] " + "; ".join(loi) + ". Làm nốt, hoặc --cho-phep-thieu (câu chưa làm bị bỏ khỏi tập báo cáo)")
    chot = {}
    if a.chot:
        with open(a.chot, encoding="utf-8", newline="") as fh:
            chot = {r["id"]: (r.get("chot") or "").strip() for r in csv.DictReader(fh, delimiter="\t",
                                                                                  quoting=csv.QUOTE_NONE)}
    chu = {i: n for n in nguoi for i in phan["cau"][n] if int(meta[i]["spk"]) in set(phan["giong"][n])}
    cuoi, xung, dong_y = {}, [], []
    for i, n in chu.items():
        r = kq[n].get(i)
        if i not in chung:
            cuoi[i] = r
            continue
        r1, r2 = kq[nguoi[0]].get(i), kq[nguoi[1]].get(i)
        if r1 is None or r2 is None:
            cuoi[i] = r1 or r2
            continue
        ok = giong_nhau(r1, r2)
        dong_y.append((i, r1, r2, ok))
        if ok:
            cuoi[i] = r1
            continue
        c = chot.get(i, "")
        if c in ("1", "2"):
            cuoi[i] = (r1, r2)[int(c) - 1]
        elif c == "loai":
            cuoi[i] = {"tt": "loai", "text": "", "ly_do": "chốt sau xung đột"}
        elif c:
            cuoi[i] = {"tt": "sua", "text": sach(c)}
        else:
            cuoi[i] = {"tt": "xung_dot", "text": ""}
        xung.append((i, r1, r2, c))

    # metadata cho phép đo: gốc + text_kiem + kiem
    dich = Path(a.dich)
    dich.mkdir(parents=True, exist_ok=True)
    moi = [c for c in ("text_kiem", "kiem") if c not in cot]
    with (dich / "metadata.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\", lineterminator="\n")
        w.writerow(cot + moi)
        for r in rows:
            k = cuoi.get(r["id"]) if r.get("split") == "val" else None
            tt = (k or {}).get("tt", "chua" if r.get("split") == "val" else "")
            r = {**r, "kiem": tt, "text_kiem": sach(k["text"]) if k and tt in ("dung", "sua") else ""}
            w.writerow([r.get(c, "") for c in cot + moi])
    with (out / "xung_dot.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\", lineterminator="\n")
        w.writerow(["id", "giong", "loi_goc", f"tt_1_{nguoi[0]}", f"loi_1_{nguoi[0]}", f"tt_2_{nguoi[1]}",
                    f"loi_2_{nguoi[1]}", "chot"])
        for i, r1, r2, c in xung:
            w.writerow([i, meta[i]["ten"], sach(meta[i][phan["cot_loi"]]), r1["tt"], sach(r1.get("text", "")),
                        r2["tt"], sach(r2.get("text", "")), c])

    # báo cáo
    ten = ten_day()
    bang = defaultdict(Counter)
    loi_asr = defaultdict(list)
    for i, k in cuoi.items():
        s = int(meta[i]["spk"])
        tt = (k or {}).get("tt", "chua")
        bang[s][tt] += 1
        if tt in ("dung", "sua"):
            loi_asr[s].append(cer(k["text"], meta[i][phan["cot_loi"]]))
    tong = Counter()
    ai = ", ".join("%s (%d câu)" % (n, len(phan["cau"][n])) for n in nguoi)
    L = [f"# Kiểm tay lời câu val Clean12 ({datetime.date.today():%d/%m/%Y})", "",
         f"- Người kiểm: {ai}; {len(chung)} câu chung ({SO_CHUNG} mỗi giọng) cùng kiểm độc lập.",
         f"- Lời gốc: cột `{phan['cot_loi']}` (PhoWhisper-large). Lỗi lời gốc = CER của lời gốc so với lời đã kiểm "
         "(cùng cách chuẩn hóa như CER của do_de_cuong.py).",
         f"- Kết quả: `{dich / 'metadata.tsv'}` (cột `text_kiem`, `kiem`). Câu loại, xung đột hoặc chưa làm có "
         "`text_kiem` trống và không vào phép đo.", "",
         "| Giọng | Câu | Đúng | Sửa | Loại | Xung đột | Chưa làm | Lỗi lời gốc (CER %) |", "|---|---|---|---|---|---|---|---|"]
    for s in sorted(bang):
        c = bang[s]
        tong.update(c)
        xs = loi_asr[s]
        L.append(f"| {ten.get(s, s)} | {sum(c.values())} | {c['dung']} | {c['sua']} | {c['loai']} | {c['xung_dot']} | "
                 f"{c['chua']} | {100 * sum(xs) / len(xs):.2f} |" if xs else f"| {ten.get(s, s)} | … | | | | | | |")
    tat = [x for xs in loi_asr.values() for x in xs]
    L.append(f"| **Tổng** | {sum(tong.values())} | {tong['dung']} | {tong['sua']} | {tong['loai']} | {tong['xung_dot']} | "
             f"{tong['chua']} | {100 * sum(tat) / max(1, len(tat)):.2f} |")
    if dong_y:
        cung_tt = sum((x["tt"] == "loai") == (y["tt"] == "loai") for _, x, y, _ in dong_y)
        cung_loi = sum(ok for *_, ok in dong_y)
        hai = [cer(x["text"], y["text"]) for _, x, y, _ in dong_y if x["tt"] != "loai" and y["tt"] != "loai"]
        L += ["", "## Đồng thuận giữa hai người kiểm (câu chung)", "",
              f"- {len(dong_y)} câu chung có kết quả của cả hai người.",
              f"- Cùng quyết định giữ hay loại: {cung_tt}/{len(dong_y)} ({100 * cung_tt / len(dong_y):.1f} %).",
              f"- Lời giống hệt sau chuẩn hóa (hoặc cùng loại): {cung_loi}/{len(dong_y)} "
              f"({100 * cung_loi / len(dong_y):.1f} %).",
              (f"- CER giữa lời của hai người (câu cả hai cùng giữ, lấy lời người 1 làm tham chiếu): "
               f"{100 * sum(hai) / len(hai):.2f} % trên {len(hai)} câu." if hai else "- Không có câu cả hai cùng giữ."),
              f"- Xung đột: {len(xung)} câu, {sum(1 for *_, c in xung if c)} đã chốt (`{out / 'xung_dot.tsv'}`)."]
    if loi:
        L += ["", "Chưa làm xong: " + "; ".join(loi)]
    (out / "bao_cao_kiem.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    con = sum(1 for *_, c in xung if not c)
    print(f"[XONG] {dich / 'metadata.tsv'}: giữ {tong['dung'] + tong['sua']} câu (sửa {tong['sua']}), loại "
          f"{tong['loai']}, xung đột chưa chốt {con}, chưa làm {tong['chua']}; báo cáo {out / 'bao_cao_kiem.md'}")
    if con:
        print(f"[CHÚ Ý] {con} câu chung hai người kiểm khác nhau: cùng nghe lại, điền cột chot trong "
              f"{out / 'xung_dot.tsv'} (1, 2, loai hoặc lời đúng), rồi chạy lại với --chot {out / 'xung_dot.tsv'}")


# ---------------------------------------------------------------- trang HTML
TRANG = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>Kiểm lời val Clean12 · __NGUOI__</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 16px;z-index:2}
header .hang{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#tien{flex:1;min-width:160px;height:8px;background:#e5e5e5;border-radius:4px;overflow:hidden}
#tien div{height:100%;background:#3a7d44;width:0}
main{max-width:900px;margin:0 auto;padding:12px 16px 80px}
.the{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 12px;margin:10px 0}
.the.dang{border-color:#2f6fb5;box-shadow:0 0 0 2px #2f6fb533}
.dau{display:flex;gap:10px;align-items:center;font-size:13px;color:#666}
.dau b{color:#222}
textarea{width:100%;box-sizing:border-box;font:16px/1.5 system-ui,sans-serif;padding:6px;margin:6px 0;resize:vertical}
audio{width:100%;height:34px}
button{font:14px system-ui;padding:4px 12px;border:1px solid #bbb;border-radius:5px;background:#fafafa;cursor:pointer}
button:hover{background:#eee}
.nhan{font-size:12px;padding:1px 8px;border-radius:10px;background:#eee}
.dung .nhan{background:#d7ecd9}.sua .nhan{background:#fbe7b5}.loai .nhan{background:#f3c6c6}
.loai textarea{text-decoration:line-through;color:#999}
details{font-size:14px;margin-top:6px}
kbd{border:1px solid #bbb;border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:12px}
</style></head><body>
<header><div class="hang"><b>Kiểm lời · __NGUOI__</b><span id="dem"></span><div id="tien"><div></div></div>
<button id="toi">Tới câu chưa làm</button><button id="tai">Tải kết quả</button>
<input type="file" id="nhap" accept=".json" hidden><button id="nhap_nut">Nhập kết quả</button>
<label><input type="checkbox" id="tu_phat" checked> Tự phát câu kế</label></div>
<details><summary>Cách làm (đọc trước khi bắt đầu)</summary><ul>
<li>Nghe từng câu, sửa ô chữ cho <b>đúng từng chữ nghe được</b>, kể cả từ đệm nói rõ ("à", "thì"). Số viết bằng chữ như
người đọc nói ("hai mươi"). Dấu câu không cần sửa (CER bỏ qua dấu câu).</li>
<li><b>Xong</b>: lời đã đúng (nếu đã sửa, trạng thái tự thành "sửa"). <b>Loại</b>: có nhạc hoặc tiếng người khác lấn át,
bị cắt chữ đầu/cuối, hoặc không nghe ra chữ. Không chắc thì Loại, đừng đoán.</li>
<li>Phím (khi không gõ trong ô chữ): <kbd>Space</kbd> phát/dừng, <kbd>Enter</kbd> Xong, <kbd>L</kbd> Loại,
<kbd>↑</kbd>/<kbd>↓</kbd> câu trước/sau, <kbd>E</kbd> sửa chữ. Trong ô chữ: <kbd>Ctrl</kbd>+<kbd>Enter</kbd> Xong,
<kbd>Esc</kbd> thoát ô.</li>
<li>Trang tự lưu trên trình duyệt này. Đổi máy: bấm Tải kết quả, sang máy kia bấm Nhập kết quả. Làm xong hết: Tải kết quả
và gửi file <code>ket_qua___NGUOI__.json</code>.</li></ul></details></header>
<main id="ds"></main>
<script>
const NGUOI = "__NGUOI__", MUC = __DATA__, KHOA = "kiem_loi_val_" + NGUOI;
const IDS = new Set(MUC.map(m => m.id));
const kq = JSON.parse(localStorage.getItem(KHOA) || "{}");
const chuan = s => (s || "").normalize("NFC").replace(/\s+/g, " ").trim();
let dang = 0;
const ds = document.getElementById("ds");
MUC.forEach((m, k) => {
  const d = document.createElement("div");
  d.className = "the"; d.id = "c" + k;
  d.innerHTML = `<div class="dau"><b>${k + 1}/${MUC.length}</b><span>${m.giong} · ${m.pc}</span>
    <span class="nhan">chưa làm</span><span style="flex:1"></span><code>${m.id}</code></div>
    <audio controls preload="none" src="wav/${m.id}.wav"></audio><textarea rows="2"></textarea>
    <div><button data-l="xong">Xong</button> <button data-l="loai">Loại</button>
    <button data-l="goc" title="Trả lại lời gốc">Lời gốc</button></div>`;
  const ta = d.querySelector("textarea"), au = d.querySelector("audio");
  ta.value = (kq[m.id] && kq[m.id].tt !== "loai") ? kq[m.id].text : m.text;
  au.addEventListener("play", () => {       // bấm phát thẳng trên thanh audio: câu này thành câu đang làm
    document.querySelectorAll("audio").forEach(x => { if (x !== au) x.pause(); });
    if (dang !== k) { document.getElementById("c" + dang).classList.remove("dang"); dang = k; d.classList.add("dang"); }
  });
  ta.addEventListener("focus", () => chon(k, false));
  ta.addEventListener("keydown", e => {
    if (e.key === "Enter" && e.ctrlKey) { e.preventDefault(); xong(k); }
    if (e.key === "Escape") { ta.blur(); }
  });
  d.addEventListener("click", e => {
    const l = e.target.dataset && e.target.dataset.l;
    if (l === "xong") xong(k); else if (l === "loai") loai(k);
    else if (l === "goc") { ta.value = m.text; delete kq[m.id]; luu(); ve(k); }
    else if (e.target.tagName !== "TEXTAREA" && e.target.tagName !== "AUDIO") chon(k, false);
  });
  ds.appendChild(d); ve(k);
});
function ve(k) {
  const m = MUC[k], d = document.getElementById("c" + k), r = kq[m.id];
  d.classList.remove("dung", "sua", "loai");
  if (r) d.classList.add(r.tt);
  d.querySelector(".nhan").textContent = r ? {dung: "đúng", sua: "đã sửa", loai: "loại"}[r.tt] : "chưa làm";
  const n = Object.keys(kq).filter(i => IDS.has(i)).length;
  document.getElementById("dem").textContent = `${n}/${MUC.length} câu`;
  document.querySelector("#tien div").style.width = (100 * n / MUC.length) + "%";
}
function luu() { localStorage.setItem(KHOA, JSON.stringify(kq)); }
function chon(k, phat) {
  if (k < 0 || k >= MUC.length) return;
  document.getElementById("c" + dang).classList.remove("dang");
  document.querySelectorAll("audio").forEach(a => a.pause());
  dang = k;
  const d = document.getElementById("c" + k);
  d.classList.add("dang");
  d.scrollIntoView({block: "center", behavior: "smooth"});
  if (phat) { const a = d.querySelector("audio"); a.currentTime = 0; a.play().catch(() => {}); }
}
function tiep(k) {
  const ke = MUC.findIndex((m, j) => j > k && !kq[m.id]);
  chon(ke >= 0 ? ke : Math.min(k + 1, MUC.length - 1), document.getElementById("tu_phat").checked);
}
function xong(k) {
  const m = MUC[k], ta = document.getElementById("c" + k).querySelector("textarea");
  const t = chuan(ta.value);
  if (!t) { alert("Ô chữ trống: bấm Loại nếu không nghe ra chữ."); return; }
  kq[m.id] = {tt: t === chuan(m.text) ? "dung" : "sua", text: t};
  luu(); ve(k); ta.blur(); tiep(k);
}
function loai(k) {
  const m = MUC[k];
  kq[m.id] = {tt: "loai", text: ""};
  luu(); ve(k); document.getElementById("c" + k).querySelector("textarea").blur(); tiep(k);
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
  if (e.target.tagName === "AUDIO" && e.key === " ") return;      // thanh audio tự xử lý Space
  const a = document.getElementById("c" + dang).querySelector("audio");
  if (e.key === " ") { e.preventDefault(); a.paused ? a.play().catch(() => {}) : a.pause(); }
  else if (e.key === "Enter") { e.preventDefault(); xong(dang); }
  else if (e.key === "l" || e.key === "L") { e.preventDefault(); loai(dang); }
  else if (e.key === "ArrowDown") { e.preventDefault(); chon(dang + 1, document.getElementById("tu_phat").checked); }
  else if (e.key === "ArrowUp") { e.preventDefault(); chon(dang - 1, false); }
  else if (e.key === "e" || e.key === "E") {
    e.preventDefault(); const ta = document.getElementById("c" + dang).querySelector("textarea");
    ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
  }
});
document.getElementById("toi").onclick = () => {
  const k = MUC.findIndex(m => !kq[m.id]);
  if (k < 0) alert("Đã làm hết. Bấm Tải kết quả."); else chon(k, false);
};
document.getElementById("tai").onclick = () => {
  const n = MUC.filter(m => kq[m.id]).length;
  const goi = {nguoi: NGUOI, luc: new Date().toISOString(), so_cau: MUC.length, da_lam: n,
               ket_qua: Object.fromEntries(MUC.filter(m => kq[m.id]).map(m => [m.id, kq[m.id]]))};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(goi, null, 1)], {type: "application/json"}));
  a.download = `ket_qua_${NGUOI}.json`; a.click();
  if (n < MUC.length) alert(`Đã tải ${n}/${MUC.length} câu. Làm tiếp được, tải lại khi xong.`);
};
document.getElementById("nhap_nut").onclick = () => document.getElementById("nhap").click();
document.getElementById("nhap").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const d = JSON.parse(await f.text());
  if (d.nguoi !== NGUOI) { alert(`File của ${d.nguoi}, không phải của ${NGUOI}.`); return; }
  Object.assign(kq, d.ket_qua || {}); luu();
  MUC.forEach((m, k) => {
    const r = kq[m.id];
    if (r && r.tt !== "loai") document.getElementById("c" + k).querySelector("textarea").value = r.text;
    ve(k);
  });
  alert("Đã nhập " + Object.keys(d.ket_qua || {}).length + " câu.");
};
chon(Math.max(0, MUC.findIndex(m => !kq[m.id])), false);
</script></body></html>
"""


# ---------------------------------------------------------------- tự kiểm
def tu_kiem() -> None:
    import soundfile as sf
    import numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="kiem_loi_"))
    data = tmp / "clean12"
    (data / "wavs").mkdir(parents=True)
    cot = ["id", "spk", "ten", "phong_cach", "split", "rel", "text", "text_dau"]
    rows = []
    for s, pc in [(50, "podcast"), (51, "podcast"), (52, "xianxia"), (53, "xianxia")]:
        for j in range(8):
            i = f"{s}x{j:02d}"
            rel = f"{pc}/v{s}/{i}.wav"
            (data / "wavs" / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(data / "wavs" / rel, np.zeros(2205, dtype=np.float32), 22050)
            rows.append({"id": i, "spk": str(s), "ten": f"v{s}", "phong_cach": pc, "split": "val" if j < 6 else "train",
                         "rel": rel, "text": f"câu số {j} của giọng {s}", "text_dau": f"câu số {j} của giọng {s}."})
    with (data / "metadata.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, cot, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    out, dich = tmp / "kiem", tmp / "clean12_kiem"
    ns = argparse.Namespace(data=str(data), out=str(out), nguoi=["A", "B"], seed=SEED, cot_loi=COT_LOI)
    lenh_trang(ns)
    phan = json.loads((out / "phan_cong.json").read_text(encoding="utf-8"))
    assert phan["giong"] == {"A": [50, 52], "B": [51, 53]}, phan["giong"]
    assert len(phan["chung"]) == 4 * SO_CHUNG and len(phan["cau"]["A"]) == 12 + 8 and len(phan["cau"]["B"]) == 20
    assert len(list((out / "wav").glob("*.wav"))) == 24
    trang = (out / "A.html").read_text(encoding="utf-8")
    assert "__DATA__" not in trang and "câu số 0 của giọng 50." in trang
    val = {r["id"]: r for r in rows if r["split"] == "val"}
    chung = phan["chung"]

    def ket(n, sua_chung):
        kq = {}
        rieng = next(i for i in phan["cau"][n] if i not in chung)        # câu riêng đầu tiên: sửa một chữ
        for i in phan["cau"][n]:
            if i == chung[0]:
                kq[i] = {"tt": "loai", "text": ""} if n == "A" else {"tt": "dung", "text": val[i]["text_dau"]}
            elif i == chung[1] and sua_chung:
                kq[i] = {"tt": "sua", "text": "câu khác hẳn"}
            elif i == chung[2]:
                kq[i] = {"tt": "dung", "text": val[i]["text_dau"].rstrip(".")}       # chỉ khác dấu câu: vẫn đồng ý
            elif i == rieng:
                kq[i] = {"tt": "sua", "text": val[i]["text_dau"].replace("câu", "cầu")}
            else:
                kq[i] = {"tt": "dung", "text": val[i]["text_dau"]}
        (out / f"ket_qua_{n}.json").write_text(json.dumps({"nguoi": n, "ket_qua": kq}, ensure_ascii=False),
                                               encoding="utf-8")
    ket("A", False)
    ket("B", True)
    ns2 = argparse.Namespace(out=str(out), data=None, ket_qua=None, chot=None, dich=str(dich), cho_phep_thieu=False)
    lenh_ap_dung(ns2)
    with (dich / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        m = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    assert len(m) == len(rows) and all(m[i]["kiem"] == "" for i in m if i not in val)
    assert m[chung[0]]["kiem"] == "xung_dot" and m[chung[0]]["text_kiem"] == ""      # loại / giữ: xung đột
    assert m[chung[1]]["kiem"] == "xung_dot"                                          # lời khác: xung đột
    assert m[chung[2]]["kiem"] == "dung" and m[chung[2]]["text_kiem"]                 # chỉ khác dấu câu: đồng ý
    sua = [i for i in m if m[i]["kiem"] == "sua"]
    assert len(sua) == 2 and all("cầu" in m[i]["text_kiem"] for i in sua), sua
    bc = (out / "bao_cao_kiem.md").read_text(encoding="utf-8")
    assert "Xung đột: 2 câu" in bc and "Lỗi lời gốc" in bc, bc
    with (out / "xung_dot.tsv").open(encoding="utf-8", newline="") as fh:
        xd = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert {r["id"] for r in xd} == {chung[0], chung[1]}
    for r in xd:
        r["chot"] = "loai" if r["id"] == chung[0] else "câu đã chốt"
    with (out / "xung_dot.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(xd[0]), delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
        w.writeheader()
        w.writerows(xd)
    ns2.chot = str(out / "xung_dot.tsv")
    lenh_ap_dung(ns2)
    with (dich / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        m = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
    assert m[chung[0]]["kiem"] == "loai" and m[chung[1]]["text_kiem"] == "câu đã chốt"
    # thiếu câu: dừng, trừ khi --cho-phep-thieu
    d = json.loads((out / "ket_qua_B.json").read_text(encoding="utf-8"))
    d["ket_qua"].pop(phan["cau"]["B"][-1])
    (out / "ket_qua_B.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    try:
        lenh_ap_dung(ns2)
        raise AssertionError("thiếu câu mà không dừng")
    except SystemExit as e:
        assert "chưa làm" in str(e)
    ns2.cho_phep_thieu = True
    lenh_ap_dung(ns2)
    shutil.rmtree(tmp, ignore_errors=True)
    print("[ĐẠT] kiem_loi_val: chia giọng, câu chung, trang, gộp kết quả, xung đột, chốt, thiếu câu")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tu-kiem", action="store_true", help="Kiểm thử trên dữ liệu giả rồi thoát")
    sub = ap.add_subparsers(dest="lenh")
    t = sub.add_parser("trang", help="Tạo trang kiểm lời cho hai người")
    t.add_argument("--nguoi", nargs=2, required=True, metavar=("NGUOI_1", "NGUOI_2"))
    t.add_argument("--data", default=str(DATA))
    t.add_argument("--out", default=str(OUT))
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--cot-loi", default=COT_LOI)
    d = sub.add_parser("ap_dung", help="Gộp kết quả hai người -> metadata có text_kiem, báo cáo, xung đột")
    d.add_argument("--out", default=str(OUT))
    d.add_argument("--data", default=None, help="Mặc định: đường dẫn ghi trong phan_cong.json")
    d.add_argument("--ket-qua", nargs="+", default=None, help="Mặc định: <out>/ket_qua_*.json")
    d.add_argument("--chot", default=None, help="xung_dot.tsv đã điền cột chot")
    d.add_argument("--dich", default=str(DICH))
    d.add_argument("--cho-phep-thieu", action="store_true")
    a = ap.parse_args()
    if a.tu_kiem:
        tu_kiem()
    elif a.lenh == "trang":
        lenh_trang(a)
    elif a.lenh == "ap_dung":
        lenh_ap_dung(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

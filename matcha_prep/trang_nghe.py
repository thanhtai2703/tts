#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trang nghe mù dùng chung cho các luật của docs/KE_HOACH_KHOA_LUAN.md mục 3.7 (không cần GPU, chỉ tạo file):

  tao_trang_ab(...)    A/B mù: mỗi cặp cùng một câu, thứ tự ngẫu nhiên; chọn bản tốt hơn và đánh dấu lỗi từng bản (các ô do
                       trang quy định, vd. kéo dài, ngắt sai, dính chữ, đều đều, rè). Hết bài trang tính theo luật: áp dụng
                       khi bản mới thắng nhiều hơn thua VÀ không bị đánh dấu các ô "dau_luat" nhiều hơn bản đang dùng; cho tải
                       CSV ket_qua_<ma>.csv (giai_doan_a.py quyet đọc file này).
  tao_trang_cham(...)  chấm từng mẫu: tự nhiên / chấp nhận được / không tự nhiên; đạt khi số mẫu tự nhiên hoặc chấp nhận được
                       >= nguong; CSV ket_qua_<ma>.csv.
  tao_trang_kiem_cat(...) nghe kiểm đoạn cắt (cat_doan_ngan.py): Ổn / Có lỗi kèm ô cắt vào tiếng đầu, cuối, thừa thiếu chữ,
                       audio mẫu lẫn câu của đoạn; đạt khi không đoạn nào bị đánh ô lỗi; CSV ket_qua_<ma>.csv.
  tao_muc_luc(...)     index.html liệt kê các trang theo thứ tự nghe.
Câu trả lời giữ trong trình duyệt (localStorage, khóa theo mã trang và danh sách câu) nếu tải lại trang. Tải cả thư mục về máy rồi mở index.html (Drive không
chạy được trang).
"""
import html
import json
import random
import shutil
from pathlib import Path

CSS = """:root{--nen:#f7f7f5;--the:#ffffff;--chu:#1d1d1b;--phu:#5f5e5a;--vien:#dcdbd5;--nhan:#2f6fde;--tot:#1f8a4c;--xau:#c2410c}
@media (prefers-color-scheme:dark){:root{--nen:#151514;--the:#1f1f1d;--chu:#ecebe6;--phu:#a3a29c;--vien:#3a3936;--nhan:#7aa7ff;--tot:#5cc98a;--xau:#fb923c}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.5rem;margin:0 0 4px}p.phu{color:var(--phu);margin:0 0 16px}
.the{background:var(--the);border:1px solid var(--vien);border-radius:10px;padding:16px;margin:0 0 14px}
.dau{display:flex;justify-content:space-between;gap:8px;color:var(--phu);font-size:.875rem;margin-bottom:6px}
.cau{margin:0 0 12px}.ab{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:600px){.ab{grid-template-columns:1fr}}
.ab>div{border:1px solid var(--vien);border-radius:8px;padding:10px}.ab b{display:block;margin-bottom:6px}audio{width:100%}
label{display:inline-flex;align-items:center;gap:6px;margin:8px 14px 0 0;cursor:pointer}
.chon{margin-top:10px;padding-top:10px;border-top:1px solid var(--vien)}.nho{font-size:.875rem;color:var(--phu)}
button{font:inherit;padding:10px 18px;border-radius:8px;border:1px solid var(--nhan);background:var(--nhan);color:#fff;cursor:pointer}
button.phu{background:transparent;color:var(--nhan)}#ket_qua{display:none}table{border-collapse:collapse;width:100%;margin:8px 0}
td,th{border-bottom:1px solid var(--vien);padding:6px 8px;text-align:left}.so{font-variant-numeric:tabular-nums}
.tien{position:sticky;top:0;background:var(--nen);padding:8px 0;z-index:1;color:var(--phu);font-size:.875rem}
mark{background:transparent;color:var(--nhan);font-weight:600}a{color:var(--nhan)}"""

JS_CHUNG = r"""
let tl = {};
try { tl = JSON.parse(localStorage.getItem(KHOA) || "{}"); } catch (e) { tl = {}; }
function luu() { try { localStorage.setItem(KHOA, JSON.stringify(tl)); } catch (e) {} }
function taiCSV(dong, ten) {
  const blob = new Blob(["﻿" + dong.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n")],
                        {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = ten; a.click();
}
document.getElementById("xoa").addEventListener("click", () => {
  if (!confirm("Xóa mọi câu trả lời của trang này?")) return; tl = {}; luu(); location.reload();
});
"""

TRANG_AB = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><style>__CSS__</style></head><body><main>
<h1>__TITLE__</h1>
<p class="phu">__MO_TA__</p>
<p class="phu">Mỗi cặp là cùng một câu, hai bản theo thứ tự ngẫu nhiên. Nghe cả hai, chọn bản <b>tự nhiên, dễ nghe hơn</b> (hoặc
như nhau), và đánh dấu lỗi nghe thấy ở từng bản. Nên đeo tai nghe. Câu trả lời được giữ lại nếu tải lại trang.</p>
<div class="tien" id="tien"></div><div id="ds"></div>
<p><button id="xem">Xem kết quả</button> <button class="phu" id="xoa">Làm lại từ đầu</button></p>
<section id="ket_qua" class="the"></section>
<script>
const DATA = __DATA__, CFG = __CFG__;
const KHOA = "nghe_" + CFG.ma + "_" + DATA.map(d => d.cau + ":" + d.a).join(",");   // trang đổi câu -> câu trả lời mới
__JS_CHUNG__
const ds = document.getElementById("ds");
const ten_o = d => "o" + d.replace(/\W/g, "_");
for (const d of DATA) {
  const t = tl[d.n] || {};
  const el = document.createElement("div"); el.className = "the";
  const o = ab => CFG.dau.map(x => `<label><input type="checkbox" data-ab="${ab}" data-dau="${x}"> ${x}</label>`).join("");
  el.innerHTML = `<div class="dau"><span>Cặp ${d.n} / ${DATA.length}</span><span>giọng ${d.giong}</span></div>
    <p class="cau"></p>
    <div class="ab"><div><b>A</b><audio controls preload="none" src="wav/${String(d.n).padStart(2,"0")}a.wav"></audio>
      <div class="nho">${o("a")}</div></div>
      <div><b>B</b><audio controls preload="none" src="wav/${String(d.n).padStart(2,"0")}b.wav"></audio>
      <div class="nho">${o("b")}</div></div></div>
    <div class="chon"><label><input type="radio" name="c${d.n}" value="a"> A tốt hơn</label>
      <label><input type="radio" name="c${d.n}" value="="> Như nhau</label>
      <label><input type="radio" name="c${d.n}" value="b"> B tốt hơn</label></div>`;
  el.querySelector(".cau").textContent = d.text;
  for (const r of el.querySelectorAll("input[type=radio]")) {
    if (t.chon === r.value) r.checked = true;
    r.addEventListener("change", () => { tl[d.n] = Object.assign(tl[d.n] || {}, {chon: r.value}); luu(); tien(); });
  }
  for (const c of el.querySelectorAll("input[type=checkbox]")) {
    const k = c.dataset.ab + "|" + c.dataset.dau;
    if ((t.dau || {})[k]) c.checked = true;
    c.addEventListener("change", () => {
      const u = tl[d.n] = Object.assign(tl[d.n] || {}, {}); u.dau = Object.assign(u.dau || {}, {[k]: c.checked}); luu(); });
  }
  el.querySelectorAll("audio").forEach(a => a.addEventListener("play",
    () => document.querySelectorAll("audio").forEach(x => { if (x !== a) x.pause(); })));
  ds.appendChild(el);
}
function tien() { const n = DATA.filter(d => (tl[d.n] || {}).chon).length;
  document.getElementById("tien").textContent = `Đã chọn ${n} / ${DATA.length} cặp`; }
tien();
function nhiThuc(k, n) {
  if (n === 0) return 1; let c = 1, s = 0; const p = [];
  for (let i = 0; i <= n; i++) { p.push(c); c = c * (n - i) / (i + 1); }
  const m = Math.min(k, n - k); for (let i = 0; i <= m; i++) s += p[i];
  return Math.min(1, 2 * s / Math.pow(2, n));
}
document.getElementById("xem").addEventListener("click", () => {
  const thieu = DATA.filter(d => !(tl[d.n] || {}).chon).map(d => d.n);
  if (thieu.length && !confirm(`Còn ${thieu.length} cặp chưa chọn (${thieu.join(", ")}). Vẫn xem kết quả?`)) return;
  const dem = {moi: 0, cu: 0, hoa: 0}, dau = {moi: {}, cu: {}}, theo = {};
  for (const x of CFG.dau) { dau.moi[x] = 0; dau.cu[x] = 0; }
  const dong = [["cap", "giong", "cau", "a_la", "chon", "thang", ...CFG.dau.map(x => "moi:" + x), ...CFG.dau.map(x => "cu:" + x)]];
  for (const d of DATA) {
    const t = tl[d.n] || {}; if (!t.chon) continue;
    const la = {a: d.a, b: d.a === "moi" ? "cu" : "moi"};
    const thang = t.chon === "=" ? "hoa" : la[t.chon];
    dem[thang]++; const g = theo[d.giong] = theo[d.giong] || {moi: 0, cu: 0, hoa: 0}; g[thang]++;
    const ab_moi = d.a === "moi" ? "a" : "b", ab_cu = ab_moi === "a" ? "b" : "a";
    const dm = CFG.dau.map(x => !!(t.dau || {})[ab_moi + "|" + x]), dc = CFG.dau.map(x => !!(t.dau || {})[ab_cu + "|" + x]);
    CFG.dau.forEach((x, i) => { dau.moi[x] += dm[i]; dau.cu[x] += dc[i]; });
    dong.push([d.n, d.giong, d.cau, d.a, t.chon, thang, ...dm.map(Number), ...dc.map(Number)]);
  }
  const p = nhiThuc(dem.moi, dem.moi + dem.cu);
  const vi_pham = CFG.dau_luat.filter(x => dau.moi[x] > dau.cu[x]);
  const ap = dem.moi > dem.cu && vi_pham.length === 0;
  const kq = document.getElementById("ket_qua"); kq.style.display = "block";
  kq.innerHTML = `<h2>Kết quả</h2>
    <table><tr><th></th><th>${CFG.ten_moi}</th><th>${CFG.ten_cu}</th><th>như nhau</th></tr>
    <tr><td>số cặp thắng</td><td class="so">${dem.moi}</td><td class="so">${dem.cu}</td><td class="so">${dem.hoa}</td></tr>
    ${CFG.dau.map(x => `<tr><td>bị đánh dấu "${x}"</td><td class="so">${dau.moi[x]}</td><td class="so">${dau.cu[x]}</td><td></td></tr>`).join("")}</table>
    <table><tr><th>giọng</th><th>${CFG.ten_moi} thắng</th><th>${CFG.ten_cu} thắng</th><th>như nhau</th></tr>
    ${Object.entries(theo).map(([g, v]) => `<tr><td>${g}</td><td class="so">${v.moi}</td><td class="so">${v.cu}</td><td class="so">${v.hoa}</td></tr>`).join("")}</table>
    <p>Kiểm định dấu (bỏ cặp như nhau): p = ${p.toFixed(3)}.</p>
    <p><b>Theo luật: ${ap ? "ÁP DỤNG " + CFG.ten_moi : "GIỮ " + CFG.ten_cu}.</b> (${CFG.luat}${vi_pham.length ? "; bị đánh dấu nhiều hơn: " + vi_pham.join(", ") : ""})</p>
    <p><button id="tai">Tải CSV (ket_qua_${CFG.ma}.csv)</button></p>`;
  document.getElementById("tai").addEventListener("click", () => taiCSV(dong, `ket_qua_${CFG.ma}.csv`));
  kq.scrollIntoView({behavior: "smooth"});
});
</script></main></body></html>
"""

TRANG_CHAM = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><style>__CSS__</style></head><body><main>
<h1>__TITLE__</h1>
<p class="phu">__MO_TA__</p>
<div class="tien" id="tien"></div><div id="ds"></div>
<p><button id="xem">Xem kết quả</button> <button class="phu" id="xoa">Làm lại từ đầu</button></p>
<section id="ket_qua" class="the"></section>
<script>
const DATA = __DATA__, CFG = __CFG__;
const KHOA = "cham_" + CFG.ma + "_" + DATA.map(d => d.cau).join(",");
__JS_CHUNG__
const MUC = [["tu_nhien", "Tự nhiên"], ["chap_nhan", "Chấp nhận được"], ["khong", "Không tự nhiên"]];
const ds = document.getElementById("ds");
for (const d of DATA) {
  const t = tl[d.n] || {};
  const el = document.createElement("div"); el.className = "the";
  el.innerHTML = `<div class="dau"><span>Mẫu ${d.n} / ${DATA.length}</span><span>giọng ${d.giong}</span></div>
    <p class="cau"></p><p class="nho"></p>
    <audio controls preload="none" src="wav/${String(d.n).padStart(2,"0")}.wav"></audio>
    <div class="chon">${MUC.map(([v, n]) => `<label><input type="radio" name="c${d.n}" value="${v}"> ${n}</label>`).join("")}</div>`;
  el.querySelector(".cau").innerHTML = d.text_html;
  el.querySelector(".nho").textContent = d.the;
  for (const r of el.querySelectorAll("input[type=radio]")) {
    if (t.chon === r.value) r.checked = true;
    r.addEventListener("change", () => { tl[d.n] = {chon: r.value}; luu(); tien(); });
  }
  el.querySelector("audio").addEventListener("play", e =>
    document.querySelectorAll("audio").forEach(x => { if (x !== e.target) x.pause(); }));
  ds.appendChild(el);
}
function tien() { const n = DATA.filter(d => (tl[d.n] || {}).chon).length;
  document.getElementById("tien").textContent = `Đã chấm ${n} / ${DATA.length} mẫu`; }
tien();
document.getElementById("xem").addEventListener("click", () => {
  const dem = {tu_nhien: 0, chap_nhan: 0, khong: 0};
  const dong = [["mau", "giong", "cau", "the", "cham"]];
  for (const d of DATA) { const c = (tl[d.n] || {}).chon; if (!c) continue; dem[c]++; dong.push([d.n, d.giong, d.cau, d.the, c]); }
  const tot = dem.tu_nhien + dem.chap_nhan, dat = tot >= CFG.nguong;
  const kq = document.getElementById("ket_qua"); kq.style.display = "block";
  kq.innerHTML = `<h2>Kết quả</h2><table><tr><th>Tự nhiên</th><th>Chấp nhận được</th><th>Không tự nhiên</th></tr>
    <tr><td class="so">${dem.tu_nhien}</td><td class="so">${dem.chap_nhan}</td><td class="so">${dem.khong}</td></tr></table>
    <p><b>Theo luật: ${dat ? "ĐẠT" : "CHƯA ĐẠT"}</b> (${tot} / ${DATA.length} mẫu tự nhiên hoặc chấp nhận được; cần ít nhất ${CFG.nguong}).</p>
    <p><button id="tai">Tải CSV (ket_qua_${CFG.ma}.csv)</button></p>`;
  document.getElementById("tai").addEventListener("click", () => taiCSV(dong, `ket_qua_${CFG.ma}.csv`));
  kq.scrollIntoView({behavior: "smooth"});
});
</script></main></body></html>
"""

TRANG_KIEM_CAT = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><style>__CSS__ .loi{margin-top:4px}.loi.tat{opacity:.45}.ghi{flex:1;min-width:0;font:inherit;padding:4px 6px}
details{margin-top:10px}summary{cursor:pointer}.vung{margin-top:10px}</style></head><body><main>
<h1>__TITLE__</h1>
<p class="phu">__MO_TA__</p>
<div class="tien" id="tien"></div><div id="ds"></div>
<p><button id="xem">Xem kết quả</button> <button class="phu" id="xoa">Làm lại từ đầu</button></p>
<section id="ket_qua" class="the"></section>
<script>
const DATA = __DATA__, CFG = __CFG__;
const KHOA = "kiem_" + CFG.ma + "_" + DATA.map(d => d.cau).join(",");
__JS_CHUNG__
const ds = document.getElementById("ds");
for (const d of DATA) {
  const t = tl[d.n] || (tl[d.n] = {});
  const so = String(d.n).padStart(2, "0");
  const el = document.createElement("div"); el.className = "the";
  el.innerHTML = `<div class="dau"><span>Đoạn ${d.n} / ${DATA.length}</span><span>giọng ${d.giong}</span></div>
    <p class="cau"></p><audio controls preload="none" src="wav/${so}d.wav"></audio>
    <div class="vung"><span class="nho">Audio mẫu: ví dụ 3 s trong phần còn lại của clip gốc (lúc train cắt ngẫu nhiên trong
    cùng phần này)</span><audio controls preload="none" src="wav/${so}m.wav"></audio></div>
    <details><summary class="nho">Clip gốc, phần được cắt tô màu</summary><p class="nguon"></p>
    <audio controls preload="none" src="wav/${so}g.wav"></audio></details>
    <p class="nho thong"></p>
    <div class="chon"><label><input type="radio" name="c${d.n}" value="on"> Ổn</label>
      <label><input type="radio" name="c${d.n}" value="loi"> Có lỗi</label>
      <div class="loi">${CFG.loi.map(([k, n]) => `<label><input type="checkbox" value="${k}"> ${n}</label>`).join("")}
      <label style="display:flex;width:100%">Ghi chú <input type="text" class="ghi"></label></div></div>`;
  el.querySelector(".cau").innerHTML = d.text_html;
  el.querySelector(".nguon").innerHTML = d.nguon_html;
  el.querySelector(".thong").textContent = d.the;
  const loi = el.querySelector(".loi"), hop = [...loi.querySelectorAll("input[type=checkbox]")], ghi = loi.querySelector(".ghi");
  function ve() { const bat = t.chon === "loi"; loi.classList.toggle("tat", !bat); hop.forEach(h => h.disabled = !bat); }
  for (const r of el.querySelectorAll("input[type=radio]")) {
    if (t.chon === r.value) r.checked = true;
    r.addEventListener("change", () => { t.chon = r.value; if (r.value === "on") { t.loi = []; hop.forEach(h => h.checked = false); }
      luu(); ve(); tien(); });
  }
  for (const h of hop) {
    h.checked = (t.loi || []).includes(h.value);
    h.addEventListener("change", () => { t.loi = hop.filter(x => x.checked).map(x => x.value); luu(); });
  }
  ghi.value = t.ghi || ""; ghi.addEventListener("input", () => { t.ghi = ghi.value; luu(); });
  ve();
  for (const a of el.querySelectorAll("audio")) a.addEventListener("play", e =>
    document.querySelectorAll("audio").forEach(x => { if (x !== e.target) x.pause(); }));
  ds.appendChild(el);
}
function tien() { const n = DATA.filter(d => (tl[d.n] || {}).chon).length;
  document.getElementById("tien").textContent = `Đã nghe ${n} / ${DATA.length} đoạn`; }
tien();
document.getElementById("xem").addEventListener("click", () => {
  const dem = Object.fromEntries(CFG.loi.map(([k]) => [k, 0]));
  const dong = [["doan", "giong", "id", "chon", ...CFG.loi.map(([k]) => k), "ghi_chu"]];
  let xong = 0, on = 0, khac = 0, hong = 0;
  for (const d of DATA) {
    const t = tl[d.n] || {}; if (!t.chon) continue; xong++;
    const l = t.chon === "loi" ? (t.loi || []) : [];
    if (t.chon === "on") on++; else if (!l.length) khac++;
    if (l.length) hong++;
    l.forEach(k => dem[k]++);
    dong.push([d.n, d.giong, d.cau, t.chon, ...CFG.loi.map(([k]) => l.includes(k) ? 1 : 0), t.ghi || ""]);
  }
  const dat = xong === DATA.length && hong === 0;
  const kq = document.getElementById("ket_qua"); kq.style.display = "block";
  kq.innerHTML = `<h2>Kết quả</h2><table><tr><th>Đã nghe</th><th>Ổn</th>${CFG.loi.map(([, n]) => `<th>${n}</th>`).join("")}
    <th>Có lỗi, không đánh ô nào</th></tr><tr><td class="so">${xong}</td><td class="so">${on}</td>
    ${CFG.loi.map(([k]) => `<td class="so">${dem[k]}</td>`).join("")}<td class="so">${khac}</td></tr></table>
    <p><b>Theo luật: ${dat ? "ĐẠT" : (xong < DATA.length ? "CHƯA NGHE HẾT" : "CHƯA ĐẠT")}</b> (${CFG.luat}).</p>
    <p><button id="tai">Tải CSV (ket_qua_${CFG.ma}.csv)</button></p>`;
  document.getElementById("tai").addEventListener("click", () => taiCSV(dong, `ket_qua_${CFG.ma}.csv`));
  kq.scrollIntoView({behavior: "smooth"});
});
</script></main></body></html>
"""


def _ghi(trang: str, out: Path, tieu_de: str, mo_ta: str, data, cfg) -> None:
    (out / "index.html").write_text(
        trang.replace("__CSS__", CSS).replace("__JS_CHUNG__", JS_CHUNG).replace("__TITLE__", html.escape(tieu_de))
        .replace("__MO_TA__", mo_ta).replace("__DATA__", json.dumps(data, ensure_ascii=False))
        .replace("__CFG__", json.dumps(cfg, ensure_ascii=False)), encoding="utf-8")


def tao_trang_ab(out: Path, cap: list[dict], ma: str, tieu_de: str, mo_ta: str, ten_moi: str, ten_cu: str,
                 dau: list[str], dau_luat: list[str], seed: int = 0) -> int:
    """cap: [{"giong", "cau", "text", "wav_moi", "wav_cu"}]. Trộn thứ tự cặp và vị trí A/B (seed). Trả về số cặp."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    rng = random.Random(seed)
    cap = cap[:]
    rng.shuffle(cap)
    data = []
    for n, c in enumerate(cap, 1):
        a_moi = rng.random() < 0.5
        for ab, src in (("a", c["wav_moi"] if a_moi else c["wav_cu"]), ("b", c["wav_cu"] if a_moi else c["wav_moi"])):
            shutil.copy2(src, out / "wav" / f"{n:02d}{ab}.wav")
        data.append({"n": n, "giong": c["giong"], "cau": c["cau"], "text": c["text"], "a": "moi" if a_moi else "cu"})
    luat = (f"áp dụng khi {ten_moi} thắng nhiều hơn thua" + (" và không bị đánh dấu " + ", ".join(f'"{x}"' for x in dau_luat)
                                                            + " nhiều hơn" if dau_luat else ""))
    cfg = {"ma": ma, "dau": dau, "dau_luat": dau_luat, "ten_moi": ten_moi, "ten_cu": ten_cu, "luat": luat}
    (out / "dap_an.json").write_text(json.dumps({"cfg": cfg, "cap": data, "nguon": [
        {"n": d["n"], "moi": str(c["wav_moi"]), "cu": str(c["wav_cu"])} for d, c in zip(data, cap)]}, ensure_ascii=False,
        indent=1), encoding="utf-8")
    _ghi(TRANG_AB, out, tieu_de, mo_ta, data, cfg)
    return len(data)


def tao_trang_cham(out: Path, muc: list[dict], ma: str, tieu_de: str, mo_ta: str, nguong: int, seed: int = 0) -> int:
    """muc: [{"giong", "cau", "text_html", "the", "wav"}]. Trả về số mẫu."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    rng = random.Random(seed)
    muc = muc[:]
    rng.shuffle(muc)
    data = []
    for n, m in enumerate(muc, 1):
        shutil.copy2(m["wav"], out / "wav" / f"{n:02d}.wav")
        data.append({"n": n, "giong": m["giong"], "cau": m["cau"], "text_html": m["text_html"], "the": m["the"]})
    cfg = {"ma": ma, "nguong": nguong}
    (out / "dap_an.json").write_text(json.dumps({"cfg": cfg, "muc": data}, ensure_ascii=False, indent=1), encoding="utf-8")
    _ghi(TRANG_CHAM, out, tieu_de, mo_ta, data, cfg)
    return len(data)


LOI_CAT = [["cat_dau", "Cắt vào tiếng ở đầu"], ["cat_cuoi", "Cắt vào tiếng ở cuối"],
           ["thua_thieu", "Thừa hoặc thiếu chữ so với văn bản"], ["am_lan", "Audio mẫu có câu của đoạn"]]


def tao_trang_kiem_cat(out: Path, muc: list[dict], ma: str, tieu_de: str, mo_ta: str) -> int:
    """Nghe kiểm đoạn cắt (không mù, giữ thứ tự): mỗi mục chọn Ổn / Có lỗi, có lỗi thì đánh các ô LOI_CAT và ghi chú. Đạt khi
    đã nghe hết và không đoạn nào bị đánh ô lỗi nào. muc: [{"giong", "cau", "text_html", "nguon_html", "the", "wav" (đoạn),
    "wav_am" (ví dụ audio mẫu), "wav_goc" (clip gốc)}]. Trả về số mục."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    data = []
    for n, m in enumerate(muc, 1):
        for duoi, k in (("d", "wav"), ("m", "wav_am"), ("g", "wav_goc")):
            shutil.copy2(m[k], out / "wav" / f"{n:02d}{duoi}.wav")
        data.append({"n": n, "giong": m["giong"], "cau": m["cau"], "text_html": m["text_html"], "nguon_html": m["nguon_html"],
                     "the": m["the"]})
    cfg = {"ma": ma, "loi": LOI_CAT, "luat": "đạt khi đã nghe hết và không đoạn nào bị đánh ô lỗi nào; chọn Có lỗi mà "
                                            "không đánh ô nào thì không tính là lỗi cắt, ghi chú để xem lại"}
    (out / "dap_an.json").write_text(json.dumps({"cfg": cfg, "muc": data}, ensure_ascii=False, indent=1), encoding="utf-8")
    _ghi(TRANG_KIEM_CAT, out, tieu_de, mo_ta, data, cfg)
    return len(data)


def tao_muc_luc(out: Path, tieu_de: str, mo_dau: str, nhom: list[tuple[str, list[tuple[str, str, str]]]]) -> None:
    """nhom: [(tên nhóm, [(đường dẫn tương đối tới thư mục trang, tên trang, ghi chú)])]."""
    phan = []
    for ten, ds in nhom:
        li = "".join(f'<li><a href="{html.escape(p)}/index.html">{html.escape(t)}</a> <span class="nho">{html.escape(g)}</span></li>'
                     for p, t, g in ds)
        phan.append(f'<section class="the"><h2>{html.escape(ten)}</h2><ol>{li}</ol></section>')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "index.html").write_text(
        f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
        f'initial-scale=1"><title>{html.escape(tieu_de)}</title><style>{CSS}</style></head><body><main>'
        f'<h1>{html.escape(tieu_de)}</h1><p class="phu">{mo_dau}</p>{"".join(phan)}</main></body></html>', encoding="utf-8")

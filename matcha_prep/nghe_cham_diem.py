#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trang chấm điểm chất lượng (không mù, không cần GPU): mỗi dòng là một câu val, nghe bản THẬT rồi bản SINH (cấu hình web),
cho điểm 1–5 cả hai và đánh dấu loại lỗi của bản sinh. Bản thật là mốc: lỗi nào bản thật cũng có thì không phải do mô hình.
Hết bài trang tổng kết theo giọng và theo loại lỗi, cho tải CSV.

  python matcha_prep/nghe_cham_diem.py --listen do_vocoder/so_vocoder --sinh ft050k_idaudio \
      --data E:/Research/Matcha-TTS/data/da_giong_v2b --tranh do_vocoder/so_vocoder/nghe_ft050k_idaudio/dap_an.json
Kết quả: <listen>/cham_<sinh>/index.html (mở bằng trình duyệt), wav/NN_that.wav, wav/NN_sinh.wav, ds_cau.json.
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

LOI = [("dinh", "Dính chữ / nuốt chữ"), ("to_nho", "Chữ to chữ nhỏ không đều"), ("thanh", "Sai thanh, ngữ điệu kì"),
       ("re", "Rè, xì, tiếng máy"), ("sai_chu", "Đọc sai / mất chữ"), ("keo_dai", "Kéo dài một chữ"),
       ("nhip", "Nhịp lạ (vội, ngắt sai chỗ)")]

TRANG = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chấm điểm chất lượng</title>
<style>
:root{--nen:#f7f7f5;--the:#fff;--chu:#1d1d1b;--phu:#6b6b66;--vien:#ddddd6;--nhan:#2f5d8a;--tot:#2e7d4f}
@media (prefers-color-scheme:dark){:root{--nen:#1b1b1a;--the:#252524;--chu:#ececea;--phu:#a3a39d;--vien:#3a3a38;--nhan:#8db4dc;--tot:#7cc59a}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:15px/1.5 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}h1{font-size:20px;margin:8px 0}
.huong{color:var(--phu);font-size:14px}.the{background:var(--the);border:1px solid var(--vien);border-radius:8px;padding:12px;margin:12px 0}
.dau{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;color:var(--phu);font-size:13px}
.cau{margin:6px 0 10px}.hang{display:grid;grid-template-columns:70px 1fr;gap:8px;align-items:center;margin:6px 0}
audio{width:100%;height:36px}.diem{display:flex;gap:4px;flex-wrap:wrap;margin:4px 0 8px 78px}
.diem label{border:1px solid var(--vien);border-radius:6px;padding:2px 9px;cursor:pointer;font-size:14px}
.diem input{display:none}.diem input:checked+span{color:var(--nhan);font-weight:700}
.loi{display:flex;flex-wrap:wrap;gap:4px 14px;margin-left:78px;font-size:14px}
textarea{width:calc(100% - 78px);margin:8px 0 0 78px;min-height:34px;background:var(--nen);color:var(--chu);border:1px solid var(--vien);border-radius:6px;padding:4px}
.xong{border-left:4px solid var(--tot)}button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid var(--vien);background:var(--the);color:var(--chu);cursor:pointer}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}td,th{border-bottom:1px solid var(--vien);padding:4px 6px;text-align:left}
@media (max-width:560px){.hang{grid-template-columns:1fr}.diem,.loi{margin-left:0}textarea{width:100%;margin-left:0}}
</style></head><body><main>
<h1>Chấm điểm chất lượng: bản thật so với bản sinh (cấu hình web)</h1>
<p class="huong">Mỗi câu: nghe <b>Thật</b> trước (bản thu gốc, là mốc), rồi <b>Sinh</b>. Cho điểm cả hai:
1 = rất tệ, 2 = tệ, 3 = tạm, 4 = tốt, 5 = như người thật. Sau đó đánh dấu các lỗi nghe thấy ở bản <b>Sinh</b>;
lỗi nào bản Thật cũng có thì ghi vào ô ghi chú. Đeo tai nghe, giữ nguyên âm lượng. Tiến độ tự lưu trong trình duyệt.</p>
<div id="ds"></div>
<button id="tk">Xem tổng kết</button> <button id="csv">Tải CSV</button>
<div id="kq"></div>
</main><script>
const D=__DATA__, LOI=__LOI__, KHOA="cham_diem___TEN__";
let L={}; try{L=JSON.parse(localStorage.getItem(KHOA)||"{}")}catch(e){}
const luu=()=>{try{localStorage.setItem(KHOA,JSON.stringify(L))}catch(e){}};
const ds=document.getElementById("ds");
const diem=(n,k)=>'<div class="diem">'+[1,2,3,4,5].map(v=>`<label><input type="radio" name="${k}${n}" value="${v}"><span>${v}</span></label>`).join("")+"</div>";
D.forEach(c=>{const d=document.createElement("div");d.className="the";d.id="c"+c.n;
 d.innerHTML=`<div class="dau"><span>Câu ${c.n} / ${D.length}</span><span>${c.giong}</span></div><div class="cau">${c.text}</div>
 <div class="hang"><b>Thật</b><audio controls preload="none" src="wav/${String(c.n).padStart(2,"0")}_that.wav"></audio></div>${diem(c.n,"t")}
 <div class="hang"><b>Sinh</b><audio controls preload="none" src="wav/${String(c.n).padStart(2,"0")}_sinh.wav"></audio></div>${diem(c.n,"s")}
 <div class="loi">${LOI.map(([k,t])=>`<label><input type="checkbox" data-loi="${k}"> ${t}</label>`).join("")}</div>
 <textarea placeholder="Ghi chú (tùy chọn): chữ nào, lỗi gì; bản thật có bị không"></textarea>`;
 ds.appendChild(d);
 const s=L[c.n]||(L[c.n]={that:null,sinh:null,loi:[],ghi:""});
 const cap=()=>{d.classList.toggle("xong",!!(s.that&&s.sinh));luu()};
 d.querySelectorAll(`input[name=t${c.n}]`).forEach(i=>{i.checked=+i.value===s.that;i.onchange=()=>{s.that=+i.value;cap()}});
 d.querySelectorAll(`input[name=s${c.n}]`).forEach(i=>{i.checked=+i.value===s.sinh;i.onchange=()=>{s.sinh=+i.value;cap()}});
 d.querySelectorAll("input[data-loi]").forEach(i=>{i.checked=s.loi.includes(i.dataset.loi);i.onchange=()=>{s.loi=[...d.querySelectorAll("input[data-loi]:checked")].map(x=>x.dataset.loi);luu()}});
 const ta=d.querySelector("textarea");ta.value=s.ghi;ta.oninput=()=>{s.ghi=ta.value;luu()};cap();
});
const tb=a=>a.length?(a.reduce((x,y)=>x+y,0)/a.length).toFixed(2):"–";
document.getElementById("tk").onclick=()=>{
 const xong=D.filter(c=>L[c.n]&&L[c.n].that&&L[c.n].sinh);
 const giong=[...new Set(D.map(c=>c.giong))];
 let h=`<p>Đã chấm ${xong.length}/${D.length} câu.</p><table><tr><th>Giọng</th><th>n</th><th>Điểm thật</th><th>Điểm sinh</th></tr>`;
 for(const g of [...giong,"(tất cả)"]){const cs=xong.filter(c=>g==="(tất cả)"||c.giong===g);
  h+=`<tr><td>${g}</td><td>${cs.length}</td><td>${tb(cs.map(c=>L[c.n].that))}</td><td>${tb(cs.map(c=>L[c.n].sinh))}</td></tr>`}
 h+="</table><table><tr><th>Lỗi ở bản sinh</th><th>Số câu</th></tr>";
 for(const [k,t] of LOI){h+=`<tr><td>${t}</td><td>${xong.filter(c=>L[c.n].loi.includes(k)).length} / ${xong.length}</td></tr>`}
 document.getElementById("kq").innerHTML=h+"</table>";
};
document.getElementById("csv").onclick=()=>{
 const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
 const rows=[["stt","giong","cau","diem_that","diem_sinh",...LOI.map(x=>"loi_"+x[0]),"ghi_chu"].join(",")];
 D.forEach(c=>{const s=L[c.n]||{loi:[]};rows.push([c.n,c.giong,c.cau,s.that??"",s.sinh??"",...LOI.map(x=>s.loi.includes(x[0])?1:0),q(s.ghi)].join(","))});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff"+rows.join("\n")],{type:"text/csv"}));
 a.download="cham_diem___TEN__.csv";a.click();
};
</script></body></html>
"""


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", required=True, help="Thư mục của so_vocoder.py (có _goc/ và thư mục cấu hình)")
    ap.add_argument("--sinh", required=True, help="Thư mục bản sinh trong --listen, vd ft050k_idaudio")
    ap.add_argument("--that", default="_goc", help="Thư mục audio thật trong --listen")
    ap.add_argument("--data", required=True, help="Bộ dữ liệu có metadata.tsv (id, text_norm)")
    ap.add_argument("--cau-moi-giong", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tranh", default=None, help="dap_an.json của trang A/B: bỏ các câu đã nghe")
    ap.add_argument("--out", default=None, help="Mặc định <listen>/cham_<sinh>")
    a = ap.parse_args()

    L = Path(a.listen)
    sinh, that = L / a.sinh, L / a.that
    chung = sorted({p.stem for p in sinh.glob("*.wav")} & {p.stem for p in that.glob("*.wav")})
    if a.tranh:
        da_nghe = {c["cau"] for c in json.loads(Path(a.tranh).read_text(encoding="utf-8"))["cap"]}
        chung = [i for i in chung if i not in da_nghe]
    if not chung:
        sys.exit(f"[LỖI] {sinh} và {that} không có câu chung nào")
    csv.field_size_limit(10 ** 8)
    with open(Path(a.data) / "metadata.tsv", encoding="utf-8", newline="") as fh:
        van = {r["id"]: r["text_norm"] for r in csv.DictReader(fh, delimiter="\t")}
    theo = {}
    for i in chung:
        theo.setdefault(i.rsplit("_v2_", 1)[0], []).append(i)
    rng = random.Random(a.seed)
    chon = [(g, i) for g in sorted(theo) for i in rng.sample(theo[g], min(a.cau_moi_giong, len(theo[g])))]
    rng.shuffle(chon)

    out = Path(a.out) if a.out else L / f"cham_{a.sinh}"
    if out.exists():
        shutil.rmtree(out)
    (out / "wav").mkdir(parents=True)
    data = []
    for n, (g, i) in enumerate(chon, 1):
        shutil.copy2(that / f"{i}.wav", out / "wav" / f"{n:02d}_that.wav")
        shutil.copy2(sinh / f"{i}.wav", out / "wav" / f"{n:02d}_sinh.wav")
        data.append({"n": n, "giong": g, "cau": i, "text": van.get(i, "")})
    (out / "ds_cau.json").write_text(json.dumps({"sinh": a.sinh, "that": a.that, "cau": data}, ensure_ascii=False,
                                                indent=1), encoding="utf-8")
    trang = (TRANG.replace("__DATA__", json.dumps(data, ensure_ascii=False))
             .replace("__LOI__", json.dumps(LOI, ensure_ascii=False)).replace("__TEN__", a.sinh))
    (out / "index.html").write_text(trang, encoding="utf-8")
    print(f"[XONG] {out / 'index.html'}: {len(data)} câu ({a.sinh} so với {a.that}), mở bằng trình duyệt")


if __name__ == "__main__":
    main()

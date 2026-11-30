#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bộ thử theo độ dài văn bản: sinh đúng y đường của web (tools_vi/app.py doc_van_ban: cắt/gộp đoạn, phiên âm, Matcha,
vocoder, chèn khoảng nghỉ) rồi dựng trang chấm điểm. Chạy từ thư mục gốc Matcha-TTS (máy bạn: E:\\Research\\Final\\_demo_moi).

6 nhóm × 5 giọng (mỗi giọng một câu mỗi nhóm; 3 giọng sách nói đọc văn kể chuyện, 2 giọng tin tức đọc văn tin tức):
  1 rat_ngan        1–3 từ (dưới 20 ký tự)        4 dai             một câu dài nhiều dấu phẩy (170–200 ký tự)
  2 ngan            một câu ngắn (20–45)          5 nhieu_cau_ngan  4–5 câu ngắn liền nhau (105–135)
  3 vua             một câu vừa (70–85)           6 doan_dai        hai đoạn văn (khoảng 450–520 ký tự)
Không có chữ số, tên nước ngoài, viết tắt: chỉ thử độ dài. Nhóm 5 và 6 sinh thêm bằng cách cũ (từng câu riêng,
--tach-tung-cau của app) để so; trang không cho biết bản nào là cách nào.

  python tools_vi/thu_do_dai.py --ckpt "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" \
      --hifigan-ft E:/Research/Final/runs/hifigan_ft/g_00050000 \
      --speakers E:/Research/Final/data/matcha/ct/speakers_demo_ct.tsv --frontend-dir E:/Research/Final/matcha_prep
Kết quả (mặc định E:/Research/Final/do_vocoder/thu_do_dai): index.html (mở bằng trình duyệt), wav/NN.wav, ds.json.
Cấu hình như web: ID + audio mẫu, temperature 0,3, 10 bước, tốc độ 1,0, HiFi-GAN tinh chỉnh khử rè 0,00025.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NHOM = [("rat_ngan", "Rất ngắn (1–3 từ)"), ("ngan", "Câu ngắn"), ("vua", "Câu vừa"), ("dai", "Câu dài"),
        ("nhieu_cau_ngan", "Nhiều câu ngắn liền nhau"), ("doan_dai", "Đoạn văn dài")]
SO_CACH_CU = {"nhieu_cau_ngan", "doan_dai"}      # nhóm mà cách cũ (từng câu) cắt khác cách mới

VAN = {
    "rat_ngan": {
        "anh_khoi": "Xin chào.",
        "hong_nhung": "Cảm ơn em.",
        "manh_tuan": "Đi thôi!",
        "news_01": "Kính chào quý vị.",
        "news_02": "Xin cảm ơn.",
    },
    "ngan": {
        "anh_khoi": "Hôm nay trời đẹp quá, mình đi dạo nhé.",
        "hong_nhung": "Mẹ ơi, con về rồi đây.",
        "manh_tuan": "Ông lão lặng lẽ nhìn ra phía biển.",
        "news_01": "Giá xăng dầu tiếp tục giảm trong tuần này.",
        "news_02": "Cơ quan chức năng đang điều tra vụ việc.",
    },
    "vua": {
        "anh_khoi": "Cậu bé chạy một mạch về nhà, vừa thở hổn hển vừa gọi to tên mẹ ngoài ngõ.",
        "hong_nhung": "Chị ngồi bên khung cửa sổ, lặng lẽ nhìn những hạt mưa rơi trên mái hiên cũ.",
        "manh_tuan": "Đoàn quân hành quân suốt đêm, băng qua những cánh rừng già ẩm ướt và lạnh giá.",
        "news_01": "Sáng nay, hàng nghìn người dân đã đổ về trung tâm thành phố để xem lễ diễu hành.",
        "news_02": "Bộ Y tế khuyến cáo người dân cần chủ động tiêm phòng trước mùa dịch cúm.",
    },
    "dai": {
        "anh_khoi": "Khi mặt trời vừa ló dạng sau rặng tre đầu làng, bà cụ đã dậy nhóm bếp, nấu nồi cháo trắng, rồi lụi "
                    "cụi quét sân, tưới mấy luống rau cải mà ông cụ trồng từ hồi mùa thu năm ngoái.",
        "hong_nhung": "Cô đứng lặng hồi lâu trước cánh cổng gỗ đã bạc màu, nơi ngày xưa hai đứa vẫn hẹn nhau mỗi chiều "
                      "tan học, lòng ngổn ngang biết bao nhiêu kỷ niệm tưởng chừng đã ngủ yên từ lâu.",
        "manh_tuan": "Vị tướng già ngồi trên lưng ngựa, đưa mắt nhìn khắp chiến trường còn nghi ngút khói, nơi những "
                     "người lính trẻ đã ngã xuống, và ông biết rằng cuộc chiến này sẽ còn kéo dài rất lâu nữa.",
        "news_01": "Theo thông tin từ cơ quan chức năng, dự án mở rộng tuyến đường cao tốc sẽ được khởi công vào đầu năm "
                   "sau, nhằm giảm tình trạng ùn tắc giao thông và thúc đẩy phát triển kinh tế cho khu vực.",
        "news_02": "Tại hội nghị sáng nay, lãnh đạo thành phố nhấn mạnh việc cải cách thủ tục hành chính, đẩy mạnh chuyển "
                   "đổi số, đồng thời tạo điều kiện thuận lợi hơn nữa cho người dân và doanh nghiệp.",
    },
    "nhieu_cau_ngan": {
        "anh_khoi": "Trời tối dần. Gió thổi mạnh hơn. Cậu bé co ro bên bếp lửa. Mẹ vẫn chưa về. Ngoài kia, tiếng chó "
                    "sủa vang lên từng hồi.",
        "hong_nhung": "Em đi rồi. Căn phòng bỗng trống trải lạ thường. Chị ngồi một mình. Ly trà đã nguội từ lâu. Chị "
                      "khẽ thở dài.",
        "manh_tuan": "Tiếng trống trận vang lên. Quân lính xếp hàng ngay ngắn. Vị tướng rút gươm. Ông hô lớn. Cả đoàn "
                     "quân đồng loạt tiến lên.",
        "news_01": "Mưa lớn kéo dài suốt đêm qua. Nhiều tuyến phố bị ngập sâu. Giao thông ùn tắc nghiêm trọng. Lực "
                   "lượng chức năng đã có mặt kịp thời.",
        "news_02": "Thị trường chứng khoán tăng điểm. Thanh khoản cải thiện rõ rệt. Khối ngoại mua ròng. Nhà đầu tư kỳ "
                   "vọng xu hướng tích cực sẽ tiếp tục.",
    },
    "doan_dai": {
        "anh_khoi": "Ngày xưa, ở một ngôi làng nhỏ ven sông, có hai anh em mồ côi sống nương tựa vào nhau. Người anh hiền "
                    "lành, chăm chỉ, sáng nào cũng dậy thật sớm để ra đồng cày cấy. Người em thì lanh lợi, hay giúp anh "
                    "đan lưới, bắt cá ngoài bến sông.\nMột năm nọ, trời hạn hán kéo dài, lúa ngoài đồng chết khô, cá "
                    "dưới sông cũng chẳng còn bao nhiêu. Hai anh em bàn nhau bỏ làng lên rừng tìm kế sinh nhai. Họ đi "
                    "suốt ba ngày ba đêm, vượt qua bao nhiêu đèo dốc, cuối cùng dừng chân bên một con suối trong vắt.",
        "hong_nhung": "Mùa đông năm ấy lạnh hơn mọi năm. Chị thường ngồi bên cửa sổ, nhìn ra con ngõ nhỏ phủ đầy lá "
                      "vàng, chờ tiếng bước chân quen thuộc của anh mỗi buổi chiều. Nhưng những lá thư cứ thưa dần, rồi "
                      "một ngày, chẳng còn lá thư nào nữa.\nMười năm sau, chị trở về thăm lại căn nhà cũ. Cây bàng "
                      "trước sân vẫn còn đó, già cỗi hơn, nhưng vẫn xanh tốt. Chị đứng lặng hồi lâu, rồi khẽ mỉm cười, "
                      "vì chị biết rằng có những điều dù đã qua đi, vẫn mãi nằm lại trong tim.",
        "manh_tuan": "Đêm ấy, trời tối như mực. Đoàn người ngựa lặng lẽ băng qua khu rừng rậm, chỉ nghe tiếng vó ngựa "
                     "nện xuống nền đất ẩm và tiếng côn trùng rả rích đâu đó. Vị tướng trẻ đi đầu, tay lăm lăm thanh "
                     "kiếm, mắt không rời con đường mòn phía trước.\nGần sáng, họ tới được bờ sông. Bên kia sông, doanh "
                     "trại của quân giặc vẫn còn chìm trong giấc ngủ. Vị tướng ra hiệu cho mọi người dừng lại, rồi khẽ "
                     "nói rằng trận đánh quyết định sẽ bắt đầu ngay khi tiếng gà gáy đầu tiên vang lên.",
        "news_01": "Sáng nay, ủy ban nhân dân thành phố đã tổ chức hội nghị tổng kết công tác phòng chống thiên tai "
                   "trong năm qua. Theo báo cáo, các đợt mưa bão đã gây thiệt hại đáng kể về người và tài sản, đặc biệt "
                   "tại các huyện ven biển. Lãnh đạo thành phố đánh giá cao tinh thần chủ động của các địa phương.\n"
                   "Trong thời gian tới, thành phố sẽ tiếp tục đầu tư nâng cấp hệ thống đê điều, kênh thoát nước, đồng "
                   "thời tăng cường công tác tuyên truyền để người dân nâng cao ý thức tự bảo vệ trước những diễn biến "
                   "bất thường của thời tiết.",
        "news_02": "Theo số liệu mới nhất, kim ngạch xuất khẩu nông sản trong quý vừa qua tăng mạnh so với cùng kỳ năm "
                   "trước. Các mặt hàng chủ lực như gạo, cà phê và hồ tiêu đều ghi nhận mức tăng trưởng tích cực. Giới "
                   "chuyên gia cho rằng đây là tín hiệu đáng mừng cho ngành nông nghiệp.\nTuy nhiên, các doanh nghiệp "
                   "cũng cần chú ý đến những yêu cầu ngày càng khắt khe của thị trường nhập khẩu về chất lượng và truy "
                   "xuất nguồn gốc. Việc đầu tư vào công nghệ chế biến sâu được xem là hướng đi bền vững trong thời "
                   "gian tới.",
    },
}

LOI = [("dinh", "Dính chữ / nuốt chữ"), ("to_nho", "Chữ to chữ nhỏ không đều"), ("thanh", "Sai thanh, ngữ điệu kì"),
       ("re", "Rè, xì, tiếng máy"), ("sai_chu", "Đọc sai / mất chữ"), ("keo_dai", "Kéo dài một chữ"),
       ("nhip", "Nhịp lạ (vội, ngắt sai chỗ, ngừng quá dài)")]

TRANG = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thử theo độ dài</title>
<style>
:root{--nen:#f7f7f5;--the:#fff;--chu:#1d1d1b;--phu:#6b6b66;--vien:#ddddd6;--nhan:#2f5d8a;--tot:#2e7d4f}
@media (prefers-color-scheme:dark){:root{--nen:#1b1b1a;--the:#252524;--chu:#ececea;--phu:#a3a39d;--vien:#3a3a38;--nhan:#8db4dc;--tot:#7cc59a}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:15px/1.5 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}h1{font-size:20px;margin:8px 0}
.huong{color:var(--phu);font-size:14px}.the{background:var(--the);border:1px solid var(--vien);border-radius:8px;padding:12px;margin:12px 0}
.dau{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;color:var(--phu);font-size:13px}
.cau{margin:6px 0 10px;white-space:pre-line}audio{width:100%;height:36px}
.diem{display:flex;gap:4px;flex-wrap:wrap;margin:8px 0}
.diem label{border:1px solid var(--vien);border-radius:6px;padding:2px 9px;cursor:pointer;font-size:14px}
.diem input{display:none}.diem input:checked+span{color:var(--nhan);font-weight:700}
.loi{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:14px}
textarea{width:100%;margin-top:8px;min-height:34px;background:var(--nen);color:var(--chu);border:1px solid var(--vien);border-radius:6px;padding:4px}
.xong{border-left:4px solid var(--tot)}button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid var(--vien);background:var(--the);color:var(--chu);cursor:pointer}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}td,th{border-bottom:1px solid var(--vien);padding:4px 6px;text-align:left}
</style></head><body><main>
<h1>Thử theo độ dài văn bản (cấu hình web)</h1>
<p class="huong">__GHI__ Mỗi mục: đọc văn bản, nghe bản sinh, cho điểm 1 = rất tệ, 2 = tệ, 3 = tạm, 4 = tốt,
5 = như người thật, rồi đánh dấu lỗi nghe thấy; ghi chữ nào bị lỗi vào ô ghi chú. Một số văn bản xuất hiện hai lần
(hai cách sinh khác nhau): cứ chấm từng bản độc lập. Đeo tai nghe, giữ nguyên âm lượng. Tiến độ tự lưu trong trình duyệt.</p>
<div id="ds"></div>
<button id="tk">Xem tổng kết</button> <button id="csv">Tải CSV</button>
<div id="kq"></div>
</main><script>
const D=__DATA__, LOI=__LOI__, NHOM=__NHOM__, KHOA="thu_do_dai___KHOA__";
let L={}; try{L=JSON.parse(localStorage.getItem(KHOA)||"{}")}catch(e){}
const luu=()=>{try{localStorage.setItem(KHOA,JSON.stringify(L))}catch(e){}};
const ten=Object.fromEntries(NHOM), ds=document.getElementById("ds");
D.forEach(c=>{const d=document.createElement("div");d.className="the";
 d.innerHTML=`<div class="dau"><span>Mục ${c.n} / ${D.length} · ${ten[c.nhom]}</span><span>${c.giong}</span></div>
 <div class="cau"></div><audio controls preload="none" src="wav/${String(c.n).padStart(2,"0")}.wav"></audio>
 <div class="diem">${[1,2,3,4,5].map(v=>`<label><input type="radio" name="d${c.n}" value="${v}"><span>${v}</span></label>`).join("")}</div>
 <div class="loi">${LOI.map(([k,t])=>`<label><input type="checkbox" data-loi="${k}"> ${t}</label>`).join("")}</div>
 <textarea placeholder="Ghi chú (tùy chọn): chữ nào, lỗi gì"></textarea>`;
 d.querySelector(".cau").textContent=c.text; ds.appendChild(d);
 const s=L[c.n]||(L[c.n]={diem:null,loi:[],ghi:""});
 const cap=()=>{d.classList.toggle("xong",!!s.diem);luu()};
 d.querySelectorAll(`input[name=d${c.n}]`).forEach(i=>{i.checked=+i.value===s.diem;i.onchange=()=>{s.diem=+i.value;cap()}});
 d.querySelectorAll("input[data-loi]").forEach(i=>{i.checked=s.loi.includes(i.dataset.loi);i.onchange=()=>{s.loi=[...d.querySelectorAll("input[data-loi]:checked")].map(x=>x.dataset.loi);luu()}});
 const ta=d.querySelector("textarea");ta.value=s.ghi;ta.oninput=()=>{s.ghi=ta.value;luu()};cap();
});
const tb=a=>a.length?(a.reduce((x,y)=>x+y,0)/a.length).toFixed(2):"–";
document.getElementById("tk").onclick=()=>{
 const X=D.filter(c=>L[c.n]&&L[c.n].diem), dm=c=>L[c.n].diem;
 let h=`<p>Đã chấm ${X.length}/${D.length} mục.</p><table><tr><th>Nhóm</th><th>n</th><th>Điểm</th>${LOI.map(x=>`<th>${x[1]}</th>`).join("")}</tr>`;
 for(const [k,t] of NHOM){for(const cach of ["gop","tung_cau"]){const cs=X.filter(c=>c.nhom===k&&c.cach===cach);if(!cs.length)continue;
  h+=`<tr><td>${t}${cach==="tung_cau"?" (cách cũ: từng câu)":""}</td><td>${cs.length}</td><td>${tb(cs.map(dm))}</td>${LOI.map(([l])=>`<td>${cs.filter(c=>L[c.n].loi.includes(l)).length}</td>`).join("")}</tr>`}}
 h+="</table><table><tr><th>Giọng (chỉ cách mới)</th><th>n</th><th>Điểm</th></tr>";
 for(const g of [...new Set(D.map(c=>c.giong))]){const cs=X.filter(c=>c.giong===g&&c.cach==="gop");h+=`<tr><td>${g}</td><td>${cs.length}</td><td>${tb(cs.map(dm))}</td></tr>`}
 document.getElementById("kq").innerHTML=h+"</table>";
};
document.getElementById("csv").onclick=()=>{
 const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
 const rows=[["stt","nhom","giong","cach","so_doan","giay","am_tiet_s","diem",...LOI.map(x=>"loi_"+x[0]),"ghi_chu"].join(",")];
 D.forEach(c=>{const s=L[c.n]||{loi:[]};rows.push([c.n,c.nhom,c.giong,c.cach,c.so_doan,c.giay,c.am_tiet_s,s.diem??"",...LOI.map(x=>s.loi.includes(x[0])?1:0),q(s.ghi)].join(","))});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff"+rows.join("\n")],{type:"text/csv"}));
 a.download="thu_do_dai.csv";document.body.appendChild(a);a.click();a.remove();
};
</script></body></html>
"""


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    goc_du_an = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hifigan-ft", default=None, help="g_<bước>; không có thì dùng HiFi-GAN universal + khử rè 0,02")
    ap.add_argument("--speakers", required=True, help="speakers.tsv có cột audio_mau")
    ap.add_argument("--ids", default="0-4")
    ap.add_argument("--frontend-dir", required=True, help="Thư mục chứa vi_frontend.py")
    ap.add_argument("--che-do", choices=["id", "id_audio"], default="id_audio")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--nhom", default=",".join(k for k, _ in NHOM), help="Các nhóm cần sinh, cách nhau dấu phẩy")
    ap.add_argument("--khong-cach-cu", action="store_true", help="Không sinh thêm bản cách cũ (từng câu)")
    ap.add_argument("--out", default=str(goc_du_an / "do_vocoder" / "thu_do_dai"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bigvgan-dir", default=str(Path(__file__).resolve().parents[1] / "third_party" / "BigVGAN"))
    a = ap.parse_args()

    import torch
    from tools_vi.app import SR, Engine, doc_van_ban, khu_re_chot, load_voices, parse_ids
    sys.path.insert(0, str(Path(a.frontend_dir).resolve()))
    import vi_frontend

    voices = {v["name"]: v for v in load_voices(a.speakers, parse_ids(a.ids))}
    vocoder = "hifigan_ft" if a.hifigan_ft else "hifigan"
    engine = Engine(a.ckpt, a.cpu, [vocoder], a.bigvgan_dir, a.hifigan_ft)
    if a.che_do == "id_audio" and not engine.co_audio_mau:
        sys.exit("[LỖI] checkpoint không có nhánh audio mẫu: dùng --che-do id")
    kr = khu_re_chot(vocoder)
    chon = [k.strip() for k in a.nhom.split(",") if k.strip()]
    viec = []
    for k, _ in NHOM:
        if k not in chon:
            continue
        for g, text in VAN[k].items():
            if g not in voices:
                continue
            viec.append((k, g, "gop", text))
            if k in SO_CACH_CU and not a.khong_cach_cu:
                viec.append((k, g, "tung_cau", text))
    if not viec:
        sys.exit("[LỖI] không có mục nào (kiểm tra --ids, --nhom)")
    rng = random.Random(a.seed)
    rng.shuffle(viec)

    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {engine.label} | vocoder {vocoder} khử rè {kr:g} | {a.che_do} | T {a.temperature} | {a.steps} bước "
          f"| {len(viec)} mục -> {out}", flush=True)
    import soundfile as sf
    data, t_dau = [], time.perf_counter()
    for n, (k, g, cach, text) in enumerate(viec, 1):
        v = voices[g]
        am = engine.audio_mau(v["audio_mau"])[0] if a.che_do == "id_audio" else None
        torch.manual_seed(a.seed + n)
        t0 = time.perf_counter()
        wav, bang = doc_van_ban(engine, vi_frontend, text, v["id"], v["length_scale"], a.temperature, a.steps, vocoder,
                                am, khu_re=kr, gop_cau=(cach == "gop"))
        sf.write(out / "wav" / f"{n:02d}.wav", np.clip(wav, -1, 1), SR, subtype="PCM_16")
        giay = wav.size / SR
        am_tiet = sum(len(re.findall(r"\w+", chuan)) for chuan, _ in bang)
        data.append({"n": n, "nhom": k, "giong": g, "cach": cach, "text": text, "so_doan": len(bang),
                     "giay": round(giay, 2), "am_tiet_s": round(am_tiet / giay, 2) if giay else 0,
                     "doan": [chuan for chuan, _ in bang]})
        print(f"[{n:02d}/{len(viec)}] {k:15s} {g:11s} {cach:8s} {len(bang)} đoạn, {giay:5.1f} s audio, "
              f"{time.perf_counter() - t0:4.1f} s", flush=True)

    cau_hinh = {"ckpt": a.ckpt, "vocoder": vocoder, "hifigan_ft": a.hifigan_ft, "khu_re": kr, "che_do": a.che_do,
                "temperature": a.temperature, "steps": a.steps, "seed": a.seed, "speakers": a.speakers}
    (out / "ds.json").write_text(json.dumps({"cau_hinh": cau_hinh, "muc": data}, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    ghi = (f"Cấu hình web: {Path(a.ckpt).name}, {a.che_do}, temperature {a.temperature:g}, {a.steps} bước, "
           f"vocoder {vocoder} (khử rè {kr:g}).")
    trang = (TRANG.replace("__DATA__", json.dumps([{x: m[x] for x in m if x != "doan"} for m in data],
                                                  ensure_ascii=False))
             .replace("__LOI__", json.dumps(LOI, ensure_ascii=False))
             .replace("__NHOM__", json.dumps(NHOM, ensure_ascii=False))
             .replace("__KHOA__", f"{a.seed}_{len(data)}").replace("__GHI__", ghi))
    (out / "index.html").write_text(trang, encoding="utf-8")
    print(f"[XONG] {len(data)} mục trong {(time.perf_counter() - t_dau) / 60:.1f} phút -> {out / 'index.html'}")


if __name__ == "__main__":
    main()

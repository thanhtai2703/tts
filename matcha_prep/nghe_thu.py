#!/usr/bin/env python3
"""
Bốc ngẫu nhiên N đoạn từ metadata.csv để NGHE ĐỐI CHIẾU với transcript.

Bước này không thay thế được bằng máy: transcript lệch âm thanh làm mô hình học rác
trong khi mọi chỉ số loss vẫn giảm bình thường. CER cũng không bắt được lỗi mà cả hai
lần ASR cùng sai (tên riêng, từ Hán Việt).

  python3 matcha_prep/nghe_thu.py                          # 30 đoạn từ data/metadata.csv
  python3 matcha_prep/nghe_thu.py --n 50 --seed 1
  python3 matcha_prep/nghe_thu.py --spk narrative_01 --out data/_nghe_thu
  python3 matcha_prep/nghe_thu.py --meta data/meta/p4_filtered.jsonl   # nghe ngay sau p4, chưa cần p5

Kết quả trong --out:
  index.html    mở bằng trình duyệt: nghe và tick từng đoạn, bấm "Xuất kết quả" để lưu TSV
  ket_qua.tsv   bảng trống để tự điền nếu không muốn dùng trình duyệt
  *.wav         các đoạn được bốc, đặt tên theo số thứ tự
"""
import argparse
import csv
import html
import json
import random
import shutil
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

TRANG = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8">
<title>Nghe kiểm tra transcript</title>
<style>
 :root {{ --nen:#fff; --chu:#1a1a1a; --vien:#ddd; --nhat:#666; }}
 @media (prefers-color-scheme: dark) {{ :root {{ --nen:#16181c; --chu:#e8e8e8; --vien:#333; --nhat:#999; }} }}
 body {{ font-family: system-ui, sans-serif; margin:0; padding:24px 16px; background:var(--nen); color:var(--chu); }}
 .bao {{ max-width: 900px; margin: 0 auto; }}
 h1 {{ font-size: 20px; margin:0 0 4px; }} p.phu {{ color:var(--nhat); margin:0 0 20px; }}
 .doan {{ border:1px solid var(--vien); border-radius:8px; padding:12px 14px; margin-bottom:12px; }}
 .dong1 {{ display:flex; gap:12px; align-items:center; flex-wrap:wrap; font-size:13px; color:var(--nhat); }}
 .text {{ font-size:17px; margin:10px 0; line-height:1.5; }}
 audio {{ width:100%; margin:4px 0; }}
 .chon label {{ margin-right:16px; font-size:14px; cursor:pointer; }}
 button {{ font-size:15px; padding:10px 18px; border-radius:6px; border:1px solid var(--vien);
           background:var(--nen); color:var(--chu); cursor:pointer; }}
 .tong {{ position:sticky; bottom:0; background:var(--nen); border-top:1px solid var(--vien);
          padding:12px 0; margin-top:16px; display:flex; gap:16px; align-items:center; }}
</style></head><body><div class="bao">
<h1>Nghe kiểm tra transcript — {spk}</h1>
<p class="phu">{n} đoạn bốc ngẫu nhiên (seed {seed}) từ {meta}. Nghe và chọn: đúng / sai chữ / lệch hẳn.</p>
{than}
<div class="tong"><button onclick="xuat()">Xuất kết quả (.tsv)</button><span id="dem"></span></div>
</div>
<script>
const n = {n};
function dem() {{
  let d=0,s=0,l=0;
  for (let i=1;i<=n;i++) {{
    const v=document.querySelector(`input[name=q${{i}}]:checked`);
    if (v) {{ if (v.value==='dung') d++; else if (v.value==='sai_chu') s++; else l++; }}
  }}
  document.getElementById('dem').textContent =
    `đã chấm ${{d+s+l}}/${{n}} · đúng ${{d}} · sai chữ ${{s}} · lệch hẳn ${{l}}`;
}}
document.addEventListener('change', dem); dem();
function xuat() {{
  let out = 'stt\\tfile\\tdanh_gia\\ttext\\n';
  for (let i=1;i<=n;i++) {{
    const el=document.getElementById('d'+i);
    const v=document.querySelector(`input[name=q${{i}}]:checked`);
    out += `${{i}}\\t${{el.dataset.file}}\\t${{v?v.value:'chua_cham'}}\\t${{el.dataset.text}}\\n`;
  }}
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([out],{{type:'text/tab-separated-values'}}));
  a.download='ket_qua.tsv'; a.click();
}}
</script></body></html>
"""

KHOI = """<div class="doan" id="d{i}" data-file="{wav}" data-text="{text_attr}">
  <div class="dong1"><b>#{i}</b><span>{wav}</span><span>{dur} s</span><span>CER {cer}</span><span>SNR {snr} dB</span></div>
  <audio controls preload="none" src="{wav}"></audio>
  <div class="text">{text}</div>
  <div class="chon">
    <label><input type="radio" name="q{i}" value="dung"> đúng</label>
    <label><input type="radio" name="q{i}" value="sai_chu"> sai vài chữ</label>
    <label><input type="radio" name="q{i}" value="lech"> lệch hẳn</label>
  </div>
</div>"""


def doc_meta(meta: Path, data_root: str) -> list[dict]:
    """Đọc metadata.csv (đầu ra p5) hoặc manifest .jsonl của p3/p4 về cùng một dạng.

    Đọc được .jsonl để nghe ngay sau p4, chưa cần chạy p5 (chia train/val). Với p4 có --cer thì
    cột CER hiển thị kèm SER, để đối chiếu kết quả nghe khi chọn ngưỡng max_ser.
    """
    if meta.suffix == ".jsonl":
        out = []
        for l in meta.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            cer = r.get("cer", "")
            if "ser" in r:
                cer = f"{cer} · SER {r['ser']}"
            out.append({"speaker_id": r["speaker_id"], "src": Path(r["wav"].replace("\\", "/")),
                        "text": r.get("text_raw", ""), "duration": r["duration"],
                        "cer": cer, "snr_db": r.get("snr_db", 0)})
        return out
    return [{**r, "src": Path(data_root) / r["wav_path"]}
            for r in csv.DictReader(meta.open(encoding="utf-8"), delimiter="|")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata.csv",
                    help="metadata.csv (p5) hoặc data/meta/p4_filtered.jsonl / p4_all.jsonl / p3_asr.jsonl")
    ap.add_argument("--data-root", default="data", help="Thư mục gốc chứa wav_path trong metadata")
    ap.add_argument("--out", default="data/_nghe_thu")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--spk", default=None, help="Chỉ lấy một giọng")
    args = ap.parse_args()

    meta = Path(args.meta)
    if not meta.is_file():
        sys.exit(f"[LỖI] không thấy {meta} — đã chạy p5_build.py chưa?")
    rows = [r for r in doc_meta(meta, args.data_root)
            if not args.spk or r.get("speaker_id") == args.spk]
    if not rows:
        sys.exit(f"[LỖI] {meta} không có dòng nào" + (f" cho {args.spk}" if args.spk else ""))

    n = min(args.n, len(rows))
    mau = random.Random(args.seed).sample(rows, n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.wav"):
        f.unlink()

    than, tsv = [], []
    for i, r in enumerate(mau, 1):
        src = r["src"]
        dst = out / f"{i:02d}_{src.stem}.wav"
        if not src.is_file():
            print(f"[BỎ QUA] không thấy {src}")
            continue
        shutil.copy2(src, dst)
        than.append(KHOI.format(
            i=i, wav=dst.name, dur=f"{float(r['duration']):.1f}",
            cer=r.get("cer", ""), snr=f"{float(r.get('snr_db', 0)):.0f}",
            text=html.escape(r["text"]), text_attr=html.escape(r["text"], quote=True)))
        tsv.append((i, dst.name, r["text"]))

    (out / "index.html").write_text(
        TRANG.format(spk=args.spk or "tất cả giọng", n=len(tsv), seed=args.seed,
                     meta=html.escape(str(meta)), than="\n".join(than)),
        encoding="utf-8")
    with (out / "ket_qua.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("stt\tfile\tdanh_gia\ttext\n")
        for i, f, t in tsv:
            fh.write(f"{i}\t{f}\t\t{t}\n")

    print(f"[XONG] {len(tsv)} đoạn -> {out}")
    print(f"  Mở: {out / 'index.html'}")
    print("  Nghe, chọn đúng / sai vài chữ / lệch hẳn, rồi bấm 'Xuất kết quả'.")
    print("  Tỉ lệ 'lệch hẳn' là con số quyết định có dùng được nguồn này không.")


if __name__ == "__main__":
    main()

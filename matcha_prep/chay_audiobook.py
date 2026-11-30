#!/usr/bin/env python3
"""
Chạy pipeline cho NHIỀU nguồn sách nói, từng nguồn một, đọc bảng config/nguon_audiobook.tsv.

Chạy từng nguồn một là có chủ ý: phiên Colab có thể bị ngắt giữa đường, và khi đó
chỉ mất đúng nguồn đang chạy. Nguồn nào xong rồi thì lần sau tự bỏ qua.

  # xem sẽ làm gì, không chạy thật
  python3 matcha_prep/chay_audiobook.py --buoc cut,p2,p3 --thu

  # cắt audio (CPU, chạy ở máy cũng được)
  python3 matcha_prep/chay_audiobook.py --buoc cut

  # VAD + tách người nói, rồi ASR (cần GPU)
  python3 matcha_prep/chay_audiobook.py --buoc p2,p3

  # chỉ một nguồn
  python3 matcha_prep/chay_audiobook.py --buoc cut,p2,p3 --only narrative_01

  # cả chuỗi, kể cả lọc (p4 chạy MỘT LẦN cho mọi giọng, sau khi các nguồn xong p3)
  python3 matcha_prep/chay_audiobook.py --buoc cut,p2,p3,p4

Một nguồn được coi là xong một bước khi manifest của bước đó (p1_raw / p2_segments) đã có dòng của nó.
Các script con chỉ ghi manifest ở cuối, nên phiên bị ngắt giữa chừng sẽ được làm lại đúng nguồn đó.
Bước nào của một nguồn bị lỗi thì các bước sau của nguồn đó không chạy.

p5 (dựng metadata, chia train/val) không qua script này.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def doc_bang(path: Path) -> list[dict]:
    dong = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(dong, delimiter="\t"))


def da_co(meta: Path, ten_file: str, spk: str, cot_wav: str) -> tuple[int, int]:
    """(số dòng của giọng này trong manifest, số dòng trong đó mà file wav không còn trên đĩa).

    File thiếu mà manifest vẫn còn: thường là phiên Colab mới (thư mục /content bị xóa) trong khi
    manifest được giữ trên Drive. Khi đó phải dựng lại bước này, nếu không bước sau đọc file không tồn tại.
    """
    f = meta / ten_file
    if not f.is_file():
        return 0, 0
    n = thieu = 0
    for l in f.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("speaker_id") == spk:
            n += 1
            thieu += not Path(r[cot_wav].replace("\\", "/")).is_file()
    return n, thieu


def tim(p: Path) -> Path | None:
    """Tìm `p` trên đĩa, chấp nhận tên khác dạng chuẩn hóa Unicode.

    Cùng một chữ "Tuấn" có thể lưu dạng dựng sẵn (NFC) hoặc chữ + dấu rời (NFD) tùy máy và cách tải lên
    Drive; Linux coi hai dạng là hai tên khác nhau. Thành phần nào không khớp chính xác thì so theo NFC.
    """
    if p.exists():
        return p
    phan = p.parts
    cur, phan = (Path(phan[0]), phan[1:]) if p.is_absolute() else (Path("."), phan)
    for ten in phan:
        nxt = cur / ten
        if not nxt.exists():
            if not cur.is_dir():
                return None
            khoa = unicodedata.normalize("NFC", ten)
            khop = [c for c in cur.iterdir() if unicodedata.normalize("NFC", c.name) == khoa]
            if not khop:
                return None
            nxt = khop[0]
        cur = nxt
    return cur


def goi_y(p: Path) -> str:
    """Thư mục gần nhất còn tồn tại trên đường tới `p` và nội dung của nó, để thấy ngay tên sai / vỡ dấu."""
    cha = p.parent
    while not cha.is_dir() and cha != cha.parent:
        cha = cha.parent
    ten = sorted(c.name + ("/" if c.is_dir() else "") for c in cha.iterdir()) if cha.is_dir() else []
    hien = ", ".join(repr(t) for t in ten[:15]) + (f", ... (+{len(ten) - 15})" if len(ten) > 15 else "")
    return f"thư mục gần nhất có thật: {cha.resolve()}  gồm: [{hien or 'TRỐNG'}]"


def chay(cmd: list[str], thu: bool) -> bool:
    print("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if thu:
        return True
    t0 = time.time()
    sys.stdout.flush()      # không thì dòng in của script này có thể ra SAU output của script con
    r = subprocess.run(cmd)
    print(f"  -> mã thoát {r.returncode}, {time.time() - t0:.0f} s")
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bang", default="config/nguon_audiobook.tsv")
    ap.add_argument("--config", default="config/voices.yaml")
    ap.add_argument("--buoc", default="cut,p2,p3",
                    help="Các bước cần chạy, cách nhau bằng dấu phẩy: cut,p2,p3,p4")
    ap.add_argument("--only", nargs="+", default=None, help="Chỉ các speaker_id này")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-large")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--khong-cer", action="store_true",
                    help="p4 bỏ tầng ASR lần hai (nhanh, chỉ lọc độ dài/tốc độ/ký tự/SNR)")
    ap.add_argument("--giu-khoi-nhac", action="store_true",
                    help="Không cắt bỏ khối nghi có nhạc giữa file")
    ap.add_argument("--lam-lai", action="store_true",
                    help="Chạy lại cả nguồn đã xong (mặc định bỏ qua)")
    ap.add_argument("--thu", action="store_true", help="Chỉ in lệnh, không chạy")
    args = ap.parse_args()

    buoc = [b.strip() for b in args.buoc.split(",") if b.strip()]
    la = {b: b in buoc for b in ("cut", "p2", "p3", "p4")}
    la_buoc = set(buoc) - set(la)
    if la_buoc:
        sys.exit(f"[LỖI] không biết bước {sorted(la_buoc)} — chỉ có cut, p2, p3, p4")
    rows = doc_bang(Path(args.bang))
    rows = [r for r in rows if r.get("giu_lai", "1") == "1"]
    if args.only:
        rows = [r for r in rows if r["speaker_id"] in args.only]
    if not rows:
        sys.exit("[LỖI] không có nguồn nào để chạy")

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    meta = Path(cfg["paths"]["meta"])
    khai_bao = {v["speaker_id"] for v in cfg.get("voices", [])}

    print(f"Sẽ chạy các bước {buoc} cho {len(rows)} nguồn\n")
    ket_qua = []
    for r in rows if (la["cut"] or la["p2"] or la["p3"]) else []:
        spk, src, rep = r["speaker_id"], Path(r["src_dir"]), Path(r["report_dir"])
        print("=" * 78)
        print(f"{spk}  ({r.get('ghi_chu', '')})")
        print("=" * 78)
        if spk not in khai_bao:
            print(f"  [BỎ QUA] chưa khai báo {spk} trong {args.config}")
            ket_qua.append((spk, "thiếu khai báo"))
            continue
        # audio gốc + trim.tsv chỉ cần cho bước cắt; p2/p3 đọc từ manifest
        if la["cut"]:
            thieu = []
            src_that, trim_that = tim(src), tim(rep / "trim.tsv")
            if src_that is None or not src_that.is_dir():
                thieu.append(f"thư mục audio gốc {src}\n           {goi_y(src)}")
            if trim_that is None:
                thieu.append(f"file {rep / 'trim.tsv'}\n           {goi_y(rep / 'trim.tsv')}")
            if thieu:
                for t in thieu:
                    print(f"  [BỎ QUA] không thấy {t}")
                ket_qua.append((spk, "thiếu dữ liệu vào"))
                continue
            src, rep = src_that, trim_that.parent

        trang_thai = []
        loi = False
        if la["cut"]:
            # Dấu "đã cắt xong" là manifest p1_raw, KHÔNG phải sự có mặt của file wav:
            # phiên bị ngắt giữa chừng để lại vài file, đếm file sẽ bỏ qua nốt phần còn thiếu.
            n, thieu = da_co(meta, "p1_raw.jsonl", spk, "raw_wav")
            if n and not thieu and not args.lam_lai:
                print(f"  [cut] đã có {n} file của {spk} trong p1_raw.jsonl, bỏ qua")
            else:
                if thieu:
                    print(f"  [cut] manifest có {n} file nhưng thiếu {thieu} trên đĩa (phiên Colab mới?) -> cắt lại")
                cmd = [sys.executable, "matcha_prep/audiobook_cut.py",
                       "--src-dir", str(src), "--trim", str(rep / "trim.tsv"),
                       "--spk", spk, "--config", args.config]
                if (rep / "blocks.csv").is_file():
                    cmd += ["--blocks", str(rep / "blocks.csv")]
                if args.giu_khoi_nhac:
                    cmd += ["--giu-khoi-nhac"]
                if args.lam_lai:
                    cmd += ["--ghi-de"]
                ok = chay(cmd, args.thu)
                trang_thai.append("cut " + ("ok" if ok else "LỖI"))
                loi = not ok

        if la["p2"] and not loi:
            n, thieu = da_co(meta, "p2_segments.jsonl", spk, "wav")
            if n and not thieu and not args.lam_lai:
                print(f"  [p2] đã có {n} đoạn của {spk}, bỏ qua")
            else:
                if thieu:
                    # VAD cho kết quả y hệt trên cùng audio, nên transcript p3 đã có vẫn khớp và được dùng lại
                    print(f"  [p2] manifest có {n} đoạn nhưng thiếu {thieu} file wav -> cắt lại")
                # Tới đây thì hoặc đang làm lại, hoặc manifest chưa có giọng này / thiếu file: đoạn wav nào
                # còn trên đĩa đều là rác hoặc không đủ -> luôn xóa để đánh số lại từ đầu.
                cmd = [sys.executable, "pipeline/p2_segment.py", "--config", args.config,
                       "--only", spk, "--xoa-doan-cu"]
                ok = chay(cmd, args.thu)
                trang_thai.append("p2 " + ("ok" if ok else "LỖI"))
                loi = not ok

        if la["p3"] and not loi:
            # p3 tự bỏ qua đoạn đã có kết quả (và tự bỏ kết quả cũ không còn khớp đoạn) nên chạy lại là an toàn
            cmd = [sys.executable, "pipeline/p3_transcribe.py", "--config", args.config,
                   "--only", spk, "--model", args.asr_model, "--batch-size", str(args.batch_size)]
            ok = chay(cmd, args.thu)
            trang_thai.append("p3 " + ("ok" if ok else "LỖI"))
            loi = not ok

        if loi:
            trang_thai.append("dừng nguồn này")
        ket_qua.append((spk, ", ".join(trang_thai) or "không làm gì"))
        print()

    if la["p4"]:
        print("=" * 78)
        print("p4 — lọc (một lần cho mọi giọng đã có trong p3_asr.jsonl)")
        print("=" * 78)
        cmd = [sys.executable, "pipeline/p4_filter.py", "--config", args.config,
               "--p3-model", args.asr_model, "--batch-size", str(args.batch_size)]
        if not args.khong_cer:
            cmd += ["--cer"]
        ket_qua.append(("p4 (mọi giọng)", "ok" if chay(cmd, args.thu) else "LỖI"))

    print("=" * 78)
    print("TỔNG HỢP")
    for spk, tt in ket_qua:
        print(f"  {spk:<16}{tt}")
    co_van_de = [spk for spk, tt in ket_qua if "thiếu" in tt or "LỖI" in tt]
    if any("thiếu dữ liệu vào" in tt for _, tt in ket_qua):
        print(f"\n[LỖI] có nguồn thiếu dữ liệu vào. Thư mục làm việc hiện tại: {Path.cwd()}\n"
              f"      Đường dẫn trong {args.bang} là tương đối so với thư mục này. Xem dòng [BỎ QUA] phía trên:\n"
              f"      nó in nội dung thư mục gần nhất có thật, để thấy thư mục nào chưa được chép sang\n"
              f"      hay tên bị vỡ dấu (thường do giải nén zip tạo trên Windows).")
    if not args.thu and la["p3"] and not la["p4"] and not co_van_de:
        print("\nBước tiếp (chạy MỘT LẦN cho tất cả giọng):")
        print(f"  python3 matcha_prep/chay_audiobook.py --buoc p4")
    if co_van_de:
        sys.exit(1)


if __name__ == "__main__":
    main()

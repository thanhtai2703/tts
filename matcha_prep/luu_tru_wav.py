#!/usr/bin/env python3
r"""Đóng gói các thư mục nặng (wav) thành zip, kiểm tra zip, rồi xóa bản gốc để trống ổ E.

Chạy từ E:\Research\Final (PowerShell):
  python matcha_prep\luu_tru_wav.py quet --dich "G:\My Drive\KLTN_luu_tru"
  python matcha_prep\luu_tru_wav.py dong-goi --nhom 1 --dich "G:\My Drive\KLTN_luu_tru"
  python matcha_prep\luu_tru_wav.py xoa --nhom 1 --dich "G:\My Drive\KLTN_luu_tru"          # chỉ xem trước
  python matcha_prep\luu_tru_wav.py xoa --nhom 1 --dich "G:\My Drive\KLTN_luu_tru" --that   # xóa thật

- Mỗi thư mục -> một file <ten>.zip trong --dich. Đường dẫn trong zip tính từ gốc dự án,
  nên giải nén zip vào E:\Research\Final là file về đúng chỗ cũ.
- Audio nén deflate mức 1 (wav nhỏ đi ~16-30%, nhanh); file chữ nén mức 6.
- Zip được ghi dưới tên .zip.dang_ghi, đọc lại toàn bộ để kiểm CRC và đối chiếu danh sách
  + kích thước với bản gốc, đạt mới đổi tên thành .zip và ghi danh mục
  _luu_tru/zip_drive/<ten>.tsv (đường dẫn, số byte của từng file).
- Lệnh xoa chỉ xóa file CÓ trong danh mục và còn đúng kích thước; file mới hoặc đã sửa
  sau khi đóng gói không bị động tới. Mặc định chỉ xóa file nặng (audio và checkpoint .ckpt),
  giữ md/json/html/tsv/csv và log (báo cáo vẫn đọc được tại chỗ); --tat-ca để xóa mọi file
  trong danh mục. Xóa vĩnh viễn (không qua Thùng rác), vì Thùng rác không giải phóng chỗ trống.
- Google Drive cho máy tính hiện file trên G: ngay khi ghi xong, trước khi tải lên mây. Chỉ chạy
  xoa --that khi biểu tượng Google Drive báo đã tải lên xong (không còn file đang tải lên).
- Cần lại một file đã xóa: mở zip trên G: và giải nén đúng file đó vào E:\Research\Final.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

GOC_MAC_DINH = Path(__file__).resolve().parent.parent
AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}
NANG = AUDIO | {".ckpt"}      # file nặng: nén mức 1 (nhanh), lệnh xoa mặc định chỉ xóa loại này
GB = 1024 ** 3

# Nhóm 1: thư mục nghe/đánh giá đã xong (tạo lại được). Nhóm 2: dữ liệu cắt trung gian
# (tạo lại được từ data/Raw). Nhóm 3: audio gốc tải về (khó tìm lại nhất).
# Nhóm 4 (03/12/2026): số đo của giai đoạn A, C và so vocoder, đã đóng; giai_doan_a/c sinh ra sau khi
# do_de_cuong được đóng gói nên có zip riêng. Nhóm 5: 41 checkpoint mô hình nền cũ (≤ 200k); G1 dùng
# mốc 400k ở runs/matcha_pho_nen_tiep, web dùng ct_abc.
NHOM = {
    "1": ["listen_nen_val", "listen_nen_zs", "listen_test_pabs", "listen_test_pabs_zs",
          "listen_test_pabu", "listen_v2_v2b", "listen_nghe_thu", "do_cong3", "do_de_cuong",
          "data/_nghe"],
    "2": ["data/Processed", "data/Processed_v2"],
    "3": ["data/Raw"],
    "4": ["do_de_cuong/giai_doan_a", "do_de_cuong/giai_doan_c", "do_vocoder"],
    "5": ["runs/matcha_pho_nen"],
}


def gb(b: float) -> str:
    return f"{b / GB:.2f} GB"


def ten_zip(rel: str) -> str:
    return rel.replace("\\", "/").strip("/").replace("/", "__")


class TienDo:
    def __init__(self, nhan: str, tong: int):
        self.nhan, self.tong, self.xong = nhan, max(tong, 1), 0
        self.t0 = self.t_in = time.time()

    def them(self, b: int, cuoi: bool = False):
        self.xong += b
        now = time.time()
        if not cuoi and now - self.t_in < 3:
            return
        self.t_in = now
        tg = max(now - self.t0, 1e-6)
        toc = self.xong / tg
        con = (self.tong - self.xong) / toc if toc > 0 else 0
        print(f"   {self.nhan}: {self.xong / self.tong:5.1%}  {gb(self.xong)}/{gb(self.tong)}"
              f"  {toc / 1e6:5.1f} MB/s  còn ~{con / 60:4.1f} phút", flush=True)


def liet_ke(goc: Path, rel: str) -> list[tuple[str, int]]:
    ra = []
    for d, dirs, files in os.walk(goc / rel):
        dirs.sort()
        for f in sorted(files):
            p = Path(d) / f
            ra.append((p.relative_to(goc).as_posix(), p.stat().st_size))
    return ra


def doc_danh_muc(mf: Path) -> tuple[dict, list[tuple[str, int]]]:
    dau, ds = {}, []
    for dong in mf.read_text(encoding="utf-8").splitlines():
        if dong.startswith("#"):
            for cap in dong[1:].split():
                k, _, v = cap.partition("=")
                dau[k] = v
        elif dong:
            rp, sz = dong.rsplit("\t", 1)
            ds.append((rp, int(sz)))
    return dau, ds


def kiem_zip(zp: Path, ds: list[tuple[str, int]]) -> None:
    """Đối chiếu danh sách + kích thước, rồi đọc giải nén mọi file (ZipExtFile tự kiểm CRC)."""
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
        trong_zip = {i.filename: i.file_size for i in infos}
        mong = dict(ds)
        if trong_zip != mong:
            thieu = sorted(set(mong) - set(trong_zip))[:5]
            lech = sorted(k for k in mong if k in trong_zip and trong_zip[k] != mong[k])[:5]
            raise RuntimeError(f"danh sách zip khác bản gốc (thiếu {thieu}, lệch kích thước {lech})")
        td = TienDo("kiểm CRC", sum(i.file_size for i in infos))
        for i in infos:
            with z.open(i) as f:
                while True:
                    k = f.read(1 << 20)
                    if not k:
                        break
                    td.them(len(k))
        td.them(0, cuoi=True)


def dong_goi(goc: Path, rel: str, dich: Path, danh_muc: Path, lam_lai: bool) -> None:
    ten = ten_zip(rel)
    zp, mf = dich / f"{ten}.zip", danh_muc / f"{ten}.tsv"
    print(f"\n== {rel}  ->  {zp}")
    if not (goc / rel).is_dir():
        print("   không có thư mục này -> bỏ qua")
        return
    if zp.exists() and mf.exists() and not lam_lai:
        print("   đã đóng gói và kiểm xong trước đó -> bỏ qua (--lam-lai để làm lại)")
        return
    ds = liet_ke(goc, rel)
    if not ds:
        print("   thư mục rỗng -> bỏ qua")
        return
    tong = sum(s for _, s in ds)
    trong = shutil.disk_usage(dich).free
    print(f"   {len(ds)} file, {gb(tong)}; chỗ trống ở đích {gb(trong)}")
    if trong < tong + GB // 2:
        raise SystemExit(f"   KHÔNG ĐỦ CHỖ ở {dich}: cần tối đa {gb(tong)} + 0.5 GB dự phòng")

    tam = zp.with_name(zp.name + ".dang_ghi")
    t0 = time.time()
    td = TienDo("đóng gói", tong)
    with zipfile.ZipFile(tam, "w", allowZip64=True, strict_timestamps=False) as z:
        for rp, sz in ds:
            muc = 1 if Path(rp).suffix.lower() in NANG else 6
            z.write(goc / rp, rp, compress_type=zipfile.ZIP_DEFLATED, compresslevel=muc)
            td.them(sz)
    td.them(0, cuoi=True)

    try:
        kiem_zip(tam, ds)
    except Exception as e:
        raise SystemExit(f"   KIỂM ZIP THẤT BẠI: {e}\n   giữ lại {tam} để xem; chưa ghi danh mục, "
                         "lệnh xoa sẽ không xóa thư mục này") from e
    os.replace(tam, zp)
    zb = zp.stat().st_size
    danh_muc.mkdir(parents=True, exist_ok=True)
    tmp_mf = mf.with_name(mf.name + ".tmp")
    with open(tmp_mf, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# zip={zp.name} zip_byte={zb} so_file={len(ds)} tong_byte={tong} "
                f"ngay={dt.datetime.now().isoformat(timespec='seconds')}\n")
        for rp, sz in ds:
            f.write(f"{rp}\t{sz}\n")
    os.replace(tmp_mf, mf)
    print(f"   XONG: zip {gb(zb)} ({zb:,} byte, bằng {zb / tong:.0%} bản gốc), "
          f"{(time.time() - t0) / 60:.1f} phút; danh mục {mf}")


def xoa(goc: Path, rel: str, dich: Path, danh_muc: Path, that: bool, tat_ca: bool) -> int:
    ten = ten_zip(rel)
    zp, mf = dich / f"{ten}.zip", danh_muc / f"{ten}.tsv"
    print(f"\n== {rel}")
    if not mf.exists():
        print("   chưa đóng gói (không có danh mục) -> KHÔNG xóa")
        return 0
    dau, ds = doc_danh_muc(mf)
    if not zp.exists() or zp.stat().st_size != int(dau["zip_byte"]):
        print(f"   {zp} không có hoặc sai kích thước (danh mục ghi {int(dau['zip_byte']):,} byte)"
              " -> KHÔNG xóa")
        return 0
    se_xoa, giu, doi, mat = [], 0, [], 0
    for rp, sz in ds:
        p = goc / rp
        if not p.exists():
            mat += 1
        elif p.stat().st_size != sz:
            doi.append(rp)
        elif not tat_ca and p.suffix.lower() not in NANG:
            giu += 1
        else:
            se_xoa.append((p, sz))
    tong = sum(s for _, s in se_xoa)
    print(f"   zip trên đích: {zp.name} {int(dau['zip_byte']):,} byte (khớp danh mục)")
    print(f"   {'XÓA' if that else 'sẽ xóa'} {len(se_xoa)} file = {gb(tong)}; giữ {giu} file "
          f"không phải audio/checkpoint; {mat} file đã không còn")
    if doi:
        print(f"   {len(doi)} file đã đổi kích thước sau khi đóng gói -> giữ nguyên, ví dụ {doi[:3]}")
    if not that:
        return tong
    td = TienDo("xóa", tong)
    for p, sz in se_xoa:
        p.unlink()
        td.them(sz)
    td.them(0, cuoi=True)
    for d, _, _ in os.walk(goc / rel, topdown=False):
        try:
            os.rmdir(d)          # chỉ xóa được thư mục đã rỗng
        except OSError:
            pass
    return tong


def quet(goc: Path, dich: Path | None, danh_muc: Path) -> None:
    print(f"Gốc dự án: {goc}  (trống {gb(shutil.disk_usage(goc).free)})")
    if dich is not None and dich.exists():
        print(f"Đích: {dich}  (trống {gb(shutil.disk_usage(dich).free)})")
    for k, ds in NHOM.items():
        print(f"\nNhóm {k}:")
        for rel in ds:
            tong = am = 0
            for d, _, files in os.walk(goc / rel):
                for f in files:
                    s = (Path(d) / f).stat().st_size
                    tong += s
                    am += s if Path(f).suffix.lower() in NANG else 0
            mf = danh_muc / f"{ten_zip(rel)}.tsv"
            tt = "chưa đóng gói"
            if mf.exists():
                dau, _ = doc_danh_muc(mf)
                tt = f"đã đóng gói ({gb(int(dau['zip_byte']))} zip)" + (" , đã xóa file nặng" if am == 0 else "")
            print(f"   {rel:24s} {gb(tong):>10s}  nặng {gb(am):>10s}   {tt}")


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goc", type=Path, default=GOC_MAC_DINH, help="gốc dự án (mặc định E:\\Research\\Final)")
    ap.add_argument("--danh-muc", type=Path, default=None, help="mặc định <goc>/_luu_tru/zip_drive")
    sub = ap.add_subparsers(dest="lenh", required=True)
    for ten in ("quet", "dong-goi", "xoa"):
        s = sub.add_parser(ten)
        s.add_argument("thu_muc", nargs="*", help="đường dẫn tương đối từ gốc, vd data/Raw")
        s.add_argument("--nhom", default="", help="vd 1 hoặc 1,2 hoặc 1,2,3")
        s.add_argument("--dich", type=Path, required=(ten != "quet"),
                       help='thư mục chứa zip, vd "G:\\My Drive\\KLTN_luu_tru"')
        if ten == "dong-goi":
            s.add_argument("--lam-lai", action="store_true")
        if ten == "xoa":
            s.add_argument("--that", action="store_true", help="xóa thật (không có thì chỉ xem trước)")
            s.add_argument("--tat-ca", action="store_true", help="xóa cả file không phải audio/checkpoint")
    a = ap.parse_args()
    goc = a.goc.resolve()
    danh_muc = a.danh_muc or goc / "_luu_tru" / "zip_drive"

    if a.lenh == "quet":
        quet(goc, a.dich, danh_muc)
        return
    nhom = [k.strip() for k in a.nhom.split(",") if k.strip()]
    if any(k not in NHOM for k in nhom):
        raise SystemExit(f"--nhom chỉ nhận {','.join(NHOM)}")
    ds = [r for k in nhom for r in NHOM[k]] + list(a.thu_muc)
    ds = list(dict.fromkeys(r.replace("\\", "/").strip("/") for r in ds))
    if not ds:
        raise SystemExit("chưa chọn thư mục: dùng --nhom 1,2,3 hoặc ghi đường dẫn")
    for r in ds:
        p = (goc / r).resolve()
        if p == goc or goc not in p.parents:
            raise SystemExit(f"{r}: phải là thư mục con bên trong {goc}")
    a.dich.mkdir(parents=True, exist_ok=True)
    if a.lenh == "dong-goi":
        for r in ds:
            dong_goi(goc, r, a.dich, danh_muc, a.lam_lai)
    else:
        tong = sum(xoa(goc, r, a.dich, danh_muc, a.that, a.tat_ca) for r in ds)
        if a.that:
            print(f"\nĐã giải phóng {gb(tong)}. Ổ gốc còn trống {gb(shutil.disk_usage(goc).free)}.")
        else:
            print(f"\nTổng sẽ giải phóng {gb(tong)}. Đây là xem trước — thêm --that để xóa thật, SAU KHI "
                  "Google Drive báo đã tải lên xong.")


if __name__ == "__main__":
    main()

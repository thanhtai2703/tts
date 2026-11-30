#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7): P1 (cách lấy độ dài K0/K1/K2, đệm câu ngắn, audio mẫu và tốc độ của
hong_nhung) và 2a (thẻ điều khiển nhịp). Bốn lệnh:

  tao-the       (máy nhà, CPU) chọn 30 câu val (6 mỗi giọng) và một thẻ ngẫu nhiên cho mỗi câu (ngắt / nhấn / chậm / nhanh,
                cân bằng 8/8/7/7) -> data/matcha/giai_doan_a/the_2a.tsv (chỉ số theo từ IPA, như synth_checkpoints.ap_the)
  ds-tieng-anh  (máy nhà, CPU, cần espeak) câu có từ nước ngoài trong val 200 và val ngắn
                -> data/matcha/giai_doan_a/cau_tieng_anh.tsv
  phan-tich     (Colab, sau do_giai_doan_a.sh) áp luật 1 của P1 cho K1, K2 so với K0 trên val 200; tính số đo của đệm câu
                ngắn (val ngắn), của 2a và của hong_nhung cho cả ba cách lấy độ dài; tạo MỌI trang nghe cần cho các luật sau,
                để không phải mở Colab lần nữa -> <out>/bao_cao_giai_doan_a.md, tom_tat.json, nghe/index.html
  quyet         (máy nhà) đọc tom_tat.json và các file ket_qua_*.csv tải từ trang nghe -> áp luật 2–5 của P1 và luật của 2a,
                ghi quyet_dinh.md (cấu hình web, P4 có cần không)

Bỏ tiếng Anh (sửa 25/11/2026, SAU lần đo đầu, theo quyết định của nhóm: giai đoạn này chưa xử lý từ nước ngoài, P2 đã bỏ):
phan-tich và quyet bỏ các câu trong cau_tieng_anh.tsv khỏi mọi số đo và cặp nghe (--bo-cau "" để tính như lần đo đầu).
Trang nghe vẫn rút câu như trước khi lọc rồi mới thay câu bị bỏ bằng câu khác cùng giọng, nên trang không có câu bị bỏ giữ
y hệt lần đo đầu.

Luật (viết trước khi có số, mục 3.7; sửa 23/11/2026 trước khi đo: biên lỗi mới +1,0 điểm như đợt 18/11 thay cho +0,5, vì
nửa khoảng tin cậy của hiệu lỗi mới trên 200 câu đã là 0,7–0,9 điểm; K1 lấy trung bình thường, không cắt tỉa):
  P1-1 rào, so từng cặp câu với K0: cận trên của hiệu lỗi mới <= +1,0 điểm; độ dài TB trong 0,95–1,05; phân loại phong cách
       giảm <= 5 điểm; và (ngừng thêm giảm >= 0,2 chỗ/câu hoặc ngừng ở phẩy tăng >= 5 điểm, khoảng tin cậy không chứa 0)
  P1-2 bản qua rào có lỗi mới thấp nhất (chênh < 0,3 điểm: bản ít ngừng thêm hơn) nghe A/B 15 cặp với K0; áp dụng khi thắng
       nhiều hơn thua và không bị đánh dấu "kéo dài" hay "ngắt sai" nhiều hơn; thua thì nghe bản sau; không bản nào: K0
  P1-3 P4 cần làm khi K1 qua rào nhưng thua A/B và ô "đều đều" được đánh cho K1 ở >= 5/15 cặp
  P1-4 đệm câu ngắn (cùng cách lấy độ dài đã chọn): trên val ngắn lỗi mới giảm (cận trên < 0) hoặc |tốc độ sinh/thật - 1|
       giảm >= 0,1; và A/B 10 câu ngắn thắng nhiều hơn thua
  P1-5 hong_nhung: A/B 10 cặp 001414 so với 000010 thắng nhiều hơn thua, "dính chữ" không nhiều hơn; rồi tốc độ 0,9 so với
       1,0 (cùng luật) với audio mẫu đã chọn
  2a   30 câu có thẻ so với chính câu đó không thẻ, cùng seed: cận trên của hiệu lỗi mới <= +1,0 điểm; nghe 10 mẫu, >= 7 mẫu
       tự nhiên hoặc chấp nhận được

  python matcha_prep/giai_doan_a.py tao-the
  python matcha_prep/giai_doan_a.py ds-tieng-anh
  python matcha_prep/giai_doan_a.py phan-tich --val200 <OUT>/val200 --val-ngan <OUT>/val_ngan --out <OUT>/_giai_doan_a
  python matcha_prep/giai_doan_a.py quyet --tom-tat <...>/tom_tat.json --csv-dir <thư mục chứa ket_qua_*.csv>
"""
import argparse
import csv
import html
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

CK = "ct_abc_step019999"
LS09 = 1.1111111                            # tốc độ 0,9 = length_scale 1/0,9 (do_giai_doan_a.sh truyền đúng chuỗi này)
CACH = {"k0": "mau", "k1": "tb", "k2": "chan"}
TEN_CACH = {"k0": "K0 (một mẫu, như cũ)", "k1": "K1 (trung bình 16 mẫu)", "k2": "K2 (một mẫu, chặn ngừng)"}
NGUONG = {"loi_tang": 1.0, "dai": (0.95, 1.05), "pc_giam": 5.0, "them_giam": 0.2, "phay_tang": 5.0, "chenh_loi": 0.3,
          "toc_giam": 0.1, "cham_dat": 7, "deu_p4": 5}
DAU_P1 = ["kéo dài", "ngắt sai", "dính chữ", "đều đều", "rè"]
DAU_NGAN = ["kéo dài", "ngắt sai", "dính chữ", "vết cắt", "rè"]
DAU_HN = ["dính chữ", "kéo dài", "ngắt sai", "rè"]
STOP = set("là và của có những các một thì mà đã được cho với này đó ở trong không cũng như để khi lại đến ra vào từ bị sẽ "
           "đang rồi nhưng nên vì nếu hay hoặc thế nào gì ấy kia đây nữa lên xuống".split())
NGAT = {"Audiobook": 0.71, "News": 0.32}
BO_CAU = ROOT / "data/matcha/giai_doan_a/cau_tieng_anh.tsv"


def ten(cach="mau", dem=False, the=False, ls=None, nhan=None, ck=CK) -> str:
    """Tên thư mục synth_checkpoints.py sinh cho cấu hình giai đoạn A (T 0,3, seed theo câu, HiFi-GAN tinh chỉnh, ID + audio
    mẫu): dựng lại đúng thứ tự hậu tố của synth_checkpoints.main."""
    t = f"{ck}_round_t0.3" + (f"_ls{ls:g}" if ls is not None else "")
    t += {"mau": "", "tb": "_k1", "chan": "_k2"}[cach] + "_sc" + ("_dem" if dem else "") + ("_the" if the else "")
    return t + "_hifigan_ft_idaudio" + (f"_{nhan}" if nhan else "")


def doc_tsv(p) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def doc_bo(p) -> set[str]:
    """id các câu bỏ khỏi số đo và cặp nghe (cột id của cau_tieng_anh.tsv); p rỗng: không bỏ câu nào."""
    if not p:
        return set()
    if not Path(p).is_file():
        sys.exit(f"[LỖI] không thấy {p} (tạo bằng: python matcha_prep/giai_doan_a.py ds-tieng-anh; --bo-cau \"\" để không bỏ)")
    return {r["id"] for r in doc_tsv(p)}


# ------------------------------------------------------------------ ds-tieng-anh

def cmd_ds_tieng_anh(a):
    """Câu có từ nước ngoài trong val 200 (5 giọng) và val ngắn -> a.out (id, tap, ten, tu). Từ nước ngoài: không theo cấu
    trúc âm tiết tiếng Việt hoặc có f, j, w, z (như build_da_giong.tu_la), hoặc espeak "vi" tự chuyển sang tiếng khác khi
    phiên âm (cờ ngôn ngữ "(en)" khi language_switch="keep-flags"; bắt được "ok", "eu"). Chỉ để lọc tập đo, không đổi IPA."""
    import vi_frontend
    from build_da_giong import _AM_TIET
    from phonemizer.backend import EspeakBackend

    vi_frontend._espeak()                       # nạp thư viện espeak và kiểm phiên bản như frontend
    co_co = EspeakBackend("vi", preserve_punctuation=False, language_switch="keep-flags", with_stress=True, tie=True)
    nho = {}

    def tu_ngoai(text: str) -> list[str]:
        out = []
        for w in vi_frontend.words_of(text):
            w = w.rstrip(".,!?;:'")
            if w and w not in nho:
                nho[w] = (not _AM_TIET.match(w) or re.search(r"[fjwz]", w) is not None
                          or "(" in co_co.phonemize([w], strip=True)[0])
            if w and nho[w]:
                out.append(w)
        return out

    data = Path(a.data)
    meta = {r["id"]: r for r in doc_tsv(data / "metadata.tsv")}
    hang = []
    for ln in open(data / "filelists" / "val.txt", encoding="utf-8"):
        if ln.strip() and int(ln.split("|")[1]) in a.ids:
            i = Path(ln.split("|")[0]).stem
            hang.append(("val200", meta[i]))
    hang += [("val_ngan", r) for r in doc_tsv(Path(a.data_ngan) / "metadata.tsv") if int(r["spk"]) in a.ids]
    dem, co = Counter(), []
    for tap, r in hang:
        dem[tap] += 1
        w = tu_ngoai(r["text_norm"])
        if w:
            co.append((r["id"], tap, r["ten"], " ".join(w)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\ttap\tten\ttu\n" + "".join("\t".join(x) + "\n" for x in co))
    for tap in ("val200", "val_ngan"):
        x = [c for c in co if c[1] == tap]
        print(f"[{tap}] {len(x)}/{dem[tap]} có từ nước ngoài; theo giọng {dict(Counter(c[2] for c in x))}")
    print(f"[XONG] {out}")


# ------------------------------------------------------------------ tao-the

def chon_the(loai: str, ipa_tu: list[str], van_tu: list[str], rng, giay: float):
    n = len(ipa_tu)
    co_dau = [w[-1] in ",.;:!?" for w in ipa_tu]
    if loai == "nhan":
        ung = [j for j in range(2, n - 2) if not co_dau[j] and van_tu[j].strip(",.;:!?").lower() not in STOP]
        if not ung:
            return None
        j = rng.choice(ung)
        return {"loai": "nhan", "a": j, "b": j}
    if loai in ("cham", "nhanh"):
        L = rng.randint(3, 6)
        ung = [j for j in range(0, n - L + 1) if not any(co_dau[j:j + L - 1])]
        if not ung:
            return None
        j = rng.choice(ung)
        return {"loai": loai, "a": j, "b": j + L - 1}
    ung = [k for k in range(2, n - 3) if not co_dau[k]]
    if not ung:
        return None
    return {"loai": "ngat", "sau": rng.choice(ung), "giay": giay}


def van_co_the(van_tu: list[str], t: dict) -> tuple[str, str, str]:
    """(văn bản có thẻ, html đánh dấu, mô tả ngắn)."""
    tu = list(van_tu)
    hl = [html.escape(w) for w in van_tu]
    if t["loai"] == "ngat":
        k = t["sau"]
        tu[k] += f" [ngắt {t['giay']:g}]".replace(".", ",")
        hl[k] += f" <mark>[ngắt {t['giay']:g}]</mark>".replace(".", ",")
        return " ".join(tu), " ".join(hl), f"[ngắt] {t['giay']:g} s sau \"{van_tu[k].strip(',.;:!?')}\"".replace(".", ",", 1)
    ten_the = {"nhan": "nhấn", "cham": "chậm", "nhanh": "nhanh"}[t["loai"]]
    a, b = t["a"], t["b"]
    tu[a] = f"[{ten_the}]" + tu[a]
    tu[b] = tu[b] + f"[/{ten_the}]"
    hl[a] = "<mark>" + hl[a]
    hl[b] = hl[b] + "</mark>"
    cum = " ".join(w.strip(",.;:!?") for w in van_tu[a:b + 1])
    return " ".join(tu), " ".join(hl), f"[{ten_the}] \"{cum}\""


def cmd_tao_the(a):
    data = Path(a.data)
    meta = {r["id"]: r for r in doc_tsv(data / "metadata.tsv")}
    pc = {int(r["id"]): r["phong_cach"] for r in doc_tsv(a.speakers)}
    fl = [ln.rstrip("\n").split("|", 2) for ln in open(data / "filelists" / "val.txt", encoding="utf-8") if ln.strip()]
    rng = random.Random(a.seed)
    loai = ["ngat"] * 8 + ["nhan"] * 8 + ["cham"] * 7 + ["nhanh"] * 7
    rng.shuffle(loai)
    theo_giong = {}
    for p, spk, ipa in fl:
        if int(spk) in a.ids:
            theo_giong.setdefault(int(spk), []).append((Path(p).stem, ipa))
    hang, k = [], 0
    for s in a.ids:
        ds = theo_giong[s][:]
        rng.shuffle(ds)
        dung = 0
        for uid, ipa in ds:
            if dung == a.cau_moi_giong:
                break
            ipa_tu = ipa.split(" ")
            van_tu = meta[uid]["text_norm"].replace("-", " ").split()
            if len(ipa_tu) != len(van_tu):
                continue
            t = chon_the(loai[k], ipa_tu, van_tu, rng, NGAT.get(pc[s], 0.5))
            if t is None:
                continue
            van, hl, mo_ta = van_co_the(van_tu, t)
            hang.append({"id": uid, "spk": s, "ten": meta[uid]["ten"], "loai": t["loai"],
                         "the": json.dumps([t], ensure_ascii=False), "mo_ta": mo_ta, "text_the": van, "html": hl})
            dung += 1
            k += 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cot = list(hang[0])
    with out.open("w", encoding="utf-8", newline="\n") as fh:     # ghi tay: JSON có dấu nháy kép, đọc lại bằng QUOTE_NONE
        fh.write("\t".join(cot) + "\n")
        for h in hang:
            fh.write("\t".join(str(h[c]).replace("\t", " ") for c in cot) + "\n")
    print(f"[XONG] {out}: {len(hang)} câu, thẻ {dict(Counter(h['loai'] for h in hang))}")
    for h in hang[:4]:
        print(f"  {h['id']}: {h['mo_ta']} | {h['text_the']}")


# ------------------------------------------------------------------ phan-tich

def f_h(h, nd=2, nhan=1.0) -> str:
    if not h["n"]:
        return "—"
    s = f"{h['tb'] * nhan:+.{nd}f}"
    return s + (f" [{h['lo'] * nhan:+.{nd}f}; {h['hi'] * nhan:+.{nd}f}]" if math.isfinite(h["lo"]) else "")


def bang(dau, dong) -> list[str]:
    return ["| " + " | ".join(dau) + " |", "|" + "---|" * len(dau)] + ["| " + " | ".join(map(str, r)) + " |" for r in dong]


def rao_p1(D, c, moc) -> dict:
    """Luật P1-1 cho cấu hình c so với mốc K0: các hiệu ghép cặp và kết luận."""
    h_loi, h_pc, h_them, h_phay = (D.hieu(c, moc, k) for k in ("loi_moi", "pc", "them", "phay"))
    dai = D.tb(c, "dai")[0]
    hi_loi = h_loi["hi"] if math.isfinite(h_loi["hi"]) else h_loi["tb"]
    vi_pham = []
    if not (h_loi["n"] and hi_loi <= NGUONG["loi_tang"]):
        vi_pham.append(f"lỗi mới: cận trên {hi_loi:+.2f} > +{NGUONG['loi_tang']:g}")
    if not (math.isfinite(dai) and NGUONG["dai"][0] <= dai <= NGUONG["dai"][1]):
        vi_pham.append(f"độ dài {dai:.3f} ngoài 0,95–1,05")
    if h_pc["n"] and 100 * h_pc["tb"] < -NGUONG["pc_giam"]:
        vi_pham.append(f"phong cách {100 * h_pc['tb']:+.1f} điểm")
    them_ok = h_them["n"] >= 2 and h_them["tb"] <= -NGUONG["them_giam"] and h_them["hi"] < 0
    phay_ok = h_phay["n"] >= 2 and 100 * h_phay["tb"] >= NGUONG["phay_tang"] and h_phay["lo"] > 0
    if not (them_ok or phay_ok):
        vi_pham.append("ngừng thêm không giảm đủ 0,2 chỗ/câu và ngừng ở phẩy không tăng đủ 5 điểm (có ý nghĩa)")
    return {"cond": c, "loi": h_loi, "pc": h_pc, "them": h_them, "phay": h_phay, "dai": dai, "qua": not vi_pham,
            "vi_pham": vi_pham, "loi_tb": D.tb(c, "loi_moi")[0], "them_tb": D.tb(c, "them")[0]}


def rut(pool: list[str], k: int, rng, bo: set, khoa: str) -> list[str]:
    """k mục ngẫu nhiên của pool. Mục thuộc bo được thay tại chỗ bằng mục khác của pool, rút bằng bộ sinh riêng (khoa), nên
    rng tiêu đúng như khi chưa lọc: lựa chọn không có mục bị bỏ giữ y hệt lần đo đầu."""
    chon = rng.sample(pool, min(k, len(pool)))
    if any(i in bo for i in chon):
        con = [i for i in pool if i not in bo and i not in chon]
        random.Random(khoa).shuffle(con)
        chon = [i for i in (x if x not in bo else (con.pop() if con else None) for x in chon) if i is not None]
    return chon


def chon_cau(D, ids, k, rng, bo=frozenset()) -> list[str]:
    """k câu ngẫu nhiên mỗi giọng trong ids (câu thuộc bo được thay bằng câu khác cùng giọng, xem rut)."""
    out = []
    for g in D.giongs:
        iz = [i for i in ids if D.ten[i] == g]
        out += rut(iz, k, rng, bo, f"{g}|{len(iz)}|{k}")
    return out


def cap_ab(D, ids, moi, cu, van) -> list[dict]:
    return [{"giong": D.ten[i], "cau": i, "text": van.get(i, ""), "wav_moi": D.listen / moi / f"{i}.wav",
             "wav_cu": D.listen / cu / f"{i}.wav"} for i in ids
            if (D.listen / moi / f"{i}.wav").is_file() and (D.listen / cu / f"{i}.wav").is_file()]


def cmd_phan_tich(a):
    from chot_phuong_an import DuLieu, co_y_nghia_giam
    from trang_nghe import tao_muc_luc, tao_trang_ab, tao_trang_cham

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nghe = out / "nghe"
    v200, vn = Path(a.val200), Path(a.val_ngan)
    D = DuLieu(v200, Path(a.bc200 or v200 / "_bao_cao"), 25.0, 0.2)
    Dn = DuLieu(vn, Path(a.bc_ngan or vn / "_bao_cao"), 25.0, 0.2)
    bo = doc_bo(a.bo_cau)
    tat_ca, tat_ca_n = D.ids[:], Dn.ids[:]          # trước khi lọc: trang nghe rút từ đây rồi thay câu bị bỏ (rut)
    D.ids = [i for i in tat_ca if i not in bo]      # mọi số đo: chỉ câu còn lại
    Dn.ids = [i for i in tat_ca_n if i not in bo]
    van = {r["id"]: r["text_norm"] for r in doc_tsv(Path(a.data200) / "metadata.tsv")}
    van_n = {r["id"]: r for r in doc_tsv(Path(a.data_ngan) / "metadata.tsv")}
    the = {r["id"]: r for r in doc_tsv(a.the)}
    can = [ten(c) for c in CACH.values()] + [ten(c, the=True) for c in CACH.values()]
    can += [ten(c, nhan="hn1414") for c in CACH.values()] + [ten(c, ls=LS09) for c in CACH.values()]
    can += [ten(c, ls=LS09, nhan="hn1414") for c in CACH.values()]
    thieu = [c for c in can if c not in D.conds] + [c for c in [ten(x) for x in CACH.values()] +
                                                     [ten(x, dem=True) for x in CACH.values()] if c not in Dn.conds]
    if thieu:
        sys.exit(f"[LỖI] thiếu cấu hình (chưa sinh hoặc chưa đo): {thieu}")
    the_goc = [i for i in the if i in tat_ca]
    the_ids = [i for i in the_goc if i not in bo]
    hn_goc = [i for i in tat_ca if D.ten[i] == "hong_nhung"]
    so_bo = {"val200": len(tat_ca) - len(D.ids), "val_ngan": len(tat_ca_n) - len(Dn.ids), "the": len(the_goc) - len(the_ids)}
    tt = {"nguong": NGUONG, "ck": CK, "bo_cau": {"file": str(a.bo_cau or ""), **so_bo}, "p1": {}, "dem": {}, "the": {},
          "hong_nhung": {}, "trang": {}}
    L = ["# Giai đoạn A: kết quả đo và trang nghe", "",
         "_Sinh bởi `matcha_prep/giai_doan_a.py phan-tich`. Luật ở docs/KE_HOACH_KHOA_LUAN.md mục 3.7 và đầu script._", "",
         f"Val {len(D.ids)} câu (ID + audio mẫu, T 0,3, 10 bước, seed theo câu, HiFi-GAN tinh chỉnh `g_00050000`); val ngắn "
         f"{len(Dn.ids)} đoạn. Hiệu = cấu hình − K0, ghép cặp theo câu, [khoảng tin cậy 95 %].", ""]
    if a.bo_cau:
        L += [f"Đã bỏ câu có từ nước ngoài (`{Path(a.bo_cau).name}`; sửa 25/11/2026 sau lần đo đầu, mục 3.7): val 200 bỏ "
              f"{so_bo['val200']}/{len(tat_ca)} câu, val ngắn {so_bo['val_ngan']}/{len(tat_ca_n)} đoạn, 2a "
              f"{so_bo['the']}/{len(the_goc)} câu. Trang nghe thay các câu đó bằng câu khác cùng giọng.", ""]

    # ---- P1-1
    moc = ten("mau")
    L += ["## P1. Cách lấy độ dài: luật 1 (rào)", ""]
    dong, ket = [], {}
    for k in ("k1", "k2"):
        r = rao_p1(D, ten(CACH[k]), moc)
        ket[k] = r
        dong.append([TEN_CACH[k], f_h(r["loi"]), f"{r['dai']:.3f}", f_h(r["pc"], 1, 100), f_h(r["them"]),
                     f_h(r["phay"], 1, 100), "**qua**" if r["qua"] else "không qua: " + "; ".join(r["vi_pham"])])
    L += bang(["Cấu hình", "lỗi mới (điểm)", "độ dài TB", "phong cách (điểm)", "ngừng thêm/câu", "ngừng ở phẩy (điểm)",
               "rào"], [[TEN_CACH["k0"], f"{D.tb(moc, 'loi_moi')[0]:.2f} (mức)", f"{D.tb(moc, 'dai')[0]:.3f}",
                         f"{100 * D.tb(moc, 'pc')[0]:.1f} (mức)", f"{D.tb(moc, 'them')[0]:.2f} (mức)",
                         f"{100 * D.tb(moc, 'phay')[0]:.1f} (mức)", "mốc"]] + dong) + [""]
    qua = [k for k in ("k1", "k2") if ket[k]["qua"]]
    qua.sort(key=lambda k: ket[k]["loi_tb"])
    if len(qua) == 2 and abs(ket[qua[0]]["loi_tb"] - ket[qua[1]]["loi_tb"]) < NGUONG["chenh_loi"]:
        qua.sort(key=lambda k: ket[k]["them_tb"])
    tt["p1"] = {"ket": {k: {"qua": v["qua"], "vi_pham": v["vi_pham"], "loi": v["loi"], "dai": v["dai"], "pc": v["pc"],
                            "them": v["them"], "phay": v["phay"], "loi_tb": v["loi_tb"], "them_tb": v["them_tb"]}
                        for k, v in ket.items()}, "thu_tu": qua}
    nhom = []
    trang_p1 = []
    for n, k in enumerate(qua, 1):
        ids = chon_cau(D, tat_ca, 3, random.Random(a.seed + n), bo)
        ma = f"p1_{k}"
        so = tao_trang_ab(nghe / f"p1_{n}_{k}", cap_ab(D, ids, ten(CACH[k]), moc, van), ma,
                          f"P1 – trang {n}: {TEN_CACH[k]} so với K0",
                          "Hai cách lấy độ dài khi sinh (nhịp, chỗ ngừng). Ô <b>đều đều</b>: nhịp đều như máy, mọi dấu phẩy "
                          "ngừng y như nhau.", TEN_CACH[k], "K0", DAU_P1, ["kéo dài", "ngắt sai"], a.seed + n)
        trang_p1.append((f"p1_{n}_{k}", f"Trang {n}: {TEN_CACH[k]} so với K0 ({so} cặp)",
                         "nghe trang 1 trước; chỉ nghe trang 2 nếu trang 1 ra GIỮ K0"))
        tt["trang"][ma] = f"p1_{n}_{k}"
    L += [f"Thứ tự nghe A/B (luật 2): {', '.join(TEN_CACH[k] for k in qua) if qua else 'không bản nào qua rào: giữ K0'}.",
          ""]
    if trang_p1:
        nhom.append(("Bước 1. P1: cách lấy độ dài", trang_p1))

    # ---- đệm câu ngắn, 2a, hong_nhung cho cả ba cách (trang theo cách được chọn ở bước 1)
    L += ["## P1. Đệm câu ngắn (val ngắn), theo từng cách lấy độ dài", ""]
    dong = []
    for k, c in CACH.items():
        a_, b_ = ten(c, dem=True), ten(c)
        h_loi = Dn.hieu(a_, b_, "loi_moi")
        d = []
        for i in Dn.ids:
            try:
                g, x, y = (float(Dn.R[(cc, i)]["toc_do"]) for cc in ("_goc", a_, b_))
            except (KeyError, ValueError):
                continue
            if all(math.isfinite(v) and v > 0 for v in (g, x, y)):
                d.append(abs(x / g - 1) - abs(y / g - 1))
        tb_d = sum(d) / len(d) if d else math.nan
        dat = co_y_nghia_giam(h_loi) or (math.isfinite(tb_d) and tb_d <= -NGUONG["toc_giam"])
        tt["dem"][k] = {"loi": h_loi, "toc_lech_tb": tb_d, "n_toc": len(d), "dat_so_do": dat}
        r_b = [float(Dn.R[(b_, i)]["toc_do"]) / float(Dn.R[("_goc", i)]["toc_do"]) for i in Dn.ids
               if (b_, i) in Dn.R and Dn.R[(b_, i)]["toc_do"] not in ("", "nan") and Dn.R[("_goc", i)]["toc_do"] not in ("", "nan")]
        dong.append([TEN_CACH[k], f_h(h_loi), f"{tb_d:+.3f}" if d else "—",
                     f"{sum(r_b) / len(r_b):.2f}" if r_b else "—", "**đạt**" if dat else "không đạt"])
        iz = [i for i in tat_ca_n if float(van_n[i]["giay_noi"]) < 3.5]
        ids = chon_cau(Dn, iz, 2, random.Random(a.seed + 10), bo)
        so = tao_trang_ab(nghe / k / "dem", cap_ab(Dn, ids, a_, b_, {i: van_n[i]["text_norm"] for i in tat_ca_n}),
                          f"dem_{k}", f"Đệm câu ngắn ({TEN_CACH[k]})",
                          "Câu ngắn sinh có đệm (sinh kèm một câu cố định phía sau rồi cắt) so với không đệm. Ô <b>vết "
                          "cắt</b>: nghe thấy chỗ cắt, đuôi câu cụt.", "có đệm", "không đệm", DAU_NGAN, [], a.seed + 10)
        tt["trang"][f"dem_{k}"] = f"{k}/dem"
    L += bang(["Cách lấy độ dài", "lỗi mới: có đệm − không đệm", "|tốc độ/thật − 1|: có − không đệm",
               "tốc độ sinh/thật khi không đệm", "số đo (luật 4)"], dong) + [""]

    L += ["## 2a. Thẻ điều khiển nhịp: lỗi mới, có thẻ so với không thẻ (cùng câu, cùng seed)", ""]
    dong = []
    for k, c in CACH.items():
        h = D.hieu(ten(c, the=True), ten(c), "loi_moi", ids=the_ids)
        hi = h["hi"] if math.isfinite(h["hi"]) else h["tb"]
        dat = bool(h["n"]) and hi <= NGUONG["loi_tang"]
        tt["the"][k] = {"loi": h, "dat_so_do": dat}
        dong.append([TEN_CACH[k], f_h(h), h["n"], "**đạt**" if dat else "không đạt"])
        muc = []
        for i in chon_cau(D, the_goc, 2, random.Random(a.seed + 20), bo):
            muc.append({"giong": D.ten[i], "cau": i, "text_html": the[i]["html"], "the": the[i]["mo_ta"],
                        "wav": D.listen / ten(c, the=True) / f"{i}.wav"})
        tao_trang_cham(nghe / k / "the_2a", muc, f"the_{k}", f"Thẻ điều khiển nhịp ({TEN_CACH[k]})",
                       "Mỗi mẫu là một câu có MỘT thẻ (chữ được tô màu): [ngắt] chèn chỗ ngừng, [chậm]/[nhanh] đổi tốc độ "
                       "một cụm, [nhấn] kéo dài và nói to hơn một từ. Chấm xem câu còn tự nhiên không.", NGUONG["cham_dat"],
                       a.seed + 20)
        tt["trang"][f"the_{k}"] = f"{k}/the_2a"
    L += bang(["Cách lấy độ dài", "lỗi mới: có thẻ − không thẻ", "số câu", "số đo (luật 2a)"], dong) + [""]

    hn = [i for i in D.ids if D.ten[i] == "hong_nhung"]
    L += [f"## P1. hong_nhung ({len(hn)} câu val): audio mẫu và tốc độ", "",
          "Chỉ để tham khảo, luật 5 quyết bằng nghe A/B. Tốc độ đọc thật của hong_nhung: "
          f"{sum(float(D.R[('_goc', i)]['toc_do']) for i in hn) / len(hn):.2f} âm tiết/s.", ""]
    dong = []
    for k, c in CACH.items():
        for nhan_am, nhan in (("000010", None), ("001414", "hn1414")):
            for toc, ls in (("1,0", None), ("0,9", LS09)):
                cc = ten(c, ls=ls, nhan=nhan)
                toc_do = [float(D.R[(cc, i)]["toc_do"]) for i in hn if (cc, i) in D.R and D.R[(cc, i)]["toc_do"] not in ("", "nan")]
                dong.append([TEN_CACH[k], nhan_am, toc, f"{sum(toc_do) / len(toc_do):.2f}" if toc_do else "—",
                             f"{D.tb(cc, 'dai', hn)[0]:.2f}", f"{D.tb(cc, 'loi_moi', hn)[0]:.2f}",
                             f"{D.tb(cc, 'them', hn)[0]:.2f}"])
        ids = chon_cau(D, hn_goc, 10, random.Random(a.seed + 30), bo)
        tao_trang_ab(nghe / k / "hn_audio_mau", cap_ab(D, ids, ten(c, nhan="hn1414"), ten(c), van), f"hn_am_{k}",
                     f"hong_nhung: audio mẫu 001414 so với 000010 ({TEN_CACH[k]})",
                     "Hai audio mẫu của hong_nhung: 001414 (bộ Người hàng xóm) và 000010 (bộ tập 1–4, đang dùng trên web). "
                     "Chú ý ô <b>dính chữ</b>.", "001414", "000010", DAU_HN, ["dính chữ"], a.seed + 30)
        tt["trang"][f"hn_am_{k}"] = f"{k}/hn_audio_mau"
        con = [i for i in hn_goc if i not in ids]
        ids2 = rut(con, 10, random.Random(a.seed + 40), bo, "hn_toc")
        for nhan_am, nhan in (("0010", None), ("1414", "hn1414")):
            tao_trang_ab(nghe / k / f"hn_toc_do_{nhan_am}", cap_ab(D, ids2, ten(c, ls=LS09, nhan=nhan), ten(c, nhan=nhan), van),
                         f"hn_toc_{k}_{nhan_am}", f"hong_nhung: tốc độ 0,9 so với 1,0 (audio mẫu {nhan_am}, {TEN_CACH[k]})",
                         "Cùng audio mẫu, đọc chậm hơn 10 % so với tốc độ mặc định.", "tốc độ 0,9", "tốc độ 1,0", DAU_HN,
                         ["dính chữ"], a.seed + 40)
            tt["trang"][f"hn_toc_{k}_{nhan_am}"] = f"{k}/hn_toc_do_{nhan_am}"
    L += bang(["Cách lấy độ dài", "audio mẫu", "tốc độ", "âm tiết/s", "độ dài sinh/thật", "lỗi mới %", "ngừng thêm/câu"],
              dong) + [""]

    if bo:                                      # cùng dữ liệu, tính cả câu bị bỏ: phải khớp báo cáo lần đo đầu
        L += ["## Đối chiếu: tính cả câu có từ nước ngoài (như lần đo đầu)", "",
              "Chỉ để đối chiếu và ghi vào báo cáo; luật dùng các bảng trên. Số ở đây phải khớp báo cáo lần đo đầu.", ""]
        dc, dong = {"p1": {}, "dem": {}, "the": {}}, []
        giu, giu_n = D.ids, Dn.ids
        D.ids, Dn.ids = tat_ca, tat_ca_n
        try:
            for k, c in CACH.items():
                r = rao_p1(D, ten(c), moc) if k != "k0" else None
                h_dem = Dn.hieu(ten(c, dem=True), ten(c), "loi_moi")
                h_the = D.hieu(ten(c, the=True), ten(c), "loi_moi", ids=the_goc)
                if r:
                    dc["p1"][k] = {"loi": r["loi"], "phay": r["phay"], "them": r["them"], "qua": r["qua"]}
                dc["dem"][k], dc["the"][k] = h_dem, h_the
                dong.append([TEN_CACH[k], f_h(r["loi"]) if r else "mốc", f_h(r["phay"], 1, 100) if r else "mốc",
                             ("qua" if r["qua"] else "không qua") if r else "mốc", f_h(h_dem), f_h(h_the)])
        finally:
            D.ids, Dn.ids = giu, giu_n
        tt["doi_chieu"] = dc
        L += bang(["Cách lấy độ dài", f"P1: lỗi mới ({len(tat_ca)} câu)", "P1: ngừng ở phẩy (điểm)", "P1: rào",
                   f"đệm: lỗi mới ({len(tat_ca_n)} đoạn)", f"2a: lỗi mới ({len(the_goc)} câu)"], dong) + [""]

    for k in CACH:
        nhom.append((f"Bước 2–4 nếu bước 1 chọn {TEN_CACH[k]}", [
            (f"{k}/dem", "Đệm câu ngắn (10 cặp)", "luật 4"),
            (f"{k}/hn_audio_mau", "hong_nhung: audio mẫu 001414 so với 000010 (10 cặp)", "luật 5, nghe trước"),
            (f"{k}/hn_toc_do_1414", "hong_nhung: tốc độ 0,9 so với 1,0, audio mẫu 001414", "chỉ nghe nếu trang trên chọn 001414"),
            (f"{k}/hn_toc_do_0010", "hong_nhung: tốc độ 0,9 so với 1,0, audio mẫu 000010", "chỉ nghe nếu trang trên giữ 000010"),
            (f"{k}/the_2a", "Thẻ 2a: chấm 10 mẫu", "luật 2a")]))
    tao_muc_luc(nghe, "Giai đoạn A: trang nghe",
                "Nghe theo thứ tự. Ở mỗi trang bấm <b>Xem kết quả</b> rồi <b>Tải CSV</b>, lưu mọi file ket_qua_*.csv vào CÙNG "
                "một thư mục. Bước 1 quyết cách lấy độ dài (K0, K1 hoặc K2); bước 2–4 chỉ nghe nhóm ứng với cách đã chọn.",
                nhom)
    L += ["## Trang nghe", "", f"Mở `{nghe.name}/index.html` (tải cả thư mục `{nghe.name}` về máy). Sau khi nghe, chạy "
          "`giai_doan_a.py quyet` với thư mục chứa các file `ket_qua_*.csv`.", ""]
    (out / "bao_cao_giai_doan_a.md").write_text("\n".join(L), encoding="utf-8")
    (out / "tom_tat.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[XONG] {out / 'bao_cao_giai_doan_a.md'}, {out / 'tom_tat.json'}, {nghe / 'index.html'}")


# ------------------------------------------------------------------ quyet

def doc_csv(p: Path, bo: set) -> tuple[list[dict], int] | None:
    """Các dòng của ket_qua_*.csv trừ câu thuộc bo, và số dòng bị bỏ; None khi chưa có file."""
    if not p.is_file():
        return None
    with open(p, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    giu = [r for r in rows if r.get("cau") not in bo]
    return giu, len(rows) - len(giu)


def doc_ab(p: Path, bo: set = frozenset()) -> dict | None:
    x = doc_csv(p, bo)
    if x is None:
        return None
    rows, n_bo = x
    dem = Counter(r["thang"] for r in rows)
    dau = {"moi": Counter(), "cu": Counter()}
    for r in rows:
        for k, v in r.items():
            if ":" in k and v.strip() in ("1", "true"):
                ben, x = k.split(":", 1)
                dau[ben][x] += 1
    return {"moi": dem["moi"], "cu": dem["cu"], "hoa": dem["hoa"], "dau_moi": dict(dau["moi"]), "dau_cu": dict(dau["cu"]),
            "n": len(rows), "bo": n_bo}


def ghi_bo(r: dict) -> str:
    return f" (bỏ {r['bo']} cặp có từ nước ngoài, còn {r['n']})" if r.get("bo") else ""


def ap_dung(r: dict, dau_luat: list[str]) -> bool:
    return r["moi"] > r["cu"] and all(r["dau_moi"].get(x, 0) <= r["dau_cu"].get(x, 0) for x in dau_luat)


def cmd_quyet(a):
    tt = json.loads(Path(a.tom_tat).read_text(encoding="utf-8"))
    d = Path(a.csv_dir)
    if not d.is_dir():
        sys.exit(f"[LỖI] không thấy thư mục {d}: --csv-dir là thư mục chứa các file ket_qua_*.csv tải từ trang nghe")
    csv_ = lambda ma: d / f"ket_qua_{ma}.csv"   # noqa: E731
    bo = doc_bo(a.bo_cau)
    L = ["# Giai đoạn A: quyết định theo luật", "", f"_tom_tat: `{a.tom_tat}`; CSV: `{d}`._", ""]
    so_bo = tt.get("bo_cau", {})
    if bo:
        L += [f"Bỏ câu có từ nước ngoài (`{Path(a.bo_cau).name}`, {len(bo)} câu/đoạn; sửa 25/11/2026, mục 3.7) khi đếm cặp nghe. "
              + (f"Số đo của tom_tat đã bỏ: val 200 {so_bo.get('val200', 0)} câu, val ngắn {so_bo.get('val_ngan', 0)} đoạn, 2a "
                 f"{so_bo.get('the', 0)} câu." if so_bo.get("file") else
                 "**Số đo của tom_tat này còn tính cả các câu đó** (lần đo đầu): chạy lại phan-tich có --bo-cau."), ""]
    ket = {"cach_do_dai": "k0", "p4": False, "dem": False, "hn_audio_mau": "000010", "hn_toc_do": 1.0, "the_2a": False}
    thieu = []
    # P1-2, P1-3
    for k in tt["p1"]["thu_tu"]:
        r = doc_ab(csv_(f"p1_{k}"), bo)
        if r is None:
            thieu.append(f"ket_qua_p1_{k}.csv")
            break
        ok = ap_dung(r, ["kéo dài", "ngắt sai"])
        L.append(f"- P1, {TEN_CACH[k]} so với K0: thắng {r['moi']}, thua {r['cu']}, hòa {r['hoa']}{ghi_bo(r)}; dấu bản mới "
                 f"{r['dau_moi']}, K0 {r['dau_cu']} -> **{'ÁP DỤNG' if ok else 'giữ K0'}**")
        if k == "k1" and not ok and r["dau_moi"].get("đều đều", 0) >= NGUONG["deu_p4"]:
            ket["p4"] = True
        if ok:
            ket["cach_do_dai"] = k
            break
    if not tt["p1"]["thu_tu"]:
        L.append("- P1: không bản nào qua rào: giữ K0")
    k = ket["cach_do_dai"]
    L.append(f"- Cách lấy độ dài cho web: **{TEN_CACH[k]}**; P4 {'CẦN LÀM (luật 3)' if ket['p4'] else 'không cần'}")
    # P1-4 (số đo không đạt thì không bật, không cần nghe: luật đòi đạt cả hai)
    so_do = tt["dem"][k]["dat_so_do"]
    r = doc_ab(csv_(f"dem_{k}"), bo)
    if not so_do:
        L.append("- Đệm câu ngắn: số đo không đạt -> **không bật** (không cần nghe trang đệm)")
    elif r is None:
        thieu.append(f"ket_qua_dem_{k}.csv")
    else:
        ket["dem"] = r["moi"] > r["cu"]
        L.append(f"- Đệm câu ngắn: số đo đạt; A/B thắng {r['moi']}, thua {r['cu']}{ghi_bo(r)} -> "
                 f"**{'BẬT' if ket['dem'] else 'không bật'}**")
    # P1-5
    r = doc_ab(csv_(f"hn_am_{k}"), bo)
    if r is None:
        thieu.append(f"ket_qua_hn_am_{k}.csv")
    else:
        if ap_dung(r, ["dính chữ"]):
            ket["hn_audio_mau"] = "001414"
        L.append(f"- hong_nhung audio mẫu: 001414 thắng {r['moi']}, thua {r['cu']}{ghi_bo(r)}; dính chữ "
                 f"{r['dau_moi'].get('dính chữ', 0)} so với {r['dau_cu'].get('dính chữ', 0)} -> **{ket['hn_audio_mau']}**")
        am = "1414" if ket["hn_audio_mau"] == "001414" else "0010"
        r2 = doc_ab(csv_(f"hn_toc_{k}_{am}"), bo)
        if r2 is None:
            thieu.append(f"ket_qua_hn_toc_{k}_{am}.csv")
        else:
            if ap_dung(r2, ["dính chữ"]):
                ket["hn_toc_do"] = 0.9
            L.append(f"- hong_nhung tốc độ: 0,9 thắng {r2['moi']}, thua {r2['cu']}{ghi_bo(r2)} -> **{ket['hn_toc_do']:g}**")
    # 2a (như trên: số đo không đạt thì không cần nghe)
    so_do = tt["the"][k]["dat_so_do"]
    x = doc_csv(csv_(f"the_{k}"), bo)
    if not so_do:
        L.append("- 2a: số đo không đạt -> **không bật thẻ** (không cần chấm trang thẻ)")
    elif x is None:
        thieu.append(f"ket_qua_the_{k}.csv")
    else:
        rows, n_bo = x
        tot = sum(1 for y in rows if y["cham"] in ("tu_nhien", "chap_nhan"))
        ket["the_2a"] = tot >= NGUONG["cham_dat"]
        L.append(f"- 2a: số đo đạt; {tot}/{len(rows)} mẫu tự nhiên hoặc chấp nhận được"
                 + (f" (bỏ {n_bo} mẫu có từ nước ngoài)" if n_bo else "") + f", cần {NGUONG['cham_dat']} -> "
                 f"**{'BẬT thẻ' if ket['the_2a'] else 'không bật thẻ'}**")
    if thieu:
        L += ["", f"**Còn thiếu:** {', '.join(thieu)} (nghe các trang tương ứng trong nghe/index.html rồi chạy lại)."]
    L += ["", "```json", json.dumps(ket, ensure_ascii=False, indent=1), "```"]
    out = Path(a.out or Path(a.tom_tat).with_name("quyet_dinh.md"))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[XONG] {out}")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="lenh", required=True)
    t = sub.add_parser("tao-the")
    t.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    t.add_argument("--speakers", default=str(ROOT / "data/matcha/ct/speakers_demo_ct.tsv"))
    t.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    t.add_argument("--cau-moi-giong", type=int, default=6)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=str(ROOT / "data/matcha/giai_doan_a/the_2a.tsv"))
    e = sub.add_parser("ds-tieng-anh", help="Câu có từ nước ngoài trong val 200 và val ngắn (cần espeak, máy nhà)")
    e.add_argument("--data", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    e.add_argument("--data-ngan", default=str(ROOT / "data/matcha/val_ngan"))
    e.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    e.add_argument("--out", default=str(BO_CAU))
    p = sub.add_parser("phan-tich")
    p.add_argument("--val200", required=True)
    p.add_argument("--val-ngan", required=True)
    p.add_argument("--bc200", default=None)
    p.add_argument("--bc-ngan", default=None)
    p.add_argument("--data200", default="E:/Research/Matcha-TTS/data/da_giong_v2b")
    p.add_argument("--data-ngan", default=str(ROOT / "data/matcha/val_ngan"))
    p.add_argument("--the", default=str(ROOT / "data/matcha/giai_doan_a/the_2a.tsv"))
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bo-cau", default=str(BO_CAU),
                   help="tsv (cột id) các câu bỏ khỏi số đo và cặp nghe; \"\" = không bỏ (như lần đo đầu)")
    q = sub.add_parser("quyet")
    q.add_argument("--tom-tat", required=True)
    q.add_argument("--csv-dir", required=True)
    q.add_argument("--out", default=None)
    q.add_argument("--bo-cau", default=str(BO_CAU),
                   help="tsv (cột id) các câu bỏ khỏi số đo và cặp nghe; \"\" = không bỏ (như lần đo đầu)")
    a = ap.parse_args()
    {"tao-the": cmd_tao_the, "ds-tieng-anh": cmd_ds_tieng_anh, "phan-tich": cmd_phan_tich, "quyet": cmd_quyet}[a.lenh](a)


if __name__ == "__main__":
    main()

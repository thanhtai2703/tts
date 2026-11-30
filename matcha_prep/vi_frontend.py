#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text frontend tiếng Việt cho Matcha-TTS: văn bản thô -> văn bản chuẩn hóa -> IPA espeak-ng.

Dùng CHUNG một đường code cho cả hai lúc:
  - chuẩn bị dữ liệu: IPA được tính sẵn và ghi vào filelist (build_da_giong.py)
  - suy luận / demo: văn bản người dùng gõ vào đi qua đúng các bước này
Hai lúc mà phiên âm khác nhau thì model nhận chuỗi ký hiệu nó chưa từng thấy khi train.

  python matcha_prep/vi_frontend.py "Ngày 2/9/2024 lúc 14:30, TP.HCM đón 1.250.000 khách."
  python matcha_prep/vi_frontend.py "Mẹ ơi, [nhấn]con[/nhấn] về [ngắt] rồi đây."
  python matcha_prep/vi_frontend.py --selftest

Các bước:
  1. pipeline/p5_build.normalize_text — số, ngày, giờ, ký hiệu, viết tắt; ÉP TẮT vinorm
  2. tách từ; dấu câu đứng riêng gắn vào từ trước (dấu câu đầu câu thì bỏ)
  3. espeak-ng "vi" (giọng Bắc), giữ dấu câu, có dấu nhấn và dấu nối — giống repo NNN

Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), 2a: thẻ trong văn bản (text_to_ipa_the): [ngắt] [ngắt 0,6]
[nhấn]..[/nhấn] [chậm]..[/chậm] [nhanh]..[/nhanh], trả về chỉ số từ IPA cho tools_vi/synth_checkpoints.ap_the. Không có thẻ
thì y hệt text_to_ipa. Từ nước ngoài đi thẳng qua espeak như lúc làm dữ liệu train (P2, phiên âm bằng từ điển và luật viết
tay, đã bỏ ngày 25/11/2026: chen tiếng Anh nếu làm thì mô hình phải học từ dữ liệu).

Khác với scripts/_cleaner.py của repo NNN:
  - chuẩn hóa số/ngày/viết tắt bằng normalize_text thay cho num2words, nên bỏ luôn hai lỗi đọc
    năm 20xx (list lồng ở dòng 32, thiếu "lẻ" ở dòng 31)
  - không còn IndexError khi câu mở đầu bằng dấu câu (dòng 36-37)
  - không dùng underthesea.text_normalize: espeak 1.52.0 phiên âm "hoà"/"hòa", "thuỷ"/"thủy" giống hệt nhau
"""
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from pipeline import p5_build  # noqa: E402
from symbols_vi import symbols  # noqa: E402

# vinorm có import được hay không tùy máy (hỏng trên Python 3.13, chạy trên 3.10) -> hai máy chuẩn hóa
# khác nhau. Gán False để get_vinorm() luôn dùng bộ chuẩn hóa nội bộ đã kiểm thử.
p5_build._vinorm = False

ESPEAK_VERSION = "1.52.0"  # bản kèm espeakng-loader==0.2.4
PUNCT = set(",.!?;:")
_SYMBOL_SET = set(symbols)
_backend = None


def _espeak():
    global _backend
    if _backend is None:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        backend = EspeakBackend("vi", preserve_punctuation=True, language_switch="remove-flags",
                                with_stress=True, tie=True)
        version = ".".join(map(str, backend.version()))
        if version != ESPEAK_VERSION:
            raise RuntimeError(
                f"espeak-ng {version} != {ESPEAK_VERSION}. IPA sẽ lệch với dữ liệu train.\n"
                f"  pip install espeakng-loader==0.2.4 phonemizer==3.4.0")
        _backend = backend
    return _backend


def espeak_version() -> str:
    return ".".join(map(str, _espeak().version()))


def normalize(raw: str) -> str:
    """Văn bản thô -> chữ thường, số đã đọc thành chữ, dấu câu gọn, luôn kết thúc bằng . ! ?"""
    return p5_build.normalize_text(raw)


def words_of(normalized: str) -> list[str]:
    """Tách từ; dấu câu đứng riêng gắn vào từ trước, dấu câu đầu câu bị bỏ."""
    words: list[str] = []
    for token in normalized.replace("-", " ").split():
        if all(c in PUNCT for c in token):
            if words:
                words[-1] += token
            continue
        words.append(token)
    return words


def to_ipa(normalized: str) -> str:
    words = words_of(normalized)
    if not words:
        return ""
    return " ".join(_espeak().phonemize(words, strip=True)).strip()


def _ipa_tu(words: list[str]) -> str:
    return " ".join(_espeak().phonemize(words, strip=True)).strip() if words else ""


def text_to_ipa(raw: str) -> tuple[str, str]:
    """(văn bản chuẩn hóa, IPA). IPA là thứ đưa vào model."""
    normalized = normalize(raw)
    return normalized, to_ipa(normalized)


# --------------------------------------------------------------------------- 2a: thẻ trong văn bản (mục 3.7)
_THE = re.compile(r"\[\s*(/?)\s*(ngắt|ngat|nhấn|nhan|chậm|cham|nhanh)\s*([0-9]+(?:[.,][0-9]+)?)?\s*\]", re.IGNORECASE)
_TEN_THE = {"ngắt": "ngat", "ngat": "ngat", "nhấn": "nhan", "nhan": "nhan", "chậm": "cham", "cham": "cham", "nhanh": "nhanh"}
_MOC = re.compile(r"^zzq([mdn])([a-z]+)$")      # từ đánh dấu chỗ thẻ: đi qua normalize_text nguyên vẹn (chữ thường a-z)


def _ma(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(97 + r) + s
    return s


def tach_the(raw: str) -> tuple[str, list[dict]]:
    """Thẻ -> từ đánh dấu (zzqm<mã> mở, zzqd<mã> đóng, zzqn<mã> ngắt) + danh sách thẻ. Lỗi thẻ: ValueError."""
    raw = unicodedata.normalize("NFC", raw)
    out, the, mo, pos = [], [], {}, 0
    for m in _THE.finditer(raw):
        out.append(raw[pos:m.start()])
        pos = m.end()
        dong, goc, so = m.group(1), m.group(2), m.group(3)
        ten = _TEN_THE[unicodedata.normalize("NFC", goc.lower())]
        so = float(so.replace(",", ".")) if so else None
        if ten == "ngat":
            if dong:
                raise ValueError("[/ngắt] không có: [ngắt] là thẻ đơn")
            the.append({"loai": "ngat", "giay": so})
            out.append(f" zzqn{_ma(len(the) - 1)} ")
        elif not dong:
            if ten in mo:
                raise ValueError(f"thẻ [{goc}] lồng trong một thẻ [{goc}] khác")
            mo[ten] = len(the)
            the.append({"loai": ten, "he_so": so})
            out.append(f" zzqm{_ma(len(the) - 1)} ")
        else:
            if ten not in mo:
                raise ValueError(f"[/{goc}] không có thẻ mở")
            out.append(f" zzqd{_ma(mo.pop(ten))} ")
    out.append(raw[pos:])
    if mo:
        raise ValueError("thẻ chưa đóng trong cùng câu: " + ", ".join(f"[{t}]" for t in mo))
    return "".join(out), the


def text_to_ipa_the(raw: str) -> tuple[str, str, list[dict]]:
    """(văn bản chuẩn hóa, IPA, thẻ theo chỉ số từ IPA cho synth_checkpoints.ap_the). Không có thẻ: = text_to_ipa + []."""
    co_moc, the = tach_the(raw)
    if not the:
        return (*text_to_ipa(raw), [])
    words, vt = [], {}
    for w in words_of(normalize(co_moc)):
        loi = w.rstrip(".,!?;:'")
        m = _MOC.match(loi)
        if m:
            vt[(m.group(1), m.group(2))] = len(words)
            if w[len(loi):] and words:
                words[-1] += w[len(loi):]
            continue
        words.append(w)
    n = len(words)
    ra = []
    for i, t in enumerate(the):
        ma = _ma(i)
        if t["loai"] == "ngat":
            p = vt.get(("n", ma))
            if p is None or p == 0 or p >= n:           # đầu hoặc cuối đoạn: khoảng nghỉ giữa đoạn đã có sẵn
                continue
            ra.append({"loai": "ngat", "sau": p - 1, **({"giay": t["giay"]} if t["giay"] else {})})
        else:
            a, b = vt.get(("m", ma)), vt.get(("d", ma))
            if a is None or b is None or b <= a:
                raise ValueError(f"thẻ [{t['loai']}] không bao từ nào")
            ra.append({"loai": t["loai"], "a": a, "b": b - 1, **({"he_so": t["he_so"]} if t["he_so"] else {})})
    if any(x.get("b", -1) >= n for x in ra):
        raise ValueError("thẻ vượt quá câu")
    return " ".join(words), _ipa_tu(words), ra


def unknown_symbols(ipa: str) -> Counter:
    return Counter(c for c in ipa if c not in _SYMBOL_SET)


def chi_giu_dau_cham(ipa: str) -> str:
    """Bỏ , ; : và đổi ! ? thành . trong IPA.

    Cho model chỉ thấy dấu chấm cuối câu lúc train: transcript PhoWhisper không có dấu câu (normalize_text chỉ thêm
    dấu chấm cuối), nên embedding của , ; : ! ? gần như chưa được học — đưa vào lúc suy luận dễ ra tiếng lạ. Cái giá:
    ngắt ở dấu phẩy mất (model chưa học được); app vẫn chèn khoảng lặng giữa các câu và khi cắt câu dài ở dấu phẩy."""
    ipa = re.sub(r"[!?]", ".", ipa)
    ipa = re.sub(r"\s*[,;:]\s*", " ", ipa)
    return re.sub(r"\s+", " ", ipa).strip()


# ---------------------------------------------------------------------------
SELFTEST = [
    # (đầu vào, những gì PHẢI có trong văn bản chuẩn hóa)
    ("hiện nay vị trí của bàn thờ thường được đặt trong phòng riêng", ["bàn thờ", "."]),
    ("Ngày 2/9/2024 lúc 14:30", ["ngày hai tháng chín năm hai nghìn không trăm hai mươi tư", "mười bốn giờ ba mươi phút"]),
    ("TP.HCM đón 1.250.000 khách, tăng 3.5%.", ["thành phố hồ chí minh", "một triệu hai trăm năm mươi nghìn", "ba phẩy năm phần trăm"]),
    ("Năm 2005 và năm 2010", ["hai nghìn không trăm lẻ năm", "hai nghìn không trăm mười"]),
    ("... mở đầu bằng dấu câu", ["mở đầu bằng dấu câu"]),
    ("Gọi 0912345678 ngay!", ["không chín một hai ba bốn năm sáu bảy tám", "!"]),
    ("hoà thuận, thuỷ chung; khuya quá rồi?", ["hoà thuận,", "thuỷ chung;", "?"]),
]


SELFTEST_THE = [
    # (đầu vào có thẻ, thẻ mong đợi, câu không thẻ phải cho cùng IPA)
    ("Mẹ ơi, [nhấn]con[/nhấn] về [ngắt] rồi đây.", [{"loai": "nhan", "a": 2, "b": 2}, {"loai": "ngat", "sau": 3}],
     "Mẹ ơi, con về rồi đây."),
    ("[chậm]Ngày xưa, ở một làng nọ[/chậm] có hai anh em[ngắt 0,6] sống với nhau.",
     [{"loai": "cham", "a": 0, "b": 5}, {"loai": "ngat", "sau": 9, "giay": 0.6}],
     "Ngày xưa, ở một làng nọ có hai anh em sống với nhau."),
    ("Có [nhanh]2 người[/nhanh] đến[ngắt].", [{"loai": "nhanh", "a": 1, "b": 2}], "Có 2 người đến."),
]


def selftest() -> int:
    print(f"espeak-ng {espeak_version()}")
    failed = 0
    same_tone_placement = to_ipa("hoà thuỷ.") == to_ipa("hòa thủy.")
    for raw, expected in SELFTEST:
        normalized, ipa = text_to_ipa(raw)
        missing = [e for e in expected if e not in normalized]
        unknown = unknown_symbols(ipa)
        ok = not missing and not unknown and bool(ipa)
        failed += not ok
        print(f"\n[{'OK' if ok else 'LỖI'}] {raw}")
        print(f"   chuẩn hóa: {normalized}")
        print(f"   IPA      : {ipa}")
        if missing:
            print(f"   thiếu    : {missing}")
        if unknown:
            print(f"   ký hiệu ngoài bảng: {dict(unknown)}")
    print(f"\n[{'OK' if same_tone_placement else 'LỖI'}] 'hoà thuỷ' và 'hòa thủy' cho cùng IPA")
    failed += not same_tone_placement
    print("\n--- 2a: thẻ trong văn bản")
    for raw, mong, khong_the in SELFTEST_THE:
        n, ipa, the = text_to_ipa_the(raw)
        ok = the == mong and ipa == text_to_ipa(khong_the)[1]
        failed += not ok
        print(f"[{'OK' if ok else 'LỖI'}] {raw}\n   thẻ: {the}" + ("" if the == mong else f"\n   mong đợi: {mong}")
              + ("" if ipa == text_to_ipa(khong_the)[1] else f"\n   IPA khác câu không thẻ: {ipa}"))
    for sai in ("Mẹ [nhấn]ơi.", "Mẹ ơi[/chậm].", "[nhấn][/nhấn]Mẹ ơi.", "[ngắt][/ngắt]"):
        try:
            text_to_ipa_the(sai)
            print(f"[LỖI] không báo lỗi thẻ: {sai}")
            failed += 1
        except ValueError as e:
            print(f"[OK] báo lỗi thẻ: {sai} -> {e}")
    tong = len(SELFTEST) + 1 + len(SELFTEST_THE) + 4
    print(f"\n{tong - failed}/{tong} ca đạt")
    return failed


def main():
    import argparse

    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="Câu cần phiên âm (có thể có thẻ 2a)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(1 if selftest() else 0)
    if not args.text:
        ap.error("cần một câu hoặc --selftest")
    normalized, ipa, the = text_to_ipa_the(args.text)
    print(f"chuẩn hóa: {normalized}\nIPA      : {ipa}" + (f"\nthẻ      : {the}" if the else ""))
    unknown = unknown_symbols(ipa)
    if unknown:
        print(f"[CẢNH BÁO] ký hiệu ngoài bảng: {dict(unknown)}")


if __name__ == "__main__":
    main()

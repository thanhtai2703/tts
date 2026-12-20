"""Chuẩn hóa chữ tiếng Việt theo p5_build của dự án."""

import re
import unicodedata

VI_LETTERS = (
    "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệfghiìíỉĩịjklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvwxyỳýỷỹỵz"
)
PUNCTUATIONS = " .,!?;:'-"

DIGIT_WORDS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]

SYMBOL_MAP = {
    "%": " phần trăm ",
    "&": " và ",
    "+": " cộng ",
    "=": " bằng ",
    "@": " a ",
    "#": " số ",
    "$": " đô la ",
    "€": " ơ rô ",
    "₫": " đồng ",
    "°": " độ ",
    "/": " trên ",
    "~": " khoảng ",
    "“": '"',
    "”": '"',
    "„": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
    "…": ".",
    "\u00a0": " ",
}

ABBREV = {
    "tp": "thành phố",
    "tp.": "thành phố",
    "hcm": "hồ chí minh",
    "vn": "việt nam",
    "ubnd": "ủy ban nhân dân",
    "tphcm": "thành phố hồ chí minh",
    "ts": "tiến sĩ",
    "ths": "thạc sĩ",
    "gs": "giáo sư",
    "km": "ki lô mét",
    "kg": "ki lô gam",
    "cm": "xen ti mét",
    "mm": "mi li mét",
    "usd": "đô la mỹ",
    "vnd": "việt nam đồng",
}


def pth(p: str) -> str:
    """Manifest cu luu duong dan kieu Windows; tren Linux/Colab phai doi dau."""
    return p.replace("\\", "/")


def read_number(n: int) -> str:
    """Đọc số nguyên 0..999_999_999 sang tiếng Việt (đơn giản hóa, đủ dùng)."""
    if n == 0:
        return "không"
    if n < 0:
        return "âm " + read_number(-n)

    def under_thousand(x: int, force_hundred: bool) -> str:
        h, r = divmod(x, 100)
        t, u = divmod(r, 10)
        out = []
        if h > 0 or force_hundred:
            out += [DIGIT_WORDS[h], "trăm"]
        if t == 0:
            if u > 0:
                if h > 0 or force_hundred:
                    out.append("lẻ")
                out.append(DIGIT_WORDS[u])
        elif t == 1:
            out.append("mười")
            if u == 1:
                out.append("một")
            elif u == 5:
                out.append("lăm")
            elif u > 0:
                out.append(DIGIT_WORDS[u])
        else:
            out += [DIGIT_WORDS[t], "mươi"]
            if u == 1:
                out.append("mốt")
            elif u == 4:
                out.append("tư")
            elif u == 5:
                out.append("lăm")
            elif u > 0:
                out.append(DIGIT_WORDS[u])
        return " ".join(w for w in out if w)

    groups, tmp = [], n
    while tmp > 0:
        groups.append(tmp % 1000)
        tmp //= 1000
    names = ["", "nghìn", "triệu", "tỷ"]
    parts = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        parts.append(under_thousand(g, force_hundred=(i < len(groups) - 1)))
        if names[i % 3] or i >= 3:
            parts.append((names[i % 3] + " tỷ" * (i // 3)).strip())
    return " ".join(parts)


def fallback_normalize(text: str) -> str:
    """
    Chuẩn hóa dự phòng khi không có vinorm.

    THỨ TỰ QUAN TRỌNG: phải nhận dạng ngày/giờ TRƯỚC khi đổi ký hiệu,
    nếu không dấu '/' bị đổi thành ' trên ' và mẫu ngày không còn khớp.
    """
    t = text

    # --- (1) Ngày đầy đủ, giờ: làm TRƯỚC khi thay ký hiệu ---
    # 12/5/2024 hoặc 12-5-2024 -> ngày 12 tháng 5 năm 2024
    # (?<!\d[.,]) tránh bắt phần sau của số thập phân
    t = re.sub(
        r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\b",
        lambda m: f" ngày {m.group(1)} tháng {m.group(2)} năm {m.group(3)} ",
        t,
    )
    # 14:30:05 -> 14 giờ 30 phút 05 giây ; 14:30 -> 14 giờ 30 phút
    t = re.sub(r"\b(\d{1,2}):(\d{2}):(\d{2})\b", r" \1 giờ \2 phút \3 giây ", t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", r" \1 giờ \2 phút ", t)

    # --- (2) Bỏ dấu phân cách nghìn, kể cả nhiều nhóm: 1.250.000.000 ---
    t = re.sub(r"(?<=\d)[.,](?=\d{3}(?:[.,]\d{3})*(?!\d))", "", t)

    # --- (3) Số thập phân: PHẢI làm trước rule ngày d/m ---
    #     nếu không, "3.5/5" sẽ bị hiểu là ngày 5 tháng 5
    t = re.sub(
        r"\b(\d+)[.,](\d+)\b",
        lambda m: (
            f" {read_number(int(m.group(1)))} phẩy {' '.join(DIGIT_WORDS[int(d)] for d in m.group(2))} "
        ),
        t,
    )

    # --- (4) Ngày rút gọn d/m — CHỈ khi có từ dẫn ---
    #     "ngày 2/9"  -> ngày 2 tháng 9      (có từ dẫn)
    #     "tỷ lệ 3/4" -> 3 trên 4            (không có từ dẫn = phân số)
    #     Python re không hỗ trợ lookbehind độ dài thay đổi, nên khớp cả từ dẫn.
    DATE_CUES = r"ngày|hôm|mùng|mồng|sáng|trưa|chiều|tối|đêm|vào|từ|đến|kể từ"
    t = re.sub(
        rf"\b({DATE_CUES})\s+(\d{{1,2}})/(\d{{1,2}})(?![\d/.,])",
        lambda m: (
            f" {m.group(1)} {m.group(2)} tháng {m.group(3)} "
            if 1 <= int(m.group(2)) <= 31 and 1 <= int(m.group(3)) <= 12
            else f" {m.group(1)} {m.group(2)} trên {m.group(3)} "
        ),
        t,
        flags=re.IGNORECASE,
    )
    # d/m còn lại không có từ dẫn -> phân số
    t = re.sub(
        r"(?<![\d.,/])(\d{1,3})/(\d{1,3})(?![\d/.,])",
        lambda m: f" {m.group(1)} trên {m.group(2)} ",
        t,
    )

    # --- (5) Ký hiệu ---
    for k, v in SYMBOL_MAP.items():
        t = t.replace(k, v)

    # --- (6) Số nguyên còn lại ---
    def _num(m):
        raw = m.group(0)
        # Số 0 ở đầu (số điện thoại, mã) hoặc quá dài -> đọc từng chữ số
        if (raw.startswith("0") and len(raw) >= 3) or len(raw) > 12:
            return " " + " ".join(DIGIT_WORDS[int(d)] for d in raw) + " "
        s = raw.lstrip("0") or "0"
        return " " + read_number(int(s)) + " "

    t = re.sub(r"\d+", _num, t)

    # --- (7) Chống lặp từ chỉ thời gian: "ngày ngày 12" -> "ngày 12" ---
    t = re.sub(r"\b(ngày|tháng|giờ)\s+\1\b", r"\1", t, flags=re.IGNORECASE)
    return t


_vinorm = None


def get_vinorm():
    global _vinorm
    if _vinorm is None:
        try:
            from vinorm import TTSnorm

            _vinorm = TTSnorm
            print("[TEXT] dùng vinorm")
        except Exception as e:
            _vinorm = False
            print(f"[TEXT] không có vinorm ({e}) -> dùng chuẩn hóa dự phòng nội bộ")
    return _vinorm


def normalize_text(raw: str) -> str:
    t = unicodedata.normalize("NFC", raw).strip()

    fn = get_vinorm()
    if fn:
        try:
            t = fn(t, punc=True, unknown=False, lower=True, rule=True)
        except Exception:
            t = fallback_normalize(t)
    else:
        t = fallback_normalize(t)

    t = t.lower()
    for k, v in SYMBOL_MAP.items():
        t = t.replace(k, v)

    # Dấu chấm NỐI hai chuỗi chữ, không có khoảng trắng sau: "tp.hcm" -> "tp hcm"
    # Câu thật gần như luôn có khoảng trắng sau dấu chấm, nên trường hợp
    # không khoảng trắng hầu hết là viết tắt.
    t = re.sub(
        r"(?<=\b[a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộ"
        r"ơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]{2})\.(?=[a-zàáảãạăằắẳẵặâầấẩẫậ"
        r"èéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])",
        " ",
        t,
    )

    # viết tắt (theo từ nguyên vẹn)
    # LƯU Ý 1: phải bọc khoảng trắng, nếu không "TP.HCM" -> "thành phốhồ chí minh"
    # LƯU Ý 2: dùng (?!\w) thay \b để dấu chấm của viết tắt được nuốt luôn,
    #          nếu không "GS." -> "giáo sư." tạo ra một pause giả giữa câu
    def _abb(m):
        key = m.group(1)
        if key in ABBREV:
            return " " + ABBREV[key] + " "
        return m.group(0)

    t = re.sub(
        r"\b([a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợ"
        r"ùúủũụưừứửữựỳýỷỹỵđ]{2,6})\.?(?!\w)",
        _abb,
        t,
    )

    # bất kỳ số nào còn sót
    if re.search(r"\d", t):
        t = fallback_normalize(t)

    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"[^" + re.escape(VI_LETTERS + PUNCTUATIONS) + r"]", " ", t)
    t = re.sub(r"\s*([,.!?;:])\s*", r"\1 ", t)
    t = re.sub(r"([,.!?;:]){2,}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()

    if t and t[-1] not in ".!?":
        t += "."
    return t

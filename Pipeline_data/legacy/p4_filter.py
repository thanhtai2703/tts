"""Đo chất lượng văn bản và âm thanh, dựa trên p4_filter của dự án."""

import re
import unicodedata
from collections import Counter

import numpy as np
import soundfile as sf

from .text_vi import normalize_text

VI_CHARS = set(
    "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệghiìíỉĩịklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvxyỳýỷỹỵ"
)
ALLOWED_EXTRA = set("fjwz")  # xuất hiện trong từ mượn, chấp nhận được
PUNCT = set(" .,!?;:'-\"()")

# Mặc định khi config chưa khai báo. Đo trên dan-huong-04: 2,6–5,0 từ/giây (kể cả 100 ms đệm hai đầu).
MAC_DINH = {"min_wps": 1.5, "max_wps": 8.0, "max_ser": None, "max_cat_cung_db": None}


def estimate_snr(wav_path: str) -> float:
    """SNR thô: tỉ lệ năng lượng percentile cao / percentile thấp."""
    try:
        x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    except Exception:
        return 0.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size < sr // 2:
        return 0.0

    frame = max(1, int(0.02 * sr))
    n = x.size // frame
    if n < 5:
        return 0.0
    energies = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12
    sig = np.percentile(energies, 90)
    noise = np.percentile(energies, 10)
    return float(10.0 * np.log10(sig / max(noise, 1e-12)))


def norm_for_cer(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(
        r"[^\w\sàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", " ", s
    )
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(ref, hyp) -> int:
    """Levenshtein hai hàng, dùng chung cho chuỗi ký tự và danh sách âm tiết."""
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref, hyp = norm_for_cer(ref), norm_for_cer(hyp)
    return edit_distance(ref, hyp) / len(ref) if ref else 1.0


def ser(ref: str, hyp: str) -> float:
    """Tỉ lệ lỗi theo âm tiết (tiếng Việt: mỗi từ cách nhau dấu cách là một âm tiết)."""
    ref, hyp = norm_for_cer(ref).split(), norm_for_cer(hyp).split()
    return edit_distance(ref, hyp) / len(ref) if ref else 1.0


def char_ok(text: str) -> tuple[bool, str]:
    t = unicodedata.normalize("NFC", text.lower())
    if not t.strip():
        return False, "text_rong"
    bad = [
        c
        for c in t
        if c not in VI_CHARS and c not in ALLOWED_EXTRA and c not in PUNCT and not c.isdigit()
    ]
    if bad:
        return False, f"ky_tu_la:{''.join(sorted(set(bad))[:6])}"
    # chuỗi dài toàn chữ không dấu -> nghi ngờ tiếng Anh
    if re.search(r"\b[a-z]{9,}\b", t):
        return False, "nghi_ngoai_ngu"
    return True, ""


def lap_vong(text: str, n: int = 4, toi_da: int = 3) -> bool:
    """Cụm n âm tiết lặp từ `toi_da` lần trở lên trong một đoạn <= 11 s: Whisper đang lặp vòng."""
    w = norm_for_cer(text).split()
    dem = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    return bool(dem) and max(dem.values()) >= toi_da


def quality(r, opt):
    if r["reject_segment"]:
        return r["reject_segment"]
    if not opt["min_duration"] - 1e-4 <= r["duration"] <= opt["max_duration"] + 1e-4:
        return "do_dai"
    if r["cat_cung_db"] is not None and r["cat_cung_db"] > opt["max_cut_db"]:
        return "cat_giua_tieng"
    x, _ = sf.read(r["wav"], dtype="float32")
    if not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-4:
        return "im_lang"
    r["clip_ratio"] = round(float(np.mean(np.abs(x) >= 0.999)), 6)
    if r["clip_ratio"] > opt["max_clip_ratio"]:
        return "clipping"
    r["snr_db"] = round(estimate_snr(r["wav"]), 2)
    if r["snr_db"] < opt["min_snr_db"]:
        return "snr_thap"
    return ""


def text_check(r, opt):
    raw = unicodedata.normalize("NFC", " ".join(r["text_raw"].split()))
    if not raw:
        return "text_rong"
    test = re.sub(r"[/%&+@#$€₫°=~“”„‘’–—…]", " ", raw)
    ok, why = char_ok(test)
    if not ok and not (why == "nghi_ngoai_ngu" and r.get("identity") in ("tsv", "review")):
        return why
    text = normalize_text(raw)
    r["text"] = text
    nw = len(norm_for_cer(text).split())
    r["wps"] = round(nw / r["duration"], 3)
    if not opt["min_words"] <= nw <= opt["max_words"]:
        return "so_tu"
    if not opt["min_wps"] <= r["wps"] <= opt["max_wps"]:
        return "toc_do_doc"
    if lap_vong(text):
        return "lap_vong"
    return ""

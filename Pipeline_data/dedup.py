"""Lọc trùng trên toàn tập, trước khi chốt speaker và xuất train/val.

Hash audio nhận ra bản giống hệt trước khi làm sạch. Với bản mã hóa lại,
lời giống/na ná chỉ dùng để tìm ứng viên. Giữ các lần đọc khác nhau nếu
dạng sóng không khớp. Cùng nguồn hoặc cùng lời ở train và val thì bỏ ở val.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import correlate

XCORR_MIN = 0.90
MAX_POSTINGS = 128
GRAM = 5


def _normal(text):
    folded = unicodedata.normalize("NFC", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", folded))


def _candidates(texts):
    """Dùng chỉ mục 5 ký tự. Cụm từ quá phổ biến không tạo thêm cặp gần đúng."""
    exact = defaultdict(list)
    index = defaultdict(list)

    def shingles(text):
        return {text[p : p + GRAM] for p in range(len(text) - GRAM + 1)}

    frequency = Counter(gram for text in texts for gram in shingles(text))
    sizes = []
    for i, text in enumerate(texts):
        for j in exact[text]:
            yield i, j
        exact[text].append(i)
        grams = shingles(text)
        sizes.append(len(grams))
        votes = Counter()
        for gram in grams:
            if frequency[gram] <= MAX_POSTINGS:
                votes.update(index[gram])
                index[gram].append(i)
        for j, shared in votes.items():
            # Cặp có đủ 5-gram hiếm mới cần tính Dice trên toàn bộ 5-gram.
            total = sizes[i] + sizes[j]
            if text == texts[j] or shared < 3 or 2 * shared < 0.25 * total:
                continue
            if 2 * len(grams & shingles(texts[j])) >= 0.55 * total:
                yield i, j


def _unit_wave(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 22050 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"WAV không hợp lệ để so trùng: {path}")
    x -= x.mean()
    energy = float(np.linalg.norm(x))
    if energy <= 1e-8:
        raise ValueError(f"WAV không có biến thiên: {path}")
    return x / energy


def _rank(r):
    return (r["split"] == "val", float(r["cer"]), -float(r["similarity"]), r["id"])


def deduplicate(rows):
    """Trả về {id: lý_do_loại}, không đổi dữ liệu đầu vào hay xóa tệp.

    Truyền cả train và val của tất cả speaker một lần. Nếu cùng âm thanh
    mang nhiều ID giọng thì cách ly toàn bộ cụm để tránh tự đoán danh tính.
    """
    ordered = sorted(rows, key=_rank)
    if len(ordered) != len({r["id"] for r in ordered}):
        raise ValueError("ID clip bị lặp khi lọc trùng")
    for r in ordered:
        if (
            r["split"] not in ("train", "val")
            or not r["source_sha"]
            or not r["audio_sha"]
            or not _normal(r["text"])
        ):
            raise ValueError(f"Thiếu nguồn, hash, lời hoặc sai split: {r['id']}")

    # Nút gốc là hàng tốt nhất theo _rank, không phụ thuộc thứ tự tải.
    parents = list(range(len(ordered)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    reps = {}
    for i, row in enumerate(ordered):
        parents[i] = reps.setdefault(row["audio_sha"], i)
    unique = list(reps.values())
    texts = [_normal(row["text"]) for row in ordered]
    load = lru_cache(maxsize=32)(_unit_wave)
    try:
        for i, j in _candidates([texts[k] for k in unique]):
            a, b = unique[i], unique[j]
            ra, rb = root(a), root(b)
            if ra == rb:
                continue
            x, y = load(ordered[a]["wav"]), load(ordered[b]["wav"])
            # So cả hai cực tính, bỏ qua chênh lệch gain và độ trễ khi mã hóa.
            peak = np.max(np.abs(correlate(x, y, mode="full", method="fft")))
            if peak >= XCORR_MIN:
                parents[max(ra, rb)] = min(ra, rb)
    finally:
        load.cache_clear()

    conflicts = {
        root(i) for i, r in enumerate(ordered) if ordered[root(i)]["speaker_id"] != r["speaker_id"]
    }
    reject = {}
    sources, train_words = set(), set()
    for i, r in enumerate(ordered):
        lead = root(i)
        if lead in conflicts:
            reject[r["id"]] = "speaker_conflict"
        elif i != lead:
            same = r["audio_sha"] == ordered[lead]["audio_sha"]
            reject[r["id"]] = "duplicate_hash" if same else "duplicate_wave"
        elif r["split"] == "train":
            sources.add(r["source_sha"])
            train_words.add(texts[i])
        elif r["source_sha"] in sources:
            reject[r["id"]] = "val_source_overlap"
        elif texts[i] in train_words:
            reject[r["id"]] = "val_text_overlap"
    return reject

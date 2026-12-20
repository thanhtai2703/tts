"""Write the accepted set to a separate directory, with integrity checks."""

import csv
import hashlib
import json
import math
import re
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

from listen import write_review

SHARD_LIMIT = 200_000_000
COLUMNS = """id wav_path text speaker_id style duration cer snr_db speaker_index style_id
split ser mode similarity mos_sig mos_bak mos_ovr reviewed balanced output_sha""".split()
# Limit exports to known metadata. Never copy raw paths, URLs or source-side secrets.
SAFE = (
    COLUMNS
    + """source_sha audio_sha cer_measured start_s end_s asr_model check_model gain_db
acoustic_snr_db clip_fraction peak_dbfs rms_dbfs trim_left_s trim_right_s speech_ratio
max_pause_s demucs_used demucs_tested demucs_decision frames weak_half half_pair
input_lufs source_lufs output_lufs output_peak_dbfs score""".split()
)


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def _csv(path, rows, fields, delimiter="|"):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fields,
            delimiter=delimiter,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _balanced(train):
    groups = defaultdict(list)
    for r in train:
        groups[r["speaker_id"]].append(r)
    limit = min(math.fsum(r["duration"] for r in group) for group in groups.values())

    def rank(r):
        return (
            not r["reviewed"],
            -float(r.get("mos_ovr") or 0),
            float(r["cer"]),
            -float(r["similarity"]),
            r["id"],
        )

    selected = set()
    for group in groups.values():
        remaining = limit
        for r in sorted(group, key=rank):
            if r["duration"] <= remaining + 1e-6:
                selected.add(r["id"])
                remaining -= r["duration"]
        # Avoid empty groups for a very short pilot. Pick only the shortest single clip.
        if not any(r["id"] in selected for r in group):
            selected.add(min(group, key=lambda r: (r["duration"], rank(r)))["id"])
    return selected


def _manifests(folder, name, rows):
    _write(
        folder / (name + ".txt"),
        "".join(f"{r['wav_path']}|{r['text']}|{r['speaker_id']}\n" for r in rows),
    )
    _write(
        folder / (name + "_style.txt"),
        "".join(
            f"{r['wav_path']}|{r['text']}|{r['speaker_index']}|{r['style_id']}\n"
            for r in rows
        ),
    )


def _parquet(dest, split, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = dest / "parquet"
    directory.mkdir(exist_ok=True)
    types = dict.fromkeys(
        "id wav_path text style split mode output_sha".split(), pa.string()
    )
    types.update(dict.fromkeys(["speaker_id", "speaker_index", "style_id"], pa.int64()))
    types.update(dict.fromkeys(["reviewed", "balanced"], pa.bool_()))
    types.update(
        dict.fromkeys(
            "duration cer ser similarity snr_db mos_sig mos_bak mos_ovr".split(),
            pa.float64(),
        )
    )
    features = {
        k: {"dtype": str(t) if t != pa.float64() else "float64", "_type": "Value"}
        for k, t in types.items()
    }
    features["audio"] = {"sampling_rate": 22050, "_type": "Audio"}
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [*types.items(), ("audio", audio_type)],
        metadata={
            b"huggingface": json.dumps({"info": {"features": features}}).encode("utf-8")
        },
    )
    # Keep only one small row group in RAM at a time. Shard by input audio bytes.
    cursor = part = 0
    while cursor < len(rows):
        shard = directory / f"{split}-{part:05d}.parquet"
        size = 0
        with pq.ParquetWriter(
            shard, schema, compression="zstd", use_dictionary=False
        ) as writer:
            batch = []
            while cursor < len(rows):
                r = rows[cursor]
                path = dest / r["wav_path"]
                n = path.stat().st_size
                if size and size + n > SHARD_LIMIT:
                    break
                item = {k: r.get(k) for k in types}
                item["audio"] = {"bytes": path.read_bytes(), "path": r["wav_path"]}
                batch.append(item)
                size += n
                cursor += 1
                if len(batch) >= 48:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        part += 1


def _generate(dest, rows, summary, parquet):
    labels = {int(s["speaker_id"]): s for s in summary}
    if len(labels) != len(summary) or not labels:
        raise ValueError("Danh mục giọng trống hoặc lặp ID.")
    indices = {k: i for i, k in enumerate(sorted(labels))}
    styles = {k: i for i, k in enumerate(sorted({s["style"] for s in summary}))}
    all_rows = []
    ids = set()
    for src in rows:
        sid, uid = int(src["speaker_id"]), src["id"]
        rel = f"wavs/{sid}/{uid}.wav"
        if (
            not re.fullmatch("[a-f0-9]{24}", uid)
            or uid in ids
            or src["wav_path"] != rel
            or sid not in labels
            or labels[sid]["style"] != src["style"]
            or src["split"] not in {"train", "val"}
            or not src["text"].strip()
            or re.search(r"[|\r\n\x00]", src["text"])
        ):
            raise ValueError(f"Clip không hợp lệ khi xuất: {uid!r}")
        ids.add(uid)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = Path(src["wav"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != src["output_sha"]:
            raise ValueError(f"Sai SHA-256 WAV {uid}")
        target.write_bytes(payload)
        with wave.open(str(target), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
            if (
                (audio.getframerate(), audio.getnchannels(), audio.getsampwidth())
                != (22050, 1, 2)
                or not duration
                or abs(float(src["duration"]) - duration) > 0.002
                or len(audio.readframes(audio.getnframes())) != 2 * audio.getnframes()
            ):
                raise ValueError(f"Định dạng hoặc thời lượng WAV không khớp {uid}")
        r = {k: src[k] for k in SAFE if k in src}
        for key in ("asr_model", "check_model"):
            if key in r and not re.fullmatch(
                r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)?",
                str(r[key]),
            ):
                r[key] = "local"
        r.update(
            speaker_id=sid,
            speaker_index=indices[sid],
            style_id=styles[r["style"]],
            reviewed=bool(src.get("reviewed")),
            duration=round(duration, 7),
        )
        all_rows.append(r)
    all_rows.sort(key=lambda r: (r["speaker_id"], r["id"]))
    train = [r for r in all_rows if r["split"] == "train"]
    val = [r for r in all_rows if r["split"] == "val"]
    if set(labels) != {r["speaker_id"] for r in train}:
        raise ValueError("Mỗi giọng đã chọn phải có dữ liệu train.")
    subset = _balanced(train)
    for r in all_rows:
        r["balanced"] = r["id"] in subset
    _write(dest / "speaker_map.json", _json(indices) + "\n")
    _write(dest / "style_map.json", _json(styles) + "\n")
    _write(dest / "provenance.jsonl", "".join(_json(r) + "\n" for r in all_rows))
    stats = []
    for sid in sorted(labels):
        s = labels[sid]
        tr, va = (
            [r for r in split if r["speaker_id"] == sid] for split in (train, val)
        )
        stats.append(
            dict(
                speaker_id=sid,
                speaker=s["speaker"],
                style=s["style"],
                speaker_index=indices[sid],
                style_id=styles[s["style"]],
                train=len(tr),
                val=len(va),
                train_hours=round(sum(r["duration"] for r in tr) / 3600, 6),
                val_hours=round(sum(r["duration"] for r in va) / 3600, 6),
                balanced_hours=round(
                    sum(r["duration"] for r in tr if r["balanced"]) / 3600, 6
                ),
                reviewed=sum(r["reviewed"] for r in tr + va),
                mode=tr[0]["mode"],
            )
        )
    _csv(dest / "summary.csv", stats, list(stats[0]), ",")
    _write(dest / "speakers.json", _json({s["speaker_id"]: s for s in stats}) + "\n")
    _csv(dest / "metadata.csv", all_rows, COLUMNS)
    _manifests(dest, "train_balanced", [r for r in train if r["balanced"]])
    files = []
    for name, part in [("train", train), ("val", val)]:
        _csv(dest / (name + ".csv"), part, COLUMNS)
        _manifests(dest, name, part)
        if part and parquet:
            split = "train" if name == "train" else "validation"
            _parquet(dest, split, part)
            files.append(
                f'      - split: {split}\n        path: "parquet/{split}-*.parquet"\n'
            )
    header = (
        "---\nlanguage:\n  - vi\nconfigs:\n  - config_name: default\n    data_files:\n"
        + "".join(files)
        + "---\n"
        if files
        else ""
    )
    _write(
        dest / "README.md",
        header
        + f"""# MatchaVN Clean12

Bản xuất tiếng Việt có {len(stats)} giọng, {len(train)} đoạn train và {len(val)} đoạn validation.
Mở listen.html cùng thư mục wavs để kiểm tra âm thanh và lời chép. Giọng theo cụm chính chưa
xác nhận danh tính. Cần xác nhận quyền sử dụng bản ghi trước khi chia sẻ hay huấn luyện.

- WAV mono 22.050 Hz PCM 16-bit. Các đường dẫn tính từ thư mục này.
- train.txt và val.txt dùng wav_path|text|speaker_id với ID gốc.
- train_style.txt và val_style.txt dùng wav_path|text|speaker_index|style_id, chỉ số từ 0.
- train_balanced.txt và train_balanced_style.txt chọn tập con gần thời lượng giọng ngắn nhất,
  ưu tiên duyệt tay và chất lượng. Hai bản dùng chung validation, không lặp clip.
- Các tệp CSV theo đoạn dùng dấu |, summary.csv dùng dấu phẩy. Mã ánh xạ nằm trong
  speaker_map.json và style_map.json. Kiểm tra lại ánh xạ khi thay tập giọng hoặc checkpoint.
- CER và SER phản ánh mức bất đồng giữa hai ASR ở bước gốc. DNSMOS là ước lượng tự động.
""",
    )
    write_review(dest, all_rows, stats)


def export_dataset(out, rows, summary, parquet=True):
    """Atomically replace the requested empty folder with the checked export on Linux."""
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError(f"Thư mục xuất không trống: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        folder = Path(staging) / "export"
        folder.mkdir()
        _generate(folder, rows, summary, parquet)
        folder.replace(out)

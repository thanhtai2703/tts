import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def key(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]


def write(path, txt):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(txt, encoding="utf8")
    tmp.replace(path)


def dump(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def read(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def profile(cfg, style):
    return {**cfg["default"], **cfg["styles"][style]}


def pool(g):
    return Path("work") / g


def manifest(g, stage):
    return pool(g) / f"{stage}.jsonl"


def replace_stage(g, stage, rows):
    # Dữ liệu cũ dưới hạ nguồn không còn hợp lệ. Giữ cache ASR theo hash và quyết định nghe.
    steps = ["p1_raw", "p2_segments", "p2_speakers", "p3_asr", "p4_all", "p4_filtered"]
    for later in steps[steps.index(stage) + 1 :]:
        manifest(g, later).unlink(missing_ok=True)
    dump(manifest(g, stage), rows)

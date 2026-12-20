"""I/O for the original TARs, immutable work objects and verified archives."""

import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
from pathlib import Path

SR = 22050


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def key(*x):
    return hashlib.sha256(js(x).encode()).hexdigest()[:24]


def write(p, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name("." + p.name + ".tmp")
    q.write_text(body, encoding="utf-8")
    q.replace(p)


def save(p, x):
    write(p, js(x) + "\n")


def load(p):
    return json.loads(p.read_bytes())


def table(p, rows, keys):
    out = io.StringIO()
    w = csv.DictWriter(out, keys.split(), extrasaction="ignore")
    w.writeheader()
    for row in rows:
        w.writerow(
            {
                k: (
                    "'" + v
                    if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                    else v
                )
                for k, v in row.items()
            }
        )
    write(p, "\ufeff" + out.getvalue())


def check(b, msg):
    if not b:
        raise ValueError(msg)


def pack(root, target, files=None):
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".tmp")
    with tarfile.open(temp, "w", format=tarfile.USTAR_FORMAT) as f:
        paths = files if files is not None else root.rglob("*")
        for p in sorted(paths):
            if p.is_dir():
                continue
            check(not p.is_symlink() and p.is_file(), f"Không đóng gói {p}")
            h = tarfile.TarInfo(p.relative_to(root).as_posix())
            h.size = p.stat().st_size
            with p.open("rb") as src:
                f.addfile(h, src)
    temp.replace(target)
    return target


def extract(path, out, pattern):
    # Only regular files in the requested namespace. No path traversal or links.
    total = 0
    with tarfile.open(path, "r:") as f:
        for m in f:
            total += m.size
            check(
                m.isfile()
                and not m.issparse()
                and 0 <= m.size
                and total <= Path(path).stat().st_size
                and re.fullmatch(pattern, m.name)
                and all(z not in ("", ".", "..") for z in m.name.split("/")),
                f"TAR không hợp lệ {m.name!r}",
            )
            dest = out / m.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with f.extractfile(m) as a, dest.open("xb") as b:
                shutil.copyfileobj(a, b)


def validate(row, sid, style):
    uid = row["id"]
    check(
        re.fullmatch("[a-f0-9]{24}", uid)
        and row["wav_path"] == f"wavs/{sid}/{uid}.wav"
        and row["speaker_id"] == sid
        and row["style"] == style
        and row["split"] in ("train", "val")
        and all(
            re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("source_sha", "audio_sha")
        )
        and 0 < row["duration"] <= 12
        and row["text"].strip()
        and not re.search(r"[|\x00-\x1f]", row["text"]),
        f"Sai metadata {uid!r}",
    )


def old_rows(path, tmp, meta, limit=0):
    sid = meta["speaker_id"]
    check(
        path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"],
        f"Sai SHA-256 gói {sid}",
    )
    extract(
        path,
        tmp,
        rf"(?:metadata\.csv|train\.(?:csv|txt)|val\.(?:csv|txt)|speakers\.json|summary\.csv|provenance\.jsonl|wavs/{sid}/[a-f0-9]{{24}}\.wav)",
    )
    rows = [
        json.loads(x) for x in (tmp / "provenance.jsonl").read_text("utf8").splitlines()
    ]
    check(
        len(set(x["id"] for x in rows)) == len(rows)
        and all(
            sum(x["split"] == part for x in rows) == meta[part]
            for part in ("train", "val")
        ),
        f"Sai số đoạn {sid}",
    )
    for r in rows:
        validate(r, sid, meta["style"])
        r["wav"] = str(tmp / r["wav_path"])
        check(Path(r["wav"]).is_file(), "Thiếu WAV")
    if limit:
        rows = [
            x
            for p in ("train", "val")
            for x in sorted(
                [r for r in rows if r["split"] == p], key=lambda r: key(r["id"])
            )[: limit if p == "train" else max(2, limit // 4)]
        ]
    return rows

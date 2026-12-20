"""Apply explicit reviews, global deduplication, exact frame quotas and paired selection."""

import re
import shutil
import unicodedata
from collections import Counter

from core import SR, check, save, table
from dedup import deduplicate
from listen import write_review
from sources import CATALOG

STYLES = tuple(dict.fromkeys(s["style"] for s in CATALOG.values() if not s["backup"]))
MIN_FRAMES = 3600 * SR
MAX_FRAMES = 3 * MIN_FRAMES
MIN_VAL = 5


def clean(rows, reviews, only):
    kept = []
    bad = {}
    for row in rows:
        r = row.copy()
        uid = r["id"]
        d = reviews.get(uid)
        if d is not None:
            check(d["action"] in ("drop", "keep"), "Sai quyết định nghe kiểm")
            if d["action"] == "drop":
                bad[uid] = "review_drop"
                continue
            if "text" in d:
                t = unicodedata.normalize("NFC", d["text"].strip())
                check(
                    0 < len(t) <= 800
                    and not re.search(r"[|\x00-\x1f_\ufffd]", t)
                    and re.search(r"\w", t),
                    "Câu sửa không hợp lệ",
                )
                r.update(text=t, cer_measured=False)
            r["reviewed"] = True
        elif only:
            bad[uid] = "unreviewed"
            continue
        kept.append(r)
    bad.update(deduplicate(kept))
    kept = sorted(
        (r for r in kept if r["id"] not in bad),
        key=lambda r: (not r["reviewed"], -r["score"], r["id"]),
    )
    sizes = Counter()
    counts = Counter()
    result = []
    for r in kept:
        sid = r["speaker_id"]
        if r["split"] == "train":
            if sizes[sid] + r["frames"] > MAX_FRAMES:
                bad[r["id"]] = "cap_train"
                continue
            sizes[sid] += r["frames"]
        else:
            if counts[sid] >= 40:
                bad[r["id"]] = "cap_val"
                continue
            counts[sid] += 1
        result.append(r)
    return result, bad


def measure(rows):
    tr = sum(r["frames"] for r in rows if r["split"] == "train")
    va = sum(r["split"] == "val" for r in rows)
    return tr, va


def enough(rows, minutes=60):
    tr, va = measure(rows)
    return tr >= minutes * SR * 60 and va >= MIN_VAL


def eligible(rows, speakers):
    stats = []
    for sid in sorted(speakers):
        sub = [r for r in rows if r["speaker_id"] == sid]
        tr, va = measure(sub)
        c = CATALOG[sid]
        stats.append(
            dict(
                speaker_id=sid,
                speaker=c["name"],
                style=c["style"],
                backup=c["backup"],
                train_clips=len(sub) - va,
                train_min=round(tr / (60 * SR), 3),
                train_frames=tr,
                val_clips=va,
                need_train_s=max(0, (MIN_FRAMES - tr + SR - 1) // SR),
                need_val=max(0, MIN_VAL - va),
                quality=round(sum(r["score"] for r in sub) / max(1, len(sub)), 4),
                reviewed=sum(bool(r.get("reviewed")) for r in sub),
                mode=",".join(sorted(set(r["mode"] for r in sub))),
                eligible=enough(sub),
                selected=False,
            )
        )
    pairs = {}
    chosen = []
    for st in STYLES:
        candidates = sorted(
            (s for s in stats if s["style"] == st and s["eligible"]),
            key=lambda s: (
                s["backup"],
                -s["quality"],
                -s["train_frames"],
                s["speaker_id"],
            ),
        )
        pairs[st] = {
            "eligible": [s["speaker_id"] for s in candidates],
            "missing": max(0, 2 - len(candidates)),
            "selected": [],
        }
        if len(candidates) >= 2:
            for s in candidates[:2]:
                s["selected"] = True
                chosen.append(s["speaker_id"])
                pairs[st]["selected"].append(s["speaker_id"])
    return chosen, pairs, stats


def report_to(out, rows, rejected, units, speakers, args, source, issues):
    from export import export_dataset

    chosen, pairs, stats = eligible(rows, speakers)
    selected = [r for r in rows if r["speaker_id"] in chosen]
    report = dict(
        complete=len(chosen) == 12 and len(pairs) == 6,
        selected=chosen,
        styles=pairs,
        speakers=stats,
        source=args.source,
        source_revision=source.rev,
        rejected=dict(Counter(x["reason"] for x in rejected)),
        command=args.command,
        demucs=args.demucs,
        only_reviewed=args.reviewed_only,
        parquet=args.parquet,
        issues=issues,
        minimum_validation_clips=MIN_VAL,
        minimum_train_minutes=60,
        goal=args.goal,
    )
    if selected:
        export_dataset(
            out, selected, [s for s in stats if s["selected"]], parquet=args.parquet
        )
    else:
        out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", report)
    save(out / "units.json", units)
    table(
        out / "recordings.csv",
        units,
        "speaker_id kind tag url title source_sha split window_minutes count",
    )
    table(
        out / "report.csv",
        stats,
        "speaker_id speaker style backup selected eligible train_clips train_min val_clips need_train_s need_val quality reviewed mode",
    )
    table(out / "rejects.csv", rejected, "speaker_id id split reason source_sha")
    # Smaller review bundle for all candidate voices, including short or unpaired ones.
    demo = out / "review"
    demo.mkdir(exist_ok=True)
    sample = []
    for sid in sorted(speakers):
        ordered = sorted(
            (r for r in rows if r["speaker_id"] == sid),
            key=lambda r: (r["score"], r["id"]),
        )
        # Spread samples across the range, include outliers.
        n = min(12, len(ordered))
        sample.extend(
            ordered[round(i * (len(ordered) - 1) / max(1, n - 1))] for i in range(n)
        )
    for r in sample:
        p = demo / r["wav_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r["wav"], p)
    write_review(demo, sample, stats)
    return report

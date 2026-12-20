"""Sequence processing by speaker, then join train/validation and enforce style pairs."""

import shutil
import tempfile
import time
from itertools import combinations
from pathlib import Path

from core import SR, check, key, load, old_rows, sha, write
from extra import MediaError, prepare_media
from quality import Models, process
from select12 import MIN_VAL, STYLES, clean, eligible, enough, measure, report_to
from sources import CATALOG, candidates, fetch
from storage import Cache, Source, publish


def anchors(rows, n=3):
    part = sorted(
        (r for r in rows if r["split"] == "train"),
        key=lambda r: (r["duration"] < 4, -r["similarity"], -r["score"], r["id"]),
    )
    return [Path(r["wav"]) for r in part[:n]]


def voice_conflicts(model, rows, ids):
    from voice import _unit

    profiles = {}
    for sid in sorted(ids):
        sub = [r for r in rows if r["speaker_id"] == sid]
        if not enough(sub):
            continue
        paths = anchors(sub, 10)
        x, _ = model._embed(paths, split=False)
        profiles[sid] = _unit(_unit(x).mean(axis=0))
    return [
        (a, b, round(float(profiles[a] @ profiles[b]), 4))
        for a, b in combinations(profiles, 2)
        if profiles[a] @ profiles[b] >= 0.70
    ]


def files_at(where, sid):
    return sorted(
        p
        for p in (where / str(sid)).glob("*")
        if p.is_file()
        and p.suffix.lower()
        in (".mp3", ".m4a", ".wav", ".flac", ".aac", ".mp4", ".webm", ".opus", ".ogg")
    )


class Job:
    def __init__(self, args, hub):
        self.a = args
        self.source = Source(args)
        self.root = args.work / args.name
        self.root.mkdir(exist_ok=True, parents=True)
        self.pilot = args.command == "pilot"
        self.models = Models(args.device, args.batch, args.demucs)
        self.hub = hub
        self.units = {}
        self.reviews = load(args.review) if args.review else {}
        check(isinstance(self.reviews, dict), "review.json phải là object")
        self.issues = []
        self.start = time.monotonic()
        self.limit = args.samples if self.pilot else 0
        code = Path(__file__).parent
        self.version = key(
            "flow1",
            *[
                sha(code / f)
                for f in [
                    "core.py",
                    "quality.py",
                    "voice.py",
                    "mos.py",
                    "acoustic.py",
                    "extra.py",
                    "first.py",
                    "flow.py",
                    "legacy/config/settings.yaml",
                    "legacy/p2_segment.py",
                    "legacy/p4_filter.py",
                    "legacy/p3_transcribe.py",
                    "legacy/text_vi.py",
                    "legacy/common.py",
                    "legacy/_asr.py",
                ]
            ],
        )

    def issue(self, sid, reason, exc=None):
        if exc:
            reason += " · " + type(exc).__name__
        print(f"[{sid}] {reason}", flush=True)
        self.issues.append(dict(speaker_id=sid, reason=reason))

    def augment(self, sid, stage, media, fingerprint, refs, mode, hold, tag, seq):
        a = self.a
        style = CATALOG[sid]["style"]
        temp = self.root / "asr"
        import torch

        if a.device == "cuda":
            torch.cuda.empty_cache()
        rows = prepare_media(media, sid, style, temp, a.batch, a.device, a.window)
        check(
            all(r["source_sha"] == fingerprint for r in rows), "Tệp nguồn đã thay đổi."
        )
        if hold:
            for r in rows:
                r["split"] = "val"
        return dict(
            kind="extra",
            source_sha=fingerprint,
            tag=tag,
            seq=seq,
            split="val" if hold else "train",
        ), process(rows, sid, style, stage, self.models, refs, mode)

    def original(self, sid, stage, meta, refs):
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            rows = old_rows(self.source.archive(sid), Path(temp), meta, self.limit)
            from first import redo_original

            redo_original(
                rows,
                sid,
                meta["style"],
                self.root / "vocals-asr",
                self.a.device,
                self.a.batch,
            )
            return dict(
                kind="original", seq=0, tag="base", source_sha=meta["sha256"]
            ), process(
                rows,
                sid,
                meta["style"],
                stage,
                self.models,
                refs,
                "reference" if refs else "dominant",
            )

    def rows(self, sid):
        return [r for u in self.units[sid] for r in u["rows"]]

    def speaker(self, sid):
        a = self.a
        item = CATALOG[sid]
        style = item["style"]
        print(f"\n=== {sid} · {item['name']} · {style} ===", flush=True)
        meta = self.source.record.get(str(sid)) if not item["backup"] else None
        if meta is not None:
            check(
                meta["style"] == style
                and meta["speaker_id"] == sid
                and meta["speaker"] == item["name"],
                f"Tên, ID hoặc style đã đổi cho ID {sid}. Xác minh trước khi dùng.",
            )
        user_refs = sorted((a.refs / str(sid)).glob("*.wav"))
        sig = key(
            self.version,
            sid,
            style,
            item["name"],
            a.demucs,
            self.limit,
            [sha(p) for p in user_refs],
            meta and meta["sha256"],
        )
        cache = Cache(self.root, self.hub, sid, style, sig)
        units = self.units[sid] = []
        base = key(sig, "base")
        if meta:
            if (a.rebuild or a.reviewed_only) and base not in cache.known():
                raise ValueError(
                    f"Thiếu checkpoint gốc {sid}. Kiểm tra --name, --push, refs và cấu hình đã dùng."
                )
            units.append(
                cache.read(
                    base, lambda stage: self.original(sid, stage, meta, user_refs)
                )
            )
        elif not item["backup"]:
            self.issue(sid, "Thiếu TAR gốc")
        if self.pilot:
            return
        for uid in cache.known():
            if uid != base:
                units.append(cache.read(uid))
        units.sort(key=lambda u: (u["details"]["seq"], u["details"]["unit"]))
        seen = {u["details"]["source_sha"] for u in units}
        if meta:
            seen.update(meta["source_hashes"])
        used = {u["details"]["tag"] for u in units}

        def assess():
            subset = clean(self.rows(sid), self.reviews, a.reviewed_only)[0]
            tr, va = measure(subset)
            print(f"[{sid}] {tr / SR / 60:.2f} phút train · {va} đoạn val")
            return enough(subset, a.goal)

        if assess() or a.reviewed_only or a.rebuild:
            return

        def apply(media, tag, info=None):
            digest = sha(media)
            if digest in seen:
                return False
            refs = user_refs.copy()
            if not refs:
                for u in units:
                    auto = anchors(u["rows"])
                    if len(auto) >= 3:
                        refs = auto
                        break
            if not refs and (not item["backup"] or any(u["rows"] for u in units)):
                self.issue(
                    sid,
                    f"Chưa có tâm giọng đáng tin. Bổ sung refs/{sid}/*.wav, chạy lại.",
                )
                return True
            mode = "reference" if user_refs else "anchor" if refs else "dominant"
            tr, va = measure(clean(self.rows(sid), self.reviews, False)[0])
            hold = bool(tr and va < MIN_VAL and refs)
            side = Path(str(media) + ".tsv")
            uid = key(
                sig,
                digest,
                sha(side) if side.is_file() else "",
                a.window,
                [sha(p) for p in refs],
                hold,
            )
            seq = 1 + max((u["details"]["seq"] for u in units), default=0)

            def make(stage):
                details, output = self.augment(
                    sid, stage, media, digest, refs, mode, hold, tag, seq
                )
                details["window_minutes"] = a.window
                if info:
                    details.update(url=info["url"], title=info["title"][:240])
                return details, output

            try:
                u = cache.read(uid, make)
            except MediaError as e:
                self.issue(sid, "Tệp không giải mã được hoặc sai TSV", e)
                return False
            units.append(u)
            seen.add(digest)
            used.add(tag)
            # ASR scratch contains only this program's generated data. Never remove user input.
            from extra import CONFIG
            from legacy.common import key as legacy_key
            from legacy.common import sha as legacy_sha

            mark = legacy_key(
                "first-a1",
                digest,
                sha(side) if side.is_file() else "",
                sid,
                style,
                float(a.window),
                legacy_sha(CONFIG),
            )
            shutil.rmtree(self.root / "asr" / f"{sid}-{mark}", ignore_errors=True)
            return assess()

        for media in files_at(a.extra, sid):
            if apply(media, "local-" + sha(media)[:24]):
                return
        if not a.online or (a.online_ids and sid not in a.online_ids):
            return
        if (
            not user_refs
            and not item["backup"]
            and not any(len(anchors(u["rows"])) >= 3 for u in units)
        ):
            self.issue(
                sid,
                f"Không có mẫu train tin cậy. Thêm refs/{sid}/*.wav để bổ sung giọng gốc.",
            )
            return
        try:
            items = list(candidates(sid, a.max_items + len(used)))
        except Exception as e:
            self.issue(
                sid,
                "Không lấy được danh sách nguồn. Kiểm tra kết nối hoặc dùng extra/",
                e,
            )
            return
        todo = [obj for obj in items if obj["key"] not in used][: a.max_items]
        if not todo:
            self.issue(sid, "Không còn tập mới trong danh sách nguồn.")
        failures = 0
        for idx, obj in enumerate(todo, 1):
            print(f"[{sid}] Nguồn mới {idx}/{len(todo)} · {obj['key']}", flush=True)
            try:
                media = fetch(obj, self.root / "downloads" / str(sid))
            except Exception as e:
                failures += 1
                self.issue(
                    sid,
                    f"Không lấy được {obj['key']} · thử lại sau hoặc dùng extra/{sid}/",
                    e,
                )
                if failures >= 3:
                    break
                continue
            failures = 0
            done = apply(media, obj["key"], obj)
            media.unlink(missing_ok=True)
            if done:
                return

    def merged(self):
        allrows = [r for sid in self.units for r in self.rows(sid)]
        good, bad = clean(allrows, self.reviews, self.a.reviewed_only)
        dropped = [
            dict(
                speaker_id=r["speaker_id"],
                id=r["id"],
                reason=bad[r["id"]],
                split=r["split"],
                source_sha=r["source_sha"],
            )
            for r in allrows
            if r["id"] in bad
        ]
        return good, dropped

    def run(self):
        a = self.a
        if self.pilot:
            for sid in (13, 17):
                self.speaker(sid)
        else:
            for sid, s in CATALOG.items():
                if not s["backup"]:
                    self.speaker(sid)
        # Only activate a new speaker for a missing slot in the same style.
        while True:
            good, dropped = self.merged()
            conflicts = voice_conflicts(self.models.v, good, self.units)
            exclude = {i for p in conflicts for i in p[:2]}
            survivors = [r for r in good if r["speaker_id"] not in exclude]
            chosen, pairs, stats = eligible(survivors, self.units)
            extras = []
            if not self.pilot:
                for st in STYLES:
                    if not pairs[st]["missing"]:
                        continue
                    pool = [
                        sid
                        for sid, c in CATALOG.items()
                        if c["style"] == st and c["backup"] and sid not in self.units
                    ]
                    pool.sort(key=lambda sid: (not bool(files_at(a.extra, sid)), sid))
                    if pool:
                        extras.append(pool[0])
            if not extras:
                break
            for sid in extras:
                self.speaker(sid)
        for one, two, sim in conflicts:
            self.issue(
                one, f"Tâm giọng gần ID {two} ({sim}), tạm giữ cả hai để nghe kiểm."
            )
        for r in good:
            if r["speaker_id"] in exclude:
                dropped.append(
                    dict(
                        speaker_id=r["speaker_id"],
                        id=r["id"],
                        split=r["split"],
                        source_sha=r["source_sha"],
                        reason="possible_same_voice",
                    )
                )
        units = [
            dict(**u["details"], voice=u["voice"])
            for us in self.units.values()
            for u in us
        ]
        dropped.extend(
            r for us in self.units.values() for u in us for r in u["rejects"]
        )
        release = self.root / ("pilot" if self.pilot else "releases")
        release.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=release, prefix=".build-") as tmp:
            stage = Path(tmp) / "result"
            report = report_to(
                stage,
                survivors,
                dropped,
                units,
                self.units,
                a,
                self.source,
                self.issues,
            )
            uid = key(
                sha(stage / "summary.json"),
                sha(stage / "units.json"),
                sha(stage / "rejects.csv"),
                [(r["id"], r["text"], r["reviewed"]) for r in survivors],
            )
            out = release / uid
            if not out.exists():
                stage.rename(out)
            else:
                check(
                    {
                        p.relative_to(stage): sha(p)
                        for p in stage.rglob("*")
                        if p.is_file()
                    }
                    == {
                        p.relative_to(out): sha(p)
                        for p in out.rglob("*")
                        if p.is_file()
                    },
                    "Thư mục kết quả đã bị sửa. Đổi tên thư mục đó, chạy lại.",
                )
        write(release / "LATEST.txt", uid + "\n")
        if self.hub:
            publish(self.hub, out, report)
        print(
            f"\nKết quả {out.resolve()} · {(time.monotonic() - self.start) / 60:.1f} phút"
        )
        for st, x in pairs.items():
            print(
                st,
                "chọn",
                x["selected"],
                "· đạt",
                x["eligible"],
                "· thiếu",
                x["missing"],
            )
        if self.pilot:
            print("PILOT · Đã thử trên mẫu. Nghe review/listen.html.")
        else:
            print(
                "ĐỦ 6 CẶP QUA LỌC TỰ ĐỘNG"
                if report["complete"]
                else "CHƯA ĐỦ 6 CẶP · xem report.csv, chỉ xuất các cặp đủ chuẩn."
            )
        return report

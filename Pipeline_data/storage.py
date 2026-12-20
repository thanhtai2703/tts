"""Download a pinned snapshot and resume completed speaker/recording objects."""

import os
import re
import tempfile
from pathlib import Path

from core import check, extract, load, pack, save, sha, validate
from hub import Hub, retry
from huggingface_hub import HfApi

SOURCE = "thanhtai111/MatchaTTS-Vietnamese"
DEST = "thanhtai111/MatchaVN-Clean12"
PREFIX = "matchavn/pho_large"
HEX = r"[0-9a-f]{24}"
SAFE = r"[A-Za-z0-9_./+-]+"


class Source:
    def __init__(self, args):
        self.repo = args.source
        self.local = args.source_dir
        self.api = HfApi(
            endpoint="https://huggingface.co", token=os.getenv("HF_TOKEN") or False
        )
        self.rev = (
            "local"
            if self.local
            else retry(
                lambda: self.api.repo_info(
                    self.repo, repo_type="dataset", revision=args.revision, timeout=60
                )
            ).sha
        )
        p = (
            self.local / "progress.json"
            if self.local
            else self.fetch(PREFIX + "/progress.json")
        )
        self.record = load(p)["speakers"]
        print(f"Nguồn {self.repo} · {self.rev} · {len(self.record)} ID")

    def fetch(self, filename):
        return Path(
            retry(
                lambda: self.api.hf_hub_download(
                    repo_id=self.repo,
                    repo_type="dataset",
                    revision=self.rev,
                    filename=filename,
                    etag_timeout=30,
                )
            )
        )

    def archive(self, sid):
        expected = f"{PREFIX}/speakers/speaker_{sid:03}.tar"
        check(self.record[str(sid)]["path"] == expected, f"Sai tên TAR {sid}")
        return self.local / f"{sid}.tar" if self.local else self.fetch(expected)


def connect(args):
    check(
        args.dest.casefold() not in {args.source.casefold(), SOURCE.casefold()},
        "Kho đích trùng với nguồn.",
    )
    check(os.getenv("HF_TOKEN"), "Thiếu HF_TOKEN cho kho đích riêng tư.")
    if args.command == "run":
        api = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])
        from huggingface_hub.errors import RepositoryNotFoundError

        try:
            retry(lambda: api.repo_info(args.dest, repo_type="dataset", timeout=60))
        except RepositoryNotFoundError:
            api.create_repo(
                repo_id=args.dest, repo_type="dataset", private=True, exist_ok=True
            )
    return Hub(args.dest, args.name)


def validate_unit(folder, uid, sid, style, signature):
    rec = load(folder / "unit.json")
    d = rec["details"]
    check(
        d["unit"] == uid
        and d["signature"] == signature
        and d["speaker_id"] == sid
        and d["count"] == len(rec["rows"]),
        "Checkpoint không khớp.",
    )
    for r in rec["rows"]:
        validate(r, sid, style)
        p = folder / r["wav_path"]
        check(sha(p) == r["output_sha"], f"Sai checksum WAV {uid}")
        r["wav"] = str(p)
    return rec


class Cache:
    def __init__(self, root, hub, sid, style, signature):
        self.hub = hub
        self.sid = sid
        self.style = style
        self.sig = signature
        self.rel = f"objects/{sid}/{signature}"
        self.path = root / self.rel
        self.path.mkdir(parents=True, exist_ok=True)
        self.remote = hub.state["groups"].get(str(sid), {}) if hub else {}

    def known(self):
        objects = {k for k, v in self.remote.items() if v["signature"] == self.sig}
        objects.update(
            p.name
            for p in self.path.iterdir()
            if re.fullmatch(HEX, p.name) and p.is_dir()
        )
        return sorted(objects)

    def read(self, uid, build=None):
        check(re.fullmatch(HEX, uid), "Sai ID checkpoint")
        dest = self.path / uid
        rel = f"{self.rel}/{uid}.tar"
        remote = self.remote.get(uid)
        with tempfile.TemporaryDirectory(dir=self.path, prefix=".stage-") as temp:
            stage = Path(temp) / "out"
            stage.mkdir()
            if not dest.exists():
                if remote:
                    print(f"[{self.sid}] Khôi phục {uid} từ Hub")
                    extract(
                        self.hub.download(remote, rel),
                        stage,
                        rf"unit\.json|wavs/{self.sid}/{HEX}\.wav",
                    )
                else:
                    check(build is not None, "Thiếu dữ liệu checkpoint")
                    details, (rows, rejects, meta) = build(stage)
                    details.update(
                        count=len(rows),
                        signature=self.sig,
                        speaker_id=self.sid,
                        unit=uid,
                    )
                    save(
                        stage / "unit.json",
                        dict(rows=rows, rejects=rejects, voice=meta, details=details),
                    )
                validate_unit(stage, uid, self.sid, self.style, self.sig)
                stage.rename(dest)
            else:
                print(f"[{self.sid}] Có sẵn {uid}")
            rec = validate_unit(dest, uid, self.sid, self.style, self.sig)
            if self.hub:
                if remote:
                    check(
                        self.hub.verified(remote)
                        and remote["path"] == self.hub.prefix + rel
                        and remote["meta_sha"] == sha(dest / "unit.json"),
                        "Bản Hub và máy hiện tại khác nhau. Dùng thư mục làm việc trống để tải bản trên Hub.",
                    )
                else:
                    print(f"[{self.sid}] Đang lưu {uid} lên Hub…")
                    self.hub.put(
                        rel,
                        pack(dest, Path(temp) / "unit.tar"),
                        "groups",
                        self.sid,
                        uid,
                        dict(rec["details"], meta_sha=sha(dest / "unit.json")),
                        f"Clean12 · {self.sid} · {uid}",
                    )
                    self.remote = self.hub.state["groups"][str(self.sid)]
                    print(f"[{self.sid}] Đã xác minh checkpoint trên Hub")
        return rec


def publish(hub, out, report):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        arc = pack(out, Path(tmp) / "release.tar")
        uid = sha(arc)[:24]
        details = dict(
            release=uid,
            complete=report["complete"],
            selected=report["selected"],
            source_revision=report["source_revision"],
        )
        hub.put(
            f"releases/{uid}.tar",
            arc,
            "speakers",
            "latest",
            None,
            details,
            f"Clean12 · {uid} · {len(details['selected'])} giọng",
        )
        print(f"Đã lưu và xác minh {uid} · {hub.repo}")


def retrieve(hub, target):
    rec = hub.state["speakers"].get("latest")
    check(rec, "Chưa có bản xuất. Dùng run --push để tiếp tục.")
    uid = rec["release"]
    check(re.fullmatch(HEX, uid), "Tên bản xuất không hợp lệ.")
    dest = target / uid
    check(not dest.exists(), f"{dest} đã tồn tại. Đổi --work nếu cần tải lại.")
    arc = hub.download(rec, f"releases/{uid}.tar")
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp) / "release"
        extract(arc, stage, SAFE)
        check((stage / "summary.json").is_file(), "Thiếu báo cáo")
        stage.rename(dest)
    print("Đã tải và kiểm tra SHA-256 tại", dest)

"""Một lần ghi gồm cả gói dữ liệu và progress.json. Không tạo repo công khai."""

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

from core import sha

SCHEMA = 1


def encoded(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def digest(item):
    if isinstance(item, bytes):
        return hashlib.sha256(item).hexdigest(), len(item)
    return sha(item), item.stat().st_size


def validate_path(path):
    if not re.fullmatch(r"[0-9A-Za-z_+./-]+", path) or any(
        p in ("", ".", "..") for p in path.split("/")
    ):
        raise ValueError(f"Đường dẫn Hub không hợp lệ: {path!r}")


def transient(exc):
    import requests

    code = getattr(getattr(exc, "response", None), "status_code", None)
    return code in (408, 429, 500, 502, 503, 504) or isinstance(
        exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)
    )


def retry(fn):
    for n in range(4):
        try:
            return fn()
        except Exception as exc:
            if n == 3 or not transient(exc):
                raise
            time.sleep(2**n)


class Hub:
    def __init__(self, repo, run, api=None):
        if not repo or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("Đặt --dest dạng tai-khoan/ten-dataset")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", run):
            raise ValueError("--name chỉ nhận chữ Latin, số, dấu gạch và gạch dưới")
        if api is None:
            from huggingface_hub import HfApi
            from huggingface_hub.utils import validate_repo_id

            validate_repo_id(repo)
            # Không ghi token vào file, log, tham số shell hoặc gọi git.
            if not os.environ.get("HF_TOKEN"):
                raise ValueError("Chưa đặt biến môi trường HF_TOKEN")
            api = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])
        self.api = api
        self.repo = repo
        self.prefix = f"clean12/{run}/"
        self.index = self.prefix + "progress.json"
        self.refresh()

    def info(self, rev="main"):
        result = retry(
            lambda: self.api.repo_info(
                repo_id=self.repo,
                repo_type="dataset",
                revision=rev,
                files_metadata=True,
                timeout=60,
            )
        )
        if result.private is not True:
            raise ValueError("Đã dừng. Hãy chọn Dataset ở chế độ Private.")
        if not result.sha or result.siblings is None:
            raise ValueError(
                "Không đọc được phiên bản kho. Hãy khởi tạo repo với README.md."
            )
        return result

    def fetch(self, name, force=False):
        validate_path(name)
        return Path(
            retry(
                lambda: self.api.hf_hub_download(
                    repo_id=self.repo,
                    repo_type="dataset",
                    revision=self.rev,
                    filename=name,
                    force_download=force,
                    etag_timeout=30,
                )
            )
        )

    def refresh(self):
        info = self.info()
        self.rev = info.sha
        self.files = {s.rfilename: s for s in info.siblings}
        if self.index not in self.files:
            if any(p.startswith(self.prefix) for p in self.files):
                raise ValueError(
                    "Kho có dữ liệu nhưng thiếu progress.json. Dùng --name khác để tránh ghi đè."
                )
            self.state = {"schema": SCHEMA, "speakers": {}, "groups": {}}
        else:
            self.state = json.loads(self.fetch(self.index).read_text(encoding="utf8"))
            if self.state.get("schema") != SCHEMA or not all(
                isinstance(self.state.get(k), dict) for k in ("speakers", "groups")
            ):
                raise ValueError("progress.json không tương thích. Kiểm tra --name.")

    def verified(self, item):
        name = item["path"]
        validate_path(name)
        if not name.startswith(self.prefix):
            raise ValueError("Sai phạm vi checkpoint")
        file = self.files.get(name)
        if file is None or (file.size is not None and file.size != item["bytes"]):
            return False
        remote_hash = getattr(file.lfs, "sha256", None)
        if remote_hash:
            return remote_hash == item["sha256"]
        # File Git nhỏ không có SHA-256 LFS. Tải đúng commit rồi băm nội dung.
        return digest(self.fetch(name)) == (item["sha256"], item["bytes"])

    def download(self, item, expected):
        name = self.prefix + expected
        if item["path"] != name or not self.verified(item):
            raise ValueError(f"Thiếu hoặc sai checksum trên Hub: {name}")
        for force in (False, True):
            p = self.fetch(name, force)
            if digest(p) == (item["sha256"], item["bytes"]):
                return p
        raise ValueError(f"Tải về sai SHA-256: {name}")

    def put(self, relative, payload, section, uid, field, details, title):
        """Khóa lạc quan bằng SHA cha. Chỉ thử lại nếu dữ liệu trên Hub chưa đổi."""
        from huggingface_hub import CommitOperationAdd

        validate_path(relative)
        name = self.prefix + relative
        h, size = digest(payload)
        record = dict(details, path=name, sha256=h, bytes=size)
        state = copy.deepcopy(self.state)
        node = state[section].setdefault(str(uid), {})
        if field:
            node[field] = record
        else:
            state[section][str(uid)] = record
        if state == self.state and self.verified(record):
            return
        parent = self.rev
        expected = encoded(state)
        for attempt in range(4):
            head = self.info()
            if head.sha != parent:
                self.refresh()
                if self.state == state and self.verified(record):
                    return
                raise RuntimeError(
                    "Repo vừa được máy khác cập nhật. Chạy lại lệnh cũ để đồng bộ."
                )
            operations = [
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=payload),
                CommitOperationAdd(path_in_repo=self.index, path_or_fileobj=expected),
            ]
            try:
                self.api.create_commit(
                    repo_id=self.repo,
                    repo_type="dataset",
                    revision="main",
                    operations=operations,
                    commit_message=title,
                    parent_commit=parent,
                )
            except Exception as exc:
                # Có thể máy chủ đã commit nhưng máy thuê chưa nhận được phản hồi.
                self.refresh()
                if self.state == state and self.verified(record):
                    return
                if self.rev != parent or attempt == 3 or not transient(exc):
                    raise
                time.sleep(2**attempt)
                continue
            self.refresh()
            if self.state != state or not self.verified(record):
                raise RuntimeError(
                    f"Không xác minh được commit {name}. Kiểm tra status trước khi đổi máy."
                )
            return

"""MatchaVN Clean12. Run from the unpacked Clean12 directory."""

import argparse
import fcntl
import os
import re
import sys
from pathlib import Path

from core import check
from storage import DEST, SOURCE, Source, connect, retrieve


def parse(argv=None):
    p = argparse.ArgumentParser(
        description="Clean12 · Lọc giọng tiếng Việt, 6 phong cách × 2 người."
    )
    p.add_argument(
        "command", choices=("plan", "doctor", "pilot", "run", "status", "pull")
    )
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--source-dir", type=Path, help="progress.json và <id>.tar trên đĩa")
    p.add_argument("--revision", default="main")
    p.add_argument("--name", default="first1")
    p.add_argument(
        "--push",
        action="store_true",
        help="Tạo hoặc dùng Dataset riêng tư, bật resume từ Hub",
    )
    p.add_argument("--dest", default=DEST)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--demucs", choices=("always",), default="always")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument(
        "--goal", type=int, default=65, help="Mục tiêu train khi bổ sung, 60–180 phút"
    )
    p.add_argument("--refs", type=Path, default=Path("refs"))
    p.add_argument("--extra", type=Path, default=Path("extra"))
    p.add_argument(
        "--online",
        action="store_true",
        help="Tìm thêm từ danh mục nguồn bạn có quyền sử dụng",
    )
    p.add_argument(
        "--online-ids",
        nargs="+",
        type=int,
        help="Chỉ tải thêm cho những ID đã cho phép",
    )
    p.add_argument(
        "--max-items",
        type=int,
        default=16,
        help="Số tập mạng mới tối đa mỗi ID mỗi lần chạy",
    )
    p.add_argument(
        "--window",
        type=int,
        default=45,
        help="Số phút đầu mỗi tệp mới. 0 là toàn bộ tệp",
    )
    p.add_argument("--parquet", action="store_true")
    p.add_argument("--review", type=Path)
    p.add_argument("--reviewed-only", action="store_true")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Xuất lại từ các checkpoint, không thêm bản ghi",
    )
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="Mã thoát 3 khi chưa đủ 12 giọng",
    )
    a = p.parse_args(argv)
    check(re.fullmatch(r"[A-Za-z0-9_-]{1,60}", a.name), "--name không hợp lệ")
    check(
        60 <= a.goal <= 180
        and 0 <= a.window <= 1440
        and 1 <= a.max_items <= 500
        and 1 <= a.batch <= 64
        and 5 <= a.samples <= 100,
        "Sai giới hạn tham số",
    )
    check(
        not (
            a.online
            or a.push
            or a.online_ids
            or a.rebuild
            or a.review
            or a.reviewed_only
            or a.require_complete
        )
        or a.command == "run",
        "Chỉ dùng các cờ xử lý toàn bộ với run.",
    )
    check(
        not a.reviewed_only or a.review,
        "Chọn --review review.json cho chế độ duyệt tay",
    )
    check(
        not a.online_ids or a.online,
        "Bổ sung --online nếu đã có quyền dùng các ID chỉ định.",
    )
    check(
        not a.online or not (a.rebuild or a.reviewed_only),
        "Khi xuất lại hoặc chỉ lấy mẫu duyệt tay, bỏ --online.",
    )
    return a


def main(argv=None):
    a = parse(argv)
    if a.command in ("status", "pull"):
        hub = connect(a)
        if a.command == "pull":
            retrieve(hub, a.work / a.name / "downloads-release")
        else:
            print(hub.repo, hub.prefix, hub.rev)
            for sid, group in hub.state["groups"].items():
                print(
                    f"ID {sid} · {len(group)} checkpoint · {sum(x['count'] for x in group.values())} đoạn trước lọc toàn cục"
                )
            print("Bản xuất gần nhất", hub.state["speakers"].get("latest", "chưa có"))
        return 0
    from sources import CATALOG

    if a.command in ("doctor", "pilot") or (
        a.command == "run" and not (a.rebuild or a.reviewed_only)
    ):
        from huggingface_hub import HfApi

        api = HfApi(
            endpoint="https://huggingface.co", token=os.getenv("HF_TOKEN") or False
        )
        for name in (
            "vinai/PhoWhisper-large",
            "nguyenvulebinh/wav2vec2-base-vietnamese-250h",
        ):
            try:
                api.hf_hub_download(
                    repo_id=name, filename="config.json", etag_timeout=30
                )
                print("Đã đọc cấu hình", name)
            except Exception as exc:
                raise RuntimeError(
                    f"Không đọc được {name} ({type(exc).__name__}). Kiểm tra mạng, HF_TOKEN và quyền tải tại https://huggingface.co/{name}"
                ) from None
    if a.command in ("plan", "doctor"):
        s = Source(a)
        total = 0
        for sid, x in CATALOG.items():
            m = s.record.get(str(sid), {})
            if x["backup"]:
                continue
            total += m.get("bytes", 0)
            print(
                f"{sid:02} · {x['style']:15} · {x['name']:22} · {60 * m.get('train_hours', 0):6.2f} phút train trước lọc"
            )
        print(
            f"Gói nguồn cần đọc tối đa {total / 1e9:.2f} GB. Các nguồn bổ sung tính riêng."
        )
        return 0
    if a.online_ids:
        check(set(a.online_ids) <= set(CATALOG), "ID online không có trong sources.csv")
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    if a.device == "cuda":
        check(
            torch.cuda.is_available(),
            "Chưa thấy CUDA. Kiểm tra nvidia-smi, driver hoặc dùng --device cpu để thử.",
        )
        prop = torch.cuda.get_device_properties(0)
        print(
            f"{prop.name} · {prop.total_memory / 2**30:.1f} GiB · torch {torch.__version__}"
        )
        torch.zeros(2, device="cuda").sum().item()
    from flow import Job

    root = a.work / a.name
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Phiên này đang có tiến trình chạy.")
        report = Job(a, connect(a) if a.push else None).run()
    return 3 if a.require_complete and not report["complete"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Đã dừng. Chạy lại cùng lệnh để tiếp tục.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        msg = str(e)
        if os.getenv("HF_TOKEN"):
            msg = msg.replace(os.environ["HF_TOKEN"], "[ẩn]")
        msg = re.sub(r"hf_[\w-]{10,}", "[ẩn]", msg)
        msg = re.sub(r"(https?://[^\s?]+)\?[^\s]*", r"\1", msg)
        print(f"LỖI {type(e).__name__} · {msg}", file=sys.stderr)
        sys.exit(1)

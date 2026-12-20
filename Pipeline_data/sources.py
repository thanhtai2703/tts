"""Nguồn bổ sung cho 6 phong cách. Chỉ gọi sau khi đã xác nhận quyền cho nguồn chọn.

ID 7–26 kế thừa MatchaVN/config/sources.csv. 31–36, 41–46 là ứng viên dự phòng
độc lập. Không xem tên kênh, tiêu đề hoặc tài khoản công khai là chứng cứ
về quyền huấn luyện hay nhận dạng người nói. Luôn kiểm giọng ở bước sau.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit

import requests

_WATCH = "https://www.youtube.com/watch?v="
_CHANNEL = "https://www.youtube.com/channel/"
_MAX_MEDIA = 768 * 1024**2
_AUDIO_SUFFIXES = {".mp3", ".m4a", ".webm", ".mp4", ".opus", ".ogg"}


def _show(name, show, apple, rss, reason, backup=False):
    return {
        "name": name,
        "style": "podcast",
        "backup": backup,
        "show": show,
        "apple": int(apple.split("/id")[-1]),
        "url": apple,
        "rss": rss,
        "reason": reason,
    }


def _video(
    name,
    style,
    reference,
    reason,
    *,
    backup=False,
    query=None,
    topics=(),
    title_name=False,
):
    return {
        "name": name,
        "style": style,
        "backup": backup,
        "reason": reason,
        "url": (_WATCH if len(reference) == 11 else _CHANNEL) + reference,
        "channel": reference if len(reference) == 24 else None,
        "query": query,
        "topics": topics,
        "title_name": title_name,
    }


CATALOG = {
    7: _show(
        "Chi Nguyễn",
        "The Present Writer",
        "https://podcasts.apple.com/vn/podcast/the-present-writer/id1529306349",
        "https://anchor.fm/s/326d676c/podcast/rss",
        "Độc thoại về công việc và cuộc sống.",
    ),
    8: _show(
        "Hieu Nguyen",
        "HIEU.TV",
        "https://podcasts.apple.com/vn/podcast/hieu-tv/id1554576578",
        "https://anchor.fm/s/4cfb55bc/podcast/rss",
        "Độc thoại về tài chính cá nhân và trải nghiệm.",
    ),
    13: _video(
        "Phi Tùng",
        "xianxia",
        "UCpF-_fuAq5j7xvULe0kHpwg",
        "Bộ Tiên Nghịch do Phi Tùng đọc.",
        query="Phi Tùng Tiên Nghịch audio",
        topics=("Tiên Nghịch", "tiên hiệp"),
    ),
    14: _video(
        "Tuấn Anh",
        "xianxia",
        "xg-8GQ7ML4w",
        "Hậu Tinh Thần Biến có ghi tên người đọc.",
        query="MC Tuấn Anh Hậu Tinh Thần Biến",
        topics=("Hậu Tinh Thần Biến",),
        title_name=True,
    ),
    15: _video(
        "Nguyễn Huy",
        "horror",
        "UClZp4zxzAYD2cstZPK2jjvA",
        "Đất Đồng Radio kể truyện ma nhiều kỳ.",
    ),
    16: _video(
        "Đình Soạn",
        "horror",
        "UCreRFNywHGrkRvixVkc_gUQ",
        "Kênh chuyên truyện ma của MC Đình Soạn.",
    ),
    17: _video(
        "Thanh Mai",
        "social_fiction",
        "UCy5jdvLVxU-fmzslJXtOy0Q",
        "MC Thanh Mai đọc truyện đời sống.",
    ),
    18: _video(
        "Tâm An",
        "social_fiction",
        "UCe7XGWTbjrVDl9Z4lhMop_g",
        "Truyện về hôn nhân và gia đình.",
    ),
    19: _video(
        "Minh Niệm",
        "meditation",
        "duI72bHMUq4",
        "Thiền buông thư có hướng dẫn.",
        query="Thầy Minh Niệm hướng dẫn thiền buông thư",
        topics=("buông thư", "thiền dẫn", "hướng dẫn thiền", "thiền tập", "thiền ngồi"),
        title_name=True,
    ),
    20: _video(
        "Sư cô Chân Không",
        "meditation",
        "Qf_ndONuOy8",
        "Thiền buông thư, loại nhạc và pháp thoại.",
        query="Sư cô Chân Không thiền buông thư",
        topics=("buông thư", "thiền dẫn", "hướng dẫn thiền"),
        title_name=True,
    ),
    25: _video(
        "Vành Khuyên Lê",
        "cooking",
        "UCQngdXqSkWqfysK0A-00KUA",
        "Thuyết minh từng bước làm món ăn.",
    ),
    26: _video(
        "Cô Ba Bình Dương",
        "cooking",
        "UC-c0PPbJKW-KUliEZPosVvg",
        "Hướng dẫn nấu món Việt.",
    ),
    31: _show(
        "Giang Ơi",
        "Giang ơi Radio",
        "https://podcasts.apple.com/vn/podcast/giang-%C6%A1i-radio/id1547160191",
        "https://feeds.soundcloud.com/users/soundcloud:users:341012174/sounds.rss",
        "Độc thoại về trải nghiệm làm người lớn.",
        True,
    ),
    32: _video(
        "Trần Vân",
        "xianxia",
        "UCfr3Lv4s5iPV-G7rDA_k9OQ",
        "Tiên Đạo Cô Độc Hành trên kênh Trần Vân Vlog. Loại tập ghi Hoàng Vinh.",
        backup=True,
        query="Trần Vân audio tiên hiệp",
        topics=("Tiên Đạo Cô Độc Hành", "Võ Luyện Điên Phong", "tiên hiệp"),
        title_name=True,
    ),
    33: _video(
        "Duy Ly",
        "horror",
        "UCayuVmGLC_wdsYz0XBs4vVw",
        "Tác giả tự kể các truyện kinh dị.",
        backup=True,
    ),
    34: _video(
        "Kim Thanh",
        "social_fiction",
        "UCZ8NQxzRdl4qV8zXKjjL8Wg",
        "Kênh MC Kim Thanh Official kể chuyện xã hội và đời sống.",
        backup=True,
    ),
    35: _video(
        "Thành Nam",
        "meditation",
        "UCSXiFV8UA7C-oMc9VUlDLiw",
        "Thiền dẫn tiếng Việt. Loại nền nhạc kéo dài.",
        backup=True,
        topics=("thiền", "thư giãn", "buông thư"),
    ),
    36: _video(
        "Tú Lê Miền Tây",
        "cooking",
        "UCSIXbWF9wBVYwqPWS6ZL9Lw",
        "Kênh dạy nấu ăn gia đình.",
        backup=True,
    ),
    41: _show(
        "Tun Cảm Ơn",
        "Đắp Chăn Nằm Nghe Tun Kể",
        "https://podcasts.apple.com/vn/podcast/%C4%91%E1%BA%AFp-ch%C4%83n-n%E1%BA%B1m-nghe-tun-k%E1%BB%83/id1613101635",
        "https://anchor.fm/s/7de8f0d0/podcast/rss",
        "Tâm sự về trải nghiệm bản thân.",
        True,
    ),
    42: _video(
        "Tiến Phong",
        "xianxia",
        "UCExbcm700vY3GG4_DDNVFxw",
        "MC Tiến Phong đọc truyện tiên hiệp.",
        backup=True,
        query="MC Tiến Phong tiên hiệp",
        topics=("tiên hiệp", "Nhất Niệm Vĩnh Hằng", "Kiếm Lai"),
    ),
    43: _video(
        "Quàng A Tũn",
        "horror",
        "UChb2ZrCfZjT-176dzOrnV6A",
        "Kể truyện ma đêm khuya. Chỉ lấy chủ đề kinh dị.",
        backup=True,
        topics=("truyện ma", "ma làng", "kinh dị", "linh dị"),
    ),
    44: _video(
        "Thanh Huyền",
        "social_fiction",
        "tcmcOs9AqE8",
        "Radio Tâm Sự Thầm Kín. Chọn truyện có ghi tên MC.",
        backup=True,
        query="MC Thanh Huyền kể truyện Radio Tâm Sự Thầm Kín",
        topics=("truyện", "tâm sự thầm kín"),
        title_name=True,
    ),
    45: _video(
        "Giác Minh",
        "meditation",
        "UC9X71wVYk6NRJ03OnK6ec3w",
        "Thiền có lời dẫn, chỉ chọn bài thiền.",
        backup=True,
        query="Thầy Giác Minh bài thiền",
        topics=("bài thiền", "thiền dẫn", "thiền ngủ", "thiền buông thư"),
    ),
    46: _video(
        "Cô Minh",
        "cooking",
        "UCZJ-ECeBXs8p8wVEr5yLfPw",
        "Bếp Cô Minh hướng dẫn làm bánh và món truyền thống.",
        backup=True,
    ),
}


def _norm(s):
    s = unicodedata.normalize("NFD", str(s).casefold()).replace("đ", "d")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", s))


def _contains(s, text):
    return f" {_norm(text)} " in f" {_norm(s)} "


def _title(s):
    if not s or re.search(r"https?://|hf_[a-zA-Z0-9]{10,}", s):
        return ""
    s = "".join(c if c.isprintable() else " " for c in s)
    if any(
        _contains(s, term)
        for term in (
            "phỏng vấn",
            "khách mời",
            "giao lưu",
            "trò chuyện cùng",
            "feat",
            "ft",
            "livestream",
            "trailer",
            "teaser",
            "shorts",
            "hậu trường",
            "podcast cùng",
            "song ca",
            "nhạc thiền",
            "thiền ca",
            "pháp thoại",
            "giọng AI",
        )
    ):
        return ""
    return " ".join(s.split())[:240]


def _key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


# Chỉ chấp nhận HTTPS tới máy chủ của dịch vụ podcast đã chọn và CDN của họ.
_HOSTS = (
    "itunes.apple.com",
    "anchor.fm",
    "spotify.com",
    "spotifycdn.com",
    "scdn.co",
    "megaphone.fm",
    "cloudfront.net",
    "soundcloud.com",
    "sndcdn.com",
    "simplecastaudio.com",
    "pdst.fm",
    "podtrac.com",
    "podcastcdn.com",
    "podscribe.com",
    "podsights.com",
    "chtbl.com",
    "traffic.libsyn.com",
)


def _allowed(url):
    u = urlsplit(url)
    return (
        u.scheme == "https"
        and u.port in (None, 443)
        and not u.username
        and not u.password
        and u.hostname
        and any(u.hostname == d or u.hostname.endswith("." + d) for d in _HOSTS)
    )


def _get(url, out=None):
    """Không đọc .netrc, không chuyển cookie, không đưa URL tạm thời vào nhật ký."""
    cap = _MAX_MEDIA if out else 12 * 1024**2
    with requests.Session() as sess:
        sess.trust_env = False
        sess.verify = os.environ.get("REQUESTS_CA_BUNDLE") or True
        for _ in range(7):
            if not _allowed(url):
                raise ValueError("Máy chủ podcast ngoài danh sách cho phép.")
            sess.cookies.clear()
            with sess.get(
                url,
                timeout=(10, 30),
                stream=True,
                allow_redirects=False,
                proxies=requests.utils.get_environ_proxies(url),
            ) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError("Podcast không trả đủ dữ liệu.")
                data = bytearray()
                n = 0
                for block in response.iter_content(256 * 1024):
                    n += len(block)
                    if n > cap:
                        raise ValueError("Nguồn podcast vượt giới hạn dung lượng.")
                    if out:
                        out.write(block)
                    else:
                        data.extend(block)
                return bytes(data)
    raise ValueError("Podcast chuyển hướng quá nhiều lần.")


def _read(url, dest=None):
    for attempt in range(2):
        try:
            if dest is None:
                return _get(url)
            with dest.open("wb") as f:
                return _get(url, f)
        except requests.RequestException:
            if attempt:
                raise RuntimeError(
                    "Không kết nối được nguồn podcast sau 2 lần thử."
                ) from None


def _feed(meta):
    from defusedxml import ElementTree

    url = meta["rss"]
    try:
        lookup = json.loads(
            _read(f"https://itunes.apple.com/lookup?id={meta['apple']}&country=vn")
        )
        found = next(
            (r for r in lookup["results"] if r.get("collectionId") == meta["apple"]),
            None,
        )
    except (RuntimeError, ValueError, KeyError):
        found = None
    if found:
        if _norm(found.get("collectionName")) != _norm(meta["show"]):
            raise ValueError("Tên chương trình Apple Podcasts không khớp.")
        url = found.get("feedUrl") or url
    channel = ElementTree.fromstring(_read(url)).find("channel")
    if channel is None or _norm(channel.findtext("title")) != _norm(meta["show"]):
        raise ValueError("Tên chương trình trong RSS không khớp.")
    for entry in channel.findall("item"):
        title = _title(entry.findtext("title"))
        audio = entry.find("enclosure")
        if (
            not title
            or audio is None
            or not audio.get("type", "audio/").startswith("audio/")
        ):
            continue
        media = audio.get("url", "")
        if not _allowed(media):
            continue
        guid = entry.findtext("guid") or media.split("?")[0]
        yield _key(f"rss:{meta['apple']}:{guid}"), title, media


def _env():
    keep = (
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
        "https_proxy",
        "http_proxy",
        "no_proxy",
    )
    return {k: os.environ[k] for k in keep if k in os.environ}


def _yt(*args, timeout=100):
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--ignore-config",
        "--no-plugin-dirs",
        "--no-warnings",
        "--no-progress",
        "--compat-options",
        "no-certifi",
        "--socket-timeout",
        "18",
        "--retries",
        "2",
        "--fragment-retries",
        "2",
        "--extractor-retries",
        "1",
        "--extractor-args",
        "youtube:lang=vi",
        *args,
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            timeout=timeout,
            capture_output=True,
            env=_env(),
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("yt-dlp quá thời gian.") from None
    if proc.returncode:
        status = "HTTP 403" if b"403" in proc.stderr else "lỗi tải"
        raise RuntimeError(
            f"yt-dlp {status}. Kiểm tra bản yt-dlp, Deno và nguồn được phép. Có thể dùng tệp cục bộ."
        )
    return proc.stdout.decode("utf8")


def _videos(meta, limit):
    cap = min(120, max(25, limit * 4))
    pages = []
    if meta["channel"]:
        pages.append(meta["url"] + "/videos")
    if meta["query"]:
        pages.append(f"ytsearch{cap}:" + meta["query"])
    for page in pages:
        raw = _yt(
            "--flat-playlist", "--dump-json", "--playlist-end", str(cap), "--", page
        )
        for line in raw.splitlines():
            x = json.loads(line)
            ident = x.get("id") or ""
            title = _title(x.get("title"))
            if not title or not re.fullmatch(r"[A-Za-z0-9_-]{11}", ident):
                continue
            if x.get("live_status") in ("is_live", "is_upcoming", "post_live") or x.get(
                "availability"
            ) not in ("public", None):
                continue
            max_seconds = 21600 if meta["style"] == "social_fiction" else 14400
            if not 150 <= float(x.get("duration") or 0) <= max_seconds:
                continue
            channel = x.get("channel_id") or x.get("playlist_channel_id")
            if meta["channel"] and channel != meta["channel"]:
                continue
            if meta["name"] == "Trần Vân" and _contains(title, "Hoàng Vinh"):
                continue
            if meta["title_name"] and not _contains(title, meta["name"]):
                continue
            if meta["topics"] and not any(_contains(title, t) for t in meta["topics"]):
                continue
            yield _key("yt:" + ident), title, _WATCH + ident


def candidates(sid: int, limit: int):
    """Chỉ trả thông tin công khai, không lưu URL tạm có chữ ký."""
    meta = CATALOG[sid]
    if limit <= 0:
        return
    seen = set()
    podcast = "apple" in meta
    for key, title, url in _feed(meta) if podcast else _videos(meta, limit):
        if key in seen:
            continue
        seen.add(key)
        yield {
            "key": key,
            "title": title,
            "url": meta["url"] if podcast else url,
            "sid": sid,
        }
        if len(seen) >= limit:
            return


def _valid(path):
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= _MAX_MEDIA
    ):
        return False
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(path.resolve()),
    ]
    result = subprocess.run(
        cmd, check=False, timeout=25, capture_output=True, env=_env()
    )
    return result.returncode == 0 and result.stdout.strip() == b"audio"


def fetch(item: dict, dest: Path) -> Path:
    """Tải và kiểm một tập. Chỉ chuyển tệp hoàn chỉnh vào bộ nhớ đệm."""
    meta = CATALOG[item["sid"]]
    key = item["key"]
    if not re.fullmatch("[0-9a-f]{24}", key):
        raise ValueError("Mã nguồn không hợp lệ.")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for ext in sorted(_AUDIO_SUFFIXES):
        p = dest / (key + ext)
        if _valid(p):
            return p
    with TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        if "apple" in meta:
            media = next((url for k, _, url in _feed(meta) if key == k), None)
            if not media:
                raise ValueError("Tập không còn trong RSS.")
            p = root / "audio.mp3"
            _read(media, p)
        else:
            url = item["url"]
            if not re.fullmatch(
                re.escape(_WATCH) + r"[a-zA-Z0-9_-]{11}", url
            ) or key != _key("yt:" + url[-11:]):
                raise ValueError("Video không hợp lệ.")
            _yt(
                "--no-playlist",
                "--abort-on-unavailable-fragments",
                "--max-filesize",
                str(_MAX_MEDIA),
                "-f",
                "bestaudio[language^=vi]/bestaudio[language^=?vi]/best[language^=?vi]",
                "-P",
                str(root.resolve()),
                "-o",
                "audio.%(ext)s",
                "--",
                url,
                timeout=1200,
            )
            files = [p for p in root.glob("audio.*") if p.suffix in _AUDIO_SUFFIXES]
            if len(files) != 1:
                raise ValueError("Thiếu tệp audio sau khi tải.")
            p = files[0]
        if not _valid(p):
            raise ValueError("Không có âm thanh đọc được.")
        return p.replace(dest / (key + p.suffix))

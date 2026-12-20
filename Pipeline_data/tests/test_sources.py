"""Xác minh danh mục, chống lẫn nguồn và kiểm tra bộ nhớ đệm, không dùng mạng."""

import json
import os
import shutil
import unittest
import wave
from collections import Counter
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import requests
import sources


def _rss(name="The Present Writer", signature="secret"):
    items = "".join(
        f'<item><title>{title}</title><guid>{uid}</guid><enclosure type="audio/mpeg" '
        f'url="https://anchor.fm/s/{uid}/ep.mp3?signature={signature}"/></item>'
        for uid, title in (
            ("g01", "Độc thoại"),
            ("g01", "Bản trùng"),
            ("g02", "Khách mời anh A"),
            ("g03", "Tập mới"),
        )
    )
    return f"<rss><channel><title>{name}</title>{items}</channel></rss>".encode()


def _record(title, **fields):
    return json.dumps({"title": title, "id": "5xqaE11jiSA", "duration": 3650, **fields})


class TestSources(unittest.TestCase):
    def test_catalog(self):
        cat = sources.CATALOG
        self.assertEqual(len({v["name"] for v in cat.values()}), 24)
        for backup in (True, False):
            counts = Counter(v["style"] for v in cat.values() if v["backup"] == backup)
            self.assertEqual(len(counts), 6)
            self.assertEqual(set(counts.values()), {2})
        for sid, meta in cat.items():
            self.assertEqual(meta["backup"], sid >= 31)
            self.assertTrue(meta["reason"])
            self.assertTrue(meta["url"].startswith("https://"))
            self.assertEqual(list(sources.candidates(sid, 0)), [])

    def test_show_mismatch_rejected(self):
        with (
            patch(
                "sources._read",
                side_effect=[b'{"results":[]}', _rss(name="Wrong Show")],
            ),
            self.assertRaisesRegex(ValueError, "RSS"),
        ):
            list(sources.candidates(7, 4))
        lookup = {"results": [{"collectionId": 1529306349, "collectionName": "Other"}]}
        with (
            patch("sources._read", return_value=json.dumps(lookup)),
            self.assertRaisesRegex(ValueError, "Apple"),
        ):
            list(sources.candidates(7, 4))

    def test_podcast_no_signed_urls(self):
        with patch(
            "sources._read",
            side_effect=[
                b'{"results":[]}',
                _rss(),
                b'{"results":[]}',
                _rss(signature="renewed"),
            ],
        ):
            a = list(sources.candidates(7, 20))
            b = list(sources.candidates(7, 1))
        self.assertEqual([i["title"] for i in a], ["Độc thoại", "Tập mới"])
        self.assertEqual(b, a[:1])
        self.assertRegex(a[0]["key"], "^[a-f0-9]{24}$")
        self.assertNotIn("secret", json.dumps(a))
        self.assertNotIn("signature", json.dumps(a))
        self.assertFalse(sources._allowed("https://anchor.fm.example.com/file.mp3"))
        self.assertFalse(sources._allowed("http://anchor.fm/a.mp3"))
        self.assertFalse(sources._allowed("https://user@anchor.fm/a.mp3"))

    def test_youtube_topic_and_speaker(self):
        title = "THIỀN BUÔNG THƯ | Sư Cô Chân Không"
        rows = [
            _record(s)
            for s in (
                "Thiền buông thư",
                "Sư Cô Chân Không hát",
                title + "x",
                title,
                title,
            )
        ]
        with patch("sources._yt", return_value="\n".join(rows)):
            result = list(sources.candidates(20, 8))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["title"], title)

    def test_channel_and_availability(self):
        channel = sources.CATALOG[17]["channel"]
        good = _record("Truyện dài", playlist_channel_id=channel, duration=18000)
        rows = [
            _record("Truyện", channel_id="wrong"),
            _record("Truyện", channel_id=channel, duration=10),
            _record("Truyện", channel_id=channel, live_status="is_live"),
            _record("Truyện", channel_id=channel, availability="private"),
            good,
            good,
        ]
        with patch("sources._yt", return_value="\n".join(rows)):
            self.assertEqual(
                [i["title"] for i in sources.candidates(17, 10)], ["Truyện dài"]
            )

    def test_subprocess_no_token_or_cookies(self):
        with (
            patch.dict(
                os.environ, {"HF_TOKEN": "sensitive", "OTHER_SECRET": "sensitive"}
            ),
            patch(
                "sources.subprocess.run",
                return_value=CompletedProcess([], 1, b"", b"403 sensitive"),
            ) as run,self.assertRaisesRegex(RuntimeError, "403") as error
        ):
            sources._yt("--", "abc")
        self.assertNotIn("sensitive", str(error.exception))
        self.assertNotIn("sensitive", run.call_args.kwargs["env"].values())
        self.assertIn("--ignore-config", run.call_args.args[0])
        self.assertNotIn("--cookies", run.call_args.args[0])

    def test_errors_clean_up_temporary_download(self):
        key = sources._key("yt:5xqaE11jiSA")
        item = {"sid": 13, "key": key, "url": sources._WATCH + "5xqaE11jiSA"}
        with TemporaryDirectory() as tmp:
            with (
                patch("sources._yt", side_effect=RuntimeError("HTTP 403")),
                self.assertRaises(RuntimeError),
            ):
                sources.fetch(item, Path(tmp))
            with self.assertRaises(ValueError):
                sources.fetch({**item, "key": "../../bad"}, Path(tmp))
            with self.assertRaises(ValueError):
                sources.fetch({**item, "url": "https://other.host/"}, Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_retries_limited(self):
        with (
            patch("sources._get", side_effect=requests.Timeout("private")) as get,
            self.assertRaises(RuntimeError) as e,
        ):
            sources._read("https://anchor.fm/a")
        self.assertEqual(get.call_count, 2)
        self.assertNotIn("private", str(e.exception))

    @unittest.skipUnless(shutil.which("ffprobe"), "Cần ffprobe")
    def test_fetch_audio_and_reuse_cache(self):
        def synthetic(_url, path):
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(b"\0" * 32000)

        entry = {"sid": 7, "key": "0" * 24}
        with (
            TemporaryDirectory() as d,
            patch("sources._feed", return_value=[(entry["key"], "A", "ignored")]),
            patch("sources._read", side_effect=synthetic) as read,
        ):
            one = sources.fetch(entry, Path(d))
            two = sources.fetch(entry, Path(d))
            self.assertEqual(one, two)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(list(Path(d).iterdir()), [one])

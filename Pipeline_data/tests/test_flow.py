"""Regression tests for hard duration, replacement, manual review and remote restart."""

from pathlib import Path
from types import SimpleNamespace
import tempfile, unittest, io, tarfile
from core import extract, key, save, load, sha, SR
from hub import Hub
from storage import Cache, retrieve, publish, connect
from select12 import eligible, enough, clean, MIN_FRAMES
from sources import CATALOG
from main import parse


def quota(sid, train=MIN_FRAMES, val=5):
    return [
        dict(speaker_id=sid, split=split, frames=sz, score=0.9, mode="anchor")
        for split, sz in [("train", train)] + [("val", 5 * SR)] * val
    ]


class TestDecisions(unittest.TestCase):
    def test_cutoff_exact(self):
        self.assertFalse(enough(quota(7, train=MIN_FRAMES - 1)))
        self.assertFalse(enough(quota(7, val=4)))
        self.assertTrue(enough(quota(7)))

    def test_no_fake_pairs(self):
        selected, pairs, stats = eligible(
            quota(7) + quota(8, train=1) + quota(32), [7, 8, 32]
        )
        self.assertEqual(selected, [])
        self.assertEqual(pairs["podcast"]["missing"], 1)
        self.assertEqual(pairs["xianxia"]["missing"], 1)

    def test_replace_both_same_style(self):
        rows = sum((quota(k) for k in CATALOG if k not in [7, 8]), [])
        selected, pairs, _ = eligible(rows, CATALOG)
        self.assertEqual(len(selected), 12)
        self.assertEqual(set(pairs["podcast"]["selected"]), {31, 41})
        self.assertEqual(set(pairs["xianxia"]["selected"]), {13, 14})

    def test_drop_review_and_correct(self):
        r = dict(
            id="aaa",
            split="train",
            reviewed=False,
            text="chữ sai",
            speaker_id=7,
            cer=0.0,
            similarity=0.8,
            source_sha="test",
            audio_sha="wave",
            score=0.6,
            frames=SR * 10,
        )
        self.assertEqual(clean([r], {}, True)[1]["aaa"], "unreviewed")
        self.assertEqual(clean([r], {"aaa": {"action": "drop"}}, False)[0], [])
        self.assertEqual(
            clean([r], {"aaa": {"action": "keep", "text": "chữ đúng"}}, True)[0][0][
                "text"
            ],
            "chữ đúng",
        )
        with self.assertRaises(ValueError):
            clean([r], {"aaa": {"action": "keep", "text": "lỗi|nè"}}, False)

    def test_args(self):
        with self.assertRaises(ValueError):
            parse(["run", "--goal", "59"])
        with self.assertRaises(ValueError):
            parse(["pilot", "--push"])
        with self.assertRaises(ValueError):
            connect(parse(["run", "--dest", "thanhtai111/MatchaTTS-Vietnamese"]))

    def test_bad_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with tarfile.open(tmp / "t.tar", "w") as t:
                t.addfile(tarfile.TarInfo("../attack"), io.BytesIO())
            with self.assertRaises(ValueError):
                extract(tmp / "t.tar", tmp / "out", r".+")
            self.assertFalse((tmp / "attack").exists())


class FakeApi:
    """Local git-style commits, exact revision, no credentials or internet."""

    def __init__(self, path):
        self.root = path
        self.i = 1
        self.private = True

    def repo_info(self, **kwargs):
        return SimpleNamespace(
            private=self.private,
            sha=str(self.i),
            siblings=[
                SimpleNamespace(
                    rfilename=p.relative_to(self.root).as_posix(),
                    size=p.stat().st_size,
                    lfs=None,
                )
                for p in self.root.rglob("*")
                if p.is_file()
            ],
        )

    def hf_hub_download(self, filename, revision, **kwargs):
        assert revision == str(self.i)
        return str(self.root / filename)

    def create_commit(self, operations, parent_commit, **kwargs):
        assert parent_commit == str(self.i)
        for op in operations:
            p = self.root / op.path_in_repo
            p.parent.mkdir(parents=True, exist_ok=True)
            with op.as_file() as f:
                p.write_bytes(f.read())
        self.i += 1


class TestResume(unittest.TestCase):
    def test_two_hosts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            api = FakeApi(root / "remote")
            one = Hub("owner/private", "v1", api=api)
            uid = key(13)
            sig = key("config")

            def worker(stage):
                rel = f"wavs/13/{uid}.wav"
                p = stage / rel
                p.parent.mkdir(parents=True)
                p.write_bytes(b"example")
                r = dict(
                    id=uid,
                    wav_path=rel,
                    text="chữ",
                    speaker_id=13,
                    style="xianxia",
                    split="train",
                    output_sha=sha(p),
                    source_sha="a" * 64,
                    audio_sha="b" * 64,
                    duration=5.0,
                )
                return {"seq": 0, "tag": "base", "kind": "original"}, ([r], [], {})

            Cache(root / "first", one, 13, "xianxia", sig).read(uid, worker)
            second = Hub("owner/private", "v1", api=api)
            cache = Cache(root / "second", second, 13, "xianxia", sig)
            self.assertEqual(cache.known(), [uid])
            rec = cache.read(uid)
            self.assertEqual(Path(rec["rows"][0]["wav"]).read_bytes(), b"example")
            self.assertEqual(api.i, 2)
            report = dict(complete=False, selected=[], source_revision="local")
            save(root / "release/summary.json", report)
            publish(second, root / "release", report)
            retrieve(Hub("owner/private", "v1", api=api), root / "third")
            self.assertEqual(
                load(next((root / "third").glob("*/summary.json"))), report
            )
            with self.assertRaises(RuntimeError):
                one.put("a.tar", b"new", "groups", 7, "obj", {}, "race")
            tar = next((root / "remote").rglob(uid + ".tar"))
            with tar.open("r+b") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                Cache(root / "fourth", second, 13, "xianxia", sig).read(uid)
            api.private = False
            with self.assertRaises(ValueError):
                Hub("owner/public", "v1", api=api)

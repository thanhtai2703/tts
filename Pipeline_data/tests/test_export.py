"""Small self-contained dataset, including a validation split."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from export import export_dataset


def fixture(folder):
    rows = []
    summary = []
    for sid in (13, 7):
        style = "podcast" if sid == 7 else "xianxia"
        summary.append(dict(speaker_id=sid, speaker="Ví dụ " + str(sid), style=style))
        for i in range(4 if sid == 7 else 3):
            uid = f"{10 * sid + i:024x}"
            p = folder / (uid + ".wav")
            sf.write(
                p,
                np.sin(np.arange(22050) * (sid + i) / 900) * 0.5,
                22050,
                subtype="PCM_16",
            )
            rows.append(
                dict(
                    id=uid,
                    speaker_id=sid,
                    text="Tiếng Việt ví dụ " + str(i),
                    style=style,
                    reviewed=False,
                    split="val" if i == 0 else "train",
                    mode="dominant",
                    duration=1.0,
                    cer=0.01,
                    ser=0.03,
                    similarity=0.74,
                    mos_sig=3.1,
                    mos_bak=3.2,
                    mos_ovr=3.3 + i / 10,
                    output_sha=hashlib.sha256(p.read_bytes()).hexdigest(),
                    wav=str(p),
                    wav_path=f"wavs/{sid}/{uid}.wav",
                    source_sha=str(i),
                    audio_sha=uid,
                    asr_model=str(folder / "weights"),
                    source_url="https://example.org/private",
                    snr_db=20.0,
                )
            )
    return rows, summary


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.rows, self.summary = fixture(self.path)
        self.out = self.path / "clean"
        self.out.mkdir()

    def test_basic(self):
        export_dataset(self.out, self.rows, self.summary, False)
        self.assertFalse((self.out / "parquet").exists())
        self.assertTrue((self.out / "listen.html").exists())
        self.assertEqual(
            json.loads((self.out / "speaker_map.json").read_text()), {"7": 0, "13": 1}
        )
        self.assertEqual(
            json.loads((self.out / "style_map.json").read_text()),
            {"podcast": 0, "xianxia": 1},
        )
        self.assertNotIn(str(self.path), (self.out / "provenance.jsonl").read_text())
        self.assertNotIn(
            "https://example.org", (self.out / "provenance.jsonl").read_text()
        )
        with (self.out / "metadata.csv").open() as f:
            records = list(csv.DictReader(f, delimiter="|"))
        self.assertEqual(len(records), 7)
        self.assertEqual(
            [r["speaker_id"] for r in records if r["balanced"] == "True"],
            ["7", "7", "13", "13"],
        )
        self.assertNotIn(
            self.rows[4]["id"], (self.out / "train_balanced.txt").read_text()
        )
        for name, count in [("train", 5), ("train_balanced", 4), ("val", 2)]:
            txt = (self.out / (name + ".txt")).read_text().splitlines()
            txtstyle = (self.out / (name + "_style.txt")).read_text().splitlines()
            self.assertEqual((len(txt), len(txtstyle)), (count, count))
            for a, b in zip(txt, txtstyle):
                path, text, sid = a.split("|")
                idx = "0" if sid == "7" else "1"
                self.assertTrue((self.out / path).is_file())
                self.assertEqual(b, f"{path}|{text}|{idx}|{idx}")
        with self.assertRaises(ValueError):
            export_dataset(self.out, self.rows, self.summary, False)

    def test_rejects_invalid(self):
        for field, value in [
            ("wav_path", "../oops.wav"),
            ("text", "A|B"),
            ("output_sha", "bad"),
        ]:
            rows = self.rows.copy()
            rows[-1] = dict(rows[-1], **{field: value})
            with self.assertRaises(ValueError):
                export_dataset(self.out, rows, self.summary, False)
            self.assertFalse(list(self.out.iterdir()))
        with self.assertRaises(ValueError):
            export_dataset(self.out, [], [], False)

    def test_shards(self):
        import pyarrow.parquet as pq

        with patch("export.SHARD_LIMIT", 50000):
            export_dataset(self.out, self.rows, self.summary, True)
        folder = self.out / "parquet"
        self.assertEqual(len(list(folder.glob("train-*"))), 5)
        self.assertEqual(len(list(folder.glob("validation-*"))), 2)
        for file in folder.glob("*.parquet"):
            tbl = pq.read_table(file)
            features = json.loads(tbl.schema.metadata[b"huggingface"])["info"][
                "features"
            ]
            self.assertEqual(
                features["audio"], {"_type": "Audio", "sampling_rate": 22050}
            )
            row = tbl.to_pylist()[0]
            self.assertEqual(
                row["audio"]["bytes"], (self.out / row["wav_path"]).read_bytes()
            )

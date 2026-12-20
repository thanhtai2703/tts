"""ASR theo lô, lưu kết quả theo hash âm thanh và cấu hình mô hình."""

import sqlite3
from pathlib import Path

from ._asr import LoThichNghi, doc_16k, giai_phong_vram, tao_asr
from .common import key


def infer(rows, model, batch, refresh=False, checkpoint=None):
    cache = Path("work/asr.sqlite3")
    cache.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache)
    db.execute(
        "create table if not exists transcripts (hash text primary key, text_value text not null)"
    )
    whisper = "whisper" in model.lower()
    batch = batch if whisper else 1
    keys = {key("vi-transcribe-v1", r["audio_sha"], model): r["wav"] for r in rows}
    values = {}
    try:
        if not refresh:
            if checkpoint is not None:
                with db:
                    db.executemany(
                        "insert or ignore into transcripts values (?,?)",
                        [(k, checkpoint.values[k]) for k in keys if k in checkpoint.values],
                    )
            for k in keys:
                hit = db.execute("select text_value from transcripts where hash=?", (k,)).fetchone()
                if hit:
                    values[k] = hit[0]
        if checkpoint is not None:
            checkpoint.record(values)
        todo = [k for k in keys if k not in values]
        print(f"{model}: {len(todo)} đoạn mới, {len(values)} đoạn trong cache", flush=True)
        if todo:
            pipe = tao_asr(model)
            kwargs = (
                {"generate_kwargs": {"language": "vi", "task": "transcribe", "max_new_tokens": 180}}
                if whisper
                else {}
            )
            call = LoThichNghi(pipe, batch, **kwargs)
            for i in range(0, len(todo), batch):
                sub = todo[i : i + batch]
                result = call([doc_16k(keys[k]) for k in sub])
                if len(result) != len(sub):
                    raise RuntimeError("ASR trả về sai số lượng kết quả")
                with db:
                    for k, txt in zip(sub, result):
                        values[k] = (txt or "").strip()
                        db.execute(
                            "insert or replace into transcripts values (?,?)", (k, values[k])
                        )
                if checkpoint is not None:
                    checkpoint.record({k: values[k] for k in sub})
                if i % (20 * batch) == 0 or i + batch >= len(todo):
                    print(f"  ASR {min(i + batch, len(todo))}/{len(todo)}", flush=True)
            del call, pipe
            giai_phong_vram()
        return {r["id"]: values[key("vi-transcribe-v1", r["audio_sha"], model)] for r in rows}
    finally:
        db.close()
        if checkpoint is not None:
            checkpoint.record({}, force=True)

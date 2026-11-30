#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đánh giá khách quan các checkpoint đa giọng trên tập test cố định — số liệu cho báo cáo.
Cần GPU (ASR + ECAPA). Chạy trong môi trường ASR (~/asr, THUE_MAY.md mục 2), KHÔNG cần Matcha.

  python3 matcha_prep/danh_gia.py --listen ~/Matcha-TTS/listen_eval --data ~/Matcha-TTS/data/da_giong

Đầu vào: thư mục do tools_vi/synth_checkpoints.py sinh ra
  _goc/<id>.wav            audio thật (mốc trần)
  _vocoder/<id>.wav        mel thật -> HiFi-GAN (--copy-synth): mốc trần của vocoder
  <checkpoint>/<id>.wav    câu sinh bằng giọng của chính câu đó; <id>_spkNN.wav = cùng câu đọc bằng giọng NN
  index.tsv                RTF từng câu
và --data (bộ dựng bởi build_da_giong.py hoặc build_pho_nen.py): metadata.tsv (văn bản chuẩn hóa, giọng của từng id;
dòng không có ID bị bỏ), filelists/train.txt + wavs/ (clip để dựng tâm giọng). Hơn MA_TRAN_TOI_DA giọng (pho_nen: 710)
thì không ghi ma trận nhầm lẫn; nhận dạng vẫn chọn trong mọi tâm giọng.

Chỉ số, cho mỗi điều kiện (mỗi thư mục) — chung và theo từng giọng:
  CER / SER       ASR (--asr-model) trên audio so với văn bản chuẩn hóa. Mặc định PhoWhisper-medium, KHÁC mô hình đã tạo
                  transcript (large): dùng cùng mô hình thì _goc tự khớp 0 % và mất mốc so sánh.
  SECS cặp        cosine ECAPA giữa câu sinh và câu thật cùng câu, cùng giọng
  SECS tâm        cosine với tâm giọng mục tiêu (trung bình --n-tam clip train)
  Nhận dạng       tâm gần nhất có phải giọng mục tiêu -> độ chính xác (khoảng tin cậy Wilson) + ma trận nhầm lẫn.
                  Trên _goc nó đo độ sạch của nhãn dữ liệu; trên checkpoint nó là bằng chứng mô hình giữ được từng giọng.
  Tỉ lệ độ dài    độ dài câu sinh / câu thật (duration predictor học MSE trên log nên đoán ngắn -> < 1; RQ2)
  Khoảng ngừng    số khoảng lặng ≥ --ngung-min giây BÊN TRONG câu (bỏ lặng đầu/cuối) và tổng thời gian của chúng, mỗi
                  câu; lặng = khung 10 ms thấp hơn phân vị 99 % mức năng lượng của chính câu đó --ngung-db dB (De Jong &
                  Wempe 2009, Praat: 25 dB). Ngưỡng tương đối theo từng câu nên không phụ thuộc độ to; 25 dB vẫn bắt được
                  chỗ lặng ở giọng nhiễu nền cao (thuyminh: tiếng và nền chỉ chênh ~35 dB, ngưỡng 35 dB gần như không thấy
                  khoảng ngừng nào). "Số ngừng sinh/thật" = tổng số ngừng câu sinh / tổng số ngừng câu thật cùng câu.
  RTF             trung vị thời gian sinh / độ dài audio (index.tsv, gồm cả vocoder)
  UTMOS           tùy chọn --utmos; mô hình học trên tiếng Anh nên chỉ để tham khảo

Văn bản tham chiếu cho CER: cột text_norm của <data>/metadata.tsv, hoặc của --tham-chieu (test_sach_v3.tsv: văn bản đã
nghe kiểm tra tay, test_sach_v3.py); có --tham-chieu thì chỉ đánh giá các câu có trong đó (câu bo bị bỏ).

Kết quả trong <listen>/danh_gia/: bao_cao.md (bảng dán vào báo cáo), tong_hop.tsv, theo_giong.tsv, chi_tiet.tsv,
ma_tran_<điều kiện>.tsv, dac_trung.jsonl (bộ nhớ đệm: checkpoint mới chỉ tính phần mới).

Cổng 1, chế độ audio mẫu (mô hình nền lai; audio mẫu = đoạn audio ~3 s của giọng cần bắt chước):
  python3 matcha_prep/danh_gia.py --audio-mau --listen ~/Matcha-TTS/listen_zs [--wavlm-ecapa wavlm_large_finetune.pth]
  đầu vào: thư mục của tools_vi/sinh_audio_mau.py --tsv (cap.tsv). SECS-WavLM: WavLM-large + ECAPA-TDNN như F5-TTS khi có
  --wavlm-ecapa, không thì microsoft/wavlm-base-plus-sv (ghi rõ trong báo cáo). Bảng: SECS đúng người, SECS người khác,
  hiệu theo cặp câu (đạt khi >= 0,10), CER. Kết quả trong <listen>/danh_gia_audio_mau/.
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "pipeline"))
sys.path.insert(0, str(HERE.parent))
from _asr import LoThichNghi, doc_16k, giai_phong_vram, tao_asr  # noqa: E402
from kiem_tra_da_giong import khoang_tin_cay  # noqa: E402
from pipeline import p5_build  # noqa: E402
from pipeline.p4_filter import cer, ser  # noqa: E402

p5_build._vinorm = False  # chuẩn hóa văn bản ASR giống hệt văn bản train (vi_frontend.py)
TEN_FILE = re.compile(r"^(?P<id>.+?)(?:_spk(?P<spk>\d+))?$")
ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
WAVLM_SV = "microsoft/wavlm-base-plus-sv"
MA_TRAN_TOI_DA = 30      # nhiều giọng hơn (pho_nen: 710) thì không ghi ma trận nhận dạng giọng
NGUONG_CONG1 = 0.10     # hiệu SECS đúng người - người khác để đạt Cổng 1 (đề xuất, kế hoạch mục 6.5)


def so_epoch(cond: str) -> tuple:
    m = re.search(r"(\d+)", cond)
    return (0 if cond.startswith("_") else 1, int(m.group(1)) if m else -1, cond)


def tb_ci(xs) -> tuple[float, float, int]:
    """trung bình, nửa khoảng tin cậy 95 % (xấp xỉ chuẩn), n — bỏ NaN"""
    a = np.array([x for x in xs if x is not None and not math.isnan(x)], dtype=float)
    if a.size == 0:
        return math.nan, math.nan, 0
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else math.nan, int(a.size)


def khoang_ngung(path: Path, nguong_db: float, min_s: float) -> tuple[int, float]:
    """(số khoảng ngừng, tổng giây) bên trong câu: chuỗi khung 10 ms liền nhau có mức < p99 − nguong_db dB, dài ≥ min_s,
    nằm giữa khung có tiếng đầu tiên và cuối cùng (lặng đầu/cuối không tính)."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return khoang_ngung_x(x.mean(axis=1), sr, nguong_db, min_s)


def khoang_ngung_x(x: np.ndarray, sr: int, nguong_db: float, min_s: float) -> tuple[int, float]:
    """Như khoang_ngung, trên mảng mono (dùng chung với build_pho_nen.py --khao-sat)."""
    hop = int(0.01 * sr)
    n = len(x) // hop
    if n < 3:
        return 0, 0.0
    db = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    lang = db < np.percentile(db, 99) - nguong_db
    tieng = np.flatnonzero(~lang)
    if len(tieng) < 2:
        return 0, 0.0
    d = np.diff(np.concatenate([[0], lang[tieng[0]:tieng[-1] + 1].astype(np.int8), [0]]))
    dai = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) * hop / sr
    dai = dai[dai >= min_s - 1e-9]
    return int(len(dai)), float(dai.sum())


def tong_hop(rows: list[dict]) -> dict:
    k = sum(r["dung"] for r in rows)
    lo, hi = khoang_tin_cay(k, len(rows))
    rtf = [r["rtf"] for r in rows if r.get("rtf") is not None]
    cap = [r for r in rows if not math.isnan(r["ngung_so_goc"])]          # câu sinh có câu thật để so
    goc_ngung = sum(r["ngung_so_goc"] for r in cap)
    return {"n": len(rows), "cer": tb_ci(r["cer"] for r in rows), "ser": tb_ci(r["ser"] for r in rows),
            "secs_cap": tb_ci(r["secs_cap"] for r in rows), "secs_tam": tb_ci(r["secs_tam"] for r in rows),
            "nhan_dang": (k / len(rows) if rows else math.nan, lo, hi),
            "ty_le_dai": tb_ci(r["ty_le_dai"] for r in rows),
            "rtf": float(np.median(rtf)) if rtf else math.nan, "utmos": tb_ci(r.get("utmos") for r in rows),
            "ngung_so": tb_ci(r["ngung_so"] for r in rows), "ngung_giay": tb_ci(r["ngung_giay"] for r in rows),
            "ngung_ty_le": sum(r["ngung_so"] for r in cap) / goc_ngung if goc_ngung else math.nan}


def f_pct(t, ci=True):
    m, h, _ = t
    if math.isnan(m):
        return "—"
    return f"{m * 100:.1f}" + (f" ± {h * 100:.1f}" if ci and not math.isnan(h) else "")


def f_num(t, nd=3, ci=True):
    m, h, _ = t
    if math.isnan(m):
        return "—"
    return f"{m:.{nd}f}" + (f" ± {h:.{nd}f}" if ci and not math.isnan(h) else "")


def ecapa_embed(paths: list[Path], device: str, bs: int) -> dict:
    import torch
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:          # speechbrain < 1.0
        from speechbrain.pretrained import EncoderClassifier
    kw = {}
    try:                         # speechbrain >= 1.0 mặc định tạo symlink; Windows chưa bật Developer Mode báo WinError 1314
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except ImportError:
        pass
    clf = EncoderClassifier.from_hparams(source=ECAPA, savedir=str(Path.home() / ".cache" / "spkrec-ecapa-voxceleb"),
                                         run_opts={"device": device}, **kw)
    order = sorted(paths, key=lambda p: sf.info(p).frames)
    out = {}
    for i in range(0, len(order), bs):
        xs = [doc_16k(str(p)) for p in order[i:i + bs]]
        n = max(len(x) for x in xs)
        batch = torch.zeros(len(xs), n)
        for j, x in enumerate(xs):
            batch[j, :len(x)] = torch.from_numpy(x)
        lens = torch.tensor([len(x) / n for x in xs])
        with torch.inference_mode():
            e = clf.encode_batch(batch.to(device), lens.to(device)).squeeze(1)
        e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        out.update(zip(order[i:i + bs], e))
    del clf
    giai_phong_vram()
    return out


def wavlm_embed(paths: list[Path], device: str, ecapa_ckpt: str | None = None) -> tuple[dict, str]:
    """SECS-WavLM: embedding giọng chuẩn hóa L2, cosine = tích vô hướng. Ưu tiên WavLM-large + ECAPA-TDNN như mã đánh
    giá của F5-TTS (f5_tts.eval.ecapa_tdnn.ECAPA_TDNN_SMALL + wavlm_large_finetune.pth của UniSpeech, cần s3prl), khi có
    --wavlm-ecapa <ckpt>; không thì microsoft/wavlm-base-plus-sv (transformers). Trả về (embedding, tên mô hình)."""
    import torch
    if ecapa_ckpt:
        from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL
        model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
        model.load_state_dict(torch.load(ecapa_ckpt, weights_only=True, map_location="cpu")["model"], strict=False)
        model = model.to(device).eval()
        ten = f"WavLM-large + ECAPA-TDNN (F5-TTS, {Path(ecapa_ckpt).name})"

        def emb(x):
            return model(torch.from_numpy(x)[None].to(device))
    else:
        from transformers import AutoFeatureExtractor, WavLMForXVector
        fe = AutoFeatureExtractor.from_pretrained(WAVLM_SV)
        model = WavLMForXVector.from_pretrained(WAVLM_SV).to(device).eval()
        ten = WAVLM_SV

        def emb(x):
            inp = fe(x, sampling_rate=16000, return_tensors="pt")
            return model(**{k: v.to(device) for k, v in inp.items()}).embeddings
    out = {}
    with torch.inference_mode():
        for p in paths:                       # từng file một: không đệm, embedding không phụ thuộc file khác trong lô
            e = torch.nn.functional.normalize(emb(doc_16k(str(p))).float(), dim=-1)
            out[p] = e[0].cpu().numpy()
    del model
    giai_phong_vram()
    return out, ten


def main_audio_mau(args):
    """Cổng 1 (kế hoạch mục 6.5): thư mục của tools_vi/sinh_audio_mau.py --tsv (cap.tsv). Mỗi câu hai bản cùng seed:
    audio mẫu đúng người (một câu khác của cùng người) và audio mẫu người khác. So cả hai với CÙNG audio mẫu đúng người:
      SECS đúng người = cos(câu sinh với audio mẫu đúng người, audio mẫu đúng người)
      SECS người khác = cos(câu sinh với audio mẫu người khác, audio mẫu đúng người)
    Hiệu theo cặp câu >= NGUONG_CONG1 thì mô hình thật sự dùng audio mẫu. Kèm "bám audio mẫu" (bản người khác so với chính
    audio mẫu của nó), SECS với audio thật của câu, CER của câu sinh và của audio thật."""
    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    listen = Path(args.listen)
    out = Path(args.out) if args.out else listen / "danh_gia_audio_mau"
    out.mkdir(parents=True, exist_ok=True)
    with (listen / "cap.tsv").open(encoding="utf-8", newline="") as fh:
        cap = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not cap:
        sys.exit(f"[LỖI] {listen}/cap.tsv trống — sinh bằng tools_vi/sinh_audio_mau.py --tsv")
    conds = sorted({r["dieu_kien"] for r in cap}, key=so_epoch)
    goc = {r["id"]: listen / "_goc" / f"{r['id']}.wav" for r in cap}
    ref = {r["id"]: r["text_norm"] for r in cap}
    sinh = sorted({listen / r["file"] for r in cap})
    am_files = sorted({listen / r["audio_mau_wav"] for r in cap})
    thieu = [p for p in sinh + am_files + list(goc.values()) if not p.is_file()]
    if thieu:
        sys.exit(f"[LỖI] thiếu {len(thieu)} file, ví dụ {thieu[:3]}")
    print(f"[ĐG audio mẫu] {len(cap)} file sinh, {len(goc)} câu, {len(am_files)} audio mẫu, điều kiện {conds}")

    cache_path = out / "dac_trung.jsonl"
    cache = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["k"]] = r

    def khoa(p: Path) -> str:
        st = p.stat()
        return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"

    def luu():
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in cache.values()), encoding="utf-8")
        tmp.replace(cache_path)

    tat_ca = sinh + am_files + sorted(set(goc.values()))
    for p in tat_ca:
        cache.setdefault(khoa(p), {"k": khoa(p)})
    can_asr = sinh + sorted(set(goc.values()))
    todo = [p for p in can_asr if "asr" not in cache[khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ASR] {args.asr_model}: {len(todo)} file")
        asr = tao_asr(args.asr_model)
        la_whisper = "whisper" in args.asr_model.lower()
        if la_whisper:
            for gc_ in (getattr(asr, "generation_config", None), asr.model.generation_config):
                if gc_ is not None:
                    gc_.max_length = 164
        lo = LoThichNghi(asr, args.batch_size, **({"generate_kwargs": {"language": "vi", "task": "transcribe"}}
                                                  if la_whisper else {}))
        for i in range(0, len(todo), args.batch_size):
            part = todo[i:i + args.batch_size]
            for p, t in zip(part, lo([doc_16k(str(p)) for p in part])):
                cache[khoa(p)]["asr"] = (t or "").strip()
        del asr, lo
        giai_phong_vram()
        luu()
        print(f"  xong {time.time() - t0:.0f}s")
    k_emb = "wavlm_ecapa" if args.wavlm_ecapa else "wavlm_sv"
    todo = [p for p in tat_ca if k_emb not in cache[khoa(p)]]
    ten_secs = cache.get("_secs_model", {}).get(k_emb)
    if todo:
        t0 = time.time()
        print(f"[SECS-WavLM] {len(todo)} file")
        emb, ten_secs = wavlm_embed(todo, device, args.wavlm_ecapa)
        for p, e in emb.items():
            cache[khoa(p)][k_emb] = [round(float(v), 6) for v in e]
        cache["_secs_model"] = {"k": "_secs_model", **cache.get("_secs_model", {}), k_emb: ten_secs}
        luu()
        print(f"  xong {time.time() - t0:.0f}s")
    ten_secs = ten_secs or (f"WavLM-large + ECAPA-TDNN ({args.wavlm_ecapa})" if args.wavlm_ecapa else WAVLM_SV)
    # SECS ECAPA (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, P3 luật 6): cùng bộ nhúng ECAPA với chế độ chọn giọng
    todo = [p for p in tat_ca if "ecapa" not in cache[khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[SECS ECAPA] {len(todo)} file")
        for p, v in ecapa_embed(todo, device, args.batch_size).items():
            cache[khoa(p)]["ecapa"] = [round(float(x), 6) for x in v]
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    def ee(p):
        return np.array(cache[khoa(p)]["ecapa"])

    def e(p):
        return np.array(cache[khoa(p)][k_emb])

    def hyp(p):
        t = cache[khoa(p)]["asr"]
        return p5_build.normalize_text(t) if t else ""

    theo = defaultdict(dict)                                   # (điều kiện, id) -> {loai: dòng cap}
    for r in cap:
        theo[(r["dieu_kien"], r["id"])][r["loai"]] = r
    rows = []
    for (c, i), d in sorted(theo.items()):
        if not {"cung_nguoi", "nguoi_khac"} <= set(d):
            continue
        v1, v2 = d["cung_nguoi"], d["nguoi_khac"]
        f1, f2 = listen / v1["file"], listen / v2["file"]
        am1, am2 = listen / v1["audio_mau_wav"], listen / v2["audio_mau_wav"]
        rows.append({"cond": c, "id": i, "speaker": v1["speaker"], "am_dung": v1["audio_mau_id"],
                     "am_khac": v2["audio_mau_id"], "am_khac_speaker": v2["audio_mau_speaker"],
                     "secs_dung": float(e(f1) @ e(am1)), "secs_khac": float(e(f2) @ e(am1)),
                     "bam_khac": float(e(f2) @ e(am2)), "secs_goc": float(e(f1) @ e(goc[i])),
                     "secs_goc_am": float(e(goc[i]) @ e(am1)),
                     "secs_ecapa": float(ee(f1) @ ee(am1)), "secs_ecapa_goc_am": float(ee(goc[i]) @ ee(am1)),
                     "cer": cer(ref[i], hyp(f1)), "cer_khac": cer(ref[i], hyp(f2)), "cer_goc": cer(ref[i], hyp(goc[i])),
                     "hyp": hyp(f1), "ref": ref[i]})
    for r in rows:
        r["hieu"] = r["secs_dung"] - r["secs_khac"]

    cot = ["secs_dung", "secs_khac", "hieu", "bam_khac", "secs_goc", "cer", "cer_khac", "secs_ecapa"]
    with (out / "tong_hop.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("dieu_kien\tn\t" + "\t".join(f"{k}\t{k}_ci" for k in cot) + "\tcer_goc\tdat_cong1\n")
        for c in conds:
            rs = [r for r in rows if r["cond"] == c]
            if rs:
                t = {k: tb_ci(r[k] for r in rs) for k in cot}
                fh.write(f"{c}\t{len(rs)}\t" + "\t".join(f"{t[k][0]:.4f}\t{t[k][1]:.4f}" for k in cot) +
                         f"\t{tb_ci(r['cer_goc'] for r in rs)[0]:.4f}\t{int(t['hieu'][0] >= NGUONG_CONG1)}\n")
    with (out / "chi_tiet.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        k_ct = ["cond", "id", "speaker", "am_dung", "am_khac", "am_khac_speaker", "secs_dung", "secs_khac", "hieu",
                "bam_khac", "secs_goc", "secs_goc_am", "cer", "cer_khac", "cer_goc", "secs_ecapa", "secs_ecapa_goc_am",
                "ref", "hyp"]
        fh.write("\t".join(k_ct) + "\n")
        for r in rows:
            fh.write("\t".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in k_ct) + "\n")
    n_nguoi = len({r["speaker"] for r in rows})
    md = [f"# Cổng 1: chế độ audio mẫu — {listen.name}", "",
          f"- Ngày: {time.strftime('%Y-%m-%d %H:%M')} · thiết bị: "
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}",
          f"- {len({r['id'] for r in rows})} câu của {n_nguoi} người; mỗi câu hai bản cùng seed: audio mẫu đúng người "
          "(3 s của một câu khác cùng người) và audio mẫu người khác",
          f"- SECS-WavLM: `{ten_secs}`" + ("" if args.wavlm_ecapa else
                                           " (KHÔNG phải WavLM-large + ECAPA-TDNN của F5-TTS: chưa có checkpoint đó; "
                                           "số tuyệt đối không so trực tiếp với bài báo)"),
          f"- SECS đúng người = cos(câu sinh, audio mẫu đúng người); SECS người khác = cos(câu sinh với audio mẫu người "
          f"khác, CÙNG audio mẫu đúng người); hiệu theo cặp câu, đạt khi ≥ {NGUONG_CONG1:.2f} (đề xuất)",
          f"- CER: `{args.asr_model}` so với văn bản chuẩn hóa; ± là khoảng tin cậy 95 %", "",
          "| Điều kiện | n | SECS đúng người | SECS người khác | Hiệu | Đạt | Bám audio mẫu người khác | SECS với audio thật "
          "| CER % | CER % người khác | CER % audio thật | SECS ECAPA |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        rs = [r for r in rows if r["cond"] == c]
        if not rs:
            continue
        t = {k: tb_ci(r[k] for r in rs) for k in cot + ["cer_goc"]}
        md.append(f"| {c} | {len(rs)} | {f_num(t['secs_dung'])} | {f_num(t['secs_khac'])} | {f_num(t['hieu'])} | "
                  f"{'có' if t['hieu'][0] >= NGUONG_CONG1 else 'không'} | {f_num(t['bam_khac'])} | {f_num(t['secs_goc'])} | "
                  f"{f_pct(t['cer'])} | {f_pct(t['cer_khac'])} | {f_pct(t['cer_goc'])} | {f_num(t['secs_ecapa'])} |")
    md += ["", f"Mốc so sánh: SECS giữa audio thật của câu và audio mẫu đúng người = "
           f"{f_num(tb_ci(r['secs_goc_am'] for r in rows))} (trần thực tế của SECS đúng người); SECS ECAPA cùng cặp = "
           f"{f_num(tb_ci(r['secs_ecapa_goc_am'] for r in rows))}. SECS ECAPA = cos ECAPA (speechbrain/spkrec-ecapa-voxceleb) "
           "giữa câu sinh và audio mẫu đúng người (luật 6 của P3, mục 3.7).",
           "Cổng 1 đạt khi: alignment thành đường chéo trước bước 5 000, chế độ chọn giọng nghe hiểu được trên val dự án, "
           "và ở bảng này SECS tăng qua các checkpoint với hiệu ≥ 0,10 (kế hoạch mục 6.5)."]
    (out / "bao_cao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[XONG] {out}/bao_cao.md, tong_hop.tsv, chi_tiet.tsv")


def utmos_score(paths: list[Path], device: str) -> dict:
    import torch
    pred = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    out = {}
    with torch.inference_mode():
        for p in paths:
            x = torch.from_numpy(doc_16k(str(p)))[None].to(device)
            out[p] = float(pred(x, 16000).reshape(-1)[0])
    del pred
    giai_phong_vram()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", required=True, help="Thư mục --out của synth_checkpoints.py")
    ap.add_argument("--data", default=None, help="Thư mục dựng bởi build_da_giong.py (metadata.tsv, filelists, wavs)")
    ap.add_argument("--audio-mau", action="store_true",
                    help="Cổng 1: thư mục của tools_vi/sinh_audio_mau.py --tsv (cap.tsv), đo SECS-WavLM đúng người / "
                         "người khác và CER; không cần --data")
    ap.add_argument("--wavlm-ecapa", default=None, metavar="CKPT",
                    help="wavlm_large_finetune.pth (UniSpeech) để đo SECS bằng WavLM-large + ECAPA-TDNN như F5-TTS (cần "
                         "gói f5_tts và s3prl); bỏ trống = microsoft/wavlm-base-plus-sv")
    ap.add_argument("--out", default=None, help="Mặc định <listen>/danh_gia")
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-tam", type=int, default=30, help="Số clip train mỗi giọng để dựng tâm giọng")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chon", default=None, help="Điều kiện để in bảng theo giọng + ma trận (mặc định: checkpoint cuối)")
    ap.add_argument("--speakers", default=str(HERE / "speakers.tsv"), help="Lấy phong_cach của từng ID cho bảng theo phong cách")
    ap.add_argument("--tham-chieu", default=None,
                    help="TSV (id, text_norm) văn bản đã kiểm tra tay (test_sach_v3.tsv); chỉ đánh giá các câu có trong đó")
    ap.add_argument("--ngung-db", type=float, default=25.0,
                    help="Lặng = thấp hơn phân vị 99 %% mức năng lượng của câu bao nhiêu dB (De Jong & Wempe 2009: 25)")
    ap.add_argument("--ngung-min", type=float, default=0.2, help="Khoảng ngừng ngắn nhất được đếm (giây)")
    ap.add_argument("--utmos", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.audio_mau:
        return main_audio_mau(args)
    if not args.data:
        ap.error("cần --data (hoặc --audio-mau)")

    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    listen, data = Path(args.listen), Path(args.data)
    out = Path(args.out) if args.out else listen / "danh_gia"
    out.mkdir(parents=True, exist_ok=True)

    with (data / "metadata.tsv").open(encoding="utf-8", newline="") as fh:
        # data/pho_nen/metadata.tsv (build_pho_nen.py) còn mẫu bị loại, val_zs, test_pabu: spk trống -> bỏ. Tên người ở
        # cột speaker (build_da_giong.py: cột ten)
        meta = {r["id"]: r for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
                if (r.get("spk") or "").strip()}
    ten_of = {int(r["spk"]): r.get("ten") or r.get("speaker") or r["spk"] for r in meta.values()}
    tham_chieu = None
    if args.tham_chieu:
        with open(args.tham_chieu, encoding="utf-8", newline="") as fh:
            tham_chieu = {r["id"]: r["text_norm"] for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)}
        thieu = sorted(set(tham_chieu) - set(meta))
        if thieu:
            sys.exit(f"[LỖI] {len(thieu)} id trong {args.tham_chieu} không có trong {data}/metadata.tsv: {thieu[:5]}")
        print(f"[ĐG] văn bản tham chiếu: {args.tham_chieu} ({len(tham_chieu)} câu)")

    # ---- các điều kiện và file ----
    conds = [d.name for d in listen.iterdir() if d.is_dir() and any(d.glob("*.wav")) and d.name != out.name
             and (not d.name.startswith("_") or d.name == "_goc" or d.name.startswith("_vocoder"))]   # _vocoder, _vocoder_bigvgan
    conds.sort(key=so_epoch)
    if "_goc" not in conds:
        sys.exit(f"[LỖI] không thấy {listen}/_goc — sinh bằng synth_checkpoints.py với --filelist (không phải --text)")
    rows, la = [], Counter()
    for cond in conds:
        for p in sorted((listen / cond).glob("*.wav")):
            m = TEN_FILE.match(p.stem)
            uid = m["id"]
            if uid not in meta or (tham_chieu is not None and uid not in tham_chieu):
                la[cond] += 1
                continue
            spk_goc = int(meta[uid]["spk"])
            tgt = int(m["spk"]) if m["spk"] else spk_goc
            rows.append({"cond": cond if tgt == spk_goc else f"{cond} [chéo]", "file": p, "id": uid, "spk": tgt,
                         "cung_giong": tgt == spk_goc})
    if la:
        print(f"[CHÚ Ý] bỏ file không có trong metadata.tsv{' / --tham-chieu' if tham_chieu is not None else ''}: {dict(la)}")
    print(f"[ĐG] {len(rows)} file, điều kiện: {conds}")

    train = [l.split("|") for l in (data / "filelists" / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    theo_spk = defaultdict(list)
    for p, s, _ in train:
        theo_spk[int(s)].append(data / "wavs" / p.split("/wavs/", 1)[1])   # filelist: data/<bộ>/wavs/<phong_cach>/<ten>/x.wav
    spks = sorted(theo_spk)
    tam_files = {s: random.Random(args.seed).sample(sorted(ps), min(args.n_tam, len(ps))) for s, ps in theo_spk.items()}

    # ---- đặc trưng từng file, có bộ nhớ đệm ----
    cache_path = out / "dac_trung.jsonl"
    cache = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["k"]] = r

    def khoa(p: Path) -> str:
        st = p.stat()
        return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"

    def luu():
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in cache.values()), encoding="utf-8")
        tmp.replace(cache_path)

    files = sorted({r["file"] for r in rows})
    all_files = files + [p for ps in tam_files.values() for p in ps]
    for p in all_files:
        cache.setdefault(khoa(p), {"k": khoa(p)})

    todo = [p for p in files if "asr" not in cache[khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ASR] {args.asr_model}: {len(todo)} file")
        asr = tao_asr(args.asr_model)
        la_whisper = "whisper" in args.asr_model.lower()
        if la_whisper:
            for gc_ in (getattr(asr, "generation_config", None), asr.model.generation_config):
                if gc_ is not None:
                    gc_.max_length = 164
        lo = LoThichNghi(asr, args.batch_size, **({"generate_kwargs": {"language": "vi", "task": "transcribe"}}
                                                  if la_whisper else {}))
        for i in range(0, len(todo), args.batch_size):
            part = todo[i:i + args.batch_size]
            for p, t in zip(part, lo([doc_16k(str(p)) for p in part])):
                cache[khoa(p)]["asr"] = (t or "").strip()
        del asr, lo
        giai_phong_vram()
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    todo = [p for p in all_files if "emb" not in cache[khoa(p)]]
    if todo:
        t0 = time.time()
        print(f"[ECAPA] {len(todo)} file")
        for p, e in ecapa_embed(todo, device, args.batch_size).items():
            cache[khoa(p)]["emb"] = [round(float(v), 6) for v in e]
        luu()
        print(f"  xong {time.time() - t0:.0f}s")

    if args.utmos:
        todo = [p for p in files if "utmos" not in cache[khoa(p)]]
        if todo:
            try:
                for p, s in utmos_score(todo, device).items():
                    cache[khoa(p)]["utmos"] = s
                luu()
            except Exception as e:  # tải mô hình qua torch.hub có thể hỏng; không làm mất các chỉ số khác
                print(f"[CẢNH BÁO] bỏ UTMOS: {type(e).__name__}: {str(e)[:200]}")

    # ---- chỉ số ----
    tam = {}
    for s, ps in tam_files.items():
        v = np.mean([cache[khoa(p)]["emb"] for p in ps], axis=0)
        tam[s] = v / np.linalg.norm(v)
    goc = {r["id"]: r["file"] for r in rows if r["cond"] == "_goc"}
    rtf = {}
    if (listen / "index.tsv").is_file():
        with (listen / "index.tsv").open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                rtf[(r["checkpoint"], r["id"])] = float(r["rtf"])

    for r in rows:
        r["ngung_so"], r["ngung_giay"] = khoang_ngung(r["file"], args.ngung_db, args.ngung_min)
    ngung_goc = {r["id"]: r["ngung_so"] for r in rows if r["cond"] == "_goc"}

    for r in rows:
        c = cache[khoa(r["file"])]
        ref = tham_chieu[r["id"]] if tham_chieu is not None else meta[r["id"]]["text_norm"]
        hyp = p5_build.normalize_text(c["asr"]) if c["asr"] else ""
        r["ref"], r["hyp"] = ref, hyp
        r["cer"], r["ser"] = cer(ref, hyp), ser(ref, hyp)
        e = np.array(c["emb"])
        sims = {s: float(e @ tam[s]) for s in spks}
        r["du_doan"] = max(sims, key=sims.get)
        r["dung"] = r["du_doan"] == r["spk"]
        r["secs_tam"] = sims.get(r["spk"], math.nan)
        r["dur"] = sf.info(r["file"]).duration
        la_goc = r["cond"] == "_goc"
        if r["cung_giong"] and r["id"] in goc and not la_goc:
            r["secs_cap"] = float(e @ np.array(cache[khoa(goc[r["id"]])]["emb"]))
            r["ty_le_dai"] = r["dur"] / sf.info(goc[r["id"]]).duration
            r["ngung_so_goc"] = float(ngung_goc[r["id"]])
        else:
            r["secs_cap"] = r["ty_le_dai"] = r["ngung_so_goc"] = math.nan
        r["rtf"] = rtf.get((r["cond"].replace(" [chéo]", ""), r["file"].stem))
        r["utmos"] = c.get("utmos", math.nan)

    # ---- ghi bảng ----
    cond_list = sorted({r["cond"] for r in rows}, key=so_epoch)
    chon = args.chon or next((c for c in reversed(cond_list) if not c.startswith("_") and "[chéo]" not in c), "_goc")
    tong = {c: tong_hop([r for r in rows if r["cond"] == c]) for c in cond_list}
    theo = {(c, s): tong_hop(rs) for c in cond_list for s in spks
            if (rs := [r for r in rows if r["cond"] == c and r["spk"] == s])}
    pc_of = {}
    if Path(args.speakers).is_file():
        with open(args.speakers, encoding="utf-8", newline="") as fh:
            pc_of = {int(r["id"]): r["phong_cach"] for r in csv.DictReader(fh, delimiter="\t")}
    pcs = sorted({pc_of.get(s, "?") for s in spks})
    theo_pc = {(c, pc): tong_hop(rs) for c in cond_list for pc in pcs
               if (rs := [r for r in rows if r["cond"] == c and pc_of.get(r["spk"], "?") == pc])}

    cot = ["n", "cer", "ser", "secs_cap", "secs_tam", "nhan_dang", "ty_le_dai", "rtf", "utmos",
           "ngung_so", "ngung_giay", "ngung_ty_le"]

    def dong_tsv(t):
        o = [str(t["n"])]
        for k in cot[1:]:
            v = t[k]
            o += [f"{v:.4f}"] if isinstance(v, float) else [f"{x:.4f}" for x in (v if k == "nhan_dang" else v[:2])]
        return o

    head = ["n", "cer", "cer_ci", "ser", "ser_ci", "secs_cap", "secs_cap_ci", "secs_tam", "secs_tam_ci",
            "nhan_dang", "nhan_dang_lo", "nhan_dang_hi", "ty_le_dai", "ty_le_dai_ci", "rtf_trung_vi", "utmos", "utmos_ci",
            "ngung_so", "ngung_so_ci", "ngung_giay", "ngung_giay_ci", "ngung_sinh_that"]
    with (out / "tong_hop.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("dieu_kien\t" + "\t".join(head) + "\n")
        for c in cond_list:
            fh.write(c + "\t" + "\t".join(dong_tsv(tong[c])) + "\n")
    with (out / "theo_giong.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("dieu_kien\tspk\tten\t" + "\t".join(head) + "\n")
        for (c, s), t in theo.items():
            fh.write(f"{c}\t{s}\t{ten_of.get(s, s)}\t" + "\t".join(dong_tsv(t)) + "\n")
    with (out / "theo_phong_cach.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("dieu_kien\tphong_cach\t" + "\t".join(head) + "\n")
        for (c, pc), t in theo_pc.items():
            fh.write(f"{c}\t{pc}\t" + "\t".join(dong_tsv(t)) + "\n")
    with (out / "chi_tiet.tsv").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("dieu_kien\tfile\tid\tspk\tdu_doan\tcer\tser\tsecs_cap\tsecs_tam\tdur\tty_le_dai\trtf\tutmos"
                 "\tngung_so\tngung_giay\tngung_so_that\tref\thyp\n")
        for r in rows:
            fh.write(f"{r['cond']}\t{r['file'].name}\t{r['id']}\t{r['spk']}\t{r['du_doan']}\t{r['cer']:.4f}\t"
                     f"{r['ser']:.4f}\t{r['secs_cap']:.4f}\t{r['secs_tam']:.4f}\t{r['dur']:.3f}\t{r['ty_le_dai']:.4f}\t"
                     f"{'' if r['rtf'] is None else r['rtf']}\t{r['utmos']:.3f}\t{r['ngung_so']}\t{r['ngung_giay']:.2f}\t"
                     f"{'' if math.isnan(r['ngung_so_goc']) else int(r['ngung_so_goc'])}\t{r['ref']}\t{r['hyp']}\n")

    def ma_tran(c):
        return Counter((r["spk"], r["du_doan"]) for r in rows if r["cond"] == c)

    co_ma_tran = len(spks) <= MA_TRAN_TOI_DA      # pho_nen: 710 giọng -> ma trận 710 x 710 vô dụng, dùng chi_tiet.tsv
    for c in cond_list if co_ma_tran else []:
        m = ma_tran(c)
        ten_file = re.sub(r"[^\w.-]+", "_", c).strip("_")
        with (out / f"ma_tran_{ten_file}.tsv").open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("that\\du_doan\t" + "\t".join(ten_of.get(s, str(s)) for s in spks) + "\n")
            for s in spks:
                fh.write(ten_of.get(s, str(s)) + "\t" + "\t".join(str(m[(s, p)]) for p in spks) + "\n")

    # ---- bao_cao.md ----
    so_cau = Counter(r["spk"] for r in rows if r["cond"] == "_goc")
    md = [f"# Đánh giá khách quan — {listen.name}", "",
          f"- Ngày: {time.strftime('%Y-%m-%d %H:%M')} · thiết bị: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}",
          f"- Tập test: {sum(so_cau.values())} câu thật, {len(so_cau)} giọng ({min(so_cau.values())}–{max(so_cau.values())} câu/giọng), "
          f"không có trong dữ liệu train",
          f"- ASR đo CER/SER: `{args.asr_model}` · speaker encoder: `{ECAPA}` · tâm giọng: {args.n_tam} clip train/giọng",
          f"- Văn bản tham chiếu: `{args.tham_chieu or data / 'metadata.tsv'}`",
          f"- Khoảng ngừng: lặng bên trong câu ≥ {args.ngung_min:g} s (khung 10 ms dưới p99 − {args.ngung_db:g} dB của câu, "
          "De Jong & Wempe 2009); "
          "`Ngừng/câu` = số khoảng ngừng trung bình, `Tổng ngừng` = giây lặng trung bình mỗi câu, `Ngừng sinh/thật` = tổng "
          "số ngừng câu sinh / câu thật cùng câu",
          "- `_goc` = audio thật; `_vocoder` = mel thật → HiFi-GAN; còn lại = Matcha sinh từ văn bản. Hậu tố: `_round` làm "
          "tròn độ dài tích lũy (không có = `ceil` như Matcha gốc), `_sN` N bước ODE (mặc định 10), `_tX` temperature "
          "(mặc định 0,667), `_lsX` / `_lsgiong` length_scale chung / riêng từng giọng, `_bigvgan` vocoder BigVGAN v2 "
          "(không có = HiFi-GAN; `_vocoder_bigvgan` = mel thật → BigVGAN), `_cham` câu vào đã bỏ `, ; :` (mô hình train trên "
          "transcript không dấu câu), `_cfgW-kiểu` CFG khi sinh (sửa đổi B) với hệ số W và nhánh không điều kiện "
          "(giong, tat_ca, mu_tb), `[chéo]` câu đọc bằng giọng khác",
          "- Khoảng ± là khoảng tin cậy 95 %; nhận dạng: Wilson", "",
          "## Tổng hợp theo điều kiện", "",
          "| Điều kiện | n | CER % | SER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng/câu "
          "| Tổng ngừng s/câu | Ngừng sinh/thật | RTF | UTMOS |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    i_bang = len(md) - 4

    def f_ty_le(x):
        return "—" if math.isnan(x) else f"{x:.2f}"

    for c in cond_list:
        t = tong[c]
        acc, lo, hi = t["nhan_dang"]
        rtf_txt = "—" if math.isnan(t["rtf"]) else f"{t['rtf']:.3f}"
        md.append(f"| {c} | {t['n']} | {f_pct(t['cer'])} | {f_pct(t['ser'])} | {f_num(t['secs_cap'])} | {f_num(t['secs_tam'])} | "
                  f"{acc * 100:.1f} [{lo * 100:.1f}–{hi * 100:.1f}] | {f_num(t['ty_le_dai'], 2)} | {f_num(t['ngung_so'], 2)} | "
                  f"{f_num(t['ngung_giay'], 2)} | {f_ty_le(t['ngung_ty_le'])} | {rtf_txt} | {f_num(t['utmos'], 2)} |")

    md += ["", f"## Theo giọng — `{chon}`", "",
           "| Giọng | spk | CER % thật | CER % vocoder | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật | length_scale gợi ý "
           "| Ngừng/câu thật | Ngừng/câu sinh | Ngừng sinh/thật |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in spks:
        t = theo.get((chon, s))
        if not t:
            continue
        g, v = theo.get(("_goc", s)), theo.get(("_vocoder", s))
        tl = t["ty_le_dai"][0]
        md.append(f"| {ten_of.get(s, s)} | {s} | {f_pct(g['cer'], False) if g else '—'} | {f_pct(v['cer'], False) if v else '—'} | "
                  f"{f_pct(t['cer'], False)} | {f_num(t['secs_cap'], 3, False)} | {t['nhan_dang'][0] * 100:.0f} | "
                  f"{f_num(t['ty_le_dai'], 2, False)} | {'—' if math.isnan(tl) or tl <= 0 else f'{1 / tl:.2f}'} | "
                  f"{f_num(g['ngung_so'], 2, False) if g else '—'} | {f_num(t['ngung_so'], 2, False)} | "
                  f"{f_ty_le(t['ngung_ty_le'])} |")

    md += ["", f"## Theo phong cách — `{chon}`", "",
           "| Phong cách | Giọng | n | CER % thật | CER % sinh | SECS cặp | Nhận dạng % | Độ dài sinh/thật |",
           "|---|---|---|---|---|---|---|---|"]
    for pc in pcs:
        t, g = theo_pc.get((chon, pc)), theo_pc.get(("_goc", pc))
        if not t:
            continue
        md.append(f"| {pc} | {', '.join(ten_of.get(s, str(s)) for s in spks if pc_of.get(s, '?') == pc)} | {t['n']} | "
                  f"{f_pct(g['cer']) if g else '—'} | {f_pct(t['cer'])} | {f_num(t['secs_cap'])} | "
                  f"{t['nhan_dang'][0] * 100:.1f} | {f_num(t['ty_le_dai'], 2)} |")

    if not co_ma_tran:
        md += ["", f"Ma trận nhận dạng giọng: bỏ ({len(spks)} giọng > {MA_TRAN_TOI_DA}); giọng đoán ở cột `du_doan` của "
               "`chi_tiet.tsv`, tỉ lệ đúng ở cột `Nhận dạng giọng %` (chọn trong cả "
               f"{len(spks)} tâm giọng)."]
    for c in dict.fromkeys(["_goc", chon]) if co_ma_tran else []:
        if c not in tong:
            continue
        m = ma_tran(c)
        md += ["", f"## Ma trận nhận dạng giọng — `{c}` (% theo hàng; hàng = giọng thật/mục tiêu, cột = tâm gần nhất)", "",
               "| | " + " | ".join(ten_of.get(s, str(s)) for s in spks) + " |", "|---" * (len(spks) + 1) + "|"]
        for s in spks:
            n = sum(m[(s, p)] for p in spks)
            if n:
                md.append(f"| **{ten_of.get(s, s)}** | " + " | ".join(
                    (f"**{m[(s, p)] / n * 100:.0f}**" if p == s else (f"{m[(s, p)] / n * 100:.0f}" if m[(s, p)] else "·"))
                    for p in spks) + " |")
    md += ["", "Đọc kết quả:",
           "- Nhận dạng giọng trên `_goc` gần 100 % = nhãn dữ liệu sạch; thấp ở giọng nào thì giọng đó lẫn người hoặc trùng "
           "kênh thu với giọng khác.",
           "- Checkpoint: nhận dạng cao + SECS cặp tiến gần `_vocoder` = mô hình giữ được âm sắc từng giọng.",
           "- CER sinh so với CER thật: chênh lệch là phần mất độ dễ hiểu do mô hình (ASR cũng sai trên audio thật).",
           "- Độ dài sinh/thật < 1: duration predictor đoán ngắn; dùng `length_scale` gợi ý trong demo (speakers.tsv).",
           "- Ngừng sinh/thật gần 1 = mô hình ngừng nghỉ nhiều như người đọc trên cùng câu; gần 0 = đọc liền một mạch."]
    (out / "bao_cao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[i_bang:i_bang + 4 + len(cond_list)]))
    print(f"\n[XONG] {out}/bao_cao.md, tong_hop.tsv, theo_giong.tsv, theo_phong_cach.tsv, chi_tiet.tsv, ma_tran_*.tsv")


if __name__ == "__main__":
    main()

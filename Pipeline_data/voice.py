"""Kiểm tra độ nhất quán giọng nói, không xác nhận danh tính người thật.

Không dùng refs: tìm lõi đông nhất, tinh chỉnh tâm, bỏ chính đoạn đang chấm
khỏi tâm. Ngưỡng cosine dưới đây là tham số sàng lọc cần nghe kiểm.
"""

import hashlib
from pathlib import Path

import numpy as np

MODEL = "speechbrain/spkrec-ecapa-voxceleb"
REV = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
SHA = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
CORE = 0.42
FULL = 0.53
HALF = 0.37
PAIR = 0.24
MAJORITY = 0.55


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-8):
        raise ValueError("Vector giọng rỗng hoặc không hữu hạn.")
    return x / norm


def _dominant(x, fit_count):
    """Tâm sơ bộ theo số láng giềng, tránh cấp phát ma trận N x N."""
    n = fit_count
    train = x[:n]
    if not n:
        return np.zeros_like(x)
    density = np.concatenate(
        [(train[j : j + 256] @ train.T >= CORE).sum(1) for j in range(0, n, 256)]
    )
    seed = x[int(density.argmax())]
    core = train @ seed >= CORE
    for _ in range(4):
        new = train @ _unit(train[core].sum(0)) >= FULL
        if not new.any() or np.array_equal(new, core):
            break
        core = new
    # Leave-one-out: giảm sai lệch khi chỉ thử vài clip.
    total = train[core].sum(0)
    centers = np.broadcast_to(total, x.shape).copy()
    centers[:n] -= train * core[:, None]
    lengths = np.linalg.norm(centers, axis=1, keepdims=True)
    centers /= np.maximum(lengths, 1e-8)
    return centers


def _compare(main, halves, reference, fit_count=None):
    x = _unit(main)
    n = len(x)
    fit_count = n if fit_count is None else fit_count
    fixed = len(reference) > 0
    mode = "reference" if fixed else "dominant"
    issue = ""
    if fixed:
        ref = _unit(reference)
        if len(ref) > 1:
            # Một file tham chiếu mâu thuẫn cũng cần người dùng kiểm tra.
            if (ref @ ref.T).min() < 0.30:
                issue = "conflicting_refs"
        centers = np.broadcast_to(
            _unit(ref.sum(0)) if not issue else np.zeros_like(ref[0]), x.shape
        )
    else:
        centers = _dominant(x, fit_count)
    sim = (x * centers).sum(axis=1).clip(-1, 1)
    support = float(np.mean(sim[:fit_count] >= FULL)) if fit_count else 0.0
    if not fixed:
        if fit_count < 3:
            issue = "few_voice_samples"
        elif support < MAJORITY:
            issue = "ambiguous_voice"
    result = []
    for i, score in enumerate(sim):
        reason = issue or ("voice_mismatch" if score < FULL else "")
        row = {"similarity": round(float(score), 5), "mode": mode}
        if i in halves:
            a, b = _unit(halves[i])
            worst = float(min(a @ centers[i], b @ centers[i]))
            pair = float(a @ b)
            row.update(weak_half=round(worst, 5), half_pair=round(pair, 5))
            if not reason and (worst < HALF or pair < PAIR):
                reason = "voice_change"
        result.append(dict(row, reason=reason))
    summary = dict(
        mode=mode,
        model=MODEL,
        revision=REV,
        refs=len(reference),
        support=round(support, 5),
        ambiguous=bool(issue),
        warning=issue,
        accepted=sum(not row["reason"] for row in result),
        assessed=n,
        fit_count=fit_count,
    )
    return result, summary


class Voice:
    def __init__(self, device="cpu", batch=8):
        self.device = device
        self.batch = max(1, int(batch))
        self.net = None

    def _load(self):
        if self.net is not None:
            return
        import torch
        from huggingface_hub import hf_hub_download
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

        # Chỉ dùng trọng số đã ghim. Cấu hình theo hyperparams.yaml ở REV.
        path = Path(hf_hub_download(MODEL, "embedding_model.ckpt", revision=REV, token=False))
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Sai SHA-256 trọng số ECAPA. Kiểm tra cache Hugging Face.")
        net = ECAPA_TDNN(
            input_size=80,
            channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1],
            dilations=[1, 2, 3, 4, 1],
            attention_channels=128,
            lin_neurons=192,
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        self.fbank = Fbank(n_mels=80).to(self.device).eval()
        self.net = net.to(self.device).eval()

    def _encode(self, batch):
        import torch

        self._load()
        with torch.inference_mode():
            lengths = [len(x) for x in batch]
            # Đệm phản chiếu chỉ ở cuối; loại frame đệm khỏi mean và pooling.
            width = max(lengths)
            wave = np.stack([np.pad(x, (0, width - len(x)), mode="reflect") for x in batch])
            feat = self.fbank(torch.from_numpy(wave).to(self.device))
            frames = torch.tensor([1 + n // 160 for n in lengths], device=self.device)
            frames = frames.clamp(max=feat.shape[1])
            valid = torch.arange(feat.shape[1], device=self.device)[None, :] < frames[:, None]
            mean = (feat * valid[:, :, None]).sum(1, keepdim=True) / frames[:, None, None]
            emb = self.net(feat - mean, lengths=frames.float() / feat.shape[1])
            return emb.squeeze(1).float().cpu().numpy()

    def _embed(self, paths, split):
        from math import gcd

        import soundfile as sf
        from scipy.signal import resample_poly

        tasks = []
        for i, path in enumerate(paths):
            info = sf.info(str(path))
            n, sr = info.frames, info.samplerate
            if info.channels != 1 or sr < 8000 or not (1.5 <= n / sr <= 30):
                raise ValueError(f"{path}: cần audio mono 1,5–30 giây, ít nhất 8 kHz.")
            tasks.append((n / sr, i, 0, 0, n))
            if split and n >= sr * 4:
                tasks += [(n / sr / 2, i, 1, 0, n // 2), (n / sr / 2, i, 2, n // 2, n)]
        # Lô cùng độ dài, giới hạn phần đệm khi hai đoạn chênh lệch lớn.
        tasks.sort()
        vectors = {}
        j = 0
        last_report = 0
        while j < len(tasks):
            end = j + 1
            while end < min(len(tasks), j + self.batch) and tasks[end][0] <= 1.12 * tasks[j][0]:
                end += 1
            batch = []
            for _, i, _, start, stop in tasks[j:end]:
                x, sr = sf.read(str(paths[i]), start=start, stop=stop, dtype="float32")
                if sr != 16000:
                    d = gcd(sr, 16000)
                    x = resample_poly(x, 16000 // d, sr // d)
                if not np.isfinite(x).all() or (not split and np.max(abs(x)) < 1.0e-4):
                    raise ValueError(f"{paths[i]}: audio không hợp lệ hoặc tham chiếu im lặng.")
                batch.append(x)
            for (_, i, part, _, _), v in zip(tasks[j:end], self._encode(batch), strict=True):
                vectors[i, part] = v
            j = end
            if len(tasks) > 100 and (j - last_report >= 250 or j == len(tasks)):
                print(f"[ECAPA] {j}/{len(tasks)} lượt so giọng, kể cả nửa đầu và cuối", flush=True)
                last_report = j
        full = [vectors[i, 0] for i in range(len(paths))]
        halves = {i: (vectors[i, 1], vectors[i, 2]) for i in range(len(paths)) if (i, 1) in vectors}
        return full, halves

    def score(self, paths, refs=(), fit_count=None):
        """Fit the dominant voice on the train prefix only; the rest is evaluated independently."""
        paths = list(paths)
        refs = list(refs)
        fit_count = len(paths) if fit_count is None else int(fit_count)
        if not 0 <= fit_count <= len(paths):
            raise ValueError("fit_count phải trong phạm vi danh sách clip.")
        if not paths:
            return [], dict(
                mode="reference" if refs else "dominant",
                refs=len(refs),
                support=0.0,
                assessed=0,
                fit_count=0,
                accepted=0,
                ambiguous=True,
                warning="empty_voice",
            )
        reference = self._embed(refs, split=False)[0] if refs else []
        full, halves = self._embed(paths[:fit_count], split=True)
        if fit_count < len(paths):
            val, val_halves = self._embed(paths[fit_count:], split=True)
            full.extend(val)
            halves.update({fit_count + i: v for i, v in val_halves.items()})
        return _compare(full, halves, reference, fit_count)

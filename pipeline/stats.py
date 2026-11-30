#!/usr/bin/env python3
"""
Thống kê dataset + kiểm tra tính tách biệt phong cách.

Hai phần:
  1. Thống kê cơ bản: giờ/giọng, phân bố độ dài, độ dài text, charset
  2. Style separability: trích đặc trưng prosody, kiểm tra 4 phong cách có
     thực sự khác nhau về mặt âm học hay không

Phần 2 là số liệu cần cho báo cáo — nó chứng minh định lượng rằng các giọng
bạn chọn thực sự mang các phong cách khác nhau, chứ không chỉ khác timbre.

  python pipeline/stats.py --data data/
  python pipeline/stats.py --data data/ --prosody --sample 150
"""
import argparse
import sys
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Console Windows mac dinh cp1252, khong in duoc tieng Viet
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")



def read_meta(p: Path):
    lines = p.read_text(encoding="utf-8").splitlines()
    cols = lines[0].split("|")
    rows = []
    for l in lines[1:]:
        if not l.strip():
            continue
        vals = l.split("|")
        if len(vals) != len(cols):
            continue
        rows.append(dict(zip(cols, vals)))
    return rows


def basic_stats(rows, data_root: Path):
    print("=" * 68)
    print("THỐNG KÊ CƠ BẢN")
    print("=" * 68)

    by_spk = defaultdict(list)
    by_style = defaultdict(list)
    for r in rows:
        d = float(r["duration"] or 0)
        by_spk[r["speaker_id"]].append(d)
        by_style[r["style"]].append(d)

    total_h = sum(float(r["duration"] or 0) for r in rows) / 3600
    print(f"\nTổng: {len(rows)} đoạn, {total_h:.2f} giờ, "
          f"{len(by_spk)} giọng, {len(by_style)} phong cách\n")

    print(f"{'Giọng':<24}{'Đoạn':>8}{'Giờ':>8}{'TB(s)':>8}   Trạng thái")
    print("-" * 68)
    for spk in sorted(by_spk):
        ds = by_spk[spk]
        h = sum(ds) / 3600
        st = "OK" if h >= 2.0 else ("Tạm được" if h >= 1.5 else "THIẾU")
        print(f"{spk:<24}{len(ds):>8}{h:>8.2f}{np.mean(ds):>8.2f}   {st}")

    print(f"\n{'Phong cách':<24}{'Đoạn':>8}{'Giờ':>8}")
    print("-" * 68)
    for s in sorted(by_style):
        ds = by_style[s]
        print(f"{s:<24}{len(ds):>8}{sum(ds) / 3600:>8.2f}")

    all_d = np.array([float(r["duration"] or 0) for r in rows])
    print("\nPhân bố độ dài (giây):")
    for q in (5, 25, 50, 75, 95):
        print(f"  p{q:<3} {np.percentile(all_d, q):.2f}")
    if all_d.max() > 11.5:
        print(f"  [CẢNH BÁO] có đoạn dài {all_d.max():.1f}s — nguy cơ OOM khi train")

    lens = np.array([len(r["text"]) for r in rows])
    print(f"\nĐộ dài text (ký tự): TB {lens.mean():.0f}, p95 {np.percentile(lens, 95):.0f}, "
          f"max {lens.max()}")

    chars = Counter()
    for r in rows:
        chars.update(r["text"])
    print(f"\nCharset thực tế: {len(chars)} ký tự khác nhau")
    rare = [(c, n) for c, n in chars.items() if n < 20]
    if rare:
        print("  Ký tự xuất hiện < 20 lần (mô hình sẽ học kém, xem xét loại):")
        for c, n in sorted(rare, key=lambda x: x[1])[:20]:
            print(f"    {c!r} x{n}")

    missing = [r for r in rows if not (data_root / r["wav_path"]).exists()]
    if missing:
        print(f"\n[LỖI] {len(missing)} file wav không tồn tại. Ví dụ: {missing[0]['wav_path']}")
    else:
        print("\n[OK] Mọi file wav đều tồn tại")


def prosody_features(wav: Path):
    """6 đặc trưng prosody: tốc độ, tỉ lệ nghỉ, nghỉ TB, dải F0, std F0, std energy."""
    import soundfile as sf

    x, sr = sf.read(str(wav), dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size < sr:
        return None

    frame = int(0.02 * sr)
    n = x.size // frame
    if n < 10:
        return None
    energy = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-10
    e_db = 20 * np.log10(energy)

    thr = np.percentile(e_db, 90) - 30
    voiced = e_db > thr
    pause_ratio = float(1.0 - voiced.mean())

    # độ dài các khoảng nghỉ liên tiếp
    runs, cur = [], 0
    for v in voiced:
        if not v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    mean_pause = float(np.mean(runs) * 0.02) if runs else 0.0

    # F0
    try:
        import pyworld as pw
        f0, t = pw.harvest(x, sr, f0_floor=60.0, f0_ceil=500.0, frame_period=10.0)
        f0v = f0[f0 > 0]
    except Exception:
        f0v = np.array([])

    if f0v.size > 20:
        lf0 = np.log(f0v)
        f0_range = float(np.percentile(lf0, 95) - np.percentile(lf0, 5))
        f0_std = float(lf0.std())
    else:
        f0_range = f0_std = 0.0

    return {
        "voiced_rate": float(voiced.mean() / (x.size / sr) * 100),  # thô, thay cho tốc độ
        "pause_ratio": pause_ratio,
        "mean_pause": mean_pause,
        "f0_range": f0_range,
        "f0_std": f0_std,
        "energy_std": float(e_db.std()),
    }


def style_separability(rows, data_root: Path, n_sample: int, seed: int = 0):
    print("\n" + "=" * 68)
    print("KIỂM TRA TÍNH TÁCH BIỆT PHONG CÁCH")
    print("=" * 68)
    print("Nếu phần này thất bại, các 'phong cách' của bạn có thể chỉ là")
    print("timbre khác nhau hoặc điều kiện thu khác nhau, không phải prosody.\n")

    random.seed(seed)
    by_style = defaultdict(list)
    for r in rows:
        by_style[r["style"]].append(r)

    X, y, spk_of = [], [], []
    for style, rs in by_style.items():
        pick = random.sample(rs, min(n_sample, len(rs)))
        print(f"  trích {len(pick)} mẫu cho {style} ...")
        for r in pick:
            f = prosody_features(data_root / r["wav_path"])
            if f is None:
                continue
            X.append([f["voiced_rate"], f["pause_ratio"], f["mean_pause"],
                      f["f0_range"], f["f0_std"], f["energy_std"]])
            y.append(style)
            spk_of.append(r["speaker_id"])

    X = np.array(X)
    y = np.array(y)
    spk_of = np.array(spk_of)
    if X.shape[0] < 40:
        print("[BỎ QUA] không đủ mẫu")
        return

    names = ["voiced_rate", "pause_ratio", "mean_pause", "f0_range", "f0_std", "energy_std"]
    print(f"\nTrung bình đặc trưng theo phong cách (n={X.shape[0]}):")
    print(f"{'phong cách':<18}" + "".join(f"{n[:11]:>13}" for n in names))
    print("-" * 96)
    for s in sorted(set(y)):
        m = X[y == s].mean(axis=0)
        print(f"{s:<18}" + "".join(f"{v:>13.3f}" for v in m))

    # Kruskal-Wallis
    try:
        from scipy.stats import kruskal
        print("\nKruskal-Wallis (p < 0.001 = phong cách khác nhau có ý nghĩa):")
        for i, n in enumerate(names):
            groups = [X[y == s][:, i] for s in sorted(set(y))]
            try:
                _, p = kruskal(*groups)
                print(f"  {n:<14} p = {p:.2e}  {'CÓ Ý NGHĨA' if p < 1e-3 else 'yếu'}")
            except Exception:
                pass
    except ImportError:
        print("\n(cài scipy để có kiểm định thống kê)")

    # Phân loại cross-speaker — phép thử quan trọng nhất
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline

        speakers = sorted(set(spk_of))
        if len(speakers) < 3 or len(set(y)) < 2:
            print("\n[BỎ QUA] cần >= 3 giọng và >= 2 phong cách cho phép thử cross-speaker")
            return

        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, multi_class="auto"))
        gkf = GroupKFold(n_splits=min(len(speakers), 4))
        accs = []
        for tr, te in gkf.split(X, y, groups=spk_of):
            if len(set(y[tr])) < 2:
                continue
            clf.fit(X[tr], y[tr])
            accs.append(clf.score(X[te], y[te]))

        if accs:
            acc = float(np.mean(accs))
            base = 1.0 / len(set(y))
            print(f"\nPhân loại phong cách CROSS-SPEAKER (leave-speaker-out):")
            print(f"  accuracy = {acc:.3f}   (ngẫu nhiên = {base:.3f})")
            if acc > 0.65:
                print("  => TỐT. Phong cách của bạn là prosody thật, tách biệt được.")
            elif acc > base + 0.15:
                print("  => TẠM. Có tín hiệu nhưng yếu. Xem lại định nghĩa phong cách.")
            else:
                print("  => KÉM. Các 'phong cách' không tách biệt bằng prosody.")
                print("     Với V1 vẫn train được (mỗi giọng độc lập), nhưng phần")
                print("     phân tích trong báo cáo nên nêu rõ giới hạn này.")
    except ImportError:
        print("\n(cài scikit-learn để chạy phép thử phân loại)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/")
    ap.add_argument("--meta", default="metadata.csv")
    ap.add_argument("--prosody", action="store_true",
                    help="Chạy kiểm tra tính tách biệt phong cách (chậm)")
    ap.add_argument("--sample", type=int, default=120,
                    help="Số mẫu mỗi phong cách cho phân tích prosody")
    args = ap.parse_args()

    data_root = Path(args.data)
    rows = read_meta(data_root / args.meta)
    basic_stats(rows, data_root)
    if args.prosody:
        style_separability(rows, data_root, args.sample)
    else:
        print("\n(thêm --prosody để chạy kiểm tra tính tách biệt phong cách)")


if __name__ == "__main__":
    main()

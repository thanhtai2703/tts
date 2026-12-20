#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo Gradio: văn bản tiếng Việt -> chọn giọng -> audio.  Chạy từ thư mục gốc Matcha-TTS.

  # giọng 0-4, 6 của speakers.tsv (ID 5 đã bỏ); --chi-dau-cham vì transcript train không có dấu câu (report.txt của bộ dữ liệu)
  python3 tools_vi/app.py --ckpt "logs/da_giong/checkpoints/checkpoint_epoch=099.ckpt" --ids 0-4,6 --chi-dau-cham
  # máy thuê: mở tunnel từ máy bạn (WSL), rồi vào http://localhost:7860
  ssh -p $PORT -N -L 7860:localhost:7860 $HOST

  # chỉ xem giao diện, không nạp model (âm sinh ra là tiếng bíp, chữ và IPA vẫn thật)
  python3 tools_vi/app.py --fake --ids 0-4,6

  # v2 (da_giong_v2, train có dấu câu): KHÔNG --chi-dau-cham; HiFi-GAN; temperature 0,3 (đo trên 30 câu val, mốc 149:
  # CER 6,1 % so với 8,6 % ở 0,667, SECS cặp 0,685 so với 0,717 — rõ chữ hơn, bớt giống giọng một chút)
  python tools_vi/app.py --ckpt "E:/Research/Final/runs/matcha_da_giong_v2/checkpoints/checkpoint_epoch=149.ckpt" \
      --ids 0-4,6 --vocoders hifigan --temperature 0.3 \
      --speakers E:/Research/Final/matcha_prep/speakers.tsv --frontend-dir E:/Research/Final/matcha_prep

Đường sinh tiếng giống hệt tools_vi/synth_checkpoints.py (đã nghe kiểm tra):
  văn bản -> tách câu, gộp thành đoạn 80–250 ký tự (gần độ dài clip train) -> vi_frontend (chuẩn hóa + espeak-ng 1.52.0
  IPA) -> Matcha synthesise_rounded (làm tròn độ dài tích lũy) -> vocoder -> ghép đoạn, chèn khoảng nghỉ.
  --tach-tung-cau: sinh riêng từng câu (cách trước 19/11/2026, để so sánh).

Vocoder (tools_vi/vocoders.py): BigVGAN v2 22 kHz (mặc định, cấu hình mel trùng Matcha, không train lại) và HiFi-GAN
universal của Matcha gốc; nạp cả hai để nghe so sánh ở tab "So sánh vocoder". Chỉ HiFi-GAN: --vocoders hifigan.
BigVGAN cần code tại <Matcha-TTS>/third_party/BigVGAN (git clone NVIDIA/BigVGAN @ 7d2b454).

Giọng lấy từ speakers.tsv (trang_thai = dang_dung, hoặc đúng các ID của --ids): ID truyền vào model, domain
(phong_cach = thư mục Audiobook/News/Podcast) để nhóm, length_scale = tốc độ mặc định riêng từng giọng. Duration
predictor của Matcha học MSE trên log nên đoán ngắn: lấy cột "length_scale gợi ý" trong bao_cao.md của danh_gia.py.

Mô hình lai ID + audio mẫu (CODE_MO_HINH_LAI.md; audio mẫu = đoạn audio ~3 s của giọng cần bắt chước), ba chế độ:
  id_audio  chọn giọng: ID + audio mẫu cố định của giọng (cột audio_mau của speakers.tsv, tính từ thư mục đang chạy)
  id        chỉ ID (đối chứng; mô hình cũ chỉ có chế độ này)
  audio     zero-shot: tải lên hoặc thu 5–10 s đọc liền của giọng bất kỳ, hệ thống tự lấy 3 s có tiếng nói
            (tools_vi/audio_mau.py); đoạn 3 s dưới 85 % tiếng nói thì báo nên thu lại (Z1, KE_HOACH mục 3.7)
  python tools_vi/app.py --ckpt <checkpoint mô hình lai> --ids 0-4,6 --vocoders hifigan --temperature 0.3 \
      --speakers E:/Research/Final/matcha_prep/speakers.tsv --frontend-dir E:/Research/Final/matcha_prep --che-do id_audio
--che-do chỉ chọn chế độ hiện sẵn trên giao diện; --audio-mau <wav> điền sẵn audio mẫu cho chế độ audio.

Cấu hình web đã chốt (A/B mù 19/11/2026, docs/KE_HOACH_KHOA_LUAN.md mục 3.6): v1 ct_abc 19999 + HiFi-GAN tinh chỉnh
ft050k, khử rè 0,00025; chế độ audio mẫu (zero-shot) tự chuyển về HiFi-GAN universal + 0,02, và từ 11/12/2026 tự chuyển
cách sinh sang temperature 1,0 + CFG w 2 nhánh mu_tb (SINH_ZERO_SHOT, vòng chẩn đoán mục 3.8.4). Giai đoạn A (mục 3.7, chốt
25/11/2026): độ dài K1 (mặc định của --cach-do-dai), thẻ 2a bật, không đệm câu ngắn, hong_nhung giữ audio mẫu 000010 và
tốc độ 1,0. Từ E:/Research/Final/_demo_moi (conda env matcha_demo):
  python tools_vi/app.py --ckpt "E:/Research/Final/runs/matcha_ct_abc/checkpoints/ct_abc_step=019999.ckpt" --ids 0-4 \
      --vocoders hifigan --hifigan-ft E:/Research/Final/runs/hifigan_ft/g_00050000 --temperature 0.3 \
      --speakers E:/Research/Final/data/matcha/ct/speakers_demo_ct.tsv --frontend-dir E:/Research/Final/matcha_prep

CFG khi sinh (sửa đổi B, docs/KE_HOACH_KHOA_LUAN.md mục 3.2): thanh "CFG w" và "Nhánh không điều kiện" trong phần Nâng cao;
--cfg-w, --cfg-kieu đặt giá trị ban đầu. w = 1 là tắt (như trước); w > 1 ép theo điều kiện mạnh hơn, decoder chạy gấp đôi.

Giai đoạn A (docs/KE_HOACH_KHOA_LUAN.md mục 3.7), chưa có trên giao diện, chỉ đặt bằng tham số:
  --cach-do-dai mau|tb|chan   K0 | K1 | K2 (tools_vi/synth_checkpoints.py); mặc định tb = K1 từ 25/11/2026 (mau = như trước)
  --dem-cau-ngan              đoạn dưới 60 ký tự (sau khi gộp câu) được sinh kèm câu đệm rồi cắt (sinh_ipa)
  --seed N                    seed cố định (đoạn thứ k dùng N + k): cùng văn bản cùng kết quả
Thẻ 2a gõ thẳng trong ô văn bản (vi_frontend.text_to_ipa_the), mở và đóng trong cùng một câu:
  [ngắt] hoặc [ngắt 0,6]   ngừng ở đó (mặc định theo phong cách của giọng: sách nói 0,71 s, tin tức 0,32 s)
  [chậm]...[/chậm]  [nhanh]...[/nhanh]   đọc chậm (độ dài x 1,25) / nhanh (x 0,8) cả cụm
  [nhấn]...[/nhấn]  kéo dài 1,2 lần và to hơn 3 dB
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np

# "python3 tools_vi/app.py" chỉ đưa tools_vi/ vào sys.path; cần thư mục gốc Matcha-TTS để import tools_vi.* và matcha
# (máy chạy demo không pip install -e thì matcha cũng chỉ import được theo cách này)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SR = 22050
DOMAIN_LABEL = {"Audiobook": "Sách nói", "News": "Tin tức", "Podcast": "Podcast"}
GAP_SENTENCE = 0.40      # giây nghỉ sau dấu kết câu, nhân theo tốc độ của giọng
GAP_CLAUSE = 0.20        # giây nghỉ khi câu quá dài phải cắt ở dấu phẩy
# Độ dài mỗi lượt sinh, theo clip train của 5 giọng web (5 898 clip: 5,6–14,8 s ở p5–p95, chữ p5 80, trung vị 182, p95 302,
# ngắn nhất 39). Sinh từng câu ngắn riêng lẻ (vd 27 ký tự) là đoạn mô hình chưa từng học: dễ vội, dính chữ, lệch độ to giữa
# các câu. Nên gộp các câu liền nhau thành đoạn MIN_CHARS–MAX_CHARS ký tự, nhắm khoảng TARGET_CHARS.
MIN_CHARS = 80
TARGET_CHARS = 180
MAX_CHARS = 250          # câu dài hơn thì cắt ở dấu phẩy gần nhất: đoạn quá dài tốn bộ nhớ và dễ lệch nhịp
KHU_RE_MAC_DINH = 0.00025   # hệ số denoiser mặc định của Matcha (matcha/cli.py to_waveform)
KHU_RE_DEMO = 0.02          # mức khử rè cho HiFi-GAN universal (nghe thử 18/11/2026: hết rè, to rõ); đo đạc vẫn dùng mặc định Matcha
# Mức khử rè đã chốt theo vocoder. HiFi-GAN tinh chỉnh (ft050k) ở mặc định Matcha thắng universal + 0,02 trong A/B mù
# 19/11/2026: 13 thắng, 1 thua, 1 hòa; bị chê rè 1/15 so với 8/15 (docs/KE_HOACH_KHOA_LUAN.md mục 3.6).
KHU_RE_THEO_VOCODER = {"hifigan_ft": KHU_RE_MAC_DINH, "hifigan": KHU_RE_DEMO}
# Cách sinh của chế độ audio mẫu (zero-shot), chốt 11/12/2026 theo vòng chẩn đoán (docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4):
# như P-Flow, CFG w 2 nhánh mu_tb và temperature 1,0. Trên 246 câu của 25 người chưa gặp, so với cách cũ (T 0,3, không CFG):
# SECS ECAPA 0,624 → 0,651, CER +0,2 điểm (trong ngưỡng); thắng A/B mù 9–0–1. Chọn giọng giữ temperature/CFG của dòng lệnh.
SINH_ZERO_SHOT = {"temperature": 1.0, "cfg_w": 2.0, "cfg_kieu": "mu_tb"}
# Z1 (26/11/2026): file thử giọng nam chỉ 2,9 s tiếng nói, đoạn 3 s mô hình nhận có 83 % tiếng nói (audio mẫu val_zs
# 86–100 %) và giống kém hơn val_zs rõ: dưới mức này thì báo nên thu lại
AM_TIENG_NOI_TOI_THIEU = 0.85


def khu_re_chot(vocoder):
    return KHU_RE_THEO_VOCODER.get(vocoder, KHU_RE_MAC_DINH)


def cat_tren_8k(wav, fc=8000.0, rong=1000.0):
    """Cắt phần phổ trên fc Hz, dải chuyển cosin rộng `rong` Hz. Mel của Matcha chỉ phủ 0–8 kHz, phần trên do vocoder tự
    đoán nên dễ thành tiếng xì, rè; cắt đi thì bớt rè nhưng tiếng hơi tối hơn. Chỉ là hậu xử lý trong demo."""
    if wav.size == 0:
        return wav
    f = np.fft.rfftfreq(wav.size, 1.0 / SR)
    g = np.clip((fc + rong - f) / rong, 0.0, 1.0)
    g = 0.5 - 0.5 * np.cos(np.pi * g)
    return np.fft.irfft(np.fft.rfft(wav) * g, wav.size).astype(np.float32)

EXAMPLES = [
    "Ngày 2/9/2024, trời Hà Nội trong xanh. Hàng nghìn người đổ về quảng trường Ba Đình từ sáng sớm.",
    "Ngày xưa, ở một làng nọ có hai anh em sống với nhau rất hòa thuận. Người anh hiền lành, chăm chỉ, còn người em thì lanh lợi.",
    "Theo thông tin từ cơ quan chức năng, dự án sẽ hoàn thành vào cuối năm nay, với tổng vốn đầu tư khoảng 1.250 tỷ đồng.",
    "Đêm hôm ấy trời mưa tầm tã. Tôi ngồi một mình bên cửa sổ, nghe tiếng gió rít qua những tàu lá chuối sau vườn.",
    "Ngày xưa, ở một làng nọ [ngắt] có hai anh em [nhấn]sống[/nhấn] với nhau rất [chậm]hòa thuận[/chậm].",
]
THE_GOI_Y = ("Thẻ nhịp (mở và đóng trong cùng một câu): [ngắt] hoặc [ngắt 0,6] chèn chỗ ngừng · [nhấn]từ[/nhấn] · "
             "[chậm]cụm từ[/chậm] · [nhanh]cụm từ[/nhanh]")


def split_text(text, gop=True):
    """[(đoạn, giây nghỉ sau đoạn)]: tách theo xuống dòng và dấu kết câu; câu quá dài cắt ở dấu phẩy. gop=True: gộp các
    câu liền nhau (trong cùng một đoạn văn) thành đoạn gần độ dài clip train (xem MIN_CHARS); dấu chấm vẫn nằm trong
    IPA nên mô hình tự ngừng ở đó như lúc train. gop=False: mỗi câu sinh riêng (cách cũ, --tach-tung-cau)."""
    pieces = []
    for para in re.split(r"\n+", text.strip()):
        sents = []
        for sent in re.split(r"(?<=[.!?…])\s+", para.strip()):
            sent = sent.strip()
            while len(sent) > MAX_CHARS:
                cut = sent.rfind(",", 0, MAX_CHARS)
                if cut < MAX_CHARS // 3:
                    cut = sent.rfind(" ", 0, MAX_CHARS)
                if cut <= 0:
                    cut = MAX_CHARS
                sents.append((sent[: cut + 1].strip(), GAP_CLAUSE))
                sent = sent[cut + 1:].strip()
            if sent:
                sents.append((sent, GAP_SENTENCE))
        if not gop:
            pieces += sents
            continue
        nhom = []                        # [(đoạn, nghỉ sau)] của đoạn văn này
        for s, gap in sents:
            if nhom:
                cu = nhom[-1][0]
                ghep = len(cu) + 1 + len(s)
                if ghep <= MAX_CHARS and (len(cu) < MIN_CHARS or ghep <= TARGET_CHARS):
                    nhom[-1] = (f"{cu} {s}", gap)
                    continue
            nhom.append((s, gap))
        if len(nhom) > 1 and len(nhom[-1][0]) < MIN_CHARS and len(nhom[-2][0]) + 1 + len(nhom[-1][0]) <= MAX_CHARS:
            nhom[-2:] = [(f"{nhom[-2][0]} {nhom[-1][0]}", nhom[-1][1])]   # đuôi quá ngắn: gộp vào đoạn trước
        pieces += nhom
    return pieces


def parse_ids(text):
    """"0-6" hoặc "0,2,5" hoặc "0-3,6" -> {0, 1, ...}"""
    ids = set()
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        ids.update(range(int(a), int(b or a) + 1))
    return ids


def load_voices(path, ids=None):
    """Giọng có trang_thai = dang_dung; hoặc đúng các ID trong `ids` (ví dụ 0-4,6: mọi giọng của experiment=da_giong)."""
    voices = []
    for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"):
        if (int(r["id"]) not in ids) if ids else r.get("trang_thai") != "dang_dung":
            continue
        domain = DOMAIN_LABEL.get(r["phong_cach"], r["phong_cach"])
        voices.append({"id": int(r["id"]), "name": r["ten"], "domain": domain, "phong_cach": r["phong_cach"],
                       "length_scale": float(r.get("length_scale") or 1.0),
                       "audio_mau": (r.get("audio_mau") or "").strip(),
                       "label": f"{domain} · {r['ten']}"})
    if not voices:
        raise SystemExit(f"[LỖI] {path} không có giọng nào " + (f"có ID {sorted(ids)}" if ids else "trang_thai = dang_dung"))
    return sorted(voices, key=lambda v: (v["domain"], v["id"]))


class Engine:
    """Nạp model Matcha + các vocoder một lần; sinh audio cho một đoạn văn bản."""

    def __init__(self, ckpt, cpu, vocoder_names, bigvgan_dir, hifigan_ft=None):
        import torch
        from matcha.models.matcha_tts import MatchaTTS
        from matcha.text import text_to_sequence
        from matcha.utils.utils import intersperse
        from tools_vi import vocoders
        from tools_vi.audio_mau import doc_audio_mau_cho
        from tools_vi.synth_checkpoints import sinh_ipa, synthesise_rounded

        self.torch, self.text_to_sequence = torch, text_to_sequence
        self.intersperse, self.synthesise_rounded, self.sinh_ipa = intersperse, synthesise_rounded, sinh_ipa
        self.doc_audio_mau_cho = doc_audio_mau_cho
        self.device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
        self.model = MatchaTTS.load_from_checkpoint(ckpt, map_location=self.device).eval()
        self.co_audio_mau = self.model.audio_mau_cfg.bat
        do_dai = getattr(self.model, "do_dai_cfg", None)            # sửa đổi C: bộ độ dài flow
        self.co_do_dai_flow = bool(do_dai is not None and do_dai.flow)
        self.dur_t0 = do_dai.temperature if self.co_do_dai_flow else 1.0
        self._am = {}
        self.vocoders = {}
        for name in vocoder_names:
            print(f"[INFO] nạp vocoder {name} ...")
            self.vocoders[name] = vocoders.load(name, self.device, bigvgan_dir, hifigan_ft=hifigan_ft)
        self.vocoder_names = list(self.vocoders)
        self.label = (f"{Path(ckpt).name} · {self.device.type}" + (" · có nhánh audio mẫu" if self.co_audio_mau else "")
                      + (" · bộ độ dài flow (C)" if self.co_do_dai_flow else ""))

    def audio_mau(self, nguon, lufs=None):
        """wav -> (mel đã chuẩn hóa [1, 80, P] trên thiết bị của model, thông tin); đệm theo đường dẫn."""
        key = (str(nguon), lufs)
        if key not in self._am:
            if len(self._am) > 32:
                self._am.clear()
            mel, tt = self.doc_audio_mau_cho(self.model, nguon, lufs=lufs)
            self._am[key] = (mel.to(self.device)[None], tt)
        return self._am[key]

    def speak(self, ipa, spk, length_scale, temperature, steps, vocoder, audio_mau=None, cfg_w=1.0, cfg_kieu="giong",
              dur_t=None, khu_re=KHU_RE_MAC_DINH, loc_cao=False, cach_do_dai="mau", seed=None, the=None, dem=False,
              ngat_mac_dinh=0.5):
        """spk = None: ID rỗng (chế độ audio). cfg_w, cfg_kieu: CFG khi sinh (sửa đổi B), 1 = tắt. dur_t: temperature
        lấy mẫu độ dài (sửa đổi C; mô hình có bộ tất định bỏ qua). khu_re: hệ số denoiser của HiFi-GAN; loc_cao: cắt
        phần trên 8 kHz sau vocoder (chỉ là hậu xử lý, không đổi mô hình). Giai đoạn A (synth_checkpoints.sinh_ipa):
        cach_do_dai K0/K1/K2, seed, thẻ 2a theo chỉ số từ IPA, dem = đệm câu ngắn; mặc định = đường cũ."""
        torch = self.torch
        with torch.inference_mode():
            out = self.sinh_ipa(self.model, ipa, spk, int(steps), float(temperature), float(length_scale),
                                audio_mau=audio_mau, cfg_w=float(cfg_w), cfg_kieu=cfg_kieu,
                                dur_temperature=float(dur_t) if self.co_do_dai_flow and dur_t is not None else None,
                                cach_do_dai=cach_do_dai, seed=seed, the=the, dem=dem, ngat_mac_dinh=ngat_mac_dinh)
            wav = self.vocoders[vocoder](out["mel"], khu_re=khu_re)
            return cat_tren_8k(wav) if loc_cao else wav


class FakeEngine:
    """Không nạp model: tiếng bíp dài theo số âm tiết, để xem giao diện và đường xử lý chữ."""
    label = "chế độ --fake (không nạp model)"
    vocoder_names = ["bigvgan", "hifigan"]
    co_audio_mau = True
    co_do_dai_flow, dur_t0 = False, 1.0

    def audio_mau(self, nguon, lufs=None):
        return None, {"bat_dau_giay": 0.0, "so_khung": 259, "ti_le_tieng_noi": 1.0, "ngan": False}

    def speak(self, ipa, spk, length_scale, temperature, steps, vocoder, audio_mau=None, cfg_w=1.0, cfg_kieu="giong",
              dur_t=None, khu_re=None, loc_cao=False, **_giai_doan_a):
        dur = 0.28 * max(1, len(ipa.split())) * length_scale
        t = np.arange(int(dur * SR)) / SR
        f0 = 180 if spk is None else 220 + 110 * spk
        return (0.2 * np.sin(2 * np.pi * f0 * t) * np.hanning(t.size)).astype(np.float32)


def doc_van_ban(engine, frontend, text, spk_id, length_scale, temperature, steps, vocoder, am=None, cfg_w=1.0,
                cfg_kieu="giong", dur_t=None, khu_re=KHU_RE_MAC_DINH, loc_cao=False, chi_dau_cham=False, gop_cau=True,
                cach_do_dai="mau", seed=None, dem_cau_ngan=False, ngat_mac_dinh=0.5):
    """Văn bản -> (wav float32, [(đoạn đã chuẩn hóa, IPA)]): cắt/gộp đoạn, phiên âm, sinh từng đoạn, chèn khoảng nghỉ.
    Dùng chung cho giao diện và tools_vi/thu_do_dai.py, để bản thử đúng y đường sinh của web. Lỗi văn bản: ValueError.
    Giai đoạn A (mục 3.7): thẻ 2a trong văn bản (frontend.text_to_ipa_the); cach_do_dai K0/K1/K2; seed: đoạn thứ k dùng
    seed + k; dem_cau_ngan: đoạn dưới DEM_DUOI_KY_TU ký tự được đệm; ngat_mac_dinh: giây của [ngắt] không ghi số."""
    from tools_vi.synth_checkpoints import DEM_DUOI_KY_TU
    chunks, table = [], []
    co_the = hasattr(frontend, "text_to_ipa_the")
    for k, (piece, gap) in enumerate(split_text(text, gop=gop_cau)):
        if co_the:
            normalized, ipa, the = frontend.text_to_ipa_the(piece)
        else:
            (normalized, ipa), the = frontend.text_to_ipa(piece), []
        if chi_dau_cham:
            if the:
                raise ValueError("Thẻ [ngắt], [nhấn]... không dùng được với --chi-dau-cham")
            ipa = frontend.chi_giu_dau_cham(ipa)
        if not ipa:
            continue
        unknown = frontend.unknown_symbols(ipa)
        if unknown:
            raise ValueError(f"Ký hiệu chưa hỗ trợ {''.join(sorted(unknown))} trong: {piece}")
        chunks.append(engine.speak(ipa, spk_id, length_scale, temperature, steps, vocoder, audio_mau=am,
                                   cfg_w=float(cfg_w), cfg_kieu=cfg_kieu, dur_t=dur_t, khu_re=float(khu_re),
                                   loc_cao=bool(loc_cao), cach_do_dai=cach_do_dai,
                                   seed=None if seed is None else int(seed) + k, the=the,
                                   dem=bool(dem_cau_ngan) and len(piece) < DEM_DUOI_KY_TU,
                                   ngat_mac_dinh=float(ngat_mac_dinh)))
        chunks.append(np.zeros(int(gap * length_scale * SR), dtype=np.float32))
        table.append((normalized, ipa))
    if not chunks:
        raise ValueError("Không còn chữ nào để đọc sau khi chuẩn hóa.")
    return np.concatenate(chunks[:-1]), table


CHE_DO = [("Chọn giọng: ID + audio mẫu của giọng", "id_audio"), ("Chỉ ID", "id"),
          ("Audio mẫu (zero-shot): giọng của audio tải lên", "audio")]
# Nhánh không điều kiện của CFG (MatchaTTS.nhanh_khong_dieu_kien); mô hình không có nhánh audio mẫu chỉ có mu_tb
CFG_NHANH = [("Bỏ thông tin giọng (ép giống giọng)", "giong"), ("Bỏ cả mu lẫn ID", "tat_ca"),
             ("mu trung bình theo thời gian (P-Flow)", "mu_tb")]


def lufs_tai_len():
    """Audio người dùng tải lên được đưa về -20 LUFS như dữ liệu train (cần pyloudnorm); không có thì giữ nguyên."""
    try:
        import pyloudnorm  # noqa: F401
        return -20.0
    except ImportError:
        return None


def build_app(engine, voices, frontend, chi_dau_cham=False, temperature0=0.667, che_do0=None, audio_mau0=None,
              cfg_w0=1.0, cfg_kieu0="giong", gop_cau=True, cach_do_dai="mau", dem_cau_ngan=False, seed=None):
    from tools_vi.synth_checkpoints import NGAT_KHAC, NGAT_MAC_DINH
    from tools_vi.vocoders import LABELS as VOCODER_LABELS

    by_id = {v["id"]: v for v in voices}
    che_do_co = [c for c in CHE_DO if engine.co_audio_mau or c[1] == "id"]
    gia_tri_che_do = {v for _, v in che_do_co}
    che_do0 = che_do0 if che_do0 in gia_tri_che_do else ("id_audio" if "id_audio" in gia_tri_che_do else "id")
    cfg_nhanh_co = [c for c in CFG_NHANH if engine.co_audio_mau or c[1] == "mu_tb"]
    cfg_kieu0 = cfg_kieu0 if cfg_kieu0 in {v for _, v in cfg_nhanh_co} else cfg_nhanh_co[0][1]
    lufs_up = lufs_tai_len()

    def vocoder_goi_y(che_do):
        """Luật 4 mục 3.6: zero-shot (audio mẫu tải lên) dùng HiFi-GAN universal, vì bản tinh chỉnh chỉ học mel của
        5 giọng dự án; các chế độ chọn giọng dùng vocoder mặc định (bản tinh chỉnh nếu có --hifigan-ft)."""
        if che_do == "audio" and "hifigan_ft" in engine.vocoder_names and "hifigan" in engine.vocoder_names:
            return "hifigan"
        return engine.vocoder_names[0]

    vocoder0 = vocoder_goi_y(che_do0)

    def sinh_goi_y(che_do):
        """(temperature, CFG w, nhánh CFG) gợi ý theo chế độ: zero-shot dùng SINH_ZERO_SHOT (mục 3.8.4), các chế độ chọn
        giọng dùng giá trị ban đầu từ dòng lệnh."""
        if che_do == "audio" and SINH_ZERO_SHOT["cfg_kieu"] in {v for _, v in cfg_nhanh_co}:
            return SINH_ZERO_SHOT["temperature"], SINH_ZERO_SHOT["cfg_w"], SINH_ZERO_SHOT["cfg_kieu"]
        return temperature0, cfg_w0, cfg_kieu0

    t_dau, w_dau, kieu_dau = sinh_goi_y(che_do0)

    def synthesize(text, spk, vocoder, speed, temperature, steps, che_do="id", am_file=None, cfg_w=1.0,
                   cfg_kieu="giong", dur_t=None, khu_re=KHU_RE_MAC_DINH, loc_cao=False):
        if not text or not text.strip():
            raise gr.Error("Chưa nhập văn bản.")
        voice = by_id[int(spk)]
        length_scale = voice["length_scale"] / float(speed)
        spk_id, am, ghi_chu = voice["id"], None, ""
        if che_do == "id_audio":
            if not voice["audio_mau"]:
                raise gr.Error(f"Giọng {voice['label']} chưa có audio mẫu (cột audio_mau của speakers.tsv).")
            am, tt = engine.audio_mau(voice["audio_mau"])
            ghi_chu = f" · audio mẫu `{Path(voice['audio_mau']).name}` từ {tt['bat_dau_giay']:.1f} s"
        elif che_do == "audio":
            if not am_file:
                raise gr.Error("Chưa có audio mẫu: tải lên hoặc thu 5–10 s đọc liền của giọng cần bắt chước.")
            am, tt = engine.audio_mau(am_file, lufs=lufs_up)
            spk_id, length_scale = None, 1.0 / float(speed)
            voice = {**voice, "label": "Audio mẫu tải lên"}
            ghi_chu = (f" · audio mẫu {tt['so_khung'] * 256 / SR:.1f} s từ {tt['bat_dau_giay']:.1f} s, tiếng nói "
                       f"{tt['ti_le_tieng_noi'] * 100:.0f} %" + (" (ngắn hơn 3 s)" if tt["ngan"] else "")
                       + (" · ⚠ audio mẫu ít tiếng nói, giọng sẽ kém giống: nên thu lại, đọc liền 5–10 s"
                          if tt["ngan"] or tt["ti_le_tieng_noi"] < AM_TIENG_NOI_TOI_THIEU else "")
                       + ("" if lufs_up is not None else " · chưa chỉnh độ to (thiếu pyloudnorm)"))
        ngat = NGAT_KHAC if spk_id is None else NGAT_MAC_DINH.get(voice.get("phong_cach"), NGAT_KHAC)
        t0 = time.perf_counter()
        try:
            wav, table = doc_van_ban(engine, frontend, text, spk_id, length_scale, temperature, steps, vocoder, am,
                                     cfg_w, cfg_kieu, dur_t, khu_re, loc_cao, chi_dau_cham, gop_cau,
                                     cach_do_dai=cach_do_dai, seed=seed, dem_cau_ngan=dem_cau_ngan, ngat_mac_dinh=ngat)
        except ValueError as e:
            raise gr.Error(str(e))
        seconds, elapsed = wav.size / SR, time.perf_counter() - t0
        audio = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        cfg_ghi = f" · CFG w {float(cfg_w):g} (nhánh `{cfg_kieu}`)" if float(cfg_w) != 1.0 else ""
        if engine.co_do_dai_flow and dur_t is not None:
            cfg_ghi += f" · độ dài flow, temperature {float(dur_t):g}"
        if vocoder.startswith("hifigan"):
            cfg_ghi += f" · khử rè {float(khu_re):g}"
        if loc_cao:
            cfg_ghi += " · cắt trên 8 kHz"
        if cach_do_dai != "mau":
            cfg_ghi += " · độ dài " + {"tb": "K1 (trung bình 16 mẫu)", "chan": "K2 (chặn ngừng)"}[cach_do_dai]
        if dem_cau_ngan:
            cfg_ghi += " · đệm câu ngắn"
        if seed is not None:
            cfg_ghi += f" · seed {seed}"
        lines = [f"**{voice['label']}** · chế độ `{che_do}`{ghi_chu}{cfg_ghi} · vocoder "
                 f"{VOCODER_LABELS.get(vocoder, vocoder)} · tốc độ ×{float(speed):.2f} (length_scale {length_scale:.2f}) · "
                 f"{len(table)} đoạn sinh riêng · {seconds:.1f} s audio trong {elapsed:.1f} s", ""]
        for i, (normalized, ipa) in enumerate(table, 1):
            lines += [f"{i}. {normalized}", f"   `{ipa}`"]
        return (SR, audio), "\n".join(lines)

    def che_do_cho_moi_giong(che_do):
        """Tab so sánh: đọc bằng mọi giọng nên chế độ audio (một giọng tải lên) đổi thành chọn giọng."""
        return che_do if che_do != "audio" else ("id_audio" if "id_audio" in gia_tri_che_do else "id")

    def compare(text, vocoder, speed, temperature, steps, che_do, cfg_w=1.0, cfg_kieu="giong", dur_t=None,
                khu_re=KHU_RE_MAC_DINH, loc_cao=False):
        if che_do == "audio":
            # tab Sinh giọng đang ở zero-shot nên các thanh mang cách sinh zero-shot; tab này đọc bằng chọn giọng
            temperature, cfg_w, cfg_kieu = sinh_goi_y(che_do_cho_moi_giong(che_do))
        results = []
        for v in voices:
            audio, _ = synthesize(text, v["id"], vocoder, speed, temperature, steps, che_do_cho_moi_giong(che_do),
                                  None, cfg_w, cfg_kieu, dur_t, khu_re, loc_cao)
            results.append(audio)
        return results

    def compare_vocoders(text, spk, speed, temperature, steps, che_do, am_file, cfg_w=1.0, cfg_kieu="giong",
                         dur_t=None, khu_re=KHU_RE_MAC_DINH, loc_cao=False):
        """Mỗi HiFi-GAN dùng mức khử rè đã chốt của nó (không theo thanh khử rè), để so đúng cấu hình đã nghe A/B."""
        return [synthesize(text, spk, name, speed, temperature, steps, che_do, am_file, cfg_w, cfg_kieu, dur_t,
                           khu_re_chot(name) if name.startswith("hifigan") else khu_re, loc_cao)[0]
                for name in engine.vocoder_names]

    choices = [(v["label"], v["id"]) for v in voices]
    vocoder_choices = [(VOCODER_LABELS.get(n, n), n) for n in engine.vocoder_names]
    with gr.Blocks(title="TTS tiếng Việt · chọn giọng") as app:
        gr.Markdown(
            "# TTS tiếng Việt · chọn giọng\n"
            "Matcha-TTS nhiều giọng · đầu vào IPA (espeak-ng) · vocoder chọn được. "
            f"Mỗi giọng mang sẵn phong cách của domain. Model: `{engine.label}`")

        with gr.Tab("Sinh giọng"):
            with gr.Row():
                with gr.Column(scale=3):
                    text = gr.Textbox(label="Văn bản", lines=6, value=EXAMPLES[1], elem_id="text", info=THE_GOI_Y)
                    gr.Examples([[e] for e in EXAMPLES], inputs=[text], label="Ví dụ")
                with gr.Column(scale=2):
                    che_do = gr.Radio(che_do_co, value=che_do0, label="Chế độ", elem_id="che_do",
                                      visible=len(che_do_co) > 1)
                    am_file = gr.Audio(sources=["upload", "microphone"], type="filepath", value=audio_mau0,
                                       label="Audio mẫu (chỉ dùng ở chế độ audio mẫu): đọc liền 5–10 s giọng cần "
                                             "bắt chước, giọng đọc tự nhiên, phòng yên, không nhạc nền",
                                       elem_id="audio_mau", visible=engine.co_audio_mau)
                    voice = gr.Dropdown(choices, value=voices[0]["id"], label="Giọng (domain · tên)", elem_id="voice")
                    vocoder = gr.Dropdown(vocoder_choices, value=vocoder0, label="Vocoder", elem_id="vocoder")
                    speed = gr.Slider(0.7, 1.4, value=1.0, step=0.05, label="Tốc độ (1,0 = mặc định của giọng; lớn hơn là nhanh hơn)",
                                      elem_id="speed")
                    with gr.Accordion("Nâng cao", open=False):
                        temperature = gr.Slider(0.3, 1.0, value=t_dau, step=0.01,
                                                label="Temperature (thấp: rõ chữ hơn; cao: biến thiên hơn, dễ rè)",
                                                elem_id="temperature")
                        steps = gr.Slider(2, 30, value=10, step=1, label="Số bước ODE (nhiều hơn: mịn hơn, chậm hơn)",
                                          elem_id="steps")
                        cfg_w = gr.Slider(1.0, 4.0, value=w_dau, step=0.1,
                                          label="CFG w (1 = tắt; lớn hơn: ép theo điều kiện mạnh hơn, chậm gấp đôi)",
                                          elem_id="cfg_w")
                        cfg_kieu = gr.Radio(cfg_nhanh_co, value=kieu_dau, label="Nhánh không điều kiện của CFG",
                                            elem_id="cfg_kieu", visible=len(cfg_nhanh_co) > 1)
                        dur_t = gr.Slider(0.0, 1.5, value=engine.dur_t0, step=0.05,
                                          label="Temperature độ dài (sửa đổi C: 0 = tất định, 1 = đúng phân bố đã học; "
                                                "mỗi lần đọc một nhịp hơi khác)",
                                          elem_id="dur_t", visible=engine.co_do_dai_flow)
                        khu_re = gr.Slider(0.0, 0.05, value=khu_re_chot(vocoder0), step=0.00025,
                                           label="Khử rè của HiFi-GAN (denoiser; tự đặt theo vocoder: tinh chỉnh 0,00025 = "
                                                 "mặc định Matcha, universal 0,02; lớn hơn: bớt rè, xì; quá lớn thì tiếng "
                                                 "mỏng, méo)",
                                           elem_id="khu_re", visible=any(n.startswith("hifigan") for n in engine.vocoder_names))
                        loc_cao = gr.Checkbox(value=False, elem_id="loc_cao",
                                              label="Cắt phần trên 8 kHz (mel chỉ có tới 8 kHz, phần trên vocoder tự "
                                                    "đoán; bớt rè nhưng tiếng hơi tối hơn)")
                    button = gr.Button("Đọc", variant="primary")
            out_audio = gr.Audio(label="Kết quả", type="numpy", show_download_button=True)
            out_info = gr.Markdown()
            button.click(synthesize, [text, voice, vocoder, speed, temperature, steps, che_do, am_file, cfg_w, cfg_kieu,
                                      dur_t, khu_re, loc_cao], [out_audio, out_info])
            # đổi chế độ -> vocoder gợi ý (zero-shot: universal) và cách sinh gợi ý (zero-shot: T 1,0, CFG w 2 mu_tb);
            # đổi vocoder -> mức khử rè đã chốt của vocoder đó. Vẫn chỉnh tay được sau đó.
            che_do.change(vocoder_goi_y, che_do, vocoder)
            che_do.change(sinh_goi_y, che_do, [temperature, cfg_w, cfg_kieu])
            vocoder.change(khu_re_chot, vocoder, khu_re)

        with gr.Tab("So sánh giọng"):
            gr.Markdown("Cùng một văn bản, đọc bằng mọi giọng để nghe khác biệt về âm sắc và cách đọc. "
                        "Vocoder, tốc độ và phần nâng cao lấy theo tab Sinh giọng.")
            cmp_text = gr.Textbox(label="Văn bản", lines=4, value=EXAMPLES[3], elem_id="cmp_text")
            cmp_button = gr.Button("Đọc bằng tất cả giọng", variant="primary")
            cmp_audio = [gr.Audio(label=v["label"], type="numpy", show_download_button=True) for v in voices]
            cmp_button.click(compare, [cmp_text, vocoder, speed, temperature, steps, che_do, cfg_w, cfg_kieu, dur_t,
                                       khu_re, loc_cao], cmp_audio)

        if len(engine.vocoder_names) > 1:
            with gr.Tab("So sánh vocoder"):
                gr.Markdown("Cùng văn bản, cùng giọng, cùng mel do Matcha sinh ra; chỉ khác vocoder biến mel thành sóng âm. "
                            "Giọng, tốc độ và phần nâng cao lấy theo tab Sinh giọng; riêng khử rè thì mỗi HiFi-GAN dùng "
                            "mức đã chốt của nó (tinh chỉnh 0,00025, universal 0,02). Mỗi lần bấm Matcha sinh mel lại "
                            "từ nhiễu ngẫu nhiên, nên hai bản có thể lệch nhau chút ít về nhịp.")
                voc_text = gr.Textbox(label="Văn bản", lines=4, value=EXAMPLES[1], elem_id="voc_text")
                voc_button = gr.Button("Đọc bằng từng vocoder", variant="primary")
                voc_audio = [gr.Audio(label=VOCODER_LABELS.get(n, n), type="numpy", show_download_button=True)
                             for n in engine.vocoder_names]
                voc_button.click(compare_vocoders, [voc_text, voice, speed, temperature, steps, che_do, am_file, cfg_w,
                                                    cfg_kieu, dur_t, khu_re, loc_cao], voc_audio)

        gr.Markdown(
            "---\n*Chỉ phục vụ nghiên cứu học thuật phi thương mại. Nhãn giọng được ẩn danh; không dùng để giả mạo "
            "danh tính hay tạo nội dung sai lệch (docs/ETHICS.md).*")
    return app


def main():
    for s in (sys.stdout, sys.stderr):    # Windows: ống dẫn mặc định cp1252, không in được tiếng Việt
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="Checkpoint Matcha (bản đầy đủ hoặc _slim)")
    ap.add_argument("--speakers", default="vi_tts/matcha_prep/speakers.tsv")
    ap.add_argument("--ids", default=None,
                    help="Chọn giọng theo ID thay cho trang_thai = dang_dung, ví dụ 0-4,6 (mọi giọng của experiment=da_giong)")
    ap.add_argument("--chi-dau-cham", action="store_true",
                    help="Bỏ , ; : và đổi ! ? thành . trong IPA — cho checkpoint train trên transcript không dấu câu "
                         "(da_giong: xem dòng 'dấu câu trong IPA train' của report.txt)")
    ap.add_argument("--frontend-dir", default="vi_tts/matcha_prep", help="Thư mục chứa vi_frontend.py")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng truy cập")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Tạo link công khai tạm thời của Gradio (cân nhắc docs/ETHICS.md)")
    ap.add_argument("--temperature", type=float, default=0.667,
                    help="Giá trị khởi đầu của thanh Temperature (v2: 0.3 rõ chữ nhất trên val)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--fake", action="store_true", help="Không nạp model, chỉ xem giao diện")
    ap.add_argument("--vocoders", default="bigvgan,hifigan",
                    help="Vocoder nạp sẵn, cách nhau dấu phẩy; cái đầu là mặc định (bigvgan, hifigan, hifigan_ft)")
    ap.add_argument("--hifigan-ft", default=None, metavar="G_FILE",
                    help="Bộ sinh HiFi-GAN đã tinh chỉnh (g_<bước> của tools_vi/train_hifigan.py): thêm vocoder hifigan_ft "
                         "và đặt làm mặc định (THUE_MAY.md mục 12)")
    ap.add_argument("--bigvgan-dir", default=str(Path(__file__).resolve().parents[1] / "third_party" / "BigVGAN"),
                    help="Thư mục code BigVGAN (git clone NVIDIA/BigVGAN @ 7d2b454)")
    ap.add_argument("--che-do", choices=["id", "id_audio", "audio"], default=None,
                    help="Chế độ hiện sẵn (mô hình lai): mặc định id_audio nếu checkpoint có nhánh audio mẫu, không thì id")
    ap.add_argument("--audio-mau", default=None, metavar="WAV", help="Audio mẫu điền sẵn cho chế độ audio")
    ap.add_argument("--tach-tung-cau", action="store_true",
                    help="Sinh riêng từng câu như trước 19/11/2026 (mặc định: gộp câu thành đoạn gần độ dài clip train)")
    ap.add_argument("--cfg-w", type=float, default=1.0, help="Giá trị ban đầu của thanh CFG w (sửa đổi B); 1 = tắt")
    ap.add_argument("--cach-do-dai", choices=["mau", "tb", "chan"], default="tb",
                    help="Giai đoạn A, P1: tb = K1 (trung bình 16 mẫu độ dài, cấu hình web chốt 25/11/2026), mau = K0 "
                         "(như trước), chan = K2 (chặn ngừng)")
    ap.add_argument("--dem-cau-ngan", action="store_true",
                    help="Đoạn dưới 60 ký tự được sinh kèm câu đệm cố định rồi cắt (giai đoạn A, P1)")
    ap.add_argument("--seed", type=int, default=None, help="Seed cố định: cùng văn bản cho cùng kết quả")
    ap.add_argument("--cfg-kieu", choices=[v for _, v in CFG_NHANH], default=None,
                    help="Nhánh không điều kiện ban đầu: giong, tat_ca, mu_tb; mặc định giong nếu checkpoint có nhánh "
                         "audio mẫu, không thì mu_tb (chỉ kiểu này dùng được)")
    args = ap.parse_args()
    if not args.fake and not args.ckpt:
        ap.error("cần --ckpt (hoặc --fake để chỉ xem giao diện)")
    if not 1.0 <= args.cfg_w <= 4.0:
        ap.error(f"--cfg-w {args.cfg_w}: thanh CFG w trên giao diện chỉ từ 1 đến 4")

    sys.path.insert(0, str(Path(args.frontend_dir).resolve()))
    import vi_frontend  # noqa: E402

    print(f"[INFO] espeak-ng {vi_frontend.espeak_version()}")
    voices = load_voices(args.speakers, parse_ids(args.ids) if args.ids else None)
    names = [n.strip() for n in args.vocoders.split(",") if n.strip()]
    if args.hifigan_ft and "hifigan_ft" not in names:
        names = ["hifigan_ft"] + names
    if "hifigan_ft" in names and not args.hifigan_ft:
        ap.error("vocoder hifigan_ft cần --hifigan-ft <g_...>")
    engine = FakeEngine() if args.fake else Engine(args.ckpt, args.cpu, names, args.bigvgan_dir, args.hifigan_ft)
    print(f"[INFO] {engine.label} | vocoder: {engine.vocoder_names} | giọng: {[v['label'] for v in voices]}")
    if args.che_do in ("id_audio", "audio") and not engine.co_audio_mau:
        ap.error(f"--che-do {args.che_do}: checkpoint không có nhánh audio mẫu")
    if args.cfg_kieu is None:
        args.cfg_kieu = "giong" if engine.co_audio_mau else "mu_tb"
    if args.cfg_kieu != "mu_tb" and not engine.co_audio_mau:
        ap.error(f"--cfg-kieu {args.cfg_kieu}: checkpoint không có nhánh audio mẫu, chỉ dùng được mu_tb")
    build_app(engine, voices, vi_frontend, args.chi_dau_cham, args.temperature, args.che_do,
              args.audio_mau, args.cfg_w, args.cfg_kieu, gop_cau=not args.tach_tung_cau, cach_do_dai=args.cach_do_dai,
              dem_cau_ngan=args.dem_cau_ngan, seed=args.seed).queue(
        default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

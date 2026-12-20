# -*- coding: utf-8 -*-
"""
Callback Lightning: nạp CHỈ trọng số từ một checkpoint khi bắt đầu train (optimizer và bộ đếm epoch mới).

Dùng khi THÊM GIỌNG vào một model đã train (finetune trên dữ liệu mới), thay cho ckpt_path. Khai báo trong experiment:
    callbacks:
      init_weights:
        _target_: tools_vi.init_weights.InitWeights
        ckpt_path: logs/da_giong/checkpoints/checkpoint_epoch=XXX.ckpt
  - ckpt_path là resume đầy đủ: khôi phục cả vòng lặp epoch. Checkpoint mốc được ghi ngay sau validation, TRƯỚC khi
    epoch khép lại, nên resume trên bộ dữ liệu khác kích thước làm vòng lặp tính sai tiến độ.
  - Ở đây: optimizer Adam mới, epoch đếm lại từ 0, log và checkpoint ghi vào thư mục của lần chạy mới.

Thứ tự trong Lightning 2.4.0 Trainer._run (đã đọc mã nguồn): strategy.setup (tạo optimizer) -> on_fit_start ->
sanity check -> vòng train. load_state_dict chép giá trị vào đúng các tensor tham số, nên optimizer vẫn trỏ đúng.
Mọi khóa và kích thước phải khớp; lệch là dừng ngay, không nạp một phần. Bốn ngoại lệ:
  - Tăng n_spks (vượt 16 khi thêm nhiều giọng). Với n_spks > 1, n_spks chỉ quyết định số hàng của spk_emb
    (matcha_tts.py:52-53) — encoder/decoder giữ nguyên kích thước — nên chép các hàng cũ vào đầu bảng mới, hàng mới giữ
    khởi tạo ngẫu nhiên N(0, 1) của nn.Embedding (cùng thang với các hàng chưa train trong checkpoint).
  - Sửa đổi A (model.giong_moi_khoi.bat, CODE_MO_HINH_LAI.md bước 12) khi checkpoint là mô hình nền chưa có A: chỉ được
    thiếu ĐỦ các tensor của MLP vector giọng (TIEN_TO_A), chúng giữ khởi tạo của mô hình; lớp cuối phải bằng 0 để mô
    hình bắt đầu y hệt mô hình nền (kiểm ngay, sai là dừng). Checkpoint đã có A (tinh chỉnh tiếp) thì nạp đủ như thường.
  - Sửa đổi C (model.do_dai.kieu = flow, bước 13) khi checkpoint dùng bộ độ dài tất định (mô hình nền): chỉ được thiếu ĐỦ
    các tensor của bộ flow (TIEN_TO_C, học từ đầu) và thừa các tensor của bộ tất định (TIEN_TO_C_CU, bỏ đi). Checkpoint
    đã có C (bộ flow đã train trên mô hình nền đóng băng, hoặc tinh chỉnh tiếp) thì nạp đủ như thường.
  - 2b (model.nhan_2b.bat, docs/KE_HOACH_KHOA_LUAN.md mục 3.7) khi checkpoint chưa có 2b (v1 `ct_abc`): chỉ được thiếu ĐỦ các
    tensor của lớp chiếu nhãn (TIEN_TO_2B); chúng phải bằng 0 (kiểm, sai là dừng) nên mô hình bắt đầu y hệt checkpoint.
  - H1 (model.tien_to.bat, docs/KE_HOACH_KHOA_LUAN.md mục 3.8) khi checkpoint chưa có kênh mel cho sẵn: hai trọng số conv đầu
    vào của khối resnet đầu tiên (KHOA_H1) có ít hơn đúng n_feats kênh vào; chép phần cũ vào các kênh đầu, kênh mới bằng 0
    (kiểm sau khi nạp), nên mô hình bắt đầu y hệt checkpoint. Checkpoint đã có H1 thì nạp đủ như thường.

  - Bước 2, vector người nói (model.vector_ngoai.bat, docs/KE_HOACH_KHOA_LUAN.md mục 3.8.4) khi checkpoint chưa có: chỉ được
    thiếu ĐỦ tensor của lớp chiếu (TIEN_TO_SV); lớp phải bằng 0 (kiểm, sai là dừng) nên mô hình bắt đầu y hệt checkpoint.
  - Bước Z3, loss căn chỉnh giọng (model.tla_sa.bat, mục 3.8.4) khi checkpoint chưa có: chỉ được thiếu ĐỦ tensor của đầu
    TLA-SA (TIEN_TO_TLA), chúng giữ khởi tạo. Đầu này chỉ dùng khi train, không đi vào đường sinh, nên đầu ra của mô hình
    lúc bắt đầu vẫn y hệt checkpoint. Ngược lại, checkpoint có đầu TLA-SA (nhánh S) nạp vào mô hình không bật nó (pho_nen_c_z3,
    ct_abc_z3): bỏ đủ các tensor đó, các tensor còn lại phải khớp như thường.
Khởi tạo hàng ID (hang_id, tùy chọn; docs/KE_HOACH_KHOA_LUAN.md mục 3.7 P3 và mục 4.4): sau khi nạp, hàng đích của spk_emb
lấy giá trị một hàng nguồn (chép) hoặc trung bình nhiều hàng nguồn (tâm một nhóm), đọc từ bảng của checkpoint nên thứ tự
không quan trọng. Dùng khi tách một giọng thành ID mới theo bộ thu, hoặc thêm giọng mới:
    init_weights:
      ckpt_path: ...
      hang_id: {7: [1], 8: [2]}          # P3: hong_nhung tập 1–4 -> 7 chép hàng 1; manh_tuan Đàn Hương -> 8 chép hàng 2
      # hang_id: {9: [0, 2]}             # giọng mới 9 = tâm của hàng 0 và 2
Không đặt hang_id thì y hệt bản cũ. Resume thì bỏ qua như phần nạp (hàng đã học nằm sẵn trong checkpoint resume).
"""
from collections.abc import Mapping
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback


def chuan_hang_id(hang_id) -> dict[int, list[int]]:
    """{đích: [nguồn, ...]} từ dict/DictConfig (giá trị là một số hoặc danh sách). Đích không được là nguồn."""
    if not hang_id:
        return {}
    if not isinstance(hang_id, Mapping) and not hasattr(hang_id, "items"):
        raise TypeError(f"[InitWeights] hang_id phải là dict {{đích: [nguồn]}}, có {hang_id!r}")
    out = {}
    for dich, nguon in hang_id.items():
        ds = [int(nguon)] if isinstance(nguon, (int, str)) else [int(k) for k in nguon]
        if not ds:
            raise ValueError(f"[InitWeights] hang_id: hàng {dich} không có hàng nguồn")
        out[int(dich)] = ds
    chung = set(out) & {k for ds in out.values() for k in ds}
    if chung:
        raise ValueError(f"[InitWeights] hang_id: hàng {sorted(chung)} vừa là đích vừa là nguồn")
    return out


def dat_hang_id(spk_emb: torch.nn.Embedding, bang_goc: torch.Tensor, hang_id: dict[int, list[int]],
                id_rong: int | None = None) -> list[str]:
    """Ghi hàng đích của spk_emb = trung bình các hàng nguồn của bang_goc (bảng của checkpoint, không đổi). -> mô tả."""
    w = spk_emb.weight
    n = w.shape[0]
    for dich, ds in hang_id.items():
        sai = [k for k in [dich, *ds] if not 0 <= k < n]
        if sai:
            raise ValueError(f"[InitWeights] hang_id: hàng {sai} ngoài bảng ID {n} hàng")
        if id_rong is not None and id_rong in [dich, *ds]:
            raise ValueError(f"[InitWeights] hang_id: không chép vào hay từ ID rỗng {id_rong}")
    mo_ta = []
    with torch.no_grad():
        for dich, ds in hang_id.items():
            w[dich] = bang_goc[ds].to(dtype=torch.float64).mean(0).to(dtype=w.dtype, device=w.device)
            mo_ta.append(f"{dich} = {'hàng ' + str(ds[0]) if len(ds) == 1 else 'trung bình hàng ' + str(ds)}")
    return mo_ta

TIEN_TO_A = "decoder.estimator.giong_mlp."  # tensor của sửa đổi A (Decoder.giong_mlp)
TIEN_TO_C = "encoder.proj_w_flow."          # bộ độ dài flow của sửa đổi C (TextEncoder.proj_w_flow)
TIEN_TO_C_CU = "encoder.proj_w."            # bộ độ dài tất định (TextEncoder.proj_w): mô hình có C không có
TIEN_TO_2B = "encoder.nhan_2b_proj."        # lớp chiếu nhãn của 2b (TextEncoder.nhan_2b_proj)
TIEN_TO_SV = "vector_ngoai_proj."           # lớp chiếu vector người nói của bước 2 (MatchaTTS.vector_ngoai_proj)
TIEN_TO_TLA = "tla."                         # đầu loss căn chỉnh giọng của bước Z3 (MatchaTTS.tla), chỉ dùng khi train
# H1: hai conv nhận đầu vào [x, mu, spks, mel cho sẵn] của khối resnet đầu tiên (Decoder.down_blocks[0][0])
KHOA_H1 = ("decoder.estimator.down_blocks.0.0.block1.block.0.weight", "decoder.estimator.down_blocks.0.0.res_conv.weight")


def mo_rong_h1(state: dict, sd_moi: dict, pl_module) -> list[str]:
    """H1: nới các tensor KHOA_H1 của checkpoint (ít hơn n_feats kênh vào) bằng kênh 0 cho khớp mô hình. Sửa state tại chỗ,
    trả các khóa đã nới. Lệch kích thước kiểu khác là dừng."""
    nho = []
    for k in KHOA_H1:
        cu, moi = state.get(k), sd_moi.get(k)
        if cu is None or moi is None or tuple(cu.shape) == tuple(moi.shape):
            continue
        tt = getattr(pl_module, "tien_to_cfg", None)
        them = moi.shape[1] - cu.shape[1]
        if (tt is None or not tt.bat or cu.dim() != moi.dim() or them != pl_module.n_feats or cu.shape[0] != moi.shape[0]
                or tuple(cu.shape[2:]) != tuple(moi.shape[2:])):
            raise ValueError(f"[InitWeights] {k} {tuple(cu.shape)} -> {tuple(moi.shape)}: chỉ hỗ trợ thêm đúng n_feats kênh "
                             f"vào khi model.tien_to.bat (H1)")
        rong = torch.zeros(tuple(moi.shape), dtype=cu.dtype)
        rong[:, : cu.shape[1]] = cu
        state[k] = rong
        nho.append(k)
    return nho


class InitWeights(Callback):
    def __init__(self, ckpt_path: str, hang_id=None):
        super().__init__()
        self.ckpt_path = ckpt_path
        self.hang_id = chuan_hang_id(hang_id)

    def on_fit_start(self, trainer, pl_module):
        if trainer.ckpt_path:
            # Resume chính lần chạy này: Lightning đã khôi phục trọng số TRƯỚC on_fit_start (Trainer._run),
            # nạp checkpoint gốc lúc này sẽ âm thầm ghi đè mọi thứ đã học từ lúc finetune.
            print(f"[InitWeights] đang resume từ {trainer.ckpt_path} — bỏ qua nạp {self.ckpt_path}")
            return
        path = Path(self.ckpt_path).expanduser()  # config viết được ~/nen/... (experiment=pho_nen_c)
        if not path.is_file():
            raise FileNotFoundError(f"[InitWeights] không thấy checkpoint {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = dict(ckpt["state_dict"])
        old, new = state.get("spk_emb.weight"), pl_module.state_dict().get("spk_emb.weight")
        if old is not None and new is not None and old.shape != new.shape:
            if old.shape[1] != new.shape[1] or old.shape[0] > new.shape[0]:
                raise ValueError(f"[InitWeights] spk_emb {tuple(old.shape)} -> {tuple(new.shape)}: chỉ hỗ trợ TĂNG n_spks, "
                                 f"giữ nguyên spk_emb_dim")
            grown = new.detach().clone().cpu()
            grown[: old.shape[0]] = old
            state["spk_emb.weight"] = grown
            print(f"[InitWeights] n_spks {old.shape[0]} -> {new.shape[0]}: chép {old.shape[0]} hàng spk_emb cũ, "
                  f"hàng {old.shape[0]}..{new.shape[0] - 1} khởi tạo mới")
        sd_moi = pl_module.state_dict()
        bo_tla = [k for k in state if k.startswith(TIEN_TO_TLA)] if not any(
            k.startswith(TIEN_TO_TLA) for k in sd_moi) else []
        for k in bo_tla:  # bước Z3: đầu TLA-SA chỉ dùng khi train; mô hình đích không bật thì bỏ
            del state[k]
        if bo_tla:
            print(f"[InitWeights] bước Z3: bỏ {len(bo_tla)} tensor đầu TLA-SA của checkpoint (mô hình này không bật "
                  f"model.tla_sa; đầu đó không vào đường sinh)")
        h1 = mo_rong_h1(state, sd_moi, pl_module)
        bo = {ten: sorted(k for k in sd_moi if k.startswith(tt))
              for ten, tt in (("A", TIEN_TO_A), ("C", TIEN_TO_C), ("2b", TIEN_TO_2B), ("SV", TIEN_TO_SV),
                              ("TLA", TIEN_TO_TLA))}
        thieu, thua = (sorted(ds) for ds in pl_module.load_state_dict(state, strict=False))
        thieu_bo = {ten: [k for k in thieu if k in ks] for ten, ks in bo.items()}
        # strict=False chỉ để cho phép đúng các ngoại lệ ở đầu file; mọi lệch khác dừng như strict=True. Không khôi phục
        # các tensor đã chép: lần chạy này phải dừng hẳn.
        loi = [k for k in thieu if not any(k in ks for ks in bo.values())]          # thiếu khóa gốc
        loi += [k for ten, ks in thieu_bo.items() if ks and ks != bo[ten] for k in ks]  # thiếu một phần bộ A hoặc C
        bo_tat_dinh = [k for k in thua if k.startswith(TIEN_TO_C_CU)] if thieu_bo["C"] else []
        loi += [k for k in thua if k not in bo_tat_dinh]                           # thừa khóa
        if loi:
            raise RuntimeError(f"[InitWeights] khóa không khớp {path}: thiếu {thieu[:5]}, thừa {thua[:5]} (chỉ được thiếu "
                               f"đủ {len(bo['A'])} tensor của sửa đổi A, đủ {len(bo['2b'])} tensor của 2b, đủ "
                               f"{len(bo['SV'])} tensor lớp chiếu vector người nói, đủ {len(bo['TLA'])} tensor đầu TLA-SA, "
                               f"hoặc thay bộ độ dài tất định bằng đủ "
                               f"{len(bo['C'])} tensor bộ flow của sửa đổi C)")
        if thieu_bo["A"]:
            cuoi = pl_module.decoder.estimator.giong_mlp[-1]
            if cuoi.weight.abs().max().item() != 0 or cuoi.bias.abs().max().item() != 0:
                raise RuntimeError("[InitWeights] sửa đổi A: lớp cuối MLP vector giọng phải bằng 0 khi nạp mô hình nền")
            print(f"[InitWeights] sửa đổi A: checkpoint chưa có {len(thieu_bo['A'])} tensor MLP vector giọng, giữ khởi tạo "
                  f"(lớp cuối = 0, nên bắt đầu y hệt mô hình nền)")
        if thieu_bo["C"]:
            print(f"[InitWeights] sửa đổi C: bỏ {len(bo_tat_dinh)} tensor bộ độ dài tất định của checkpoint; bộ flow "
                  f"({len(thieu_bo['C'])} tensor) chưa có trong checkpoint nên học từ đầu")
        if h1:
            sd_sau = pl_module.state_dict()
            khong_0 = [k for k in h1 if sd_sau[k][:, -pl_module.n_feats:].abs().max().item() != 0]
            if khong_0:
                raise RuntimeError(f"[InitWeights] H1: kênh mel cho sẵn của {khong_0} phải bằng 0 sau khi nạp")
            print(f"[InitWeights] H1: checkpoint chưa có kênh mel cho sẵn; {len(h1)} conv đầu vào của decoder nới thêm "
                  f"{pl_module.n_feats} kênh bằng 0 (nên bắt đầu y hệt checkpoint)")
        if thieu_bo["2b"]:
            lop = pl_module.encoder.nhan_2b_proj
            if lop.weight.abs().max().item() != 0 or lop.bias.abs().max().item() != 0:
                raise RuntimeError("[InitWeights] 2b: lớp chiếu nhãn phải bằng 0 khi nạp checkpoint chưa có 2b")
            print(f"[InitWeights] 2b: checkpoint chưa có {len(thieu_bo['2b'])} tensor lớp chiếu nhãn, giữ khởi tạo 0 (nên "
                  f"bắt đầu y hệt checkpoint)")
        if thieu_bo["SV"]:
            if pl_module.vector_ngoai_proj.weight.abs().max().item() != 0:
                raise RuntimeError("[InitWeights] vector người nói: lớp chiếu phải bằng 0 khi nạp checkpoint chưa có nó")
            print("[InitWeights] vector người nói: checkpoint chưa có lớp chiếu, giữ khởi tạo 0 (nên bắt đầu y hệt "
                  "checkpoint)")
        if thieu_bo["TLA"]:
            print(f"[InitWeights] bước Z3: checkpoint chưa có {len(thieu_bo['TLA'])} tensor đầu TLA-SA, giữ khởi tạo (chỉ dùng "
                  f"khi train, đầu ra lúc bắt đầu y hệt checkpoint)")
        if self.hang_id:
            if getattr(pl_module, "spk_emb", None) is None or "spk_emb.weight" not in state:
                raise RuntimeError("[InitWeights] hang_id cần mô hình nhiều giọng (spk_emb) và checkpoint có spk_emb.weight")
            c = getattr(pl_module, "audio_mau_cfg", None)
            mo_ta = dat_hang_id(pl_module.spk_emb, state["spk_emb.weight"], self.hang_id,
                                c.id_rong if c is not None and c.bat else None)
            print(f"[InitWeights] khởi tạo hàng ID: {'; '.join(mo_ta)}")
        print(f"[InitWeights] đã nạp trọng số từ {path} (epoch {ckpt.get('epoch')}, step {ckpt.get('global_step')}); "
              f"optimizer và epoch bắt đầu mới")

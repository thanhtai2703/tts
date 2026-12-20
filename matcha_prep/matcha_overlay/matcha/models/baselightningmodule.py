"""
This is a base lightning module that can be used to train a model.
The benefit of this abstraction is that all the logic outside of model definition can be reused for different models.
"""
import inspect
from abc import ABC
from typing import Any, Dict

import torch
from lightning import LightningModule
from lightning.pytorch.utilities import grad_norm

from matcha import utils
from matcha.utils.utils import plot_tensor

log = utils.get_pylogger(__name__)


class BaseLightningClass(LightningModule, ABC):
    def update_data_statistics(self, data_statistics):
        if data_statistics is None:
            data_statistics = {
                "mel_mean": 0.0,
                "mel_std": 1.0,
            }

        self.register_buffer("mel_mean", torch.tensor(data_statistics["mel_mean"]))
        self.register_buffer("mel_std", torch.tensor(data_statistics["mel_std"]))

    def configure_optimizers(self) -> Any:
        # Overlay dự án: chỉ các tensor cần gradient (sửa đổi C, model.do_dai.chi_train đóng băng phần còn lại). Mô hình
        # không đóng băng gì thì danh sách y hệt self.parameters(), cùng thứ tự.
        optimizer = self.hparams.optimizer(params=[p for p in self.parameters() if p.requires_grad])
        if self.hparams.scheduler not in (None, {}):
            scheduler_args = {}
            # Manage last epoch for exponential schedulers
            if "last_epoch" in inspect.signature(self.hparams.scheduler.scheduler).parameters:
                if hasattr(self, "ckpt_loaded_epoch"):
                    current_epoch = self.ckpt_loaded_epoch - 1
                else:
                    current_epoch = -1

            scheduler_args.update({"optimizer": optimizer})
            scheduler = self.hparams.scheduler.scheduler(**scheduler_args)
            scheduler.last_epoch = current_epoch
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": self.hparams.scheduler.lightning_args.interval,
                    "frequency": self.hparams.scheduler.lightning_args.frequency,
                    "name": "learning_rate",
                },
            }

        return {"optimizer": optimizer}

    def get_losses(self, batch):
        x, x_lengths = batch["x"], batch["x_lengths"]
        y, y_lengths = batch["y"], batch["y_lengths"]
        spks = batch["spks"]
        # overlay dự án (docs/KE_HOACH_KHOA_LUAN.md mục 3.7, 3.8): audio mẫu ngoài của P3, nhãn 2b, mel cho sẵn của H1,
        # vector người nói và độ dài audio mẫu ngoài của bước 2; datamodule chỉ thêm các khóa này khi dùng tới, nên batch
        # dữ liệu cũ gọi forward y hệt mã gốc
        them = {k: batch[k] for k in ("audio_mau_ngoai", "co_ngoai", "nhan", "co_nhan", "tu", "tt_khung", "y_tt", "sv",
                                      "am_ngoai_len", "muc_tieu_giong")
                if batch.get(k) is not None}

        ra = self(
            x=x,
            x_lengths=x_lengths,
            y=y,
            y_lengths=y_lengths,
            spks=spks,
            out_size=self.out_size,
            durations=batch["durations"],
            **them,
        )
        dur_loss, prior_loss, diff_loss = ra[:3]
        # bước Z3 (model.tla_sa): forward trả thêm tla_loss khi batch có muc_tieu_giong (chỉ tập train)
        phu = {"tla_loss": ra[4]} if len(ra) > 4 else {}
        # Overlay dự án, sửa đổi C: loss của bộ độ dài flow (OT-CFM) không cùng thang với dur_loss (MSE trên log) nên
        # log dưới tên khác; chi_train (mô hình nền đóng băng) chỉ có loss độ dài.
        do_dai = getattr(self, "do_dai_cfg", None)
        if do_dai is not None and do_dai.flow:
            if do_dai.chi_train:
                return {"dur_flow_loss": dur_loss}
            return {"dur_flow_loss": dur_loss, "prior_loss": prior_loss, "diff_loss": diff_loss, **phu}
        return {
            "dur_loss": dur_loss,
            "prior_loss": prior_loss,
            "diff_loss": diff_loss,
            **phu,
        }

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        self.ckpt_loaded_epoch = checkpoint["epoch"]  # pylint: disable=attribute-defined-outside-init

    def training_step(self, batch: Any, batch_idx: int):
        loss_dict = self.get_losses(batch)
        self.log(
            "step",
            float(self.global_step),
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )

        for ten, gia_tri in loss_dict.items():  # overlay dự án: theo khóa của get_losses (sửa đổi C đổi tên, bớt khóa)
            self.log(
                f"sub_loss/train_{ten}",
                gia_tri,
                on_step=True,
                on_epoch=True,
                logger=True,
                sync_dist=True,
            )

        total_loss = sum(loss_dict.values())
        self.log(
            "loss/train",
            total_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            sync_dist=True,
        )

        return {"loss": total_loss, "log": loss_dict}

    def validation_step(self, batch: Any, batch_idx: int):
        loss_dict = self.get_losses(batch)
        for ten, gia_tri in loss_dict.items():  # overlay dự án: theo khóa của get_losses
            self.log(
                f"sub_loss/val_{ten}",
                gia_tri,
                on_step=True,
                on_epoch=True,
                logger=True,
                sync_dist=True,
            )

        total_loss = sum(loss_dict.values())
        self.log(
            "loss/val",
            total_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            sync_dist=True,
        )

        return total_loss

    def on_validation_end(self) -> None:
        if self.trainer.is_global_zero:
            one_batch = next(iter(self.trainer.val_dataloaders))
            if self.current_epoch == 0:
                log.debug("Plotting original samples")
                for i in range(2):
                    y = one_batch["y"][i].unsqueeze(0).to(self.device)
                    self.logger.experiment.add_image(
                        f"original/{i}",
                        plot_tensor(y.squeeze().cpu()),
                        self.current_epoch,
                        dataformats="HWC",
                    )

            log.debug("Synthesising...")
            cfg_am = getattr(self, "audio_mau_cfg", None)  # overlay dự án (matcha_tts.CauHinhAudioMau)
            for i in range(2):
                x = one_batch["x"][i].unsqueeze(0).to(self.device)
                x_lengths = one_batch["x_lengths"][i].unsqueeze(0).to(self.device)
                spks = one_batch["spks"][i].unsqueeze(0).to(self.device) if one_batch["spks"] is not None else None
                kw = {}
                if cfg_am is not None and cfg_am.bat and int(one_batch["y_lengths"][i]) >= cfg_am.so_khung:
                    # Chế độ id_audio: ID của câu + audio mẫu là 3 s đầu của chính câu val (CODE_MO_HINH_LAI.md bước 4)
                    kw["audio_mau"] = one_batch["y"][i, :, : cfg_am.so_khung].unsqueeze(0).to(self.device)
                output = self.synthesise(x[:, :x_lengths], x_lengths, n_timesteps=10, spks=spks, **kw)
                y_enc, y_dec = output["encoder_outputs"], output["decoder_outputs"]
                attn = output["attn"]
                self.logger.experiment.add_image(
                    f"generated_enc/{i}",
                    plot_tensor(y_enc.squeeze().cpu()),
                    self.current_epoch,
                    dataformats="HWC",
                )
                self.logger.experiment.add_image(
                    f"generated_dec/{i}",
                    plot_tensor(y_dec.squeeze().cpu()),
                    self.current_epoch,
                    dataformats="HWC",
                )
                self.logger.experiment.add_image(
                    f"alignment/{i}",
                    plot_tensor(attn.squeeze().cpu()),
                    self.current_epoch,
                    dataformats="HWC",
                )

    def on_before_optimizer_step(self, optimizer):
        self.log_dict({f"grad_norm/{k}": v for k, v in grad_norm(self, norm_type=2).items()})

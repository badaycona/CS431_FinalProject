import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
import lightning as L
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

# Ensure repo root (/content/eomt) is on sys.path
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.vit import ViT
from extensions.fast_dataset import FastADE20KPanoptic
from extensions.eomt_full import (
    EoMTFull,
    MaskClassificationPanopticFull,
    load_coco_weights_strictly,
    run_sanity_gate,
)


def has_native_bf16(device: Optional[torch.device] = None) -> bool:
    """Chỉ bật bf16 trên GPU Ampere/Ada/Hopper trở lên (sm >= 8.0: L4, A100, H100).
    PyTorch 2.4+ trả is_bf16_supported()=True trên T4 (sm_75) qua giả lập phần mềm, gây lỗi cuDNN DepthwiseConv."""
    if not torch.cuda.is_available():
        return False
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda:0")
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 8 and torch.cuda.is_bf16_supported()


def find_valid_resume_ckpt(ckpt_dir: str) -> Optional[str]:
    for fname in ("last.ckpt", "last_backup.ckpt"):
        path = os.path.join(ckpt_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            _ = torch.load(path, map_location="cpu", weights_only=False)
            return path
        except Exception as e:
            print(f"[WARN] Checkpoint {path} bị lỗi ({e}), thử bản dự phòng...", flush=True)
    return None


def atomic_copy_to_drive(src_local: str, dst_drive: str, backup_drive: Optional[str] = None) -> float:
    """Copy nguyên tử qua file .tmp + xoay vòng backup để ngắt Colab giữa chừng không bao giờ hỏng file."""
    t0 = time.time()
    os.makedirs(os.path.dirname(dst_drive), exist_ok=True)
    tmp_drive = dst_drive + ".tmp"
    shutil.copy2(src_local, tmp_drive)
    if backup_drive and os.path.exists(dst_drive):
        tmp_bak = backup_drive + ".tmp"
        shutil.copy2(dst_drive, tmp_bak)
        os.replace(tmp_bak, backup_drive)
    os.replace(tmp_drive, dst_drive)
    return time.time() - t0


def probe_safe_batch_size(
    model: MaskClassificationPanopticFull,
    effective_bs: int,
    requested_mode: str,
    device: torch.device,
) -> Tuple[int, int]:
    """Auto-Batch Dry-Run Probe (CHẠY TRƯỚC torch.compile!):
    Thử 1 pha forward + backward trên từng mức batch phù hợp GPU (A100/L4/T4),
    chọn mức lớn nhất dùng < 85% VRAM mà không OOM để giữ nguyên effective_batch_size.
    """
    if str(requested_mode) != "auto":
        bs = int(requested_mode)
        if effective_bs % bs != 0:
            raise ValueError(f"effective_batch_size ({effective_bs}) phải chia hết cho batch_size ({bs})")
        return bs, effective_bs // bs

    if device.type != "cuda":
        bs = min(2, effective_bs)
        return bs, max(1, effective_bs // bs)

    total_vram = torch.cuda.get_device_properties(device).total_memory
    vram_gb = total_vram / (1024 ** 3)
    if vram_gb >= 38:
        candidates = [16, 8, 4]
    elif vram_gb >= 20:
        candidates = [16, 8, 4]
    else:
        candidates = [8, 4, 2]
    candidates = [b for b in candidates if b <= effective_bs and effective_bs % b == 0]
    if not candidates:
        candidates = [1]

    model_was_training = model.training
    model.to(device).train()
    orig_log = model.log
    model.log = lambda *a, **kw: None
    amp_dtype = torch.bfloat16 if has_native_bf16(device) else torch.float16
    H, W = model.img_size

    chosen_bs = candidates[-1]
    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            imgs = torch.randint(0, 256, (bs, 3, H, W), dtype=torch.uint8, device=device)
            # Mô phỏng mật độ nặng thực tế (~35 masks/ảnh gồm cả nhiều vật nhỏ) để kích hoạt đủ P2a+P2b+PointHead
            n_probe_masks = 35
            gt_m = torch.zeros((n_probe_masks, H, W), dtype=torch.bool, device=device)
            for mi in range(20):  # 20 vật nhỏ (<1024 px^2) kích hoạt P2a+P2b
                r0 = 16 + (mi // 5) * 32
                c0 = 16 + (mi % 5) * 32
                gt_m[mi, r0 : r0 + 16, c0 : c0 + 16] = True
            for mi in range(20, n_probe_masks):  # 15 vật vừa/lớn & stuff
                r0 = (mi - 20) * 35
                gt_m[mi, r0 : min(H, r0 + 180), 40 : min(W, 480)] = True
            lbls = torch.arange(n_probe_masks, dtype=torch.long, device=device) % 150
            crowds = torch.zeros(n_probe_masks, dtype=torch.bool, device=device)
            tgts = [
                {"masks": gt_m, "labels": lbls, "is_crowd": crowds}
                for _ in range(bs)
            ]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model.training_step((imgs, tgts), 0)
            loss.backward()
            peak = torch.cuda.max_memory_allocated(device)
            ratio = peak / float(total_vram)
            del imgs, gt_m, lbls, crowds, tgts, loss
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(
                f"[Auto-Batch Probe (35 masks/img)] batch={bs} OK | peak={peak/(1024**3):.2f}/{vram_gb:.1f} GB ({ratio*100:.1f}%)",
                flush=True,
            )
            if ratio < 0.78:
                chosen_bs = bs
                break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                model.log = orig_log
                raise
            print(f"[Auto-Batch Probe] batch={bs} OOM -> tự động lùi xuống mức an toàn hơn...", flush=True)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    model.log = orig_log
    model.train(model_was_training)
    torch.cuda.reset_peak_memory_stats(device)
    return chosen_bs, effective_bs // chosen_bs


class StageTimerCallback(Callback):
    """Tách 4 đồng hồ bền vững cộng dồn qua Auto-Resume + Log Realtime Step 1/5/10/20+ + Sync Checkpoint Nguyên Tử."""

    def __init__(
        self,
        run_dir: str,
        local_ckpt_dir: str,
        drive_ckpt_dir: str,
        max_epochs: int,
        setup_sec: float = 0.0,
        log_every_n_steps: int = 20,
    ):
        super().__init__()
        self.run_dir = run_dir
        self.local_ckpt_dir = local_ckpt_dir
        self.drive_ckpt_dir = drive_ckpt_dir
        self.max_epochs = max_epochs
        self.log_every_n_steps = log_every_n_steps

        self.timings_path = os.path.join(run_dir, "stage_timings.json")
        self.eta_path = os.path.join(run_dir, "eta_progress.json")
        self.log_path = os.path.join(run_dir, "train.log")

        if os.path.exists(self.timings_path):
            try:
                self.timings = json.load(open(self.timings_path, "r", encoding="utf-8"))
            except Exception:
                self.timings = {}
        else:
            self.timings = {}
        for k in ("setup_and_compile_sec", "train_pure_sec", "val_pure_sec", "ckpt_sync_sec"):
            self.timings.setdefault(k, 0.0)
        self.timings["setup_and_compile_sec"] += float(setup_sec)
        self._save_timings()

        self._last_eta: Dict[str, Any] = {}
        if os.path.exists(self.eta_path):
            try:
                self._last_eta = json.load(open(self.eta_path, "r", encoding="utf-8"))
            except Exception:
                self._last_eta = {}

        self._train_ep_t0: Optional[float] = None
        self._val_ep_t0: Optional[float] = None
        self._step_t0: Optional[float] = None
        self._last_log_t: float = time.time()
        self._last_logged_step: int = -1
        self._first_step_done: bool = False
        self._compile_t0: float = time.time()
        self._interrupted: bool = False
        self._synced_files: Dict[str, float] = {}

        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, signum, frame):
        self._interrupted = True
        self._emit(f"[SIGNAL {signum}] Nhận tín hiệu dừng -> đang đồng bộ an toàn checkpoint trước khi thoát...")

    def _emit(self, msg: str):
        print(msg, flush=True)
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:
            pass

    def _save_timings(self):
        tmp = self.timings_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({k: round(float(v), 2) for k, v in self.timings.items()}, f, indent=2)
        os.replace(tmp, self.timings_path)

    def _save_eta(self, updates: Dict[str, Any]):
        self._last_eta.update(updates)
        tmp = self.eta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._last_eta, f, indent=2)
        os.replace(tmp, self.eta_path)

    def sync_checkpoints_atomically(self):
        if not os.path.exists(self.local_ckpt_dir):
            return
        sync_sec = 0.0
        for fname in sorted(os.listdir(self.local_ckpt_dir)):
            if not fname.endswith(".ckpt"):
                continue
            src = os.path.join(self.local_ckpt_dir, fname)
            mtime = os.path.getmtime(src)
            if self._synced_files.get(fname) == mtime:
                continue
            dst = os.path.join(self.drive_ckpt_dir, fname)
            bak = os.path.join(self.drive_ckpt_dir, "last_backup.ckpt") if fname == "last.ckpt" else None
            sync_sec += atomic_copy_to_drive(src, dst, backup_drive=bak)
            self._synced_files[fname] = mtime
        if sync_sec > 0:
            self.timings["ckpt_sync_sec"] += sync_sec
            self._save_timings()

    def on_train_start(self, trainer, pl_module):
        self._compile_t0 = time.time()
        self._last_log_t = time.time()
        self._last_logged_step = int(trainer.global_step)
        self._emit(f"[TRAIN START] global_step={trainer.global_step} | max_epochs={self.max_epochs}")

    def on_train_epoch_start(self, trainer, pl_module):
        self._train_ep_t0 = time.time()
        self._last_log_t = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        gs = int(trainer.global_step)
        if gs <= 0 or gs == self._last_logged_step:
            return

        now = time.time()
        if not self._first_step_done:
            self._first_step_done = True
            compile_dt = now - self._compile_t0
            self.timings["setup_and_compile_sec"] += compile_dt
            self._save_timings()
            self._emit(f"[Step {gs} done - torch.compile/warmup hoàn tất trong {compile_dt:.1f}s]")
            self._last_log_t = now
            self._last_logged_step = gs
            return

        should_log = (gs in (5, 10)) or (gs % self.log_every_n_steps == 0)
        if not should_log:
            return

        dt = max(1e-6, now - self._last_log_t)
        d_steps = max(1, gs - self._last_logged_step)
        speed = d_steps / dt
        self._last_log_t = now
        self._last_logged_step = gs

        total_steps = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        rem_steps = max(0, total_steps - gs)
        eta_sec = rem_steps / max(speed, 1e-6) if total_steps > 0 else 0.0
        pct = (gs / total_steps * 100.0) if total_steps > 0 else 0.0
        loss_val = (
            float(outputs["loss"].detach())
            if isinstance(outputs, dict) and "loss" in outputs
            else (float(outputs.detach()) if torch.is_tensor(outputs) else 0.0)
        )
        vram_gb = (
            torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        )
        vram_rsv_gb = (
            torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        )
        active_layers = float(trainer.callback_metrics.get("train/active_layers", 1.0))

        self._save_eta(
            {
                "epoch": int(trainer.current_epoch) + 1,
                "total_epochs": self.max_epochs,
                "step": gs,
                "total_steps": total_steps,
                "progress_pct": round(pct, 2),
                "loss": round(loss_val, 4),
                "steps_per_sec": round(speed, 3),
                "eta_sec": round(eta_sec, 1),
                "eta_min": round(eta_sec / 60.0, 1),
                "vram_gb": round(vram_gb, 2),
                "vram_rsv_gb": round(vram_rsv_gb, 2),
                "active_layers": int(active_layers),
                "train_pure_sec": round(self.timings["train_pure_sec"], 1),
                "val_pure_sec": round(self.timings["val_pure_sec"], 1),
            }
        )
        self._emit(
            f"[EP {int(trainer.current_epoch)+1:02d}/{self.max_epochs} | Step {gs}/{total_steps} ({pct:.1f}%)] "
            f"loss={loss_val:.3f} | layers={int(active_layers)} | {speed:.2f} step/s | "
            f"VRAM_peak={vram_gb:.1f}GB (rsv={vram_rsv_gb:.1f}GB) | ETA={eta_sec/60:.1f}m"
        )
        # Đồng bộ checkpoint bước định kỳ nếu ModelCheckpoint vừa ghi mới
        self.sync_checkpoints_atomically()
        if self._interrupted:
            trainer.should_stop = True

    def on_train_epoch_end(self, trainer, pl_module):
        if self._train_ep_t0 is not None:
            self.timings["train_pure_sec"] += max(0.0, time.time() - self._train_ep_t0)
            self._train_ep_t0 = None
            self._save_timings()
        self.sync_checkpoints_atomically()

    def on_validation_start(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._val_ep_t0 = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        val_dt = max(0.0, time.time() - self._val_ep_t0) if self._val_ep_t0 is not None else 0.0
        self._val_ep_t0 = None
        self.timings["val_pure_sec"] += val_dt
        self._save_timings()

        m = trainer.callback_metrics
        ep_done = min(self.max_epochs, int(trainer.current_epoch) + 1)
        row = {
            "epoch": ep_done,
            "step": int(trainer.global_step),
            "pq_all": float(m.get("metrics/val_pq_all", 0.0)) * 100.0,
            "pq_small": float(m.get("metrics/val_pq_things_small", 0.0)) * 100.0,
            "sq_small": float(m.get("metrics/val_sq_things_small", 0.0)) * 100.0,
            "rq_small": float(m.get("metrics/val_rq_things_small", 0.0)) * 100.0,
            "pq_th": float(m.get("metrics/val_pq_things", 0.0)) * 100.0,
            "pq_st": float(m.get("metrics/val_pq_stuff", 0.0)) * 100.0,
            "miou": float(m.get("metrics/val_miou_from_panoptic", 0.0)) * 100.0,
            "attn_mask_probs": [round(float(p), 3) for p in pl_module.network.attn_mask_probs.detach().cpu().tolist()],
            "train_pure_sec": round(self.timings["train_pure_sec"], 1),
            "val_pure_sec": round(self.timings["val_pure_sec"], 1),
            "val_ep_sec": round(val_dt, 1),
        }
        with open(os.path.join(self.run_dir, "metrics.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if ep_done == 12:
            ep12_local = os.path.join(self.local_ckpt_dir, "epoch12.ckpt")
            trainer.save_checkpoint(ep12_local)
            self.timings["ckpt_sync_sec"] += atomic_copy_to_drive(
                ep12_local, os.path.join(self.drive_ckpt_dir, "epoch12.ckpt")
            )
            self._save_timings()

        self._save_eta(
            {
                "epoch": ep_done,
                "step": row["step"],
                "pq_all": round(row["pq_all"], 2),
                "pq_small": round(row["pq_small"], 2),
                "train_pure_sec": row["train_pure_sec"],
                "val_pure_sec": row["val_pure_sec"],
            }
        )
        self._emit(
            f">>> [VAL EP {ep_done:02d}/{self.max_epochs} ({val_dt:.1f}s)] "
            f"PQ={row['pq_all']:.2f} | PQ_small={row['pq_small']:.2f} "
            f"(SQ={row['sq_small']:.1f}, RQ={row['rq_small']:.1f}) | "
            f"PQ_th={row['pq_th']:.2f} | PQ_st={row['pq_st']:.2f} | mIoU={row['miou']:.2f} | "
            f"TrainRong={self.timings['train_pure_sec']/60:.1f}m | ValRong={self.timings['val_pure_sec']/60:.1f}m"
        )

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.sync_checkpoints_atomically()


class AdaptiveValScheduleCallback(L.Callback):
    """Custom lịch validation: đầu train val thưa (mỗi early_every epoch), cuối train val mọi epoch."""

    def __init__(self, early_every: int = 3, dense_from_epoch: int = 26):
        super().__init__()
        self.early_every = max(1, int(early_every))
        self.dense_from_epoch = max(1, int(dense_from_epoch))

    def on_train_epoch_start(self, trainer, pl_module):
        ep_1idx = int(trainer.current_epoch) + 1
        trainer.check_val_every_n_epoch = 1 if ep_1idx >= self.dense_from_epoch else self.early_every


def run_training(run_dir: str, data_dir: str, coco_ckpt: Optional[str] = None):
    t_setup0 = time.time()
    with open(os.path.join(run_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    torch.set_float32_matmul_precision("high")
    L.seed_everything(cfg["seed"], workers=True)
    comp = cfg["components"]
    train_cfg = cfg.setdefault("training", {})

    # Read v3/v4 config keys cleanly across top-level cfg, cfg['training'], and cfg['components']
    def _pick_cfg(key: str, default: Any):
        if key in cfg:
            return cfg[key]
        if key in train_cfg:
            return train_cfg[key]
        if key in comp:
            return comp[key]
        return default

    refiner_v3 = bool(_pick_cfg("refiner_v3", True))
    refiner_mode = str(_pick_cfg("refiner_mode", "upsampler" if refiner_v3 else "pointrend_v2"))
    p3_panoptic_aux = bool(_pick_cfg("p3_panoptic_aux", True))
    use_mask_pool = bool(_pick_cfg("use_mask_pool", False))
    p2_adaptive_density = bool(_pick_cfg("p2_adaptive_density", True))
    small_ce_weight = float(_pick_cfg("small_ce_weight", 1.3))
    balanced_point_sampling = bool(_pick_cfg("balanced_point_sampling", True))
    color_jitter_on_gpu = bool(_pick_cfg("color_jitter_on_gpu", True))
    pan_cache_dir = _pick_cfg("pan_cache_dir", None)
    gradient_clip_val = float(_pick_cfg("gradient_clip_val", 0.1))
    adamw_eps = float(_pick_cfg("adamw_eps", 1e-9))
    head_lr_mult = float(_pick_cfg("head_lr_mult", 2.0))
    separate_no_decay = bool(_pick_cfg("separate_no_decay", True))
    default_pt_coef = 0.5 if refiner_mode == "upsampler" else (2.0 if refiner_v3 else 1.0)
    point_coefficient = float(_pick_cfg("point_coefficient", default_pt_coef))
    effective_point_coeff = point_coefficient if comp["pointrend_refiner"] else 0.0

    # Persist resolved v3 flags back to config.json so eval_suite.py reads them reliably
    comp.update(
        {
            "refiner_v3": refiner_v3,
            "refiner_mode": refiner_mode,
            "p3_panoptic_aux": p3_panoptic_aux,
            "use_mask_pool": use_mask_pool,
            "p2_adaptive_density": p2_adaptive_density,
            "small_ce_weight": small_ce_weight,
            "balanced_point_sampling": balanced_point_sampling,
            "point_coefficient": effective_point_coeff,
        }
    )
    train_cfg.update(
        {
            "color_jitter_on_gpu": color_jitter_on_gpu,
            "pan_cache_dir": pan_cache_dir,
            "gradient_clip_val": gradient_clip_val,
            "adamw_eps": adamw_eps,
            "head_lr_mult": head_lr_mult,
            "separate_no_decay": separate_no_decay,
        }
    )
    cfg_path = os.path.join(run_dir, "config.json")
    cfg_tmp = cfg_path + ".tmp"
    with open(cfg_tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(cfg_tmp, cfg_path)

    with open(os.path.join(_REPO_ROOT, "configs/dinov2/ade20k/panoptic/eomt_large_640.yaml"), "r") as f:
        stuff_classes = yaml.safe_load(f)["data"]["init_args"]["stuff_classes"]

    if bool(cfg.get("run_sanity_gate", True)) and not bool(cfg.get("skip_sanity_gate", False)):
        run_sanity_gate(_REPO_ROOT, stuff_classes)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eff_bs = int(cfg["effective_batch_size"])
    is_setting_b = cfg["attn_setting"] == "B_masked_anneal"

    # Build temporary DataModule to read exact n_train cleanly
    data = FastADE20KPanoptic(
        path=data_dir,
        stuff_classes=stuff_classes,
        img_size=(640, 640),
        batch_size=int(cfg.get("batch_size", 8)),
        num_workers=int(cfg.get("num_workers", 4)),
        adaptive_min_scale=bool(cfg.get("adaptive_min_scale", True)),
        color_jitter_on_gpu=color_jitter_on_gpu,
        pan_cache_dir=pan_cache_dir,
    )
    data.setup("fit")
    n_train = len(data.train_dataset)
    # Lock steps_per_ep strictly by effective_batch_size so annealing stays identical across T4/L4/A100 resumes
    steps_per_ep = max(1, n_train // eff_bs)
    total_steps = steps_per_ep * int(cfg["max_epochs"])

    a_starts = [int(round(total_steps * f)) for f in (1.0 / 6.0, 2.5 / 6.0, 4.0 / 6.0)] if is_setting_b else None
    a_ends = [int(round(total_steps * f)) for f in (2.0 / 6.0, 3.5 / 6.0, 5.0 / 6.0)] if is_setting_b else None
    warmup = [500, 1000] if total_steps > 3000 else [max(10, total_steps // 10), max(20, total_steps // 5)]

    encoder = ViT(backbone_name="vit_small_patch14_reg4_dinov2", img_size=(640, 640), ckpt_path="skip")
    net = EoMTFull(
        encoder=encoder,
        num_classes=150,
        num_q=200,
        num_blocks=3,
        masked_attn_enabled=is_setting_b,
        use_vit_fusion=comp["vit_fusion"],
        use_p1=comp["image_guide_p1"],
        use_pointrend=comp["pointrend_refiner"],
        use_p3=comp["p3_dense_sem"],
        freeze_l1=cfg["freeze_l1"],
        refiner_keep_thresh=comp.get("refiner_keep_thresh", 0.80),
        eval_refiner=False,
        eval_last_layer_only=cfg.get("eval_last_layer_only", True),
        skip_dead_aux_loss=cfg.get("skip_dead_aux_loss", True),
        refiner_v3=refiner_v3,
        refiner_mode=refiner_mode,
        p3_panoptic_aux=p3_panoptic_aux,
        use_mask_pool=use_mask_pool,
        stuff_classes=stuff_classes,
    )
    model = MaskClassificationPanopticFull(
        network=net,
        img_size=(640, 640),
        num_classes=150,
        stuff_classes=stuff_classes,
        attn_mask_annealing_enabled=is_setting_b,
        attn_mask_annealing_start_steps=a_starts,
        attn_mask_annealing_end_steps=a_ends,
        lr=cfg["lr"],
        llrd=cfg["llrd"],
        weight_decay=cfg["weight_decay"],
        poly_power=cfg["poly_power"],
        warmup_steps=warmup,
        ckpt_path=None,
        load_ckpt_class_head=False,
        p2_small_sampling=comp["p2_small_sampling"],
        p2b_matcher_sampling=comp.get("p2b_matcher_sampling", True),
        p2_ratio=comp["p2_ratio"],
        p2_area_thresh=comp["p2_area_thresh"],
        p2_area_weight=comp["p2_area_weight"],
        p2_adaptive_density=p2_adaptive_density,
        small_ce_weight=small_ce_weight,
        balanced_point_sampling=balanced_point_sampling,
        point_coefficient=effective_point_coeff,
        point_num_points=2048,
        p3_dense_sem=comp["p3_dense_sem"],
        p3_sem_weight=comp["p3_sem_weight"],
        p3_sem_decay=comp.get("p3_sem_decay", True),
        p3_panoptic_aux=p3_panoptic_aux,
        use_mask_pool=use_mask_pool,
        color_jitter_on_gpu=color_jitter_on_gpu,
        head_lr_mult=head_lr_mult,
        adamw_eps=adamw_eps,
        separate_no_decay=separate_no_decay,
        eval_last_layer_only=cfg.get("eval_last_layer_only", True),
    )

    drive_ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(drive_ckpt_dir, exist_ok=True)
    local_base = "/content/local_ckpts" if os.path.exists("/content") else os.path.join(run_dir, "_local_tmp")
    local_ckpt_dir = os.path.join(local_base, cfg.get("exp_id", "run"))
    os.makedirs(local_ckpt_dir, exist_ok=True)

    resume_ckpt = find_valid_resume_ckpt(drive_ckpt_dir)
    if resume_ckpt is not None:
        print(f"[Resume] Phát hiện checkpoint hợp lệ -> Auto-resume từ: {resume_ckpt}", flush=True)
    elif coco_ckpt:
        load_coco_weights_strictly(model, coco_ckpt, is_setting_b=is_setting_b)

    # Auto-Batch Dry-Run Probe BEFORE torch.compile!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs, accum = probe_safe_batch_size(model, eff_bs, cfg.get("batch_size_mode", "auto"), dev)
    data.dataloader_kwargs["batch_size"] = bs
    config_msg = (
        f"[Config Final] n_train={n_train:,} | batch={bs} x accum={accum} (eff={eff_bs}) | "
        f"steps/ep={steps_per_ep} | total_steps={total_steps:,} | Setting={cfg['attn_setting']} | "
        f"refiner_mode={refiner_mode} | pt_coef={effective_point_coeff} | p3_pan={p3_panoptic_aux} | p3_w={comp['p3_sem_weight']} | "
        f"mask_pool={use_mask_pool} | clip={gradient_clip_val} | head_lr_mult={head_lr_mult} | "
        f"gpu_jitter={color_jitter_on_gpu} | pan_cache={pan_cache_dir}"
    )

    if cfg.get("use_torch_compile", True) and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(dev)
        if major >= 8:
            torch._dynamo.config.capture_scalar_outputs = True
            torch._dynamo.config.suppress_errors = True
            torch._dynamo.config.cache_size_limit = 16
            print(f"[TorchCompile] Enabling model.network.compile() on sm_{major}{minor}...", flush=True)
            model.network.compile()
        else:
            print(f"[TorchCompile] Tự động bỏ qua trên GPU sm_{major}{minor} (T4/Volta/Turing) để tránh lỗi Inductor/cuDNN.", flush=True)

    setup_sec = time.time() - t_setup0
    timer_cb = StageTimerCallback(
        run_dir=run_dir,
        local_ckpt_dir=local_ckpt_dir,
        drive_ckpt_dir=drive_ckpt_dir,
        max_epochs=int(cfg["max_epochs"]),
        setup_sec=setup_sec,
        log_every_n_steps=20,
    )
    timer_cb._emit(config_msg)

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=local_ckpt_dir,
            filename="step-{step:06d}",
            every_n_train_steps=int(cfg.get("save_every_n_steps", 600)),
            save_last=True,
            save_top_k=1,
        ),
        ModelCheckpoint(
            dirpath=local_ckpt_dir,
            filename="best-pq-ep{epoch:02d}-pq{metrics/val_pq_all:.4f}",
            monitor="metrics/val_pq_all",
            mode="max",
            save_top_k=2,
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            dirpath=local_ckpt_dir,
            filename="best-pqs-ep{epoch:02d}-pqs{metrics/val_pq_things_small:.4f}",
            monitor="metrics/val_pq_things_small",
            mode="max",
            save_top_k=1,
            auto_insert_metric_name=False,
        ),
        timer_cb,
    ]

    val_every = max(1, int(cfg.get("val_every_n_epochs", 3)))
    val_dense_from = int(cfg.get("val_dense_from_epoch", max(1, int(cfg["max_epochs"]) - 5)))
    if val_dense_from <= int(cfg["max_epochs"]) and val_every > 1:
        callbacks.append(AdaptiveValScheduleCallback(early_every=val_every, dense_from_epoch=val_dense_from))
        timer_cb._emit(
            f"[ValSchedule] Custom: mỗi {val_every} ep ở ep 1..{val_dense_from - 1}, val TẤT CẢ ep {val_dense_from}..{cfg['max_epochs']}"
        )
    precision = "bf16-mixed" if has_native_bf16(dev) else "16-mixed"
    if cfg.get("precision") == "bf16-mixed" and precision != "bf16-mixed":
        print("[Precision] GPU không hỗ trợ bf16 phần cứng (sm < 8.0) -> tự chuyển sang 16-mixed (fp16).", flush=True)
    trainer = L.Trainer(
        max_epochs=int(cfg["max_epochs"]),
        precision=precision,
        accumulate_grad_batches=accum,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm="norm",
        check_val_every_n_epoch=val_every,
        enable_progress_bar=False,
        logger=CSVLogger(save_dir=os.path.join(run_dir, "logs"), name="train"),
        callbacks=callbacks,
    )
    try:
        trainer.fit(model, datamodule=data, ckpt_path=resume_ckpt)
        last_val_every = 1 if (val_dense_from <= int(cfg["max_epochs"])) else val_every
        if (int(cfg["max_epochs"]) % last_val_every) != 0:
            trainer.validate(model, datamodule=data)
            val_pq = trainer.callback_metrics.get("metrics/val_pq_all")
            pq_str = f"{float(val_pq):.4f}" if val_pq is not None else "0.0000"
            final_ckpt = os.path.join(local_ckpt_dir, f"final-ep{int(cfg['max_epochs']) - 1:02d}-pq{pq_str}.ckpt")
            trainer.save_checkpoint(final_ckpt)
            print(f"[Final Ckpt] Đã lưu checkpoint epoch cuối: {final_ckpt}", flush=True)
    finally:
        timer_cb.sync_checkpoints_atomically()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--coco-ckpt", type=str, default="")
    args = parser.parse_args()
    run_training(args.run_dir, args.data_dir, args.coco_ckpt.strip() or None)

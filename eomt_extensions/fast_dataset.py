import math
import os
import time
import zipfile
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F_tv

from datasets.ade20k_panoptic import ADE20KPanoptic, CLASS_MAPPING, INSTANCE_MAPPING
from datasets.dataset import Dataset as BaseZipDataset


# Precomputed lookup tables (0-overhead vectorized mapping)
_CLASS_LUT = np.full(256, -1, dtype=np.int16)
for _k, _v in CLASS_MAPPING.items():
    _CLASS_LUT[_k] = _v

_INST_LUT = np.full(256, -1, dtype=np.int16)
for _k, _v in INSTANCE_MAPPING.items():
    _INST_LUT[_k] = _v


def build_single_channel_panoptic_map(
    sem_np: np.ndarray,
    inst_np: np.ndarray,
    stuff_lut: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gộp 2 ảnh nhãn (semantic + instance) thành ĐÚNG 1 bản đồ ID (H, W) uint16 + bảng nhãn lớp int16.
    Thứ tự: vẽ stuff trước, vẽ instance (things) đè lên trên — khớp 100% to_per_pixel_targets_panoptic.
    ID 0 = VOID / không nhãn.
    """
    H, W = sem_np.shape[:2]
    pan_map = np.zeros((H, W), dtype=np.uint16)
    seg_labels = [-1]  # index 0 = VOID
    next_id = 1

    # 1) Stuff segments from semantic map
    sem_cls = _CLASS_LUT[sem_np]
    valid_stuff = (sem_cls >= 0) & stuff_lut[np.clip(sem_cls, 0, 149)]
    if valid_stuff.any():
        present_stuff = np.unique(sem_cls[valid_stuff])
        for c in present_stuff.tolist():
            pan_map[sem_cls == c] = next_id
            seg_labels.append(int(c))
            next_id += 1

    # 2) Instance (thing) segments from instance map (ch 0 = raw class+1, ch 1 = instance id)
    inst_ids_map = inst_np[:, :, 1] if inst_np.ndim == 3 else inst_np
    inst_cls_map = inst_np[:, :, 0] if inst_np.ndim == 3 else None
    nz_mask = inst_ids_map > 0
    if nz_mask.any() and inst_cls_map is not None:
        flat_iid = inst_ids_map.ravel()
        flat_icls = inst_cls_map.ravel()
        u_iids, first_pos = np.unique(flat_iid[nz_mask.ravel()], return_index=True)
        # Map unique instance IDs directly to their raw class using first pixel position
        nz_icls = flat_icls[nz_mask.ravel()]
        raw_cls_arr = nz_icls[first_pos].astype(np.int32) - 1
        # Build dense remap table for this image (max iid < 256 typically)
        max_iid = int(u_iids[-1])
        remap = np.zeros(max_iid + 1, dtype=np.uint16)
        for iid, raw_c in zip(u_iids.tolist(), raw_cls_arr.tolist()):
            if 0 <= raw_c < 256 and _INST_LUT[raw_c] >= 0:
                remap[iid] = next_id
                seg_labels.append(int(_INST_LUT[raw_c]))
                next_id += 1
        mapped_inst = remap[inst_ids_map]
        write_mask = mapped_inst > 0
        pan_map[write_mask] = mapped_inst[write_mask]

    return pan_map, np.asarray(seg_labels, dtype=np.int16)


class FastPanopticTransforms:
    """Biến đổi trên ĐÚNG 1 kênh panoptic ID (nhanh ~20x so với 30 kênh mask rời),
    hỗ trợ ADAPTIVE_MIN_SCALE bảo vệ vật thể nhỏ và giới hạn retry chống lặp crop vô hạn."""

    def __init__(
        self,
        img_size: Tuple[int, int] = (640, 640),
        color_jitter_enabled: bool = True,
        color_jitter_on_gpu: bool = False,
        scale_range: Tuple[float, float] = (0.1, 2.0),
        adaptive_min_scale: bool = True,
        adaptive_prob: float = 0.5,
        min_obj_px_after_scale: float = 8.0,
        adaptive_min_floor: float = 0.10,
        adaptive_min_cap: float = 0.35,
        max_crop_retries: int = 4,
    ):
        self.img_size = img_size
        self.color_jitter_enabled = color_jitter_enabled
        self.color_jitter_on_gpu = color_jitter_on_gpu
        self.scale_range = scale_range
        self.adaptive_min_scale = adaptive_min_scale
        self.adaptive_prob = adaptive_prob
        self.min_obj_px_after_scale = min_obj_px_after_scale
        self.adaptive_min_floor = adaptive_min_floor
        self.adaptive_min_cap = adaptive_min_cap
        self.max_crop_retries = max_crop_retries

    def _compute_min_scale(self, pan_map: np.ndarray) -> float:
        base_min = float(self.scale_range[0])
        if (not self.adaptive_min_scale) or (torch.rand(()).item() >= self.adaptive_prob):
            return base_min
        H, W = pan_map.shape
        counts = np.bincount(pan_map.ravel())
        if len(counts) <= 1:
            return max(base_min, self.adaptive_min_floor)
        obj_areas = counts[1:]
        obj_areas = obj_areas[obj_areas > 0]
        if len(obj_areas) == 0:
            return max(base_min, self.adaptive_min_floor)
        # Dùng phân vị p25 thay vì min() để không bị 1 mảnh rìa siêu nhỏ kéo s_min lên trần
        scale_to_640 = min(self.img_size[0] / float(H), self.img_size[1] / float(W))
        p25_side_640 = math.sqrt(float(np.percentile(obj_areas, 25))) * scale_to_640
        req_scale = self.min_obj_px_after_scale / max(p25_side_640, 1.0)
        return float(min(self.adaptive_min_cap, max(base_min, self.adaptive_min_floor, req_scale)))

    def _color_jitter(self, img: torch.Tensor) -> torch.Tensor:
        if not self.color_jitter_enabled or self.color_jitter_on_gpu:
            return img
        if torch.rand(()).item() < 0.5:
            img = F_tv.adjust_brightness(img, 1.0 + (torch.rand(()).item() * 2 - 1) * (32.0 / 255.0))
        if torch.rand(()).item() < 0.5:
            img = F_tv.adjust_contrast(img, 0.5 + torch.rand(()).item())
            img = F_tv.adjust_saturation(img, 0.5 + torch.rand(()).item())
            img = F_tv.adjust_hue(img, (torch.rand(()).item() * 2 - 1) * (18.0 / 360.0))
        else:
            img = F_tv.adjust_saturation(img, 0.5 + torch.rand(()).item())
            img = F_tv.adjust_hue(img, (torch.rand(()).item() * 2 - 1) * (18.0 / 360.0))
            img = F_tv.adjust_contrast(img, 0.5 + torch.rand(()).item())
        return img

    def __call__(self, img_t: torch.Tensor, pan_np: np.ndarray, seg_labels: np.ndarray):
        th, tw = self.img_size
        img = self._color_jitter(img_t)
        pan = torch.from_numpy(pan_np.astype(np.int32))[None]  # (1, H, W)

        if torch.rand(()).item() < 0.5:
            img = F_tv.horizontal_flip(img)
            pan = F_tv.horizontal_flip(pan)

        s_min = self._compute_min_scale(pan_np)
        s_max = max(s_min, float(self.scale_range[1]))
        scale = s_min + torch.rand(()).item() * (s_max - s_min)

        _, H, W = img.shape
        r = min(th / float(H), tw / float(W)) * scale
        new_h = max(1, int(round(H * r)))
        new_w = max(1, int(round(W * r)))

        img = F_tv.resize(img, [new_h, new_w], interpolation=F_tv.InterpolationMode.BILINEAR, antialias=True)
        pan = F_tv.resize(pan, [new_h, new_w], interpolation=F_tv.InterpolationMode.NEAREST)

        pad_h = max(0, th - new_h)
        pad_w = max(0, tw - new_w)
        if pad_h > 0 or pad_w > 0:
            img = F_tv.pad(img, [0, 0, pad_w, pad_h], fill=0)
            pan = F_tv.pad(pan, [0, 0, pad_w, pad_h], fill=0)

        cur_h, cur_w = img.shape[-2], img.shape[-1]
        max_y = max(0, cur_h - th)
        max_x = max(0, cur_w - tw)

        pan_crop = None
        img_crop = None
        for attempt in range(self.max_crop_retries):
            top = int(torch.randint(0, max_y + 1, ()).item()) if max_y > 0 else 0
            left = int(torch.randint(0, max_x + 1, ()).item()) if max_x > 0 else 0
            cand_pan = pan[0, top : top + th, left : left + tw]
            if bool((cand_pan > 0).any().item()) or attempt == self.max_crop_retries - 1:
                pan_crop = cand_pan
                img_crop = img[:, top : top + th, left : left + tw]
                break

        # Nếu vẫn cắt trúng nền trống sau max_crop_retries, ép crop căn tâm vào pixel có nhãn đầu tiên
        if not bool((pan_crop > 0).any().item()) and bool((pan[0] > 0).any().item()):
            ys, xs = torch.where(pan[0] > 0)
            pick = int(torch.randint(0, len(ys), ()).item())
            cy, cx = int(ys[pick].item()), int(xs[pick].item())
            top = max(0, min(max_y, cy - th // 2))
            left = max(0, min(max_x, cx - tw // 2))
            pan_crop = pan[0, top : top + th, left : left + tw]
            img_crop = img[:, top : top + th, left : left + tw]

        present_ids = torch.unique(pan_crop)
        present_ids = present_ids[present_ids > 0]
        if len(present_ids) == 0:
            masks = torch.zeros((0, th, tw), dtype=torch.bool)
            labels = torch.zeros((0,), dtype=torch.long)
            is_crowd = torch.zeros((0,), dtype=torch.bool)
        else:
            masks = pan_crop[None, :, :] == present_ids[:, None, None]
            labels = torch.as_tensor(seg_labels[present_ids.numpy()], dtype=torch.long)
            is_crowd = torch.zeros((len(present_ids),), dtype=torch.bool)

        return img_crop, {"masks": masks, "labels": labels, "is_crowd": is_crowd}


class FastADE20KDataset(Dataset):
    """Dataset đọc nhanh từ 2 file zip -0 (ADEChallengeData2016.zip + annotations_instance.zip),
    gộp 1 kênh ID vectorized trước khi transform để giảm ~20x tải CPU worker."""

    def __init__(
        self,
        zip_path: Path,
        target_instance_zip_path: Path,
        img_folder_in_zip: str,
        target_folder_in_zip: str,
        inst_folder_in_zip: str,
        stuff_classes: List[int],
        transforms: Optional[FastPanopticTransforms] = None,
        pan_cache_dir: Optional[str] = None,
    ):
        self.zip_path = str(zip_path)
        self.inst_zip_path = str(target_instance_zip_path)
        self.transforms = transforms
        self.pan_cache_dir = str(pan_cache_dir) if pan_cache_dir is not None else None
        self.stuff_lut = np.zeros(150, dtype=bool)
        for c in stuff_classes:
            self.stuff_lut[int(c)] = True

        self._img_zips: Dict[Optional[int], zipfile.ZipFile] = {}
        self._inst_zips: Dict[Optional[int], zipfile.ZipFile] = {}
        self._cache_fds: Dict[Optional[int], BinaryIO] = {}
        self._cache_bin_path: Optional[str] = None
        self._cache_index: Optional[np.ndarray] = None

        img_prefix = img_folder_in_zip.strip("./").rstrip("/") + "/"
        tgt_prefix = target_folder_in_zip.strip("./").rstrip("/") + "/"
        inst_prefix = inst_folder_in_zip.strip("./").rstrip("/") + "/"
        self.split_name = img_folder_in_zip.strip("./").rstrip("/").split("/")[-1]

        with zipfile.ZipFile(self.zip_path, "r") as zf, zipfile.ZipFile(self.inst_zip_path, "r") as izf:
            tgt_set = set(zf.namelist())
            inst_set = set(izf.namelist())
            img_names = sorted(
                [n for n in zf.namelist() if n.startswith(img_prefix) and n.endswith(".jpg") and not n.endswith("/")]
            )

        self.samples: List[Tuple[str, str, str]] = []
        for img_name in img_names:
            stem = Path(img_name).stem
            t_name = f"{tgt_prefix}{stem}.png"
            i_name = f"{inst_prefix}{stem}.png"
            if t_name in tgt_set and i_name in inst_set:
                self.samples.append((img_name, t_name, i_name))

        if self.pan_cache_dir is not None:
            self._init_or_build_pan_cache()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_img_zips"] = {}
        state["_inst_zips"] = {}
        state["_cache_fds"] = {}
        return state

    def _is_valid_pan_cache(self, bin_path: Path, idx_path: Path) -> Optional[np.ndarray]:
        if not (bin_path.is_file() and idx_path.is_file()):
            return None
        try:
            idx = np.load(idx_path, allow_pickle=False)
        except Exception:
            return None
        if idx.ndim != 2 or idx.shape != (len(self.samples), 5) or idx.dtype != np.int64:
            return None
        bin_size = bin_path.stat().st_size
        if len(self.samples) == 0:
            return idx if bin_size == 0 else None
        last_seg_offset = int(idx[-1, 3])
        last_n_labels = int(idx[-1, 4])
        if last_seg_offset + last_n_labels * 2 != bin_size:
            return None
        return idx

    def _init_or_build_pan_cache(self) -> None:
        assert self.pan_cache_dir is not None
        cache_dir = Path(self.pan_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / f"pan_{self.split_name}_cache.bin"
        idx_path = cache_dir / f"pan_{self.split_name}_index.npy"

        existing = self._is_valid_pan_cache(bin_path, idx_path)
        if existing is not None:
            self._cache_bin_path = str(bin_path)
            self._cache_index = existing
            size_mb = bin_path.stat().st_size / (1024 * 1024)
            print(
                f"[FastADE20KDataset] Reusing SSD panoptic cache ({self.split_name}): "
                f"{len(self.samples)} samples ({size_mb:.1f} MB) at {bin_path}"
            )
            return

        n_samples = len(self.samples)
        index_arr = np.empty((n_samples, 5), dtype=np.int64)
        bin_tmp = cache_dir / f"pan_{self.split_name}_cache.bin.tmp"
        idx_tmp = cache_dir / f"pan_{self.split_name}_index.npy.tmp"
        log_every = 5000 if n_samples >= 5000 else max(1, n_samples // 4)

        t0 = time.perf_counter()
        print(f"[FastADE20KDataset] Building SSD panoptic cache ({self.split_name}): {n_samples} samples -> {cache_dir}")
        try:
            offset = 0
            with (
                zipfile.ZipFile(self.zip_path, "r") as zf,
                zipfile.ZipFile(self.inst_zip_path, "r") as izf,
                open(bin_tmp, "wb") as bf,
            ):
                for i, (img_name, t_name, i_name) in enumerate(self.samples):
                    with zf.open(img_name) as f:
                        img_size = Image.open(f).size
                    with zf.open(t_name) as f:
                        sem_pil = Image.open(f)
                        if sem_pil.size != img_size:
                            sem_pil = sem_pil.resize(img_size, Image.NEAREST)
                        sem_np = np.array(sem_pil, dtype=np.uint8)
                    with izf.open(i_name) as f:
                        inst_pil = Image.open(f)
                        if inst_pil.size != img_size:
                            inst_pil = inst_pil.resize(img_size, Image.NEAREST)
                        inst_np = np.array(inst_pil, dtype=np.uint8)

                    pan_np, seg_labels = build_single_channel_panoptic_map(sem_np, inst_np, self.stuff_lut)
                    H, W = pan_np.shape
                    pan_bytes = np.ascontiguousarray(pan_np, dtype=np.uint16).tobytes()
                    seg_bytes = np.ascontiguousarray(seg_labels, dtype=np.int16).tobytes()

                    pan_offset = offset
                    bf.write(pan_bytes)
                    offset += len(pan_bytes)
                    seg_offset = offset
                    bf.write(seg_bytes)
                    offset += len(seg_bytes)

                    index_arr[i, 0] = pan_offset
                    index_arr[i, 1] = H
                    index_arr[i, 2] = W
                    index_arr[i, 3] = seg_offset
                    index_arr[i, 4] = len(seg_labels)

                    done = i + 1
                    if done % log_every == 0 and done < n_samples:
                        elapsed = time.perf_counter() - t0
                        pct = 100.0 * done / n_samples
                        print(f"[FastADE20KDataset] Cache ({self.split_name}): {done}/{n_samples} ({pct:.0f}%) in {elapsed:.1f}s")

            with open(idx_tmp, "wb") as idxf:
                np.save(idxf, index_arr)

            os.replace(bin_tmp, bin_path)
            os.replace(idx_tmp, idx_path)
        except Exception:
            for tmp_p in (bin_tmp, idx_tmp):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass
            raise

        self._cache_bin_path = str(bin_path)
        self._cache_index = index_arr
        elapsed = time.perf_counter() - t0
        size_mb = bin_path.stat().st_size / (1024 * 1024)
        print(
            f"[FastADE20KDataset] Built SSD panoptic cache ({self.split_name}): "
            f"{n_samples} samples ({size_mb:.1f} MB) in {elapsed:.1f}s"
        )

    def _get_img_zip(self) -> zipfile.ZipFile:
        wid = get_worker_info().id if get_worker_info() is not None else None
        if wid not in self._img_zips:
            self._img_zips[wid] = zipfile.ZipFile(self.zip_path, "r")
        return self._img_zips[wid]

    def _get_zips(self):
        wid = get_worker_info().id if get_worker_info() is not None else None
        if wid not in self._img_zips:
            self._img_zips[wid] = zipfile.ZipFile(self.zip_path, "r")
        if wid not in self._inst_zips:
            self._inst_zips[wid] = zipfile.ZipFile(self.inst_zip_path, "r")
        return self._img_zips[wid], self._inst_zips[wid]

    def _get_cache_fd(self) -> BinaryIO:
        assert self._cache_bin_path is not None
        wid = get_worker_info().id if get_worker_info() is not None else None
        if wid not in self._cache_fds:
            self._cache_fds[wid] = open(self._cache_bin_path, "rb")
        return self._cache_fds[wid]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_name, t_name, i_name = self.samples[index]

        if self._cache_index is not None:
            zf = self._get_img_zip()
            with zf.open(img_name) as f:
                img_pil = Image.open(f).convert("RGB")
                img_np = np.array(img_pil, dtype=np.uint8)

            pan_offset, H, W, seg_offset, n_labels = self._cache_index[index]
            pan_nbytes = int(H) * int(W) * 2
            seg_nbytes = int(n_labels) * 2
            fd = self._get_cache_fd()
            fd.seek(int(pan_offset))
            pan_raw = fd.read(pan_nbytes)
            if int(seg_offset) != int(pan_offset) + pan_nbytes:
                fd.seek(int(seg_offset))
            seg_raw = fd.read(seg_nbytes)
            if len(pan_raw) != pan_nbytes or len(seg_raw) != seg_nbytes:
                raise IOError(
                    f"Short read from SSD panoptic cache ({self.split_name}) at index {index}: "
                    f"got ({len(pan_raw)}, {len(seg_raw)}), expected ({pan_nbytes}, {seg_nbytes})"
                )
            pan_np = np.frombuffer(pan_raw, dtype=np.uint16).reshape((int(H), int(W))).copy()
            seg_labels = np.frombuffer(seg_raw, dtype=np.int16).copy()
        else:
            zf, izf = self._get_zips()

            with zf.open(img_name) as f:
                img_pil = Image.open(f).convert("RGB")
                img_np = np.array(img_pil, dtype=np.uint8)
            with zf.open(t_name) as f:
                sem_pil = Image.open(f)
                if sem_pil.size != img_pil.size:
                    sem_pil = sem_pil.resize(img_pil.size, Image.NEAREST)
                sem_np = np.array(sem_pil, dtype=np.uint8)
            with izf.open(i_name) as f:
                inst_pil = Image.open(f)
                if inst_pil.size != img_pil.size:
                    inst_pil = inst_pil.resize(img_pil.size, Image.NEAREST)
                inst_np = np.array(inst_pil, dtype=np.uint8)

            pan_np, seg_labels = build_single_channel_panoptic_map(sem_np, inst_np, self.stuff_lut)
        img_t = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()

        if self.transforms is not None:
            return self.transforms(img_t, pan_np, seg_labels)

        # Eval mode: bung trực tiếp thành masks (N, H, W)
        H, W = pan_np.shape
        pan_t = torch.from_numpy(pan_np.astype(np.int32))
        present_ids = torch.unique(pan_t)
        present_ids = present_ids[present_ids > 0]
        if len(present_ids) == 0:
            masks = torch.zeros((0, H, W), dtype=torch.bool)
            labels = torch.zeros((0,), dtype=torch.long)
            is_crowd = torch.zeros((0,), dtype=torch.bool)
        else:
            masks = pan_t[None, :, :] == present_ids[:, None, None]
            labels = torch.as_tensor(seg_labels[present_ids.numpy()], dtype=torch.long)
            is_crowd = torch.zeros((len(present_ids),), dtype=torch.bool)

        return img_t, {"masks": masks, "labels": labels, "is_crowd": is_crowd}


class FastADE20KPanoptic(ADE20KPanoptic):
    """Drop-in replacement của ADE20KPanoptic dùng FastADE20KDataset (1-kênh ID + ADAPTIVE_MIN_SCALE)."""

    def __init__(
        self,
        path,
        stuff_classes: List[int],
        num_workers: int = 4,
        batch_size: int = 16,
        img_size: Tuple[int, int] = (640, 640),
        num_classes: int = 150,
        color_jitter_enabled: bool = True,
        color_jitter_on_gpu: bool = False,
        scale_range: Tuple[float, float] = (0.1, 2.0),
        adaptive_min_scale: bool = True,
        pan_cache_dir: Optional[str] = None,
        prefetch_factor: Optional[int] = 4,
    ):
        super().__init__(
            path=path,
            stuff_classes=stuff_classes,
            num_workers=num_workers,
            batch_size=batch_size,
            img_size=img_size,
            num_classes=num_classes,
            color_jitter_enabled=color_jitter_enabled,
            scale_range=scale_range,
            check_empty_targets=False,
        )
        if num_workers > 0 and prefetch_factor is not None:
            self.dataloader_kwargs["prefetch_factor"] = int(prefetch_factor)
        self.adaptive_min_scale = adaptive_min_scale
        self.color_jitter_on_gpu = color_jitter_on_gpu
        self.pan_cache_dir = pan_cache_dir
        self.fast_transforms = FastPanopticTransforms(
            img_size=img_size,
            color_jitter_enabled=color_jitter_enabled,
            color_jitter_on_gpu=color_jitter_on_gpu,
            scale_range=scale_range,
            adaptive_min_scale=adaptive_min_scale,
        )

    def setup(self, stage: Union[str, None] = None):
        zip_p = Path(self.path, "ADEChallengeData2016.zip")
        inst_p = Path(self.path, "annotations_instance.zip")
        if stage in (None, "fit"):
            self.train_dataset = FastADE20KDataset(
                zip_path=zip_p,
                target_instance_zip_path=inst_p,
                img_folder_in_zip="ADEChallengeData2016/images/training",
                target_folder_in_zip="ADEChallengeData2016/annotations/training",
                inst_folder_in_zip="annotations_instance/training",
                stuff_classes=self.stuff_classes,
                transforms=self.fast_transforms,
                pan_cache_dir=self.pan_cache_dir,
            )
        if stage in (None, "fit", "validate"):
            self.val_dataset = FastADE20KDataset(
                zip_path=zip_p,
                target_instance_zip_path=inst_p,
                img_folder_in_zip="ADEChallengeData2016/images/validation",
                target_folder_in_zip="ADEChallengeData2016/annotations/validation",
                inst_folder_in_zip="annotations_instance/validation",
                stuff_classes=self.stuff_classes,
                transforms=None,
                pan_cache_dir=self.pan_cache_dir,
            )
        return self

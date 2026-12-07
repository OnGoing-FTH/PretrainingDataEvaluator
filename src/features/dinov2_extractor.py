"""DINOv2 特征提取，采用一次前向得到 Tile 与 ROI 的全局描述向量。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class DinoV2Settings:
    model_name: str = "dinov2_vitb14_reg"
    input_size: int = 448
    batch_size: int = 16
    device: str = "auto"
    weights_path: str | None = None


class DinoV2Extractor:
    """从官方或本地 DINOv2 backbone 提取归一化 CLS 和 Patch 特征。"""

    def __init__(self, settings: DinoV2Settings) -> None:
        import torch

        self.settings = settings
        self.torch = torch
        self.device = self._resolve_device(settings.device)
        self.weights_path = self._resolve_weights_path(settings.weights_path)
        self.weights_sha256 = None
        if self.weights_path:
            with self.weights_path.open('rb') as stream:
                self.weights_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
            self.model = self._load_local_backbone(self.weights_path)
        else:
            # 指定分支，让 Torch Hub 命中本地缓存前不必在线探测默认分支。
            self.model = torch.hub.load("facebookresearch/dinov2:main", settings.model_name)
        self.model.eval().to(self.device)
        self._mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def _resolve_device(self, requested: str) -> str:
        if requested == "auto":
            return "cuda" if self.torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not self.torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return requested

    def _resolve_weights_path(self, value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        if not path.is_file():
            raise FileNotFoundError(f"Local DINOv2 weights not found: {path}")
        return path.resolve()

    def _load_local_backbone(self, path: Path):
        from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

        checkpoint = self.torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        try:
            config = Dinov2WithRegistersConfig(**checkpoint["backbone_config"])
            state = {key.removeprefix("backbone."): value for key, value in checkpoint["model"].items()
                     if key.startswith("backbone.")}
        except (KeyError, TypeError) as exc:
            raise ValueError("Local weights must contain backbone_config and model.backbone.*") from exc
        if config.patch_size != 14 or self.settings.input_size % 14:
            raise ValueError('Local DINOv2 requires patch_size=14 and input_size divisible by 14.')
        model = Dinov2WithRegistersModel(config)
        model.load_state_dict(state, strict=True)
        return model

    def embed_bgr_images(self, images: Iterable[np.ndarray]) -> np.ndarray:
        vectors = [cls for cls, _ in self.iter_bgr_batches_with_patches(images)]
        return np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)

    def embed_global_bgr_images(self, images: Iterable[np.ndarray]) -> np.ndarray:
        """整图聚类专用：等比例 Letterbox 到模型输入，而非拉伸变形。"""
        return self.embed_bgr_images(self._letterbox(image) for image in images)

    def embed_bgr_images_with_patches(self, images: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """一次前向同时返回 L2 标准化 CLS 与 Patch Token 特征。"""
        batches = list(self.iter_bgr_batches_with_patches(images))
        if not batches:
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 0, 0, 0), dtype=np.float32)
        return np.vstack([cls for cls, _ in batches]), np.concatenate([patches for _, patches in batches], axis=0)

    def iter_bgr_batches_with_patches(self, images: Iterable[np.ndarray]):
        """流式返回批量 CLS/Patch 特征，避免累积全量 Patch Token。"""
        batch_images: list[np.ndarray] = []
        for image in images:
            batch_images.append(image)
            if len(batch_images) >= self.settings.batch_size:
                yield self._embed_batch_with_patches(batch_images)
                batch_images = []
        if batch_images:
            yield self._embed_batch_with_patches(batch_images)

    def _embed_batch_with_patches(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        prepared = [self._prepare(image) for image in images]
        patch_grid = self.settings.input_size // 14
        with self.torch.inference_mode(), self.torch.autocast(device_type="cuda", dtype=self.torch.float16, enabled=self.device.startswith("cuda")):
            batch = self.torch.stack(prepared).to(self.device)
            batch = (batch - self._mean) / self._std
            if self.weights_path:
                output = self.model(pixel_values=batch, return_dict=True, output_hidden_states=False, output_attentions=False)
                tokens = output.last_hidden_state
                cls_tokens = tokens[:, 0]
                # Hugging Face DINOv2-with-registers layout: CLS, 4 registers, patches.
                patches = tokens[:, 1 + self.model.config.num_register_tokens:]
                cls = self.torch.nn.functional.normalize(cls_tokens.float(), p=2, dim=1)
                patches = self.torch.nn.functional.normalize(patches.float(), p=2, dim=2)
            else:
                output = self.model.forward_features(batch)
                cls = self.torch.nn.functional.normalize(output["x_norm_clstoken"].float(), p=2, dim=1)
                patches = self.torch.nn.functional.normalize(output["x_norm_patchtokens"].float(), p=2, dim=2)
        return cls.cpu().numpy().astype(np.float32), patches.reshape(-1, patch_grid, patch_grid, patches.shape[-1]).cpu().numpy().astype(np.float32)

    def _letterbox(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Cannot embed an empty image.")
        height, width = image.shape[:2]
        scale = min(self.settings.input_size / width, self.settings.input_size / height)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
        pad_x = self.settings.input_size - resized.shape[1]
        pad_y = self.settings.input_size - resized.shape[0]
        return cv2.copyMakeBorder(resized, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    def _prepare(self, image: np.ndarray) -> "object":
        if image is None or image.size == 0:
            raise ValueError("Cannot embed an empty image.")
        resized = cv2.resize(image, (self.settings.input_size, self.settings.input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div(255.0)

    def describe(self) -> dict[str, object]:
        return {
            "extractor": "transformers_dinov2_with_registers" if self.weights_path else "torch_hub_dinov2",
            "model_name": self.settings.model_name,
            "input_size": self.settings.input_size,
            "batch_size": self.settings.batch_size,
            "device": self.device,
            "weights_path": str(self.weights_path) if self.weights_path else None,
            "weights_sha256": self.weights_sha256,
            "weights_scope": "backbone_only" if self.weights_path else "torch_hub_model",
        }


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image

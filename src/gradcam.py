"""Grad-CAM 可解释性分析。

原理：对目标类别的 logits 求最后一个卷积层特征图的梯度，梯度做全局平均后作为
每个通道的权重，加权求和再 ReLU，得到"模型关注区域"的低分辨率热力图。
本实现不依赖第三方 CAM 库，两个 hook 即可完成，便于在报告中说明原理。
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models import get_target_layer


class GradCAM:
    """Grad-CAM 计算器。

    Args:
        model: 已加载权重的分类网络。
        device: 推理设备。
    """

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._hooks = []
        target = get_target_layer(model)
        self._hooks.append(target.register_forward_hook(self._save_activation))
        self._hooks.append(target.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, images: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """返回 [0,1] 范围的 CAM，形状 (B, H, W)。

        Args:
            images: 已归一化的输入张量 (B,3,H,W)。
            class_idx: 目标类别；None 表示取模型预测类别。
        """
        images = images.to(self.device).requires_grad_(True)
        logits = self.model(images)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1)[0])

        self.model.zero_grad(set_to_none=True)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=False)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)      # (B,C,1,1)
        cam = F.relu((weights * self.activations).sum(dim=1))        # (B,H,W)
        cam = F.interpolate(
            cam.unsqueeze(1), size=images.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.cpu().numpy()

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def overlay_cam(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """把 CAM 叠加到图像上，返回 uint8 RGB 图像。"""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    img = np.uint8(255 * image_rgb)
    return np.uint8(alpha * heat + (1 - alpha) * img)

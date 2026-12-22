"""EchoFace 统一训练损失组件。

EchoFaceLoss 把各分量参数化: pixel (恒开) + mouth (需 mask, weight>0 才开)
+ mouth_gradient (一阶梯度 L1) + perceptual (需 PerceptualLoss 实例, weight>0 才开)
+ extra (调用方预计算的时序/sync 等管线相关损失, dict[name] = (tensor, weight))。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mouth_l1_loss(preds: torch.Tensor, labels: torch.Tensor, mouth_masks: torch.Tensor) -> torch.Tensor:
    """嘴部 ROI 加权 L1。mask 为 (B,1,H,W) 或可广播形状。"""
    masks = mouth_masks.to(dtype=preds.dtype)
    diff = (preds - labels).abs() * masks
    denom = masks.sum().clamp_min(1.0) * preds.shape[1]
    return diff.sum() / denom


def mouth_gradient_loss(preds: torch.Tensor, labels: torch.Tensor,
                        mouth_masks: torch.Tensor) -> torch.Tensor:
    """嘴部一阶梯度 L1（--mouth_gradient_weight）。

    L1 只约束像素值，嘴角/牙齿边缘的高频结构会被条件均值抹平；
    这里额外对齐 ROI 内的水平/垂直一阶差分，保住嘴唇边界的锐度。
    """
    masks = mouth_masks.to(dtype=preds.dtype)
    pred_dx = preds[..., 1:] - preds[..., :-1]
    label_dx = labels[..., 1:] - labels[..., :-1]
    mask_dx = masks[..., 1:] * masks[..., :-1]
    pred_dy = preds[..., 1:, :] - preds[..., :-1, :]
    label_dy = labels[..., 1:, :] - labels[..., :-1, :]
    mask_dy = masks[..., 1:, :] * masks[..., :-1, :]
    numerator = ((pred_dx - label_dx).abs() * mask_dx).sum()
    numerator = numerator + ((pred_dy - label_dy).abs() * mask_dy).sum()
    denominator = (mask_dx.sum() + mask_dy.sum()).clamp_min(1.0) * preds.shape[1]
    return numerator / denominator


def temporal_delta_losses(
    preds: torch.Tensor,
    labels: torch.Tensor,
    mouth_masks: torch.Tensor,
    pixel_criterion: nn.Module,
    lowpass_kernel: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """相邻帧 delta L1。

    preds/labels/mouth_masks 形状: (B, pair=2, C, H, W)。
    lowpass_kernel > 1 时先做均值模糊再求 delta（默认 5）：
    只看低频运动趋势，避免把高频噪点当成"该有的帧间变化"。
    返回 (全帧 delta L1, 嘴部 union mask 上的 delta L1)。
    """
    if lowpass_kernel > 1:
        b, p = preds.shape[:2]
        pad = lowpass_kernel // 2
        flat_p = preds.reshape(b * p, *preds.shape[2:])
        flat_l = labels.reshape(b * p, *labels.shape[2:])
        preds = F.avg_pool2d(flat_p, lowpass_kernel, stride=1, padding=pad).reshape_as(preds)
        labels = F.avg_pool2d(flat_l, lowpass_kernel, stride=1, padding=pad).reshape_as(labels)
    pred_delta = preds[:, 1] - preds[:, 0]
    label_delta = labels[:, 1] - labels[:, 0]
    union_mask = mouth_masks.max(dim=1).values
    loss_temporal = pixel_criterion(pred_delta, label_delta)
    loss_temporal_mouth = mouth_l1_loss(pred_delta, label_delta, union_mask)
    return loss_temporal, loss_temporal_mouth


def huber_temporal_loss(
    pred_t: torch.Tensor,
    pred_next: torch.Tensor,
    lip_box: tuple[int, int, int, int] | None = None,
    delta: float = 0.02,
) -> torch.Tensor:
    """Huber 时序一致性损失。

    - diff < delta: 二次衰减 (保留正常运动)
    - diff > delta: 线性惩罚 (抑制异常抖动)

    lip_box = (y0, y1, x0, x1); None 表示整帧。328 管线原版用 (200, 260, 110, 210);
    160 管线需按比例缩小 (约 (97, 127, 54, 102))。
    """
    if lip_box is not None:
        y0, y1, x0, x1 = lip_box
        a = pred_t[:, :, y0:y1, x0:x1]
        b = pred_next[:, :, y0:y1, x0:x1]
    else:
        a, b = pred_t, pred_next
    diff = torch.abs(b - a)
    quadratic = 0.5 * (diff ** 2) / delta
    linear = diff - 0.5 * delta
    loss = torch.where(diff < delta, quadratic, linear)
    return loss.mean()


class EchoFaceLoss:
    """EchoFace 参数化训练总损失。

    weights:
      pixel_weight      恒为 1.0 (L1)
      mouth_weight      >0 时启用嘴部 ROI L1 (需传 mouth_masks)
      perceptual_weight >0 时启用感知损失 (需传 perceptual_loss 实例)

    extra: dict[str, tuple[torch.Tensor, float]]
      调用方预计算的管线相关损失 (temporal / sync 等), 名称 -> (loss_tensor, weight)。
    """

    def __init__(self, mouth_weight: float = 0.0, perceptual_weight: float = 0.0,
                 mouth_gradient_weight: float = 0.0):
        self.pixel_weight = 1.0
        self.mouth_weight = mouth_weight
        self.perceptual_weight = perceptual_weight
        self.mouth_gradient_weight = mouth_gradient_weight
        self.pixel_criterion = nn.L1Loss()

    def __call__(
        self,
        preds: torch.Tensor,
        labels: torch.Tensor,
        *,
        mouth_masks: torch.Tensor | None = None,
        perceptual_loss=None,
        extra: dict[str, tuple[torch.Tensor, float]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_pixel = self.pixel_criterion(preds, labels)
        total = self.pixel_weight * loss_pixel
        parts: dict[str, float] = {"pixel": float(loss_pixel.detach().cpu())}

        if mouth_masks is not None and self.mouth_weight > 0:
            loss_mouth = mouth_l1_loss(preds, labels, mouth_masks)
            total = total + self.mouth_weight * loss_mouth
            parts["mouth"] = float(loss_mouth.detach().cpu())

        if mouth_masks is not None and self.mouth_gradient_weight > 0:
            loss_grad = mouth_gradient_loss(preds, labels, mouth_masks)
            total = total + self.mouth_gradient_weight * loss_grad
            parts["mouth_grad"] = float(loss_grad.detach().cpu())

        if perceptual_loss is not None and self.perceptual_weight > 0:
            loss_perc = perceptual_loss(preds, labels)
            total = total + self.perceptual_weight * loss_perc
            parts["percep"] = float(loss_perc.detach().cpu())

        if extra:
            for name, (lt, w) in extra.items():
                total = total + w * lt
                parts[name] = float(lt.detach().cpu())

        parts["total"] = float(total.detach().cpu())
        return total, parts

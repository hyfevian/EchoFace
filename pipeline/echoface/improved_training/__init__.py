"""EchoFace 现代训练组件包。

包含:
- EMA / Cosine / grad_clip / AMP / 完整断点续训（train_template）
- 嘴部 ROI L1、嘴部梯度 L1、时序 delta、Huber 时序一致性（unified_losses）
- VGG19 / VGG-Face 感知损失（已内置 ImageNet 归一化）

所有现代组件均为 opt-in，默认值与原 baseline 行为对齐，可单独开关做消融。
"""

from .perceptual_loss import PerceptualLoss, MultiLayerPerceptualLoss, VGGfacePerceptualLoss
from .unified_losses import (
    EchoFaceLoss,
    mouth_l1_loss,
    temporal_delta_losses,
    huber_temporal_loss,
)
from .train_template import (
    ModelEMA,
    TrainingLogger,
    build_optimizer,
    build_cosine_scheduler,
    save_full_checkpoint,
    resume_if_any,
    backward_step,
)

__all__ = [
    "PerceptualLoss",
    "MultiLayerPerceptualLoss",
    "VGGfacePerceptualLoss",
    "EchoFaceLoss",
    "mouth_l1_loss",
    "temporal_delta_losses",
    "huber_temporal_loss",
    "ModelEMA",
    "TrainingLogger",
    "build_optimizer",
    "build_cosine_scheduler",
    "save_full_checkpoint",
    "resume_if_any",
    "backward_step",
]

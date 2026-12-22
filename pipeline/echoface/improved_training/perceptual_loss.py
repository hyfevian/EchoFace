"""VGG19 感知损失 + VGG-Face 感知损失。

VGG19 版 (PerceptualLoss / MultiLayerPerceptualLoss):
- 补 ImageNet 归一化 (mean/std)。原版直接把 [0,1] 原图喂给 VGG,特征尺度不对,
  感知损失数值不稳定。本版在 __call__ 内对输入做 ImageNet 归一化。
- 其余保持与原版一致: VGG 冻结 + .eval() + 只在 __init__ 建一次 + real 侧 no_grad。
- 默认单层 conv_3_3 (features[14]) —— 刻意不改层,对齐 project_memory 教训:
  "Perceptual loss layer changes ... cause model training divergence"。

VGG-Face 版 (VGGfacePerceptualLoss):
- 使用 InceptionResnetV1 架构,在 VGGFace2 数据集上预训练 (人脸识别任务)。
- 人脸识别特征比通用 ImageNet 特征对唇部细节更敏感,可提升唇形同步质量。
- 从多个中间层提取特征,加权 MSE 求和。
- 首使用时自动下载 VGGFace2 权重 (~107MB, 缓存到 ~/.cache/torch/)。
- 如果网络不可达,自动降级到 VGG19 PerceptualLoss。
"""

from __future__ import annotations

import logging
import warnings

import torch
import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger(__name__)

# ImageNet 统计量 (VGG19_Weights.IMAGENET1K_V1 的预处理期望)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _make_norm_buffers(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(_IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return mean, std


class PerceptualLoss:
    """单层 VGG19 感知损失 (conv_3_3, 与原版一致) + ImageNet 归一化。

    输入应为 [0,1] 范围的图像张量 (B,3,H,W)。
    当 input_bgr=True（OpenCV cv2.imread 加载的 BGR 张量）时，
    会先翻转为 RGB 再做 ImageNet mean/std 归一化。
    """

    CONV_3_3_LAYER = 14

    def __init__(
        self,
        criterion: nn.Module,
        device: torch.device,
        layer: int = CONV_3_3_LAYER,
        input_bgr: bool = True,
    ):
        self.criterion = criterion
        self.device = device
        self.layer = layer
        self.input_bgr = input_bgr
        self.content_func = self._build_content_func(layer)
        self._mean, self._std = _make_norm_buffers(device)

    def _build_content_func(self, layer: int) -> nn.Sequential:
        weights = tv_models.VGG19_Weights.IMAGENET1K_V1
        cnn = tv_models.vgg19(weights=weights).features.to(self.device).eval()
        for p in cnn.parameters():
            p.requires_grad_(False)
        model = nn.Sequential()
        for i, sub in enumerate(cnn):
            model.add_module(str(i), sub)
            if i == layer:
                break
        return model.to(self.device).eval()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_bgr:
            x = x.flip(1)
        return (x - self._mean) / self._std

    def __call__(self, fake_im: torch.Tensor, real_im: torch.Tensor) -> torch.Tensor:
        f_fake = self.content_func(self._normalize(fake_im))
        with torch.no_grad():
            f_real = self.content_func(self._normalize(real_im))
        return self.criterion(f_fake, f_real)


class MultiLayerPerceptualLoss:
    """多层 VGG19 感知损失 (opt-in)。

    默认在 relu2_2 (idx 8) / relu3_3 (idx 15) / relu4_2 (idx 22) 三处取特征,
    各层 MSE 加权求和。

    ⚠️ memory 风险: project_memory 记录"改感知层导致训练发散"。本类为可选能力,
    默认不启用; 启用前建议用小权重 (如 1e-3 量级) 并做与单层的 A/B 验证。
    输入应为 [0,1] 范围的 RGB 张量。
    """

    DEFAULT_LAYERS = (8, 15, 22)  # relu2_2, relu3_3, relu4_2

    def __init__(
        self,
        criterion: nn.Module,
        device: torch.device,
        layers: tuple[int, ...] = DEFAULT_LAYERS,
        weights: list[float] | None = None,
        input_bgr: bool = True,
    ):
        self.criterion = criterion
        self.device = device
        self.layers = tuple(layers)
        self.input_bgr = input_bgr
        n = len(self.layers)
        self.weights = [1.0 / n] * n if weights is None else list(weights)
        if len(self.weights) != n:
            raise ValueError(f"weights 长度 {len(self.weights)} != layers 长度 {n}")

        weights_api = tv_models.VGG19_Weights.IMAGENET1K_V1
        cnn = tv_models.vgg19(weights=weights_api).features.to(device).eval()
        for p in cnn.parameters():
            p.requires_grad_(False)
        self.model = cnn
        self._feats: dict[int, torch.Tensor] = {}
        for idx in self.layers:
            self.model[idx].register_forward_hook(self._make_hook(idx))
        self._mean, self._std = _make_norm_buffers(device)

    def _make_hook(self, idx: int):
        def hook(_module, _inp, out):
            self._feats[idx] = out
        return hook

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_bgr:
            x = x.flip(1)
        return (x - self._mean) / self._std

    def _extract(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        self._feats.clear()
        self.model(self._normalize(x))
        return dict(self._feats)

    def __call__(self, fake_im: torch.Tensor, real_im: torch.Tensor) -> torch.Tensor:
        f_fake = self._extract(fake_im)
        with torch.no_grad():
            f_real = self._extract(real_im)
        loss = f_fake[self.layers[0]].new_zeros(())
        for w, idx in zip(self.weights, self.layers):
            loss = loss + w * self.criterion(f_fake[idx], f_real[idx].detach())
        return loss


# ============================================================
# VGG-Face 感知损失
# ============================================================
# InceptionResnetV1 的中间层,用于提取多尺度特征。
# 选择从浅到深 4 个层,覆盖不同抽象级别:
#   conv2d_4b:  早期特征 (256ch, 空间细节)
#   repeat_1:   中早期特征 (256ch, 纹理)
#   repeat_2:   中期特征 (896ch, 形状)
#   repeat_3:   深层特征 (1792ch, 语义)
_VGGFACE_LAYERS = ('conv2d_4b', 'repeat_1', 'repeat_2', 'repeat_3')
# 各层权重: 浅层小权重,深层大权重 (深层特征更稳定)
_VGGFACE_WEIGHTS = [0.1, 0.2, 0.3, 0.4]


class VGGfacePerceptualLoss:
    """基于 VGGFace2 预训练 InceptionResnetV1 的感知损失。

    使用人脸识别任务预训练的特征提取器,对唇部/面部细节更敏感。
    从 4 个中间层提取特征,按 [0.1, 0.2, 0.3, 0.4] 加权 MSE 求和。

    输入应为 [0,1] 范围的 RGB 张量 (B,3,H,W),任意分辨率均可
    (InceptionResnetV1 内部有 AdaptiveAvgPool2d 兼容不同尺寸)。

    如果 VGGFace2 权重下载失败,自动降级到 VGG19 PerceptualLoss。
    """

    def __init__(
        self,
        criterion: nn.Module,
        device: torch.device,
        layer_names: tuple[str, ...] = _VGGFACE_LAYERS,
        layer_weights: list[float] | None = None,
        fallback: PerceptualLoss | None = None,
    ):
        self.criterion = criterion
        self.device = device
        self.layer_names = tuple(layer_names)
        n = len(self.layer_names)
        self.layer_weights = [1.0 / n] * n if layer_weights is None else list(layer_weights)
        if len(self.layer_weights) != n:
            raise ValueError(f"layer_weights 长度 {len(self.layer_weights)} != layer_names 长度 {n}")

        self.fallback = fallback
        self._model = self._build_model()
        self._feats: dict[str, torch.Tensor] = {}

    def _build_model(self) -> nn.Module | None:
        """构建 InceptionResnetV1 并注册 forward hook。"""
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            logger.warning("facenet-pytorch not installed, falling back to VGG19 PerceptualLoss")
            return None

        try:
            model = InceptionResnetV1(pretrained='vggface2')
            model = model.to(self.device).eval()
            for p in model.parameters():
                p.requires_grad_(False)

            # 注册 hook
            for name in self.layer_names:
                layer = getattr(model, name, None)
                if layer is None:
                    logger.warning(f"Layer '{name}' not found in InceptionResnetV1, skipping")
                    continue
                if isinstance(layer, nn.Sequential):
                    # 对于 Sequential 层,取最后一个子模块注册 hook
                    layer[-1].register_forward_hook(self._make_hook(name))
                else:
                    layer.register_forward_hook(self._make_hook(name))

            logger.info("VGGfacePerceptualLoss: using InceptionResnetV1 (VGGFace2 pretrained)")
            return model
        except Exception as e:
            logger.warning(f"Failed to load VGGFace2 weights ({e}), falling back to VGG19 PerceptualLoss")
            return None

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self._feats[name] = out
        return hook

    def _extract(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._feats.clear()
        self._model(x)
        return dict(self._feats)

    def __call__(self, fake_im: torch.Tensor, real_im: torch.Tensor) -> torch.Tensor:
        # 降级到 VGG19（仅构建一次并缓存）
        if self._model is None:
            if self.fallback is None:
                self.fallback = PerceptualLoss(self.criterion, self.device)
            return self.fallback(fake_im, real_im)

        # VGGFace2 特征提取
        f_fake = self._extract(fake_im)
        with torch.no_grad():
            f_real = self._extract(real_im)

        loss = torch.tensor(0.0, device=self.device)
        for w, name in zip(self.layer_weights, self.layer_names):
            if name not in f_fake or name not in f_real:
                continue
            loss = loss + w * self.criterion(f_fake[name], f_real[name].detach())
        return loss

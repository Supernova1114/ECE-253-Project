"""Original Zero-DCE losses and optional input-relative objectives."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kernels = torch.tensor([
            [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 1, -1], [0, 0, 0]],
            [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 1, 0], [0, -1, 0]],
        ], dtype=torch.float32).unsqueeze(1)
        self.register_buffer("kernels", kernels)

    def forward(self, original, enhanced):
        original = F.avg_pool2d(original.mean(1, keepdim=True), 4)
        enhanced = F.avg_pool2d(enhanced.mean(1, keepdim=True), 4)
        delta = F.conv2d(original, self.kernels, padding=1) - F.conv2d(
            enhanced, self.kernels, padding=1)
        return delta.square().sum(1, keepdim=True)


class ExposureControlLoss(nn.Module):
    def __init__(self, patch_size=16, target=0.6):
        super().__init__()
        self.patch_size = patch_size
        self.target = target

    def forward(self, image):
        local_mean = F.avg_pool2d(image.mean(1, keepdim=True), self.patch_size)
        return (local_mean - self.target).square().mean()


class MarginExposureLoss(ExposureControlLoss):
    def __init__(self, patch_size=16, target=0.4, margin=0.08):
        super().__init__(patch_size, target)
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Exposure margin must be finite and nonnegative")
        self.margin = margin

    def forward(self, image):
        brightness = F.avg_pool2d(image.mean(1, keepdim=True), self.patch_size)
        return F.relu((brightness - self.target).abs() - self.margin).square().mean()


class AdaptiveExposureLoss(ExposureControlLoss):
    def __init__(self, patch_size=16, target=0.4, window=64, gamma=0.30,
                 minimum=0.25, maximum=0.55):
        super().__init__(patch_size, target)
        if not isinstance(window, int) or window < patch_size:
            raise ValueError("Adaptive window must be an integer at least as large as exposure_patch")
        if not (math.isfinite(gamma) and gamma >= 0 and 0 <= minimum <= target <= maximum <= 1):
            raise ValueError("Require finite gamma >= 0 and 0 <= minimum <= target <= maximum <= 1")
        self.window, self.gamma = window, gamma
        self.minimum, self.maximum = minimum, maximum

    @torch.no_grad()
    def target_map(self, original):
        gray = original.mean(1, keepdim=True)
        before = (self.window - 1) // 2
        after = self.window - 1 - before
        # Separable stride-one box filter, with replicated border pixels.
        low = F.avg_pool2d(F.pad(gray, (before, after, 0, 0), mode="replicate"),
                           (1, self.window), stride=1)
        low = F.avg_pool2d(F.pad(low, (0, 0, before, after), mode="replicate"),
                           (self.window, 1), stride=1)
        local = F.avg_pool2d(gray, self.patch_size)
        aligned = F.avg_pool2d(low, self.patch_size)
        return (self.target + self.gamma * (local - aligned)).clamp(self.minimum, self.maximum)

    def forward(self, original, enhanced):
        brightness = F.avg_pool2d(enhanced.mean(1, keepdim=True), self.patch_size)
        return (brightness - self.target_map(original)).square().mean()


class ChromaticityPreservationLoss(nn.Module):
    def forward(self, original, enhanced):
        epsilon = 1e-6
        original, enhanced = original.float(), enhanced.float()
        weight = (original.mean(1, keepdim=True) / 0.05).clamp(0, 1)
        input_chroma = original / (original.sum(1, keepdim=True) + epsilon)
        output_chroma = enhanced / (enhanced.sum(1, keepdim=True) + epsilon)
        difference = (output_chroma - input_chroma).abs().mean(1, keepdim=True)
        return (weight * difference).sum() / (weight.sum() + epsilon)


class ColorConstancyLoss(nn.Module):
    def forward(self, image):
        red, green, blue = image.mean((2, 3), keepdim=True).chunk(3, dim=1)
        squared_differences = torch.cat(((red-green).square(), (red-blue).square(),
                                         (blue-green).square()), dim=1)
        # Same forward formula as sqrt(sum(diff**4)); defined gradient at zero.
        return torch.linalg.vector_norm(squared_differences, dim=1, keepdim=True)


class IlluminationSmoothnessLoss(nn.Module):
    def forward(self, curves):
        batch, _, height, width = curves.shape
        vertical = (curves[:, :, 1:, :] - curves[:, :, :-1, :]).square().sum()
        horizontal = (curves[:, :, :, 1:] - curves[:, :, :, :-1]).square().sum()
        # Deliberately do not divide by the 24 curve channels (official behavior).
        return 2 * (vertical / ((height-1)*width) +
                    horizontal / (height*(width-1))) / batch


class ZeroDCELoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights = dict(config["weights"])
        chroma_weight = self.weights.get("chroma", 0)
        if not math.isfinite(chroma_weight) or chroma_weight < 0:
            raise ValueError("Chroma weight must be finite and nonnegative")
        self.chroma = ChromaticityPreservationLoss() if chroma_weight else None
        self.spatial = SpatialConsistencyLoss()
        patch, target = config.get("exposure_patch", 16), config["exposure_target"]
        mode = config.get("exposure_mode", "original")
        if mode == "original":
            self.exposure = ExposureControlLoss(patch, target)
        elif mode == "margin":
            self.exposure = MarginExposureLoss(patch, target, config.get("exposure_margin", 0.08))
        elif mode == "adaptive":
            self.exposure = AdaptiveExposureLoss(patch, target, **config.get("adaptive", {}))
        else:
            raise ValueError(f"Unknown exposure_mode: {mode}")
        self.color = ColorConstancyLoss()
        self.smoothness = IlluminationSmoothnessLoss()

    def forward(self, original, enhanced, curves):
        # Float32 loss computation also applies when network autocast is enabled.
        original, enhanced, curves = original.float(), enhanced.float(), curves.float()
        exposure = (self.exposure(original, enhanced) if isinstance(self.exposure, AdaptiveExposureLoss)
                    else self.exposure(enhanced))
        components = {
            "spatial": self.spatial(original, enhanced).mean(),
            "exposure": exposure,
            "color": self.color(enhanced).mean(),
            "smoothness": self.smoothness(curves),
        }
        if self.chroma is not None:
            components["chroma"] = self.chroma(original, enhanced)
        total = sum(self.weights[name] * value for name, value in components.items())
        return total, components

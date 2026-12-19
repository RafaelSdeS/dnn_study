"""Phase 3 — Compensation Mechanisms: architectural modifications to kernel-restricted AlexNet.

Each model takes AlexNet3x3FC as its base and adds exactly one compensation mechanism,
isolating its effect on accuracy, efficiency, and quantization.
"""

import torch
import torch.nn as nn
import torch.ao.quantization as tq

from models.baselines import SymmetricPad2d, he_init


def _float_functional():
    return torch.nn.quantized.FloatFunctional()


# ─── AlexNetBottleneck ────────────────────────────────────────────────────────

class _AlexBottleneck(nn.Module):
    """1×1 squeeze → k×k → 1×1 expand bottleneck block, no residual. kernel_size=2 (phase_13_bottleneck_fire): the 2×2
    behind SymmetricPad2d at stride 1 (`_conv_bn`); the default 3 builds the same Sequential as before."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, reduction: int = 4, kernel_size: int = 3):
        super().__init__()
        mid_ch = max(out_ch // reduction, 32)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=False),
            *_conv_bn(mid_ch, mid_ch, kernel_size, stride), nn.ReLU(inplace=False),
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.block(x)


class AlexNetBottleneck(nn.Module):
    """Bottleneck blocks — 1×1→3×3→1×1 per stage, reduces params with same 3×3 core.

    Architecture: 5 stages of 1×1→3×3→1×1 bottleneck blocks (reduction=4), GAP head.
    Bottleneck squeezes channels to 1/4 before the 3×3, reducing FLOPs and params.
    Expected top-1: ~12-18% (bottleneck + GAP cuts params dramatically; may underfit).
    Size: ~50 MB FP32 / ~13 MB INT8.
    Training speed: medium (bottleneck reduces per-stage cost; GAP removes large FC).
    QAT: full — Conv-BN-ReLU triples fuseable throughout nested blocks.
    Trade-off: parameter efficiency via bottleneck + GAP vs raw FC capacity.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            _AlexBottleneck(3, 64, stride=2),
            nn.MaxPool2d(2),
            _AlexBottleneck(64, 192),
            nn.MaxPool2d(2),
            _AlexBottleneck(192, 384),
            _AlexBottleneck(384, 256),
            _AlexBottleneck(256, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetFactorized ────────────────────────────────────────────────────────

class AlexNetFactorized(nn.Module):
    """1×3 + 3×1 asymmetric pairs — Inception-style spatial factorization.

    Architecture: each stage replaces a single 3×3 conv with a 1×3 followed by a 3×1 conv.
    Same channel progression as AlexNet3x3FC. Factorized convolutions have the same receptive
    field as 3×3 but ~33% fewer parameters and FLOPs per stage.
    Expected top-1: ~10-15% (factorization adds asymmetry; may hurt for small images).
    Size: ~200 MB FP32 / ~50 MB INT8.
    Training speed: similar to AlexNet3x3FC (slightly fewer FLOPs per stage).
    QAT: full — Conv-BN-ReLU fuseable, asymmetric kernels supported by fbgemm.
    Trade-off: parameter efficiency via factorization vs representational completeness.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            # Stage 1: 1×3 → 3×1 pair (two MaxPools to compensate for no stride=2 conv)
            nn.Conv2d(3, 64, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.Conv2d(64, 64, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 64→32
            nn.MaxPool2d(2),  # 32→16
            # Stage 2
            nn.Conv2d(64, 192, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False),
            nn.Conv2d(192, 192, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 16→8
            # Stage 3
            nn.Conv2d(192, 384, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=False),
            nn.Conv2d(384, 384, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=False),
            # Stage 4
            nn.Conv2d(384, 256, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            # Stage 5
            nn.Conv2d(256, 256, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 36, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetGroupConv ─────────────────────────────────────────────────────────

class AlexNetGroupConv(nn.Module):
    """Grouped convolutions (groups=4) — reduces cross-channel mixing cost by 4×.

    Architecture: 5 stages of 3×3 grouped conv (groups=4 for stages 2-5, groups=1 for
    stage 1 since 3 channels are not divisible by 4), BatchNorm, same channel widths as
    AlexNet3x3FC (all divisible by 4), AdaptiveAvgPool(6×6), 3-layer FC head.
    Grouped convolutions partition channels into 4 independent groups, reducing parameter
    count and FLOPs by ~4× at the cost of cross-group information mixing.
    Expected top-1: ~10-18% (grouped conv saves params; cross-group isolation hurts).
    Size: ~60 MB FP32 / ~15 MB INT8.
    Training speed: medium (grouped convolutions reduce FLOPs but FC head still expensive).
    QAT: full — flat Sequential, Conv-BN-ReLU fuseable; fbgemm supports grouped convolutions.
    Trade-off: parameter efficiency via grouping vs full cross-channel information mixing.
    Note: channel counts 64, 192, 384, 256 are all divisible by groups=4.
    """

    def __init__(self, num_classes: int = 200, groups: int = 4):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            # Stage 1: groups=1 (3 input channels not divisible by 4)
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # Stage 2
            nn.Conv2d(64, 192, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # Stage 3
            nn.Conv2d(192, 384, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=False),
            # Stage 4
            nn.Conv2d(384, 256, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            # Stage 5
            nn.Conv2d(256, 256, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 36, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetDepthwiseSep ──────────────────────────────────────────────────────

class AlexNetDepthwiseSep(nn.Module):
    """Depthwise separable convolutions — MobileNet-style spatial factorization.

    Architecture: 5 stages of DW 3×3 + PW 1×1 (replacing standard 3×3), BatchNorm after
    each, same channel widths as AlexNet3x3FC, AdaptiveAvgPool(1×1), single Linear head.
    DW separable: ~8-9× fewer FLOPs and params than standard 3×3 per stage. GAP head avoids
    the large FC since parameter savings from DW already justify this change.
    Expected top-1: ~10-15% (DW reduces cross-channel mixing; GAP head is lightweight).
    Size: ~8 MB FP32 / ~2 MB INT8.
    Training speed: fast (DW separable dramatically reduces computation).
    QAT: full — flat Sequential, DW+PW Conv-BN-ReLU pairs fuseable; fbgemm supports depthwise.
    Trade-off: efficiency via DW factorization vs accuracy from full cross-channel conv.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            # Stage 1: DW on 3 channels (groups=3), then PW to 64
            nn.Conv2d(3, 3, 3, stride=2, padding=1, groups=3, bias=False),
            nn.BatchNorm2d(3), nn.ReLU(inplace=False),
            nn.Conv2d(3, 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # Stage 2
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.Conv2d(64, 192, 1, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # Stage 3
            nn.Conv2d(192, 192, 3, padding=1, groups=192, bias=False),
            nn.BatchNorm2d(192), nn.ReLU(inplace=False),
            nn.Conv2d(192, 384, 1, bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=False),
            # Stage 4
            nn.Conv2d(384, 384, 3, padding=1, groups=384, bias=False),
            nn.BatchNorm2d(384), nn.ReLU(inplace=False),
            nn.Conv2d(384, 256, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            # Stage 5
            nn.Conv2d(256, 256, 3, padding=1, groups=256, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetResidual ──────────────────────────────────────────────────────────

class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (Sigmoid-based, not QAT-friendly).

    Note: SE uses Sigmoid which is unsupported by fbgemm. Disable for QAT (use_se=False).
    """

    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid), nn.ReLU(inplace=False),
            nn.Linear(mid, ch), nn.Sigmoid(),
        )

    def forward(self, x):
        s = self.pool(x).flatten(1)
        return x * self.fc(s).view(x.size(0), -1, 1, 1)


def _conv_bn(in_ch: int, out_ch: int, k: int, stride: int = 1, groups: int = 1) -> list:
    """Conv + BN with 'same' padding: odd k pads k // 2; k=2 gets SymmetricPad2d (C2sp, Wu et al. NeurIPS 2019) before a
    stride-1 conv and no padding when strided -- the rule VGGAdapted and AlexNetAdapted follow. groups = in_ch: depthwise."""
    assert k % 2 or k == 2, k
    pad = [SymmetricPad2d()] if k == 2 and stride == 1 else []
    return pad + [nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2 if k % 2 else 0, groups=groups, bias=False),
                  nn.BatchNorm2d(out_ch)]


class _ResBlock(nn.Module):
    """Two convolutions (3×3 by default) with BatchNorm and a residual skip connection. kernel_size sets both convs,
    first_kernel only the first (phase_13_hybrids: AlexNet's 11x11 conv1 opening the first block); the 1x1 projection
    shortcut when the shape changes is He et al. 2016's option B (Sec. 3.3)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = False, kernel_size: int = 3,
                 first_kernel: int | None = None):
        super().__init__()
        self.block = nn.Sequential(
            *_conv_bn(in_ch, out_ch, first_kernel or kernel_size, stride), nn.ReLU(inplace=False),
            *_conv_bn(out_ch, out_ch, kernel_size),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.se = _SEBlock(out_ch) if use_se else None
        self.skip_add = _float_functional()  # add_relu: ReLU fused into the add (Jacob et al. 2018; torchvision QuantizableBasicBlock)

    def forward(self, x):
        out = self.block(x)
        if self.se is not None:
            out = self.se(out)
        return self.skip_add.add_relu(out, self.shortcut(x))


class AlexNetResidual(nn.Module):
    """Residual skip connections — most impactful single upgrade for small 3×3 CNNs.

    Architecture: 5 residual blocks (pair of 3×3 conv + BN + ReLU + FloatFunctional add),
    same channel widths as AlexNet3x3FC, AdaptiveAvgPool(6×6), 3-layer FC head.
    Optional SE blocks add channel attention after each residual pair (use_se=True);
    disable for QAT since Sigmoid is not fbgemm-compatible.
    Expected top-1: ~20-30% (residuals are the single most impactful upgrade for small CNNs).
    Size: ~220 MB FP32 / ~55 MB INT8 (same FC head; backbone params similar).
    Training speed: slow (large FC head; SE adds overhead when enabled).
    QAT: full without SE (use_se=False, default). SE uses Sigmoid — disable for INT8.
    Trade-off: residual optimization stability vs plain feedforward; most research-relevant.
    """

    def __init__(self, num_classes: int = 200, use_se: bool = False):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            _ResBlock(3, 64, stride=2, use_se=use_se),
            nn.MaxPool2d(2),
            _ResBlock(64, 192, use_se=use_se),
            nn.MaxPool2d(2),
            _ResBlock(192, 384, use_se=use_se),
            _ResBlock(384, 256, use_se=use_se),
            _ResBlock(256, 256, use_se=use_se),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 36, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetFire ──────────────────────────────────────────────────────────────

class _FireModule(nn.Module):
    """SqueezeNet Fire module: 1×1 squeeze → parallel 1×1 + k×k expand, concatenated. kernel_size=2
    (phase_13_bottleneck_fire): the spatial expand is 2×2 behind SymmetricPad2d (`_conv_bn`); it keeps the attribute name
    `expand3` so the trained checkpoints' keys stay put, and the default 3 builds the same modules as before."""

    def __init__(self, in_ch: int, squeeze_ch: int, expand_ch: int, kernel_size: int = 3):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_ch, squeeze_ch, 1, bias=False),
            nn.BatchNorm2d(squeeze_ch), nn.ReLU(inplace=False),
        )
        self.expand1 = nn.Sequential(
            nn.Conv2d(squeeze_ch, expand_ch, 1, bias=False),
            nn.BatchNorm2d(expand_ch), nn.ReLU(inplace=False),
        )
        self.expand3 = nn.Sequential(*_conv_bn(squeeze_ch, expand_ch, kernel_size), nn.ReLU(inplace=False))
        # expand1/expand3 are independently observed under QAT, so a bare torch.cat
        # post-convert concatenates int8 tensors with mismatched scale/zero-point
        # (ATen silently requantizes into the first branch's qparams, adding noise).
        # FloatFunctional.cat gives the concat its own observer -> one shared qparam.
        self.cat = _float_functional()

    def forward(self, x):
        s = self.squeeze(x)
        return self.cat.cat([self.expand1(s), self.expand3(s)], dim=1)


class _MixConv(nn.Module):
    """One conv whose filters are half 3x3, half 2x2 (phase_13_unit_hybrids): MixConv's equal channel partition (Tan & Le,
    BMVC 2019) on a dense conv -- two Conv-BN-ReLU branches on the same input, concatenated through FloatFunctional.cat
    for the reason _FireModule gives. Both branches keep the map ('same' 3x3, C2sp or strided 2x2: `_conv_bn`)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.k3 = nn.Sequential(*_conv_bn(in_ch, out_ch // 2, 3, stride), nn.ReLU(inplace=False))
        self.k2 = nn.Sequential(*_conv_bn(in_ch, out_ch - out_ch // 2, 2, stride), nn.ReLU(inplace=False))
        self.cat = _float_functional()

    def forward(self, x):
        return self.cat.cat([self.k3(x), self.k2(x)], dim=1)


class AlexNetFire(nn.Module):
    """Fire modules (SqueezeNet-style) — aggressive channel compression with multi-scale expand.

    Architecture: 5 Fire stages (1×1 squeeze → parallel 1×1 + 3×3 expand, concatenated),
    matching AlexNet3x3FC's channel progression (out: 64→192→384→256→256), GAP head.
    Fire modules compress the squeeze path to 1/4 of output channels, then expand with two
    parallel paths — pure channel mixing (1×1) and spatial mixing (3×3) — concatenated.
    Expected top-1: ~10-16% (compression reduces overfitting; parallel expand adds expressivity).
    Size: ~5 MB FP32 / ~1.5 MB INT8.
    Training speed: fast (aggressive squeeze reduces FLOPs; GAP head).
    QAT: full — concat via FloatFunctional (shared qparams); Conv-BN-ReLU fuseable in each branch.
    Trade-off: SqueezeNet-style compression + multi-scale features vs plain 3×3.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        # Each FireModule outputs squeeze_ch → expand_ch × 2 channels
        # Target: 3→64, 64→192, 192→384, 384→256, 256→256
        self.features = nn.Sequential(
            _FireModule(3,   16,  32),   # out: 64
            nn.MaxPool2d(2),
            _FireModule(64,  48,  96),   # out: 192
            nn.MaxPool2d(2),
            _FireModule(192, 96, 192),   # out: 384
            _FireModule(384, 64, 128),   # out: 256
            _FireModule(256, 64, 128),   # out: 256
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


class AlexNetFireBypass(nn.Module):
    """AlexNetFire + one identity bypass (fire4 -> fire5), isolating bypass from Phase 4's stem change.

    Architecture: identical to AlexNetFire (3->64->192->384->256->256, same 5 Fire stages),
    except fire4 and fire5 (the one channel-matched, no-pool-between pair: 256->256) are
    connected by a FloatFunctional identity add — SqueezeNet's "simple bypass," no 1x1
    projection needed since channels already match. See docs/plans/PHASE9_PLAN.md D1/D2.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.stem = nn.Sequential(
            _FireModule(3,   16,  32),   # out: 64
            nn.MaxPool2d(2),
            _FireModule(64,  48,  96),   # out: 192
            nn.MaxPool2d(2),
            _FireModule(192, 96, 192),   # out: 384
        )
        self.fire4 = _FireModule(384, 64, 128)  # out: 256
        self.fire5 = _FireModule(256, 64, 128)  # out: 256 (channel-matched -> bypass target)
        self.skip_add = _float_functional()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.stem(x)
        f4 = self.fire4(x)
        x = self.skip_add.add(self.fire5(f4), f4)
        x = self.pool(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetSE ────────────────────────────────────────────────────────────────

class AlexNetSE(nn.Module):
    """Squeeze-and-Excitation blocks — global channel recalibration per stage.

    Architecture: identical backbone to AlexNet3x3FC (5× 3×3 conv, same channels, no BN),
    with a _SEBlock (global avg pool → FC squeeze → ReLU → FC excitation → Sigmoid scale)
    applied after each conv stage. Same AdaptiveAvgPool(6×6) + 3-layer FC head as AlexNet3x3FC.
    SE recalibrates channel responses by learning per-channel weights from global context,
    compensating for the local-only receptive field of 3×3 kernels.
    Expected top-1: ~15-22% (SE provides global context; modest but consistent improvement).
    Size: ~220 MB FP32 / N/A INT8 (Sigmoid not fbgemm-supported — QAT partial).
    Training speed: slow (5 SE blocks add overhead; large FC head).
    QAT: partial — Sigmoid in SE is not fbgemm-compatible. Disable SE or replace with
    hard-sigmoid approximation (ReLU6(x+3)/6) for full INT8.
    Trade-off: global context via channel attention vs local-only 3×3 receptive field.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.conv1 = nn.Sequential(nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.ReLU(inplace=False))
        self.se1 = _SEBlock(64)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Sequential(nn.Conv2d(64, 192, 3, padding=1), nn.ReLU(inplace=False))
        self.se2 = _SEBlock(192)
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Sequential(nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=False))
        self.se3 = _SEBlock(384)

        self.conv4 = nn.Sequential(nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=False))
        self.se4 = _SEBlock(256)

        self.conv5 = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=False))
        self.se5 = _SEBlock(256)

        self.pool_final = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 36, 4096), nn.ReLU(inplace=False),
            nn.Linear(4096, 4096), nn.ReLU(inplace=False),
            nn.Linear(4096, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.se1(self.conv1(x))
        x = self.pool1(x)
        x = self.se2(self.conv2(x))
        x = self.pool2(x)
        x = self.se3(self.conv3(x))
        x = self.se4(self.conv4(x))
        x = self.se5(self.conv5(x))
        x = self.pool_final(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetSmallKernelWithBN ──────────────────────────────────────────────────

class AlexNetSmallKernelWithBN(nn.Module):
    """AlexNetSmallKernel + BatchNorm + skip connections — fixes severe QAT drop.

    Architecture: 5 conv stages (3×3, narrow channels: 64→128→256→256→256), BatchNorm
    after each Conv (stabilizes activation ranges), skip connections for stages 4–5
    (dimension 256→256 match), AdaptiveAvgPool(1×1), single Linear classifier.
    Same parameter count as AlexNetSmallKernel (~1.6M), same efficient footprint.

    Motivation: AlexNetSmallKernel suffers 9.67pp QAT drop (worst in Phase 2) due to:
      - Narrow channels amplify quantization noise
      - No BatchNorm → activation ranges drift during QAT
      - Poor gradient flow in bottleneck during QAT fine-tuning
    This variant adds structural stability (BN + skip) without changing architecture.

    Expected FP32 top-1: ~46–48% (BN + skip may improve baseline).
    INT8 drop: ~2–4pp (BatchNorm normalizes ranges; per-channel quantization can help further).
    Size: ~18 MB FP32 / ~1.5 MB INT8 (same as original; per-channel uses minimal overhead).
    QAT: full — Conv-BN-ReLU triples fuseable; skip adds via FloatFunctional.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        # Stage 1: 3 → 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(2)

        # Stage 2: 64 → 128
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(2)

        # Stage 3: 128 → 256
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU(inplace=False)

        # Stage 4: 256 → 256 with skip (dimension matches)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU(inplace=False)
        self.skip_add4 = _float_functional()

        # Stage 5: 256 → 256 with skip (dimension matches)
        self.conv5 = nn.Conv2d(256, 256, 3, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(256)
        self.relu5 = nn.ReLU(inplace=False)
        self.skip_add5 = _float_functional()

        self.pool_final = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)

        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = self.relu3(self.bn3(self.conv3(x)))

        # Skip connection: x + conv4
        conv4_out = self.relu4(self.bn4(self.conv4(x)))
        x = self.skip_add4.add(conv4_out, x)

        # Skip connection: x + conv5
        conv5_out = self.relu5(self.bn5(self.conv5(x)))
        x = self.skip_add5.add(conv5_out, x)

        x = self.pool_final(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetDilatedFC ─────────────────────────────────────────────────────────

class AlexNetDilatedFC(nn.Module):
    """All-3×3 AlexNet with dilation=2 in stages 4–5, FC head — receptive field compensation via dilation.

    Architecture: 5 conv stages (all 3×3, dense groups=1), stages 4–5 use dilation=2 with
    padding=2 to recover receptive field lost to kernel restriction. BatchNorm after each Conv
    (stabilizes activation ranges). AdaptiveAvgPool(6×6), 3-layer FC classifier. Paired with
    AlexNetDilatedGAP (same backbone, GAP head) to isolate head type.

    Motivation: Phase 7's H4 hypothesis tests whether dilated convs (dense 3×3 at dilation>1)
    retain Winograd acceleration on cuDNN, vs. the documented expectation that dilation causes
    fallback to implicit-GEMM. Classification backbone test of this hypothesis, extending Phase 6's
    H2 (depthwise ≠ Winograd) and Phase 7's H4 (which only tested dilated in detection heads).

    Expected FP32 top-1: ~42–48% (dilation trades spatial compression for receptive field).
    INT8 drop: ~2–4pp (dilation+BN should be QAT-stable, similar to AlexNet3x3FC).
    Size: ~220 MB FP32 / ~55 MB INT8 (same channels as AlexNet3x3FC; large FC head dominates).
    QAT: full — Conv-BN-ReLU triples fuseable; flat Sequential with hand-written fuse_map.
    Trade-off: receptive field (dilation) vs. spatial compression (kernel size alone).
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),     # 0: stage 1
            nn.BatchNorm2d(64),                                         # 1
            nn.ReLU(inplace=False),                                     # 2
            nn.MaxPool2d(2),                                            # 3
            nn.Conv2d(64, 192, 3, padding=1, bias=False),               # 4: stage 2
            nn.BatchNorm2d(192),                                        # 5
            nn.ReLU(inplace=False),                                     # 6
            nn.MaxPool2d(2),                                            # 7
            nn.Conv2d(192, 384, 3, padding=1, bias=False),              # 8: stage 3
            nn.BatchNorm2d(384),                                        # 9
            nn.ReLU(inplace=False),                                     # 10
            nn.Conv2d(384, 256, 3, padding=2, dilation=2, bias=False),  # 11: stage 4 dilated
            nn.BatchNorm2d(256),                                        # 12
            nn.ReLU(inplace=False),                                     # 13
            nn.Conv2d(256, 256, 3, padding=2, dilation=2, bias=False),  # 14: stage 5 dilated
            nn.BatchNorm2d(256),                                        # 15
            nn.ReLU(inplace=False),                                     # 16
            nn.AdaptiveAvgPool2d((6, 6)),                               # 17
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            nn.Linear(4096, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetDilatedGAP ────────────────────────────────────────────────────────

class AlexNetDilatedGAP(nn.Module):
    """All-3×3 AlexNet with dilation=2 in stages 4–5, GAP head — receptive field compensation via dilation.

    Architecture: 5 conv stages (all 3×3, dense groups=1), stages 4–5 use dilation=2 with
    padding=2 to recover receptive field lost to kernel restriction. BatchNorm after each Conv.
    AdaptiveAvgPool(1×1), single Linear classifier. Paired with AlexNetDilatedFC (same backbone,
    FC head) to isolate head type. Same backbone as AlexNetDilatedFC; this variant plugs directly
    into Phase 6 profiling (configs/profiling.yaml) for Winograd eligibility testing.

    Motivation: Same as AlexNetDilatedFC — test whether dense dilated 3×3 convs trigger Winograd
    acceleration or fall back to implicit-GEMM (Phase 7's H4 hypothesis).

    Expected FP32 top-1: ~42–48% (same backbone as FC variant; head type is orthogonal variable).
    INT8 drop: ~2–4pp (same stabilization via dilation+BN as FC variant).
    Size: ~2.5 MB FP32 / ~0.6 MB INT8 (GAP head eliminates large FC; same conv backbone).
    QAT: full — Conv-BN-ReLU triples fuseable; flat Sequential with hand-written fuse_map.
    Trade-off: receptive field (dilation) vs. spatial compression (kernel size alone).
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),     # 0: stage 1
            nn.BatchNorm2d(64),                                         # 1
            nn.ReLU(inplace=False),                                     # 2
            nn.MaxPool2d(2),                                            # 3
            nn.Conv2d(64, 192, 3, padding=1, bias=False),               # 4: stage 2
            nn.BatchNorm2d(192),                                        # 5
            nn.ReLU(inplace=False),                                     # 6
            nn.MaxPool2d(2),                                            # 7
            nn.Conv2d(192, 384, 3, padding=1, bias=False),              # 8: stage 3
            nn.BatchNorm2d(384),                                        # 9
            nn.ReLU(inplace=False),                                     # 10
            nn.Conv2d(384, 256, 3, padding=2, dilation=2, bias=False),  # 11: stage 4 dilated
            nn.BatchNorm2d(256),                                        # 12
            nn.ReLU(inplace=False),                                     # 13
            nn.Conv2d(256, 256, 3, padding=2, dilation=2, bias=False),  # 14: stage 5 dilated
            nn.BatchNorm2d(256),                                        # 15
            nn.ReLU(inplace=False),                                     # 16
            nn.AdaptiveAvgPool2d(1),                                    # 17
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )
        he_init(self)  # He et al. 2015 (torchvision's VGG/ResNet init) -- every from-scratch model, 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


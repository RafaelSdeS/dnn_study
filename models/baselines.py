"""Phase 1 — Reference Architectures for Tiny ImageNet-200."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.ao.quantization as tq
from torchvision.models import alexnet, mobilenet_v2, vgg16_bn
from torchvision.models.quantization import mobilenet_v2 as mobilenet_v2_qat
from torchvision.models.quantization import resnet18 as resnet18_qat
from torchvision.models.quantization.resnet import QuantizableBasicBlock
from torchvision.models.vgg import VGG, cfgs as VGG_CFGS


class SymmetricPad2d(nn.Module):
    """C2sp (Wu et al., "Convolution with even-sized kernels and symmetric padding", NeurIPS 2019, Sec. 3.3): before a
    stride-1 2x2 conv, split the channels into four groups and pad one pixel on a different corner of each (left-top,
    right-top, left-bottom, right-bottom), so the conv keeps the map size with no net shift. One-sided padding (what
    every Phase 11 2x2 cell used until 2026-10-04) shifts the map 0.5 px per layer toward one corner; their C2sp beats
    it by 2.5% on ImageNet, an artifact the size of the kernel effect measured here. Still a plain 2x2 conv
    (Winograd F(m, 2)-eligible), but each group sees a different 2x2 of the 3x3 window: a stack has a 3x3 stack's
    receptive field (effective width 0.87x; docs/logs/PHASE11_LOG.md "C2sp receptive field"). A 3-channel input (VGG's
    stride-1 stem) fills only three corners, a net -1/6 px shift at that layer only: Wu's exact symmetry needs
    channels % 4 == 0. No observer: the cat of slices of one tensor keeps its quantization parameters."""

    PADS = ((1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1))  # F.pad order: (left, right, top, bottom)

    def forward(self, x):
        groups = torch.tensor_split(x, 4, dim=1)
        return torch.cat([F.pad(g, p) for g, p in zip(groups, self.PADS) if g.size(1)], dim=1)


def _fix_relu_inplace(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU) and child.inplace:
            setattr(module, name, nn.ReLU(inplace=False))
        else:
            _fix_relu_inplace(child)


# ─── AlexNetTV ────────────────────────────────────────────────────────────────

# features[0, 3, 6, 8, 10] -> (kernel, stride, padding), for kernel_size={3,2} below. Chosen so
# every pool's output size matches the original 11x11/5x5/3x3 network's exactly (verified at
# 64x64: pool outputs 7, 3, 1 for both variants, same as the original).
_ALEXNET_SPEC_3 = [(3, 4, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1)]
_ALEXNET_SPEC_2 = [(2, 4, 0), (2, 1, 1), (2, 1, 1), (2, 1, 0), (2, 1, 1)]
# Per-layer 3x3/2x2 mixes for the Phase 11 mixed-kernel comparison: each entry picks, per conv
# position, the matching tuple from _ALEXNET_SPEC_3/_ALEXNET_SPEC_2 above (no new padding/stride
# geometry). Only 26/30 non-uniform 3/2 combos survive the fixed MaxPool2d(3, stride=2) layers at
# 64x64 input without collapsing to a non-positive spatial size -- these 3 were verified to.
_ALEXNET_KERNEL_SPECS = {
    3: _ALEXNET_SPEC_3,
    2: _ALEXNET_SPEC_2,
    "mixed_alt": [_ALEXNET_SPEC_2[0], _ALEXNET_SPEC_3[1], _ALEXNET_SPEC_2[2], _ALEXNET_SPEC_3[3], _ALEXNET_SPEC_2[4]],
    "mixed_early3": [_ALEXNET_SPEC_3[0], _ALEXNET_SPEC_3[1], _ALEXNET_SPEC_3[2], _ALEXNET_SPEC_2[3], _ALEXNET_SPEC_2[4]],
    "mixed_early2": [_ALEXNET_SPEC_2[0], _ALEXNET_SPEC_2[1], _ALEXNET_SPEC_2[2], _ALEXNET_SPEC_3[3], _ALEXNET_SPEC_3[4]],
}
_ALEXNET_CONV_INDICES = [0, 3, 6, 8, 10]


def he_init(module: nn.Module) -> None:
    """torchvision VGG's from-scratch init: He et al. 2015 (kaiming normal, fan_out) for convs, N(0, 0.01) for
    Linears (Krizhevsky et al. 2012's init). Since 2026-10-03 every from-scratch model in the study calls it, so the
    whole Phase 11 program shares one init; before, some classes kept PyTorch's default (below).

    Neither torchvision's AlexNet nor the hand-written CNNs in models/alexnet_variants.py define
    any weight init, so every conv falls back to PyTorch's nn.Conv2d default (kaiming_uniform_
    with a=sqrt(5), i.e. std=sqrt(1/(3*fan_in))) -- sqrt(6) smaller per layer than He. That
    compounds across layers until the logits come out at std ~0.01, i.e. the net starts *on* the
    loss=ln(num_classes) plateau, where the gradient is ~1e-4 and Adam's normalized update
    becomes a random walk that kills ReLUs monotonically. Without BatchNorm to rescale, a run
    either escapes the plateau or reaches 100% dead ReLUs -- an absorbing state (zero gradient,
    loss pinned at ln(num_classes) forever). Which one happens is luck: alexnet_tv_mixed_early2
    died on PCAD at two different seeds while mixed_alt/_early3 escaped, and mixed_early3 died
    locally while mixed_early2 escaped; alexnet_stacked_fc_nobn (10 convs + FC head, the deepest
    no-BN case) died too (docs/logs/PHASE11_LOG.md, 2026-09-17). torchvision's VGG never hits
    this because its constructor applies exactly the init below -- which is why vgg16 trains
    from scratch here while the no-BN AlexNets are a coin flip.

    BatchNorm variants are insensitive to it (BN normalizes the preceding layer's scale away),
    so applying this uniformly across a BN ablation changes only the no-BN cells -- the ones
    that were broken. Never call it on pretrained weights: it would overwrite them.
    """
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)


class AlexNetTV(nn.Module):
    """Torchvision AlexNet, fine-tuned for 200 classes.

    Architecture: 5 conv stages with large kernels (11×11, 5×5, then 3×3), FC head.
    Expected top-1: ~27-30% (pretrained weights give strong feature initialization).
    Size: ~220 MB FP32 / ~55 MB INT8.
    Training speed: medium (large FC head dominates memory).
    QAT: full — flat Sequential features, easy Conv-BN-ReLU fusion via fuse_map.
    Trade-off: large kernel sizes vs accuracy; classical vs modern architecture.
    Geometry caveat: designed for 224x224. At this study's 64x64 the feature maps go 15→7→3→1
    (conv1 s4 + three MaxPool2d(3, 2)), so the classifier sees a 1x1 map that AdaptiveAvgPool(6, 6)
    merely replicates; the from-scratch AlexNet3x3FC family uses an adapted stride/pool layout
    instead (models/alexnet_variants.py): e.g. AlexNetMixed 45.28% vs alexnet_tv_mixed_alt_gap
    27.90% FP32, same Phase 11 protocol/init/GAP head, single seed. Also, with
    kernel_size=3/2 the s4 conv1 no longer overlaps -- it reads only 56%/25% of the input pixels
    (100% for the original 11x11) -- so this is not a pure kernel ablation.
    kernel_size=3 or 2 replaces all 5 convs with that kernel; kernel_size="mixed_alt"/
    "mixed_early3"/"mixed_early2" replaces them with a per-layer 3x3/2x2 mix (see
    _ALEXNET_KERNEL_SPECS), keeping channels/pool structure -- for the kernel-restriction
    comparison (Phase 11). head="gap" (Phase 11 head/BN ablation,
    phase_11_head_bn_ablation.yaml) replaces the 3-layer FC head with AdaptiveAvgPool(1) +
    a single Linear(256, num_classes), holding `features` (and its fuse_map) unchanged.
    """

    def __init__(
        self,
        num_classes: int = 200,
        pretrained: bool = True,
        kernel_size: int | str | None = None,
        head: str = "fc",
    ):
        super().__init__()
        base = alexnet(weights="IMAGENET1K_V1" if pretrained else None)
        base.classifier[6] = nn.Linear(4096, num_classes)
        for name, module in base.features.named_children():
            if isinstance(module, nn.ReLU):
                setattr(base.features, name, nn.ReLU(inplace=False))

        if kernel_size is not None:
            for idx, (k, s, p) in zip(_ALEXNET_CONV_INDICES, _ALEXNET_KERNEL_SPECS[kernel_size]):
                old_conv = base.features[idx]
                base.features[idx] = nn.Conv2d(old_conv.in_channels, old_conv.out_channels, k, stride=s, padding=p)

        self.quant = tq.QuantStub()
        self.features = base.features
        if head == "gap":
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(256, num_classes)
        else:
            self.avgpool = base.avgpool
            self.classifier = base.classifier
        self.dequant = tq.DeQuantStub()
        if not pretrained:
            he_init(self)  # after the head swap: the GAP Linear kept PyTorch's default init until 2026-10-03

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── VGGStyleCNN ──────────────────────────────────────────────────────────────

class VGGStyleCNN(nn.Module):
    """VGG-style deep stacked 3×3 convolutions — small-kernel depth baseline.

    Architecture: 5 stages each with 2× stacked 3×3 conv + BN + ReLU, MaxPool between
    stages, global average pooling head. No pretrained weights.
    Expected top-1: ~35-45% (depth compensates for width reduction vs larger models).
    Size: ~5 MB FP32 / ~1.3 MB INT8.
    Training speed: fast (narrow channels, GAP head).
    QAT: full — flat Sequential, Conv-BN-ReLU fuseable throughout.
    Trade-off: depth via stacked 3×3 vs large single kernels; classic VGG-style design.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False), nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=False),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=False), nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False), nn.MaxPool2d(2),

            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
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


# ─── VGG16 ────────────────────────────────────────────────────────────────────

def _vgg16_stages(cfg: list) -> list[list[int]]:
    """Split torchvision's VGG cfg (e.g. cfgs["D"]) into per-stage channel lists, one list per
    'M' (maxpool) marker, with the markers themselves dropped."""
    stages, stage = [], []
    for v in cfg:
        if v == "M":
            stages.append(stage)
            stage = []
        else:
            stage.append(v)
    return stages


def _vgg16_features(kernel_size: int) -> nn.Sequential:
    """VGG16 features (torchvision cfgs["D"]), from scratch, with BatchNorm -- a 13-layer plain
    conv stack with no normalization does not train (measured on PCAD, jobs 821246/821247:
    loss stuck at ln(200)=5.30 for 22 epochs). kernel_size=3 is the original architecture (all
    convs 3x3/s1/pad1). kernel_size=2 restarts a 1/0 padding alternation at every stage, which
    keeps every stage's pre-pool spatial size -- and so every pooled size -- identical to the
    original (verified at 64x64: pools output 32,16,8,4,2 either way).
    """
    layers: list[nn.Module] = []
    in_ch = 3
    for stage in _vgg16_stages(VGG_CFGS["D"]):
        for i, out_ch in enumerate(stage):
            padding = 1 if kernel_size == 3 or i % 2 == 0 else 0
            layers += [nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
                       nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False)]
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2, 2))
    return nn.Sequential(*layers)


class VGG16(nn.Module):
    """VGG16 (torchvision cfgs["D"]), from scratch, with BatchNorm -- no pretrained weights.

    Architecture: 13 conv layers in 5 stages, FC head -- the original VGG16, which is already
    all-3x3 by design. kernel_size=2 keeps every pooled spatial size identical (see
    _vgg16_features) so both variants share one classifier head; only the kernel changes.
    QAT: full — flat Sequential features, Conv-BN-ReLU fuseable throughout.
    Trade-off: kernel-size restriction below VGG's own native size (Phase 11).
    """

    def __init__(self, num_classes: int = 200, kernel_size: int = 3):
        super().__init__()
        base = VGG(_vgg16_features(kernel_size), num_classes=num_classes)
        _fix_relu_inplace(base)  # base.classifier's ReLUs default to inplace=True

        self.quant = tq.QuantStub()
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── VGGAdapted ───────────────────────────────────────────────────────────────

def _vgg_adapted_features(kernels: tuple, stem_stride: int, pool_kernel: int, pool_count: int) -> nn.Sequential:
    """VGG16's 13 convs (cfgs["D"]) + BN, one kernel (3 or 2) per conv. 3x3 pads 1; 2x2 gets SymmetricPad2d (C2sp,
    as models.alexnet_variants.AlexNetAdapted does), except a strided stem, which pads 0.
    So every stride-1 conv keeps its map and every kernel pattern reaches the same pooled sizes under either pool
    -- VGG16(kernel_size=2)'s 1/0 padding alternation only does that with MaxPool 2x2."""
    layers: list[nn.Module] = []
    in_ch, i = 3, 0
    for stage, channels in enumerate(_vgg16_stages(VGG_CFGS["D"])):
        for out_ch in channels:
            k, stride = kernels[i], stem_stride if i == 0 else 1
            assert k in (2, 3), k
            if k == 2 and stride == 1:
                layers.append(SymmetricPad2d())
            layers += [nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=1 if k == 3 else 0, bias=False),
                       nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False)]
            in_ch, i = out_ch, i + 1
        if stage < pool_count:
            layers.append(nn.MaxPool2d(2, 2) if pool_kernel == 2 else nn.MaxPool2d(3, 2, padding=1))
    assert i == len(kernels), (i, len(kernels))
    return nn.Sequential(*layers)


class VGGAdapted(nn.Module):
    """VGG16 (cfgs["D"] + BN) with one knob per factor of the Phase 11 VGG factorial
    (b752d6cb^:configs/experiments/phase_11_vgg_factorial.yaml, docs/logs/PHASE11_LOG.md "VGG factorial"):
      - kernels: 3 or 2 per conv (13 entries), padding as in _vgg_adapted_features;
      - stem_stride: 1 (VGG) / 2 on the first conv;
      - pool_kernel: 2 (VGG) / 3 = MaxPool2d(3, 2, padding=1) -- overlap only, the map size never changes
        (unlike AlexNetAdapted's pool_kernel=3, which reproduces torchvision AlexNet's shrinking pool);
      - pool_count: 5 (VGG) / 4 (no pool after the last stage);
      - head: "fc" = torchvision VGG's AdaptiveAvgPool(7) + 3 Linears with Dropout(dropout) after the first two
        ReLUs; "gap" = AdaptiveAvgPool(1) + Linear(512, num_classes), no Dropout.
    Final map at 64x64, the same for every kernel pattern and pool kernel: s1/5 pools 2x2, s1/4 4x4, s2/5 1x1, s2/4 2x2.
    The defaults are VGG16(kernel_size=3) layer for layer with the same init (he_init is torchvision VGG's own),
    which is why vgg16's run is reused as the k3/s1/pk2n5/FC+Dropout cell. BN is not a knob: a plain VGG16 does
    not train from scratch (see _vgg16_features).
    pretrained=True loads torchvision's vgg16_bn ImageNet weights: every conv + BN (3x3 only; any stride/pool) and,
    with the FC head, its first two Linears -- the logits Linear stays fresh.
    """

    def __init__(self, num_classes: int = 200, kernels: tuple = (3,) * 13, head: str = "fc", dropout: float = 0.5,
                 stem_stride: int = 1, pool_kernel: int = 2, pool_count: int = 5, pretrained: bool = False):
        super().__init__()
        assert head in ("fc", "gap") and pool_kernel in (2, 3) and pool_count in (4, 5), (head, pool_kernel, pool_count)
        self.quant = tq.QuantStub()
        self.features = _vgg_adapted_features(kernels, stem_stride, pool_kernel, pool_count)
        if head == "gap":
            self.avgpool, self.classifier = nn.AdaptiveAvgPool2d(1), nn.Linear(512, num_classes)
        else:
            # ponytail: Dropout(0.0) rather than no module when dropout=0, so both FC levels keep classifier.0/3/6
            # (vgg16's state_dict layout, the vgg16_bn load below)
            self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
            self.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096), nn.ReLU(inplace=False), nn.Dropout(dropout),
                nn.Linear(4096, 4096), nn.ReLU(inplace=False), nn.Dropout(dropout),
                nn.Linear(4096, num_classes),
            )
        self.dequant = tq.DeQuantStub()
        he_init(self)  # BN keeps PyTorch's weight 1 / bias 0, which is also what torchvision VGG sets
        if pretrained:
            assert set(kernels) == {3}, "ImageNet weights only fit 3x3 convs"
            tv = vgg16_bn(weights="IMAGENET1K_V1")
            pick = lambda seq, cls: [m for m in seq if isinstance(m, cls)]  # noqa: E731
            for conv, bn, tv_conv, tv_bn in zip(pick(self.features, nn.Conv2d), pick(self.features, nn.BatchNorm2d),
                                                pick(tv.features, nn.Conv2d), pick(tv.features, nn.BatchNorm2d), strict=True):
                conv.weight.data.copy_(tv_conv.weight.data)
                bn.load_state_dict(tv_bn.state_dict())
                bn.running_mean -= tv_conv.bias.data  # bias-free conv here: BN(Wx + b) == BN(Wx) with mean - b
            if head == "fc":
                for i in (0, 3):
                    self.classifier[i].load_state_dict(tv.classifier[i].state_dict())

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── ResNet18TV ───────────────────────────────────────────────────────────────

class ResNet18TV(nn.Module):
    """Torchvision ResNet-18 pretrained on ImageNet, fine-tuned for 200 classes.

    Architecture: 4 residual layer groups (2 BasicBlock each), 7×7 stem, GAP head.
    Expected top-1: ~55-65% (pretrained + residual learning significantly helps).
    Size: ~44 MB FP32 / ~11 MB INT8.
    Training speed: fast (lightweight residual blocks).
    QAT: full — uses torchvision's quantizable ResNet18 (QuantizableBasicBlock), whose
    residual add already goes through FloatFunctional.add_relu, so both weights and
    activations are fake-quantized correctly through the skip connection. QuantStub/
    DeQuantStub are already built into QuantizableResNet.forward() (same as
    MobileNetV2TV below) — no external quant/dequant wrapping needed or wanted here.
    Trade-off: residual connections vs no residuals; modern vs classical design.
    Note: 7×7 stem stride=2 + MaxPool reduces 64×64 → 8×8 early, may lose fine detail.
    """

    def __init__(self, num_classes: int = 200, pretrained: bool = True):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        base = resnet18_qat(weights=weights, quantize=False)
        base.fc = nn.Linear(512, num_classes)
        _fix_relu_inplace(base)

        self.base = base

    def forward(self, x):
        return self.base(x)


# ─── ResNetAdapted ────────────────────────────────────────────────────────────

def _resnet_conv(in_ch: int, out_ch: int, k: int, stride: int) -> nn.Conv2d:
    """Odd kernels pad k // 2 (torchvision's 7x7 pad 3 and 3x3 pad 1); a 2x2 pads 0 -- its C2sp pad is a module."""
    return nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2 if k % 2 else 0, bias=False)


class _KernelBasicBlock(QuantizableBasicBlock):
    """torchvision's quantizable BasicBlock with a k1 x k1 conv1 and a k2 x k2 conv2 (3 or 2). A stride-1 2x2 conv gets
    SymmetricPad2d (C2sp) in front; a stride-2 one none (an even map halves exactly, as the 3x3 pad-1 conv does). The
    pads register after the block's own modules, so conv1-bn1-relu and conv2-bn2 stay adjacent for find_fuse_groups."""

    def __init__(self, inplanes: int, planes: int, stride: int, downsample, k1: int, k2: int):
        super().__init__(inplanes, planes, stride, downsample)
        self.conv1, self.conv2 = _resnet_conv(inplanes, planes, k1, stride), _resnet_conv(planes, planes, k2, 1)
        self.pad1 = SymmetricPad2d() if k1 == 2 and stride == 1 else nn.Identity()
        self.pad2 = SymmetricPad2d() if k2 == 2 else nn.Identity()

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(self.pad1(x))))
        out = self.bn2(self.conv2(self.pad2(out)))
        return self.add_relu.add_relu(out, identity)


# stem -> [(kernel, out channels, stride)]; "3deep" = ResNet-C (He, T. et al., CVPR 2019 "Bag of Tricks" Sec. 4.2: the
# 7x7 replaced by three 3x3, 32-32-64 channels, the first with stride 2), "2deep" = the same with 2x2 (C2sp)
RESNET_STEMS = {7: [(7, 64, 2)], 3: [(3, 64, 2)], 2: [(2, 64, 2)],
                "3deep": [(3, 32, 2), (3, 32, 1), (3, 64, 1)], "2deep": [(2, 32, 2), (2, 32, 1), (2, 64, 1)]}


class ResNetAdapted(nn.Module):
    """ResNet-18 (He et al. 2016; torchvision's quantizable one) with the stem and the block kernels as the Phase 11 ResNet
    factors (configs/experiments/phase_11_resnet_kernel_stem.yaml, docs/logs/PHASE11_LOG.md "Noise floors per regime and
    a ResNet block"): stem in RESNET_STEMS, blocks = (conv1, conv2) kernel of every BasicBlock (3 or 2; 2x2 with C2sp,
    Wu et al. NeurIPS 2019). torchvision's own geometry for every cell -- stem stride 2, MaxPool 3x3/s2, map 2x2 at 64px,
    GAP head -- as VGG keeps its own. stem=7, blocks=(3, 3) is ResNet18TV layer for layer, with the same RNG order and
    init (tests/test_registry.py); any other cell re-draws every conv with torchvision's ResNet init (Kaiming normal,
    fan_out). pretrained=True (that cell only) loads its ImageNet weights, logits Linear fresh, as ResNet18TV does."""

    def __init__(self, num_classes: int = 200, stem=7, blocks: tuple = (3, 3), pretrained: bool = False):
        super().__init__()
        assert stem in RESNET_STEMS and set(blocks) <= {2, 3}, (stem, blocks)
        assert not pretrained or (stem, tuple(blocks)) == (7, (3, 3)), "ImageNet weights only fit ResNet-18's own kernels"
        base = resnet18_qat(weights="IMAGENET1K_V1" if pretrained else None, quantize=False)
        logits = nn.Linear(512, num_classes)  # drawn here, as ResNet18TV's fc: the same RNG order; registered last
        if stem == 7:
            layers = [base.conv1, base.bn1, base.relu]
        else:
            layers, in_ch = [], 3
            for k, out_ch, stride in RESNET_STEMS[stem]:
                layers += ([SymmetricPad2d()] if k == 2 and stride == 1 else []) + [
                    _resnet_conv(in_ch, out_ch, k, stride), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=False)]
                in_ch = out_ch
        stages = [base.layer1, base.layer2, base.layer3, base.layer4]
        if tuple(blocks) != (3, 3):
            for stage in stages:
                for i, b in enumerate(stage):
                    stage[i] = _KernelBasicBlock(b.conv1.in_channels, b.conv1.out_channels, b.stride, b.downsample, *blocks)
        self.quant = tq.QuantStub()
        self.features = nn.Sequential(*layers, base.maxpool, *stages)
        self.avgpool, self.classifier = base.avgpool, logits
        self.dequant = tq.DeQuantStub()
        if (stem, tuple(blocks)) != (7, (3, 3)):
            for m in self.features.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        _fix_relu_inplace(self)

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── MobileNetV2TV ────────────────────────────────────────────────────────────

class MobileNetV2TV(nn.Module):
    """Torchvision MobileNetV2 pretrained on ImageNet, fine-tuned for 200 classes.

    Architecture: inverted residual blocks with depthwise separable convolutions,
    linear bottlenecks, width multiplier 1.0. Uses quantization-aware version with
    proper quantized residual additions (FloatFunctional). Replaces final Linear(1280, 1000)
    with Linear(1280, 200).
    Expected top-1: ~55-65% (pretrained weights; efficient for inference).
    Size: ~14 MB FP32 / ~3.5 MB INT8.
    Training speed: fast (depthwise separable convolutions reduce FLOPs ~8-9×).
    QAT: full — quantization-aware model handles residual adds correctly.
    Trade-off: efficiency via depthwise separable convolutions vs accuracy.
    """

    def __init__(self, num_classes: int = 200, pretrained: bool = True):
        super().__init__()
        weights = "IMAGENET1K_V2" if pretrained else None
        base = mobilenet_v2_qat(weights=weights, quantize=False)
        base.classifier[1] = nn.Linear(1280, num_classes)
        _fix_relu_inplace(base)

        self.base = base

    def forward(self, x):
        return self.base(x)



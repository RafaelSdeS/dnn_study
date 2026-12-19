"""Phase 2 — Kernel Restriction Study: AlexNet with enforced kernel sizes."""

import torch.nn as nn
import torch.ao.quantization as tq
from torchvision.models import alexnet

from models.baselines import SymmetricPad2d, he_init
from models.compensation import _AlexBottleneck, _FireModule, _MixConv, _ResBlock, _conv_bn
from models.final_architecture import _BottleneckResBlock, _FireResBlock
from models.tinyhybridnet import InvertedResidual


def _conv_relu(in_c: int, out_c: int, k: int, batch_norm: bool, stride: int = 1, padding: int = 0) -> list:
    """[Conv2d, (BatchNorm2d,) ReLU] -- shared by AlexNetMixed/AlexNetStacked's head/BN ablation
    variants (Phase 11) so the two don't hand-duplicate this block with subtly different bias
    handling."""
    layers = [nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=not batch_norm)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.ReLU(inplace=False))
    return layers


def _pool_and_classifier(head: str, channels: int, fc_spatial: int, num_classes: int,
                         dropout: float = 0.0) -> tuple:
    """(pool_layer, classifier) for head="gap" (AdaptiveAvgPool(1) + single Linear) or "fc"
    (AdaptiveAvgPool(fc_spatial) + the original 3-layer AlexNet FC head). dropout > 0 puts a
    Dropout before the first two Linears, as torchvision's AlexNet does; 0 adds no module at all, so
    every existing caller's state_dict is unchanged. The GAP head never has Dropout."""
    if head == "gap":
        return nn.AdaptiveAvgPool2d(1), nn.Sequential(nn.Flatten(), nn.Linear(channels, num_classes))
    drop = lambda: [nn.Dropout(dropout)] if dropout > 0 else []  # noqa: E731 -- two distinct modules
    classifier = nn.Sequential(
        nn.Flatten(),
        *drop(), nn.Linear(channels * fc_spatial * fc_spatial, 4096),
        nn.ReLU(inplace=False),
        *drop(), nn.Linear(4096, 4096),
        nn.ReLU(inplace=False),
        nn.Linear(4096, num_classes),
    )
    return nn.AdaptiveAvgPool2d((fc_spatial, fc_spatial)), classifier


# ─── AlexNet3x3FC ─────────────────────────────────────────────────────────────

class AlexNet3x3FC(nn.Module):
    """All-3×3 AlexNet, FC head — uniform small kernel baseline for the restriction study.

    Architecture: 5 conv stages (all 3×3, same channels as AlexNetTV), AdaptiveAvgPool(6×6),
    3-layer FC head. NOT identical to AlexNetTV apart from the kernels -- geometry is adapted to
    64x64 input: stem stride 2 (AlexNetTV: 4), two MaxPool2d(2) (AlexNetTV: three MaxPool2d(3, 2)),
    64→32→16→16→8→8 feature maps (AlexNetTV at 64x64 collapses to 1x1 before the classifier), and
    no Dropout in the FC head (AlexNetTV keeps torchvision's two Dropout(0.5)).
    Paired with AlexNet3x3GAP (same backbone, GAP head) to isolate head type as a variable.
    Expected top-1: ~8-12% (from scratch; 3×3 alone insufficient without residuals).
    Size: ~220 MB FP32 / ~55 MB INT8 (large FC head dominates).
    Training speed: slow (same large FC head as original AlexNet).
    QAT: full — flat Sequential, hand-written fuse_map for Conv-ReLU pairs.
    Trade-off: 3×3 vs AlexNetTV's large kernels, but kernel size is NOT the single variable here
    (geometry, dropout, init, and -- in the Phase 2 runs -- protocol also differ from AlexNetTV);
    do not read a gap to AlexNetTV as a pure kernel-size effect. See docs/logs/PHASE11_LOG.md
    ("Geometry confound", 2026-09-24).
    Note: no BatchNorm (matches original AlexNet design for clean kernel-size comparison).
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),    # 0
            nn.ReLU(inplace=False),                        # 1
            nn.MaxPool2d(2),                               # 2
            nn.Conv2d(64, 192, 3, padding=1),              # 3
            nn.ReLU(inplace=False),                        # 4
            nn.MaxPool2d(2),                               # 5
            nn.Conv2d(192, 384, 3, padding=1),             # 6
            nn.ReLU(inplace=False),                        # 7
            nn.Conv2d(384, 256, 3, padding=1),             # 8
            nn.ReLU(inplace=False),                        # 9
            nn.Conv2d(256, 256, 3, padding=1),             # 10
            nn.ReLU(inplace=False),                        # 11
            nn.AdaptiveAvgPool2d((6, 6)),                  # 12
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


# ─── AlexNet2x2GAP ────────────────────────────────────────────────────────────

class AlexNet2x2GAP(nn.Module):
    """All-2×2 AlexNet, GAP head — tests the impact of even-size kernels (no Winograd, no center pixel).

    Architecture: 5 conv stages (all 2×2, no padding, same channels as AlexNet3x3FC),
    AdaptiveAvgPool(1×1), single Linear head. 2×2 kernels reduce spatial dims by 1 per
    layer; GAP absorbs the resulting non-standard spatial sizes.
    Paired with AlexNet2x2FC (same backbone, FC head) to isolate head type as a variable.
    2×2 kernels: smallest even kernel, no natural center pixel, incompatible with Winograd,
    receptive field smaller than 3×3 per layer.
    Expected top-1: ~5-9% (smallest receptive field in Phase 2; hard to compensate).
    Size: ~3 MB FP32 / ~1 MB INT8 (GAP head vs large FC; fewer params per layer).
    Training speed: fast (GAP head, slightly fewer params per conv than 3×3).
    QAT: full — flat Sequential, Conv-ReLU pairs fuseable; fbgemm supports 2×2 kernels.
    Trade-off: 2×2 vs 3×3 receptive field; even vs odd kernel; Winograd compatibility.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        # Spatial dims: 64 → 32 → 16 → 15 → 7 → 6 → 5 → 4 → AdaptiveAvgPool(1)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 2, stride=2),         # 64→32
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),                        # 32→16
            nn.Conv2d(64, 192, 2),                  # 16→15
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),                        # 15→7 (floor)
            nn.Conv2d(192, 384, 2),                 # 7→6
            nn.ReLU(inplace=False),
            nn.Conv2d(384, 256, 2),                 # 6→5
            nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 2),                 # 5→4
            nn.ReLU(inplace=False),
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


# ─── AlexNet2x2FC ─────────────────────────────────────────────────────────────

class AlexNet2x2FC(nn.Module):
    """All-2×2 AlexNet, FC head — pairs with AlexNet2x2GAP to isolate head type as a variable.

    Architecture: identical 2×2 backbone to AlexNet2x2GAP (5 conv stages, no padding,
    same channels), but keeps the native 4×4 spatial output instead of collapsing it with
    AdaptiveAvgPool2d(1) — followed by a 3-layer FC head sized to that 4×4×256 output.
    Expected top-1: similar or slightly above AlexNet2x2GAP (FC head adds capacity, but
    the 2×2 backbone's receptive field remains the bottleneck).
    Size: much larger than AlexNet2x2GAP (FC head dominates: 4096*4096 + 4*4*256*4096 params).
    Training speed: slower than AlexNet2x2GAP (large FC head), same conv cost.
    QAT: full — flat Sequential, Conv-ReLU pairs fuseable; identical fuse_map to AlexNet2x2GAP.
    Trade-off: FC vs GAP head on the same 2×2 backbone.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        # Spatial dims: 64 → 32 → 16 → 15 → 7 → 6 → 5 → 4 (no final GAP — kept for FC head)
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 2, stride=2),         # 64→32
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),                        # 32→16
            nn.Conv2d(64, 192, 2),                  # 16→15
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),                        # 15→7 (floor)
            nn.Conv2d(192, 384, 2),                 # 7→6
            nn.ReLU(inplace=False),
            nn.Conv2d(384, 256, 2),                 # 6→5
            nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 2),                 # 5→4
            nn.ReLU(inplace=False),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 4096),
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


# ─── AlexNet3x3GAP ────────────────────────────────────────────────────────────

class AlexNet3x3GAP(nn.Module):
    """All-3×3 AlexNet, GAP head — moved from compensation.py (formerly AlexNetGAP).

    Architecture: identical backbone to AlexNet3x3FC (5× 3×3 conv, same channels, no BN),
    AdaptiveAvgPool(1×1) + single Linear, replacing the 94M-parameter FC head. Pairs with
    AlexNet3x3FC to isolate head type as a variable, holding the 3×3 backbone constant.
    Previously trained as `AlexNetGAP` in Phase 3 (results.csv row `alexnet_gap`,
    38.74% top-1) — that historical record is unaffected by this move.
    Size: ~3 MB FP32 / ~1 MB INT8 (vs ~220 MB for AlexNet3x3FC with large FC).
    Training speed: fast (same backbone cost as AlexNet3x3FC; GAP removes most parameters).
    QAT: full — flat Sequential, Conv-ReLU pairs fuseable (identical fuse_map to AlexNet3x3FC).
    Trade-off: GAP spatial invariance + regularization vs FC arbitrary mapping capacity.
    """

    def __init__(self, num_classes: int = 200):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 192, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=False),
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


# ─── AlexNetAdapted ───────────────────────────────────────────────────────────

class AlexNetAdapted(nn.Module):
    """AlexNet3x3FC/GAP's 64x64-adapted geometry with free per-conv kernels, head and BN.

    Same maps as AlexNet3x3FC (stem stride 2, two MaxPool2d(2), no Dropout: 64→32→16→16→8→8), same
    channels, odd kernels with 'same' padding (k // 2), or k=2 with SymmetricPad2d (C2sp, Wu et al. 2019) before
    every conv but the strided stem -- so a 2x2 net ends on the same 8x8 map, unlike AlexNet2x2FC/GAP (no padding,
    maps shrink to 4x4). Until 2026-10-04 that pad was a one-sided right/bottom ZeroPad2d (the archived 2x2 runs; their
    git_hash points at that code). With kernels=(3,)*5, batch_norm=False it is
    AlexNet3x3FC/GAP layer for layer (identical Conv-ReLU indices, so FUSE_MAP_ALEXNET_TV applies).
    Two controls the report lacked (docs/logs/PHASE11_LOG.md, "Geometry confound"):
      - kernels=(11, 5, 3, 3, 3) (default): the original AlexNet kernels at the adapted geometry, to
        price the kernel effect without the stride/pool/Dropout confound of AlexNetTV.
      - batch_norm=True, kernels=(3,)*5, head="gap": AlexNet3x3GAP + BN, to separate the BN in
        Bottleneck/Fire (every conv) from their block structure.
    He init (models.baselines.he_init, He et al. 2015), like every from-scratch model since 2026-10-03; until then
    this class kept PyTorch's default init, on which a no-BN large-kernel net may stay on the ln(num_classes) plateau.

    Geometry knobs for the factorial that walks from this layout back to torchvision's (all default to
    the adapted layout, so every model above is unchanged): stem_stride (2 adapted / 4 original) and
    stem_padding (default k // 2; 2 reproduces torchvision's conv1 exactly), pool_kernel (2 adapted /
    3 original: MaxPool2d(k, stride 2)) and pool_count (2 adapted: after conv1, conv2 / 3 original: also
    after conv5), dropout (0 adapted / 0.5 original, FC head only). stem_stride=4, pool_kernel=3,
    pool_count=3, stem_padding=2, dropout=0.5 (11-5-3 kernels) is AlexNetTV(pretrained=False) at 64x64
    (1x1 map into the classifier). Final map before the classifier at 64x64 (stem_padding k // 2): adapted 8x8;
    s2+pool(3,3) 3x3; s4+pool(2,2) 4x4 (3x3 with torchvision's stem_padding=2); s2+pool(3,2) 7x7; s2+pool(2,3) 4x4;
    original 1x1. An FC head then resamples that map to 6x6 (AdaptiveAvgPool, as torchvision's AlexNet does).
    pretrained=True loads torchvision's ImageNet AlexNet convs and first two Linears (shapes match
    kernels=(11,5,3,3,3), head="fc", no BN; the last Linear stays fresh, 200 classes) -- the "does
    pretraining still help at the adapted geometry" control.
    """

    def __init__(self, num_classes: int = 200, kernels: tuple = (11, 5, 3, 3, 3), head: str = "fc",
                 batch_norm: bool = False, stem_stride: int = 2, stem_padding: int | None = None,
                 pool_kernel: int = 2, pool_count: int = 2, dropout: float = 0.0, pretrained: bool = False,
                 width: float = 1.0):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()
        assert pool_count in (2, 3), pool_count
        assert width == 1.0 or not pretrained, "pretrained weights only fit width 1"

        # width scales every conv's output channels (phase_11_kernel_controls: a 2x2 net at width 1.5 has the MACs of
        # the 3x3 net at 1.0, a 3x3 net at 2/3 those of the 2x2 one); the 3 input channels stay
        channels = (3, *(round(c * width) for c in (64, 192, 384, 256, 256)))
        layers = []
        for i, k in enumerate(kernels):
            if k % 2:
                padding = k // 2 if (i or stem_padding is None) else stem_padding
            else:
                # strided stem: no padding (64 -> 32 at stride 2, -> 16 at stride 4, like AlexNetTV(kernel_size=2)'s
                # stride-4 stem); every stride-1 conv (a stride-1 stem too, as VGGAdapted's): C2sp keeps the map size
                assert k == 2, "even kernels: only k=2"
                padding = 0
                if i > 0 or stem_stride == 1:
                    layers.append(SymmetricPad2d())
            layers += _conv_relu(channels[i], channels[i + 1], k, batch_norm,
                                 stride=stem_stride if i == 0 else 1, padding=padding)
            if i < 2 or (i == 4 and pool_count == 3):
                layers.append(nn.MaxPool2d(pool_kernel, 2))
        pool, classifier = _pool_and_classifier(head, channels[-1], 6, num_classes, dropout=dropout)
        layers.append(pool)
        self.features = nn.Sequential(*layers)
        self.classifier = classifier
        he_init(self)  # He et al. 2015; the pretrained load below then overwrites all but the last Linear
        if pretrained:
            assert tuple(kernels) == (11, 5, 3, 3, 3) and head == "fc" and not batch_norm, \
                "pretrained weights only fit the original 11-5-3-3-3 FC net"
            tv = alexnet(weights="IMAGENET1K_V1")
            for i in (0, 3, 6, 8, 10):  # torchvision's conv indices == this net's (no BN, same layer order)
                self.features[i].load_state_dict(tv.features[i].state_dict())
            mine = [m for m in self.classifier if isinstance(m, nn.Linear)]
            theirs = [m for m in tv.classifier if isinstance(m, nn.Linear)]
            for a, b in zip(mine[:2], theirs[:2]):
                a.load_state_dict(b.state_dict())

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetStacked ───────────────────────────────────────────────────────────

class AlexNetStacked(nn.Module):
    """2× stacked 3×3 per stage — tests whether depth recovers receptive field.

    Architecture: 5 stages with 2 consecutive 3×3 conv + BN + ReLU each (10 conv total),
    same channel widths as AlexNet3x3FC, same 3-layer FC head. Two stacked 3×3 convs have
    the same receptive field as one 5×5 conv, approximating VGG-style depth.
    Expected top-1: ~12-18% (depth helps but FC head still limits generalization).
    Size: ~220 MB FP32 / ~55 MB INT8.
    Training speed: slow (double convolutions + large FC head).
    QAT: full — Conv-BN-ReLU triples fuseable throughout.
    Trade-off: depth (stacking) vs width; compares receptive field recovery strategies.
    head="gap"/batch_norm=False (Phase 11 head/BN ablation, phase_11_head_bn_ablation.yaml)
    swap the GAP head in and/or drop BatchNorm, holding the stacked-3x3 backbone fixed.
    kernel_size=2 (the k2x2stacked cells): every conv 2x2 -- the stride-2 stem unpadded, the rest behind
    SymmetricPad2d, as in AlexNetAdapted -- so the same maps (8x8 at the end) with two 2x2 per stage.
    dropout (FC head only): Dropout before the first two Linears, AlexNet's head (the *_fcdrop_bn cells).
    phase_13_hybrids (docs/logs/PHASE13_LOG.md): stem_kernel = conv1's kernel (11: AlexNet's 11x11, 'same'
    padding 5), stem_stride = conv1's stride (1 keeps the 64x64 map: a 16x16 last map), residual = each stage's pair as
    a residual block (models.compensation._ResBlock: He et al. 2016, two convs + identity / 1x1 projection shortcut).
    phase_13_bottleneck_fire (Stage B): unit = what replaces each conv -- "bottleneck" (1x1 -> k x k -> 1x1, mid = out/4,
    at least 32: models.compensation._AlexBottleneck) or "fire" (1x1 squeeze to out/4 -> 1x1 | k x k expands of out/2:
    _FireModule, AlexNetFire's widths) -- and per_stage = units per stage (2, or 1 = one per stage like the 5-conv body).
    phase_13_mixed_kernels: second_kernel = the kernel of each stage's second conv (the kalt<a>-<b>stacked cells: a 3x3
    and a 2x2 in the same stage); None = kernel_size.
    phase_13_unit_hybrids: residual also on Bottleneck / Fire units (a skip around each unit: _BottleneckResBlock = He et
    al. 2016's bottleneck block, _FireResBlock = SqueezeNet's bypass), second_kernel also on units and on the residual
    pair, and three more units: "mbconv" (InvertedResidual: Sandler et al. 2018, expansion 6, k x k depthwise), "dwsep"
    (k x k depthwise + 1x1, BN + ReLU after each: Howard et al. 2017) and "mixconv" (_MixConv: half the filters 3x3,
    half 2x2, kernel_size unused).
    The defaults build the same flat Sequential as before (same indices: the trained stacked cells load unchanged).
    """

    def __init__(self, num_classes: int = 200, head: str = "fc", batch_norm: bool = True, kernel_size: int = 3,
                 dropout: float = 0.0, stem_kernel: int | None = None, stem_stride: int = 2, residual: bool = False,
                 unit: str = "conv", per_stage: int = 2, second_kernel: int | None = None):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()
        assert kernel_size in (2, 3), kernel_size
        assert second_kernel in (None, 2, 3) and (second_kernel is None or (per_stage == 2 and unit in ("conv", "bottleneck", "fire"))), second_kernel
        assert batch_norm or not residual, "the residual blocks always have BN"
        assert unit in ("conv", "bottleneck", "fire", "mbconv", "dwsep", "mixconv") and per_stage in (1, 2), (unit, per_stage)
        assert unit == "conv" or batch_norm, "the units always have BN"
        assert not residual or unit in ("conv", "bottleneck", "fire"), "a skip only around a conv pair or a Bottleneck / Fire unit"
        stem_kernel = stem_kernel or kernel_size

        def conv(in_c, out_c, stride=1, k=kernel_size):
            if unit == "bottleneck":
                return [(_BottleneckResBlock if residual else _AlexBottleneck)(in_c, out_c, stride, kernel_size=k)]
            if unit == "fire":
                assert stride == 1, "a Fire module has no stride"
                return [(_FireResBlock if residual else _FireModule)(in_c, out_c // 4, out_c // 2, kernel_size=k)]
            if unit == "mbconv":
                return [InvertedResidual(in_c, out_c, stride, kernel_size=k)]
            if unit == "dwsep":
                return [*_conv_bn(in_c, in_c, k, stride, groups=in_c), nn.ReLU(inplace=False),
                        *_conv_bn(in_c, out_c, 1), nn.ReLU(inplace=False)]
            if unit == "mixconv":
                return [_MixConv(in_c, out_c, stride)]
            if k % 2:
                return _conv_relu(in_c, out_c, k, batch_norm, stride=stride, padding=k // 2)
            return ([] if stride > 1 else [SymmetricPad2d()]) + _conv_relu(in_c, out_c, 2, batch_norm, stride=stride)

        # (in, out, stride, first kernel) per stage, a max-pool after the first two
        stages = [(3, 64, stem_stride, stem_kernel), (64, 192, 1, kernel_size), (192, 384, 1, kernel_size),
                  (384, 256, 1, kernel_size), (256, 256, 1, kernel_size)]
        layers = []
        for i, (cin, cout, s, k) in enumerate(stages):
            if residual and unit == "conv":
                layers.append(_ResBlock(cin, cout, s, kernel_size=second_kernel or kernel_size, first_kernel=k))
            else:
                layers += conv(cin, cout, s, k)
                if per_stage == 2:
                    layers += conv(cout, cout, k=second_kernel or kernel_size)
            if i < 2:
                layers.append(nn.MaxPool2d(2))
        pool, classifier = _pool_and_classifier(head, 256, 6, num_classes, dropout=dropout)
        layers.append(pool)
        self.features = nn.Sequential(*layers)
        self.classifier = classifier
        he_init(self)

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetMixed ─────────────────────────────────────────────────────────────

class AlexNetMixed(nn.Module):
    """AlexNet with alternating 3×3 and 2×2 kernels — tests heterogeneous kernel restriction.

    Architecture: 5 stages alternating 3×3 and 2×2 kernels (3×3 → 2×2 → 3×3 → 2×2 → 3×3),
    same channel widths as AlexNet3x3FC, AdaptiveAvgPool(1×1), single Linear head. GAP handles
    the non-uniform spatial sizes introduced by the 2×2 stages (no padding, -1 per dim).
    Tests whether alternating kernel sizes outperforms either uniform 3×3 or uniform 2×2,
    combining their respective receptive field scales across stages.
    Expected top-1: ~7-12% (mixed strategy between AlexNet3x3FC and AlexNet2x2GAP baselines).
    Size: ~3 MB FP32 / ~1 MB INT8 (GAP head like AlexNet2x2GAP).
    Training speed: fast (GAP head; alternating kernel sizes have similar cost to 3×3).
    QAT: full — flat Sequential, Conv-ReLU pairs fuseable; both 2×2 and 3×3 fbgemm-supported.
    Trade-off: kernel diversity within a single model vs the uniform-restriction baselines.
    head="fc"/batch_norm=True (Phase 11 head/BN ablation, phase_11_head_bn_ablation.yaml)
    swap in a 3-layer FC head and/or add BatchNorm, holding the alternating-kernel backbone fixed.
    """

    def __init__(self, num_classes: int = 200, head: str = "gap", batch_norm: bool = False):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        # Spatial dims: 64 → 32 → 16 → 15 → 7 → 7 → 6 → 6 → head pool
        layers = []
        layers += _conv_relu(3, 64, 3, batch_norm, stride=2, padding=1)      # 3×3  64→32
        layers.append(nn.MaxPool2d(2))                                        # 32→16
        layers += _conv_relu(64, 192, 2, batch_norm)                         # 2×2  16→15
        layers.append(nn.MaxPool2d(2))                                        # 15→7 (floor)
        layers += _conv_relu(192, 384, 3, batch_norm, padding=1)             # 3×3  7→7
        layers += _conv_relu(384, 256, 2, batch_norm)                        # 2×2  7→6
        layers += _conv_relu(256, 256, 3, batch_norm, padding=1)             # 3×3  6→6
        pool, classifier = _pool_and_classifier(head, 256, 6, num_classes)
        layers.append(pool)
        self.features = nn.Sequential(*layers)
        self.classifier = classifier
        he_init(self)

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x


# ─── AlexNetSmallKernel ───────────────────────────────────────────────────────

class AlexNetSmallKernel(nn.Module):
    """Kernel-restricted AlexNet — all-3×3, narrow channels, GAP head (minimal design).

    Architecture: 5 conv stages (3×3, narrower channels: 64→128→256→256→256),
    AdaptiveAvgPool(1×1), single Linear classifier. ~36× fewer parameters than AlexNet3x3FC
    (narrow channels + GAP head vs large FC). The most parameter-efficient Phase 2 model.
    Training speed: fast (GAP head eliminates most parameters).
    QAT: full — flat Sequential, Conv-ReLU pairs fuseable.
    Trade-off: narrow channels + GAP vs wide channels + FC; measures head and width contributions.
    Note: no BatchNorm (matches AlexNet3x3FC for controlled comparison).
    head="fc" (Phase 11 head/BN ablation, phase_11_head_bn_ablation.yaml) swaps in the 3-layer
    FC head, holding the narrow-channel backbone fixed -- features indices 0-11 are unchanged
    either way, so the existing Conv-ReLU fuse_map still applies.
    """

    def __init__(self, num_classes: int = 200, head: str = "gap"):
        super().__init__()
        self.quant = tq.QuantStub()
        self.dequant = tq.DeQuantStub()

        layers = [
            nn.Conv2d(3, 64, 3, stride=1, padding=1),     # 0
            nn.ReLU(inplace=False),                         # 1
            nn.MaxPool2d(2),                                # 2
            nn.Conv2d(64, 128, 3, padding=1),               # 3
            nn.ReLU(inplace=False),                         # 4
            nn.MaxPool2d(2),                                # 5
            nn.Conv2d(128, 256, 3, padding=1),              # 6
            nn.ReLU(inplace=False),                         # 7
            nn.Conv2d(256, 256, 3, padding=1),              # 8
            nn.ReLU(inplace=False),                         # 9
            nn.Conv2d(256, 256, 3, padding=1),              # 10
            nn.ReLU(inplace=False),                         # 11
        ]
        pool, classifier = _pool_and_classifier(head, 256, 6, num_classes)
        layers.append(pool)                                 # 12
        self.features = nn.Sequential(*layers)
        self.classifier = classifier
        he_init(self)

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)
        return x



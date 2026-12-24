"""Populates MODEL_REGISTRY for standalone scripts (e.g. scripts/profile_hardware.py).

Training notebooks register models inline in their own cells and never import
this module. This exists only for entry points that need MODEL_REGISTRY
populated without running a notebook first. Values are copied from the
notebook that owns each model (see docs/REFERENCE.md's Model Inventory table) — keep
them in sync if a notebook's fuse_map or lr changes.
"""

from functools import partial
from itertools import product

import torch
import torch.nn as nn
from torchvision.models.vgg import cfgs as VGG_CFGS

from ml.quantization import find_fuse_groups
from ml.registry import MODEL_REGISTRY, register_model
from ml.winograd_bridge import custom_model, torchvision_model
from models.baselines import _vgg_adapted_features
from models import (
    AlexNetTV,
    VGG16,
    VGGAdapted,
    VGGStyleCNN,
    MobileNetV2TV,
    ResNet18TV,
    ResNetAdapted,
    AlexNet3x3FC,
    AlexNet3x3GAP,
    AlexNet2x2GAP,
    AlexNet2x2FC,
    AlexNetStacked,
    AlexNetMixed,
    AlexNetAdapted,
    AlexNetBottleneck,
    AlexNetFactorized,
    AlexNetGroupConv,
    AlexNetDepthwiseSep,
    AlexNetResidual,
    AlexNetFire,
    AlexNetFireBypass,
    AlexNetSE,
    AlexNetSmallKernel,
    AlexNetSmallKernelWithBN,
    AlexNetFinalBottleneckResidual,
    AlexNetFinalFireResidual,
    AlexNetFinalBottleneckFire,
    AlexNetFinalDepthwiseFire,
    AlexNetDilatedFC,
    AlexNetDilatedGAP,
    TinyHybridNet,
    TinyMobileNetV2,
    vit_tiny,
    deit_tiny,
    vit_tiny_convstem,
    swin_pico_w2,
    swin_pico_w4,
    swin_pico_w8,
    swin_pico_poolmixer,
    swin_pico_convstem,
    hybrid_bottleneck_swin,
)

# notebooks/phase_1_baseline/baselines_qat.ipynb
FUSE_MAP_ALEXNET_TV = [["0", "1"], ["3", "4"], ["6", "7"], ["8", "9"], ["10", "11"]]
FUSE_MAP_VGG = [
    ["0", "1", "2"], ["3", "4", "5"],
    ["7", "8", "9"], ["10", "11", "12"],
    ["14", "15", "16"], ["17", "18", "19"],
    ["21", "22", "23"], ["24", "25", "26"],
    ["28", "29", "30"], ["31", "32", "33"],
]
register_model("alexnet_tv", AlexNetTV, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("vgg_style", VGGStyleCNN, fuse_map=FUSE_MAP_VGG, fuse_root_attr="features", lr=1e-3)
# torchvision's quantizable variants (FloatFunctional residual adds); fuse maps found on an unpretrained twin
register_model("mobilenetv2", MobileNetV2TV, fuse_map=find_fuse_groups(MobileNetV2TV(pretrained=False)), lr=1e-4)
register_model("resnet18tv", ResNet18TV, fuse_map=find_fuse_groups(ResNet18TV(pretrained=False)), lr=1e-4)
# from-scratch twins (Phase 11 families: every pretrained net has one, tests/test_config.py); the names above keep their
# Phase 1 meaning (ImageNet-pretrained)
register_model("mobilenetv2_scratch", partial(MobileNetV2TV, pretrained=False),
               fuse_map=MODEL_REGISTRY["mobilenetv2"]["fuse_map"], lr=1e-4)
register_model("resnet18tv_scratch", partial(ResNet18TV, pretrained=False),
               fuse_map=MODEL_REGISTRY["resnet18tv"]["fuse_map"], lr=1e-4)

# notebooks/phase_2_kernel_restriction/alexnet_qat.ipynb
# FUSE_MAP_ALEXNET_TV is the same Conv-ReLU (no BN) pattern the notebook calls FUSE_CONV_RELU,
# shared by AlexNetTV, 3x3FC/GAP, 2x2GAP/FC, and Mixed.
FUSE_MAP_STACKED = [
    ["0", "1", "2"], ["3", "4", "5"],
    ["7", "8", "9"], ["10", "11", "12"],
    ["14", "15", "16"], ["17", "18", "19"],
    ["20", "21", "22"], ["23", "24", "25"],
    ["26", "27", "28"], ["29", "30", "31"],
]
register_model("alexnet_3x3_fc", AlexNet3x3FC, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_3x3_gap", AlexNet3x3GAP, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_2x2_gap", AlexNet2x2GAP, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_2x2_fc", AlexNet2x2FC, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_stacked", AlexNetStacked, fuse_map=FUSE_MAP_STACKED, fuse_root_attr="features", lr=1e-3)
register_model("alexnet_mixed", AlexNetMixed, fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)

# Phase 11 (first design, b752d6cb^:configs/experiments/phase_11_kernel_size_comparison.yaml): original torchvision
# AlexNet/VGG16, from scratch, only kernel_size changes -- see models/baselines.py.
def _fuse_map_vgg16(cfg=VGG_CFGS["D"]):
    """[[conv_idx, bn_idx, relu_idx], ...] for the Sequential models.baselines._vgg16_features
    builds, computed from cfgs["D"] alone -- avoids instantiating VGG16 (134M params) just for
    this."""
    triples, idx = [], 0
    for v in cfg:
        if v == "M":
            idx += 1
        else:
            triples.append([str(idx), str(idx + 1), str(idx + 2)])
            idx += 3
    return triples


FUSE_MAP_VGG16 = _fuse_map_vgg16()
register_model("alexnet_tv_scratch", partial(AlexNetTV, pretrained=False),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_3x3", partial(AlexNetTV, pretrained=False, kernel_size=3),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_2x2", partial(AlexNetTV, pretrained=False, kernel_size=2),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
# Mixed 3x3/2x2 per-layer kernels (phase_11_mixed_kernel_comparison.yaml, archived: outputs/pcad/archive_adamw_recipe/) --
# same family/fuse_map as alexnet_tv_3x3/2x2 above, see _ALEXNET_KERNEL_SPECS for the patterns.
register_model("alexnet_tv_mixed_alt", partial(AlexNetTV, pretrained=False, kernel_size="mixed_alt"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_mixed_early3", partial(AlexNetTV, pretrained=False, kernel_size="mixed_early3"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_mixed_early2", partial(AlexNetTV, pretrained=False, kernel_size="mixed_early2"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)

# Phase 11 head/BN ablation (phase_11_head_bn_ablation.yaml, archived: outputs/pcad/archive_adamw_recipe/): does GAP vs FC
# head, or BatchNorm vs none, explain the gap between the mixed-kernel/stacked-3x3 models above? A
# head or BN swap only changes classifier/features cosmetically -- `features`' Conv-ReLU indices
# are unchanged for a head-only swap, so those reuse the base model's own fuse_map; a BN swap
# changes indices, so those use find_fuse_groups on a throwaway instance instead of hand-counting.
register_model("alexnet_tv_mixed_alt_gap", partial(AlexNetTV, pretrained=False, kernel_size="mixed_alt", head="gap"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_mixed_early3_gap", partial(AlexNetTV, pretrained=False, kernel_size="mixed_early3", head="gap"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_tv_mixed_early2_gap", partial(AlexNetTV, pretrained=False, kernel_size="mixed_early2", head="gap"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_mixed_fc", partial(AlexNetMixed, head="fc"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_mixed_bn", partial(AlexNetMixed, batch_norm=True),
               fuse_map=find_fuse_groups(AlexNetMixed(batch_norm=True)), lr=3e-4)
register_model("alexnet_mixed_fc_bn", partial(AlexNetMixed, head="fc", batch_norm=True),
               fuse_map=find_fuse_groups(AlexNetMixed(head="fc", batch_norm=True)), lr=3e-4)

# Phase 11 geometry/BN controls (phase_11_geometry_controls_s*.yaml, archived: outputs/pcad/archive_adamw_recipe/): the
# original 11/5/3/3/3 kernels at AlexNet3x3FC/GAP's adapted geometry (Conv-ReLU only -> same
# hand-written fuse_map as 3x3FC/GAP), and 3x3-GAP + BN as the BN control for Bottleneck/Fire.
register_model("alexnet_adapted_orig_fc", partial(AlexNetAdapted, kernels=(11, 5, 3, 3, 3), head="fc"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_adapted_orig_gap", partial(AlexNetAdapted, kernels=(11, 5, 3, 3, 3), head="gap"),
               fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
# 2x2 at the same 8x8 maps (ZeroPad2d before conv2-5 shifts every index after conv1: features is
# conv0 relu1 pool2 | pad3 conv4 relu5 pool6 | pad7 conv8 relu9 | pad10 conv11 relu12 | pad13 conv14 relu15).
FUSE_MAP_ADAPTED_2X2 = [["0", "1"], ["4", "5"], ["8", "9"], ["11", "12"], ["14", "15"]]
register_model("alexnet_adapted_2x2_fc", partial(AlexNetAdapted, kernels=(2,) * 5, head="fc"),
               fuse_map=FUSE_MAP_ADAPTED_2X2, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_adapted_2x2_gap", partial(AlexNetAdapted, kernels=(2,) * 5, head="gap"),
               fuse_map=FUSE_MAP_ADAPTED_2X2, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_3x3_gap_bn", partial(AlexNetAdapted, kernels=(3,) * 5, head="gap", batch_norm=True),
               fuse_map=find_fuse_groups(AlexNetAdapted(kernels=(3,) * 5, head="gap", batch_norm=True)), lr=3e-4)

# Phase 11 geometry factorial (phase_11_geometry_factorial.yaml, archived: outputs/pcad/archive_adamw_recipe/ and
# phase_11_geometry_seeds_s*.yaml): walks from the adapted layout (alexnet_adapted_orig_fc) back to
# torchvision's AlexNet one factor at a time. alexnet_geo_<stem>_<pool>_<head>[_drop|_k3]:
# s2/s4 = stem stride; p3 = 3x MaxPool(3, 2) (torchvision), p2 = 2x MaxPool(2) (adapted),
# pk3n2 / pk2n3 = pool kernel 3 with 2 pools / kernel 2 with 3 pools; _drop = Dropout(0.5) in the FC
# head; _k3 = all-3x3 kernels. Everything else 11-5-3-3-3, FC, no BN, default init. Conv/ReLU indices
# are the same as FUSE_MAP_ALEXNET_TV's for every pool_count (a 3rd pool sits after the last ReLU).
_GEO = dict(fuse_map=FUSE_MAP_ALEXNET_TV, fuse_root_attr="features", lr=3e-4)
_S4P3 = dict(stem_stride=4, stem_padding=2, pool_kernel=3, pool_count=3)  # torchvision's own conv1/pools
register_model("alexnet_geo_s4_p3_fc", partial(AlexNetAdapted, **_S4P3), **_GEO)
register_model("alexnet_geo_s2_p3_fc", partial(AlexNetAdapted, pool_kernel=3, pool_count=3), **_GEO)
register_model("alexnet_geo_s4_p2_fc", partial(AlexNetAdapted, stem_stride=4, stem_padding=2), **_GEO)
register_model("alexnet_geo_s4_p3_gap", partial(AlexNetAdapted, head="gap", **_S4P3), **_GEO)
register_model("alexnet_geo_s2_p2_drop_fc", partial(AlexNetAdapted, dropout=0.5), **_GEO)
register_model("alexnet_geo_s2_pk3n2_fc", partial(AlexNetAdapted, pool_kernel=3), **_GEO)
register_model("alexnet_geo_s2_pk2n3_fc", partial(AlexNetAdapted, pool_count=3), **_GEO)
register_model("alexnet_geo_s4_p3_fc_k3", partial(AlexNetAdapted, kernels=(3,) * 5, stem_stride=4,
                                                  pool_kernel=3, pool_count=3), **_GEO)
register_model("alexnet_adapted_orig_fc_pt", partial(AlexNetAdapted, pretrained=True), **_GEO)

# Phase 11 cells, named by what they are (2026-10-03, docs/logs/PHASE11_LOG.md "Reduced design, descriptive names"):
#   alexnet_<kernels>_stride<s>_<n>pool<k>x<k>_map<m>_<gap|fc|fcdrop>_<bn|nobn>[_pretrained]
#   vgg16_<kernels>_stride<s>_<n>pool<k>x<k>_map<m>_<gap|fc|fcdrop>_bn[_pretrained]
# kernels: k11-5-3 = AlexNet's own 11-5-3-3-3; k3x3 / k2x2 = every conv; kalt3-2 / kalt2-3 = alternating, starting with
# the first; k11-3 / k11-2 = AlexNet's 11x11 conv1, then every conv 3x3 / 2x2 (phase_11_large_stem); kblocks3-2-3-2-3
# (VGG) = one kernel per VGG16 block (2, 2, 3, 3, 3 convs; phase_11_vgg_kernel_blocks); k3x3stacked = two 3x3 per
# AlexNet stage; k3x3narrow = AlexNetSmallKernel (5 convs, 64-128-256 channels). stride = conv1's; <n>pool<k>x<k> = n
# max-pools of k x k; a trailing _in224 = fed Tiny ImageNet enlarged to 224x224 (phase_11_input224; every other cell
# sees 64x64); map = side of the last conv map at the cell's input (computed, not assumed) -- a GAP head averages
# it, an FC head resamples it to 6x6 (VGG: 7x7) with AdaptiveAvgPool as torchvision's AlexNet/VGG do (map 1 = 36 copies);
# fcdrop = FC head + Dropout 0.5; pretrained = ImageNet weights (AlexNet: only the 11-5-3 FC no-BN shape fits; VGG:
# vgg16_bn on the 3x3 cells). Every cell of both grids is registered with its factors in CELL_FACTORS (analysis groups by
# them); the phase_11_*.yaml files list the cells that run. Same channels and He init within a family.
# Controls (2026-10-21, docs/logs/PHASE11_LOG.md "Controls and robustness runs"): a trailing _w<percent> = every conv's
# channels scaled (phase_11_kernel_controls: w150 / w67 give the 2x2 / 3x3 net the MACs of the other); k5x5 = every conv 5x5
# (kernel dose-response); a trailing _in32 = fed natively 32x32 with 100 classes (CIFAR-100, phase_12_cifar100).
FX_KERNELS = {"k11-5-3": (11, 5, 3, 3, 3), "k3x3": (3,) * 5, "k2x2": (2,) * 5, "kalt3-2": (3, 2, 3, 2, 3),
              "k11-3": (11, 3, 3, 3, 3), "k11-2": (11, 2, 2, 2, 2)}
# not in FX_KERNELS: tests/test_registry.py pins that grid at 304 cells. kalt2-3 = kalt3-2's order reversed (phase_13_mixed_kernels)
# k3-3-3-2-2 / k2-2-3-3-3 / k2-3-2-3-3 = the five kernels in order: kalt3-2's three 3x3 and two 2x2, reordered (phase_18_kernel_order)
CONTROL_KERNELS = {"k5x5": (5,) * 5, "kalt2-3": (2, 3, 2, 3, 2), "k3-3-3-2-2": (3, 3, 3, 2, 2), "k2-2-3-3-3": (2, 2, 3, 3, 3),
                   "k2-3-2-3-3": (2, 3, 2, 3, 3)}
CELL_FACTORS: dict[str, dict] = {}


def _map_side(features: nn.Sequential, side: int = 64) -> int:
    """Side of the last conv map at a side x side input: features minus the head's adaptive pool, on whatever device
    the module lives (meta here: shapes only)."""
    mods = list(features)
    while isinstance(mods[-1], nn.AdaptiveAvgPool2d):
        mods.pop()
    return nn.Sequential(*mods)(torch.zeros(1, 3, side, side, device=next(features.parameters()).device)).shape[-1]


def _cell_name(family, kernels, stride, pool_kernel, pool_count, map_side, head, dropout, bn, pretrained,
               input_size=64, width=1.0) -> str:
    return (f"{family}_{kernels}_stride{stride}_{pool_count}pool{pool_kernel}x{pool_kernel}_map{map_side}_"
            f"{'fcdrop' if dropout else head}_{'bn' if bn else 'nobn'}" + (f"_w{round(100 * width)}" if width != 1 else "")
            + (f"_in{input_size}" if input_size != 64 else "") + "_pretrained" * pretrained)


def _register_cell(ctor, fuse_map, lr, input_size=64, **factors) -> str:
    name = _cell_name(input_size=input_size, **factors)
    register_model(name, ctor, fuse_map=fuse_map, fuse_root_attr="features", lr=lr)
    CELL_FACTORS[name] = {**factors, "input_size": input_size}
    return name


def _conv_groups(seq: nn.Sequential) -> list:
    """[conv, (bn,) relu] index groups of a flat Sequential -- find_fuse_groups skips BN-less Conv-ReLU,
    and the 2x2 cells' ZeroPad2d shifts indices, so no hand-written map."""
    mods = list(seq)
    return [[str(j) for j in range(i, i + (3 if isinstance(mods[i + 1], nn.BatchNorm2d) else 2))]
            for i, m in enumerate(mods) if isinstance(m, nn.Conv2d)]


# features' indices depend only on kernels and BN (stride/pool kernel/width are module args; a 3rd pool sits after
# the last ReLU), so 14 small GAP instances cover all 304 cells and the controls
_FX_FUSE = {(kn, bn): _conv_groups(AlexNetAdapted(kernels=ks, head="gap", batch_norm=bn).features)
            for kn, ks in {**FX_KERNELS, **CONTROL_KERNELS}.items() for bn in (False, True)}
for (kn, ks), s, pk, pn in product(FX_KERNELS.items(), (2, 4), (2, 3), (2, 3)):
    # torchvision's own conv1 (11x11, stride 4, pad 2) only in torchvision's own layout (three 3x3 pools), where every
    # kernel ends on a 1x1 map anyway; elsewhere 'same' padding (k // 2) gives every kernel the same maps (pad 2 left
    # the 11-5-3 cells at 3x3 vs 4x4 for the small kernels with two 2x2 pools, until 2026-10-04)
    geo = dict(kernels=ks, stem_stride=s, pool_kernel=pk, pool_count=pn,
               **({"stem_padding": 2} if kn == "k11-5-3" and s == 4 and (pk, pn) == (3, 3) else {}))
    with torch.device("meta"):
        side = _map_side(AlexNetAdapted(head="gap", **geo).features)
    for head, bn, d in product(("gap", "fc"), (False, True), (False, True)):
        if d and head == "gap":  # the GAP head has no Dropout
            continue
        for pt in (False, True) if kn == "k11-5-3" and head == "fc" and not bn else (False,):
            _register_cell(partial(AlexNetAdapted, head=head, batch_norm=bn, dropout=0.5 * d, pretrained=pt, **geo),
                           _FX_FUSE[kn, bn], 3e-4, family="alexnet", kernels=kn, stride=s, pool_kernel=pk,
                           pool_count=pn, map_side=side, head=head, dropout=d, bn=bn, pretrained=pt)
# Phase 11 input-size block (phase_11_input224.yaml): torchvision's layout with AlexNet's own head (FC + Dropout, no
# BN) fed Tiny ImageNet enlarged to 224x224, its native input -- the same nets as the 64x64 cells above, so the map
# goes from 1x1 back to torchvision's 6x6
for kn in ("k11-5-3", "k3x3", "k2x2", "kalt3-2"):
    geo = dict(kernels=FX_KERNELS[kn], stem_stride=4, pool_kernel=3, pool_count=3,
               **({"stem_padding": 2} if kn == "k11-5-3" else {}))
    with torch.device("meta"):
        side = _map_side(AlexNetAdapted(head="gap", **geo).features, 224)
    for pt in (False, True) if kn == "k11-5-3" else (False,):
        _register_cell(partial(AlexNetAdapted, head="fc", batch_norm=False, dropout=0.5, pretrained=pt, **geo),
                       _FX_FUSE[kn, False], 3e-4, input_size=224, family="alexnet", kernels=kn, stride=4, pool_kernel=3,
                       pool_count=3, map_side=side, head="fc", dropout=True, bn=False, pretrained=pt)
# Phase 11 controls (phase_11_kernel_controls.yaml), at the 64px layout (stride 2, two 2x2 pools, 8x8 map), with BN: the
# 2x2 net at width 1.5 / the 3x3 net at width 2/3 (MACs of the 3x3 / 2x2 net at width 1) and the uniform 5x5 net; the
# width pair again with FC + Dropout (phase_11_kernel_controls_fc.yaml: only the convs' MACs match, the FC head scales too);
# kalt2-3 at both heads (phase_13_mixed_kernels, 2026-12-16: does the alternation's order matter?); the width ladder of
# phase_17_width_scaling (2026-12-16, x1.5 in width = x2.25 in MACs: 3x3 at w and 2x2 at 1.5w share the MACs on every level);
# kalt3-2's kernels in three other orders (phase_18_kernel_order, 2026-12-24)
_CTRL_GEO = dict(stem_stride=2, pool_kernel=2, pool_count=2)
for kn, w, head in (("k2x2", 1.5, "gap"), ("k3x3", 2 / 3, "gap"), ("k5x5", 1.0, "gap"), ("k5x5", 1.0, "fc"),
                    ("k2x2", 1.5, "fc"), ("k3x3", 2 / 3, "fc"), ("kalt2-3", 1.0, "gap"), ("kalt2-3", 1.0, "fc"),
                    ("k3x3", 4 / 9, "gap"), ("k3x3", 1.5, "gap"), ("k3x3", 2.25, "gap"), ("k2x2", 2 / 3, "gap"),
                    ("k2x2", 2.25, "gap"), ("k2x2", 3.375, "gap"), ("kalt3-2", 2 / 3, "gap"), ("kalt3-2", 1.5, "gap"),
                    ("k3-3-3-2-2", 1.0, "gap"), ("k2-2-3-3-3", 1.0, "gap"), ("k2-3-2-3-3", 1.0, "gap")):
    ks = {**FX_KERNELS, **CONTROL_KERNELS}[kn]
    with torch.device("meta"):
        side = _map_side(AlexNetAdapted(head="gap", kernels=ks, width=w, **_CTRL_GEO).features)
    _register_cell(partial(AlexNetAdapted, head=head, batch_norm=True, dropout=0.5 * (head == "fc"), kernels=ks, width=w,
                           **_CTRL_GEO),
                   _FX_FUSE[kn, True], 3e-4, family="alexnet", kernels=kn, stride=2, pool_kernel=2, pool_count=2,
                   map_side=side, head=head, dropout=head == "fc", bn=True, pretrained=False, width=w)
register_model("alexnet_stacked_gap", partial(AlexNetStacked, head="gap"),
               fuse_map=FUSE_MAP_STACKED, fuse_root_attr="features", lr=1e-3)
# No BN -> features compresses to plain Conv-ReLU pairs (BN entries drop out, shifting every
# index after them); hand-counted once here rather than reusing find_fuse_groups, which only
# detects Conv-(BN-)ReLU and would return [] with batch_norm=False.
FUSE_MAP_STACKED_NOBN = [
    ["0", "1"], ["2", "3"],
    ["5", "6"], ["7", "8"],
    ["10", "11"], ["12", "13"],
    ["14", "15"], ["16", "17"],
    ["18", "19"], ["20", "21"],
]
register_model("alexnet_stacked_fc_nobn", partial(AlexNetStacked, batch_norm=False),
               fuse_map=FUSE_MAP_STACKED_NOBN, fuse_root_attr="features", lr=1e-3)
register_model("alexnet_stacked_gap_nobn", partial(AlexNetStacked, head="gap", batch_norm=False),
               fuse_map=FUSE_MAP_STACKED_NOBN, fuse_root_attr="features", lr=1e-3)
# The classifier's Linear-ReLU pairs need no map: ml.quantization.fuse_sequential_relus fuses them for every model.
# Until 2026-10-03 the VGG family's QAT never froze its observers (a protocol deviation: vgg16 collapsed to 0.50% with
# them frozen under the old AdamW QAT, docs/logs/PHASE11_LOG.md "vgg16_2x2 joins"); every model now shares one QAT.
register_model("vgg16", partial(VGG16, kernel_size=3), fuse_map=FUSE_MAP_VGG16, fuse_root_attr="features", lr=1e-3)
register_model("vgg16_2x2", partial(VGG16, kernel_size=2), fuse_map=FUSE_MAP_VGG16, fuse_root_attr="features", lr=1e-3)

# Phase 11 VGG grid (names: see CELL_FACTORS above): every VGGAdapted (VGG16 + BN) cell of kernel pattern x stem stride x
# pool kernel x pool count x head (GAP / FC / FC + Dropout 0.5), + ImageNet pretraining (vgg16_bn) on the all-3x3 cells
# = 336. kalt3-2 / kalt2-3 alternate conv by conv (6-7 of the 13 at 3x3); the kblocks patterns set one kernel per block
# (phase_11_vgg_kernel_blocks.yaml): alternating blocks, early vs late blocks, and one 2x2 block in a 3x3 net.
# vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn IS torchvision's VGG16 (+ BN), layer for layer (tests/test_registry.py).
_alt = lambda first: tuple(first if i % 2 == 0 else 5 - first for i in range(13))  # noqa: E731
_blocks = lambda p: tuple(int(k) for k, n in zip(p.split("-"), (2, 2, 3, 3, 3)) for _ in range(n))  # noqa: E731
VGG_BLOCK_PATTERNS = ("3-2-3-2-3", "2-3-2-3-2", "3-3-3-2-2", "2-2-2-3-3",
                      "2-3-3-3-3", "3-2-3-3-3", "3-3-2-3-3", "3-3-3-2-3", "3-3-3-3-2")
VGG_FX_KERNELS = {"k3x3": (3,) * 13, "k2x2": (2,) * 13, "kalt3-2": _alt(3), "kalt2-3": _alt(2),
                  **{f"kblocks{p}": _blocks(p) for p in VGG_BLOCK_PATTERNS}}
with torch.device("meta"):  # the fuse map depends only on where the ZeroPad2d's sit: kernel pattern x stem stride
    _VGG_FX_FUSE = {(kn, s): _conv_groups(_vgg_adapted_features(ks, s, 2, 5))
                    for kn, ks in VGG_FX_KERNELS.items() for s in (1, 2)}
    _VGG_MAP = {(s, pk, pn): _map_side(_vgg_adapted_features((3,) * 13, s, pk, pn))  # kernel-independent (tested)
                for s, pk, pn in product((1, 2), (2, 3), (5, 4))}
for (kn, ks), s, pk, pn, head in product(VGG_FX_KERNELS.items(), (1, 2), (2, 3), (5, 4), ("gap", "fc", "fcdrop")):
    for pt in (False, True) if kn == "k3x3" else (False,):
        _register_cell(partial(VGGAdapted, kernels=ks, stem_stride=s, pool_kernel=pk, pool_count=pn,
                               head="gap" if head == "gap" else "fc", dropout=0.5 * (head == "fcdrop"), pretrained=pt),
                       _VGG_FX_FUSE[kn, s], 1e-3, family="vgg16", kernels=kn, stride=s, pool_kernel=pk, pool_count=pn,
                       map_side=_VGG_MAP[s, pk, pn], head="gap" if head == "gap" else "fc", dropout=head == "fcdrop",
                       bn=True, pretrained=pt)

# Phase 11 ResNet block (configs/experiments/phase_11_resnet_kernel_stem.yaml): ResNetAdapted cells, <kernels> = stem +
# blocks. k7-3 = ResNet-18 itself (7x7 stem, 3x3 blocks; its _pretrained twin = resnet18tv); k3x3 / k2x2 = every conv;
# kalt3-2 = 3x3 stem, then 2x2 / 3x3 alternating (each block's conv1 / conv2); k7-2 = the 7x7 stem kept, 2x2 blocks;
# k3x3deepstem / k2x2deepstem = the stem as three convs (ResNet-C). map 2 = torchvision's geometry at 64px for every cell.
RESNET_FX_KERNELS = {"k7-3": (7, (3, 3)), "k3x3": (3, (3, 3)), "k2x2": (2, (2, 2)), "kalt3-2": (3, (2, 3)),
                     "k7-2": (7, (2, 2)), "k3x3deepstem": ("3deep", (3, 3)), "k2x2deepstem": ("2deep", (2, 2))}
for _kn, (_stem, _blocks) in RESNET_FX_KERNELS.items():
    with torch.device("meta"):
        _f = ResNetAdapted(stem=_stem, blocks=_blocks).features
    for _pt in (False, True) if _kn == "k7-3" else (False,):
        _register_cell(partial(ResNetAdapted, stem=_stem, blocks=_blocks, pretrained=_pt), find_fuse_groups(_f), 1e-3,
                       family="resnet18", kernels=_kn, stride=2, pool_kernel=3, pool_count=1, map_side=_map_side(_f),
                       head="gap", dropout=False, bn=True, pretrained=_pt)

# Phase 12 CIFAR-100 (phase_12_cifar100.yaml): the same nets (GAP + BN, the 64px layout / VGG16's own) fed 32x32 images with
# 100 classes -- _in32, the ctor carries num_classes because scripts/train.py builds every model with ctor(). AlexNet also with
# FC + Dropout + BN (2026-12-11, does the FC penalty of 2x2 recur on CIFAR-100?): the head resamples the 4x4 map to 6x6.
for kn, (head, d) in product(("k11-5-3", "k3x3", "k2x2", "kalt3-2"), (("gap", False), ("fc", True))):
    geo = dict(kernels=FX_KERNELS[kn], stem_stride=2, pool_kernel=2, pool_count=2)
    with torch.device("meta"):
        side = _map_side(AlexNetAdapted(head="gap", **geo).features, 32)
    _register_cell(partial(AlexNetAdapted, head=head, batch_norm=True, dropout=0.5 * d, num_classes=100, **geo),
                   _FX_FUSE[kn, True], 3e-4, input_size=32, family="alexnet", kernels=kn, stride=2, pool_kernel=2,
                   pool_count=2, map_side=side, head=head, dropout=d, bn=True, pretrained=False)
for kn in ("k3x3", "k2x2", "kalt3-2"):
    with torch.device("meta"):
        side = _map_side(_vgg_adapted_features(VGG_FX_KERNELS[kn], 1, 2, 5), 32)
    _register_cell(partial(VGGAdapted, kernels=VGG_FX_KERNELS[kn], stem_stride=1, pool_kernel=2, pool_count=5, head="gap",
                           dropout=0.0, num_classes=100, pretrained=False),
                   _VGG_FX_FUSE[kn, 1], 1e-3, input_size=32, family="vgg16", kernels=kn, stride=1, pool_kernel=2,
                   pool_count=5, map_side=side, head="gap", dropout=False, bn=True, pretrained=False)

# large-scale sweep (see configs/experiments/large_scale.yaml)
FUSE_MAP_ALEXNET_SMALLKERNEL = [["0", "1"], ["3", "4"], ["6", "7"], ["8", "9"], ["10", "11"]]
register_model(
    "alexnet_smallkernel",
    AlexNetSmallKernel,
    fuse_map=FUSE_MAP_ALEXNET_SMALLKERNEL,
    fuse_root_attr="features",
    lr=3e-4,
)
# Phase 11 head/BN ablation FC twin (phase_11_head_bn_ablation.yaml, archived: outputs/pcad/archive_adamw_recipe/) --
# features indices are unchanged by the head swap, so this reuses the GAP variant's fuse_map.
register_model("alexnet_smallkernel_fc", partial(AlexNetSmallKernel, head="fc"),
               fuse_map=FUSE_MAP_ALEXNET_SMALLKERNEL, fuse_root_attr="features", lr=3e-4)
# The two non-grid AlexNets of Phase 11 under descriptive names -- the same nets as the legacy names. k3x3stacked shares
# the k3x3 grid cells' geometry (stride 2, two 2x2 pools, 8x8 map), so the analysis pairs them: one extra 3x3 per stage.
for _old, _head, _bn in (("alexnet_stacked_gap", "gap", True), ("alexnet_stacked", "fc", True),
                         ("alexnet_stacked_gap_nobn", "gap", False), ("alexnet_stacked_fc_nobn", "fc", False),
                         ("alexnet_smallkernel", "gap", False), ("alexnet_smallkernel_fc", "fc", False)):
    _spec = MODEL_REGISTRY[_old]
    with torch.device("meta"):
        _side = _map_side(_spec["ctor"]().features)
    _register_cell(_spec["ctor"], _spec["fuse_map"], _spec["lr"], family="alexnet",
                   kernels="k3x3stacked" if "stacked" in _old else "k3x3narrow", stride=1 if "smallkernel" in _old else 2,
                   pool_kernel=2, pool_count=2, map_side=_side, head=_head, dropout=False, bn=_bn, pretrained=False)
# k2x2stacked: the same depth compensation for the 2x2 cells (two 2x2 per stage, C2sp), BN only
for _head in ("gap", "fc"):
    _ctor = partial(AlexNetStacked, head=_head, kernel_size=2)
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, _conv_groups(_f), 1e-3, family="alexnet", kernels="k2x2stacked", stride=2, pool_kernel=2,
                   pool_count=2, map_side=_map_side(_f), head=_head, dropout=False, bn=True, pretrained=False)
# FC + Dropout 0.5, AlexNet's own head (Krizhevsky et al. 2012 Sec. 4.2): the stacked twins of the grid's fcdrop_bn cells
for _k in (3, 2):
    _ctor = partial(AlexNetStacked, head="fc", kernel_size=_k, dropout=0.5)
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, _conv_groups(_f), 1e-3, family="alexnet", kernels=f"k{_k}x{_k}stacked", stride=2,
                   pool_kernel=2, pool_count=2, map_side=_map_side(_f), head="fc", dropout=True, bn=True, pretrained=False)
# Phase 13 hybrids (phase_13_hybrids.yaml, docs/logs/PHASE13_LOG.md): the 64px layout's GAP + BN net, kernel
# (3x3 / 2x2) x conv1 (that kernel / AlexNet's 11x11) x body (5 convs / two per stage / two per stage as a residual block)
# x conv1 stride (2 / 1). <kernels> names the body: k11-3stacked = 11x11 conv1, then 3x3 two per stage; k3x3residual =
# k3x3stacked with a skip over each stage's pair (He et al. 2016). The stride-2 plain and stacked cells exist above.
for _k, _stem, _body, _s in product((3, 2), (None, 11), ("", "stacked", "residual"), (2, 1)):
    _kn = (f"k11-{_k}" if _stem else f"k{_k}x{_k}") + _body
    if _s == 2 and (not _body or (_body == "stacked" and not _stem)):
        continue
    _ctor = (partial(AlexNetStacked, head="gap", kernel_size=_k, stem_kernel=_stem, stem_stride=_s, residual=_body == "residual")
             if _body else partial(AlexNetAdapted, head="gap", batch_norm=True, kernels=FX_KERNELS[_kn], stem_stride=_s))
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, find_fuse_groups(_f), 1e-3, family="alexnet", kernels=_kn, stride=_s, pool_kernel=2,
                   pool_count=2, map_side=_map_side(_f), head="gap", dropout=False, bn=True, pretrained=False)
# Phase 13 Stage B (phase_13_bottleneck_fire.yaml, docs/logs/PHASE13_LOG.md): the stride-1 GAP + BN body with every conv a
# Bottleneck or a Fire unit whose one spatial conv is k x k (3x3 / 2x2), one unit per stage (k<k>bottleneck / k<k>fire, beside
# the 5-conv k<k>x<k> cell) or two (k<k>bottleneckstacked / k<k>firestacked, beside k<k>stacked). k3x3fire IS AlexNetFire.
for _k, _unit, _body in product((3, 2), ("bottleneck", "fire"), ("", "stacked")):
    _ctor = partial(AlexNetStacked, head="gap", kernel_size=_k, stem_stride=1, unit=_unit, per_stage=2 if _body else 1)
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, find_fuse_groups(_f), 1e-3, family="alexnet", kernels=f"k{_k}x{_k}{_unit}{_body}", stride=1,
                   pool_kernel=2, pool_count=2, map_side=_map_side(_f), head="gap", dropout=False, bn=True, pretrained=False)
# phase_13_mixed_kernels (2026-12-16, docs/logs/PHASE13_LOG.md): the stride-1 two-per-stage body with a 3x3 and a 2x2 in every
# stage, 3x3 first (kalt3-2stacked) or 2x2 first (kalt2-3stacked), beside k3x3stacked / k2x2stacked stride 1
for _a, _b in ((3, 2), (2, 3)):
    _ctor = partial(AlexNetStacked, head="gap", kernel_size=_a, second_kernel=_b, stem_stride=1)
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, find_fuse_groups(_f), 1e-3, family="alexnet", kernels=f"kalt{_a}-{_b}stacked", stride=1,
                   pool_kernel=2, pool_count=2, map_side=_map_side(_f), head="gap", dropout=False, bn=True, pretrained=False)
# phase_13_unit_hybrids (2026-12-19, docs/logs/PHASE13_LOG.md "2026-12-19 (unit hybrids)"): unit x skip x kernel on the same
# stride-1 two-per-stage GAP + BN body -- Bottleneck / Fire with a skip around each unit, the stage's pair 3x3 then 2x2 in
# the residual / Fire / Bottleneck bodies, MBConv and depthwise-separable units, and MixConv (half the filters 3x3, half 2x2)
# on this body and on the Phase 11 5-conv one (kmix3-2: conv1 stride 2, map 8)
UNIT_HYBRIDS = {
    **{f"k{k}x{k}{u}residual": dict(kernel_size=k, unit=u, residual=True) for u in ("fire", "bottleneck") for k in (3, 2)},
    "kalt3-2residual": dict(kernel_size=3, second_kernel=2, residual=True),
    **{f"kalt3-2{u}stacked": dict(kernel_size=3, second_kernel=2, unit=u) for u in ("fire", "bottleneck")},
    **{f"k{k}x{k}{u}stacked": dict(kernel_size=k, unit=u) for u in ("mbconv", "dwsep") for k in (3, 2)},
    "kmix3-2": dict(unit="mixconv", per_stage=1, stem_stride=2),
    "kmix3-2stacked": dict(unit="mixconv"),
}
for _kn, _kw in UNIT_HYBRIDS.items():
    _ctor = partial(AlexNetStacked, head="gap", **{"stem_stride": 1, **_kw})
    with torch.device("meta"):
        _f = _ctor().features
    _register_cell(_ctor, find_fuse_groups(_f), 1e-3, family="alexnet", kernels=_kn, stride=_ctor.keywords["stem_stride"],
                   pool_kernel=2, pool_count=2, map_side=_map_side(_f), head="gap", dropout=False, bn=True, pretrained=False)
# Phase 16 (phase_16_resolution_in{64,128}.yaml, docs/logs/PHASE16_LOG.md): does the kernel's cost depend on the image size?
# Tiny ImageNet's 200 classes rebuilt from full-resolution ImageNet at 64 and 128 px. The 64 px arm runs these cells as they
# are; the 128 px arm their _in128 twins: the same ctor (GAP, or an FC head that resamples its map to 6x6), so only the map
# side changes. AlexNet GAP + BN at 3 kernels and FC + Dropout + BN at 3x3 / 2x2 (the kernel-cost paper), the stride-1
# two-per-stage bodies (the recovery paper).
RESOLUTION_NETS = ([f"alexnet_{k}_stride2_2pool2x2_map8_gap_bn" for k in ("k11-5-3", "k3x3", "k2x2")]
                   + [f"alexnet_{k}_stride2_2pool2x2_map8_fcdrop_bn" for k in ("k3x3", "k2x2")]
                   + [f"alexnet_{k}stacked_stride1_2pool2x2_map16_gap_bn" for k in ("k3x3", "k2x2")])
for _base in RESOLUTION_NETS:
    _spec, _fx = MODEL_REGISTRY[_base], {k: v for k, v in CELL_FACTORS[_base].items() if k != "input_size"}
    with torch.device("meta"):
        _fx["map_side"] = _map_side(_spec["ctor"]().features, 128)
    _register_cell(_spec["ctor"], _spec["fuse_map"], _spec["lr"], input_size=128, **_fx)
# models/compensation.py — exists since the Phase 2 QAT-drop investigation, never
# trained (Winograd-FPGA plano_avaliacao_redes_winograd.md Fase 1). No `features`
# Sequential (named conv/bn/relu attrs instead), so find_fuse_groups like the
# compensation.py models below rather than an explicit index-based fuse_map.
register_model(
    "alexnet_small_kernel_with_bn",
    AlexNetSmallKernelWithBN,
    fuse_map=find_fuse_groups(AlexNetSmallKernelWithBN()),
    lr=3e-4,
)

# notebooks/phase_3_compensation_and_hybrids/compensation_qat.ipynb
FUSE_DEPTHWISESEP = [
    ["0", "1", "2"], ["3", "4", "5"],
    ["7", "8", "9"], ["10", "11", "12"],
    ["14", "15", "16"], ["17", "18", "19"],
    ["20", "21", "22"], ["23", "24", "25"],
    ["26", "27", "28"], ["29", "30", "31"],
]
FUSE_MAP_DILATED = [
    ["0", "1", "2"], ["4", "5", "6"],
    ["8", "9", "10"], ["11", "12", "13"],
    ["14", "15", "16"],
]
FUSE_FACTORIZED = [
    ["0", "1", "2"], ["3", "4", "5"],
    ["8", "9", "10"], ["11", "12", "13"],
    ["15", "16", "17"], ["18", "19", "20"],
    ["21", "22", "23"], ["24", "25", "26"],
    ["27", "28", "29"], ["30", "31", "32"],
]
FUSE_GROUPCONV = [
    ["0", "1", "2"],
    ["4", "5", "6"],
    ["8", "9", "10"],
    ["11", "12", "13"],
    ["14", "15", "16"],
]
register_model("alexnet_bottleneck", AlexNetBottleneck, fuse_map=find_fuse_groups(AlexNetBottleneck()), lr=1e-3)
register_model("alexnet_factorized", AlexNetFactorized, fuse_map=FUSE_FACTORIZED, fuse_root_attr="features", lr=3e-4)
register_model("alexnet_groupconv", AlexNetGroupConv, fuse_map=FUSE_GROUPCONV, fuse_root_attr="features", lr=1e-3)
register_model("alexnet_depthwisesep", AlexNetDepthwiseSep, fuse_map=FUSE_DEPTHWISESEP, fuse_root_attr="features", lr=1e-3)
register_model("alexnet_residual", AlexNetResidual, fuse_map=find_fuse_groups(AlexNetResidual()), lr=3e-4)
register_model("alexnet_fire", AlexNetFire, fuse_map=find_fuse_groups(AlexNetFire()), lr=1e-3)
register_model("alexnet_fire_bypass", AlexNetFireBypass, fuse_map=find_fuse_groups(AlexNetFireBypass()), lr=1e-3)
# QAT skipped — Sigmoid isn't fbgemm-fusable, so this trains FP32-only (matches the notebook).
register_model("alexnet_se", AlexNetSE, fuse_map=[], lr=3e-4)
register_model("alexnet_dilated_fc", AlexNetDilatedFC, fuse_map=FUSE_MAP_DILATED, fuse_root_attr="features", lr=1e-3)
register_model("alexnet_dilated_gap", AlexNetDilatedGAP, fuse_map=FUSE_MAP_DILATED, fuse_root_attr="features", lr=1e-3)

# notebooks/phase_3_compensation_and_hybrids/efficient_hybrids_qat.ipynb
register_model("tinyhybridnet", TinyHybridNet, fuse_map=find_fuse_groups(TinyHybridNet()), lr=3e-4)
register_model("tinymobilenetv2", TinyMobileNetV2, fuse_map=find_fuse_groups(TinyMobileNetV2()), lr=3e-4)

# notebooks/phase_4_compression_and_final_architecture/final_architecture_qat.ipynb
register_model(
    "alexnet_final_bottleneck_residual",
    AlexNetFinalBottleneckResidual,
    fuse_map=find_fuse_groups(AlexNetFinalBottleneckResidual()),
    lr=1e-3,
)
register_model(
    "alexnet_final_fire_residual",
    AlexNetFinalFireResidual,
    fuse_map=find_fuse_groups(AlexNetFinalFireResidual()),
    lr=1e-3,
)
register_model(
    "alexnet_final_bottleneck_fire",
    AlexNetFinalBottleneckFire,
    fuse_map=find_fuse_groups(AlexNetFinalBottleneckFire()),
    lr=1e-3,
)
register_model(
    "alexnet_final_depthwise_fire",
    AlexNetFinalDepthwiseFire,
    fuse_map=find_fuse_groups(AlexNetFinalDepthwiseFire()),
    lr=1e-3,
)

# docs/plans/PHASE8_PLAN.md Task 2. patch-embedding Conv2d in ViT/Swin has no adjacent BN
# (uses LayerNorm), so fuse_map=[] for the pure-attention models -- only
# hybrid_bottleneck_swin's _AlexBottleneck stem has fusable Conv-BN-ReLU triples.
# lr/weight_decay follow DeiT's recipe (Touvron et al. 2021), not this project's
# CNN-tuned defaults (Task 4 Pitfalls / Blocking Issue #5); warmup_epochs is set at
# the experiment-config level (configs/experiments/phase_8_efficient_vit.yaml) since it isn't a
# per-model registry field.
register_model("vit_tiny", vit_tiny, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model("deit_tiny", deit_tiny, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model("swin_pico_w2", swin_pico_w2, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model("swin_pico_w4", swin_pico_w4, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model("swin_pico_w8", swin_pico_w8, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model("swin_pico_poolmixer", swin_pico_poolmixer, fuse_map=[], lr=5e-4, weight_decay=0.05)
register_model(
    "hybrid_bottleneck_swin",
    hybrid_bottleneck_swin,
    fuse_map=find_fuse_groups(hybrid_bottleneck_swin()),
    lr=5e-4,
    weight_decay=0.05,
)

# 3x3-restricted conv stem in front of attention (H5 follow-up) -- unlike the models
# above, these DO have fusable Conv-BN-ReLU triples in their stem (find_fuse_groups
# recurses into ViTTinyConvStem's conv_stem_configs Sequential / SwinPico's replaced
# features[0][0]), see models/vit_variants.py for why.
register_model(
    "vit_tiny_convstem",
    vit_tiny_convstem,
    fuse_map=find_fuse_groups(vit_tiny_convstem()),
    lr=5e-4,
    weight_decay=0.05,
)
register_model(
    "swin_pico_convstem",
    swin_pico_convstem,
    fuse_map=find_fuse_groups(swin_pico_convstem()),
    lr=5e-4,
    weight_decay=0.05,
)

# Winograd-FPGA study (configs/experiments/budget_unico.yaml). Geometry comes from the
# sibling repo's own builders via ml/winograd_bridge.py -- see its docstring for why the
# native classes above can't be reused (same shapes, different state_dict keys). Network
# set follows Winograd-FPGA/docs/plano_avaliacao_redes_winograd.md §2.3/§2.4 as of 2026-09-10.
# No fuse_map (no fbgemm qat/int8 stage) and no lr: budget_unico's uniform_hparams gives
# every model the same one.
# NOTE: ctor() needs WINOGRAD_FPGA_ROOT to resolve -- unlike every ctor above it can raise
# at model-construction time; scripts/pcad/preflight_budget_unico.py builds each one first.
register_model("vgg_style_fpga", custom_model("vgg_style"))
register_model("alexnet_3x3_fc_fpga", custom_model("alexnet_3x3_fc"))
register_model("alexnet_stacked_fpga", custom_model("alexnet_stacked"))
register_model("alexnet_fire_fpga", custom_model("alexnet_fire"))
register_model("alexnet_fire_bypass_fpga", custom_model("alexnet_fire_bypass"))
register_model("alexnet_bottleneck_fpga", custom_model("alexnet_bottleneck"))
register_model("alexnet_final_fire_residual_fpga", custom_model("alexnet_final_fire_residual"))
register_model("alexnet_final_bottleneck_residual_fpga", custom_model("alexnet_final_bottleneck_residual"))
register_model("repvgg_a0_fpga", custom_model("repvgg_a0", convert=False))  # trains raw -- see custom_model's caveat
register_model("wrn_16_4_fpga", custom_model("wrn_16_4"))
register_model("wrn_28_2_fpga", custom_model("wrn_28_2"))
register_model("googlenet_fpga", torchvision_model("googlenet"))
register_model("resnet18_fpga", torchvision_model("resnet18"))
register_model("vgg13_fpga", torchvision_model("vgg13"))
register_model("squeezenet1_1_fpga", torchvision_model("squeezenet1_1"))  # out of budget_unico: qat_wino breaks on it

# Originais das redes que a adaptacao ao acelerador MUDA
# (Winograd-FPGA/scripts/avaliacao_redes/diff_adaptacao.py, 2026-09-25): a MESMA rede antes da conversao,
# para medir o custo da adaptacao com o mesmo protocolo (configs/experiments/budget_unico_orig.yaml).
# Custom: o builder da ponte sem convert_stride2_and_pools. Torchvision: so' a cabeca de 200
# classes (o `par()` do diff_adaptacao.py e' a mesma definicao). As outras 7 do budget_unico
# nao mudam (custo 0 por construcao) e nao tem _orig.
for _n in ("alexnet_stacked", "alexnet_bottleneck", "wrn_16_4", "wrn_28_2"):
    register_model(f"{_n}_orig", custom_model(_n, convert=False))
from torchvision import models as _tvm  # noqa: E402
register_model("resnet18_orig", partial(_tvm.resnet18, weights=None, num_classes=200))
register_model("googlenet_orig", partial(_tvm.googlenet, weights=None, num_classes=200,
                                         aux_logits=False, init_weights=True))
register_model("vgg13_orig", partial(_tvm.vgg13_bn, weights=None, num_classes=200))  # vgg13_fpga = vgg13_bn

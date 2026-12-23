"""How every figure of Phases 11-17 looks: savefig (the one way a figure is written, and where its English and slide copies
branch off), the kernels' colours and names, the reference lines and the early-best mark. The palette is ml/plotting.py's."""
import os
from textwrap import fill

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ml.plotting import AMBER, BLUE, GREEN, PURPLE, RED, TEXT_PRIMARY, TEXT_SECONDARY, shade
from scripts.analysis.language import comma_decimals, english
from scripts.analysis.runs import BASE_KEY, ROOT, healthy_run
from scripts.analysis.slide_copies import DPI, PAD, slides

FIGS = ROOT / "results/figures_generated/phase_11_kernel_size_comparison"  # savefig's default; every other phase passes its own
BASE_LABEL = "AlexNet original sem adaptar (mapa 1×1)"
HEALTHY_LABEL = "AlexNet original com entrada\nampliada a 224 px (mapa 6×6)"
# the other families' own reference nets, for their rows of the factor figures (figure 03 draws VGG_BASE too)
VGG_BASE = ("vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn", "VGG16 original (3×3)")
RESNET_BASE = ("resnet18_k7-3_stride2_1pool3x3_map2_gap_bn", "ResNet-18 original (do zero)")
# {term a label uses: its definition} -- a figure states only the ones its labels use
LAYOUTS = {"layout original": "layout original = o da AlexNet original: conv1 stride 4 + 3 max-pools 3×3/2 → mapa final 1×1 em 64×64",
           "64px": "64px = layout adaptado a 64×64: conv1 stride 2 + 2 max-pools 2×2 → mapa final 8×8"}
EARLY_GRAY = "#6b6b6b"
EARLY_SHORT = "INT8 inflado pelo QAT"  # legends whose caption explains the mark (the article's figures 7-10, 13, 15)
EARLY_LABEL = EARLY_SHORT + "\n(melhor época FP32 antes de 80% do treino)"  # two lines: legends of narrow figures


def savefig(fig, name, figs=None):
    figs = figs or FIGS
    dpi, pad = 150, 0.1
    if os.environ.get("FIG_LANG") == "en":  # the papers' English copies, beside these (scripts/analysis/language.py)
        figs, dpi = english(fig, name, figs), 300  # IEEE asks 300 dpi for raster figures
        if figs is None:  # not in a paper: no English copy
            plt.close(fig)
            return
    else:
        comma_decimals(fig)
    if os.environ.get("FIG_MEDIUM") == "slides":  # the talk's big-screen copies (scripts/analysis/slide_copies.py)
        figs, dpi, pad = slides(fig, name, figs), DPI, PAD
        if figs is None:  # not on a slide: no copy
            plt.close(fig)
            return
    figs.mkdir(parents=True, exist_ok=True)
    if getattr(fig, "_suptitle", None):  # ponytail: matplotlib keeps no public handle; a long title must not widen the PNG
        fig._suptitle.set_wrap(True)     # past the drawn size (bbox_inches="tight" would, shrinking the printed figure)
    fig.savefig(figs / name, dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print(f"wrote {figs / name}")


def early_hatch(early):
    """bar() kwargs that hatch an early-best run's bar; none otherwise, so an unflagged bar is drawn exactly as before."""
    return dict(hatch="///", edgecolor=EARLY_GRAY) if early else {}


def early_ring(ax, x, y, s=170):
    """Grey ring around an early-best run's point."""
    ax.scatter(x, y, s=s, facecolors="none", edgecolors=EARLY_GRAY, lw=1.4, zorder=6)


def early_handle(kind, label=EARLY_LABEL):
    """Legend entry for the early-best mark: 'ring' (scatter figures) or 'hatch' (bar figures)."""
    if kind == "ring":
        return Line2D([], [], marker="o", mfc="none", mec=EARLY_GRAY, mew=1.4, ms=12, ls="", label=label)
    return Patch(facecolor="white", hatch="///", edgecolor=EARLY_GRAY, label=label)


def int8_bar(ax, x, value, width, color, early=False):
    """INT8 bar beside its FP32 one, in a light fill (nothing while the run's INT8 is still missing); hatched for an
    early-best run."""
    if pd.notna(value):
        ax.bar(x, value, width, color=color, alpha=0.45, **{"edgecolor": "white", **early_hatch(early)})


def precision_handles(color=TEXT_SECONDARY):
    return [Patch(facecolor=color, label="barra cheia = FP32"), Patch(facecolor=color, alpha=0.45, label="barra clara ao lado = INT8")]


def reference_lines(ax, df, key=BASE_KEY, label=BASE_LABEL, stage="fp32", text="right"):
    """One dashed line at the baseline run's top-1 (stage), named on the plot with both its numbers -- its FP32 and
    INT8 sit ~0.2 pp apart, two lines overlapped. For BASE_KEY a dotted line beside it at HEALTHY_KEY's (the same net at
    a healthy map), once that run has finished. text: "right" = outside the axes (bar figures: bars cover the inside),
    "left" = inside, above the line, None = line only (a middle panel). Nothing until the baseline has run."""
    r = df[(df.key == key) & (df.seed == 42)]
    if r.empty or pd.isna(r.iloc[0][stage]):
        return
    lines = [(r.iloc[0], label, "--")]
    healthy = healthy_run() if key == BASE_KEY else None
    if healthy:
        lines.append((healthy, HEALTHY_LABEL, ":"))
    for r, name, ls in lines:
        ax.axhline(r[stage], color=TEXT_PRIMARY, ls=ls, lw=1.3, zorder=4)
        if text:
            out = text == "right"
            ax.text(1.01 if out else 0.01, r[stage], f"{fill(name, 24)}\n{r['fp32']:.1f}% FP32 · {r['int8']:.1f}% INT8",
                    transform=ax.get_yaxis_transform(), ha="left", va="center" if out else "bottom", fontsize=9, clip_on=False,
                    zorder=6, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))
    # axhline only rescales when the line falls outside the current limits: one inside the top margin sat on the frame
    # (figures 05 / 06). The lines are in the data limits already, so the margin goes above them too
    ax.autoscale_view(scalex=False)


def reference_handles(df, key=BASE_KEY, label=BASE_LABEL):
    """Legend entries for reference_lines(..., text=None): its lines with the numbers its text would print beside the axes
    -- in a legend they cost no width, which the article's printed figures do not have (2026-11-11 review)."""
    r = df[(df.key == key) & (df.seed == 42)]
    if r.empty or pd.isna(r.iloc[0]["fp32"]):
        return []
    lines = [(r.iloc[0], label, "--")] + ([(h, HEALTHY_LABEL, ":")] if key == BASE_KEY and (h := healthy_run()) else [])
    return [Line2D([], [], color=TEXT_PRIMARY, ls=ls, lw=1.3, label=f"{fill(name, 34)}:\n{r['fp32']:.1f}% FP32 · {r['int8']:.1f}% INT8")
            for r, name, ls in lines]


K4 = ["k11-5-3", "k3x3", "k2x2", "kalt3-2"]
KLABEL = {"k11-5-3": "11-5-3-3-3", "k3x3": "3×3", "k2x2": "2×2", "kalt3-2": "alternado 3-2", "k3x3stacked": "3×3, dois por estágio",
          "k2x2stacked": "2×2, dois por estágio", "k11-3": "conv1 11×11 + 3×3", "k11-2": "conv1 11×11 + 2×2", "k7-3": "7×7 + 3×3 (original)", "k7-2": "conv1 7×7 + 2×2",
          "k3x3deepstem": "3×3, conv1 profunda", "k2x2deepstem": "2×2, conv1 profunda"}
# every Phase 11 colour comes from ml/plotting.py's report palette; a deeper variant of a kernel = a darker shade of its hue
KCOLOR = {"k11-5-3": AMBER, "k3x3": GREEN, "k2x2": BLUE, "kalt3-2": RED, "k3x3stacked": shade(GREEN, 0.45), "k2x2stacked": shade(BLUE, 0.45),
          "k11-3": PURPLE, "k11-2": shade(PURPLE, 0.45),  # purple = a large conv1 / stem before a small-kernel body (as k7-2); darker = 2x2 body
          "k7-3": AMBER, "k7-2": shade(PURPLE, 0.45), "k3x3deepstem": shade(GREEN, 0.45), "k2x2deepstem": shade(BLUE, 0.45)}  # deep stem = depth, as stacked
RESNET_K = ["k7-3", "k3x3", "k2x2", "kalt3-2", "k7-2", "k3x3deepstem", "k2x2deepstem"]
FAMILY_TAG = {"vgg16": "VGG16", "resnet18": "ResNet-18"}  # nets kept at their own geometry, always with BN
GEOMS = {(2, 2, 2): "layout 64px\nconv1 s2, 2 pools 2×2", (4, 2, 2): "conv1 s4,\n2 pools 2×2",
         (2, 3, 3): "conv1 s2,\n3 pools 3×3", (4, 3, 3): "layout original\nconv1 s4, 3 pools 3×3"}
GEO_LABEL = {(2, 2, 2): "64px", (4, 3, 3): "layout original"}
# a family net's name in the figures, as the article's tables write it; a key missing here prints without its alexnet_ prefix
FAMILY_NAME = {"alexnet_bottleneck": "Bottleneck", "alexnet_depthwisesep": "DepthwiseSep", "alexnet_fire": "Fire",
               "alexnet_fire_bypass": "FireBypass", "alexnet_final_bottleneck_fire": "Bottleneck + Fire",
               "alexnet_final_bottleneck_residual": "FinalBottleneckResidual", "alexnet_final_depthwise_fire": "Depthwise + Fire",
               "alexnet_final_fire_residual": "Fire + residual", "alexnet_small_kernel_with_bn": "SmallKernel + BN",
               "mobilenetv2": "MobileNetV2 (pré-treinada)", "mobilenetv2_scratch": "MobileNetV2 (do zero)",
               "tinymobilenetv2": "TinyMobileNetV2", "tinyhybridnet": "TinyHybridNet", "vgg_style": "VGG-Style"}


def cell_label(f, skip=()):
    """kernel · geometry · head · Dropout · BN · pretraining of one cell (a factor dict, row or Series), leaving out the
    factors in skip -- with skip = the factor a matched pair varies, what its two cells share. A family net: its name."""
    g = f.get if hasattr(f, "get") else (lambda k, d=None: getattr(f, k, d))
    if g("family") == "família":
        return FAMILY_NAME.get(g("key"), g("key").removeprefix("alexnet_"))
    s, pk, pn = (int(g(k)) for k in ("stride", "pool_kernel", "pool_count"))
    tag = FAMILY_TAG.get(g("family"), "")
    geo = ("" if tag else f"{pn} pools {pk}×{pk}" if "stride" in skip else f"conv1 stride {s}" if "pooling" in skip
           else GEO_LABEL.get((s, pk, pn), f"conv1 s{s} · {pn} pools {pk}×{pk}"))
    k = g("kernels")  # a VGG kernel-block pattern (kblocks3-3-3-2-2) has no KLABEL entry: "kernel por bloco 3-3-3-2-2"
    tags = [tag + ("" if "kernels" in skip else " " * bool(tag) + KLABEL.get(k, k.replace("kblocks", "kernel por bloco ")) + "†" * bool(g("approx", False))), geo,
            "" if "head" in skip else {"gap": "GAP", "fc": "FC"}[g("head")], "Dropout" * (bool(g("dropout")) and "dropout" not in skip),
            "" if "bn" in skip or tag else ("BN" if g("bn") else "sem BN"), "pré-treino" * (bool(g("pretrained")) and "pretrained" not in skip),
            "224 px" * bool(g("input_size") == 224 and "input_size" not in skip)]
    return " · ".join(t for t in tags if t)


FMARK = {"alexnet": "o", "vgg16": "s", "resnet18": "D", "família": "X"}  # figures 13/17/25: the marker is the family
FLABEL = {"alexnet": "AlexNet", "vgg16": "VGG16", "resnet18": "ResNet-18", "família": "outras redes"}


def seed_dots(ax, x, r, c):
    """Every seed of one net at x (FP32 filled, INT8 hollow) and a tick at the FP32 seed mean -- figure 26 and Phase 12's
    03, where the ~1 pp a contrast asks about would vanish on a bar axis from 0. True when an INT8 got the early-best ring."""
    ax.scatter([x] * len(r), r.fp32, color=c, s=55, zorder=3)
    ax.scatter([x] * len(r), r.int8, marker="D", facecolors="white", edgecolors=c, lw=1.6, s=55, zorder=3)
    ax.plot([x], [r.fp32.mean()], color=c, marker="_", ms=22, zorder=2)
    for e in r[r.early_best].itertuples():
        early_ring(ax, x, e.int8)
    return bool(r.early_best.any())


SEED_HANDLES = [Line2D([], [], marker="o", color=TEXT_SECONDARY, ls="", ms=7, label="FP32 (uma seed por ponto)"),
                Line2D([], [], marker="D", mfc="white", mec=TEXT_SECONDARY, ls="", ms=7, label="INT8 (uma seed por ponto)"),
                Line2D([], [], marker="_", color=TEXT_SECONDARY, ls="", ms=12, label="média FP32 das seeds")]

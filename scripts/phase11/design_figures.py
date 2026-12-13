"""Phase 11 figures 13-20, 24-26, 29, 30 -- the design read through its factors (ml/model_registrations.py:CELL_FACTORS), not run names.
Selecting by factor is what lets one file draw the live runs and, with --archive, the superseded AdamW-recipe runs
(LEGACY maps their names onto the same factors) -- a preview of each figure's form, not its numbers: validation split,
pre-fix INT8, latencies that still timed the DataLoader, and some only-approximate twins (marked †).

    13_pareto_accuracy_cost.png     top-1 INT8 vs MACs; Pareto front numbered, named beside the plot
    25_accuracy_vs_size.png         the same against model size: FP32 top-1 x FP32 MB, INT8 top-1 x INT8 MB
    14_main_factorial_grid.png      kernel x {GAP, FC} x {no BN, BN} at the 64px layout, and the delta vs 11-5-3-3-3
    15_kernel_by_geometry.png       one line per kernel across the 4 geometries (FC + Dropout, no BN)
    16_quantization_robustness.png  INT8 - FP32 per kind of kernel (KGROUPS, families pooled; marker = family); prints its
                                    Spearman with the worst layer-input max/p99.9
    17_latency_vs_macs.png          batch-1 latency vs MACs on one machine, against the AlexNet original's ms per MAC
    18_training_curves.png          val/train top-1 per epoch at the 64px layout, {GAP, FC} x {no BN, BN}
    29_resnet_training_curves.png   the same for the ResNet-18 block, one line per stem / block kernel
    19_qat_curves.png               the 50 QAT epochs of the same nets: val top-1 with fake-quant, from the FP32 best to INT8
    20_int8_prediction_flips.png    % of test images right -> wrong and wrong -> right under INT8 (from the test logits)
    24_vgg_kernel_blocks.png        VGG16 one kernel per block between its all-3x3 and all-2x2 nets (every seed a dot)
    26_kernel_controls.png          phase_11_kernel_controls: (a) width-matched 2x2 / 3x3 pairs, (b) 2x2 -> 3x3 -> 5x5 dose-response
    30_winograd_eligible.png        top-1 INT8 vs the % of MACs in stride-1 2x2 / 3x3 convs (winograd_share), front numbered

18, 19 and 29 read the per-epoch logs, which only PCAD keeps -- fetch them first (analyze_geometry.convergence's rsync; add
archive_adamw_recipe/ to both paths for --archive).

    python -m scripts.phase11.design_figures [--archive]
"""
import argparse
import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from configs.loader import load_config
from ml.plotting import AMBER, BLUE, GREEN, GRID, NEUTRAL, PURPLE, RED, TEXT_PRIMARY, TEXT_SECONDARY, apply_report_style, shade
from scripts.phase11.analyze_geometry import (ARCHIVE, BASE_KEY, BASE_LABEL, EARLY_LABEL, EARLY_SHORT, FIGS, LOG_EPOCH,
                                              REFERENCE_REGIME, ROOT, REGIME_LABEL, RUNS, band_for, early_handle, early_ring,
                                              healthy_run, load, noise_band, noise_bands, reference_lines, savefig)

PREVIEW = ROOT / "results/archive_adamw_recipe/figures_generated/phase_11_preview"
PREVIEW_NOTE = ("PRÉVIA — runs antigas: receita AdamW, split de validação, INT8 antes das correções de 30/09–03/10; "
                "† = só aproximadamente a célula nova")
LIVE_NOTE = "seed 42 · top-1 no conjunto de teste (validação oficial do Tiny ImageNet)"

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
# figures 16 / 20: one x group per kind of kernel, every family pooled -- (family, kernel) groups were 14, 19 once the ResNet
# block lands; these stay 7. The colour repeats the group (no legend), the marker is the family, as in 13 / 17 / 25
# short lines: seven groups share 0.8 \textwidth in the article (figures 16/20)
# short labels: seven groups share 0.8 \textwidth in the article (figures 16/20); the captions spell them out
KGROUPS = [("original", {"k11-5-3", "k7-3"}, AMBER), ("3×3", {"k3x3"}, GREEN), ("2×2", {"k2x2"}, BLUE),
           ("alt. 3-2", {"kalt3-2"}, RED), ("conv1\ngrande", {"k11-3", "k11-2", "k7-2"}, PURPLE),
           ("2 por\nestágio", {"k3x3stacked", "k2x2stacked", "k3x3deepstem", "k2x2deepstem"}, shade(GREEN, 0.45)),
           ("outras", None, NEUTRAL)]
GEOMS = {(2, 2, 2): "layout 64px\nconv1 s2, 2 pools 2×2", (4, 2, 2): "conv1 s4,\n2 pools 2×2",
         (2, 3, 3): "conv1 s2,\n3 pools 3×3", (4, 3, 3): "layout original\nconv1 s4, 3 pools 3×3"}


def _f(kernels, family="alexnet", stride=2, pool_kernel=2, pool_count=2, head="fc", bn=False, dropout=False,
       pretrained=False, approx=False):
    return dict(family=family, kernels=kernels, stride=stride, pool_kernel=pool_kernel, pool_count=pool_count, head=head,
                bn=bn, dropout=dropout, pretrained=pretrained, approx=approx)


S4P3 = dict(stride=4, pool_kernel=3, pool_count=3)  # torchvision's AlexNet layout
LEGACY = {  # superseded run -> the factors of the cell it previews; approx = not layer-for-layer that cell
    "alexnet_adapted_orig_fc": _f("k11-5-3"), "alexnet_adapted_orig_gap": _f("k11-5-3", head="gap"),
    "alexnet_3x3_fc": _f("k3x3"), "alexnet_3x3_gap": _f("k3x3", head="gap"), "alexnet_3x3_gap_bn": _f("k3x3", head="gap", bn=True),
    "alexnet_adapted_2x2_fc": _f("k2x2", approx=True), "alexnet_adapted_2x2_gap": _f("k2x2", head="gap", approx=True),
    "alexnet_mixed_fc": _f("kalt3-2", approx=True), "alexnet_mixed": _f("kalt3-2", head="gap", approx=True),
    "alexnet_mixed_fc_bn": _f("kalt3-2", bn=True, approx=True), "alexnet_mixed_bn": _f("kalt3-2", head="gap", bn=True, approx=True),
    "alexnet_geo_s4_p3_fc": _f("k11-5-3", **S4P3), "alexnet_geo_s4_p3_gap": _f("k11-5-3", head="gap", **S4P3),
    "alexnet_geo_s4_p3_fc_k3": _f("k3x3", **S4P3), "alexnet_geo_s4_p2_fc": _f("k11-5-3", stride=4),
    "alexnet_geo_s2_p3_fc": _f("k11-5-3", pool_kernel=3, pool_count=3), "alexnet_geo_s2_p2_drop_fc": _f("k11-5-3", dropout=True),
    "alexnet_tv_scratch": _f("k11-5-3", dropout=True, **S4P3), "alexnet_tv": _f("k11-5-3", dropout=True, pretrained=True, **S4P3),
    "alexnet_tv_3x3": _f("k3x3", dropout=True, **S4P3), "alexnet_tv_2x2": _f("k2x2", dropout=True, approx=True, **S4P3),
    "alexnet_adapted_orig_fc_pt": _f("k11-5-3", pretrained=True),
    "alexnet_stacked": _f("k3x3stacked", bn=True), "alexnet_stacked_gap": _f("k3x3stacked", head="gap", bn=True),
    "vgg16": _f("k3x3", "vgg16", stride=1, pool_count=5, bn=True, dropout=True),
    "vgg16_2x2": _f("k2x2", "vgg16", stride=1, pool_count=5, bn=True, dropout=True, approx=True),
}
LEGACY_NOISE = ["alexnet_3x3_fc", "alexnet_adapted_orig_fc", "alexnet_3x3_gap", "alexnet_adapted_orig_gap"]  # seeds 42-44


def core(df: pd.DataFrame) -> pd.DataFrame:
    """Figures 01-22's 64 px design: without the input-size block (phase_11_input224, Tiny ImageNet enlarged to 224), the
    VGG kernel blocks (phase_11_vgg_kernel_blocks) and the controls (phase_11_kernel_controls: width-scaled nets and the
    5x5 net -- the pairing of 04-11 has no width factor), whose questions get figures of their own."""
    return df[(df.input_size.fillna(64) == 64) & ~df.kernels.fillna("").str.startswith("kblocks")
              & (df.get("width", 1.0) == 1.0) & (df.kernels != "k5x5")]


def frame(archive: bool = False, everything: bool = False) -> pd.DataFrame:
    """load() + each run's factors; the families (phase_11_families.yaml) get family 'família' and no grid factors.
    pooling = '<n>pool<k>x<k>', the one pooling factor of the design (pool count and window always change together).
    Only the core() runs unless everything (the all-runs tables)."""
    if archive:
        df = load(ARCHIVE)
        # the old runs only have the validation split; no early-best mark: it is about the current recipe's cosine-to-0
        # SGD, and the previews stay as they were
        df = df.assign(fp32=df.fp32_val, qat=df.qat_raw, int8=df.int8_raw, early_best=False)
        facts = LEGACY
    else:
        from ml.model_registrations import CELL_FACTORS
        df, facts = load(*RUNS), CELL_FACTORS
    if df.empty:
        return df
    families = load_config("experiments/phase_11_families.yaml")["models"]
    df = df[df.key.isin(facts) | df.key.isin(families)]
    assert not df.duplicated(["key", "seed"]).any(), df[df.duplicated(["key", "seed"], keep=False)][["exp", "key", "seed"]]
    f = pd.DataFrame([{"key": k, **v} for k, v in facts.items()])
    df = df.merge(f, on="key", how="left")
    df["family"] = df.family.fillna("família")
    for c in ("bn", "dropout", "pretrained", "approx"):  # bool, so ~ / query("not bn") negate (object dtype would not)
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    df["width"] = df["width"].fillna(1.0) if "width" in df else 1.0  # only the controls' cells carry one
    df["hk"] = np.where(df.family == "família", "família", np.where(df.dropout, "fcdrop", df["head"]))
    df["pooling"] = [f"{n:.0f}pool{k:.0f}x{k:.0f}" if pd.notna(k) else None for n, k in zip(df.pool_count, df.pool_kernel)]
    return df if archive or everything else core(df)


def pareto_front(cost, acc):
    """Mask of the points no other point beats on both axes (cost no higher and accuracy higher)."""
    cost, acc = np.asarray(cost, float), np.asarray(acc, float)
    mask, best = np.zeros(len(cost), bool), -np.inf
    for i in np.lexsort((-acc, cost)):  # by cost; at equal cost the most accurate first
        if acc[i] > best:
            mask[i], best = True, acc[i]
    return mask


def plain_log(ax, *axes):
    """Log scale with plain tick numbers (1, 2, 5 per decade) instead of 2x10^0."""
    for a in axes:
        getattr(ax, f"set_{a}scale")("log")
        axis = getattr(ax, f"{a}axis")
        axis.set_major_locator(mticker.LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(mticker.NullFormatter())


def color(r):
    return KCOLOR.get(r.kernels, NEUTRAL) if r.family != "família" else NEUTRAL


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


short = cell_label


def seed42(df):
    return df[df.seed == 42]


def grid_cells(df, family="alexnet", geom=(2, 2, 2)):
    """The from-scratch cells of one geometry with each head as the reference nets have it -- GAP, or FC with AlexNet's
    Dropout 0.5 (since 2026-10-07; the FC cells without Dropout are only the Dropout contrast): the main factorial's slice."""
    g = seed42(df)
    return g[(g.family == family) & (g.stride == geom[0]) & (g.pool_kernel == geom[1]) & (g.pool_count == geom[2])
             & ((g["head"] == "gap") | g.dropout.astype(bool)) & ~g.pretrained.astype(bool)]


def baseline(df):
    """AlexNet trained from scratch, torchvision's layout (with Dropout): the reference line of every figure."""
    g = seed42(df)
    b = g[(g.family == "alexnet") & (g.kernels == "k11-5-3") & (g.stride == 4) & (g.pool_kernel == 3) & g.dropout.astype(bool)
          & ~g.pretrained.astype(bool) & ~g.bn.astype(bool)]
    return b.iloc[0] if len(b) else None


def legend_kernels(kernels):
    """One entry per colour: the kernels that share one (11-5-3-3-3 and ResNet's 7-3, stacked and deep stem) are named
    together -- two entries of one colour read as a mistake."""
    names = {}
    for k in KCOLOR:
        if k in set(kernels):
            names.setdefault(KCOLOR[k], []).append(KLABEL[k])
    return [Patch(color=c, label=" / ".join(n)) for c, n in names.items()]


def base_ring(ax, x, y):
    """The big black square that marks the AlexNet original (baseline) wherever it is a point: a square, so it never reads
    as the early-best ring (2026-11-11 review)."""
    ax.scatter(x, y, s=320, marker="s", facecolors="none", edgecolors="k", lw=1.5, zorder=4)


BASE_HANDLE = Line2D([], [], marker="s", mfc="none", mec="k", mew=1.5, ls="", ms=10,  # ms 13 ran into the ring below it
                     label="AlexNet sem adaptar")  # the captions say which one


FMARK = {"alexnet": "o", "vgg16": "s", "resnet18": "D", "família": "X"}  # figures 13/17/25: the marker is the family
FLABEL = {"alexnet": "AlexNet", "vgg16": "VGG16", "resnet18": "ResNet-18", "família": "outras redes"}
EFF_NOTE = "custo efetivo: sem os pesos do classificador FC que só multiplicam as cópias repetidas pelo AdaptiveAvgPool"


def family_handles(d):
    return [Line2D([], [], marker=m, color=TEXT_SECONDARY, ls="", ms=8, label=FLABEL[f]) for f, m in FMARK.items() if f in set(d.family)]


def fig_pareto(df, figs, note, panels, name, question, high_x=False):
    """Top-1 against one cost per panel, panels = [(accuracy column, cost column, x label)] (figure 13: INT8 x MACs, 25:
    FP32 x FP32 size and INT8 x INT8 size): colour = kernel, marker = family. The fronts' nets are numbered (one numbering
    for all panels) and named at the end of the legend column beside the plot (names on the points overlapped). An INT8
    front leaves out the early-best runs (2026-10-26: QAT's extra training, not quantization, put the pretrained
    MobileNetV2 on it; they stay drawn, ringed). high_x: x is a benefit, not a cost (figure 30's Winograd share): more is better, linear axis."""
    d = seed42(df).dropna(subset=["int8"])
    sign = -1 if high_x else 1
    fronts = []
    for acc, x, _ in panels:
        e = d[~d.early_best] if acc == "int8" else d
        fronts.append(e[pareto_front(sign * e[x], e[acc])].sort_values(x))
    num = {i: n + 1 for n, i in enumerate(d.loc[pd.concat(fronts).index.unique()].sort_values("int8").index)}
    # one panel: the article prints it at \textwidth with the legend beside it -- drawn near that size
    fig, axes = plt.subplots(1, len(panels), figsize=(8.9, 5.8) if len(panels) == 1 else (16, 7), sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (acc, x, xlabel), front in zip(axes[0], panels, fronts):
        for r in d.itertuples():
            ax.scatter(getattr(r, x), getattr(r, acc), marker=FMARK[r.family], s=95, color=color(r), zorder=3,
                       **(dict(edgecolors="k", lw=1.3) if r.pretrained else dict(edgecolors="white", lw=0.5)))
            if r.early_best and acc == "int8":  # the mark is about the INT8 number
                early_ring(ax, getattr(r, x), r.int8)
        # the front's staircase runs on to the axes, so it reads even when the front is a few points in a corner (figure 30)
        (lo_x, hi_x_lim), lo_y = ax.get_xlim(), ax.get_ylim()[0]
        fx, fy = list(front[x]), list(front[acc])
        fx, fy = ([lo_x] + fx + [fx[-1]], [fy[0]] + fy + [lo_y]) if high_x else ([fx[0]] + fx + [hi_x_lim], [lo_y] + fy + [fy[-1]])
        ax.step(fx, fy, where="pre" if high_x else "post", color=TEXT_PRIMARY, lw=1.3, ls="--", zorder=1)
        ax.set_xlim(lo_x, hi_x_lim)
        ax.set_ylim(bottom=lo_y)
        for r in front.itertuples():
            n = num[r.Index]  # odd left, even right: neighbours on the front don't print over each other
            ax.annotate(str(n), (getattr(r, x), getattr(r, acc)), xytext=(-5, 4) if n % 2 else (5, 4),
                        ha="right" if n % 2 else "left", textcoords="offset points", fontsize=9, weight="bold", zorder=5)
        b = baseline(df)
        if b is not None:
            base_ring(ax, b[x], b[acc])
        if not high_x:
            plain_log(ax, "x")
        ax.set_xlabel(xlabel)
        if len(panels) > 1:
            ax.set_title(acc.upper(), fontsize=10)
    axes[0, 0].set_ylabel("Top-1 (%)" if len(panels) > 1 else f"Top-1 {panels[0][0].upper()} (%)")
    handles = (legend_kernels(d.kernels)
               + ([Patch(color=NEUTRAL, label="blocos mistos 3×3 / 2×2 (VGG16)")] if d.kernels.fillna("").str.startswith("kblocks").any() else [])
               + family_handles(d) + [BASE_HANDLE]  # the square apart from the ring: in this tight column they overlapped
               + ([Line2D([], [], marker="o", color=TEXT_SECONDARY, mec="k", mew=1.3, ls="", ms=8, label="pré-treino ImageNet")]
                  if d.pretrained.any() else [])
               + [Line2D([], [], color=TEXT_PRIMARY, ls="--", label="fronteira"
                         + (" (sem as de anel)" if d.early_best.any() and any(acc == "int8" for acc, *_ in panels) else ""))]
               + ([early_handle("ring", EARLY_SHORT)] if d.early_best.any() else [])
               + [Line2D([], [], ls="", label=t) for t in ["redes na fronteira:"] + [f"{n}  {short(d.loc[i])}" for i, n in num.items()]])
    # one column beside the last panel, from its top (the title above is cropped in the article), the numbered front names
    # last (2026-11-11: a legend under the plot took half the figure); constrained layout makes room for it
    axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9,
                       labelspacing=0.3)  # 0.5: figure 13's 29 rows outgrew the axes and squeezed them
    fig.suptitle(f"{question}\n{note} · {EFF_NOTE}", fontsize=11)
    savefig(fig, name, figs)


def fig_grid(df, figs, note, bands):
    d = grid_cells(df)
    cols = [("gap", False), ("gap", True), ("fc", False), ("fc", True)]
    get = lambda k, h, bn, m: d[(d.kernels == k) & (d["head"] == h) & (d.bn.astype(bool) == bn)][m].mean()  # noqa: E731
    fp32 = np.array([[get(k, h, bn, "fp32") for h, bn in cols] for k in K4])
    int8 = np.array([[get(k, h, bn, "int8") for h, bn in cols] for k in K4])
    early = np.array([[get(k, h, bn, "early_best") for h, bn in cols] for k in K4]) > 0  # NaN (no run) -> False
    star = early | early[0]  # a Δ against an early-best reference is marked too
    dfp, d8 = fp32 - fp32[0], int8 - int8[0]
    # each column against its own regime's floor (no BN / BN); NaN while a floor's replicates run -> nothing greyed
    braw = np.array([band_for(bands, "alexnet", bn)["fp32"] for _, bn in cols])
    bcol = np.nan_to_num(braw)
    btxt = lambda b: f"±{b:.1f} p.p." if np.isfinite(b) else "pendente"  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.4), layout="constrained")  # printed at \textwidth: drawn near that size
    lim = np.nanmax(np.abs(dfp[1:])) if np.isfinite(dfp[1:]).any() else 1
    shown = np.where(np.abs(dfp) < bcol, np.nan, dfp)  # inside the seed band: no colour, it is not a difference
    shown[0] = np.nan  # the reference row: no colour in every column (it was white where a floor was still pending)
    seq, div = (LinearSegmentedColormap.from_list(n, c) for n, c in [("acc", ["#c6efd3", GREEN]), ("delta", [RED, "white", BLUE])])
    norms = [Normalize(np.nanmin(fp32), np.nanmax(fp32)) if np.isfinite(fp32).any() else Normalize(), Normalize(-lim / 2, lim / 2)]  # colour saturates at half the largest gap: the text has the numbers
    for ax, m, cmap, norm in [(axes[0], fp32, seq, norms[0]), (axes[1], shown, div, norms[1])]:
        ax.imshow(np.ma.masked_invalid(m), cmap=cmap, norm=norm, aspect="auto")
        ax.set_facecolor("#f0f0f0")
        # white text where the cell itself is dark (its luminance), not past a fixed share of the scale
        on_dark = np.vectorize(lambda v: np.isfinite(v) and np.dot(cmap(norm(v))[:3], [0.2126, 0.7152, 0.0722]) < 0.5)(m)
        for i in range(len(K4)):
            for j in range(len(cols)):
                if np.isnan(fp32[i, j]):
                    txt, c = "pendente", NEUTRAL
                elif ax is axes[0]:
                    txt, c = f"FP32 {fp32[i, j]:.1f}\nINT8 {int8[i, j]:.1f}" + ("*" if early[i, j] else ""), "k"
                elif i == 0:
                    txt, c = "referência", TEXT_SECONDARY
                elif np.isnan(dfp[i, j]):
                    txt, c = "sem referência", NEUTRAL
                else:
                    small = abs(dfp[i, j]) < bcol[j]
                    txt = (f"FP32 {dfp[i, j]:+.1f}"  # grey text = inside the seed noise (the title says so)
                           + (f"\nINT8 {d8[i, j]:+.1f}" + ("*" if star[i, j] else "") if np.isfinite(d8[i, j]) else ""))
                    c = NEUTRAL if small else "k"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9, color="white" if c == "k" and on_dark[i, j] else c)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{'GAP' if h == 'gap' else 'FC +\nDropout'}\n{'com BN' if bn else 'sem BN'}" for h, bn in cols], fontsize=9)
        approx = {k for k in K4 if d[d.kernels == k].approx.any()}
        ax.set_yticks(range(len(K4)))
        ax.set_yticklabels([KLABEL[k] + "†" * (k in approx) for k in K4])
        ax.grid(False)
    axes[0].set_title("Top-1 (%) de cada célula", fontsize=10)
    axes[1].set_title(f"Diferença para o 11-5-3-3-3 da coluna (p.p.)\nazul = melhor, vermelho = pior; texto cinza = FP32\n"
                      f"dentro do ruído ({btxt(braw[1])} com BN, {btxt(braw[0])} sem BN)", fontsize=9)
    b = baseline(df)
    fig.suptitle("Fatorial principal: kernel × classificador × BatchNorm no AlexNet de layout 64px (mapa final 8×8)\n" + note
                 + (" · * = " + EARLY_LABEL if early.any() else "")
                 + (f"\nreferência: AlexNet sem adaptar (mapa 1×1) FP32 {b.fp32:.1f} · INT8 {b.int8:.1f}"
                    + (f"; com entrada ampliada a 224 px (mapa 6×6) FP32 {h['fp32']:.1f} · INT8 {h['int8']:.1f}" if (h := healthy_run()) else "")
                    if b is not None else ""), fontsize=11)
    savefig(fig, "14_main_factorial_grid.png", figs)


def fig_geometry(df, figs, note, pending=True):
    """FC + Dropout only: GAP was trained at the two layouts alone (figures 01/02 have it). pending: name the design's
    cells of this figure that have not run yet (off for --archive, whose cells are not the design's)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    xs = list(GEOMS)
    b = baseline(df)
    ringed = False
    for ax, m in zip(axes, ["fp32", "int8"]):
        for k in K4:
            runs = [grid_cells(df, geom=g).query("kernels == @k and head == 'fc' and ~bn") for g in xs]
            pts = [(i, r[m].mean()) for i, r in enumerate(runs) if np.isfinite(r[m].mean())]
            if not pts:
                continue
            # ponytail: no value labels -- the left column clusters them; the numbers are in figure 14 and the tables
            ax.plot(*zip(*pts), marker="s", color=KCOLOR[k], lw=2.2, ms=7)
            for i, v in pts:
                if m == "int8" and runs[i].early_best.any():
                    early_ring(ax, i, v)
                    ringed = True
        reference_lines(ax, df, stage=m, text="right" if m == "int8" else None)  # inside, the labels sat on the kernels' lines
        if b is not None and np.isfinite(b[m]):
            base_ring(ax, xs.index((4, 3, 3)), b[m])  # the baseline is this figure's 11-5-3-3-3 at the original layout
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([GEOMS[g] for g in xs], fontsize=9)
        ax.set_title({"fp32": "FP32", "int8": "INT8"}[m], fontsize=10)
    axes[0].set_ylabel("Top-1 (%)")
    missing = {}
    if pending:
        from scripts.phase11.factor_effects import design_cells  # imported here: factor_effects imports this module
        c = design_cells()
        c = c[(c.family == "alexnet") & (c["head"] == "fc") & c.dropout & ~c.bn & ~c.pretrained & c.kernels.isin(K4) & (c.input_size == 64)]
        for r in c[~c.cell.isin(seed42(df).key)].itertuples():
            missing.setdefault(GEOMS[(r.stride, r.pool_kernel, r.pool_count)].replace("\n", " "), []).append(KLABEL[r.kernels])
    handles = legend_kernels(K4) + ([BASE_HANDLE] if b is not None else []) + ([early_handle("ring")] if ringed else [])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=9)
    fig.suptitle("O custo do kernel depende da geometria? Mesmas redes (AlexNet sem BN, classificador FC + Dropout), só muda como a rede reduz o mapa\n"
                 "da esquerda (layout 64px) para a direita (layout do AlexNet original); linhas não paralelas = interação kernel × geometria\n"
                 + note + "".join(f"\nainda na fila: {' e '.join(ks)} em {g}" for g, ks in missing.items()), fontsize=11)
    fig.tight_layout()
    savefig(fig, "15_kernel_by_geometry.png", figs)


def worst_input_ratio(r):
    """max / p99.9 of each Conv/Linear input after the first (the image's range is fixed): how far a rare peak stretches
    the per-tensor INT8 scale past the bulk of the values. The worst layer, from the run's *_layer_stats.json."""
    p = r.results / f"{r.key}_layer_stats.json"
    if not p.exists():
        return np.nan
    acts = [v["activation_in"] for v in list(json.loads(p.read_text()).values())[1:]]
    return max((a["max"] / a["p999"] for a in acts if a.get("p999")), default=np.nan)


def winograd_share(r):
    """% of a run's effective MACs (macs_eff_m, figure 13's x) in convs a Winograd F(m, r) engine runs, from its
    *_layer_stats.json: stride 1, dilation 1, groups 1, a 2x2 or 3x3 kernel -- the small kernels the study is about.
    ponytail: layer geometry only; Winograd-FPGA's eligibility_wino.audit_net also tiles the map, not modelled here."""
    p = r.results / f"{r.key}_layer_stats.json"
    if not p.exists():
        return np.nan
    ok = sum(v["macs"] for v in json.loads(p.read_text()).values()
             if v["type"] == "Conv2d" and v["stride"] == [1, 1] and v["dilation"] == [1, 1] and v["groups"] == 1
             and v["kernel_size"] in ([2, 2], [3, 3]))
    return 100 * ok / (r.macs_eff_m * 1e6)


def kernel_groups(d):
    """[(label, colour, runs)] of figures 16/20 in KGROUPS order, only the groups that have a run."""
    own = d.family != "família"
    groups = [(label, c, d[own & d.kernels.isin(ks)] if ks else d[~own]) for label, ks, c in KGROUPS]
    assert sum(len(g) for *_, g in groups) == len(d), "a kernel in no KGROUPS group: its runs would vanish from 16/20"
    return [(label, c, g) for label, c, g in groups if len(g)]


def group_ticks(ax, groups):
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for label, *_ in groups], fontsize=9)


def run_point(ax, x, y, r, c):
    """One run as figures 16/20 draw it: its group's colour, its family's marker, rings for early best and baseline."""
    ax.scatter(x, y, marker=FMARK[r.family], s=60, zorder=3, color=c, edgecolors="white", lw=0.5)
    if r.early_best:
        early_ring(ax, x, y)
    if r.key == BASE_KEY:
        base_ring(ax, x, y)


def run_handles(d):
    """The legend of run_point's encoding, for the runs in d: the families' markers and the two rings (the colour is the x group)."""
    return family_handles(d) + ([BASE_HANDLE] if (d.key == BASE_KEY).any() else []) + ([early_handle("ring", EARLY_SHORT)] if d.early_best.any() else [])


def fig_quant(df, figs, note):
    d = seed42(df).dropna(subset=["fp32", "int8"]).copy()
    d["dq"] = d.int8 - d.fp32
    d["ratio"] = [worst_input_ratio(r) for r in d.itertuples()]
    groups = kernel_groups(d)
    fig, ax = plt.subplots(figsize=(8.9, 4.0), layout="constrained")  # printed at \textwidth
    rng = np.random.default_rng(0)
    for i, (_, c, g) in enumerate(groups):
        for r in g.itertuples():
            run_point(ax, i + rng.uniform(-0.25, 0.25), r.dq, r, c)
    group_ticks(ax, groups)
    # printed, not drawn (2026-10-24: off the title, a null result the figure does not need). Without the early-best runs:
    # their INT8 - FP32 is QAT's extra training (analyze_geometry.EARLY_FRAC), not quantization
    q = d[~d.early_best & d.ratio.notna()]
    rho = q[["ratio", "dq"]].corr(method="spearman").iloc[0, 1]
    print(f"16: Spearman rho(worst layer-input max / p99.9, INT8 - FP32) = {rho:+.2f}, n = {len(q)} (early-best runs left out)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("INT8 − FP32 (p.p.)\nnegativo = perde no INT8")
    ax.legend(handles=run_handles(d), loc="upper center", ncol=3, fontsize=9)  # the top band over the middle groups is empty
    fig.suptitle("Robustez à quantização: quanto cada rede perde do FP32 ao INT8 real, por tipo de kernel\n"
                 "cada ponto = uma rede · " + note, fontsize=11)
    savefig(fig, "16_quantization_robustness.png", figs)


def flips(r):
    """(% of the test images right in FP32 and wrong in INT8, % wrong -> right) of one run, from its test logits."""
    from scripts.phase11.factor_effects import _test_hits  # imported here: factor_effects imports this module
    a, b = (_test_hits(r.results, r.key, s) for s in ("fp32", "int8"))
    return (100 * np.mean(a & ~b), 100 * np.mean(~a & b)) if a is not None and b is not None else (np.nan, np.nan)


def fig_flips(df, figs, note):
    """Hooker et al. (2019): a compressed net can match its FP32 accuracy while changing its answer on many images. Left:
    the % of test images whose top-1 changed sides (right <-> wrong) under INT8, per kernel; right: the two directions,
    the diagonal = no net change (INT8 - FP32 = 0)."""
    d = seed42(df).copy()
    d[["r2w", "w2r"]] = [flips(r) for r in d.itertuples()] if len(d) else np.empty((0, 2))
    d = d.dropna(subset=["r2w"])
    groups = kernel_groups(d)
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.4), gridspec_kw={"width_ratios": [1.7, 1]}, layout="constrained")  # \textwidth
    rng = np.random.default_rng(0)
    for i, (_, c, g) in enumerate(groups):
        for r in g.itertuples():
            run_point(axes[0], i + rng.uniform(-0.25, 0.25), r.r2w + r.w2r, r, c)
            run_point(axes[1], r.r2w, r.w2r, r, c)
    group_ticks(axes[0], groups)
    axes[0].margins(y=0.1)  # the ringed top points stay inside the frame
    axes[0].set_ylabel("% das imagens de teste", fontsize=9)
    axes[0].set_title("Imagens trocadas (certo ↔ errado), por kernel", fontsize=9)
    if len(d):
        lim = 1.05 * max(d.r2w.max(), d.w2r.max())
        axes[1].plot([0, lim], [0, lim], ls="--", color=TEXT_PRIMARY, lw=1, zorder=1)
        axes[1].set(xlim=(0, lim), ylim=(0, lim))
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "pendente", transform=ax.transAxes, ha="center", color=NEUTRAL, fontsize=12)
    axes[1].set_xlabel("certo → errado (%)", fontsize=9)
    axes[1].set_ylabel("errado → certo (%)", fontsize=9)
    axes[1].set_title("As duas direções, FP32 → INT8\n(acima da diagonal, o INT8 ganha)", fontsize=9)
    h = run_handles(d)
    fig.legend(handles=h, loc="outside lower center", ncol=len(h), fontsize=9)
    fig.suptitle("A mesma acurácia não quer dizer as mesmas respostas: quantas imagens de teste mudam de certo para errado (e vice-versa)\n"
                 "do FP32 para o INT8 real (Hooker et al. 2019)\n" + note, fontsize=11)
    savefig(fig, "20_int8_prediction_flips.png", figs)


def fig_latency(df, figs, note):
    """One machine only (GPU + CPU: batch-1 latency on a GPU is launch-bound, so the host CPU moves all three panels):
    latency is compared within a machine (CLAUDE.md), so the runs measured elsewhere wait for the one-machine
    re-measurement. The dashed line is the AlexNet original's ms per MAC: above it = slower per MAC than the baseline."""
    d = seed42(df)
    ref = d.machine.mode().iloc[0] if len(d) else None
    out = d[d.machine != ref]
    if len(out):
        print("17: " + str(ref) + "; left out: " + "; ".join(f"{m} ({n})" for m, n in out.machine.value_counts().items()))
    d = d[d.machine == ref]
    gpu = next(iter(d.gpu.dropna()), "?")
    b = baseline(df)
    b = b if b is not None and b.machine == ref else None
    # drawn near its printed size, \textwidth (2026-11-11: it was 17 in wide, ~0.42 of it in print)
    fig, axes = plt.subplots(1, 3, figsize=(8.9, 4.6), layout="constrained")
    axes[2].sharey(axes[1])  # FP32 and INT8 on the same CPU, one scale
    # 2026-10-26: INT8 batch 1 is slower than FP32 batch 1 here, while the same INT8 nets take < 1 ms per image batched --
    # unexplained yet; the article's caption says so (the panel title said it before)
    for ax, m, title in [(axes[0], "lat_gpu", f"FP32 na GPU ({gpu.removeprefix('NVIDIA GeForce ')})"), (axes[1], "lat_cpu", "FP32 na CPU"),
                         (axes[2], "lat_int8", "INT8 na CPU")]:
        for r in d.dropna(subset=[m]).itertuples():
            ax.scatter(r.macs_eff_m, getattr(r, m), marker=FMARK[r.family], s=30, zorder=3, color=color(r), edgecolors="white", lw=0.4)
        plain_log(ax, "x", "y")
        if b is not None and pd.notna(b[m]):
            base_ring(ax, b.macs_eff_m, b[m])
        ax.set_title(title + ", batch 1", fontsize=9)
    for ax, m in zip(axes, ["lat_gpu", "lat_cpu", "lat_int8"]):  # after every point: the shared CPU scale must not grow to fit the line
        if b is not None and pd.notna(b[m]):
            ax.autoscale(False)
            x = np.array(ax.get_xlim())
            ax.plot(x, b[m] * x / b.macs_eff_m, ls="--", color=TEXT_PRIMARY, lw=1.2, zorder=2)
    axes[0].set_ylabel("Latência por imagem (ms, log)")
    axes[1].set_xlabel("MACs por imagem (milhões, escala log)")
    handles = (legend_kernels(d.kernels) + family_handles(d)
               + ([BASE_HANDLE, Line2D([], [], ls="--", color=TEXT_PRIMARY, lw=1.2, label="ms por MAC da AlexNet sem adaptar")]
                  if b is not None else []))
    # 2026-11-17: with all 82 nets the merged kernel labels widen the 3 columns past 8.9 in; tighter spacing keeps 9 pt text
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9, columnspacing=1.0, handlelength=1.5)
    fig.suptitle("A latência acompanha os MACs? Cada ponto é uma rede; acima da linha tracejada = mais lenta por MAC que o AlexNet "
                 "original, abaixo = mais rápida\n" + note + f" · {len(d)} redes medidas em {ref}"
                 + (f"\n{len(out)} redes medidas em outras máquinas ficam de fora: latência só se compara na mesma máquina"
                    if len(out) else ""), fontsize=11)
    savefig(fig, "17_latency_vs_macs.png", figs)


def curve(r, stage="fp32"):
    """(epoch, train top-1, val top-1) of one stage (fp32 or qat), from the log Trainer writes next to the run's results/."""
    p = r.results.parent / "logs" / f"{'qat_' * (stage == 'qat')}{r.key}.log"
    if not p.exists():
        return None
    ep = {int(m[1]): (float(m[3]), float(m[5])) for m in LOG_EPOCH.finditer(p.read_text(errors="ignore"))}  # resumed: last wins
    return (sorted(ep), [ep[e][0] for e in sorted(ep)], [ep[e][1] for e in sorted(ep)]) if ep else None


CURVE_PANELS = [("gap", False), ("gap", True), ("fc", False), ("fc", True)]


def fig_curves(df, figs, note, panels=None, kernels=K4, name="18_training_curves.png",
               what="do fatorial principal (layout 64px)", base=True):
    """FP32 train / val curves per kernel, one panel per [(title, runs)]: by default figure 18's four main-factorial
    columns; figure 29 passes the ResNet-18 block (base=False: its own reference, the 7-3, is one of its lines)."""
    if panels is None:
        d = grid_cells(df)
        # grid_cells' FC level is the reference nets' head, FC + Dropout (as figure 19 says)
        panels = [(f"AlexNet 64 px · {'GAP' if head == 'gap' else 'FC + Dropout'} · {'com BN' if bn else 'sem BN'}",  # the net, in the figure
                   d[(d["head"] == head) & (d.bn.astype(bool) == bn)]) for head, bn in CURVE_PANELS]
    b = baseline(df) if base else None
    cb = curve(b) if b is not None else None  # the baseline's validation curve, in black in every panel
    ncols = min(2, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.45 * ncols, 2.3 * nrows) if ncols > 1 else (11, 5.5),  # 18: \textwidth, a page shared with 19
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    shown = set()
    for ax, (title, runs) in zip(axes.flat, panels):
        drawn = False
        for k in kernels:
            for r in runs[runs.kernels == k].itertuples():
                c = curve(r)
                if c is None:
                    continue
                drawn = True
                shown.add(k)
                ax.plot(c[0], c[2], color=KCOLOR[k], lw=1.6)
                ax.plot(c[0], c[1], color=KCOLOR[k], lw=0.8, ls="--", alpha=0.6)
                if pd.notna(r.best_ep):  # the epoch whose checkpoint is the FP32 net (log epochs are 1-based)
                    ax.scatter(r.best_ep + 1, r.fp32_val, marker="D", s=45, color=KCOLOR[k], edgecolors="k", lw=0.8, zorder=5)
        if cb is not None:
            ax.plot(cb[0], cb[2], color="k", lw=1.2)
            if pd.notna(b.best_ep):
                ax.scatter(b.best_ep + 1, b.fp32_val, marker="D", s=45, color="k", edgecolors="white", lw=0.8, zorder=5)
        if not drawn:
            ax.text(0.5, 0.5, "pendente", transform=ax.transAxes, ha="center", color=NEUTRAL, fontsize=12)
        ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Época (FP32)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-1 (%)")
    # one legend for the four panels (it was repeated in each). The baseline is one more colour, a patch like the kernels
    # (2026-10-26: a black line among the patches, "(mapa 1×1) (validação)", read as a different kind of entry); the
    # line styles below hold for it too, but only its validation curve is drawn
    fig.legend(handles=legend_kernels(shown)
               + ([Patch(color="k", label=f"{BASE_LABEL}: a referência, a mesma em todos os painéis (só a validação)")]
                  if cb is not None else [])
               + [Line2D([], [], color=TEXT_SECONDARY, lw=1.6, label="validação (10% do treino separados)"),
                  # Trainer's train_acc: the running mean over the epoch, in train mode, on the augmented batches
                  Line2D([], [], color=TEXT_SECONDARY, lw=0.8, ls="--", label="treino: média da época, com aumento de dados"
                         + (" (e Dropout ligado no classificador FC)" if any((runs["head"] == "fc").any() for _, runs in panels) else "")),
                  Line2D([], [], marker="D", color=TEXT_SECONDARY, ls="", ms=7, label="época escolhida: a melhor na validação, de onde o QAT parte")],
               loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle(f"Curvas de treino {what}: convergiu? quanto o treino se afasta da validação?\n" + note, fontsize=11)
    savefig(fig, name, figs)


def fig_resnet_curves(df, figs, note):
    """Figure 29: figure 18 for the ResNet-18 block (phase_11_resnet_kernel_stem: GAP + BN, from scratch, every stem /
    block kernel in one panel); the kernels still queued are named in the title."""
    from scripts.phase11.factor_effects import design_cells  # imported here: factor_effects imports this module
    runs = seed42(df)
    runs = runs[(runs.family == "resnet18") & ~runs.pretrained.astype(bool)]
    c = design_cells()
    queued = [KLABEL[k] for k in RESNET_K if k in set(c[(c.family == "resnet18") & ~c.pretrained].kernels) and k not in set(runs.kernels)]
    fig_curves(df, figs, note + (f"\nainda sem resultado final: {' · '.join(queued)}" if queued else ""),
               panels=[("ResNet-18 · GAP + BN · do zero", runs)], kernels=RESNET_K, name="29_resnet_training_curves.png",
               what="da ResNet-18 por kernel da conv1 / dos blocos", base=False)


def fig_qat_curves(df, figs, note):
    """The QAT stage of figure 18's nets: val top-1 with fake-quant per epoch, the FP32 best it starts from (dotted) and
    the real INT8 (diamond) at the QAT epoch it is converted from -- QAT keeps its best val epoch, not its last -- all
    three on the validation split. No train curve: at ~20 pp above
    val it would flatten the 0.1-3 pp the QAT moves; each panel zooms on its own nets (no sharey)."""
    d = grid_cells(df)
    fig, axes = plt.subplots(2, 2, figsize=(8.9, 4.7), sharex=True, layout="constrained")  # \textwidth, a page shared with 18
    ringed = False
    for ax, (head, bn) in zip(axes.flat, CURVE_PANELS):
        drawn = False
        for k in K4:
            for r in d[(d.kernels == k) & (d["head"] == head) & (d.bn.astype(bool) == bn)].itertuples():
                c = curve(r, "qat")
                if c is None:
                    continue
                drawn, x8 = True, r.qat_best_ep + 1 if pd.notna(r.qat_best_ep) else c[0][-1]  # log epochs are 1-based
                ax.plot(c[0], c[2], color=KCOLOR[k], lw=1.6, label=KLABEL[k] + "†" * r.approx)
                ax.axhline(r.fp32_val, color=KCOLOR[k], ls=":", lw=1.2)
                ax.scatter(x8, r.int8_raw, marker="D", s=45, color=KCOLOR[k], edgecolors="k", lw=0.8, zorder=5)
                if r.early_best:
                    early_ring(ax, x8, r.int8_raw)
                    ringed = True
        if not drawn:
            ax.text(0.5, 0.5, "pendente", transform=ax.transAxes, ha="center", color=NEUTRAL, fontsize=12)
        ax.set_title(f"{'GAP' if head == 'gap' else 'FC + Dropout'} · {'com BN' if bn else 'sem BN'}", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Época do QAT")
    for ax in axes[:, 0]:
        ax.set_ylabel("Top-1 (%)")  # validation split: the title and caption say so
    fig.legend(handles=legend_kernels(K4) + [Line2D([], [], color=TEXT_SECONDARY, lw=1.6, label="validação durante o QAT (simulando o INT8)"),
                        Line2D([], [], color=TEXT_SECONDARY, ls=":", lw=1.2, label="melhor época FP32, de onde o QAT parte"),
                        Line2D([], [], marker="D", color=TEXT_SECONDARY, ls="", ms=7, label="INT8 real, convertido da melhor época do QAT (desenhado nela)")]
               + ([early_handle("ring")] if ringed else []), loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("O que o QAT faz com cada rede do fatorial principal (layout 64px): parte do melhor FP32, treina 50 épocas\n"
                 "simulando o INT8; a melhor época vira o INT8 real (losango); acima do pontilhado = o QAT ganhou acurácia\n" + note,
                 fontsize=11)
    savefig(fig, "19_qat_curves.png", figs)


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


VGG_CONVS = (2, 2, 3, 3, 3)  # convs per VGG16 block


def fig_kblocks(df, figs, note, bands):
    """VGG16 + BN + GAP with one kernel per block (phase_11_vgg_kernel_blocks), seed 42, between the all-3x3 and all-2x2 nets
    and the conv-by-conv alternation. df = frame(everything=True): the blocks are outside core(). A dot plot, not bars: the
    patterns sit within ~0.7 pp of 3x3, which a 0-based bar axis would hide."""
    allseeds = df[(df.family == "vgg16") & (df["head"] == "gap") & df.bn.astype(bool) & ~df.pretrained.astype(bool)]
    g = seed42(allseeds)  # the dots of the replicated patterns (seeds 43 / 44) go beside these
    twos = lambda k: sum(n for n, c in zip(VGG_CONVS, k.removeprefix("kblocks").split("-")) if c == "2")  # noqa: E731
    blocks = sorted((k for k in g.kernels.unique() if k.startswith("kblocks")), key=lambda k: (twos(k), k))
    rows = [g[g.kernels == k].iloc[0] for k in ["k3x3", *blocks, "kalt3-2", "k2x2"] if (g.kernels == k).any()]
    if not rows:
        print("24: no VGG16 GAP + BN run yet")
        return
    ref = {r.kernels: r for r in rows}
    tick = {"k3x3": "3×3\n0/13", "k2x2": "2×2\n13/13", "kalt3-2": "alt.\n6/13"}
    fig, ax = plt.subplots(figsize=(8.9, 4.2), layout="constrained")  # printed at \textwidth
    band, src = band_for(bands, "vgg16", True), REGIME_LABEL[("vgg16", True)]
    if pd.isna(band["fp32"]):  # the VGG16 seeds are still running: AlexNet + BN's floor stands in, named as such
        band, src = bands.get(REFERENCE_REGIME, band), f"{REGIME_LABEL[REFERENCE_REGIME]}, até as seeds da VGG16"
    if "k3x3" in ref and pd.notna(band["fp32"]):
        ax.axhspan(ref["k3x3"].fp32 - band["fp32"], ref["k3x3"].fp32 + band["fp32"], color=GRID, alpha=0.6, zorder=0)
    for k in ("k3x3", "k2x2"):
        if k in ref:
            ax.axhline(ref[k].fp32, color=KCOLOR[k], ls="--", lw=1.2, zorder=1)
    ringed = seeded = False
    for i, r in enumerate(rows):
        c = KCOLOR.get(r.kernels, NEUTRAL)
        ax.scatter(i, r.fp32, s=75, color=c, zorder=3)
        ax.scatter(i, r.int8, s=75, marker="D", facecolors="white", edgecolors=c, lw=1.7, zorder=3)
        if r.early_best:
            early_ring(ax, i, r.int8)
            ringed = True
        runs = allseeds[allseeds.kernels == r.kernels]
        if len(runs) > 1:  # replicated: every seed is a small dot (FP32 filled, INT8 hollow), as in figures 01-03
            seeded = True
            ax.scatter([i + 0.12] * len(runs), runs.fp32, color="k", s=12, zorder=5)
            ax.scatter([i + 0.12] * len(runs), runs.int8, marker="D", facecolors="white", edgecolors="k", s=12, lw=0.8, zorder=5)
        ax.text(i, max(r.fp32, r.int8, *runs.fp32, *runs.int8) + 0.12, f"{r.fp32:.1f}\n{r.int8:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([tick.get(r.kernels, f"{r.kernels.removeprefix('kblocks')}\n{twos(r.kernels)}/13") for r in rows], fontsize=9)
    ax.set_xlabel("kernel de cada bloco (alt. = alternado conv a conv) · convoluções 2×2 de 13", fontsize=9)
    ax.set_ylabel("Top-1 (%)")
    ax.margins(x=0.08, y=0.12)
    from scripts.phase11.factor_effects import design_cells  # imported here: factor_effects imports this module
    c = design_cells()
    pending = [k.removeprefix("kblocks") for k in sorted(set(c[c.family == "vgg16"].kernels.dropna()))
               if k.startswith("kblocks") and k not in blocks]
    handles = [Line2D([], [], marker="o", color=TEXT_SECONDARY, ls="", ms=8, label="FP32"),
               Line2D([], [], marker="D", mfc="white", mec=TEXT_SECONDARY, ls="", ms=8, label="INT8"),
               Line2D([], [], color=KCOLOR["k3x3"], ls="--", label="3×3 em todos os blocos"),
               Line2D([], [], color=KCOLOR["k2x2"], ls="--", label="2×2 em todos os blocos")]
    if pd.notna(band["fp32"]):
        handles.append(Patch(color=GRID, alpha=0.6, label=f"ruído entre seeds em torno do 3×3 (±{band['fp32']:.1f} p.p. FP32, {src})"))
    if seeded:
        handles.append(Line2D([], [], marker="o", color="k", ls="", ms=4, label="uma seed (42/43/44), onde replicado"))
    fig.legend(handles=handles + ([early_handle("ring")] if ringed else []), loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("Em que bloco da VGG16 o kernel 2×2 custa? Kernel misto por bloco (VGG16 + BN + GAP, blocos de 2, 2, 3, 3, 3 convs)\n"
                 + note + (f"\nainda na fila: {', '.join(pending)}" if pending else ""), fontsize=11)
    savefig(fig, "24_vgg_kernel_blocks.png", figs)


def fig_controls(df, figs, note):
    """Figure 26 -- phase_11_kernel_controls, AlexNet GAP + BN at the 64px layout (the main factorial's best-trained column).
    (a) capacity: is 2x2's loss its kernel or its 4/9 of the MACs? Width-matched pairs side by side (2x2 against the 3x3 net
    narrowed to its MACs; 3x3 against the 2x2 net widened to its). (b) dose-response: 2x2 -> 3x3 -> 5x5, with 11-5-3-3-3.
    Both panels: every seed a point (FP32 filled, INT8 hollow), a tick at the FP32 seed mean, one zoomed y -- (a) were bars
    from 0 until 2026-10-24, which hid the ~1 pp it asks about; black lines join FP32 means: each equal-MACs pair in (a)
    (2026-10-28), the 2 -> 3 -> 5 series in (b)."""
    sel = df[(df.family == "alexnet") & (df.stride == 2) & (df.pooling == "2pool2x2") & (df["head"] == "gap") & df.bn
             & ~df.pretrained & (df.input_size == 64)]
    runs = lambda k, w=1.0: sel[(sel.kernels == k) & np.isclose(sel.width, w)]  # noqa: E731
    if runs("k3x3").empty or runs("k2x2").empty:
        print("26: the 3x3 / 2x2 reference runs are missing")
        return
    colors = {**KCOLOR, "k5x5": shade(AMBER, 0.45)}
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(8.9, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]},
                                   layout="constrained")  # printed at \textwidth
    ringed = False

    def ticks(ax, items):  # [(x, label, runs)]: MACs under a trained net, "pendente" under one still queued
        ax.set_xticks([x for x, *_ in items])
        ax.set_xticklabels([f"{lb}\n{r.macs_eff_m.iloc[0]:.0f}M MACs" if len(r) else f"{lb}\npendente" for _, lb, r in items], fontsize=9)

    # (a) capacity: (kernel, width) in two matched-MACs groups
    items = [(x, label, runs(k, w), k) for x, (k, w, label) in zip([0, 1, 2.6, 3.6], [("k2x2", 1.0, "2×2"), ("k3x3", 2 / 3, "3×3\ncanais ×0,67"),
                                                                     ("k3x3", 1.0, "3×3"), ("k2x2", 1.5, "2×2\ncanais ×1,5")])]
    for x, _, r, k in items:
        if len(r):
            ringed |= seed_dots(axa, x, r, colors[k])
    for (x0, _, r0, _), (x1, _, r1, _) in (items[:2], items[2:]):  # a flat line = same MACs, same accuracy
        if len(r0) and len(r1):
            axa.plot([x0, x1], [r0.fp32.mean(), r1.fp32.mean()], color="k", lw=1.2, zorder=1)
    ticks(axa, [i[:3] for i in items])
    axa.set_ylabel("Top-1 (%)")
    axa.set_title("(a) mesmo custo: o kernel ou a capacidade?", fontsize=9)
    axa.set_xlim(-0.5, 4.1)  # fixed: margins() only spans the trained nets, a pending last tick fell outside
    # (b) dose-response
    axb.set_title("(b) kernel maior em todas as convoluções", fontsize=9)
    items = [(j, lb, runs(k), k) for j, (k, lb) in enumerate([("k2x2", "2×2"), ("k3x3", "3×3"), ("k5x5", "5×5"), ("k11-5-3", "11-5-3-3-3")])]
    for j, _, r, k in items:
        if len(r):
            ringed |= seed_dots(axb, j, r, colors[k])
    means = [(j, r.fp32.mean()) for j, _, r, _ in items[:3] if len(r)]  # 11-5-3-3-3 is a different kind of net: off the line
    if len(means) > 1:
        axb.plot(*zip(*means), color="k", lw=1.2, zorder=1)
    ticks(axb, [i[:3] for i in items])
    axb.set_xlim(-0.5, 3.5)
    axb.margins(y=0.15)
    line = Line2D([], [], color="k", lw=1.2, label="liga as médias FP32: (a) mesmos MACs, (b) 2×2 → 3×3 → 5×5")
    fig.legend(handles=SEED_HANDLES + [line] + ([early_handle("ring")] if ringed else []), loc="outside lower center", ncol=2, fontsize=9,
               title="AlexNet 64 px com GAP + BN", title_fontsize=9)  # the net, in the figure: the English copy drops the suptitle
    fig.suptitle("Controles do kernel: custo de cálculo igual e kernel maior (AlexNet, layout 64px, GAP + BN)\n" + note, fontsize=11)
    savefig(fig, "26_kernel_controls.png", figs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", action="store_true", help="draw the superseded AdamW-recipe runs into the preview dir")
    archive = ap.parse_args(argv).archive
    apply_report_style()
    df = frame(archive)
    if df.empty:
        print("no Phase 11 run has a summary yet")
        return
    figs, note = (PREVIEW, PREVIEW_NOTE) if archive else (FIGS, LIVE_NOTE)
    bands = {REFERENCE_REGIME: noise_band(df, LEGACY_NOISE)} if archive else noise_bands(df)
    print(f"{len(df)} runs, noise bands (pp): {bands}")
    fig_pareto(df, figs, note, [("int8", "macs_eff_m", "MACs por imagem (milhões, escala log)")], "13_pareto_accuracy_cost.png",
               "Acurácia × custo de cálculo: as redes na fronteira tracejada são as que valem a pena")
    # every net, the 224 px and VGG kernel-block runs too: core() keeps them out of the 64 px contrasts, but a net's size
    # does not depend on its input
    fig_pareto(df if archive else frame(everything=True), figs, note,
               [("fp32", "fp32_eff_mb", "Tamanho do modelo FP32 (MB, escala log; 4 bytes por parâmetro)"),
                                ("int8", "int8_eff_mb", "Tamanho do modelo INT8 (MB, escala log; 1 byte por parâmetro)")],
               "25_accuracy_vs_size.png", "Acurácia × tamanho do modelo, FP32 e INT8: as redes na fronteira tracejada são as que valem a pena")
    fig_grid(df, figs, note, bands)
    fig_geometry(df, figs, note, pending=not archive)
    fig_quant(df, figs, note)
    fig_flips(df, figs, note)
    fig_latency(df, figs, note if archive else "seed 42 · latência por imagem, batch 1")
    curves_note = note if archive else "seed 42 · curvas nos 10% do treino separados para validação, não no conjunto de teste"
    fig_curves(df, figs, curves_note)
    if not archive:  # the ResNet block has no superseded runs
        fig_resnet_curves(df, figs, curves_note)
    fig_qat_curves(df, figs, curves_note)
    if not archive:
        every = frame(everything=True)
        fig_kblocks(every, figs, note, bands)
        fig_controls(every, figs, "cada ponto = uma seed (42/43/44) · top-1 no conjunto de teste (validação oficial do Tiny ImageNet)")
        fig_pareto(every.assign(wino_pct=[winograd_share(r) for r in every.itertuples()]), figs, note,
                   [("int8", "wino_pct", "% dos MACs em convoluções que o Winograd executa\n(stride 1, kernel 2×2 ou 3×3)")],
                   "30_winograd_eligible.png", "Acurácia × quanto da rede cabe num acelerador Winograd: à direita, mais cálculo no "
                   "Winograd; as redes na fronteira são as que valem a pena", high_x=True)


if __name__ == "__main__":
    main()

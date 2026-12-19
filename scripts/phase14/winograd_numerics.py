"""Phase 14 -- Winograd-FPGA numerics on Phase 11's recipe (docs/logs/PHASE14_LOG.md), an extra study outside Phase 11: for each
net and each packed-Winograd variant (F23 / F43 / F63), the test top-1 of its `qat_wino` arm minus the net's FP32 top-1 on the same
10k test images (Tiny ImageNet's official val split).

    runs.csv     one row per (net, variant) with a finished arm (variant f43c / f63c: the base arm with the synthesized
                 netlist's calibrated scales, hw_params f43v3 / f63c, own rows and own median): fp32, arm (test top-1, %), d = arm - fp32 (pp), the top-1
                 agreement of the arm with the FP32 net on the test set
    medians.csv  per variant: the number of nets (n) and the median / min / max of d
    k3x3stacked.csv  runs.csv's columns for Phase 13's best plain 3x3 net (phase_14_winograd_{f23,f43c,f63c}_k3x3stacked_pack,
                 2026-12-11; + a column `seed`: the _seed43 / _seed44 replicates, 2026-12-16), kept out of the medians
    cover.csv    the same for the calibrated tiles only where the engine runs them at 64 px (wino_on cover,
                 phase_14_winograd_f{43c,63c}_cover_pack, 2026-12-16), + base_arm / d_base = cover - runs.csv's f43c / f63c
                 arm; a net whose |d_base| passes bandAlex takes its cover arm in figure 09 (PHASE14_LOG rule C, ‡; 05 stays on
                 the base arms, the medians the frozen long article quotes)
    results/figures_generated/phase_14_winograd_numerics/01_winograd_numerics.png
                 d per net, one panel per variant, the median a line (the calibrated arm hollow in its base variant's
                 panel, its median dotted); a ring on a net whose FP32 best epoch came early
                 (scripts/phase11/analyze_geometry.py:EARLY_FRAC), as every Phase 11 figure marks it
    placement.csv / results/figures_generated/phase_14_winograd_numerics/02_f63_placement.png
                 where the F(6,3) convs sit (the placement arms of PLACEMENT, analytic scales, resnet18_fpga and vgg13_fpga)
                 vs the test top-1: the two nets side by side, one row per finished F(6,3) arm, its eligible convs in module
                 order (filled = F(6,3), light = F(2,3), hollow = exact FP32, ml.winograd_bridge.wino_keep) and its top-1,
                 FP32 a dashed line; the F(4,3) halves and the F(2,3) / F(4,3) arms on every conv are in the CSV only,
                 except in the slides' copy (FIG_MEDIUM=slides): SLIDE_ROWS, the three tiles in shades of BLUE, and per net a
                 column "economia" = macs_m / mults_m (the net's direct MACs and its multiplications with the arm's convs in
                 whole Winograd tiles, mults(); both columns in placement.csv). Seed replicates (`..._pack_seed<N>`, the
                 halves on both nets, PHASE14_LOG 2026-11-30) are rows of their own (column `seed`, each on its own
                 same-seed FP32); in the figure an arm's bar is the mean over its seeds, a tick per seed, and FP32 the
                 mean over the net's seeds
    04_f63_conv_error.png
                 each F(6,3) conv's own error (1 - cos_clean, the conv alone against the exact one on the same input) at
                 the start and the end of QAT (the firsthalf / lasthalf probes, f63_probe_*_s0.json), in module order with
                 its input channels; under it the convs the firsthalf and ranked arms take, with their seed-42 top-1
    su_arms.csv / 03_f63_scales.png
                 the U-shift arms (SCALES; F(6,3) on every conv, resnet18_fpga / vgg13_fpga): test top-1, d, agreement
                 and the su they dump (mean / min / max over convs and tile positions); the figure adds the 8x8 su maps
    05_accuracy_vs_time.png
                 the 16 nets: arm - FP32 (F(2,3), f43c, f63c) vs the simulated time per image on the layers all three
                 circuits run, over F(2,3)'s (throughput_64px.csv; skipped without it)
    08_f63_own_error.png / 09_accuracy_vs_time_per_net.png
                 the papers' versions of 04 and 05 (04 / 05 stay as the long article prints them): 08 drops 04's arm strip
                 (figure 02 has those arms) and marks the two halves and their medians; 09 puts one row per net, the time
                 over F(2,3)'s on the left and arm - FP32 on the right
    07_f63_collapse.png
                 why F(6,3) on every conv collapses (the epoch-0 probes, f63_probe_<net>_<mode>_s0.json): per F(6,3) conv in
                 module order, the observer's range over the clean signal's and the share of non-zero transformed inputs U
                 that keep a non-zero code after the shift, for the worst-case shifts on every conv, on every second conv, and
                 the calibrated (f63c) shifts; ResNet-18, VGG-13 and GoogLeNet (COLLAPSE_NETS / COLLAPSE_MODES)
    06_f63_qat_curves.png
                 validation top-1 per QAT epoch of every F(6,3) arm at seed 42 on resnet18_fpga / vgg13_fpga (CURVE_GROUPS)

The FP32 number is recomputed from `<net>_fp32_test_logits.npz` (copied into every arm dir, the same source for all 16 nets, the two
Phase 11 cells included); it can differ from a summary's own number by one image (31.53 vs 31.52 on the canary cell).
A net whose arm has not finished is simply absent, so `n` says how many nets a median rests on.

    python -m scripts.phase14.winograd_numerics
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ROOT / "outputs/pcad"  # holds phase_14_winograd_f{23,43,43c,63,63c}_pack/<net>/results/
DEFAULT_OUT = ROOT / "results/phase_14_winograd_numerics"
DEFAULT_FIGS = ROOT / "results/figures_generated/phase_14_winograd_numerics"
VARIANTS = ("f23", "f43", "f63")  # the analytic-scale arms (scripts/phase14/f63_collapse.py measures these)
CALIBRATED = {"f43": "f43c", "f63": "f63c"}  # base -> the arm with the netlist's calibrated scales (2026-11-11 / -16)
ARMS = ("f23", "f43", "f43c", "f63", "f63c")
TITLES = {"f23": "F(2,3)", "f43": "F(4,3)", "f63": "F(6,3)"}
# Plain names for the figure; a net missing here keeps its key
NAMES = {
    "alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn": "AlexNet 3×3, layout original",
    "alexnet_3x3_fc_fpga": "AlexNet 3×3 FC", "alexnet_stacked_fpga": "AlexNet 3×3, 2 por estágio",
    "alexnet_bottleneck_fpga": "AlexNet Bottleneck", "alexnet_fire_fpga": "AlexNet Fire",
    "alexnet_fire_bypass_fpga": "AlexNet FireBypass", "alexnet_final_fire_residual_fpga": "AlexNet FinalFireResidual",
    "alexnet_final_bottleneck_residual_fpga": "AlexNet FinalBottleneckResidual", "vgg_style_fpga": "VGG-Style",
    "vgg13_fpga": "VGG-13", "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn": "VGG16", "resnet18_fpga": "ResNet-18",
    "repvgg_a0_fpga": "RepVGG-A0", "wrn_16_4_fpga": "WRN-16-4", "wrn_28_2_fpga": "WRN-28-2", "googlenet_fpga": "GoogLeNet"}
# Figure 02: arm slug part -> (row label, wino_on, variant of the other convs: None = exact FP32), in drawing order; the
# F(6,3) placement arms (PHASE14_LOG 2026-11-24 ..), most F(6,3) convs first. The F(4,3) halves are another variant:
# placement.csv only.
LAST = "layer4,features.28,features.31"  # the last stage (resnet18_fpga layer4, vgg13_fpga's last block)
# the ranked arms (2026-12-01): the ceil(n/2) convs with the least F(6,3) error alone at epoch 0, from the probes
RANKED = "conv1.0,conv1.3,conv1.6,layer1.0.conv1,layer1.1.conv1,layer2.0.conv1.0,layer2.0.conv2,layer2.1.conv1,layer3.0.conv1.0,layer4.1.conv1,features.0,features.3,features.14,features.17,features.24"
PLACEMENT = {"f63": ("todas", "all", None), "f63_notlaststage": ("menos o último estágio", f"except:{LAST}", None),
             "f63_every2": ("1 a cada 2", "every2", None), "f63_lasthalf": ("2ª metade", "lasthalf", None),
             "f63_firsthalf": ("1ª metade", "firsthalf", None),
             "f63_firsthalf_f23rest": ("1ª metade, resto F(2,3)", "firsthalf", "f23"),
             "f63_ranked": ("menor erro próprio", f"only:{RANKED}", None),
             "f63_ranked_f23rest": ("menor erro próprio, resto F(2,3)", f"only:{RANKED}", "f23"),
             "f63_every3": ("1 a cada 3", "every3", None), "f63_laststage": ("só o último estágio", f"only:{LAST}", None),
             "f43_firsthalf": ("1ª metade", "firsthalf", None), "f43_lasthalf": ("2ª metade", "lasthalf", None),
             # the base arms of the smaller tiles on every conv: the slides' copy of figure 02 sets them beside F(6,3)
             "f23": ("todas", "all", None), "f43": ("todas", "all", None),
             # 2026-12-13: the netlist's calibrated scales, all convs (seeds 43 / 44 here) and the halves; placement.csv only
             "f63c": ("calibradas: todas", "all", None), "f63c_firsthalf": ("calibradas: 1ª metade", "firsthalf", None),
             "f63c_lasthalf": ("calibradas: 2ª metade", "lasthalf", None)}
# Figure 02's slide copy (FIG_MEDIUM=slides, 2026-12-14): the three tiles side by side, in rows of the same placements; the
# other F(6,3) arms stay in the papers' copy (a slide holds 10 rows at 9 pt)
SLIDE_ROWS = ("f23", "f43", "f43_firsthalf", "f43_lasthalf", "f63", "f63_every2", "f63_firsthalf", "f63_lasthalf",
              "f63_every3", "f63_laststage")
TILE = {"f23": 2, "f43": 4, "f43c": 4, "f63": 6, "f63c": 6}  # a variant's output tile m of F(m, 3)


def mults(layers, tiles):
    """Multiplications per image of a net (its Conv2d / Linear layer stats): a conv named in `tiles` runs F(m, r) in whole
    tiles, ceil(side / m)^2 of (m + r - 1)^2 products per channel pair (Lavin & Gray 2016; on an 8x8 map F(6,3) computes 12x12),
    every other layer one multiplication per MAC; mults(layers, {}) = the direct MACs.
    ponytail: the tile products only; transforms and an engine's cycles are not modelled (the papers' throughput figures are)."""
    import math

    from scripts.papers.macros import _side

    return sum(math.ceil(_side(l) / tiles[n]) ** 2 * (tiles[n] + l["kernel_size"][0] - 1) ** 2 * l["in_channels"] * l["out_channels"] if n in tiles
               else l["macs"] for n, l in layers.items() if l["type"] in ("Conv2d", "Linear"))
# Winograd-eligible convs in module order: the arms' Slurm .err (PHASE14_LOG 2026-11-29)
ELIGIBLE = {
    "resnet18_fpga": ["conv1.0", "conv1.3", "conv1.6"] + [f"layer1.{b}.conv{c}" for b in (0, 1) for c in (1, 2)]
    + ["layer2.0.conv1.0", "layer2.0.conv2", "layer2.1.conv1", "layer2.1.conv2", "layer3.0.conv1.0", "layer3.0.conv2",
       "layer3.1.conv1", "layer3.1.conv2", "layer4.0.conv1.0", "layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"],
    "vgg13_fpga": [f"features.{i}" for i in (0, 3, 7, 10, 14, 17, 21, 24, 28, 31)]}
# Figure 03: the U-shift (su) arms, F(6,3) on every conv (PHASE14_LOG 2026-12-01 (later) / 12-03), arm slug part -> label, in
# drawing order. In 50 QAT epochs sulearned's per-conv su never left its analytic start and sushared's shared one moved 1 bit at
# 4 of the 64 positions (tests/test_phase14_winograd.py).
SCALES = {"f63": "pior caso", "f63_sulearned": "aprendido do pior caso", "f63c": "circuito (f63c)",
          "f63_sushared": "aprendido do circuito", "f63_sucal": "calibrado por conv e posição"}
SCALE_NETS = ("resnet18_fpga", "vgg13_fpga")
# Figure 06: the F(6,3) arms of resnet18_fpga / vgg13_fpga by group (one column each)
CURVE_GROUPS = [("todas as convs, escalas", list(SCALES)),
                ("metade das convs", ["f63_firsthalf", "f63_lasthalf", "f63_ranked", "f63_firsthalf_f23rest", "f63_ranked_f23rest"]),
                ("outros arranjos", ["f63_every2", "f63_every3", "f63_laststage", "f63_notlaststage"])]
# Figure 07: the probed nets and the probe modes it draws -> (legend, colour name in ml.plotting)
COLLAPSE_NETS = ("resnet18_fpga", "vgg13_fpga", "googlenet_fpga")
COLLAPSE_MODES = {"default": ("pior caso, F(6,3) em todas as convs", "RED"),
                  "every2": ("pior caso, F(6,3) em uma conv a cada duas", "AMBER"),
                  "f63c": ("deslocamentos calibrados (f63c), F(6,3) em todas", "BLUE")}
# Figure 05: the gate64 records' net names (throughput_64px.csv) that differ from this study's
GATE64_NAMES = {"alexnet_tv_3x3": "alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn",
                "vgg16": "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn"}


def fp32_top1(logits_npz):
    """Top-1 (%) of the saved logits against the saved labels."""
    z = np.load(logits_npz)
    return 100 * float((z["logits"].argmax(1) == z["labels"]).mean())


def collect(runs, tag="", seed=""):
    """One row per finished arm: every `<net>_qat_wino_summary.json` under the arm experiments (tag: the
    phase_14_winograd_<v><tag>_pack ones, e.g. "_k3x3stacked"; seed: their "_seed43" / "_seed44" replicates)."""
    rows = []
    for v in ARMS:
        for summary in sorted((runs / f"phase_14_winograd_{v}{tag}_pack{seed}").glob("*/results/*_qat_wino_summary.json")):
            net = summary.name.removesuffix("_qat_wino_summary.json")
            s = json.loads(summary.read_text())
            fp32, arm = fp32_top1(summary.parent / f"{net}_fp32_test_logits.npz"), s["test_eval"]["top1"]
            rows.append(dict(net=net, variant=v, fp32=fp32, arm=arm, d=arm - fp32, agreement=s["agreement_fp32_qat_wino_test"]))
    return pd.DataFrame(rows, columns=["net", "variant", "fp32", "arm", "d", "agreement"])


def medians(df):
    g = df.groupby("variant").d
    return pd.DataFrame({"n": g.size(), "median_d": g.median(), "min_d": g.min(), "max_d": g.max()}).reindex(ARMS).dropna().astype({"n": int}).reset_index()


def early_best(runs, net):
    """True when the net's seed-42 FP32 run (phase_14_winograd_fp32, or the Phase 11 cell it reuses) picked its best epoch
    before EARLY_FRAC of its budget; False when that summary is not under `runs`."""
    from scripts.phase11.analyze_geometry import EARLY_FRAC

    pats = (f"phase_11/phase_11_*/{net}/results/{net}_summary.json",  # Phase 11's sit under phase_11/ (ml/runtime.py:experiment_dir)
            f"phase_14_*/{net}/results/{net}_summary.json")
    for p in sorted(q for pat in pats for q in runs.glob(pat)):
        d = json.loads(p.read_text())
        if d.get("epochs_budget") and d["config"]["experiment"]["seed"] == 42:
            return d["epochs"] + 1 < EARLY_FRAC * d["epochs_budget"]  # epochs is 0-based
    return False


def fig_numerics(df, figs):
    """d per net, one panel per variant (own x scale: F(6,3) reaches -60), nets in the order of their F(6,3) loss."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from ml.plotting import BLUE, RED, TEXT_SECONDARY, apply_report_style
    from scripts.phase11.analyze_geometry import early_handle, early_ring, savefig

    apply_report_style()
    order = df[df.variant == "f63"].sort_values("d").net.tolist()
    order += sorted(set(df.net) - set(order))
    y = {n: i for i, n in enumerate(order)}
    variants = [v for v in VARIANTS if (df.variant == v).any()]
    # printed at 0.86 \textwidth in the article: drawn near that size (2026-11-11 review)
    fig, axes = plt.subplots(1, len(variants), figsize=(7.7, 0.24 * len(order) + 1.4), sharey=True, squeeze=False, layout="constrained")
    for ax, v in zip(axes[0], variants):
        s = df[df.variant == v]
        ax.axvline(0, color=TEXT_SECONDARY, lw=0.8)
        ax.axvline(s.d.median(), color=RED, lw=1.6, ls="--")
        ax.scatter(s.d, s.net.map(y), color=BLUE, s=30, zorder=5)
        for _, r in s[s.early].iterrows():
            early_ring(ax, r.d, y[r.net], s=120)
        title = f"{TITLES[v]}\nmediana {s.d.median():+.1f} p.p."
        c = df[df.variant == CALIBRATED.get(v)]
        if len(c):
            ax.axvline(c.d.median(), color=RED, lw=1.2, ls=":")
            ax.scatter(c.d, c.net.map(y), facecolors="none", edgecolors=BLUE, s=30, zorder=5)
            title += f"\ncalibrada {c.d.median():+.1f} p.p."
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("simulação − FP32 (p.p.)", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    axes[0][0].set_yticks(range(len(order)), [NAMES.get(n, n) for n in order], fontsize=9)
    axes[0][0].invert_yaxis()
    handles = [Line2D([], [], ls="none", marker="o", color=BLUE, label="shifts de pior caso"),
               Line2D([], [], color=RED, lw=1.6, ls="--", label="mediana")]
    if df.variant.isin(CALIBRATED.values()).any():
        handles.append(Line2D([], [], ls="none", marker="o", mfc="none", mec=BLUE, label="escalas calibradas do circuito"))
        handles.append(Line2D([], [], color=RED, lw=1.2, ls=":", label="mediana calibrada"))
    if df.early.any():
        ring = early_handle("ring")
        ring.set_label("simulação inflada pelo QAT (melhor época FP32 antes de 80% do treino)")
        handles.append(ring)
    if handles:
        fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=9, ncols=min(len(handles), 3))
    savefig(fig, "01_winograd_numerics.png", Path(figs))


def collect_placement(runs):
    """One row per finished placement arm on the nets it ran on: how many convs stay Winograd (its variant, the slug's
    f43 / f63) and what the others are, test top-1 and the net's FP32."""
    from ml.winograd_bridge import wino_keep

    rows = []
    for net, names in ELIGIBLE.items():
        for arm, (_, mode, rest) in PLACEMENT.items():
            # the arm and its seed replicates (`_seed<N>`); f63's glob cannot reach f63_every2 & co., "_pack" follows f63
            for summary in sorted(runs.glob(f"phase_14_winograd_{arm}_pack*/{net}/results/{net}_qat_wino_summary.json")):
                exp = summary.parents[2].name
                keep, variant = wino_keep(names, mode), arm.split("_")[0]
                tiles = {n: TILE[variant] if j in keep else TILE[rest] for j, n in enumerate(names) if j in keep or rest}
                layers = json.loads((summary.parent / f"{net}_layer_stats.json").read_text())
                rows.append(dict(net=net, arm=arm, seed=int(exp.rsplit("_seed", 1)[1]) if "_seed" in exp else 42,
                                 variant=variant, n_wino=len(keep), n_eligible=len(names),
                                 rest=rest or "exact", top1=json.loads(summary.read_text())["test_eval"]["top1"],
                                 fp32=fp32_top1(summary.parent / f"{net}_fp32_test_logits.npz"),
                                 macs_m=mults(layers, {}) / 1e6, mults_m=mults(layers, tiles) / 1e6))
    return pd.DataFrame(rows, columns=["net", "arm", "seed", "variant", "n_wino", "n_eligible", "rest", "top1", "fp32",
                                       "macs_m", "mults_m"])


def fig_placement(df, figs):
    """The nets side by side, one row per F(6,3) arm (PLACEMENT's order: most F(6,3) convs first, a rule between counts): for
    each net the eligible convs from input to output (filled = F(6,3), light = F(2,3), hollow = exact) and the test top-1."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style
    from ml.winograd_bridge import wino_keep
    from scripts.phase11.analyze_geometry import savefig

    apply_report_style()
    # the tile's size as the shade of BLUE, so the mixed row reads as "Winograd, but the small tile"
    tile = {"f23": "#90caf9", "f43": "#42a5f5", "f63": BLUE}
    slide = os.environ.get("FIG_MEDIUM") == "slides"
    df = df[df.arm.isin(SLIDE_ROWS)] if slide else df[df.variant == "f63"]
    if df.empty:
        return
    nets = [n for n in ELIGIBLE if (df.net == n).any()]
    arms = [a for a in (SLIDE_ROWS if slide else PLACEMENT) if (df.arm == a).any()]
    row = {a: i for i, a in enumerate(arms)}
    # a rule between groups: the tile on the slide, the F(6,3) conv count in the papers
    counts = [a.split("_")[0] if slide else tuple(len(wino_keep(ELIGIBLE[n], PLACEMENT[a][1])) for n in nets) for a in arms]
    # printed at \textwidth in the article (figure*): drawn near that size; the widths are inches, one square per 0.088;
    # the slide adds a third column per net, the multiplication saving (direct MACs / the arm's multiplications)
    k = 3 if slide else 2
    widths = [w for n in nets for w in (0.088 * len(ELIGIBLE[n]), 1.5, 0.45)[:k]]
    fig, axes = plt.subplots(1, k * len(nets), figsize=(7.2, 1.05 + 0.27 * len(arms)), sharey=True, squeeze=False,
                             width_ratios=widths, layout="constrained")
    axes = axes[0]
    for i_net, net in enumerate(nets):
        ax_m, ax_b = axes[k * i_net], axes[k * i_net + 1]
        s = df[df.net == net]
        if slide:
            ax_e = axes[k * i_net + 2]
            for _, r in s.drop_duplicates("arm").iterrows():
                ax_e.text(0.5, row[r.arm], f"{r.macs_m / r.mults_m:.1f}×", ha="center", va="center", fontsize=8.5,
                          color=TEXT_SECONDARY)
            ax_e.set_xlim(0, 1)
            ax_e.set_xticks([])
            ax_e.set_xlabel("economia", fontsize=8, loc="right")  # grows left, under the bars (no xlabel there on a slide)
            ax_e.grid(False)
            for side in ("top", "right", "bottom", "left"):
                ax_e.spines[side].set_visible(False)
        n = len(ELIGIBLE[net])
        for _, r in s.drop_duplicates("arm").iterrows():
            _, mode, rest = PLACEMENT[r.arm]
            keep = wino_keep(ELIGIBLE[net], mode)
            ax_m.scatter(range(n), [row[r.arm]] * n, marker="s", s=24, linewidths=0.8, edgecolors=BLUE,
                         facecolors=[tile[r.variant] if j in keep else tile[rest] if rest else "white" for j in range(n)])
        ax_m.set_xlim(-0.8, n - 0.2)
        ax_m.set_xticks([])
        ax_m.grid(False)
        ax_m.set_title(f"{NAMES[net]} ({n} convs)", fontsize=9, loc="left")
        ax_m.set_xlabel("entrada → saída", fontsize=8)
        for side in ("top", "right", "bottom", "left"):
            ax_m.spines[side].set_visible(False)
        mean = s.groupby("arm").top1.mean()
        ys, top1 = mean.index.map(row), mean.values
        ax_b.barh(ys, top1, color=BLUE, height=0.65)
        lo = s.groupby("arm").top1.min().reindex(mean.index).values  # = the bar itself where an arm has one seed
        for i, v, m in zip(ys, top1, lo):  # inside a long bar (clear of the FP32 line and of its lowest seed tick), past a short one
            inside = v > 15
            ax_b.text(m - 1.5 if inside else v + 1.5, i, f"{v:.1f}", va="center", ha="right" if inside else "left", fontsize=8,
                      color="white" if inside else TEXT_SECONDARY)
        seeded = s[s.arm.map(s.arm.value_counts()) > 1]  # a tick per seed where an arm has replicates
        ax_b.scatter(seeded.top1, seeded.arm.map(row), marker="|", s=40, linewidths=1.2, color="#212121", zorder=3)
        fp32 = s.drop_duplicates("seed").fp32.mean()
        ax_b.axvline(fp32, color=TEXT_SECONDARY, lw=1, ls="--")
        ax_b.set_title(f"FP32 {fp32:.1f}", fontsize=8, loc="right", color=TEXT_SECONDARY)
        ax_b.set_xlim(0, 65)
        ax_b.set_xticks([0, 20, 40, 60])
        ax_b.tick_params(axis="x", labelsize=8)
        ax_b.set_xlabel("top-1 no teste (%)", fontsize=8)
        ax_b.grid(axis="x", alpha=0.3)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        for i in range(1, len(arms)):
            if counts[i] != counts[i - 1]:
                ax.axhline(i - 0.5, color=TEXT_SECONDARY, lw=0.6, alpha=0.45)
    axes[0].set_yticks(range(len(arms)), [f"{TITLES[a.split('_')[0]]}: " * slide + PLACEMENT[a][0] for a in arms], fontsize=8.5)
    axes[0].set_ylim(len(arms) - 0.5, -0.5)
    used = set(df.variant) | set(df.rest)
    handles = [Line2D([], [], ls="none", marker="s", mfc=tile[v], mec=BLUE, label=TITLES[v]) for v in ("f63", "f43", "f23") if v in used]
    handles.append(Line2D([], [], ls="none", marker="s", mfc="white", mec=BLUE, label="exata (FP32)"))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=len(handles))
    savefig(fig, "02_f63_placement.png", Path(figs))


def collect_scales(runs):
    """One row per (net, SCALES arm) with its test top-1, and each arm's dumped su (convs x 8 x 8) where it dumps one."""
    rows, su = [], {}
    for net in SCALE_NETS:
        for arm in SCALES:
            summary = runs / f"phase_14_winograd_{arm}_pack/{net}/results/{net}_qat_wino_summary.json"
            if not summary.exists():
                continue
            s = json.loads(summary.read_text())
            fp32, top1 = fp32_top1(summary.parent / f"{net}_fp32_test_logits.npz"), s["test_eval"]["top1"]
            cal = [c["su"] for c in s.get("calibration", {}).values() if "su" in c]
            if cal:
                su[net, arm] = np.array(cal, dtype=float)
            m = su.get((net, arm))
            rows.append(dict(net=net, arm=arm, top1=top1, fp32=fp32, d=top1 - fp32, agreement=s["agreement_fp32_qat_wino_test"],
                             su_mean=None if m is None else m.mean(), su_min=None if m is None else m.min(),
                             su_max=None if m is None else m.max()))
    cols = ["net", "arm", "top1", "fp32", "d", "agreement", "su_mean", "su_min", "su_max"]
    return pd.DataFrame(rows, columns=cols), su


def fig_scales(df, su, figs):
    """Left: test top-1 of every SCALES arm, per net, FP32 dashed. Right: the su per tile position (8x8): the analytic worst
    case and the f63c netlist's (from the bridge, skipped without it), and sucal's mean over the convs of each net."""
    import matplotlib.pyplot as plt

    from ml.plotting import BLUE, NEUTRAL, TEXT_SECONDARY, apply_report_style
    from scripts.phase11.analyze_geometry import savefig

    apply_report_style()
    nets = [n for n in SCALE_NETS if (df.net == n).any()]
    arms = [a for a in SCALES if (df.arm == a).any()]
    maps = []
    try:
        import torch

        from ml.winograd_bridge import import_bridge_module
        q = import_bridge_module("qat_wino")
        bt = torch.as_tensor(q.variant_consts("f63")["BT"], dtype=torch.float64)
        maps += [("pior caso", q.su_from_bt(bt, 9).numpy()), ("circuito (f63c)", q.hw_scales("f63c", "f63")[0])]
    except (ImportError, FileNotFoundError):  # no bridge here: the calibrated maps only
        pass
    maps += [(f"calibrado, {NAMES[n]}\n(média de {len(su[n, 'f63_sucal'])} convs)", su[n, "f63_sucal"].mean(0))
             for n in nets if (n, "f63_sucal") in su]
    # printed at \textwidth in the article (figure*): drawn near that size
    fig = plt.figure(figsize=(7.2, 3.5), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.2, 1])
    axes = left.subplots(len(nets), 1, sharex=True, squeeze=False)[:, 0]
    for ax, net in zip(axes, nets):
        s = df[df.net == net].set_index("arm").reindex(arms)
        y = range(len(arms))
        ax.barh(y, s.top1, color=[NEUTRAL if v < 5 else BLUE for v in s.top1], height=0.65)
        for i, v in zip(y, s.top1):  # inside a long bar (clear of the FP32 line), past a short one, as in figure 02
            inside = v > 15
            ax.text(v - 1.5 if inside else v + 1.5, i, f"{v:.1f}", va="center", ha="right" if inside else "left", fontsize=8,
                    color="white" if inside else TEXT_SECONDARY)
        fp32 = s.fp32.mean()
        ax.axvline(fp32, color=TEXT_SECONDARY, lw=1, ls="--")
        ax.set_yticks(list(y), [SCALES[a] for a in arms], fontsize=8)
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_title(f"{NAMES[net]} (FP32 {fp32:.1f})", fontsize=9, loc="left")
        ax.set_xlim(0, 65)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.3)
    axes[-1].set_xlabel("top-1 no teste (%)", fontsize=8)
    if maps:
        hm = right.subplots(2, (len(maps) + 1) // 2, squeeze=False).ravel()
        for ax, (title, m) in zip(hm, maps):
            im = ax.imshow(m, cmap="Blues", vmin=5, vmax=12)
            for (i, j), v in np.ndenumerate(m):
                ax.text(j, i, f"{v:.0f}" if v == round(v) else f"{v:.1f}", ha="center", va="center", fontsize=5,
                        color="white" if v > 9.5 else "#1a1a1a")
            ax.set_title(title, fontsize=7.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        for ax in hm[len(maps):]:
            ax.set_visible(False)
        cb = right.colorbar(im, ax=list(hm[:len(maps)]), shrink=0.7)
        cb.set_label("bits que U desce (su)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    savefig(fig, "03_f63_scales.png", Path(figs))


def fig_conv_error(probes, placement, figs):
    """Own error (1 - cos_clean) of each F(6,3) conv alone, at the start (epoch 0) and the end of QAT, from the firsthalf /
    lasthalf probes (their union covers every eligible conv, as tests/test_phase14_winograd.py reads RANKED from them);
    under it, which convs the firsthalf and ranked arms take and their seed-42 test top-1."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style
    from ml.winograd_bridge import wino_keep
    from scripts.phase11.analyze_geometry import savefig

    tags = ("firsthalf", "lasthalf", "firsthalfqat", "lasthalfqat")
    nets = [n for n in ELIGIBLE if all((probes / f"f63_probe_{n}_{t}_s0.json").exists() for t in tags)]
    if not nets:
        return

    def errors(net, qat):
        out = {}
        for half in ("firsthalf", "lasthalf"):
            p = json.loads((probes / f"f63_probe_{net}_{half}{'qat' if qat else ''}_s0.json").read_text())
            out.update({c["name"]: (1 - c["cos_clean"], c["cin"]) for c in p["new"]["f63"]["layers"]})
        return out

    apply_report_style()
    light = "#90caf9"
    picks = [("f63_firsthalf", "1ª metade", "firsthalf"), ("f63_ranked", "menor erro próprio", f"only:{RANKED}")]
    fig, axes = plt.subplots(2, len(nets), figsize=(7.2, 3.3), sharey="row", squeeze=False, layout="constrained",
                             width_ratios=[len(ELIGIBLE[n]) + 3 for n in nets], height_ratios=[3, 1])
    for j, net in enumerate(nets):
        names = ELIGIBLE[net]
        start, end = errors(net, False), errors(net, True)
        x = np.arange(len(names))
        ax, ax_m = axes[0][j], axes[1][j]
        ax.bar(x - 0.2, [start[c][0] for c in names], width=0.4, color=light, edgecolor=BLUE, linewidth=0.5)
        ax.bar(x + 0.2, [end[c][0] for c in names], width=0.4, color=BLUE)
        ax.set_title(f"{NAMES[net]} ({len(names)} convs)", fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_xlim(-0.7, len(names) + 2.3)
        ax.grid(axis="y", alpha=0.3)
        for i, (_, label, mode) in enumerate(picks):
            keep = wino_keep(names, mode)
            ax_m.scatter(x, [i] * len(names), marker="s", s=22, linewidths=0.8, edgecolors=BLUE,
                         facecolors=[BLUE if k in keep else "white" for k in x])
        for i, (arm, _, _) in enumerate(picks):
            t = placement[(placement.net == net) & (placement.arm == arm) & (placement.seed == 42)].top1
            if len(t):
                ax_m.text(len(names) - 0.2, i, f"{t.iloc[0]:.1f}%", va="center", fontsize=8, color=TEXT_SECONDARY)
        ax_m.set_xticks(x, [str(start[c][1]) for c in names], fontsize=6.5, rotation=90)
        ax_m.set_xlim(-0.7, len(names) + 2.3)
        ax_m.set_ylim(len(picks) - 0.5, -0.5)
        ax_m.set_xlabel("canais de entrada (entrada → saída)", fontsize=8)
        ax_m.grid(False)
        for side in ("top", "right", "bottom", "left"):
            ax_m.spines[side].set_visible(False)
        ax_m.tick_params(axis="both", length=0)
    axes[0][0].set_ylabel("erro próprio\n(1 − cosseno)", fontsize=8)
    axes[1][0].set_yticks(range(len(picks)), [p[1] for p in picks], fontsize=8)
    handles = [Patch(facecolor=light, edgecolor=BLUE, label="início do QAT"), Patch(facecolor=BLUE, label="fim do QAT"),
               Line2D([], [], ls="none", marker="s", mfc=BLUE, mec=BLUE, label="F(6,3) no braço (à direita, top-1 no teste)"),
               Line2D([], [], ls="none", marker="s", mfc="white", mec=BLUE, label="exata")]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=4)
    savefig(fig, "04_f63_conv_error.png", Path(figs))


def fig_collapse(probes, figs):
    """Why F(6,3) on every conv collapses (PHASE14_LOG 2026-11-24): at the start of QAT, per F(6,3) conv in module order (the
    worst-case probe's order; every2's convs keep their positions), the observer range over the clean signal's (top) and the
    share of U that survives the shift (bottom), one column per probed net."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

    import ml.plotting as mp
    from scripts.phase11.analyze_geometry import savefig

    def layers(net, mode):
        return json.loads((probes / f"f63_probe_{net}_{mode}_s0.json").read_text())["new"]["f63"]["layers"]

    nets = [n for n in COLLAPSE_NETS if all((probes / f"f63_probe_{n}_{m}_s0.json").exists() for m in COLLAPSE_MODES)]
    if not nets:
        return
    mp.apply_report_style()
    fig, axes = plt.subplots(2, len(nets), figsize=(7.2, 3.8), sharey="row", squeeze=False, layout="constrained")
    for j, net in enumerate(nets):
        order = [c["name"] for c in layers(net, "default")]
        for mode, (label, colour) in COLLAPSE_MODES.items():
            ls = layers(net, mode)
            x = [order.index(c["name"]) + 1 for c in ls]
            kw = dict(marker="o", ms=3, lw=1.2, color=getattr(mp, colour))
            axes[0][j].plot(x, [c["absmax_ratio"] for c in ls], label=label if j == 0 else None, **kw)
            axes[1][j].plot(x, [100 * c["u_kept"] for c in ls], **kw)
        axes[0][j].axhline(1, color=mp.NEUTRAL, ls="--", lw=0.8)
        axes[0][j].set_title(f"{NAMES[net]} ({len(order)} convs F(6,3))", fontsize=9, loc="left")
        axes[1][j].set_xlabel("conv F(6,3), na ordem da rede", fontsize=8)
        for ax in axes[:, j]:
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0][0].set_yscale("log")
    axes[0][0].yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    axes[0][0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0][0].yaxis.set_minor_formatter(NullFormatter())
    axes[1][0].set_ylim(0, 100)
    axes[0][0].set_ylabel("faixa do observer\n÷ a do sinal limpo", fontsize=8)
    axes[1][0].set_ylabel("U não zerado\npelo deslocamento (%)", fontsize=8)
    fig.legend(loc="outside lower center", frameon=False, fontsize=8, ncols=3)
    savefig(fig, "07_f63_collapse.png", Path(figs))


def fig_own_error(probes, figs):
    """Figure 08 (the papers' Fig. 5; 04 stays for the long article): each F(6,3) conv's own error (1 - cos_clean, the conv
    alone against the exact one on the same input) at the start and the end of QAT, in module order, one panel per net.
    Each half's end of QAT comes from that half's arm (the firsthalfqat / lasthalfqat probes), so a dotted line splits the
    halves; dashed, each half's median at the start and the end (the start's is scripts/papers/macros.py's ownFirst /
    ownLast, the same median of the same probes)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style
    from scripts.phase11.analyze_geometry import savefig

    tags = ("firsthalf", "lasthalf", "firsthalfqat", "lasthalfqat")
    nets = [n for n in ELIGIBLE if all((probes / f"f63_probe_{n}_{t}_s0.json").exists() for t in tags)]
    if not nets:
        return

    def errors(net, tag):
        p = json.loads((probes / f"f63_probe_{net}_{tag}_s0.json").read_text())
        return {c["name"]: (1 - c["cos_clean"], c["cin"]) for c in p["new"]["f63"]["layers"]}

    apply_report_style()
    light, mid = "#90caf9", "#5c9fd6"  # the start's bars and its median line (darker than the fill, to be seen)
    fig, axes = plt.subplots(1, len(nets), figsize=(7.2, 2.8), sharey=True, squeeze=False, layout="constrained",
                             width_ratios=[len(ELIGIBLE[n]) for n in nets])
    for ax, net in zip(axes[0], nets):
        names = ELIGIBLE[net]
        cin = {}
        for half, label in (("firsthalf", "braço da 1ª metade"), ("lasthalf", "braço da 2ª metade")):
            start, end = errors(net, half), errors(net, half + "qat")
            assert set(start) == set(end)
            x = np.array([names.index(c) for c in start])
            ax.bar(x - 0.2, [start[c][0] for c in start], width=0.4, color=light, edgecolor=BLUE, linewidth=0.5)
            ax.bar(x + 0.2, [end[c][0] for c in start], width=0.4, color=BLUE)
            for vals, colour in ((start, mid), (end, BLUE)):
                med = float(np.median([v[0] for v in vals.values()]))
                ax.hlines(med, x.min() - 0.45, x.max() + 0.45, colors=colour, linestyles="--", lw=1.1, zorder=3)
                print(f"08 {net} {half} {'end' if colour == BLUE else 'start'} median {med:.2f}")
            ax.text((x.min() + x.max()) / 2, 1.0, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5, color=TEXT_SECONDARY)
            cin.update({c: v[1] for c, v in start.items()})
        first = len(errors(net, "firsthalf"))
        assert sorted(cin) == sorted(names) and all(names.index(c) < first for c in errors(net, "firsthalf"))
        ax.axvline(first - 0.5, color=TEXT_SECONDARY, lw=0.8, ls=":")
        ax.set_xticks(range(len(names)), [str(cin[c]) for c in names], fontsize=6.5, rotation=90)
        ax.set_xlim(-0.7, len(names) - 0.3)
        ax.set_xlabel("canais de entrada", fontsize=8)  # short: the VGG-13 panel is narrow; the caption says input to output
        ax.set_title(f"{NAMES[net]} ({len(names)} convs)", fontsize=9, loc="left", pad=14)
        ax.grid(axis="y", alpha=0.3)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("erro próprio\n(1 − cosseno)", fontsize=8)
    handles = [Patch(facecolor=light, edgecolor=BLUE, label="início do QAT"), Patch(facecolor=BLUE, label="fim do QAT"),
               Line2D([], [], color=TEXT_SECONDARY, ls="--", lw=1.1, label="mediana de cada metade")]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=3)
    savefig(fig, "08_f63_own_error.png", Path(figs))


def fig_time(df, throughput_csv, figs):
    """Accuracy cost vs simulated time per tile, 16 nets: x = time per image on the layers all three circuits run, over
    F(2,3)'s (throughput_64px.csv, 64 px); y = the arm - FP32 (F(2,3), and F(4,3) / F(6,3) with the netlists' calibrated
    scales). A net whose common layers hold under half of its ops is hollow (alexnet_tv_3x3: 1 of 4 convs, 22%)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from ml.plotting import AMBER, BLUE, GRID, RED, TEXT_SECONDARY, apply_report_style
    from scripts.phase11.analyze_geometry import savefig

    t = pd.read_csv(throughput_csv)
    t["net"] = t.net.replace(GATE64_NAMES)
    us = t.pivot(index="net", columns="line", values="us_common")
    rel = us.div(us.f23, axis=0)
    f23 = t[t.line == "f23"].set_index("net")
    short = set(f23.index[f23.gop_common < 0.5 * f23.gop_strict])
    d = df.pivot(index="net", columns="variant", values="d")
    tiles = [("f23", "f23", "F(2,3)", BLUE), ("f43", "f43c", "F(4,3) calibrado", AMBER), ("f63", "f63c", "F(6,3) calibrado", RED)]
    nets = [n for n in rel.index if n in d.index]
    apply_report_style()
    # printed at 0.86 \textwidth in the article: drawn near that size
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.axvline(1, color=TEXT_SECONDARY, lw=0.8, ls=":")
    for n in nets:
        ax.plot([rel.loc[n, l] for l, *_ in tiles], [d.loc[n, v] for _, v, *_ in tiles], color=GRID, lw=0.8, zorder=1)
    for line, v, label, color in tiles:
        xs, ys = rel.loc[nets, line], d.loc[nets, v]
        hollow = [n in short for n in nets]
        ax.scatter(xs, ys, s=26, zorder=3, linewidths=1, edgecolors=color,
                   facecolors=["none" if h else color for h in hollow])
        ax.scatter(xs.median(), ys.median(), s=110, marker="D", color=color, edgecolors="#1a1a1a", linewidths=1, zorder=4)
    ax.set_xlabel("tempo por imagem ÷ o do F(2,3) (camadas que os três circuitos executam, 64 px)", fontsize=8.5)
    ax.set_ylabel("simulação − FP32 (p.p.)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
    handles = [Line2D([], [], ls="none", marker="o", color=c, label=lab) for _, _, lab, c in tiles]
    handles.append(Line2D([], [], ls="none", marker="D", mfc="white", mec="#1a1a1a", ms=7, label="mediana das 16 redes"))
    if short:
        handles.append(Line2D([], [], ls="none", marker="o", mfc="none", mec=TEXT_SECONDARY,
                              label="parte comum com menos da metade das ops"))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=3)
    savefig(fig, "05_accuracy_vs_time.png", Path(figs))


def fig_time_per_net(df, throughput_csv, figs, covered=()):
    """Figure 09 (the papers' Fig. 7; 05 stays for the long article): one row per net, sorted by F(4,3)'s time. Left, the
    time per image on the layers all three engines run, over F(2,3)'s (F(2,3) is the line at 1); right, arm - FP32 (F(2,3),
    and F(4,3) / F(6,3) with the netlists' calibrated scales). A net whose common layers hold under half of its ops gets a
    dagger (alexnet_tv_3x3: 1 of 4 convs, 22%); a net in `covered` (its calibrated arm drawn from the cover run, rule C)
    a double dagger."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from ml.plotting import AMBER, BLUE, RED, TEXT_SECONDARY, apply_report_style
    from scripts.phase11.analyze_geometry import savefig

    t = pd.read_csv(throughput_csv)
    t["net"] = t.net.replace(GATE64_NAMES)
    us = t.pivot(index="net", columns="line", values="us_common")
    rel = us.div(us.f23, axis=0)
    f23 = t[t.line == "f23"].set_index("net")
    short = set(f23.index[f23.gop_common < 0.5 * f23.gop_strict])
    d = df.pivot(index="net", columns="variant", values="d")
    nets = sorted((n for n in rel.index if n in d.index), key=lambda n: rel.loc[n, "f43"])
    fastest = rel.loc[nets, ["f23", "f43", "f63"]].idxmin(axis=1).value_counts()
    assert fastest.get("f63", 0) == 0, fastest  # the text: F(6,3) is the fastest on none
    print(f"09 fastest: {fastest.to_dict()}")
    tiles = [("f23", "f23", "F(2,3)", BLUE), ("f43", "f43c", "F(4,3) calibrado", AMBER), ("f63", "f63c", "F(6,3) calibrado", RED)]
    y = np.arange(len(nets))[::-1]  # the fastest F(4,3) on top
    apply_report_style()
    fig, (ax_t, ax_d) = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True, layout="constrained")
    ax_t.axvline(1, color=BLUE, lw=1.2)
    ax_t.text(1, 1.0, "F(2,3)", transform=ax_t.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=BLUE)
    ax_d.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    for line, v, _, colour in tiles:
        if line != "f23":
            ax_t.scatter(rel.loc[nets, line], y, s=26, color=colour, zorder=3)
        ax_d.scatter(d.loc[nets, v], y, s=26, color=colour, zorder=3)
    ax_t.set_yticks(y, [NAMES[n] + (" †" if n in short else "") + (" ‡" if n in covered else "") for n in nets], fontsize=7.5)
    ax_t.set_xlabel("tempo por imagem ÷ o do F(2,3)\n(camadas que os três motores executam, 64 px)", fontsize=8)
    ax_d.set_xlabel("braço − FP32 (p.p.)", fontsize=8)
    for ax in (ax_t, ax_d):
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(-0.6, len(nets) - 0.4)
    handles = [Line2D([], [], ls="none", marker="o", color=c, label=lab) for _, _, lab, c in tiles]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=3)
    savefig(fig, "09_accuracy_vs_time_per_net.png", Path(figs))


def fig_qat_curves(runs, figs):
    """Validation top-1 per QAT epoch of every F(6,3) arm at seed 42 on resnet18_fpga / vgg13_fpga, one column per group."""
    import matplotlib.pyplot as plt

    from ml.plotting import PALETTE, apply_report_style
    from scripts.phase11.analyze_geometry import savefig

    label = {**{a: PLACEMENT[a][0] for a in PLACEMENT}, **SCALES}
    hist = {}
    for net in SCALE_NETS:
        for _, arms in CURVE_GROUPS:
            for arm in arms:
                p = runs / f"phase_14_winograd_{arm}_pack/{net}/results/{net}_qat_wino_summary.json"
                v = json.loads(p.read_text()).get("fit", {}).get("history", {}).get("val_acc") if p.exists() else None
                if v:
                    hist[net, arm] = v
    if not hist:
        return
    apply_report_style()
    # printed at \textwidth in the article's appendix (figure*): drawn near that size
    fig, axes = plt.subplots(len(SCALE_NETS), len(CURVE_GROUPS), figsize=(7.2, 4.6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for i, net in enumerate(SCALE_NETS):
        for j, (title, arms) in enumerate(CURVE_GROUPS):
            ax = axes[i][j]
            for k, arm in enumerate(arms):
                if (net, arm) in hist:
                    v = hist[net, arm]
                    ax.plot(range(1, len(v) + 1), v, color=PALETTE[k % len(PALETTE)], lw=1.2, label=label[arm])
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(title, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{NAMES[net]}\ntop-1 na validação (%)", fontsize=8)
            if i == len(SCALE_NETS) - 1:
                ax.set_xlabel("época do QAT", fontsize=8)
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False, fontsize=7, ncols=1)
    savefig(fig, "06_f63_qat_curves.png", Path(figs))


def main(runs=DEFAULT_RUNS, out=DEFAULT_OUT, figs=DEFAULT_FIGS):
    df = collect(Path(runs))
    if df.empty:
        print("no finished qat_wino arm yet")
        return
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.sort_values(["variant", "net"]).round(4).to_csv(out / "runs.csv", index=False)
    m = medians(df)
    m.round(4).to_csv(out / "medians.csv", index=False)
    k = pd.concat([collect(Path(runs), "_k3x3stacked", s).assign(seed=int(s[5:]) if s else 42) for s in ("", "_seed43", "_seed44")])
    if len(k):
        k.round(4).to_csv(out / "k3x3stacked.csv", index=False)
    covered = set()
    if len(c := collect(Path(runs), "_cover")):
        from scripts.phase11.analyze_geometry import noise_bands
        from scripts.phase11.design_figures import frame

        c = c.merge(df[["net", "variant", "arm"]].rename(columns={"arm": "base_arm"}), on=["net", "variant"])
        c["d_base"] = c.arm - c.base_arm  # cover - the base arm (f43c / f63c on every conv), one seed
        c.round(4).to_csv(out / "cover.csv", index=False)
        # PHASE14_LOG 2026-12-16 rule C: a net that moves past bandAlex takes its cover arm in figures 05 / 09
        moved = c[c.d_base.abs() > noise_bands(frame())[("alexnet", True)]["fp32"]]
        covered = set(zip(moved.net, moved.variant))
        print(f"cover past bandAlex: {sorted(covered)}")
    dt = df.copy()  # figure 09 (the papers'): the base arm, or the cover arm where rule C says so
    for n, v in covered:
        dt.loc[(dt.net == n) & (dt.variant == v), "d"] = c.set_index(["net", "variant"]).d[(n, v)]
    print(m.round(2).to_string(index=False))
    df["early"] = [early_best(Path(runs), n) for n in df.net]
    fig_numerics(df, figs)
    p = collect_placement(Path(runs))
    if len(p):
        p.round(4).to_csv(out / "placement.csv", index=False)
        fig_placement(p, figs)
        fig_conv_error(out, p, figs)
        fig_own_error(out, figs)
    fig_collapse(out, figs)
    sc, su = collect_scales(Path(runs))
    if len(sc):
        sc.round(4).to_csv(out / "su_arms.csv", index=False)
        fig_scales(sc, su, figs)
    if (out / "throughput_64px.csv").exists():
        fig_time(df, out / "throughput_64px.csv", figs)  # the frozen long article's figure: the base arms its medians quote
        fig_time_per_net(dt, out / "throughput_64px.csv", figs, covered={n for n, _ in covered})
    fig_qat_curves(Path(runs), figs)


if __name__ == "__main__":
    main()

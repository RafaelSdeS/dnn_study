"""Phase 14 -- Winograd-FPGA numerics on Phase 11's recipe (docs/logs/PHASE14_LOG.md), an extra study outside Phase 11: for each
net and each packed-Winograd variant (F23 / F43 / F63), the test top-1 of its `qat_wino` arm minus the net's FP32 top-1 on the same
10k test images (Tiny ImageNet's official val split).

    runs.csv     one row per (net, variant) with a finished arm (variant f43c / f63c: the base arm with the synthesized
                 netlist's calibrated scales, hw_params f43v3 / f63c, own rows and own median): fp32, arm (test top-1, %), d = arm - fp32 (pp), the top-1
                 agreement of the arm with the FP32 net on the test set
    medians.csv  per variant: the number of nets (n) and the median / min / max of d
    results/figures_generated/phase_14_winograd_numerics/01_winograd_numerics.png
                 d per net, one panel per variant, the median a line (the calibrated arm hollow in its base variant's
                 panel, its median dotted); a ring on a net whose FP32 best epoch came early
                 (scripts/phase11/analyze_geometry.py:EARLY_FRAC), as every Phase 11 figure marks it
    placement.csv / results/figures_generated/phase_14_winograd_numerics/02_f63_placement.png
                 where the F(6,3) convs sit (the placement arms of PLACEMENT, analytic scales, resnet18_fpga and vgg13_fpga)
                 vs the test top-1: the two nets side by side, one row per finished F(6,3) arm, its eligible convs in module
                 order (filled = F(6,3), light = F(2,3), hollow = exact FP32, ml.winograd_bridge.wino_keep) and its top-1,
                 FP32 a dashed line; the F(4,3) halves are in the CSV only. Seed replicates (`..._pack_seed<N>`, the
                 halves on both nets, PHASE14_LOG 2026-11-30) are rows of their own (column `seed`, each on its own
                 same-seed FP32); in the figure an arm's bar is the mean over its seeds, a tick per seed, and FP32 the
                 mean over the net's seeds

The FP32 number is recomputed from `<net>_fp32_test_logits.npz` (copied into every arm dir, the same source for all 16 nets, the two
Phase 11 cells included); it can differ from a summary's own number by one image (31.53 vs 31.52 on the canary cell).
A net whose arm has not finished is simply absent, so `n` says how many nets a median rests on.

    python -m scripts.phase14.winograd_numerics
"""
import json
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
             "f43_firsthalf": ("F(4,3) 1ª metade", "firsthalf", None), "f43_lasthalf": ("F(4,3) 2ª metade", "lasthalf", None)}
# Winograd-eligible convs in module order: the arms' Slurm .err (PHASE14_LOG 2026-11-29)
ELIGIBLE = {
    "resnet18_fpga": ["conv1.0", "conv1.3", "conv1.6"] + [f"layer1.{b}.conv{c}" for b in (0, 1) for c in (1, 2)]
    + ["layer2.0.conv1.0", "layer2.0.conv2", "layer2.1.conv1", "layer2.1.conv2", "layer3.0.conv1.0", "layer3.0.conv2",
       "layer3.1.conv1", "layer3.1.conv2", "layer4.0.conv1.0", "layer4.0.conv2", "layer4.1.conv1", "layer4.1.conv2"],
    "vgg13_fpga": [f"features.{i}" for i in (0, 3, 7, 10, 14, 17, 21, 24, 28, 31)]}


def fp32_top1(logits_npz):
    """Top-1 (%) of the saved logits against the saved labels."""
    z = np.load(logits_npz)
    return 100 * float((z["logits"].argmax(1) == z["labels"]).mean())


def collect(runs):
    """One row per finished arm: every `<net>_qat_wino_summary.json` under the arm experiments."""
    rows = []
    for v in ARMS:
        for summary in sorted((runs / f"phase_14_winograd_{v}_pack").glob("*/results/*_qat_wino_summary.json")):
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
    handles = []
    if df.variant.isin(CALIBRATED.values()).any():
        handles.append(Line2D([], [], ls="none", marker="o", mfc="none", mec=BLUE, label="escalas calibradas do circuito"))
    if df.early.any():
        ring = early_handle("ring")
        ring.set_label("simulação inflada pelo QAT (melhor época FP32 antes de 80% do treino)")
        handles.append(ring)
    if handles:
        fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=9, ncols=len(handles))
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
                rows.append(dict(net=net, arm=arm, seed=int(exp.rsplit("_seed", 1)[1]) if "_seed" in exp else 42,
                                 variant=arm[:3], n_wino=len(wino_keep(names, mode)), n_eligible=len(names),
                                 rest=rest or "exact", top1=json.loads(summary.read_text())["test_eval"]["top1"],
                                 fp32=fp32_top1(summary.parent / f"{net}_fp32_test_logits.npz")))
    return pd.DataFrame(rows, columns=["net", "arm", "seed", "variant", "n_wino", "n_eligible", "rest", "top1", "fp32"])


def fig_placement(df, figs):
    """The nets side by side, one row per F(6,3) arm (PLACEMENT's order: most F(6,3) convs first, a rule between counts): for
    each net the eligible convs from input to output (filled = F(6,3), light = F(2,3), hollow = exact) and the test top-1."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style
    from ml.winograd_bridge import wino_keep
    from scripts.phase11.analyze_geometry import savefig

    apply_report_style()
    light = "#90caf9"  # F(2,3): a light tint of BLUE, so the mixed row reads as "Winograd, but the small tile"
    df = df[df.variant == "f63"]
    if df.empty:
        return
    nets = [n for n in ELIGIBLE if (df.net == n).any()]
    arms = [a for a in PLACEMENT if (df.arm == a).any()]
    row = {a: i for i, a in enumerate(arms)}
    counts = [tuple(len(wino_keep(ELIGIBLE[n], PLACEMENT[a][1])) for n in nets) for a in arms]
    # printed at \textwidth in the article (figure*): drawn near that size; the widths are inches, one square per 0.088
    widths = [w for n in nets for w in (0.088 * len(ELIGIBLE[n]), 1.5)]
    fig, axes = plt.subplots(1, 2 * len(nets), figsize=(7.2, 1.05 + 0.27 * len(arms)), sharey=True, squeeze=False,
                             width_ratios=widths, layout="constrained")
    axes = axes[0]
    for ax_m, ax_b, net in zip(axes[::2], axes[1::2], nets):
        s = df[df.net == net]
        n = len(ELIGIBLE[net])
        for _, r in s.drop_duplicates("arm").iterrows():
            _, mode, rest = PLACEMENT[r.arm]
            keep = wino_keep(ELIGIBLE[net], mode)
            ax_m.scatter(range(n), [row[r.arm]] * n, marker="s", s=24, linewidths=0.8, edgecolors=BLUE,
                         facecolors=[BLUE if j in keep else light if rest else "white" for j in range(n)])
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
    axes[0].set_yticks(range(len(arms)), [PLACEMENT[a][0] for a in arms], fontsize=8.5)
    axes[0].set_ylim(len(arms) - 0.5, -0.5)
    handles = [Line2D([], [], ls="none", marker="s", mfc=BLUE, mec=BLUE, label="F(6,3)")]
    if (df.rest == "f23").any():
        handles.append(Line2D([], [], ls="none", marker="s", mfc=light, mec=BLUE, label="F(2,3)"))
    handles.append(Line2D([], [], ls="none", marker="s", mfc="white", mec=BLUE, label="exata (FP32)"))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=len(handles))
    savefig(fig, "02_f63_placement.png", Path(figs))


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
    print(m.round(2).to_string(index=False))
    df["early"] = [early_best(Path(runs), n) for n in df.net]
    fig_numerics(df, figs)
    p = collect_placement(Path(runs))
    if len(p):
        p.round(4).to_csv(out / "placement.csv", index=False)
        fig_placement(p, figs)


if __name__ == "__main__":
    main()

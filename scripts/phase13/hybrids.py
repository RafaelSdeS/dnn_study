"""Phase 13 -- the hybrids (docs/logs/PHASE13_LOG.md), an extra study outside Phase 11: do the techniques that worked there
add up? A factorial on the 64px GAP + BN AlexNet: body (5 convs / two per stage / two per stage as a residual block) x conv1
(the body's kernel / 11x11) x body kernel (3x3 / 2x2) x conv1 stride (2 / 1) = 24 cells. The 6 trained in Phase 11 (stride 2,
5 convs or two per stage) are read from its runs as references, never retrained; the 18 others are phase_13_hybrids. Phase
11's figures and tables never read these runs.

    01_hybrids.png   one panel per conv1 stride; per conv1 the three bodies, 3x3 and 2x2 on the same x, FP32 at seed 42
                     (INT8's range from it in the legend); a cell's other seeds (43 / 44) as small dots on it
    02_caminho.png   the article's path in one figure: from the unadapted AlexNet to the best hybrid, one factor per step
                     (PATH), FP32 / INT8 averaged over every seed a cell has, MACs under each step
    contrasts.csv    every matched pair of the 24 cells (one factor changed, B - A), seed 42
    contrasts_by_seed.csv  the same pairs at every seed where both cells ran (a `seed` column; 42 = contrasts.csv)
    all_runs.csv     every run of the 24 cells (the Phase 11 references with their replicates), VGG16's reference and the PATH cells

Phase 11's conventions: test top-1, INT8 hollow, early-best ring.

    python -m scripts.phase13.hybrids
"""
import json
import os
from itertools import product

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from ml.plotting import AMBER, BLUE, NEUTRAL, TEXT_SECONDARY, apply_report_style
from scripts.phase11.analyze_geometry import ROOT, RUNS, early_handle, early_ring, load, savefig
from scripts.phase11.design_figures import KCOLOR

FIGS = ROOT / "results/figures_generated/phase_13_hybrids"
TABLES = ROOT / "results/phase_13_hybrids"
BODIES = [("", "corpo\nde 5"), ("stacked", "2 por\nestágio"), ("residual", "2 por\nestágio\n+ atalho")]  # short: \textwidth, 12 ticks
VGG_REF = "vgg16_k3x3_stride1_5pool2x2_map2_gap_bn"  # the reference line: VGG16 3x3 + BN + GAP, Phase 11
ALEX_REF = "alexnet_k11-5-3_stride2_2pool2x2_map8_gap_bn"  # the lower line: AlexNet's own kernels, 64-px layout, GAP + BN
# (cell, what changed to reach it): each step changes one factor of the one before
PATH = [("alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn", "AlexNet original\nsem adaptar"),
        ("alexnet_k11-5-3_stride2_2pool2x2_map8_fcdrop_nobn", "layout\n64 px"),
        ("alexnet_k11-5-3_stride2_2pool2x2_map8_fcdrop_bn", "+ BN"),
        ("alexnet_k11-5-3_stride2_2pool2x2_map8_gap_bn", "FC → GAP"),
        ("alexnet_k2x2_stride2_2pool2x2_map8_gap_bn", "kernels\n→ 2×2"),
        ("alexnet_k2x2stacked_stride2_2pool2x2_map8_gap_bn", "dois por\nestágio"),
        ("alexnet_k2x2stacked_stride1_2pool2x2_map16_gap_bn", "stride da\nconv1 → 1")]


def cell(k, big, body, s):
    """The registered name (ml/model_registrations.py) of the grid cell: body kernel k, 11x11 conv1 if big, conv1 stride s."""
    return f"alexnet_{f'k11-{k}' if big else f'k{k}x{k}'}{body}_stride{s}_2pool2x2_map{16 if s == 1 else 8}_gap_bn"


GRID = {(k, big, body, s): cell(k, big, body, s) for k, big, (body, _), s in product((3, 2), (False, True), BODIES, (2, 1))}
# (label, position in the GRID key, level A, level B): every matched pair = two cells equal but in that position
CHANGES = [("corpo: 5 convs → 2 por estágio", 2, "", "stacked"), ("corpo: 2 por estágio → + atalho residual", 2, "stacked", "residual"),
           ("conv1: kernel do corpo → 11×11", 1, False, True), ("kernel do corpo: 3×3 → 2×2", 0, 3, 2),
           ("stride da conv1: 2 → 1", 3, 2, 1)]


def runs():
    """Every run of the 24 cells -- the phase_13_hybrids runs and the Phase 11 references -- VGG16's reference and the PATH
    cells."""
    df = pd.concat([load(*RUNS), load(*RUNS, prefix="phase_13_")], ignore_index=True)
    return df[df.key.isin([*GRID.values(), VGG_REF, *(k for k, _ in PATH)])] if len(df) else df


def contrasts(s42):
    v = s42.set_index("key")
    rows = []
    for label, i, a, b in CHANGES:
        for f, ka in GRID.items():
            kb = GRID[f[:i] + (b,) + f[i + 1:]]
            if f[i] == a and ka in v.index and kb in v.index:
                A, B = v.loc[ka], v.loc[kb]
                rows.append(dict(factor=label, A=ka, B=kb, fp32_A=A.fp32, fp32_B=B.fp32, d_fp32=B.fp32 - A.fp32, int8_A=A.int8,
                                 int8_B=B.int8, d_int8=B.int8 - A.int8, macs_change_pct=100 * (B.macs_eff_m / A.macs_eff_m - 1)))
    return pd.DataFrame(rows)


def contrasts_by_seed(df, pairs=contrasts):
    """`pairs` (this module's `contrasts`, or Stage B's) at each seed: a pair appears for a seed only if both of its cells
    ran at that seed."""
    parts = [pairs(g).assign(seed=s) for s, g in df.groupby("seed")]
    return pd.concat([p for p in parts if "factor" in p], ignore_index=True)


GROUP = 3.6  # x offset of the 11x11-conv1 group in each panel of 01_hybrids
SEEDS_HANDLE = dict(marker="o", color=TEXT_SECONDARY, alpha=0.5, ls="", ms=4, label="seeds 43 e 44 (pontos grandes: 42)")


def int8_note(cells):
    """The cell figures (01_hybrids, bottleneck_fire's) draw FP32 only: this legend line gives INT8's range from it."""
    d = cells.int8 - cells.fp32
    return Line2D([], [], ls="", label=f"INT8 (não mostrado): entre {d.min():+.1f} e {d.max():+.1f} p.p. do FP32 em cada rede")


def fig_hybrids(s42, figs, reps=None):
    """One panel per conv1 stride, one group per conv1 (the body's kernel / 11x11), the three bodies left to right; at each
    body the 3x3 and 2x2 cells on the same x, FP32 at seed 42 (INT8 lies within seed noise of it: a legend line gives the
    range), a line through each kernel across the bodies, each cell's MACs under it in the kernel's colour, AlexNet's own
    kernels dotted and VGG16 3x3 dashed, both named on the plot. The legend's title says what the 24 cells are, so the
    figure reads without its caption. `reps`: the runs at other seeds, small dots on their cell."""
    v = s42.set_index("key")
    extra = {k: g.fp32.tolist() for k, g in reps.groupby("key")} if reps is not None and len(reps) else {}
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.4), sharey=True, layout="constrained")  # printed at \textwidth
    for ax, s in zip(axes, (2, 1)):
        under = ax.get_xaxis_transform()  # x in data, y in axes fraction: the header over each group, the MACs under each tick
        for gi, big in enumerate((False, True)):
            for row, k in enumerate((3, 2)):
                c, pts = KCOLOR[f"k{k}x{k}"], []
                for bi, (body, _) in enumerate(BODIES):
                    key, x = GRID[(k, big, body, s)], GROUP * gi + bi
                    if key not in v.index:
                        continue
                    pts.append((x, v.loc[key, "fp32"]))
                    ax.scatter([x] * len(extra.get(key, [])), extra.get(key, []), s=16, color=c, alpha=0.5, lw=0, zorder=2)
                    ax.text(x, -0.235 - 0.06 * row, f"{v.loc[key, 'macs_eff_m']:.0f}M", transform=under, ha="center", va="top",
                            fontsize=9, color=c)
                if pts:
                    ax.plot(*zip(*pts), color=c, lw=1.4, alpha=0.7, zorder=2)
                    ax.scatter(*zip(*pts), s=55, color=c, edgecolors="white", lw=0.8, zorder=3)
            ax.text(GROUP * gi + 1, 1.01, "conv1 11×11" if big else "conv1 = kernel do corpo", transform=under,
                    ha="center", va="bottom", fontsize=9, weight="bold")
        ax.axvline(GROUP - 0.8, color=NEUTRAL, lw=0.6, alpha=0.4)  # between the two first layers
        for ref, ls in ((VGG_REF, "--"), (ALEX_REF, ":")):
            if ref in v.index:
                ax.axhline(v.loc[ref, "fp32"], color=NEUTRAL, ls=ls, lw=1.1, zorder=1)
        ax.set_xticks([GROUP * gi + bi for gi in (0, 1) for bi in range(len(BODIES))], [b for _ in (0, 1) for _, b in BODIES],
                      fontsize=9)
        ax.set_xlim(-0.6, GROUP + 2.6)
        ax.set_title(f"stride da primeira camada {s} (mapa final {8 if s == 2 else 16}×{8 if s == 2 else 16})", fontsize=10, pad=18)
    # each reference named on the plot, in the panel where the data leave it room
    for ax, ref, label in ((axes[0], VGG_REF, "VGG16 3×3 (GAP + BN), referência externa"),
                           (axes[1], ALEX_REF, "AlexNet 64 px, kernels próprios 11-5-3-3-3 (GAP + BN)")):
        if ref in v.index:
            ax.text(-0.5, v.loc[ref, "fp32"] + 0.15, label, fontsize=8.5, color=TEXT_SECONDARY, va="bottom")
    for row, k in enumerate((3, 2)):  # one label per row, in its color: a two-line "MACs / por imagem" read as two rows
        axes[0].text(-0.75, -0.235 - 0.06 * row, f"MACs {k}×{k}", transform=axes[0].get_xaxis_transform(), ha="right", va="top",
                     fontsize=9, color=KCOLOR[f"k{k}x{k}"])
    axes[0].set_ylabel("Top-1 FP32 no teste (%)")
    handles = [Line2D([], [], marker="o", color=KCOLOR[f"k{k}x{k}"], lw=1.4, ms=7, label=f"corpo {k}×{k}") for k in (3, 2)]
    handles += ([Line2D([], [], **SEEDS_HANDLE)] if extra else []) + [int8_note(v.loc[v.index.intersection(list(GRID.values()))])]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=9, handletextpad=0.4, title_fontsize=10,
               title="AlexNet 64 px com GAP + BN: 24 redes = 2 strides × 2 primeiras camadas × 3 corpos × 2 kernels do corpo")
    savefig(fig, "01_hybrids.png", figs)


def seeds(n):
    return f"{n} seed" + ("s" if n > 1 else "")


def accelerator_step(net):
    """(test top-1, multiplications in M) of `net` with every stride-1 2x2 conv in F(3,2), the F(2,3) engine's 2x2 mode of the
    group's accelerator (phase_14_winograd_f32_pack, seed 42; PHASE14_LOG 2026-12-14), the multiplications in whole tiles
    (winograd_numerics.mults); None while that arm has not run."""
    from scripts.papers.macros import _eligible_layers
    from scripts.phase14.winograd_numerics import mults

    res = RUNS[0] / f"phase_14_winograd_f32_pack/{net}/results"
    if not (res / f"{net}_qat_wino_summary.json").exists():
        return None
    layers = json.loads((res / f"{net}_layer_stats.json").read_text())
    el = [n for n, l in layers.items() if _eligible_layers({n: l}) and l["kernel_size"] == [2, 2]]
    return (json.loads((res / f"{net}_qat_wino_summary.json").read_text())["test_eval"]["top1"],
            mults(layers, dict.fromkeys(el, 3)) / 1e6)


def fig_path(df, figs):
    """PATH as a staircase: each cell's FP32 (filled) and INT8 (hollow), the mean over its seeds, the step's gain above it,
    MACs under it; VGG16 3x3 GAP + BN dashed. A missing cell ends the path there."""
    m = df.groupby("key").agg(fp32=("fp32", "mean"), int8=("int8", "mean"), n=("seed", "nunique"), macs=("macs_eff_m", "first"),
                              early=("early_best", "any"))
    steps = [(k, label) for k, label in PATH if k in m.index]
    if len(steps) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.7, 3.7), layout="constrained")  # printed at 0.86 \textwidth
    xs = range(len(steps))
    fp32 = [m.loc[k, "fp32"] for k, _ in steps]
    ax.step(xs, fp32, where="mid", color=BLUE, lw=1.2, alpha=0.5, zorder=2)
    ax.scatter(xs, fp32, s=70, color=BLUE, zorder=3)
    ax.scatter(xs, [m.loc[k, "int8"] for k, _ in steps], s=60, marker="D", facecolors="white", edgecolors=BLUE, lw=1.6, zorder=3)
    for x, (k, _) in enumerate(steps):
        r = m.loc[k]
        if r.early:
            early_ring(ax, x, r.int8)
        ax.text(x, max(r.fp32, r.int8) + 0.9, f"{r.fp32:.1f}%" + ("" if x == 0 else f"\n({r.fp32 - fp32[x - 1]:+.1f})"),
                ha="center", va="bottom", fontsize=9)
    if VGG_REF in m.index:
        ax.axhline(m.loc[VGG_REF, "fp32"], color=NEUTRAL, ls="--", lw=1, zorder=1)
        # the slide's copy names the VGG16's cost too, beside the steps' MACs (the papers give it in a table)
        macs = f"\ncom {m.loc[VGG_REF, 'macs']:.0f}M" if os.environ.get("FIG_MEDIUM") == "slides" else ""
        ax.text(0, m.loc[VGG_REF, "fp32"] + 0.3,
                f"VGG16 3×3 (GAP + BN): {m.loc[VGG_REF, 'fp32']:.1f}%{macs} ({seeds(m.loc[VGG_REF, 'n'])})",
                fontsize=9, color=TEXT_SECONDARY, va="bottom")
    labels = [f"{label}\n{m.loc[k, 'macs']:.0f}M\n({seeds(m.loc[k, 'n'])})" for k, label in steps]
    acc = accelerator_step(steps[-1][0]) if os.environ.get("FIG_MEDIUM") == "slides" else None
    if acc:  # the slide's copy ends on the group's accelerator: the last net, seed 42, its MACs now multiplications
        top1, mult = acc
        x = len(steps) + 0.2  # a little apart: the circuit, not another change to the net
        ax.plot([len(steps) - 1, x], [fp32[-1], top1], color=AMBER, ls=":", lw=1.2, zorder=2)
        ax.scatter([x], [top1], s=70, marker="D", color=AMBER, zorder=3)
        ax.text(x, top1 + 0.9, f"{top1:.1f}%", ha="center", va="bottom", fontsize=9)
        labels.append(f"no\nacelerador\n{mult:.0f}M mult.\n(1 seed)")
    ax.set_xticks(list(xs) + ([len(steps) + 0.2] if acc else []))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Top-1 no teste (%)")
    ax.set_xlabel("passo · MACs por imagem (custo efetivo)", fontsize=9)
    ax.set_ylim(min(fp32) - 4, max(fp32) + 5)
    handles = [Line2D([], [], marker="o", color=BLUE, ls="", ms=8, label="FP32"),
               Line2D([], [], marker="D", mfc="white", mec=BLUE, ls="", ms=8, label="INT8")]
    if m.loc[[k for k, _ in steps], "early"].any():
        handles.append(early_handle("ring"))
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    ax.set_title("Da AlexNet original à melhor rede, um fator por vez\n(média das seeds; entre parênteses, o ganho do passo em p.p.)",
                 fontsize=10)
    savefig(fig, "02_caminho.png", figs)


def main():
    apply_report_style()
    df = runs()
    if df.empty or not (df.exp == "hybrids").any():  # load() strips the phase_13_ prefix
        print("no phase_13_hybrids run yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    df.drop(columns="results").sort_values(["exp", "key", "seed"]).to_csv(TABLES / "all_runs.csv", index=False)
    s42 = df[df.seed == 42]
    c = contrasts(s42)
    c.to_csv(TABLES / "contrasts.csv", index=False)
    contrasts_by_seed(df).to_csv(TABLES / "contrasts_by_seed.csv", index=False)
    fig_hybrids(s42, FIGS, df[df.seed != 42])
    fig_path(df, FIGS)
    if len(c):
        print(c.groupby("factor", sort=False)[["d_fp32", "d_int8"]].agg(["median", "count"]).round(2).to_string())
    n = df.groupby("key").seed.nunique()
    if (n > 1).any():  # cells with replicates: mean and SD over their seeds
        print(df[df.key.isin(n[n > 1].index)].groupby("key")[["fp32", "int8"]].agg(["mean", "std", "count"]).round(2).to_string())


if __name__ == "__main__":
    main()

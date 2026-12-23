"""Phase 16 -- does the kernel's cost depend on the image size? (docs/logs/PHASE16_LOG.md), an extra study outside Phase 11:
the 7 RESOLUTION_NETS (ml/model_registrations.py) on Tiny ImageNet's 200 classes rebuilt from full-resolution ImageNet, the
same images at 64 and at 128 px (phase_16_resolution_in{64,128}{,_seed43,_seed44}). Phase 11's figures and tables never read
these runs.

    all_runs.csv      one row per run: test top-1 (ImageNet's 50 val images per class) FP32 / INT8
    contrasts.csv     per contrast, side and seed: B - A (FP32, INT8); a `mean` row per (contrast, side) with `band`, the band of
                      its n-seed mean (the single-run 2*sqrt(2)*SD of its two nets / sqrt(n))
    verdict.csv       the log's rule, per contrast and precision, once both sides have 3 seeds
    01_resolution.png each contrast at 64 and 128 px: a dot per seed, the diamond the mean (Phase 12's figure 04 form)

    python -m scripts.phase16.resolution
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ml.plotting import BLUE, RED, apply_report_style
from scripts.analysis.runs import ROOT, RUNS, load
from scripts.analysis.stats import noise_band
from scripts.analysis.style import savefig

FIGS = ROOT / "results/figures_generated/phase_16_resolution"
TABLES = ROOT / "results/phase_16_resolution"
SIDES = (64, 128)
A = "alexnet_{}_stride2_2pool2x2_{}_bn".format
CONTRASTS = [  # (label, A, B): B - A, by the nets' 64 px names without the map side
    ("3×3 → 2×2, GAP", A("k3x3", "gap"), A("k2x2", "gap")),
    ("original → 3×3, GAP", A("k11-5-3", "gap"), A("k3x3", "gap")),
    ("3×3 → 2×2, FC", A("k3x3", "fcdrop"), A("k2x2", "fcdrop")),
    ("3×3 → 2×2, 2 por estágio", "alexnet_k3x3stacked_stride1_2pool2x2_gap_bn", "alexnet_k2x2stacked_stride1_2pool2x2_gap_bn"),
]


def net(key):
    """The net's 64 px name without its map side: the 64 and 128 px twins share it."""
    return re.sub(r"_map\d+_", "_", key).removesuffix("_in128")


def runs():
    df = load(*RUNS, prefix="phase_16_")
    if df.empty:
        return df
    df = df.assign(side=df.exp.str.extract(r"in(\d+)")[0].astype(int), net=df.key.map(net))
    roots = [json.loads((r / f"{k}_summary.json").read_text())["config"]["provenance"]["dataset"]["root"]
             for r, k in zip(df.results, df.key)]
    bad = [(k, s, root) for k, s, root in zip(df.key, df.side, roots) if not root.rstrip("/").endswith(f"imagenet200_{s}")]
    assert not bad, f"runs that read another dataset (PCAD_DATASET_ROOT): {bad}"
    return df


def contrasts(df):
    rows = []
    for label, a, b in CONTRASTS:
        for side, g in df.groupby("side"):
            p = g[g.net == a].merge(g[g.net == b], on="seed", suffixes=("_a", "_b"))
            if p.empty:
                continue
            d = {m: p[f"{m}_b"] - p[f"{m}_a"] for m in ("fp32", "int8")}
            rows += [dict(contrast=label, side=side, seed=s, fp32=f, int8=i) for s, f, i in zip(p.seed, d["fp32"], d["int8"])]
            band = noise_band(g, set(g[g.net.isin([a, b])].key))
            rows.append(dict(contrast=label, side=side, seed="mean", n=len(p), fp32=d["fp32"].mean(), int8=d["int8"].mean(),
                             band_fp32=band["fp32"] / np.sqrt(len(p)), band_int8=band["int8"] / np.sqrt(len(p))))
    return pd.DataFrame(rows)


def verdict(c):
    """PHASE16_LOG's rule, at 3 seeds on both sides: the contrast holds at 128 px (same sign as at 64, beyond its band) and it
    changes with the resolution (|d128 - d64| beyond the band of that difference, the two bands in quadrature)."""
    m = c[c.seed == "mean"].set_index(["contrast", "side"])
    rows = []
    for label, *_ in CONTRASTS:
        if not all((label, s) in m.index and m.loc[(label, s), "n"] >= 3 for s in SIDES):
            continue
        lo, hi = m.loc[(label, 64)], m.loc[(label, 128)]
        for p in ("fp32", "int8"):
            band = np.hypot(lo[f"band_{p}"], hi[f"band_{p}"])
            rows.append(dict(contrast=label, precision=p, d64=lo[p], d128=hi[p], band128=hi[f"band_{p}"], band_change=band,
                             holds_at_128=bool(np.sign(hi[p]) == np.sign(lo[p]) and abs(hi[p]) > hi[f"band_{p}"]),
                             changes_with_size=bool(abs(hi[p] - lo[p]) > band)))
    return pd.DataFrame(rows)


def fig_resolution(c, figs):
    labels = [label for label, *_ in CONTRASTS if label in set(c.contrast)]
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 0.6 * len(labels) * len(SIDES) + 1.8), sharey=True, layout="constrained")
    ticks = [f"{label}, {s} px" for label in labels for s in SIDES]
    for ax, m in zip(axes, ("fp32", "int8")):
        ax.axvline(0, color="k", lw=0.8)
        for y, t in enumerate(ticks):
            label, s = t.rsplit(", ", 1)
            k = c[(c.contrast == label) & (c.side == int(s.removesuffix(" px")))]
            seeds, mean = k[k.seed != "mean"], k[k.seed == "mean"]
            ax.scatter(seeds[m], np.full(len(seeds), -y) + np.linspace(-0.12, 0.12, len(seeds)) * (len(seeds) > 1), s=22,
                       color=BLUE, zorder=3)
            if len(mean):
                ax.scatter(mean[m], [-y], marker="D", s=55, color=RED, zorder=4)
        ax.set_title(f"Top-1 {m.upper()}: B − A (p.p.)", fontsize=9)
        ax.set_xlabel("← A melhor   ·   B melhor →", fontsize=9)
    axes[0].set_yticks([-y for y in range(len(ticks))], ticks, fontsize=9)
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", ms=5, label="uma seed"),
                        Line2D([], [], marker="D", color=RED, ls="", ms=7, label="média das seeds")],
               loc="outside lower center", ncol=2, fontsize=9)
    fig.suptitle("O custo do kernel depende do tamanho da imagem?\n"
                 "as mesmas imagens do ImageNet (as 200 classes do Tiny ImageNet) a 64 e a 128 px · top-1 no teste", fontsize=11)
    savefig(fig, "01_resolution.png", figs)


def main():
    apply_report_style()
    df = runs()
    if df.empty:
        print("no phase_16 run yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    df.drop(columns="results").sort_values(["side", "net", "seed"]).to_csv(TABLES / "all_runs.csv", index=False, float_format="%.4f")
    c = contrasts(df)
    if c.empty:
        print("no contrast with both nets yet")
        return
    c.to_csv(TABLES / "contrasts.csv", index=False, float_format="%.4f")
    v = verdict(c)
    if len(v):
        v.to_csv(TABLES / "verdict.csv", index=False, float_format="%.4f")
        print(v.round(2).to_string(index=False))
    fig_resolution(c, FIGS)
    print(c[c.seed == "mean"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

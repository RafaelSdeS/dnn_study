"""Phase 17 -- what a MAC buys inside one architecture (docs/logs/PHASE17_LOG.md), an extra study outside Phase 11: the AlexNet
64px layout (conv1 stride 2, two 2x2 pools, GAP + BN) narrowed and widened (phase_17_width_scaling + Phase 11's width
controls), 2x2 and 3x3 at equal MACs on every level, against the layout's other designs (Phase 11 / 13 cells). Phase 11's
figures and tables never read these runs.

    cells.csv             one row per cell of the layout: test top-1 FP32 / INT8, mean over its seeds, n, FP32 min / max, MACs
    ladder.csv            per MAC level of the width curve: 2x2 - 3x3 at equal MACs with the band of that difference, and the
                          gain per doubling of MACs from the level below
    designs.csv           per design: its mean - the width curve at its MACs (NaN outside the curve: never extrapolated), with
                          the band of its n-seed mean
    01_width_scaling.png  top-1 vs MACs (log): the width curve, the alternating 3-2 at three widths, the other designs

    python -m scripts.phase17.width_scaling
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.plotting import BLUE, GREEN, NEUTRAL, TEXT_SECONDARY, apply_report_style
from scripts.analysis.runs import ROOT, RUNS, load
from scripts.analysis.style import savefig

FIGS = ROOT / "results/figures_generated/phase_17_width_scaling"
TABLES = ROOT / "results/phase_17_width_scaling"
PREFIXES = ("phase_11_", "phase_13_", "phase_17_")  # the layout's cells ran in these experiments
LAYOUT = dict(family="alexnet", head="gap", bn=True, stride=2, pool_kernel=2, pool_count=2, input_size=64, pretrained=False)
LADDER = ("k3x3", "k2x2")  # the width curve: these kernels at every width
STEP = 2.25  # MACs between levels (x1.5 in width): 3x3 at width w and 2x2 at 1.5w share a level
BAND = 0.8  # pp: a single-run difference's noise band, AlexNet + BN (PHASE11_LOG); a mean over n seeds: BAND / sqrt(n)
ALT = "kalt3-2"  # drawn at every width, as a curve of its own
DESIGNS = {ALT: "alternada 3-2", "kalt2-3": "alternada 2-3", "k11-2": "conv1 11×11 + 2×2", "k11-3": "conv1 11×11 + 3×3",
           "k11-5-3": "original 11-5-3-3-3", "k5x5": "5×5", "k2x2stacked": "2×2, duas por estágio",
           "k3x3stacked": "3×3, duas por estágio"}  # kernels -> label; at width 1 but the alternating 3-2


def _layout():
    from ml.model_registrations import CELL_FACTORS

    return {k: f for k, f in CELL_FACTORS.items() if all(f.get(c) == x for c, x in LAYOUT.items())}


def _wanted(kernels, width):
    return kernels in LADDER or kernels == ALT or (kernels in DESIGNS and width == 1)


def cells(df):
    f = _layout()
    df = df[df.key.isin(f) & df.fp32.notna()]
    twice = df[df.duplicated(["key", "seed"], keep=False)]
    assert twice.empty, f"a cell's seed ran in two experiments: {twice[['exp', 'key', 'seed']].values.tolist()}"
    c = df.groupby("key").agg(n=("seed", "count"), fp32=("fp32", "mean"), fp32_min=("fp32", "min"), fp32_max=("fp32", "max"),
                              int8=("int8", "mean"), macs=("macs_eff_m", "mean")).reset_index()
    c = c.assign(kernels=c.key.map(lambda k: f[k]["kernels"]), width=c.key.map(lambda k: f[k].get("width", 1.0)))
    return c[[_wanted(k, w) for k, w in zip(c.kernels, c.width)]].sort_values("macs", ignore_index=True)


def ladder(c):
    """One row per MAC level: both kernels' means, their difference and its band, the level's mean (the curve's point) and
    the gain per doubling of MACs from the level below."""
    lad = c[c.kernels.isin(LADDER)].assign(level=lambda x: np.round(np.log(x.macs) / np.log(STEP)).astype(int))
    rows = []
    for level, g in lad.groupby("level"):
        k = g.groupby("kernels")[["fp32", "int8", "n"]].mean()  # one cell per kernel and level in the design
        r = dict(level=level, macs=g.macs.mean(), fp32=g.fp32.mean(), int8=g.int8.mean())
        for kn in LADDER:
            r.update({f"{p}_{kn}": k.loc[kn, p] if kn in k.index else np.nan for p in ("fp32", "int8", "n")})
        r.update(d_fp32=r["fp32_k2x2"] - r["fp32_k3x3"], d_int8=r["int8_k2x2"] - r["int8_k3x3"],
                 band=BAND * np.sqrt((1 / r["n_k2x2"] + 1 / r["n_k3x3"]) / 2))
        r["collapses"] = bool(abs(r["d_fp32"]) <= r["band"]) if np.isfinite(r["d_fp32"]) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["gain_per_doubling"] = out.fp32.diff() / np.log2(out.macs).diff()
    return out


def curve(lad, macs, p="fp32"):
    """The width curve at `macs`: linear in log(MACs) between the level means, NaN outside them."""
    macs = np.asarray(macs, float)
    inside = (macs >= lad.macs.min()) & (macs <= lad.macs.max())
    return np.where(inside, np.interp(np.log(macs), np.log(lad.macs), lad[p]), np.nan)


def designs(c, lad):
    d = c[c.kernels.isin(DESIGNS)].copy()
    d["label"] = d.kernels.map(DESIGNS)
    for p in ("fp32", "int8"):
        d[f"resid_{p}"] = d[p] - curve(lad, d.macs, p)
    d["band"] = BAND / np.sqrt(d.n)
    d["verdict"] = np.select([d.resid_fp32 > d.band, d.resid_fp32 < -d.band, d.resid_fp32.notna()],
                             ["acima", "abaixo", "na curva"], "fora da curva")
    return d


def fig_width(c, lad, d, figs):
    fig, ax = plt.subplots(figsize=(8.9, 5.4), layout="constrained")
    bars = lambda x: [x.fp32 - x.fp32_min, x.fp32_max - x.fp32]  # noqa: E731  seed min-max
    ax.plot(lad.macs, lad.fp32, color=BLUE, lw=1.5, zorder=2)
    for kn, mk, lab in (("k2x2", "o", "2×2"), ("k3x3", "s", "3×3")):
        k = c[c.kernels == kn]
        ax.errorbar(k.macs, k.fp32, yerr=bars(k), fmt=mk, color=BLUE, ms=6, capsize=2, zorder=3,
                    label=f"{lab} em várias larguras")
    a = c[c.kernels == ALT]
    ax.errorbar(a.macs, a.fp32, yerr=bars(a), fmt="D-", color=GREEN, ms=6, capsize=2, zorder=3,
                label="alternada 3-2 em várias larguras")
    o = d[d.kernels != ALT]
    ax.errorbar(o.macs, o.fp32, yerr=bars(o), fmt="o", color=NEUTRAL, ms=6, capsize=2, zorder=3, label="outros desenhos")
    for r in o.itertuples():
        ax.annotate(r.label, (r.macs, r.fp32), xytext=(6, 3), textcoords="offset points", fontsize=8.5, color=TEXT_SECONDARY)
    ticks = [m for m in (25, 50, 100, 200, 400, 800, 1600) if c.macs.min() / 1.5 <= m <= c.macs.max() * 1.5]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{m}M" for m in ticks])
    ax.minorticks_off()
    ax.set_xlim(right=c.macs.max() * 1.8)  # room for the right-most labels
    ax.set_xlabel("MACs por imagem (escala log)")
    ax.set_ylabel("Top-1 FP32 no teste (%)")
    ax.legend(loc="lower center", fontsize=9)  # the one spot the curve and the designs leave empty
    fig.suptitle("O que um MAC compra? AlexNet 64 px, GAP + BN\n"
                 "linha azul = só a largura muda (2×2 e 3×3 nos mesmos MACs) · média das seeds, barra = mín–máx", fontsize=11)
    savefig(fig, "01_width_scaling.png", figs)


def main():
    apply_report_style()
    df = pd.concat([load(*RUNS, prefix=p) for p in PREFIXES], ignore_index=True)
    c = cells(df) if len(df) else df
    if c.empty:
        print("no run of the layout yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    lad, f = ladder(c), _layout()
    d = designs(c, lad)
    c.to_csv(TABLES / "cells.csv", index=False, float_format="%.4f")
    lad.to_csv(TABLES / "ladder.csv", index=False, float_format="%.4f")
    d.to_csv(TABLES / "designs.csv", index=False, float_format="%.4f")
    fig_width(c, lad, d, FIGS)
    print(lad.round(2).to_string(index=False))
    print(d[["key", "n", "macs", "fp32", "resid_fp32", "band", "verdict"]].round(2).to_string(index=False))
    have = dict(zip(c.key, c.n))
    short = sorted(k for k, x in f.items() if _wanted(x["kernels"], x.get("width", 1.0)) and have.get(k, 0) < 3)
    print("below 3 seeds:", *(f"{k} ({have.get(k, 0)})" for k in short), sep="\n  ")


if __name__ == "__main__":
    main()

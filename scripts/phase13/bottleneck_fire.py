"""Phase 13, Stage B -- Bottleneck and Fire units on the stride-1 bodies (docs/logs/PHASE13_LOG.md, "Stage B"), an extra
study outside Phase 11: does replacing every conv of the GAP + BN AlexNet body by a Bottleneck (1x1 -> kxk -> 1x1) or a Fire
unit (1x1 squeeze -> 1x1 || kxk expands) cut the cost without losing accuracy? 12 cells at seed 42: unit (conv / Bottleneck /
Fire) x units per stage (one: beside the 5-conv cell / two: beside `k<k>stacked`) x kernel (3x3 / 2x2), all conv1 stride 1.
The 4 plain bodies are Phase 13's hybrids (or Phase 11's), `k3x3fire` is `alexnet_fire` of `phase_11_families` (same net, layer
for layer); the 7 others are phase_13_bottleneck_fire. Phase 11's figures and tables never read these runs.

    01_bottleneck_fire.png   one panel per units-per-stage; conv / Bottleneck / Fire left to right, 3x3 and 2x2 on the same x
                             (FP32 at seed 42 written beside each, INT8's range from it in the legend, other seeds as small
                             dots), a line through each kernel across the units; under each unit its MACs and Winograd share. Drawn at its printed
                             size (8.9 in wide, printed at 0.80 of it at the article's \textwidth, report/artigo_kernel/artigo_kernel.tex)
    contrasts.csv            every matched pair (one unit swapped, same kernel and units per stage): B - A in FP32 / INT8,
                             params and MACs change in %
    contrasts_by_seed.csv    the same pairs at every seed where both cells ran (a `seed` column; 42 = contrasts.csv)
    all_runs.csv             every run of the cells found (+ winograd_pct: % of the MACs a Winograd engine runs)

Phase 11's conventions: test top-1, INT8 hollow, early-best ring.

    python -m scripts.phase13.bottleneck_fire
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from ml.plotting import apply_report_style
from scripts.phase11.analyze_geometry import ROOT, RUNS, load, savefig
from scripts.phase11.design_figures import KCOLOR, winograd_share
from scripts.phase13.hybrids import GRID, SEEDS_HANDLE, contrasts_by_seed, int8_note

FIGS = ROOT / "results/figures_generated/phase_13_bottleneck_fire"
TABLES = ROOT / "results/phase_13_bottleneck_fire"
UNITS = [("", "conv comum (ref.)"), ("bottleneck", "Bottleneck"), ("fire", "Fire")]
PER_STAGE = [(1, "um bloco por estágio (corpo de 5 convs)"), (2, "dois blocos por estágio")]
FIRE_3X3 = "alexnet_fire"  # = k3x3fire, one unit per stage: read from phase_11_families, never retrained


def cell(k, unit, n):
    """The registered name (ml/model_registrations.py) of the cell: body kernel k, unit ("" = plain conv), n units per stage."""
    if not unit:
        return GRID[(k, False, "stacked" if n == 2 else "", 1)]
    if (k, unit, n) == (3, "fire", 1):
        return FIRE_3X3
    return f"alexnet_k{k}x{k}{unit}{'stacked' if n == 2 else ''}_stride1_2pool2x2_map16_gap_bn"


CELLS = {(k, u, n): cell(k, u, n) for k in (3, 2) for u, _ in UNITS for n, _ in PER_STAGE}
# (label, unit A, unit B): the swap that makes a matched pair
CHANGES = [("conv → Bottleneck", "", "bottleneck"), ("conv → Fire", "", "fire"), ("Bottleneck → Fire", "bottleneck", "fire")]


def runs():
    """Every run of the 12 cells: phase_13_bottleneck_fire, the plain bodies and alexnet_fire."""
    df = pd.concat([load(*RUNS), load(*RUNS, prefix="phase_13_")], ignore_index=True)
    return df[df.key.isin(CELLS.values())] if len(df) else df


def contrasts(s42):
    v = s42.set_index("key")
    rows = []
    for label, ua, ub in CHANGES:
        for (k, u, n), ka in CELLS.items():
            kb = CELLS[(k, ub, n)]
            if u == ua and ka in v.index and kb in v.index:
                A, B = v.loc[ka], v.loc[kb]
                rows.append(dict(factor=label, kernel=f"{k}x{k}", per_stage=n, A=ka, B=kb, fp32_A=A.fp32, fp32_B=B.fp32,
                                 d_fp32=B.fp32 - A.fp32, int8_A=A.int8, int8_B=B.int8, d_int8=B.int8 - A.int8,
                                 params_change_pct=100 * (B.params_eff_m / A.params_eff_m - 1),
                                 macs_change_pct=100 * (B.macs_eff_m / A.macs_eff_m - 1)))
    return pd.DataFrame(rows)


def fig_bottleneck_fire(s42, figs, reps=None):
    """One panel per units per stage; the plain conv (the baseline), Bottleneck and Fire left to right, the 3x3 and 2x2 cells
    on the same x, FP32 at seed 42 written beside each (3x3 left, 2x2 right: the two Fire cells with two units per stage
    nearly coincide), a line through each kernel, MACs and Winograd share under each cell in the kernel's colour; INT8 as a
    legend line, as in hybrids.fig_hybrids. `reps`: the runs at other seeds, small dots on their cell."""
    v = s42.set_index("key")
    extra = {k: g.fp32.tolist() for k, g in reps.groupby("key")} if reps is not None and len(reps) else {}
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.2), sharey=True, layout="constrained")  # printed at \textwidth
    for ax, (n, nlabel) in zip(axes, PER_STAGE):
        under = ax.get_xaxis_transform()  # x in data, y in axes fraction: the cost rows under the ticks
        for row, k in enumerate((3, 2)):
            c, pts = KCOLOR[f"k{k}x{k}"], []
            for ui, (unit, _) in enumerate(UNITS):
                key = CELLS[(k, unit, n)]
                if key not in v.index:
                    continue
                r = v.loc[key]
                pts.append((ui, r.fp32))
                ax.scatter([ui] * len(extra.get(key, [])), extra.get(key, []), s=16, color=c, alpha=0.5, lw=0, zorder=2)
                ax.annotate(f"{r.fp32:.1f}", (ui, r.fp32), xytext=(-8 if k == 3 else 8, 0), textcoords="offset points",
                            ha="right" if k == 3 else "left", va="center", fontsize=8.5, color=c, zorder=4,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.8))
                ax.text(ui, -0.09 - 0.06 * row, f"{r.macs_eff_m:.0f}M" + (f" ({r.winograd_pct:.0f}%)" if pd.notna(r.get("winograd_pct"))
                                                                         else ""),
                        transform=under, ha="center", va="top", fontsize=9, color=c)
            if pts:
                ax.plot(*zip(*pts), color=c, lw=1.4, alpha=0.7, zorder=2)
                ax.scatter(*zip(*pts), s=55, color=c, edgecolors="white", lw=0.8, zorder=3)
        ax.set_xticks(range(len(UNITS)), [u for _, u in UNITS], fontsize=9)
        ax.set_xlim(-0.6, len(UNITS) - 0.4)
        ax.set_title(nlabel, fontsize=10)
    for row, k in enumerate((3, 2)):  # one label per row, in its color: a two-line label read as two rows
        axes[0].text(-0.75, -0.09 - 0.06 * row, f"MACs {k}×{k} (% Winograd)", transform=axes[0].get_xaxis_transform(), ha="right",
                     va="top", fontsize=9, color=KCOLOR[f"k{k}x{k}"])
    axes[0].set_ylabel("Top-1 FP32 no teste (%)")
    handles = [Line2D([], [], marker="o", color=KCOLOR[f"k{k}x{k}"], lw=1.4, ms=7, label=f"corpo {k}×{k}") for k in (3, 2)]
    handles += ([Line2D([], [], **SEEDS_HANDLE)] if extra else []) + [int8_note(v.loc[v.index.intersection(list(CELLS.values()))])]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=9, handletextpad=0.4, title_fontsize=10,
               title="AlexNet 64 px com GAP + BN, primeira camada com stride 1, sem atalho: convs trocadas por blocos Bottleneck ou Fire")
    savefig(fig, "01_bottleneck_fire.png", figs)


def main():
    apply_report_style()
    df = runs()
    if df.empty or not (df.exp == "bottleneck_fire").any():  # load() strips the phase_13_ prefix
        print("no phase_13_bottleneck_fire run yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    df["winograd_pct"] = df.apply(winograd_share, axis=1)  # the article's tab:winograd rule: stride-1 dense 2x2 / 3x3 MACs
    df.drop(columns="results").sort_values(["key", "seed"]).to_csv(TABLES / "all_runs.csv", index=False)
    s42 = df[df.seed == 42]
    c = contrasts(s42)
    c.to_csv(TABLES / "contrasts.csv", index=False)
    contrasts_by_seed(df, contrasts).to_csv(TABLES / "contrasts_by_seed.csv", index=False)
    fig_bottleneck_fire(s42, FIGS, df[df.seed != 42])
    if len(c):
        print(c.groupby("factor", sort=False)[["d_fp32", "d_int8", "params_change_pct", "macs_change_pct"]].agg(["median", "count"]).round(2).to_string())


if __name__ == "__main__":
    main()

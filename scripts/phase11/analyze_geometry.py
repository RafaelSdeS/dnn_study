"""Phase 11 tables + figure 12, from the raw per-run summaries.

Reads every outputs/pcad/phase_11/phase_11_*/<model>/results/*_summary.json -- the live experiments of
configs/experiments/phase_11_*.yaml (seeds 43/44 in the *_seed43/_seed44 ones), never outputs/pcad/archive_* -- and writes
  results/phase_11_kernel_size_comparison/{all_runs,main_grid,kernel_geometry,convergence}.csv, curves.csv.gz
  results/figures_generated/phase_11_kernel_size_comparison/12_quantization_drop_where.png
Runs are picked by their factors (ml/model_registrations.py:CELL_FACTORS, via scripts/analysis/runs.py:frame), never by name.

Figure vocabulary (every Phase 11 figure): "layout original" = torchvision's AlexNet geometry (conv1 stride 4, three
3x3/2 max-pools -> 1x1 map before the classifier at 64x64); "layout 64px" = the adapted one (conv1 stride 2, two 2x2
max-pools -> 8x8 map). Baseline = BASE_KEY, torchvision's AlexNet unadapted (1x1 map) trained from scratch; beside it
HEALTHY_KEY, the same net at a 6x6 map (reference_lines).

    python -m scripts.phase11.analyze_geometry
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import Patch

from ml.plotting import BLUE, RED, TEXT_SECONDARY, apply_report_style
from scripts.analysis.runs import BASE_KEY, CURVE_ID, EARLY_FRAC, ROOT, TABLES, baseline, core, frame, grid_cells, update_curves
from scripts.analysis.stats import REFERENCE_REGIME, band_for, noise_bands
from scripts.analysis.style import GEOMS, K4, cell_label, early_handle, early_hatch, savefig


def main_grid_table(df):
    """The main factorial (kernel x head x BN, 64px layout): mean/SD over the seeds a cell has, and where INT8 loses."""

    d = df[df.key.isin(grid_cells(df).key)]  # grid_cells is seed 42 only; keep every seed of those cells
    return d.groupby(["kernels", "head", "bn"]).agg(
        n_seeds=("seed", "count"), fp32=("fp32", "mean"), fp32_sd=("fp32", "std"), int8=("int8", "mean"), int8_sd=("int8", "std"),
        drop_qat=("drop_qat", "mean"), drop_convert=("drop_convert", "mean"), params_m=("params_m", "first"),
        macs_m=("macs_m", "first"), early_best=("early_best", "any")).reset_index()


def kernel_geometry_table(df):
    """Top-1 of every AlexNet cell without BN or pretraining (FC = AlexNet's head, with Dropout), by kernel x geometry x
    head (seed 42)."""

    d = pd.concat([grid_cells(df, geom=g).assign(geometry=GEOMS[g].replace("\n", " ")) for g in GEOMS])
    d = d[~d.bn]
    return d[["kernels", "geometry", "head", "fp32", "int8", "drop_total", "early_best", "macs_m", "params_m", "key"]]


def fig_convert(df):
    """Where INT8 - FP32 comes from, per main-factorial cell (+ the baseline): QAT training (QAT - FP32), then the
    conversion (INT8 - QAT) stacked on it -- the bars end at INT8 - FP32, negative = loses (figures 11 and 16's sign)."""

    cells = grid_cells(df)
    cells = cells[cells.kernels.isin(K4)].assign(k=lambda c: c.kernels.map(K4.index)).sort_values(["bn", "head", "k"])
    b = baseline(df)
    d = pd.concat([b.to_frame().T, cells]) if b is not None else cells
    if d.empty:
        print("15: no runs yet")
        return
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, r in enumerate(d.itertuples()):
        ax.bar(i, -r.drop_qat, 0.7, color=BLUE, **early_hatch(r.early_best))
        ax.bar(i, -r.drop_convert, 0.7, bottom=-r.drop_qat, color=RED)
    if cells.bn.any():
        first_bn = list(d.key).index(cells[cells.bn].key.iloc[0])
        ax.axvline(first_bn - 0.5, color=TEXT_SECONDARY, lw=1, ls="--")
        for x, txt, ha in [(first_bn - 0.6, "sem BatchNorm ←", "right"), (first_bn - 0.4, "→ com BatchNorm", "left")]:
            ax.text(x, 0.97, txt, transform=ax.get_xaxis_transform(), ha=ha, va="top", fontsize=9, color=TEXT_SECONDARY)
    ax.axhline(0, color="k", lw=0.8)
    if b is not None:
        ax.axvspan(-0.5, 0.5, color="#e6e6e6", zorder=0)  # the baseline's bar, to compare the others against
    ax.margins(y=0.1)  # headroom for the BN labels above the tallest bar
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(["AlexNet sem adaptar\n(referência)" if r.key == BASE_KEY else cell_label(r, skip=("bn",)) for r in d.itertuples()],
                       rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("INT8 − FP32 (p.p.; negativo = perde no INT8)")
    ax.set_title("De onde vem a diferença INT8 − FP32: do treino QAT ou da conversão para INT8 real? (seed 42)\n"
                 "fatorial principal, layout 64px (conv1 stride 2, 2 max-pools 2×2); a barra termina em INT8 − FP32", fontsize=11)
    fig.tight_layout()
    fig.legend(handles=[Patch(color=BLUE, label="QAT − FP32 (treino com fake-quant)"),
                        Patch(color=RED, label="INT8 − QAT (conversão para INT8 real)")]
               + ([early_handle("hatch")] if d.early_best.any() else []),
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9)
    savefig(fig, "12_quantization_drop_where.png")
CONVERGED_PP = 0.5  # fallback threshold until the seed replicates carry test numbers (then noise_band's FP32 value)


def convergence(df, curves: pd.DataFrame, band_pp: float) -> pd.DataFrame:
    """Per run and stage (FP32, QAT) of df, from update_curves' rows. A run counts as converged when its last 20% of
    epochs raised the best validation top-1 by less than band_pp: the cosine schedule has annealed to ~0 there (a fixed
    budget with the LR decayed to zero, Li, Yumer & Ramanan, ICLR 2020), so a longer one would act on a plateau."""
    by_run, rows = dict(list(curves.groupby(CURVE_ID))), []
    for r in df.itertuples():
        for stage in ("fp32", "qat"):
            ep = by_run[r.exp, r.key, stage]
            budget, last = int(ep.budget.iloc[-1]), int(ep.epoch.iloc[-1])
            va = ep.val_acc.tolist()
            best, cut = max(va), int(0.8 * len(va))
            rows.append(dict(
                exp=r.exp, key=r.key, seed=r.seed, stage=stage, budget=budget, complete=last == budget,
                best_val=best, best_epoch=va.index(best) + 1,
                epoch_within_1pp=next(i + 1 for i, v in enumerate(va) if v >= best - 1),
                epoch_within_0p5pp=next(i + 1 for i, v in enumerate(va) if v >= best - 0.5),
                gain_last20pct=best - max(va[:cut]) if cut else float("nan"),
                min_val_loss_epoch=int(ep.epoch.iloc[ep.val_loss.argmin()]), final_train_acc=ep.train_acc.iloc[-1]))
    c = pd.DataFrame(rows)
    if not c.empty:
        c["converged"] = c.complete & (c.gain_last20pct < band_pp)
    return c


def design_status(df) -> pd.DataFrame:
    """One row per planned run -- each experiment x model x seed of the phase_11_*.yaml files -- with the machine it
    ran on and its test top-1, blank while it has not: what ran where (PCAD, nyx) and what is left, in one table."""
    from configs.loader import load_config

    plan = pd.DataFrame([dict(exp=p.stem.removeprefix("phase_11_"), key=m, seed=cfg["seed"])
                         for p in sorted((ROOT / "configs/experiments").glob("phase_11_*.yaml"))
                         for cfg in [load_config(f"experiments/{p.name}")] for m in cfg["models"]])
    status = plan.merge(df[["exp", "key", "seed", "host", "fp32", "qat", "int8"]], on=["exp", "key", "seed"], how="left",
                        indicator=True)
    return status.assign(done=status.pop("_merge").eq("both"))


def main():

    apply_report_style()
    everything = frame(archive=False, everything=True)
    if everything.empty:
        print("no Phase 11 run has a summary yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    everything.drop(columns="results").sort_values(["exp", "key", "seed"]).to_csv(TABLES / "all_runs.csv", index=False)
    status = design_status(everything)
    status.to_csv(TABLES / "design_status.csv", index=False)
    print(f"== design status: {status.done.sum()}/{len(status)} planned runs done "
          f"({status.host.value_counts().to_dict()}); {TABLES / 'design_status.csv'}")
    df = core(everything)
    band = band_for(noise_bands(df), *REFERENCE_REGIME)["fp32"]  # the strictest floor
    band = band if np.isfinite(band) else CONVERGED_PP
    conv = convergence(df, update_curves(everything), band)
    conv.to_csv(TABLES / "convergence.csv", index=False)
    if not conv.empty:
        done = conv[conv.complete]
        print(f"\n== convergence (last 20% of epochs < {band:.2f}pp): {int(done.converged.sum())}/{len(done)} complete runs; "
              f"median best epoch {done.best_epoch.median():.0f}, median last-20% gain {done.gain_last20pct.median():.2f}pp")
        print(done[~done.converged][["exp", "key", "seed", "stage", "best_epoch", "gain_last20pct"]].to_string(index=False))
    early = df[df.early_best]
    if len(early):
        print(f"\n== best FP32 epoch (0-based) before {EARLY_FRAC:.0%} of the budget, marked in the figures: {len(early)} runs")
        print(early[["exp", "key", "seed", "best_ep", "fp32", "qat", "int8"]].to_string(index=False))
    tables = [("main_grid", main_grid_table(df)), ("kernel_geometry", kernel_geometry_table(df))]
    for name, t in tables:
        t.to_csv(TABLES / f"{name}.csv", index=False)
    fig_convert(df)
    pd.set_option("display.width", 200)
    for name, t in tables:
        print(f"\n== {name}\n{t.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()

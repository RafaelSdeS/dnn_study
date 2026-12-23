"""Phase 15 -- distillation on the 2x2 FC nets (docs/logs/PHASE15_LOG.md), an extra study outside Phase 11: does a 3x3 teacher
close the 2x2 FC + BN cell's gap? 12 runs: soft / hard KD x the 2x2 student / the 3x3 self-distillation control x seeds 42-44,
read beside the same two cells undistilled (`phase_11_kernel_head_bn{,_seed43,_seed44}`). Phase 11's figures and tables never
read these runs. 2026-12-11: soft at T = 2 / 8 (`phase_15_kd_soft_t{2,8}`, seed 42 first): kinds soft_t2 / soft_t8 in the
tables, no verdict below 3 seeds, the figure keeps soft and hard.

    gap_closed.csv        per kind and seed: each student undistilled / distilled (test top-1, FP32 and INT8), gain = distilled -
                          undistilled, gap closed = gain(2x2) - gain(3x3); one `mean` row per kind
    verdict.csv           the log's rule (fixed before any number), per kind and precision
    01_distillation.png   one panel per kind: each student without -> with distillation, a thin line per seed, a thick one
                          through the 3-seed means (FP32)

    python -m scripts.phase15.distillation
"""
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from ml.plotting import TEXT_SECONDARY, apply_report_style
from scripts.phase11.analyze_geometry import ROOT, RUNS, load, savefig
from scripts.phase11.design_figures import KCOLOR

FIGS = ROOT / "results/figures_generated/phase_15_distillation"
TABLES = ROOT / "results/phase_15_distillation"
STUDENTS = {"2x2": "alexnet_k2x2_stride2_2pool2x2_map8_fcdrop_bn", "3x3": "alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_bn"}
KINDS = {"soft": "soft (T = 4)", "hard": "hard (classe do professor)"}  # the figure's two panels
BAND = 0.8  # the rule's threshold: 2x the 0.41 pp seed band of these cells (PHASE15_LOG "Rule")


def runs():
    """One row per (kind, seed, student): fp32 / int8 undistilled (Phase 11) and distilled (Phase 15)."""
    ref = load(*RUNS)
    cells = [v.replace("fcdrop", h) for v in STUDENTS.values() for h in ("fcdrop", "gap")]  # soft_gap: the GAP + BN cells
    ref = ref[ref.exp.str.match(r"kernel_head_bn(_seed4[34])?$") & ref.key.isin(cells)].set_index(["key", "seed"])
    kd = load(*RUNS, prefix="phase_15_")
    kd = kd[kd.exp.str.startswith("kd_")]  # not the teachers (phase_15_teacher_nols)
    rows = []
    for r in kd.itertuples():
        base = ref.loc[(r.key, r.seed)]
        rows.append(dict(kind=re.sub(r"^kd_|_seed4[34]$", "", r.exp), seed=r.seed, student=r.key.split("_")[1][1:], fp32_base=base.fp32,
                         fp32_kd=r.fp32, int8_base=base.int8, int8_kd=r.int8))
    return pd.DataFrame(rows)


def gap_closed(df):
    w = df.pivot_table(index=["kind", "seed"], columns="student", values=["fp32_base", "fp32_kd", "int8_base", "int8_kd"])
    w.columns = [f"{v}_{s}" for v, s in w.columns]
    for p in ("fp32", "int8"):
        for s in STUDENTS:
            w[f"{p}_gain_{s}"] = w[f"{p}_kd_{s}"] - w[f"{p}_base_{s}"]
        w[f"{p}_gap_closed"] = w[f"{p}_gain_2x2"] - w[f"{p}_gain_3x3"]
    w = w.reset_index()
    means = w.groupby("kind", as_index=False).mean(numeric_only=True).assign(seed="mean")
    return pd.concat([w, means], ignore_index=True).sort_values(["kind", "seed"], key=lambda c: c.astype(str))


def verdict(g):
    rows = []
    for kind, k in g[g.seed != "mean"].groupby("kind"):
        if len(k) < 3:  # the rule is read at 3 seeds (a T variant at seed 42 alone: gap_closed.csv only)
            continue
        for p in ("fp32", "int8"):
            closed, mean = k[f"{p}_gap_closed"], k[f"{p}_gap_closed"].mean()
            gains = min(k[f"{p}_gain_2x2"].mean(), k[f"{p}_gain_3x3"].mean())
            if abs(mean) > BAND and ((closed > 0).all() or (closed < 0).all()):
                v = "closes part of the 2x2 gap" if mean > 0 else "widens the 2x2 gap"
            elif abs(mean) <= BAND and gains > BAND:  # ponytail: "gains alike" read as both past the same band
                v = f"helps any {'GAP' if 'gap' in kind else 'FC'} net, not the kernel"
            else:
                v = "none resolvable at 3 seeds"
            rows.append(dict(kind=kind, precision=p, mean_gap_closed=mean, same_sign=int(max((closed > 0).sum(), (closed < 0).sum())),
                             mean_gain_2x2=k[f"{p}_gain_2x2"].mean(), mean_gain_3x3=k[f"{p}_gain_3x3"].mean(), verdict=v))
    return pd.DataFrame(rows)


def fig_distillation(g, figs):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.2), sharey=True, layout="constrained")
    for ax, (kind, label) in zip(axes, KINDS.items()):
        k = g[g.kind == kind]
        for s, c in (("2x2", KCOLOR["k2x2"]), ("3x3", KCOLOR["k3x3"])):
            for r in k[k.seed != "mean"].itertuples():
                ax.plot([0, 1], [getattr(r, f"fp32_base_{s}"), getattr(r, f"fp32_kd_{s}")], color=c, lw=0.8, alpha=0.4)
            m = k[k.seed == "mean"].iloc[0]
            y = [m[f"fp32_base_{s}"], m[f"fp32_kd_{s}"]]
            ax.plot([0, 1], y, color=c, lw=2.4, marker="o", ms=7, zorder=3)
            for x, v, ha in ((0, y[0], "right"), (1, y[1], "left")):
                ax.annotate(f"{v:.2f}", (x, v), xytext=(-8 if ha == "right" else 8, 0), textcoords="offset points", ha=ha,
                            va="center", fontsize=9, color=c)
        m = k[k.seed == "mean"].iloc[0]
        if os.environ.get("FIG_MEDIUM") == "slides":  # the slide draws the gap itself: 3x3 - 2x2 before and after, as arrows
            # of the printed values (5.03, as the slides and papers print 3x3 - 2x2); their difference = fp32_gap_closed
            gaps = [round(m[f"fp32_{t}_3x3"], 2) - round(m[f"fp32_{t}_2x2"], 2) for t in ("base", "kd")]
            for x, dx, ha, gap in ((0, 0.1, "left", gaps[0]), (1, -0.1, "right", gaps[1])):
                lo, hi = (m[f"fp32_base_{s}"] + (x + dx) * (m[f"fp32_kd_{s}"] - m[f"fp32_base_{s}"]) for s in ("2x2", "3x3"))
                ax.annotate("", (x + dx, hi), (x + dx, lo), arrowprops=dict(arrowstyle="<->", color=TEXT_SECONDARY, lw=1.2,
                                                                             shrinkA=2, shrinkB=2))
                ax.text(x + 1.6 * dx, (lo + hi) / 2, f"{gap:.2f}", ha=ha, va="center", fontsize=9, color=TEXT_SECONDARY)
            ax.set_title(f"{label}\ndiferença: {gaps[0]:.2f} → {gaps[1]:.2f} p.p.", fontsize=10)
        else:
            ax.set_title(f"{label}\ndiferença fechada: {m.fp32_gap_closed:+.2f} p.p.", fontsize=10)
        ax.set_xticks([0, 1], ["sem destilação", "com destilação"])
        ax.set_xlim(-0.45, 1.45)
    axes[0].set_ylabel("Top-1 FP32 no teste (%)")
    handles = [Line2D([], [], color=KCOLOR["k2x2"], lw=2.4, label="aluno 2×2"),
               Line2D([], [], color=KCOLOR["k3x3"], lw=2.4, label="aluno 3×3 (controle)"),
               Line2D([], [], color=TEXT_SECONDARY, lw=0.8, alpha=0.6, label="cada seed (42, 43, 44)"),
               Line2D([], [], color=TEXT_SECONDARY, lw=2.4, marker="o", label="média das 3 seeds")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, title="AlexNet 64 px com FC + Dropout + BN",
               title_fontsize=9)  # the network in the figure: the English copies drop the suptitle
    fig.suptitle("Destilar de uma 3×3 fecha a diferença do 2×2 com FC?\n"
                 "AlexNet com FC, Dropout e BN; professor: a 3×3 da mesma seed, já treinada\n"
                 "diferença fechada = ganho do aluno 2×2 − ganho do aluno 3×3", fontsize=11)
    savefig(fig, "01_distillation.png", figs)


def main():
    apply_report_style()
    df = runs()
    if df.empty:
        print("no phase_15 run yet")
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    g = gap_closed(df)
    g.to_csv(TABLES / "gap_closed.csv", index=False, float_format="%.4f")
    v = verdict(g)
    v.to_csv(TABLES / "verdict.csv", index=False, float_format="%.4f")
    if (df[df.kind.isin(KINDS)].groupby("kind").size() == 6).all():  # the figure needs both students at every seed
        fig_distillation(g, FIGS)
    print(g[["kind", "seed", "fp32_gain_2x2", "fp32_gain_3x3", "fp32_gap_closed", "int8_gap_closed"]].round(2).to_string(index=False))
    print(v.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

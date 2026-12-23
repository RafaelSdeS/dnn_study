"""Phase 11 -- isolate one factor at a time: paired contrasts (A -> B, everything else identical).

The pairs are every matched pair of the design's cells (ml/model_registrations.py:CELL_FACTORS, the phase_11_*.yaml
models): two cells equal in all factors but one -- plus the few family contrasts the cell grid can't express
(FAMILY_CONTRASTS). Where seeds 42/43/44 exist for both runs the delta is per seed (paired); otherwise it is a single
seed-42 pair. The grey band is the noise floor: 2*sqrt(2)*pooled seed-to-seed SD of the replicated cells (a single-seed
delta inside it is not distinguishable from re-drawing the seed). "layout original" / "layout 64px" are defined in
scripts/phase11/analyze_geometry.py's docstring.

    04..10_*.png, 23_input_224.png  one figure per factor: FP32 top-1 of A and B, baseline line, B - A in FP32 and INT8 below
    11_factorial_matched_pairs.png  every matched pair of the contrasts with >= MIN_PAIRS pairs: the FP32 / INT8 deltas, their
                                    median and its bootstrap CI
    21_kernel_rank_critical_difference.png  the 4 kernels' mean rank over the AlexNet configurations that have all four,
                                            beside the table of positions per configuration it averages -- without BN
                                            and with BN apart (2026-10-26)

The old figures 12 (one row per pair: ~100 rows with every matched pair) and 13 (interactions) are retired: 11 summarizes
every pair with the noise band, 14/15 (scripts/phase11/design_figures.py) show kernel x head x BN and kernel x geometry.
Numbered 01-19 without gaps since 2026-10-14 (docs/logs/PHASE11_LOG.md "Figures renumbered").

    python -m scripts.phase11.factor_effects
"""
import math
import re
import textwrap
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from configs.loader import load_config
from ml.plotting import BLUE, GREEN, GRID, NEUTRAL, PURPLE, RED, TEXT_PRIMARY, TEXT_SECONDARY, apply_report_style
from ml.reporting import holm, mcnemar_p, wilson_ci
from scripts.phase11.analyze_geometry import (BASE_KEY, BASE_LABEL, EARLY_LABEL, EARLY_SHORT, LAYOUTS, REGIME_LABEL, RESNET_BASE, TABLES,
                                              VGG_BASE, band_for, early_handle, early_ring, noise_bands, pair_band,
                                              reference_handles, reference_lines, savefig)
from scripts.phase11.design_figures import FLABEL, K4, KCOLOR, KLABEL, cell_label, frame

COMP = "Compensação (profundidade e blocos)"
PRE = "Pré-treino ImageNet (não → sim)"
POOL = "Pooling (3 max-pools 3×3 → 2 max-pools 2×2)"
PAIR_COLOR = {"alexnet": BLUE, "vgg16": GREEN, "resnet18": PURPLE}  # figure 11: a dot's color is its network (2026-12-12)
A_COLOR, B_COLOR = BLUE, RED  # A and B in every factor figure (report palette, vivid like figures 01-03); the legend names each, never a kernel
# the factor figures' rows: one family per row, each with its own reference net's line (the families compare to AlexNet)
FAMILY_ROWS = [("alexnet", (BASE_KEY, BASE_LABEL)), ("família", (BASE_KEY, BASE_LABEL)), ("vgg16", VGG_BASE),
               ("resnet18", RESNET_BASE)]
FACTOR_FIG = {"Classificador (FC + Dropout → GAP)": "04_head_fc_vs_gap.png", "Stride da conv1 (4 → 2)": "05_conv1_stride.png",
              POOL: "06_pooling.png", "Dropout (0 → 0,5)": "07_dropout.png", PRE: "08_pretraining.png",
              "BatchNorm (sem → com)": "09_batchnorm.png", COMP: "10_compensation_block.png",
              "Entrada (64 → 224 px)": "23_input_224.png"}  # Kernel: figures 01-03 (VGG kernel blocks: design_figures 24)
FACTOR_NOTE = {PRE: "o pré-treino aqui segue a receita única (lr 0,01), que apaga quase todo ele; "
                    "com fine-tuning de verdade (lr 1e-3 / 1e-4): Phase 12, figura 02"}

# The factors a matched pair holds fixed. pooling = '<n>pool<k>x<k>' (count and window always change together here);
# map_side follows from kernels + geometry + input_size, so it is not a pairing key; input_size (64, or 224 for the
# phase_11_input224 cells) keeps every other contrast within one input size.
FACTORS = ["family", "kernels", "stride", "pooling", "head", "bn", "dropout", "pretrained", "input_size"]
# (factor, level a, level b, label): delta = b - a over every pair of cells equal in all other factors. A level may be a
# {column: value} dict when the factor moves two columns: the head contrast is GAP vs the reference nets' FC head, which
# has Dropout (2026-10-07) -- a GAP head has none, so head and dropout change together
FC_HEAD, GAP_HEAD = {"head": "fc", "dropout": True}, {"head": "gap", "dropout": False}
PAIRS = [("kernels", "k11-5-3", "k3x3", "Kernel 11-5-3-3-3 → 3×3"), ("kernels", "k3x3", "k2x2", "Kernel 3×3 → 2×2"),
         ("kernels", "k11-5-3", "k2x2", "Kernel 11-5-3-3-3 → 2×2"), ("kernels", "k3x3", "kalt3-2", "Kernel 3×3 → alternado 3-2"),
         ("kernels", "k3x3", "k3x3stacked", "3×3 → dois 3×3 por estágio"),
         ("kernels", "k2x2", "k2x2stacked", "2×2 → dois 2×2 por estágio"),
         # the large-stem block (phase_11_large_stem.yaml): AlexNet's 11x11 conv1 kept, a 3x3 / 2x2 body
         ("kernels", "k3x3", "k11-3", "Conv1 3×3 → 11×11, corpo 3×3"), ("kernels", "k2x2", "k11-2", "Conv1 2×2 → 11×11, corpo 2×2"),
         ("kernels", "k11-3", "k11-5-3", "Conv2 3×3 → 5×5, conv1 11×11"),
         ("kernels", "k11-3", "k11-2", "Corpo 3×3 → 2×2, conv1 11×11 mantida"),
         ("head", FC_HEAD, GAP_HEAD, "Classificador FC (+ Dropout) → GAP"), ("bn", False, True, "BatchNorm não → sim"),
         ("stride", 4, 2, "Stride da conv1 4 → 2"), ("pooling", "3pool3x3", "2pool2x2", "3 max-pools 3×3 → 2 max-pools 2×2"),
         ("dropout", False, True, "Dropout 0 → 0,5 (só classificador FC)"), ("pretrained", False, True, "Pré-treino ImageNet"),
         # the input-size block (phase_11_input224.yaml): the same net fed Tiny ImageNet enlarged to 224x224
         ("input_size", 64, 224, "Entrada 64 → 224 px (ampliada)"),
         # ResNet-18 (phase_11_resnet_kernel_stem.yaml): its own kernels are k7-3 (7x7 stem, 3x3 blocks); stem and blocks
         # apart through k7-2; the deep stems (ResNet-C) are a depth compensation, like stacked
         ("kernels", "k7-3", "k3x3", "Kernel 7-3 (ResNet) → 3×3"), ("kernels", "k7-3", "k2x2", "Kernel 7-3 (ResNet) → 2×2"),
         ("kernels", "k7-3", "k7-2", "Kernel blocos 3×3 → 2×2, conv1 7×7 mantida"),
         ("kernels", "k7-2", "k2x2", "Kernel conv1 7×7 → 2×2, blocos 2×2"),
         ("kernels", "k3x3deepstem", "k2x2deepstem", "Kernel 3×3 → 2×2, conv1 profunda"),
         ("kernels", "k3x3", "k3x3deepstem", "Conv1 3×3 → três 3×3 (ResNet-C)"),
         ("kernels", "k2x2", "k2x2deepstem", "Conv1 2×2 → três 2×2")]
FIGURE_OF = {"head": "Classificador (FC + Dropout → GAP)", "stride": "Stride da conv1 (4 → 2)", "pooling": POOL, "dropout": "Dropout (0 → 0,5)",
             "pretrained": PRE, "bn": "BatchNorm (sem → com)",
             "input_size": "Entrada (64 → 224 px)"}
K3_GAP_BN = "alexnet_k3x3_stride2_2pool2x2_map8_gap_bn"
FAMILY_CONTRASTS = [  # (factor, label, A, B, note): what the cell grid can't express. † = a second variable changes too
    (COMP, "64px · 3×3 + BN + GAP → Bottleneck", K3_GAP_BN, "alexnet_bottleneck", ""),
    (COMP, "64px · 3×3 + BN + GAP → Fire†", K3_GAP_BN, "alexnet_fire", "o Fire usa conv1 stride 1 (mapas 16×16)"),
    (PRE, "MobileNetV2 (pré-treinada)", "mobilenetv2_scratch", "mobilenetv2", ""),
]


def with_pooling(cells):
    return cells.assign(pooling=cells.pool_count.astype(int).astype(str) + "pool" + cells.pool_kernel.astype(int).astype(str)
                        + "x" + cells.pool_kernel.astype(int).astype(str))


def design_cells():
    """Every cell the phase_11_*.yaml files train (trained yet or not), with its factors."""
    from pathlib import Path
    from ml.model_registrations import CELL_FACTORS

    models = {m for p in (Path(__file__).resolve().parents[2] / "configs/experiments").glob("phase_11_*.yaml")
              for m in load_config(f"experiments/{p.name}")["models"]}
    cells = pd.DataFrame([{"cell": k, **f} for k, f in CELL_FACTORS.items() if k in models])
    # the controls (width-scaled nets, k5x5) share every FACTORS value with a design cell: out of the pairing, as in core()
    width = cells["width"].fillna(1.0) if "width" in cells else 1.0  # no control cell in the yamls yet: no column
    return with_pooling(cells[(width == 1.0) & (cells.kernels != "k5x5")])


def pairs_of(cells):
    """Every (a, b) of cells equal in all FACTORS but the one(s) a PAIRS entry varies; the other columns of a and b come
    along with _a / _b suffixes, the shared factors as plain columns."""
    # the VGG kernel blocks (phase_11_vgg_kernel_blocks.yaml): VGG16's 3x3 -> each one-kernel-per-block pattern
    blocks = [("kernels", "k3x3", k, f"Kernel 3×3 → blocos {k.removeprefix('kblocks')}")
              for k in sorted(set(cells.kernels.dropna())) if k.startswith("kblocks")]
    out = []
    for f, a, b, label in PAIRS + blocks:
        a, b = (lv if isinstance(lv, dict) else {f: lv} for lv in (a, b))
        others = [x for x in FACTORS if x not in a]
        side = lambda lv: cells[np.logical_and.reduce([cells[c] == v for c, v in lv.items()])].set_index(others)  # noqa: E731
        j = side(a).join(side(b), lsuffix="_a", rsuffix="_b", how="inner")
        out.append(j.reset_index().assign(factor=f, contrast=label))
    return pd.concat(out, ignore_index=True)


def contrast_list():
    """(factor, label, A, B, note) for every matched pair of the design, then the family contrasts."""
    from ml.model_registrations import CELL_FACTORS

    rows = []
    for r in pairs_of(design_cells()).itertuples():
        context = cell_label(CELL_FACTORS[r.cell_a], skip=(r.factor,) + (("dropout",) if r.factor == "head" else ()))
        if r.factor == "kernels":
            depth = "stacked" in r.cell_b or ("deepstem" in r.cell_b and "deepstem" not in r.cell_a)  # one conv -> several
            factor = COMP if depth else "Kernel"
            label = f"{r.contrast.removeprefix('Kernel ')} · {context}"
        else:
            factor, label = FIGURE_OF[r.factor], context
        rows.append((factor, label, r.cell_a, r.cell_b, ""))
    return rows + FAMILY_CONTRASTS


@lru_cache(maxsize=None)  # each run is in many contrasts
def _test_hits(results, key, stage):
    """Per-image top-1 hits on the held-out test set, or None if the run did not write its test logits."""
    p = results / f"{key}_{stage}_test_logits.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["logits"].argmax(1) == z["labels"]


def _pair_stats(idx, a, b):
    """Seed-42 McNemar p-value (Dietterich 1998) of A vs B on the same test images, FP32 and INT8, plus each side's
    95% Wilson interval -- the test-set sampling error; the seed band covers the training noise."""
    out = {}
    for stage in ("fp32", "int8"):
        ha, hb = (_test_hits(idx.loc[(k, 42), "results"], k, stage) for k in (a, b))
        if ha is None or hb is None:
            continue
        out[f"p_{stage}"] = mcnemar_p(ha, hb)
        for side, h in (("A", ha), ("B", hb)):
            lo, hi = wilson_ci(int(h.sum()), len(h))
            out[f"{stage}_{side}_ci95"] = f"{100 * lo:.1f}–{100 * hi:.1f}"
    return out


def contrasts(df, bands=None):
    """One row per contrast both of whose runs have finished (a pending pair is left out until then); with bands
    (analyze_geometry.noise_bands), the noise band its single-seed difference is judged by (band_fp32 / band_int8)."""
    idx = df.set_index(["key", "seed"])
    assert idx.index.is_unique, idx.index[idx.index.duplicated()]
    rows = []
    for factor, label, a, b, note in contrast_list():
        seeds = sorted({s for k, s in idx.index if k == a} & {s for k, s in idx.index if k == b})
        if 42 not in seeds:
            continue
        va, vb = ({c: np.array([idx.loc[(k, s), c] for s in seeds]) for c in ["fp32", "int8", "macs_eff_m", "params_eff_m"]} for k in (a, b))
        d = {c: vb[c] - va[c] for c in va}
        rows.append(dict(
            factor=factor, contrast=label, A=a, B=b, family=idx.loc[(a, 42), "family"], n_seeds=len(seeds), **_pair_stats(idx, a, b),
            **{f"early_{side}": any(idx.loc[(k, s), "early_best"] for s in seeds) for side, k in (("A", a), ("B", b))},
            d_fp32=d["fp32"].mean(), d_fp32_seeds=" / ".join(f"{x:+.2f}" for x in d["fp32"]),
            d_int8=d["int8"].mean(), d_int8_seeds=" / ".join(f"{x:+.2f}" for x in d["int8"]),
            **{f"{c}_{side}": v[c].mean() for side, v in [("A", va), ("B", vb)] for c in ["fp32", "int8"]},
            macs_change_pct=100 * (vb["macs_eff_m"][0] / va["macs_eff_m"][0] - 1),  # effective cost (analyze_geometry.load)
            params_change_pct=100 * (vb["params_eff_m"][0] / va["params_eff_m"][0] - 1), note=note,
            **({f"band_{c}": v for c, v in pair_band(*(band_for(bands, *idx.loc[(k, 42), ["family", "bn"]]) for k in (a, b))).items()}
               if bands is not None else {})))
    t = pd.DataFrame(rows)
    for stage in ("fp32", "int8"):  # many tests in one table: family-wise correction (Holm 1979)
        if f"p_{stage}" in t:
            t[f"p_{stage}_holm"] = holm(t[f"p_{stage}"].tolist())
    return t


def wrap_dots(s, width=24):
    """Break a ' · '-joined label between its terms (textwrap cut 'alternado 3-2 · 2 | pools 2×2'), each line ending in
    ' ·' when another term follows; a term longer than width alone breaks at its spaces (figure 10's '3×3 → dois 3×3
    empilhados por estágio' ran into its neighbours)."""
    lines = []
    for term in s.split(" · "):
        if lines and len(lines[-1]) + 3 + len(term) <= width:
            lines[-1] += " · " + term
        else:
            if lines:
                lines[-1] += " ·"
            lines += textwrap.wrap(term, width)
    return "\n".join(lines)


def family_rows(g, per_row=8):
    """(rows of contrasts, reference net) per family in FAMILY_ROWS order; a family's contrasts split into balanced rows
    (8 -> 4 + 4, not 6 + 2)."""
    out = []
    for fam, base in FAMILY_ROWS:
        f = g[g.family == fam]
        if len(f):
            k = math.ceil(len(f) / math.ceil(len(f) / per_row))
            out += [(f.iloc[i:i + k], base) for i in range(0, len(f), k)]
    return out


def fig_factor(t, df, factor):
    """FP32 top-1 of A and B for every contrast of one factor (A_COLOR, B_COLOR), one family per row with its own
    reference net's line; under each group B - A in FP32 and INT8, * where a side's best FP32 epoch came early (its INT8 is
    QAT's extra training). No INT8 bars (2026-10-24): INT8 tracks FP32 but for the starred pairs, and four bars a group
    made figure 04 four rows tall; the INT8 levels are 01-03 / 14's. The legend names A and B from the factor's '(a → b)'."""
    g = t[t.factor == factor]
    if g.empty:
        print(f"{FACTOR_FIG[factor]}: no finished pair yet")
        return
    rows = family_rows(g)
    width = max(len(chunk) for chunk, _ in rows)
    # ~1 in a group: figure 05 prints at \textwidth in the article, drawn near that size
    fig, axes = plt.subplots(len(rows), 1, figsize=(max(6.0, 1.0 * width + 0.9), 3.4 * len(rows) + 1.2), squeeze=False,
                             sharey=True, layout="constrained")
    w = 0.36
    value = dict(ha="center", va="bottom", fontsize=9, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
    star = lambda r: "*" * bool(r.early_A or r.early_B)  # noqa: E731
    for ax, (chunk, base) in zip(axes[:, 0], rows):
        for i, r in enumerate(chunk.itertuples()):
            for j, (side, c) in enumerate([("A", A_COLOR), ("B", B_COLOR)]):
                fp32 = getattr(r, f"fp32_{side}")
                ax.bar(i + (j - 0.5) * w, fp32, w, color=c, edgecolor="white")
                ax.text(i + (j - 0.5) * w, fp32 + 0.4, f"{fp32:.1f}", **value)
        ax.set_xticks(range(len(chunk)))
        ax.set_xticklabels([wrap_dots(r.contrast, 12) + f"\nFP32 {r.d_fp32:+.1f}"
                            + (f"\nINT8 {r.d_int8:+.1f}{star(r)}" if pd.notna(r.d_int8) else "")
                            + (f"\n{r.n_seeds} seeds" if r.n_seeds > 1 else "") for r in chunk.itertuples()], fontsize=9)
        ax.set_xlim(-0.6, width - 0.4)  # same bar width in every row
        ax.set_ylabel("Top-1 FP32 (%)")
        ax.margins(y=0.08)
        reference_lines(ax, df, *base, text=None)  # named in the legend: text beside the axes cost width
    notes = {}
    for r in g.itertuples():
        if r.note:
            notes.setdefault(r.note, []).append(r.contrast)
    layouts = [v for k, v in LAYOUTS.items() if g.contrast.str.contains(k).any()]
    fig.suptitle(f"{factor}: cada grupo são duas redes iguais exceto por este fator; sob o grupo, B − A (p.p.)\n"
                 "barras = top-1 FP32 no conjunto de teste · seed 42 (média das seeds onde replicada)"
                 + "".join(f"\n{s}" for s in layouts)
                 + (f"\n{FACTOR_NOTE[factor]}" if factor in FACTOR_NOTE else "")
                 + "".join(f"\nnota — {'; '.join(cs)}: {note}" for note, cs in notes.items()), fontsize=11)
    m = re.fullmatch(r"(.+) \((.+) → (.+)\)", factor)
    a, b = (f"{m[1]}: {m[2]}", f"{m[1]}: {m[3]}") if m else ("antes", "depois")
    star_note = [Line2D([], [], ls="", label="* no INT8 = " + EARLY_LABEL)] if (g.early_A | g.early_B).any() else []
    refs = {h.get_label(): h for _, base in rows for h in reference_handles(df, *base)}
    fig.legend(handles=[Patch(color=A_COLOR, label=f"A = {a}"), Patch(color=B_COLOR, label=f"B = {b}")] + star_note + list(refs.values()),
               loc="outside lower center", ncol=2, fontsize=9, handlelength=1.5)
    savefig(fig, FACTOR_FIG[factor])


METRICS = ["fp32", "int8", "dqat"]  # dqat = INT8 - FP32, the report's ΔQAT (negative = loses under INT8)


def factorial_cells(df):
    """Seed-42 table, one row per trained cell of CELL_FACTORS (AlexNet and VGG grids + stacked)."""
    from ml.model_registrations import CELL_FACTORS

    runs = df[(df.seed == 42) & df.key.isin(CELL_FACTORS)]
    assert runs.key.is_unique, runs.key[runs.key.duplicated()]
    if runs.empty:
        return pd.DataFrame()
    cells = with_pooling(pd.DataFrame([{"cell": r.key, **CELL_FACTORS[r.key], "fp32": r.fp32, "int8": r.int8, "early_best": r.early_best,
                                        "params_m": r.params_eff_m, "macs_m": r.macs_eff_m} for r in runs.itertuples()]))  # effective cost
    cells["dqat"] = cells.int8 - cells.fp32
    return cells


def matched_pairs(cells):
    j = pairs_of(cells)
    bn_a, bn_b = ((j[f"bn_{s}"].fillna(j["bn"]) if "bn" in j else j[f"bn_{s}"]) if f"bn_{s}" in j else j["bn"] for s in "ab")
    return pd.DataFrame({"factor": j.factor, "contrast": j.contrast, "cell_a": j.cell_a, "cell_b": j.cell_b,
                         "family": j.family, "bn_a": bn_a, "bn_b": bn_b,
                         **{m: j[f"{m}_b"] - j[f"{m}_a"] for m in METRICS}, "early": j.early_best_a.astype(bool) | j.early_best_b.astype(bool),
                         "macs_pct": 100 * (j.macs_m_b / j.macs_m_a - 1), "params_pct": 100 * (j.params_m_b / j.params_m_a - 1)})


def bootstrap_median_ci(v, n_boot=10_000):
    """95% percentile-bootstrap interval of the median (Efron & Tibshirani 1993), fixed RNG so reruns match. Each
    matched pair holds every other factor fixed, so the spread over pairs is the effect's spread over the rest of the
    design -- the replication an unreplicated factorial has."""
    if len(v) < 2:
        return np.nan, np.nan
    meds = np.median(np.random.default_rng(0).choice(np.asarray(v), (n_boot, len(v))), axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def summarize_pairs(pairs):
    """Per contrast: n pairs, median/IQR of each Δ with a bootstrap 95% CI of the median, and in how many pairs b beat a
    (the 'in k of n configurations' line). int8_clean_*: the INT8 median without the pairs that hold an early-best cell,
    whose INT8 is QAT's extra training (the article's factor table, 2026-11-11 review)."""
    rows = []
    for (f, label), g in pairs.groupby(["factor", "contrast"], sort=False):
        row = dict(factor=f, contrast=label, n_pairs=len(g), macs_pct=g.macs_pct.median(), params_pct=g.params_pct.median())
        for m in METRICS:
            v = g[m].dropna()
            lo, hi = bootstrap_median_ci(v)
            row.update({f"{m}_n": len(v), f"{m}_median": v.median(), f"{m}_q25": v.quantile(0.25), f"{m}_q75": v.quantile(0.75),
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi, f"{m}_n_positive": int((v > 0).sum())})
        clean = g.loc[~g.early.astype(bool), "int8"].dropna()
        row.update(int8_clean_n=len(clean), int8_clean_median=clean.median())
        rows.append(row)
    return pd.DataFrame(rows)


MIN_PAIRS = 2  # the article's factor figure (2026-11-11: it replaced the factor table); with 2 pairs no CI, the dots are the pairs


def fig_matched_pairs(pairs, summary, n_cells):
    """FP32 and INT8 only: the INT8 - FP32 change of each net is figures 12/16's. Each pair is judged by its own two cells'
    seed band (band_<m>: hollow = inside it), so no grey spans -- three regimes' spans overlapped into an unreadable
    background. An INT8 pair with an early-best cell is ringed and left out of the INT8 median and CI (QAT's extra training,
    not quantization: summarize_pairs' int8_clean_*). Only the contrasts with MIN_PAIRS pairs, kernels above a thin line,
    the other factors below; beside the INT8 panel, the pairs and the median MACs / parameter change -- the columns of the
    article's old factor table. Every contrast stays in factorial_pair_summary.csv."""
    summary = summary[summary.n_pairs >= MIN_PAIRS]
    summary = pd.concat([summary[summary.factor == "kernels"], summary[summary.factor != "kernels"]])
    n_other = int((summary.factor != "kernels").sum())
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 0.26 * len(summary) + 1.4), sharey=True, layout="constrained")  # \textwidth
    y = {c: i for i, c in enumerate(summary.contrast[::-1])}
    for ax, m in zip(axes, ["fp32", "int8"]):
        ax.axvline(0, color="k", lw=0.8)
        if 0 < n_other < len(summary):
            ax.axhline(n_other - 0.5, color=NEUTRAL, lw=0.8)  # kernels above, the other factors below
        for s in summary.itertuples():
            v = pairs[pairs.contrast == s.contrast][m].dropna()
            if v.empty:
                continue
            yy = y[s.contrast] + np.random.default_rng(0).uniform(-0.18, 0.18, len(v))
            inside = (v.abs() < pairs.loc[v.index, f"band_{m}"]).to_numpy() if f"band_{m}" in pairs else np.zeros(len(v), bool)
            early = pairs.loc[v.index, "early"].to_numpy() & (m == "int8")
            c = pairs.loc[v.index, "family"].map(lambda f: PAIR_COLOR.get(f, BLUE)).to_numpy()
            ax.scatter(v[~inside], yy[~inside], s=16, color=c[~inside])
            ax.scatter(v[inside], yy[inside], s=12, facecolors="none", edgecolors=c[inside], lw=0.9)
            early_ring(ax, v[early], yy[early], s=60)  # the one early-best mark of every scatter figure
            clean = v[~early]
            ax.scatter(clean.median(), y[s.contrast], marker="D", s=50, zorder=3, color=RED)
            if len(clean) > 2:  # with 2 the bootstrap CI is the two pairs themselves, already drawn
                ax.hlines(y[s.contrast], *bootstrap_median_ci(clean), color=RED, lw=2, zorder=2)
        ax.set_title(f"Top-1 {m.upper()}: B − A (p.p.)", fontsize=9)
        ax.set_xlabel("← A melhor   ·   B melhor →", fontsize=9)
    axes[0].text(0, 1.0, "fator trocado: A → B", transform=axes[0].transAxes, ha="right", va="bottom", fontsize=9, weight="bold")
    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels(list(y), fontsize=9)
    pct = lambda x: f"{x:+.0f}%" if round(x) else "0%"  # noqa: E731
    for x, head, col in [(1.13, "pares", lambda s: str(s.n_pairs)), (1.38, "MACs", lambda s: pct(s.macs_pct)),
                         (1.64, "parâm.", lambda s: pct(s.params_pct))]:  # right-aligned columns in axes fractions
        axes[1].text(x, 1.0, head, transform=axes[1].transAxes, ha="right", va="bottom", fontsize=9, weight="bold")
        for s in summary.itertuples():
            axes[1].text(x, y[s.contrast], col(s), transform=axes[1].get_yaxis_transform(), ha="right", va="center", fontsize=9)
    handles = [Line2D([], [], marker="o", color=c, ls="", ms=5, label=f"par {FLABEL[f]}")
               for f, c in PAIR_COLOR.items() if f in set(pairs.family)]
    handles.append(Line2D([], [], marker="D", color=RED, ls="-", ms=7, label="mediana (barra: IC 95%)"))
    if pairs.filter(like="band_").notna().any().any():
        handles.append(Line2D([], [], marker="o", ls="", ms=5, mfc="none", mec=TEXT_SECONDARY, label="dentro do ruído entre seeds"))
    if pairs.early.any():
        handles.append(early_handle("ring", EARLY_SHORT))
    fig.legend(handles=handles, loc="outside lower center", ncol=math.ceil(len(handles) / 2), fontsize=9)
    fig.suptitle("Efeito de trocar um fator de cada vez (A → B, todo o resto igual)\n"
                 f"cada ponto = um par de redes, valor = B − A · seed 42\n"
                 f"contrastes com ≥ {MIN_PAIRS} pares (com 2, sem IC) · INT8: mediana sem os pares com anel", fontsize=11)
    savefig(fig, "11_factorial_matched_pairs.png")


MIN_FRIEDMAN = 3  # configurations: with 2, Friedman / Nemenyi can't separate 4 kernels (the CD spans the whole axis)


def kernel_ranks(cells, metric, bn):
    """The AlexNet configurations of one BN regime that trained all four kernels (configuration x kernel top-1) and each
    kernel's mean rank over them (1 = most accurate); None while there is none. One regime at a time (2026-10-26): pooled,
    the 7 no-BN configurations outvoted the 2 with BN, and 11-5-3-3-3 'won overall' where it only wins without BN."""
    from scipy.stats import rankdata

    if cells.empty:
        return None
    c = cells[(cells.family == "alexnet") & cells.kernels.isin(K4) & (cells.bn.astype(bool) == bn)]
    t = c.pivot_table(index=[f for f in FACTORS if f not in ("family", "kernels")], columns="kernels", values=metric)
    t = t.reindex(columns=K4).dropna()
    return (t, dict(zip(K4, np.array([rankdata(-row) for row in t.to_numpy()]).mean(0)))) if len(t) else None


def critical_difference(t):
    """Demšar (2006) over a kernel_ranks table (each configuration a block, the other factors fixed): Friedman's p and
    Nemenyi's critical difference at alpha 0.05."""
    from scipy.stats import friedmanchisquare, studentized_range

    k, n = len(K4), len(t)
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    return friedmanchisquare(*t.to_numpy().T).pvalue, cd


def rank_table(ax, t, rank, title, rows_full=None):
    """What one diagram averages: each kernel's position (top-1 %) per configuration, the 1st place filled with its
    kernel's colour, and the mean position (= the diagram's dot) as the last row. rows_full: the configuration count of
    the tallest table beside it, so both share one row height (a 2-configuration table stretched to the full height)."""
    pos = t.rank(axis=1, ascending=False)
    rows = []
    for i in t.index:
        f = dict(zip(t.index.names, i))
        rows.append(cell_label({**f, "family": "alexnet", "pool_count": f["pooling"][0], "pool_kernel": f["pooling"][-1]},
                               skip=("kernels", "bn")))
    text = [[f"{pos.at[i, k]:g}º ({t.at[i, k]:.1f})" for k in K4] for i in t.index] + [[f"{rank[k]:.2f}" for k in K4]]
    fill = [[to_rgba(KCOLOR[k], 0.85 if pos.at[i, k] == 1 else 0) for k in K4] for i in t.index] + [["white"] * len(K4)]
    h = (len(t) + 2) / (max(rows_full or 0, len(t)) + 2)
    tb = ax.table(cellText=text, cellColours=fill, rowLabels=rows + ["posição média" + " (= a bolinha)" * (len(t) >= MIN_FRIEDMAN)],
                  colLabels=[KLABEL[k] for k in K4], colWidths=[0.13] * len(K4), rowLoc="left", cellLoc="center",
                  bbox=[0, 1 - h, 1, h])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0 and c >= 0:
            cell.get_text().set(color=KCOLOR[K4[c]], weight="bold")
        if r == len(t) + 1:
            cell.get_text().set_weight("bold")
    ax.set_title(title, fontsize=10)


def fig_critical_difference(cells):
    """Critical-difference diagrams (Demšar 2006), FP32 and INT8, one BN regime at a time (kernel_ranks): without BN the
    kernels on a mean-rank axis, a black bar joining the ones Nemenyi cannot tell apart, beside it the table of positions
    it averages (rank_table); with BN only that table while it has fewer than MIN_FRIEDMAN configurations."""
    # empty columns 2 and 4 (inches, roughly): a table's row labels print left of its axes, over whatever sits there
    fig, axes = plt.subplots(2, 5, figsize=(24, 7), gridspec_kw={"width_ratios": [5.5, 3.9, 6.5, 2.7, 5.0], "wspace": 0, "hspace": 0.5})
    for (ax, _, tab, _, tab_bn), m in zip(axes, ["fp32", "int8"]):
        for a in fig.axes:
            a.axis("off")
        ax.set(xlim=(0.6, len(K4) + 0.4), ylim=(-1.45, 0.95))
        res, res_bn = kernel_ranks(cells, m, bn=False), kernel_ranks(cells, m, bn=True)
        n_full = max(len(r[0]) for r in (res, res_bn) if r) if res or res_bn else 0
        if res_bn:
            t_bn, rank_bn = res_bn
            tested = len(t_bn) >= MIN_FRIEDMAN
            rank_table(tab_bn, t_bn, rank_bn, f"{m.upper()} com BN: posição de cada kernel em cada configuração\n"
                       + ("" if tested else f"{len(t_bn)} configurações: poucas para o teste de Friedman, só as posições"), n_full)
        if res is None or len(res[0]) < MIN_FRIEDMAN:
            ax.text(0.5, 0.5, f"{m.upper()} sem BN: pendente", transform=ax.transAxes, ha="center", color=NEUTRAL, fontsize=12)
            continue
        t, rank = res
        p, cd = critical_difference(t)
        ax.hlines(0, 1, len(K4), color=TEXT_PRIMARY, lw=1.2)
        for i in range(1, len(K4) + 1):
            ax.vlines(i, 0, 0.08, color=TEXT_PRIMARY, lw=1.2)
            ax.text(i, 0.13, str(i), ha="center", va="bottom", fontsize=9)
        ax.text(0.95, 0.13, "melhor", ha="right", va="bottom", fontsize=9, color=NEUTRAL)
        ax.hlines(0.6, 1, 1 + cd, color=TEXT_PRIMARY, lw=2)  # the CD as a length on the rank axis
        ax.text(1 + cd / 2, 0.66, f"diferença crítica = {cd:.2f}", ha="center", va="bottom", fontsize=9)
        order = sorted(K4, key=rank.get)
        cliques = []  # maximal runs of rank-ordered kernels spanning less than the CD
        for i in range(len(order)):
            j = max(jj for jj in range(i, len(order)) if rank[order[jj]] - rank[order[i]] < cd)
            if j > i and not any(a <= i and j <= b for a, b in cliques):
                cliques.append((i, j))
        for h, (i, j) in enumerate(cliques):
            ax.hlines(-0.18 - 0.14 * h, rank[order[i]] - 0.03, rank[order[j]] + 0.03, color=TEXT_PRIMARY, lw=4)
        for n, kk in enumerate(order):
            x, y = rank[kk], -0.85 - 0.35 * (n % 2)  # alternate rows: close ranks don't print over each other
            ax.scatter(x, 0, s=90, color=KCOLOR[kk], zorder=3)
            ax.plot([x, x], [0, y + 0.12], color=KCOLOR[kk], lw=1)
            ax.text(x, y, f"{KLABEL[kk]} ({x:.2f})", ha="center", va="top", fontsize=10, color=KCOLOR[kk], weight="bold", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))  # over the other kernels' leader lines
        ax.set_title(f"{m.upper()} sem BN: posição média em {len(t)} configurações · Friedman "
                     + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}"), fontsize=10)
        rank_table(tab, t, rank, f"{m.upper()} sem BN: de onde vem a média, posição de cada kernel (top-1 %)\n"
                   "célula colorida = 1º lugar naquela configuração", n_full)
        print(f"21 {m} no BN: mean ranks {({KLABEL[k]: round(v, 2) for k, v in rank.items()})}, CD {cd:.2f}, Friedman p {p:.4f}, "
              f"configurations:\n{t.round(2).to_string()}")
    fig.suptitle("Que kernel fica à frente depende do regime de treino: posição de cada kernel (1 = mais acurado) nas configurações\n"
                 "do AlexNet em que os quatro foram treinados, sem BN e com BN em separado; sem BN, kernels ligados por uma barra preta\n"
                 "não se distinguem (Friedman + Nemenyi, α = 0,05; Demšar 2006) · seed 42 · top-1 no conjunto de teste", fontsize=11, y=1.06)
    savefig(fig, "21_kernel_rank_critical_difference.png")


def main():
    apply_report_style()
    df = frame()
    if df.empty:
        print("no Phase 11 run has a summary yet")
        return
    bands = noise_bands(df)  # one floor per regime; no seed band of its own for the INT8 - FP32 difference (dqat)
    t = contrasts(frame(everything=True), bands)  # everything: the 224 and kblocks runs are outside core()
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / "factor_effects.csv", index=False)
    print("noise bands (pp):", {REGIME_LABEL.get(r, r): {k: round(v, 2) for k, v in b.items()} for r, b in bands.items()})
    if not t.empty:
        for factor in FACTOR_FIG:
            fig_factor(t, df, factor)
        pd.set_option("display.width", 250, "display.max_colwidth", 45)
        print(t[["factor", "contrast", "n_seeds", "d_fp32", "d_int8", "macs_change_pct", "params_change_pct"]].round(2).to_string(index=False))

    cells = factorial_cells(df)
    fig_critical_difference(cells)
    pairs = matched_pairs(cells) if len(cells) else pd.DataFrame()
    if pairs.empty:
        print("14: no finished matched pair yet")
        return
    for m in ("fp32", "int8"):
        pairs[f"band_{m}"] = [pair_band(band_for(bands, f, a), band_for(bands, f, b))[m]
                              for f, a, b in zip(pairs.family, pairs.bn_a, pairs.bn_b)]
    summary = summarize_pairs(pairs)
    cells.to_csv(TABLES / "factorial_cells.csv", index=False)
    pairs.to_csv(TABLES / "factorial_pairs.csv", index=False)
    summary.to_csv(TABLES / "factorial_pair_summary.csv", index=False)
    fig_matched_pairs(pairs, summary, len(cells))
    print(f"\n{len(cells)} factorial cells trained (seed 42)")
    print(summary[["contrast", "n_pairs", "fp32_median", "fp32_n_positive", "int8_n", "int8_median", "dqat_median", "dqat_n_positive",
                   "macs_pct"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

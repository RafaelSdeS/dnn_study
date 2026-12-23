"""The talk's closing figure (presentation/2026-12_fases_11-14, 2026-12-10), drawn here because no phase owns it. The talk's other
figures are the phase scripts' own, resized by scripts/analysis/slide_copies.py.

    python -m scripts.slides
"""
import re
from pathlib import Path

from scripts.analysis.language import comma_decimals
from scripts.analysis.runs import frame, seed42
from scripts.analysis.slide_copies import DPI, MIN_PT, PAD
from scripts.papers.macros import BUILDERS


SUMMARY = Path(__file__).resolve().parents[1] / "results/figures_generated_slides/resumo/01_resumo.png"
SUMMARY_X = (-7.5, 11)  # p.p.; a row past the left end gets an arrow at it and its value beside


def summary(out=SUMMARY):
    """The talk's closing figure, drawn at its slide size: every effect the slides before it give, in p.p. of top-1, one row
    each under its question. The numbers are the papers' macros as the slides print them (scripts/papers/macros.py), plus
    figure 16's median INT8 - FP32 (seed 42, early-best runs left out, as its note says)."""
    import matplotlib.pyplot as plt

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style

    v = {n: float(t.replace("$-$", "-").replace("$+$", "").replace("{,}", ""))
         for b in BUILDERS.values() for n, t in b() if re.fullmatch(r"(\$[-+]\$)?[\d.{},]+", t)}
    q = seed42(frame()).dropna(subset=["fp32", "int8"])
    q = q[~q.early_best]
    rows = [("1 · Quanto se perde de 3×3 a 2×2?", None),  # every row of block 1 against 3x3, as the distillation row
            ("AlexNet com GAP", -v["gapTwoBelowThree"]),
            ("AlexNet com FC", -v["fcGapTwoThree"]),
            ("VGG16 e ResNet-18 (GAP)", (-v["gapCostHi"], -v["gapCostLo"])),
            ("2 · Dá para recuperar?", None),
            ("stride da conv1 4 → 2", v["medStride"]),
            ("BN", v["medBN"]),
            ("destilar da 3×3 (com FC)", v["kdSoftClosed"]),
            ("rede 2×2 final − VGG16", v["bestPlainFP"] - v["vggFP"]),
            ("3 · A acurácia se mantém no hardware?", None),
            ("INT8 comum (CPU)", (q.int8 - q.fp32).median()),
            ("F(2,3), corte pelo máximo", v["medTwo"]),
            ("F(4,3), corte pelos dados", v["medFourC"]),
            ("F(6,3), corte pelos dados", v["medSixC"])]  # the cut the circuit uses; the max cut's -40 is slide 12's
    lo, hi = SUMMARY_X
    apply_report_style()
    fig, ax = plt.subplots(figsize=(5.38, 2.65), layout="constrained")
    ys = list(range(len(rows)))[::-1]
    for y, (label, x) in zip(ys, rows):
        if x is None:  # a question: its title across the row
            ax.text(lo + 0.2, y, label, fontsize=MIN_PT, fontweight="bold", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6))  # over the zero line
            continue
        if isinstance(x, tuple):  # a range over nets: both ends
            ax.plot(x, [y, y], color=BLUE, lw=1.2)
            ax.scatter(x, [y, y], s=22, color=BLUE, zorder=3)
            ax.text(min(x) - 0.3, y, f"{min(x):.1f} a {max(x):.1f}", fontsize=MIN_PT, ha="right", va="center")
        elif x < lo:  # past the axis: an arrow at its end, no stem
            ax.scatter(lo + 0.2, y, s=30, marker="<", color=BLUE, zorder=3)
            ax.text(lo + 0.7, y, f"{x:.1f}", fontsize=MIN_PT, ha="left", va="center")
        else:
            ax.plot([0, x], [y, y], color=BLUE, lw=1.2)
            ax.scatter(x, y, s=22, color=BLUE, zorder=3)
            ax.text(x + (0.3 if x >= 0 else -0.3), y, f"{x:+.1f}", fontsize=MIN_PT, ha="left" if x >= 0 else "right", va="center")
    ax.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_yticks([y for y, (_, x) in zip(ys, rows) if x is not None])
    ax.set_yticklabels([label for label, x in rows if x is not None])
    ax.tick_params(axis="y", length=0, labelsize=MIN_PT)
    ax.tick_params(axis="x", labelsize=MIN_PT)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("efeito no top-1 (p.p.; bloco 3: mediana das redes)", fontsize=MIN_PT)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    comma_decimals(fig)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=PAD)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    summary()

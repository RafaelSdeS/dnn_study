"""Big-screen copies of the talk's figures (presentation/2026-12_fases_11-14, 2026-12-10): with FIG_MEDIUM=slides in the
environment, the shared savefig (scripts/phase11/analyze_geometry.py) hands every figure here. A figure the slides use is
redrawn at the size it is printed on the slide (included at its natural size: one figure point = one slide point), loses its
suptitle (the frame title carries it), gets no text under MIN_PT and the shorter labels a slide's width holds (SHORT; what
they drop is the frame title's, the note's or the speaker's), and goes to results/figures_generated_slides/<phase>/; any
other is skipped. Printed on a slide, the article's figures had 4-5 pt labels.

    FIG_MEDIUM=slides python -m scripts.phase11.design_figures    # and phase13.hybrids, phase14.winograd_numerics, phase15.distillation
    python -m scripts.slides                                      # the closing summary (summary(), drawn here)
"""
import re
from pathlib import Path

from matplotlib.text import Text

MIN_PT = 9  # the slides' body text is 12 pt, their notes 11
DPI = 300   # a 1080p screen shows the 16 cm slide at ~300 px per inch
PAD = 0.05  # inches of white around the figure (savefig's 0.1 takes 10 pt of a slide's height)
SLIDE_FIGS = {  # name -> (width, height) in inches as printed on the slide (\textwidth = 5.51 in, below the title ~2.6 in)
    "26_kernel_controls.png": (5.38, 2.4),  # bbox_inches="tight" adds ~0.12 in to the width
    "01_distillation.png": (5.38, 2.25),
    "02_caminho.png": (5.38, 2.25),
    "16_quantization_robustness.png": (5.38, 2.4),
    "02_f63_placement.png": (5.4, 2.37),
}
SHORT = {  # name -> [(text, slide text)], applied in order as plain substrings; "" drops a text
    "26_kernel_controls.png": [("(a) mesmo custo: o kernel ou a capacidade?", "(a) mesmos MACs"),
                               ("(b) kernel maior em todas as convoluções", "(b) kernel maior"),
                               ("liga as médias FP32: (a) mesmos MACs, (b) 2×2 → 3×3 → 5×5", "liga as médias"),
                               ("média FP32 das seeds", "média FP32"), (" (uma seed por ponto)", ", cada seed"),
                               ("canais ×", "canais\n×"), ("M MACs", "M"), ("AlexNet 64 px com GAP + BN", "")],
    "02_caminho.png": [("Da AlexNet original à melhor rede, um fator por vez\n(média das seeds; entre parênteses, o ganho do passo em p.p.)", ""),
                       ("passo · MACs por imagem (custo efetivo)", ""), ("VGG16 3×3 (GAP + BN): ", "VGG16: "),
                       ("\n(melhor época FP32 antes de 80% do treino)", ""), ("AlexNet original\nsem adaptar", "AlexNet\noriginal"), ("stride da\nconv1 → 1", "conv1\nstride 1"),
                       ("\n(3 seeds)", ""), (" (3 seeds)", "")],  # the paper's seed counts (2026-12-13): the slide marks only 1 seed
    "01_distillation.png": [("Top-1 FP32 no teste (%)", "Top-1 FP32 (%)"), ("aluno 3×3 (controle)", "aluno 3×3, destilado de si mesmo")],
    "16_quantization_robustness.png": [("\nnegativo = perde no INT8", "")],
    "02_f63_placement.png": [("entrada → saída", ""), ("top-1 no teste (%)", ""), ("exata (FP32)", "exata"), (" (19 convs)", ""), (" (10 convs)", "")],
}


def _relegend(fig, extra=(), **kw):
    """The figure's legend redrawn with `kw` (matplotlib cannot change it in place), plus `extra` (handle, label) pairs."""
    leg = fig.legends[0]
    handles, labels = leg.legend_handles, [t.get_text() for t in leg.texts]
    kw = {"loc": "outside lower center", "frameon": leg.get_frame_on(), "fontsize": MIN_PT, **kw}
    leg.remove()
    fig.legend(handles + [h for h, _ in extra], labels + [label for _, label in extra], **kw)


def _fix(fig, name):
    """What only one figure needs on a slide."""
    ax = fig.axes[0]
    if name == "26_kernel_controls.png":  # the legend in one row: the panels keep the height; room above the top seeds
        _relegend(fig, ncols=4, frameon=False, handlelength=1.5, handletextpad=0.5, columnspacing=1.2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.15 * (hi - lo))
    elif name == "01_distillation.png":  # 4 columns are wider than the slide
        _relegend(fig, ncols=2)
    elif name == "02_caminho.png":  # the legend in the empty lower right, one row; room above for the step labels
        leg = ax.get_legend()
        ax.legend(leg.legend_handles, [t.get_text() for t in leg.texts], loc="lower right", ncols=3, fontsize=MIN_PT)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 4)
    elif name == "02_f63_placement.png":  # 10 rows in a slide's height: thick bars, their values on them and no x ticks;
        from matplotlib.lines import Line2D  # the legend says what the bars and the dashed line are
        from matplotlib.patches import Patch

        from ml.plotting import BLUE, TEXT_SECONDARY

        for a in fig.axes:
            if a.patches:  # the bar panels
                a.set_xticks([])
                for b in a.patches:
                    b.set_y(b.get_y() + b.get_height() / 2 - 0.42)
                    b.set_height(0.84)
        _relegend(fig, [(Patch(color=BLUE), "top-1 (%)"), (Line2D([], [], color=TEXT_SECONDARY, lw=1, ls="--"), "FP32")],
                  ncols=6, handlelength=1.2, handletextpad=0.4, columnspacing=1.0)
    elif name == "16_quantization_robustness.png":  # above the runs and clear of the top-left one
        ax.get_legend().set_bbox_to_anchor((0.6, 1.0), transform=ax.transAxes)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 1)


SUMMARY = Path(__file__).resolve().parents[1] / "results/figures_generated_slides/resumo/01_resumo.png"
SUMMARY_X = (-7.5, 11)  # p.p.; a row past the left end gets an arrow at it and its value beside


def summary(out=SUMMARY):
    """The talk's closing figure, drawn at its slide size: every effect the slides before it give, in p.p. of top-1, one row
    each under its question. The numbers are the papers' macros as the slides print them (scripts/papers/macros.py), plus
    figure 16's median INT8 - FP32 (seed 42, early-best runs left out, as its note says)."""
    import matplotlib.pyplot as plt

    from ml.plotting import BLUE, TEXT_SECONDARY, apply_report_style
    from scripts.papers.macros import kernel, recovery, winograd
    from scripts.phase11.analyze_geometry import comma_decimals
    from scripts.phase11.design_figures import frame, seed42

    v = {n: float(t.replace("$-$", "-").replace("$+$", "").replace("{,}", ""))
         for b in (kernel, recovery, winograd) for n, t in b() if re.fullmatch(r"(\$[-+]\$)?[\d.{},]+", t)}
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


def slides(fig, name, figs):
    """Resize `fig` in place for its slide; return the slides' directory, or None when no slide uses it."""
    if name not in SLIDE_FIGS:
        return None
    from scripts.phase11.analyze_geometry import _Comma

    if getattr(fig, "_suptitle", None):
        fig._suptitle.remove()
        fig._suptitle = None

    def short(s):
        for long, brief in SHORT.get(name, []):
            s = s.replace(long, brief)
        return s

    for ax in fig.axes:  # tick labels are redrawn from their formatters: shortened there
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(_Comma(axis.get_major_formatter(), short))
    for t in fig.findobj(Text):
        t.set_text(short(t.get_text()))
    _fix(fig, name)
    fig.set_size_inches(*SLIDE_FIGS[name])
    fig.canvas.draw()  # tick labels exist only once drawn
    for t in fig.findobj(Text):
        t.set_fontsize(max(t.get_fontsize(), MIN_PT))
    return Path(str(figs).replace("figures_generated", "figures_generated_slides"))


if __name__ == "__main__":
    summary()

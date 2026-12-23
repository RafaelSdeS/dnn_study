"""Big-screen copies of the talk's figures (presentation/2026-12_fases_11-14, 2026-12-10): with FIG_MEDIUM=slides in the
environment, scripts/analysis/style.py:savefig hands every figure here. A figure the slides use is redrawn at the size it is
printed on the slide (included at its natural size: one figure point = one slide point), loses its suptitle (the frame title
carries it), gets no text under MIN_PT and the shorter labels a slide's width holds (SHORT; what they drop is the frame title's,
the note's or the speaker's), and goes to results/figures_generated_slides/<phase>/; any other is skipped. Printed on a slide,
the article's figures had 4-5 pt labels.

    FIG_MEDIUM=slides python -m scripts.phase11.design_figures    # and phase13.hybrids, phase14.winograd_numerics, phase15.distillation
"""
from pathlib import Path

from matplotlib.text import Text

from scripts.analysis.language import _Comma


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


def slides(fig, name, figs):
    """Resize `fig` in place for its slide; return the slides' directory, or None when no slide uses it."""
    if name not in SLIDE_FIGS:
        return None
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

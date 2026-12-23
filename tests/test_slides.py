"""The talk's big-screen figures (scripts/analysis/slide_copies.py): FIG_MEDIUM=slides redraws a slide's figure at its printed size into
figures_generated_slides, with no text under MIN_PT and no suptitle, and skips a figure no slide uses."""
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.use("Agg")


def _fig():
    fig, ax = plt.subplots(figsize=(8.9, 4.2), layout="constrained")
    ax.plot([0, 1], [45.6, 50.2], label="aluno 2×2")
    ax.set_xticks([0, 1], ["sem destilação", "com destilação"], fontsize=7)
    ax.legend(fontsize=6)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.suptitle("Destilar de uma 3×3 fecha a diferença?")
    return fig


def test_slide_copy_and_skip(tmp_path, monkeypatch):
    from scripts.analysis.style import savefig
    from scripts.analysis.slide_copies import DPI, MIN_PT, SLIDE_FIGS

    monkeypatch.setenv("FIG_MEDIUM", "slides")
    pt = tmp_path / "figures_generated" / "phase_15_distillation"
    fig = _fig()
    savefig(fig, "01_distillation.png", pt)
    out = tmp_path / "figures_generated_slides/phase_15_distillation/01_distillation.png"
    assert out.exists() and not pt.exists()  # the article's copy is never touched
    assert fig._suptitle is None
    assert min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()) >= MIN_PT
    w, _ = Image.open(out).size
    assert w / DPI <= SLIDE_FIGS["01_distillation.png"][0] + 0.15  # printed within the slide's width
    savefig(_fig(), "99_not_on_a_slide.png", pt)
    assert not (tmp_path / "figures_generated_slides/phase_15_distillation/99_not_on_a_slide.png").exists()

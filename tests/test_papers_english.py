"""The papers' English figures (scripts/papers/english.py): FIG_LANG=en translates a paper's figure into figures_generated_en and
drops its suptitle, skips a figure no paper uses, and refuses one left with Portuguese in it."""
import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")


def _fig(label):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label=label)
    ax.set_ylabel("Top-1 no teste (%)")
    ax.legend()
    fig.suptitle("Destilar de uma 3×3 fecha a diferença?")
    return fig


def test_translates_and_skips(tmp_path, monkeypatch):
    from scripts.phase11.analyze_geometry import savefig

    monkeypatch.setenv("FIG_LANG", "en")
    pt = tmp_path / "figures_generated" / "phase_15_distillation"
    savefig(_fig("aluno 2×2, diferença fechada: -0,5 p.p."), "01_distillation.png", pt)
    assert (tmp_path / "figures_generated_en/phase_15_distillation/01_distillation.png").exists()
    assert not pt.exists()  # the pt-BR copy is never touched
    savefig(_fig("anything"), "99_not_in_a_paper.png", pt)
    assert not (tmp_path / "figures_generated_en/phase_15_distillation/99_not_in_a_paper.png").exists()


def test_refuses_portuguese(tmp_path, monkeypatch):
    from scripts.papers.english import english, translate

    assert translate("aluno 2×2, diferença fechada: -0,5 p.p.") == "2×2 student, gap closed: −0.5 pp"
    assert translate("F(2,3): -0,5") == "F(2,3): −0.5"  # the comma of F(m,r) is no decimal comma
    monkeypatch.setenv("FIG_LANG", "en")
    with pytest.raises(ValueError, match="untranslated"):
        english(_fig("rede sem tradução"), "01_distillation.png", tmp_path)

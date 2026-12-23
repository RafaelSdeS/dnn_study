"""LaTeX number macros of the three papers (docs/plans/PAPERS_PLAN.md, 2026-12-06), in the accelerator group's pattern
(~/Documents/Winograd-FPGA/scripts/avaliacao_redes/macros_iscas.py): no result number in a paper is typed by hand; each is a
\\newcommand computed in kernel.py, recovery.py or winograd.py, beside this file, from the tracked results tables (results/*.csv)
and, where no table holds it, from the runs' own summaries under outputs/. A paper's main.tex does \\input{numbers}. The
2026-12-15 talk's slides took the papers' own macros (2026-12-08); the talk was given, so its numbers.tex is frozen as last built
(user, 2026-12-19) and no longer built here. A macro the slides use still counts as used (check()).

    python -m scripts.papers.macros                          # self-test: every macro a paper uses is defined, names are valid
    python -m scripts.papers.macros --build --paper kernel   # writes report/paper_kernel_cost/numbers.tex
    python -m scripts.papers.macros --check                  # fails if a numbers.tex differs from what the data give now
"""
import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

from scripts.papers.kernel import kernel
from scripts.papers.recovery import recovery
from scripts.papers.winograd import winograd

ROOT = Path(__file__).resolve().parents[2]
PAPERS = {"kernel": "paper_kernel_cost", "recovery": "paper_recovery", "winograd": "paper_winograd_fpga"}
SLIDES = ROOT / "presentation" / "2026-12_fases_11-14"
TEX = {p: ROOT / "report" / d / "main.tex" for p, d in PAPERS.items()} | {"slides": SLIDES / "slides.tex"}
NAME = re.compile(r"^[A-Za-z]+$")


def _names(tex):
    """The \\commands a .tex file uses."""
    return set(re.findall(r"\\([A-Za-z]+)", tex.read_text()))


BUILDERS = {"kernel": kernel, "recovery": recovery, "winograd": winograd}


def render(paper, pairs):
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lines = [f"% Do not edit by hand: `python -m scripts.papers.macros --build --paper {paper}` @ {head}",
             "% (results/*.csv and the runs' summaries; scripts/papers/macros.py says which number comes from where)"]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v in pairs]
    return "\n".join(lines) + "\n"


def check(paper, pairs):
    """Valid, unique names, each one used by the paper or the slides (LaTeX itself refuses a macro the .tex uses and
    numbers.tex lacks)."""
    names = [n for n, _ in pairs]
    assert all(NAME.match(n) and not n.startswith("end") for n in names), [n for n in names if not NAME.match(n) or n.startswith("end")]  # \newcommand refuses \end...
    assert len(names) == len(set(names)), {n for n in names if names.count(n) > 1}
    used = _names(TEX[paper]) | _names(TEX["slides"])
    assert not set(names) - used, f"{paper}: built but never used: {sorted(set(names) - used)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true", help="fail if a numbers.tex differs from what the data give now")
    ap.add_argument("--paper", choices=sorted(BUILDERS))
    a = ap.parse_args()
    stale = []
    for paper in [a.paper] if a.paper else sorted(BUILDERS):
        pairs = BUILDERS[paper]()
        check(paper, pairs)
        out, now = TEX[paper].with_name("numbers.tex"), render(paper, pairs)
        # the first line carries the commit the numbers last moved at: alone, it is no difference
        diff = list(difflib.unified_diff(out.read_text().splitlines()[1:] if out.exists() else [], now.splitlines()[1:],
                                         str(out.relative_to(ROOT)), "the data now", lineterm="", n=0))
        if a.build:
            if diff:
                out.write_text(now)
            print(f"{'wrote' if diff else 'unchanged'} {out.relative_to(ROOT)} ({len(pairs)} macros)")
        elif a.check:
            print("\n".join(diff) if diff else f"{paper}: {len(pairs)} macros, numbers.tex up to date")
            stale += [paper] if diff else []
        else:
            print(f"{paper}: {len(pairs)} macros OK")
    if stale:
        sys.exit(f"stale numbers.tex: {', '.join(stale)} -- rebuild with --build")


if __name__ == "__main__":
    main()

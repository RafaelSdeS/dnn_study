"""Every repository path that a living document or the code cites exists. History is not read: dated logs, closed plans, the yaml
of a run.
A removed file is cited as `<commit>:<path>` (`git show` opens it), a file of the sibling repo as `Winograd-FPGA/<path>`."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "CLAUDE.md", "TODO.md", "docs/REFERENCE.md", "docs/REPRODUCE.md", "docs/PHASE7_GUIDE.md",
        "docs/plans/BEST_MODELS.md", "docs/plans/MODELS.md", "docs/plans/PAPERS_PLAN.md"]
CITED = re.compile(r"(?<![\w/.:~$}*>-])((?:ml|models|configs|scripts|tests|docs|notebooks|results|report|presentation)/(?:[\w-]+/)*[\w.-]*[\w-]"
                   r"\.(?:py|sh|sbatch|md|yaml|tex|pdf|csv\.gz|csv|ipynb|json|png))(?![\w*{<-])")


def test_cited_paths_exist():
    tracked = set(subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n"))
    code = [f for f in tracked if re.match(r"(ml|models|configs|scripts|tests)/(?!experiments/)", f) and f.endswith((".py", ".sh", ".sbatch", ".yaml"))]
    missing = {f"{f}:{i}: {m}" for f in DOCS + code if (ROOT / f).exists()
               for i, line in enumerate((ROOT / f).read_text().split("\n"), 1) for m in CITED.findall(line)
               if m not in tracked and not (ROOT / m).exists()}
    assert not missing, "\n".join(sorted(missing))

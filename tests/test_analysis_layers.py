"""Who may import whom among the analyses: scripts/analysis/ imports no other script, and a phase's script only scripts/analysis/ and
its own phase -- so redrawing one phase never runs another's code."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(path):
    for n in ast.walk(ast.parse(path.read_text())):
        for m in [n.module] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []:
            if m.startswith("scripts."):
                yield m.split(".")[1]


def test_analyses_import_only_the_shared_code():
    files = [*ROOT.glob("scripts/analysis/*.py"), *ROOT.glob("scripts/phase1[1-7]/*.py")]
    assert len(files) > 20
    bad = [f"{p.relative_to(ROOT)} imports scripts.{m}" for p in files for m in _imports(p) if m not in ("analysis", p.parent.name)]
    assert not bad, bad

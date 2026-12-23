"""Phase 13's mixed-kernels tables on a fake run tree: every body's four kernel sets found, and the log's rule on the means."""
import pandas as pd

from tests.test_phase11_figures import _fake_runs

SEEDS = ("", "_seed43", "_seed44")


def test_tables(tmp_path, monkeypatch):
    from scripts.phase13 import mixed_kernels as mk

    runs = tmp_path / "runs"
    monkeypatch.setattr(mk, "RUNS", (runs,))
    monkeypatch.setattr(mk, "TABLES", tmp_path / "tables")
    _fake_runs(runs, lambda e, m: True)
    mk.main()  # no phase_13_mixed_kernels run: says so, writes nothing
    assert not (tmp_path / "tables").exists()
    _fake_runs(runs, lambda e, m: True, [f"phase_13_{e}{s}" for e in ("hybrids", "mixed_kernels") for s in SEEDS])
    mk.main()
    c = pd.read_csv(tmp_path / "tables" / "cells.csv")
    assert c.groupby("body").kernels.agg(set).to_dict() == {b: set(mk.KERNELS) for b in mk.BODIES}
    assert (c.n == 3).all()
    assert len(pd.read_csv(tmp_path / "tables" / "contrasts.csv")) == len(mk.BODIES) * len(mk.PAIRS)


def test_rule():
    from scripts.phase13.mixed_kernels import contrasts

    c = pd.DataFrame([dict(body="AlexNet GAP", kernels=k, n=n, fp32=f, int8=f, macs=1.0)
                      for k, n, f in (("k3x3", 3, 50.0), ("k2x2", 2, 48.0), ("kalt3-2", 3, 50.4), ("kalt2-3", 3, 49.9))])
    v = contrasts(c).set_index(["A", "B"]).verdict_fp32.to_dict()
    assert v == {("kalt3-2", "kalt2-3"): "B abaixo", ("k3x3", "kalt3-2"): "empate", ("k2x2", "kalt3-2"): "menos de 3 seeds",
                 ("k3x3", "kalt2-3"): "empate", ("k2x2", "kalt2-3"): "menos de 3 seeds"}

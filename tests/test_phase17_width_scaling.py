"""Phase 17: the width curve and each design's distance to it (scripts/phase17/width_scaling.py), on a hand-made table and on a
fake run tree."""
import matplotlib
import numpy as np
import pandas as pd

from tests.test_phase11_figures import _fake_runs

matplotlib.use("Agg")


def test_ladder_curve_and_residuals():
    from scripts.phase17.width_scaling import designs, ladder

    mid = np.sqrt(100.5 * 225)  # half-way, in log(MACs), between the two levels
    c = pd.DataFrame([dict(key="a", kernels="k3x3", width=1.0, n=3, fp32=50.0, int8=50.0, macs=100.0),
                      dict(key="b", kernels="k2x2", width=1.5, n=3, fp32=50.4, int8=50.0, macs=101.0),  # same level as a
                      dict(key="c", kernels="k3x3", width=1.5, n=3, fp32=52.0, int8=52.0, macs=225.0),
                      dict(key="d", kernels="k2x2", width=2.25, n=3, fp32=51.0, int8=51.0, macs=225.0),
                      dict(key="e", kernels="kalt3-2", width=1.0, n=3, fp32=52.0, int8=51.0, macs=mid),
                      dict(key="f", kernels="k5x5", width=1.0, n=1, fp32=40.0, int8=40.0, macs=1000.0)])  # past the curve
    lad = ladder(c)
    assert lad.level.tolist() == [6, 7] and np.allclose(lad.macs, [100.5, 225]) and np.allclose(lad.fp32, [50.2, 51.5])
    assert np.isclose(lad.d_fp32[0], 0.4) and lad.collapses[0]  # |0.4| <= 0.8 / sqrt(3)
    assert np.isclose(lad.d_fp32[1], -1.0) and not lad.collapses[1]
    assert np.isclose(lad.gain_per_doubling[1], 1.3 / np.log2(225 / 100.5))
    d = designs(c, lad).set_index("key")
    assert np.isclose(d.loc["e", "resid_fp32"], 52.0 - 50.85) and d.loc["e", "verdict"] == "acima"
    assert np.isclose(d.loc["e", "resid_int8"], 51.0 - (50.0 + 51.5) / 2)
    assert np.isnan(d.loc["f", "resid_fp32"]) and d.loc["f", "verdict"] == "fora da curva"  # never extrapolated


def test_main_writes_tables_and_figure(tmp_path, monkeypatch):
    from scripts.phase17 import width_scaling as w

    runs = tmp_path / "runs"
    _fake_runs(runs, lambda e, m: True, ["phase_17_width_scaling", "phase_11_kernel_controls", "phase_11_kernel_head_bn"])
    for name, value in [("RUNS", (runs,)), ("FIGS", tmp_path / "figs"), ("TABLES", tmp_path / "tables")]:
        monkeypatch.setattr(w, name, value)
    w.main()
    cells = pd.read_csv(tmp_path / "tables" / "cells.csv")
    assert {"alexnet_k3x3_stride2_2pool2x2_map8_gap_bn_w225", "alexnet_kalt3-2_stride2_2pool2x2_map8_gap_bn"} <= set(cells.key)
    assert not cells.key.str.contains("fcdrop|_fc_|nobn").any()  # the GAP + BN layout only
    assert (tmp_path / "tables" / "ladder.csv").exists() and (tmp_path / "tables" / "designs.csv").exists()
    assert (tmp_path / "figs" / "01_width_scaling.png").exists()

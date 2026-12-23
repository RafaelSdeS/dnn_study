"""Phase 15's tables and figure on a fake run tree (the undistilled cells from Phase 11's kernel_head_bn yamls, the 16 distilled
runs from the phase_15 yamls), and the log's rule (PHASE15_LOG "Rule") on hand-made gains."""
import matplotlib
import pandas as pd

from tests.test_phase11_figures import _fake_runs

matplotlib.use("Agg")

SEEDS = ("", "_seed43", "_seed44")
REF = [f"phase_11_kernel_head_bn{s}" for s in SEEDS]
KD = ([f"phase_15_kd_{k}{s}" for k in ("soft", "hard", "soft_gap") for s in SEEDS]
      + ["phase_15_kd_soft_t2", "phase_15_kd_soft_t8"]  # T: seed 42
      + ["phase_15_teacher_nols"])  # a teacher, not a student: must not become a kind


def test_tables_and_figure(tmp_path, monkeypatch):
    from scripts.phase15 import distillation as d

    runs = tmp_path / "runs"
    _fake_runs(runs, lambda e, m: True, REF + KD)
    for name, value in [("RUNS", (runs,)), ("FIGS", tmp_path / "figs"), ("TABLES", tmp_path / "tables")]:
        monkeypatch.setattr(d, name, value)
    d.main()
    g = pd.read_csv(tmp_path / "tables" / "gap_closed.csv")
    assert len(g) == 16  # 3 kinds x (3 seeds + the mean) + soft_t2 / soft_t8 x (seed 42 + the mean)
    assert set(g.kind) == {"soft", "hard", "soft_gap", "soft_t2", "soft_t8"}
    assert len(pd.read_csv(tmp_path / "tables" / "verdict.csv")) == 6  # 3 kinds x FP32 / INT8: no verdict below 3 seeds
    assert (tmp_path / "figs" / "01_distillation.png").exists()


def test_rule():
    from scripts.phase15.distillation import verdict

    def kind(name, g2, g3):
        return [dict(kind=name, seed=s, **{f"{p}_{c}": v for p in ("fp32", "int8")
                                            for c, v in (("gain_2x2", a), ("gain_3x3", b), ("gap_closed", a - b))})
                for s, a, b in zip((42, 43, 44), g2, g3)]

    g = pd.DataFrame(kind("closes", [4, 4, 4], [1, 2, 1]) + kind("any", [2, 2, 2], [2, 1.8, 2.1])
                     + kind("none", [0.1, -0.2, 0.3], [0, 0.1, -0.1]) + kind("mixed", [3, 0, 3], [0, 1, 0]))
    v = verdict(g).set_index(["kind", "precision"]).verdict
    assert v["closes", "fp32"] == "closes part of the 2x2 gap"
    assert v["any", "int8"] == "helps any FC net, not the kernel"
    assert v["none", "fp32"] == v["mixed", "fp32"] == "none resolvable at 3 seeds"  # mixed: mean +1.67, signs 2 of 3

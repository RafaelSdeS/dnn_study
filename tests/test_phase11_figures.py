"""Every Phase 11 figure and table on a fake run tree: each model of the phase_11_*.yaml files (or only the 5 pilot
cells) gets a summary, layer stats and a log with made-up numbers. The scripts pick runs by their factors, so before the
real runs land this is the only check that they still find the design's cells -- and survive a half-finished queue."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from configs.loader import load_config
from ml.quantization import QUANT_PROTOCOL
from ml.runtime import experiment_dir

matplotlib.use("Agg")
EXPERIMENTS = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / "configs/experiments").glob("phase_11_*.yaml"))
PILOT = {"alexnet_k11-5-3_stride2_2pool2x2_map8_fc_nobn", "alexnet_k2x2_stride2_2pool2x2_map8_fc_nobn",
         "alexnet_k3x3_stride2_2pool2x2_map8_gap_bn", "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn",
         "alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn"}
FIGURES = {f"{n}.png" for n in ["01_kernel_original_layout", "02_kernel_64px_layout", "03_kernel_vgg16", "04_head_fc_vs_gap",
                                "05_conv1_stride", "06_pooling", "07_dropout", "08_pretraining", "09_batchnorm",
                                "10_compensation_block", "11_factorial_matched_pairs", "12_quantization_drop_where",
                                "13_pareto_accuracy_cost", "14_main_factorial_grid", "15_kernel_by_geometry",
                                "16_quantization_robustness", "17_latency_vs_macs", "18_training_curves", "19_qat_curves", "20_int8_prediction_flips",
                                "21_kernel_rank_critical_difference", "22_effective_receptive_field", "23_input_224", "24_vgg_kernel_blocks",
                                "25_accuracy_vs_size", "26_kernel_controls", "27_large_stem", "28_resnet_kernel_stem",
                                "29_resnet_training_curves", "30_winograd_eligible"]}


def _early(m):  # the fake runs whose best FP32 epoch comes early, so every figure draws its early-best mark
    return m.endswith("_fcdrop_nobn")


PHASE_12 = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / "configs/experiments").glob("phase_12_*.yaml"))


def _fake_runs(root, keep, experiments=EXPERIMENTS):
    rng = np.random.default_rng(0)
    for exp in experiments:
        cfg = load_config(f"experiments/{exp}.yaml")
        for m in cfg["models"]:
            if not keep(exp, m):
                continue
            run = experiment_dir(root, exp) / m  # the real layout: phase_11_* under phase_11/
            (run / "results").mkdir(parents=True)
            (run / "logs").mkdir()
            fp32 = 30 + 20 * rng.random()
            summary = {"config": {"provenance": {"git_hash": "abc1234", "git_dirty": False, "gpu_name": "NVIDIA GeForce RTX 4090"},
                                  "experiment": {"seed": cfg["seed"]}},
                       "quant_protocol": QUANT_PROTOCOL, "test_fp32_top1": fp32, "test_qat_top1": fp32 - 0.5,
                       "test_int8_top1": fp32 - 1, "fp32_top1": fp32, "qat_top1": fp32 - 0.5, "int8_top1": fp32 - 1,
                       "params_m": 1 + rng.random(), "macs": 1e8 * (1 + rng.random()), "fp32_size_mb": 10.0, "int8_size_mb": 2.5,
                       "epochs": 50 if _early(m) else 400, "epochs_budget": 500, "test_fp32_ece": 0.05, "fp32_bs1_latency_ms_per_image": 1.0,
                       "fp32_cpu_bs1_latency_ms_per_image": 5.0, "int8_bs1_latency_ms_per_image": 3.0}
            (run / "results" / f"{m}_summary.json").write_text(json.dumps(summary))
            conv = dict(type="Conv2d", dilation=[1, 1], groups=1)  # the real file's geometry fields: figure 30 reads them
            stats = {"features.0": {**conv, "kernel_size": [11, 11], "stride": [2, 2], "macs": 2e7, "activation_in": {"max": 2.6, "p999": 2.6}},
                     "features.3": {**conv, "kernel_size": [3, 3], "stride": [1, 1], "macs": 6e7,
                                    "activation_in": {"max": 2 + 10 * rng.random(), "p999": 2.0}}}
            (run / "results" / f"{m}_layer_stats.json").write_text(json.dumps(stats))
            labels = rng.integers(0, 200, 50)  # test logits: figure 20's flips and the McNemar tests read them
            for stage in ("fp32", "int8"):
                np.savez(run / "results" / f"{m}_{stage}_test_logits.npz", logits=rng.random((50, 200)).astype(np.float16), labels=labels)
            for prefix in ("", "qat_"):
                (run / "logs" / f"{prefix}{m}.log").write_text("".join(
                    f"Epoch {e:3d}/500 | train_loss=1.0 train_acc={2 * e:.2f}% | val_loss=2.0 val_acc={e:.2f}% val_top5=50.00%\n"
                    for e in range(1, 4)))


@pytest.mark.parametrize("subset", ["design", "pilot"])
def test_every_phase_11_figure_renders(tmp_path, monkeypatch, subset):
    from scripts.analysis import runs as ar, style
    from scripts.phase11 import analyze_geometry, design_figures, factor_effects, plot_kernel_comparison, receptive_field

    runs, figs, tables = tmp_path / "runs", tmp_path / "figs", tmp_path / "tables"
    _fake_runs(runs, (lambda e, m: True) if subset == "design" else (lambda e, m: m in PILOT and "_seed" not in e))
    for mod, name, value in [(ar, "RUNS", (runs,)), (style, "FIGS", figs), (design_figures, "FIGS", figs), (ar, "TABLES", tables),
                             (analyze_geometry, "TABLES", tables), (factor_effects, "TABLES", tables), (receptive_field, "TABLES", tables)]:
        monkeypatch.setattr(mod, name, value)
    analyze_geometry.main()
    plot_kernel_comparison.main()
    factor_effects.main()
    design_figures.main([])
    np.savez(tables / receptive_field.MAPS, **{key: np.random.default_rng(0).random((64, 64)) for _, key, _ in receptive_field.panels()})
    receptive_field.main([])
    written = {p.name for p in figs.glob("*.png")}
    df = ar.frame()
    assert set(df[df.early_best].key) == {k for k in df.key if _early(k)}  # epoch 51 of 500 is flagged, 401 is not
    if subset == "design":
        assert written == FIGURES, (FIGURES - written, written - FIGURES)
        assert {p.name for p in tables.glob("*.csv")} >= {"all_runs.csv", "main_grid.csv", "kernel_geometry.csv", "factor_effects.csv",
                                                          "design_status.csv"}
    # one row per planned run of the yamls, each fake run found as done (whichever experiment holds it)
    status = pd.read_csv(tables / "design_status.csv")
    assert len(status) == sum(len(load_config(f"experiments/{e}.yaml")["models"]) for e in EXPERIMENTS)
    assert status.done.sum() == len(list(runs.glob("phase_11/*/*")))
    if subset != "design":  # a half-finished queue: whatever has data renders, the rest is skipped, nothing crashes
        assert {"01_kernel_original_layout.png", "13_pareto_accuracy_cost.png", "14_main_factorial_grid.png"} <= written


def test_figure_numbers_get_a_decimal_comma(tmp_path):
    """savefig writes numbers as report/ic_report/ic_report.tex does (pt-BR): texts, table cells and ticks; only digit.digit."""
    import matplotlib.pyplot as plt
    from scripts.analysis.style import savefig

    fig, ax = plt.subplots()
    ax.plot([0, 0.5], [0, 2.5])
    ax.set_title("35.5% FP32 · p99.9 · Hooker et al. 2019 · (-0.5) -2 k11-5-3 3-2-3 · 64px")
    tab = ax.table([["1.44"], ["FP32 -0.6"]])
    savefig(fig, "x.png", tmp_path)
    assert ax.get_title() == "35,5% FP32 · p99,9 · Hooker et al. 2019 · (−0,5) −2 k11-5-3 3-2-3 · 64 px"  # a sign gets −, a joiner stays
    assert tab[0, 0].get_text().get_text() == "1,44"
    assert tab[1, 0].get_text().get_text() == "FP32 −0,6"
    ticks = ax.xaxis.get_major_formatter().format_ticks(ax.get_xticks())
    assert "0,5" in ticks and not any("." in t for t in ticks), ticks


# The design, contrast by contrast (docs/logs/PHASE11_LOG.md "Minimal design" + "Protocol audit", 2026-10-07): how many
# matched pairs the yamls give each one. A yaml edit that drops or breaks a contrast fails here instead of in a figure
# months later -- as the 2026-10-07 FC -> FC + Dropout swap did (the head contrast fell from 17 pairs to 6 until
# factor_effects paired GAP with the real FC head). Change these numbers only with the design.
DESIGN_PAIRS = {"Kernel 11-5-3-3-3 → 3×3": 10, "Kernel 3×3 → 2×2": 14, "Kernel 11-5-3-3-3 → 2×2": 10,
                "Kernel 3×3 → alternado 3-2": 13, "3×3 → dois 3×3 por estágio": 2,
                "2×2 → dois 2×2 por estágio": 2, "Classificador FC (+ Dropout) → GAP": 19, "BatchNorm não → sim": 8,
                "Stride da conv1 4 → 2": 8, "3 max-pools 3×3 → 2 max-pools 2×2": 8, "Dropout 0 → 0,5 (só classificador FC)": 6,
                "Pré-treino ImageNet": 5,
                # the ResNet-18 block (2026-10-13): +1 each to 3x3 -> 2x2 / alternating / pretraining above, and its own
                "Kernel 7-3 (ResNet) → 3×3": 1, "Kernel 7-3 (ResNet) → 2×2": 1, "Kernel blocos 3×3 → 2×2, conv1 7×7 mantida": 1,
                "Kernel conv1 7×7 → 2×2, blocos 2×2": 1, "Kernel 3×3 → 2×2, conv1 profunda": 1,
                "Conv1 3×3 → três 3×3 (ResNet-C)": 1, "Conv1 2×2 → três 2×2": 1,
                # the large-stem block (2026-10-14): +2 to the head contrast above, and its own, at GAP and FC + Dropout
                "Conv1 3×3 → 11×11, corpo 3×3": 2, "Conv1 2×2 → 11×11, corpo 2×2": 2, "Conv2 3×3 → 5×5, conv1 11×11": 2,
                "Corpo 3×3 → 2×2, conv1 11×11 mantida": 2,
                # the input-size block (2026-10-17): its 5 cells against their 64px twins, + 1 each to the 4 AlexNet kernel
                # contrasts and to pretraining above (the same contrasts within 224 px)
                "Entrada 64 → 224 px (ampliada)": 5,
                # the VGG kernel blocks (2026-10-17): VGG16's 3x3 GAP + BN cell -> each one-kernel-per-block pattern
                **{f"Kernel 3×3 → blocos {p}": 1 for p in ("3-2-3-2-3", "2-3-2-3-2", "3-3-3-2-2", "2-2-2-3-3", "2-3-3-3-3",
                                                           "3-2-3-3-3", "3-3-2-3-3", "3-3-3-2-3", "3-3-3-3-2")}}


def test_the_design_has_every_contrast_and_no_orphan_cell():
    from scripts.analysis.runs import design_cells
    from scripts.phase11.factor_effects import pairs_of

    cells, pairs = design_cells(), pairs_of(design_cells())
    assert pairs.groupby("contrast").size().to_dict() == DESIGN_PAIRS
    assert set(cells.cell) == set(pairs.cell_a) | set(pairs.cell_b), "a design cell no contrast reads: compute for nothing"
    # the noise floors, one per regime (2026-10-13): AlexNet GAP + BN and FC + Dropout without BN, 4 kernels x 3 seeds
    # each; VGG16's own head (FC + Dropout), 3x3 and 2x2 x 3 seeds. Since 2026-11-16 also AlexNet FC + Dropout + BN (the
    # FC capacity control's references)
    seeds = [set(load_config(f"experiments/phase_11_kernel_head_bn_seed{s}.yaml")["models"]) for s in (43, 44)]
    k64 = cells[(cells.family == "alexnet") & (cells.stride == 2) & (cells.pooling == "2pool2x2")
                & cells.kernels.isin(["k11-5-3", "k3x3", "k2x2", "kalt3-2"]) & ~cells.pretrained]
    assert seeds[0] == seeds[1] == set(k64[(k64["head"] == "gap") & k64.bn].cell) | set(k64[k64.dropout].cell)
    # VGG16: 3x3 and 2x2 x 3 seeds at its own head (FC + Dropout) and at GAP, the kernel blocks' regime (2026-10-17), and
    # since 2026-12-13 FC without Dropout too (the paper's one-seed -1.12 pp): every from-scratch 3x3 / 2x2 head
    vgg = [set(load_config(f"experiments/phase_11_vgg_kernel_head_seed{s}.yaml")["models"]) for s in (43, 44)]
    alt = {f"vgg16_kalt3-2_stride1_5pool2x2_map2_{h}_bn" for h in ("gap", "fcdrop")}  # since 2026-12-16
    assert vgg[0] == vgg[1] == alt | set(cells[(cells.family == "vgg16") & ~cells.pretrained & cells.kernels.isin(["k3x3", "k2x2"])].cell)


def test_every_phase_12_figure_renders(tmp_path, monkeypatch):
    """Phase 12's three figures on a fake tree: the Phase 11 design (the lr 0.01 and from-scratch references they read) plus
    every phase_12_*.yaml model."""
    from scripts.phase12 import robustness

    runs = tmp_path / "runs"
    _fake_runs(runs, lambda e, m: True)
    _fake_runs(runs, lambda e, m: True, PHASE_12)
    for name, value in [("RUNS", (runs,)), ("FIGS", tmp_path / "figs"), ("TABLES", tmp_path / "tables")]:
        monkeypatch.setattr(robustness, name, value)
    robustness.main()
    assert {p.name for p in (tmp_path / "figs").glob("*.png")} == {"01_lr_sensitivity.png", "02_finetune_pretrained.png", "03_cifar100.png",
                                                                  "04_kernel_effect_everywhere.png", "05_dataset_transfer.png"}
    assert (tmp_path / "tables" / "all_runs.csv").exists()


def test_article_figures_print_at_a_readable_scale():
    """report/artigo_kernel/artigo_kernel.tex shrinks each PNG to its \\includegraphics width; below 0.75 of the drawn size, matplotlib's
    10 pt text prints under ~7.5 pt (2026-11-11 review: 0.29-0.62, 2-5 pt). Draw each figure near its printed size."""
    import re
    import struct

    root = Path(__file__).resolve().parents[1]
    tex = (root / "report/artigo_kernel/artigo_kernel.tex").read_text()
    textwidth_in = 516 / 72.27  # IEEEtran conference's \textwidth, 516 pt
    for frac, path in re.findall(r"\\includegraphics\[width=([\d.]*)\\textwidth[^]]*\]\{([^}]+)\}", tex):
        png = root / "results/figures_generated" / path
        width_px = struct.unpack(">I", png.read_bytes()[16:20])[0]  # PNG IHDR
        scale = float(frac or 1) * textwidth_in / (width_px / 150)
        assert scale >= 0.75, f"{path}: printed at {scale:.2f} of its size"


def test_curves_outlive_their_logs(tmp_path, monkeypatch):
    """Logs live on PCAD only: once read, a run's epochs stay in the tracked file, and a run stage with neither stops the script."""
    from scripts.analysis import runs as ar
    from scripts.phase11.analyze_geometry import convergence

    monkeypatch.setattr(ar, "TABLES", tmp_path)
    logs = tmp_path / "m" / "logs"
    logs.mkdir(parents=True)
    line = "Epoch {:3d}/3 | train_loss=1.0 train_acc=10.00% | val_loss={:.1f} val_acc={:.2f}% val_top5=50.00%\n"
    # epoch 2 was resumed: its last line counts
    (logs / "m.log").write_text(line.format(1, 3, 5) + line.format(2, 2, 90) + line.format(2, 2, 8) + line.format(3, 4, 7))
    df = pd.DataFrame({"exp": ["e"], "key": ["m"], "seed": [42], "results": [tmp_path / "m" / "results"]})
    with pytest.raises(SystemExit, match="e/m qat"):
        ar.update_curves(df)
    (logs / "qat_m.log").write_text(line.format(3, 1, 9))
    c = ar.update_curves(df)
    before = (tmp_path / ar.CURVES).read_bytes()
    (logs / "m.log").unlink()
    (logs / "qat_m.log").unlink()
    pd.testing.assert_frame_equal(ar.update_curves(df), c, check_dtype=False)
    assert (tmp_path / ar.CURVES).read_bytes() == before
    assert ar.curves()["e", "m", "fp32"].val_acc.tolist() == [5, 8, 7]
    conv = convergence(df, c, band_pp=0.5).set_index("stage")
    assert conv.best_epoch.to_dict() == {"fp32": 2, "qat": 1} and conv.min_val_loss_epoch["fp32"] == 2 and conv.complete.all()


def test_int8_noise_band_leaves_early_best_out():
    """An early-best seed's INT8 is QAT's extra training, not seed noise: the INT8 floor compares it only with early seeds."""
    from scripts.analysis.stats import noise_band

    df = pd.DataFrame({"key": ["a"] * 3 + ["b"] * 3, "fp32": [40.0, 40.5, 41.0] * 2,
                       "int8": [40.0, 40.5, 46.0, 41.0, 40.5, 41.0], "early_best": [False, False, True, False, False, False]})
    band = noise_band(df, {"a", "b"})
    assert band["fp32"] == pytest.approx(2 * np.sqrt(2) * 0.5)
    assert band["int8"] == pytest.approx(2 * np.sqrt(2) * np.sqrt((0.125 + 1 / 12) / 2))  # a: 40 / 40.5 only

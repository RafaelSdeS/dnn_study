import csv
import json

from scripts.build_runs_index import FIELDS, build_index, keep_hidden_archives


def test_build_index_covers_all_four_layouts(tmp_path):
    root = tmp_path / "outputs"

    # A) classification (scripts/train.py)
    cls_dir = root / "local" / "phase_8_efficient_vit" / "swin_pico_w2" / "results"
    cls_dir.mkdir(parents=True)
    (cls_dir / "swin_pico_w2_summary.json").write_text(json.dumps({
        "config": {"provenance": {"hostname": "tupi5", "git_hash": "abc123"}},
        "mode": "fp32/qat/int8", "best_val_top1": 41.2, "int8_size_mb": 1.9, "fp32_size_mb": 2.4,
    }))

    # B) detection (scripts/train_det_seg.py)
    det_dir = root / "pcad" / "phase_7_detection_segmentation" / "ssd_alexnet_fire_fp32_phase_7_detection"
    det_dir.mkdir(parents=True)
    (det_dir / "config.yaml").write_text("data: {}\n")
    (det_dir / "git_hash.txt").write_text("deadbeef\n")
    (det_dir / "metrics.json").write_text(json.dumps({"best_val_mAP": 0.31, "summary": {"true_size_mb": 3.1}}))

    # C) notebooks
    nb_dir = root / "notebooks" / "phase_2_kernel_restriction"
    nb_dir.mkdir(parents=True)
    (nb_dir / "alexnet_2x2_gap_meta.json").write_text(json.dumps({"epoch": 49, "best_val_acc": 33.24}))

    # D) profiling
    prof_dir = root / "pcad" / "phase_6_hardware_profiling" / "runs"
    prof_dir.mkdir(parents=True)
    with (prof_dir / "rtx4090_profile.json").open("w") as f:
        f.write(json.dumps({"kind": "metadata", "device_name": "RTX 4090"}) + "\n")
        f.write(json.dumps({"kind": "layer"}) + "\n")

    rows = build_index(root)
    by_model = {r["model"]: r for r in rows}

    assert len(rows) == 4
    assert by_model["swin_pico_w2"]["phase"] == "phase_8"
    assert by_model["swin_pico_w2"]["git_hash"] == "abc123"
    assert by_model["alexnet_fire"]["top1"] == 0.31
    assert by_model["alexnet_fire"]["stage"] == "fp32"
    assert by_model["alexnet_2x2_gap"]["top1"] == 33.24
    assert by_model["(sweep)"]["host"] == "RTX 4090"


def test_runs_under_a_superseded_archive_get_no_phase(tmp_path):
    """A run moved under an archive holding SUPERSEDED.md keeps its experiment name but loses its phase, so a
    phase_11 filter returns only the current runs; a live one (grouped under phase_11/, ml/runtime.py:experiment_dir) is a
    normal phase_11 row with the same experiment name."""
    root = tmp_path / "outputs"
    for parent in (root / "pcad" / "archive_adamw_recipe", root / "pcad" / "phase_11"):
        d = parent / "phase_11_kernel_head_bn" / "alexnet_k3x3_stride2_2pool2x2_map8_gap_bn" / "results"
        d.mkdir(parents=True)
        (d / "alexnet_k3x3_stride2_2pool2x2_map8_gap_bn_summary.json").write_text(json.dumps({"best_val_top1": 1.0}))
    (root / "pcad" / "archive_adamw_recipe" / "SUPERSEDED.md").write_text("old recipe\n")

    rows = sorted(build_index(root), key=lambda r: r["superseded"])
    assert [(r["phase"], r["superseded"], r["experiment"]) for r in rows] == [
        ("phase_11", "", "phase_11_kernel_head_bn"), ("", "archive_adamw_recipe", "phase_11_kernel_head_bn")]


def test_an_archive_this_checkout_hides_keeps_its_rows(tmp_path):
    """git sparse-checkout hides archive_adamw_recipe/ on the laptop: its rows stay, a live run that is gone does not."""
    row = dict.fromkeys(FIELDS, "") | {"runtime": "pcad", "experiment": "e", "model": "m", "path": "live"}
    old = [row, row | {"path": "gone"}, row | {"path": "archive_x/m", "superseded": "archive_x"}]
    index = tmp_path / "runs_index.csv"
    assert keep_hidden_archives([row], index) == [row]
    with index.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(old)
    assert [r["path"] for r in keep_hidden_archives([row], index)] == ["archive_x/m", "live"]

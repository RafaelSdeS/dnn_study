"""Phase 16: the export (scripts/phase16/export_imagenet200.py) on a hand-made ImageNet pack -- 3 classes in label order, 2 of
them Tiny's, JPEGs of different shapes end to end in {train,val}.bin: every side gets the same images, square, in Tiny ImageNet's
layout, labelled by the wnid of each image's row -- and the analysis (scripts/phase16/resolution.py) on a fake run tree."""
import io
import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.test_phase11_figures import _fake_runs

matplotlib.use("Agg")

from scripts.phase16.export_imagenet200 import SIDES, export


def _pack(path, labels):
    idx, blob = [], b""
    for i, y in enumerate(labels):
        buf = io.BytesIO()
        # landscape: fit() must crop; an ICC profile, as some ImageNet JPEGs carry, must not reach the PNG (844574/5)
        Image.new("RGB", (90 + 7 * i, 60), (40 * y, 255 - 40 * y, 0)).save(buf, "JPEG", icc_profile=b"x" * 5000)
        idx.append((len(blob), len(buf.getvalue()), y))
        blob += buf.getvalue()
    path.with_suffix(".bin").write_bytes(blob)
    np.save(path.with_suffix(".idx.npy"), np.array(idx, np.int64))


def test_export_layout(tmp_path):
    wnids = ["n00000001", "n00000002", "n00000003"]  # labels 0, 1, 2
    (tmp_path / "classes.py").write_text("IMAGENET2012_CLASSES = OrderedDict({" + ", ".join(f'"{w}": "x"' for w in wnids) + "})")
    (tmp_path / "wnids.txt").write_text("n00000003\nn00000001\n")  # Tiny's two, in its own order
    pack = tmp_path / "pack"
    pack.mkdir()
    _pack(pack / "train", [0, 1, 2, 0, 2, 0, 2, 0])  # 4 of label 0, 3 of label 2
    _pack(pack / "val", [2, 0, 1])
    order = export(pack, tmp_path / "wnids.txt", tmp_path / "classes.py", tmp_path / "out", per_class=2)
    assert order == wnids
    trees = {}
    for s in SIDES:
        root = tmp_path / "out" / f"imagenet200_{s}"
        train = sorted(p.relative_to(root).as_posix() for p in root.glob("train/*/images/*.png"))
        assert len(train) == 4 and {p.split("/")[1] for p in train} == {"n00000001", "n00000003"}  # 2 per Tiny class
        assert all(p.split("/")[1] == p.split("/")[3].rsplit("_", 1)[0] for p in train)  # file named by its class
        ann = (root / "val" / "val_annotations.txt").read_text().split()
        assert ann == ["n00000003_0.png", "n00000003", "n00000001_1.png", "n00000001"]  # label 1 is not Tiny's
        assert all(Image.open(p).size == (s, s) for p in root.glob("*/**/*.png"))
        assert not any("icc_profile" in Image.open(p).info for p in root.glob("*/**/*.png"))
        trees[s] = train
    assert trees[64] == trees[128]  # the same images at every side


def test_resolution_tables_figure_and_dataset_guard(tmp_path, monkeypatch):
    from scripts.phase16 import resolution as r

    runs = tmp_path / "runs"
    _fake_runs(runs, lambda e, m: True, ["phase_16_resolution_in64", "phase_16_resolution_in128"])
    for p in runs.glob("phase_16_resolution_in*/*/results/*_summary.json"):  # what scripts/train.py records
        d = json.loads(p.read_text())
        d["config"]["provenance"]["dataset"] = {"root": f"/x/imagenet200_{p.parents[2].name.rsplit('in', 1)[1]}"}
        p.write_text(json.dumps(d))
    for name, value in [("RUNS", (runs,)), ("FIGS", tmp_path / "figs"), ("TABLES", tmp_path / "tables")]:
        monkeypatch.setattr(r, name, value)
    r.main()
    c = pd.read_csv(tmp_path / "tables" / "contrasts.csv")
    assert len(c) == 4 * 2 * 2  # 4 contrasts x 2 sides x (seed 42 + the mean)
    assert (tmp_path / "figs" / "01_resolution.png").exists() and not (tmp_path / "tables" / "verdict.csv").exists()
    p = next(runs.glob("phase_16_resolution_in128/*/results/*_summary.json"))
    d = json.loads(p.read_text())
    d["config"]["provenance"]["dataset"]["root"] = "/x/tiny-imagenet-200"  # PCAD_DATASET_ROOT left at Tiny ImageNet
    p.write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="another dataset"):
        r.main()


def test_resolution_rule():
    from scripts.phase16.resolution import CONTRASTS, verdict

    label = CONTRASTS[0][0]
    rows = [dict(contrast=label, side=s, seed="mean", n=3, fp32=f, int8=i, band_fp32=0.5, band_int8=0.5)
            for s, f, i in ((64, -1.2, -1.0), (128, -3.0, 0.3))]
    v = verdict(pd.DataFrame(rows)).set_index("precision")
    assert v.loc["fp32", "holds_at_128"] and v.loc["fp32", "changes_with_size"]  # same sign, past 0.5; |-1.8| > 0.71
    assert not v.loc["int8", "holds_at_128"]  # sign flipped
    assert len(verdict(pd.DataFrame(rows).assign(n=2))) == 0  # no verdict below 3 seeds

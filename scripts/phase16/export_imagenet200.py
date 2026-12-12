"""Phase 16: Tiny ImageNet rebuilt from full-resolution ImageNet at 64 and 128 px, in Tiny ImageNet's folder layout, so
ml/data.py loads it unchanged (docs/logs/PHASE16_LOG.md). The same 200 classes (Tiny's wnids.txt), 500 training images per
class drawn once (seed 0) from ImageNet's train split and all 50 of its val images per class as the test set (10 000, as Tiny's);
each image resized and center-cropped to a square (shorter side to s, bicubic) at every side in one pass, so the two arms see
the same images and differ in resolution alone.

    python -m scripts.phase16.export_imagenet200 IMAGENET_HF WNIDS CLASSES_PY OUT_ROOT
    PCAD_DATASET_ROOT=OUT_ROOT/imagenet200_128 python -m scripts.cluster submit --experiment phase_16_resolution_in128 ...

IMAGENET_HF: ~/datasets/imagenet_hf on PCAD, {train,val}.bin (the JPEGs end to end) + .idx.npy (one row per image: offset,
size, label), Winograd-FPGA's scripts/avaliacao_redes/imagenetv2/prep_imagenet_hf.sh. WNIDS: Tiny ImageNet's wnids.txt.
CLASSES_PY: HF ILSVRC/imagenet-1k's classes.py, whose dict lists the 1000 wnids in label order (gated: download it with the
token, as prep_imagenet_hf.sh does). Writes OUT_ROOT/imagenet200_<s>/train/<wnid>/images/<wnid>_<i>.png and
OUT_ROOT/imagenet200_<s>/val/images/<wnid>_<i>.png + val_annotations.txt, i = the image's row in its split's index.
"""
import io
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIDES = (64, 128)
TRAIN_PER_CLASS = 500  # Tiny ImageNet's
SEED = 0


def export(pack: Path, wnids: Path, classes_py: Path, out: Path, per_class: int = TRAIN_PER_CLASS) -> list[str]:
    """Writes every side's tree; returns the 1000 wnids in label order (main checks them)."""
    order = re.findall(r'"(n\d{8})"', classes_py.read_text())
    label = {w: i for i, w in enumerate(order)}
    tiny = wnids.read_text().split()
    rng = np.random.default_rng(SEED)
    rows = []
    for split in ("train", "val"):
        idx = np.load(pack / f"{split}.idx.npy")
        data = np.memmap(pack / f"{split}.bin", dtype=np.uint8, mode="r")
        for w in tiny:
            sel = np.flatnonzero(idx[:, 2] == label[w])
            if split == "train":
                sel = np.sort(rng.choice(sel, per_class, replace=False))
            for i in sel:
                o, n, _ = idx[i]
                im = Image.open(io.BytesIO(data[o:o + n].tobytes())).convert("RGB")
                for s in SIDES:
                    d = out / f"imagenet200_{s}" / ("train" / Path(w) / "images" if split == "train" else Path("val/images"))
                    d.mkdir(parents=True, exist_ok=True)
                    # icc_profile=None: Pillow would copy the JPEG's ICC profile into the PNG, and some are past what it
                    # reads back (PngImagePlugin.MAX_TEXT_CHUNK; smokes 844574/5); the pixels are the same without it
                    ImageOps.fit(im, (s, s), Image.Resampling.BICUBIC).save(d / f"{w}_{i}.png", icc_profile=None)
                if split == "val":
                    rows.append(f"{w}_{i}.png\t{w}")
    for s in SIDES:
        (out / f"imagenet200_{s}" / "val" / "val_annotations.txt").write_text("\n".join(rows) + "\n")
    return order


def main(pack, wnids, classes_py, out):
    out = Path(out).expanduser()
    order = export(Path(pack).expanduser(), Path(wnids).expanduser(), Path(classes_py).expanduser(), out)
    # ImageNet's label order is its sorted wnids, goldfish = 1 (a wrong classes.py would mislabel every image silently)
    assert len(order) == 1000 and order == sorted(order) and order.index("n01443537") == 1
    for s in SIDES:
        root = out / f"imagenet200_{s}"
        assert len(list(root.glob("train/*/images/*.png"))) == 200 * TRAIN_PER_CLASS
        assert len(list(root.glob("val/images/*.png"))) == 10_000  # ml/data.py:TINY_IMAGENET_TEST_SIZE


if __name__ == "__main__":
    main(*sys.argv[1:5])

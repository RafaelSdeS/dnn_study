"""Phase 11 figure 22 -- the effective receptive field (Luo et al., NeurIPS 2016; RepLKNet's Fig. 1, Ding et al., CVPR
2022) of each kernel: how much each input pixel moves the centre unit of the last conv layer, |d unit / d pixel| averaged
over N_IMAGES test images. Nets at the 64px layout with GAP + BN (the main factorial's best-trained column, where the
stacked cells also live), plus the AlexNet original (baseline) at its own layout.

    22_effective_receptive_field.png

Drawn from the maps in results/<Phase 11 tables>/receptive_field.npz (tracked). --compute makes them again from each run's
FP32 checkpoint (<model>_best.pth), which only PCAD keeps (gitignored): it prints the rsync of any that is missing. The test
images are Tiny ImageNet's official val split from the KaggleHub cache (TEST_IMAGES); nothing is downloaded.

    python -m scripts.phase11.receptive_field [--compute]
"""
import argparse
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import nn

from ml.plotting import TEXT_PRIMARY, apply_report_style
from scripts.phase11.analyze_geometry import BASE_KEY, ROOT, TABLES, savefig
from scripts.phase11.design_figures import KCOLOR, KLABEL, frame, seed42

KERNELS = ["k11-5-3", "k11-3", "k11-2", "kalt3-2", "k3x3", "k3x3stacked", "k2x2", "k2x2stacked"]  # row 1: 11x11 conv1
N_IMAGES = 200
MAPS = "receptive_field.npz"  # in TABLES: {key: H x W map}
TEST_IMAGES = Path.home() / ".cache/kagglehub/datasets/akash2sharma/tiny-imagenet/versions/1/tiny-imagenet-200/val/images"
PCAD = "rsdsouza@gppd-hpc.inf.ufrgs.br:dnn_study/./"


def cell(kernels):
    """The design's AlexNet cell with these kernels at the 64px layout, GAP head, BN, from scratch."""
    from ml.model_registrations import CELL_FACTORS

    want = dict(family="alexnet", kernels=kernels, stride=2, pool_kernel=2, pool_count=2, head="gap", bn=True, pretrained=False)
    return next(k for k, f in CELL_FACTORS.items() if all(f[c] == v for c, v in want.items()))


def body(model):
    """The conv stack up to its last activation: features without its trailing pools (GAP / the original's 3x3 max-pool)."""
    layers = list(model.features)
    while isinstance(layers[-1], (nn.AdaptiveAvgPool2d, nn.MaxPool2d)):
        layers.pop()
    return nn.Sequential(*layers)


def effective_rf(model, x):
    """|d centre unit / d input| summed over channels, averaged over the images, normalised to sum 1 (H x W)."""
    x = x.clone().requires_grad_(True)
    y = body(model)(x)
    y[:, :, y.shape[2] // 2, y.shape[3] // 2].sum().backward()
    g = x.grad.abs().sum(1).mean(0)
    return (g / g.sum()).numpy()


def images():
    from ml.data import _val_transform  # the test loader's own transform: resize, centre crop, ImageNet normalisation

    files = sorted(TEST_IMAGES.glob("*.JPEG"))[:N_IMAGES]
    t = _val_transform(64)
    return torch.stack([t(Image.open(f).convert("RGB")) for f in files]) if files else None


def panels():
    """(label, key, colour) per panel: the baseline, then KERNELS' cells."""
    # the layout on every label: the baseline has 11-5-3-3-3 too, its wider field is its stride-4 + 3-pool geometry
    # short: nine panels share 0.8 \textwidth in the article; the caption spells the layouts out
    return ([("AlexNet sem adaptar\n(layout original)", BASE_KEY, TEXT_PRIMARY)]
            + [(f"{fill(KLABEL[k], 13)}\n(layout 64 px)", cell(k), KCOLOR[k]) for k in KERNELS])


def compute():
    """Each panel's map, from its seed-42 run's FP32 checkpoint, into the tracked TABLES/MAPS."""
    import ml.model_registrations  # noqa: F401
    from ml.quantization import load_best_model
    from ml.registry import MODEL_REGISTRY

    runs = seed42(frame()).set_index("key")
    ckpt = {key: runs.results[key].parent / "checkpoints" / f"{key}_best.pth" for _, key, _ in panels()}
    missing = [p.relative_to(ROOT) for p in ckpt.values() if not p.exists()]
    x = images()
    if missing or x is None:
        raise SystemExit("\n".join([f"rsync -aR {PCAD}{p} ." for p in missing] + [f"no test images in {TEST_IMAGES}"] * (x is None)))
    maps = {key: effective_rf(load_best_model(key, MODEL_REGISTRY[key]["ctor"], p.parent, torch.device("cpu")), x)
            for key, p in ckpt.items()}
    np.savez_compressed(TABLES / MAPS, **maps)
    print(f"wrote {TABLES / MAPS}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true", help="recompute the maps from the checkpoints before drawing")
    if ap.parse_args(argv).compute:
        compute()
    apply_report_style()
    maps, ps = np.load(TABLES / MAPS), panels()
    cols = (len(ps) + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(1.45 * cols, 4.4), layout="constrained")  # printed at 0.8 \textwidth
    axes = axes.ravel()
    for ax in axes[len(ps):]:
        ax.axis("off")
    norm = Normalize(0, 1)
    for ax, (label, key, c) in zip(axes, ps):
        ax.axis("off")
        g = maps[key]
        ax.imshow(g / g.max(), norm=norm, cmap=LinearSegmentedColormap.from_list(key, ["white", c]))
        top = np.sort(g.ravel())[::-1]
        half = (np.cumsum(top) < 0.5).sum() + 1  # fewest pixels holding half the influence: outlined
        smooth = gaussian_filter(g, 1.5)  # ponytail: the outline only -- the raw map has an 8-px stride grid
        ax.contour(smooth, levels=[np.sort(smooth.ravel())[::-1][half - 1]], colors=TEXT_PRIMARY, linewidths=1.2)
        ax.set_title(f"{label}\nmetade em {100 * half / g.size:.1f}%", fontsize=9, color=c)
        print(f"22 {key}: half the influence in {half} px ({100 * half / g.size:.1f}%)")
    fig.colorbar(ScalarMappable(norm, LinearSegmentedColormap.from_list("rf", ["white", TEXT_PRIMARY])), ax=axes, shrink=0.7,
                 label="influência do pixel\n(1 = a maior)")
    fig.suptitle("Que região da imagem cada rede usa? Campo receptivo efetivo (Luo et al. 2016)\n"
                 f"quanto cada pixel move o neurônio central da última conv; média de {N_IMAGES} imagens de teste\n"
                 "contorno = a menor região com metade da influência (o campo teórico cobre a imagem toda)\n"
                 "GAP + BN, menos a AlexNet original (FC + Dropout, sem BN) · seed 42\n ", fontsize=10)  # blank line: room for the article's crop
    savefig(fig, "22_effective_receptive_field.png")


if __name__ == "__main__":
    main()

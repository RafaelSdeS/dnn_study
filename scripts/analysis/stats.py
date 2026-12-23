"""The statistics more than one analysis uses: the seed-to-seed noise floors a single-seed difference has to clear, and the Pareto
front. The tests of a single comparison (McNemar, Holm, Wilson) are in ml/reporting.py."""
import numpy as np
import pandas as pd
import yaml

from scripts.analysis.runs import ROOT


# the cells replicated at seeds 43/44: read off every *_seed43 yaml, so the noise floors are whatever the design reruns
NOISE_KEYS = sorted({m for p in (ROOT / "configs/experiments").glob("phase_11_*_seed43.yaml")
                     for m in yaml.safe_load(p.read_text())["models"]})
# One floor per regime (family, BN), since 2026-10-13 (PHASE11_LOG "Noise floors per regime and a ResNet block"): AlexNet
# GAP + BN (the reference: every cell whose regime has no floor of its own -- families, ResNet, all GAP/BN-like), AlexNet
# FC + Dropout without BN (every no-BN cell: the early best epochs move a run 2-4 pp), VGG16 FC + Dropout.
REFERENCE_REGIME = ("alexnet", True)
REGIME_LABEL = {("alexnet", True): "AlexNet com BN", ("alexnet", False): "AlexNet sem BN", ("vgg16", True): "VGG16"}


def noise_bands(df) -> dict:
    """{(family, bn): noise_band} for every regime the seed yamls replicate."""
    rep = df[df.key.isin(NOISE_KEYS)] if len(df) else df
    return {(fam, bool(bn)): noise_band(g, set(g.key)) for (fam, bn), g in rep.groupby(["family", "bn"])} if len(rep) else {}


def band_for(bands, family, bn) -> dict:
    """A cell's band: its regime's floor (NaN while that floor's replicates run), else the reference regime's."""
    nan = {"fp32": float("nan"), "int8": float("nan")}
    return bands.get((family, bool(bn) if pd.notna(bn) else True), bands.get(REFERENCE_REGIME, nan))


def pair_band(a: dict, b: dict) -> dict:
    """Band of a single-seed difference between two cells with floors a and b: 2*sqrt(sd_a^2 + sd_b^2), i.e. the RMS of
    their 2*sqrt(2)*sd bands -- the plain band when both share a regime."""
    return {c: float(np.sqrt((a[c] ** 2 + b[c] ** 2) / 2)) for c in ("fp32", "int8")}


def noise_band(df, keys):
    """2*sqrt(2)*pooled SD across seeds, for the cells replicated at seeds 42-44 (phase_11_kernel_head_bn_seed43/44):
    the training-noise floor a single-seed difference has to clear (Bouthillier et al., MLSys 2021: seed variance is a
    first-order source of variance in benchmark comparisons). NaN until the replicates have run. The INT8 floor compares
    only seeds of the same QAT start (2026-10-31): an early-best seed's QAT kept training an un-annealed checkpoint, 3-6 pp
    above its normal twins -- not seed noise; pooled with them AlexNet no-BN's INT8 floor was +-4.4 pp and ResNet-18's
    +-9.2 (FP32: 0.8 / 1.0). No-BN has no cell with two normal seeds, so the early ones' own spread is its floor."""
    rep = df[df.key.isin(keys)] if len(df) else df
    if rep.empty:
        return {"fp32": float("nan"), "int8": float("nan")}
    by_start = ["key", "early_best"] if "early_best" in rep else ["key"]
    return {c: 2 * np.sqrt(2) * np.sqrt(rep.groupby(by)[c].var(ddof=1).mean())
            for c, by in (("fp32", ["key"]), ("int8", by_start))}


def pareto_front(cost, acc):
    """Mask of the points no other point beats on both axes (cost no higher and accuracy higher)."""
    cost, acc = np.asarray(cost, float), np.asarray(acc, float)
    mask, best = np.zeros(len(cost), bool), -np.inf
    for i in np.lexsort((-acc, cost)):  # by cost; at equal cost the most accurate first
        if acc[i] > best:
            mask[i], best = True, acc[i]
    return mask

"""What the three papers' numbers share: how a number is printed and how a run's own summaries and layer stats are read."""
import json

import numpy as np

from scripts.analysis.runs import ROOT, curves
from scripts.phase14.winograd_numerics import fp32_top1


RES = ROOT / "results"


def f(x, d=2):
    """x with d decimals; a true minus in math mode."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def s(x, d=2):
    """x with its sign spelled out: $+$1.20 / $-$1.20 / 0.00."""
    v = f(abs(x), d)
    return v if float(v) == 0 else ("$+$" if x > 0 else "$-$") + v


def i(x):
    return f"{round(x):d}"


def acc(x):
    """An accuracy mean at the 2 decimals the papers print it with: a difference taken from these is the difference of the
    printed values, so a reader who subtracts two numbers on the page gets the one the text gives (2026-12-08)."""
    return round(x, 2)


def _summary(path):
    return json.loads(next((ROOT / "outputs").glob(path)).read_text())


def _layers(exp, key, phase="phase_11/phase_11_"):
    return json.loads(next((ROOT / "outputs").glob(f"*/{phase}{exp}/{key}/results/{key}_layer_stats.json")).read_text())


def _eligible_layers(layers):
    """The convs a Winograd F(m, r) engine runs: stride 1, dilation 1, groups 1, 2x2 or 3x3
    (scripts/analysis/runs.py:winograd_share, the long article's rule)."""
    return [l for l in layers.values()
            if l["type"] == "Conv2d" and l["stride"] == [1, 1] and l["dilation"] == [1, 1] and l["groups"] == 1
            and l["kernel_size"] in ([2, 2], [3, 3])]


def _wino_arm(exp):
    """net -> (arm top-1, FP32 top-1) over the finished nets of outputs/pcad/phase_14_winograd_<exp> (seed 42 unless the
    slug says otherwise), each FP32 from the test logits copied into the arm's dir."""

    got = {}
    for sm in (ROOT / f"outputs/pcad/phase_14_winograd_{exp}").glob("*/results/*_qat_wino_summary.json"):
        net = sm.name.removesuffix("_qat_wino_summary.json")
        got[net] = (json.loads(sm.read_text())["test_eval"]["top1"], fp32_top1(sm.parent / f"{net}_fp32_test_logits.npz"))
    return got


def _wino_mean(exp):
    """net -> the mean over seeds 42-44 of arm - same-seed FP32 (phase_14_winograd_<exp>{,_seed43,_seed44})."""
    runs = [_wino_arm(exp + t) for t in ("", "_seed43", "_seed44")]
    assert all(sorted(r) == sorted(runs[0]) for r in runs), [sorted(r) for r in runs]
    return {n: float(np.mean([r[n][0] - r[n][1] for r in runs])) for n in runs[0]}


def _eligible(layers):
    """(kernel, MACs) of the eligible convs."""
    return [(l["kernel_size"][0], l["macs"]) for l in _eligible_layers(layers)]


def _share(layers, macs_eff_m):
    return 100 * sum(mac for _, mac in _eligible(layers)) / (macs_eff_m * 1e6)


def _engine(layers, macs_eff_m, m):
    """Multiplications per image (millions) on a Winograd engine with m x m output tiles: an eligible k x k conv needs
    (m+k-1)^2 per tile instead of (m k)^2 (Lavin & Gray 2016), every other MAC stays one multiplication.
    ponytail: the tile arithmetic only; transforms, edge tiles and an engine's cycles are not modelled."""
    return macs_eff_m - sum(mac * (1 - (m + k - 1) ** 2 / (m * k) ** 2) for k, mac in _eligible(layers)) / 1e6


def _train(A, key):
    """Last-epoch training accuracy (augmentation and Dropout on), mean over the key's seeds, from each FP32 run's epochs."""

    accs = [float(curves()[exp, key, "fp32"].train_acc.iloc[-1]) for exp in A[A.key == key].exp]
    assert accs, key
    return sum(accs) / len(accs)

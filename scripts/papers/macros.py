"""LaTeX number macros of the three papers (docs/plans/PAPERS_PLAN.md, 2026-12-06), in the accelerator group's pattern
(~/Documents/Winograd-FPGA/scripts/avaliacao_redes/macros_iscas.py): no result number in a paper is typed by hand; each is a
\\newcommand computed here from the tracked results tables (results/*.csv) and, where no table holds it, from the runs' own
summaries under outputs/. A paper's main.tex does \\input{numbers}. The 2026-12-15 talk's slides took the papers' own macros
(slides(), 2026-12-08); the talk was given, so its numbers.tex is frozen as last built (user, 2026-12-19) and no longer built
here. A macro the slides use still counts as used (check()).

    python -m scripts.papers.macros                          # self-test: every macro a paper uses is defined, names are valid
    python -m scripts.papers.macros --build --paper kernel   # writes report/paper_kernel_cost/numbers.tex
    python -m scripts.papers.macros --check                  # fails if a numbers.tex differs from what the data give now
"""
import argparse
import difflib
import json
import math
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
PAPERS = {"kernel": "paper_kernel_cost", "recovery": "paper_recovery", "winograd": "paper_winograd_fpga"}
SLIDES = ROOT / "presentation" / "2026-12_fases_11-14"
TEX = {p: ROOT / "report" / d / "main.tex" for p, d in PAPERS.items()} | {"slides": SLIDES / "slides.tex"}
NAME = re.compile(r"^[A-Za-z]+$")


def _names(tex):
    """The \\commands a .tex file uses."""
    return set(re.findall(r"\\([A-Za-z]+)", tex.read_text()))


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


def _agree(path):
    d = _summary(path)
    return next(v for k, v in _walk(d) if k == "agreement_qat_int8")


def _walk(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v)
        else:
            yield k, v


def _layers(exp, key, phase="phase_11/phase_11_"):
    return json.loads(next((ROOT / "outputs").glob(f"*/{phase}{exp}/{key}/results/{key}_layer_stats.json")).read_text())


def _eligible_layers(layers):
    """The convs a Winograd F(m, r) engine runs: stride 1, dilation 1, groups 1, 2x2 or 3x3
    (scripts/phase11/design_figures.py:winograd_share, the long article's rule)."""
    return [l for l in layers.values()
            if l["type"] == "Conv2d" and l["stride"] == [1, 1] and l["dilation"] == [1, 1] and l["groups"] == 1
            and l["kernel_size"] in ([2, 2], [3, 3])]


def _wino_arm(exp):
    """net -> (arm top-1, FP32 top-1) over the finished nets of outputs/pcad/phase_14_winograd_<exp> (seed 42 unless the
    slug says otherwise), each FP32 from the test logits copied into the arm's dir."""
    from scripts.phase14.winograd_numerics import fp32_top1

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


def _side(l):
    """A conv's square output side, from its MACs = side^2 * c_in * c_out * k^2."""
    cc = l["in_channels"] * l["out_channels"] * l["kernel_size"][0] ** 2
    side = round(math.sqrt(l["macs"] / cc))
    assert side * side * cc == l["macs"], l
    return side


def _util(rpt):
    """Used counts of a Vivado utilization report: the first number after the row name, in the first table that has
    the row (the sibling's util_table_f43.py: the % column is the 7th, not the 6th)."""
    rows = {"CLB LUTs": "lut", "CLB Registers": "ff", "Block RAM Tile": "bram", "URAM": "uram", "DSPs": "dsp"}
    out = {}
    for line in rpt.read_text().splitlines():
        c = [x.strip() for x in line.split("|")]
        key = rows.get(c[1].rstrip("*")) if len(c) > 2 else None
        if key and key not in out:
            out[key] = float(c[2])
    assert len(out) == len(rows), (rpt, out)
    return out


def _share(layers, macs_eff_m):
    return 100 * sum(mac for _, mac in _eligible(layers)) / (macs_eff_m * 1e6)


def _engine(layers, macs_eff_m, m):
    """Multiplications per image (millions) on a Winograd engine with m x m output tiles: an eligible k x k conv needs
    (m+k-1)^2 per tile instead of (m k)^2 (Lavin & Gray 2016), every other MAC stays one multiplication.
    ponytail: the tile arithmetic only; transforms, edge tiles and an engine's cycles are not modelled."""
    return macs_eff_m - sum(mac * (1 - (m + k - 1) ** 2 / (m * k) ** 2) for k, mac in _eligible(layers)) / 1e6


def _train(A, key):
    """Last-epoch training accuracy (augmentation and Dropout on), mean over the key's seeds, from each FP32 run's epochs."""
    from scripts.phase11.analyze_geometry import curves

    accs = [float(curves()[exp, key, "fp32"].train_acc.iloc[-1]) for exp in A[A.key == key].exp]
    assert accs, key
    return sum(accs) / len(accs)


@cache
def kernel():
    """Paper 1: Phases 11 + 12 (results/phase_11_kernel_size_comparison, results/phase_12_robustness)."""
    from scripts.phase11.analyze_geometry import noise_bands

    A = pd.read_csv(RES / "phase_11_kernel_size_comparison/all_runs.csv")
    R = pd.read_csv(RES / "phase_12_robustness/all_runs.csv")
    P = pd.read_csv(RES / "phase_11_kernel_size_comparison/factorial_pair_summary.csv").set_index("contrast")
    pairs = pd.read_csv(RES / "phase_11_kernel_size_comparison/factorial_pairs.csv")

    def m(key, col="fp32"):
        v = A[A.key == key][col]
        assert len(v), key
        return acc(v.mean()) if col in ("fp32", "int8") else v.mean()

    def k(kern, head="gap", bn="bn", tail=""):
        return f"alexnet_k{kern}_stride2_2pool2x2_map8_{head}_{bn}{tail}"

    def train(key):
        return _train(A, key)

    def r(exp, key, col="fp32"):
        v = R[(R.exp == exp) & (R.key == key)][col]
        assert len(v) == 1, (exp, key)
        return v.iloc[0]

    def rm(key, col="fp32"):  # CIFAR-100, mean of the 3 seeds
        v = R[R.exp.str.startswith("cifar100") & (R.key == key)][col]
        assert len(v) == 3, key
        return v.mean()

    def med(contrast):
        return P.loc[contrast]

    out = []
    put = out.append
    put(("nRuns", i(len(A) + len(R))))
    put(("itersK", i(math.ceil(500 * math.ceil(100_000 * 0.9 / 128) / 1000))))

    # A. geometry; the matched-pair medians
    stride, bn = med("Stride da conv1 4 → 2"), med("BatchNorm não → sim")
    put(("medStride", s(stride.fp32_median, 1)))
    put(("medBN", s(bn.fp32_median, 1)))
    put(("medDropout", s(med("Dropout 0 → 0,5 (só classificador FC)").fp32_median, 1)))
    put(("medPretrain", s(med("Pré-treino ImageNet").fp32_median, 1)))
    st = pairs[pairs.factor == "stride"].fp32
    put(("nStride", i(stride.n_pairs)))
    put(("strideLo", f(st.min(), 1)))
    put(("strideHi", f(st.max(), 1)))
    put(("strideMacs", i(stride.macs_pct)))
    for name, c in (("OrigThree", "Kernel 11-5-3-3-3 → 3×3"), ("ThreeTwo", "Kernel 3×3 → 2×2"), ("Alt", "Kernel 3×3 → alternado 3-2")):
        p = med(c)
        put((f"med{name}", s(p.fp32_median, 1)))
        put((f"macs{name}", s(p.macs_pct, 0).replace("$+$", "+")))
        if name != "Alt":
            put((f"ci{name}", f"{s(p.fp32_ci_lo, 1)} to {s(p.fp32_ci_hi, 1)}"))
    o2 = med("Kernel 11-5-3-3-3 → 2×2")
    assert o2.fp32_n_positive == 0
    put(("medOrigTwo", s(o2.fp32_median, 1)))
    put(("nOrigTwo", i(o2.n_pairs)))
    unadapted, layout, up = ("alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn", k("11-5-3", "fcdrop", "nobn"),
                             "alexnet_k11-5-3_stride4_3pool3x3_map6_fcdrop_nobn_in224")
    put(("unadaptedFP", f(m(unadapted))))
    put(("layoutFP", f(m(layout))))
    put(("upsampledFP", f(m(up))))
    put(("geoGainLo", f(m(layout) - m(unadapted), 1)))
    put(("geoGainHi", f(m(up) - m(unadapted), 1)))
    put(("unadaptedParams", f(m(unadapted, "params_m"), 1)))
    put(("unadaptedParamsEff", f(m(unadapted, "params_eff_m"), 1)))

    # B. the grid (64-px AlexNet + BN, 3-seed means)
    g = {kk: m(k(kk)) for kk in ("11-5-3", "3x3", "alt3-2", "2x2", "5x5")}
    fc = {kk: m(k(kk, "fcdrop")) for kk in ("11-5-3", "3x3", "alt3-2", "2x2", "5x5")}
    put(("gapThreeOverOrig", f(g["3x3"] - g["11-5-3"])))
    put(("gapAltOverThree", f(g["alt3-2"] - g["3x3"])))
    put(("gapTwoBelowThree", f(g["3x3"] - g["2x2"])))
    put(("gapTwoBelowOrig", f(g["11-5-3"] - g["2x2"])))
    put(("gapTwoMacsCut", i(100 * (1 - m(k("2x2"), "macs_eff_m") / m(k("11-5-3"), "macs_eff_m")))))
    put(("fcGapTwoThree", f(fc["3x3"] - fc["2x2"])))
    put(("fcGapTwoOrig", f(fc["11-5-3"] - fc["2x2"])))
    put(("noBnTwo", f(m(k("2x2", "fcdrop", "nobn")))))
    put(("noBnOrig", f(m(k("11-5-3", "fcdrop", "nobn")))))
    put(("fcOrig", f(fc["11-5-3"])))  # the slides' kernel table
    for kk, name in (("11-5-3", "Orig"), ("3x3", "Three"), ("2x2", "Two")):  # its FC column's MACs: the convs + the FC head
        put((f"fc{name}Macs", i(m(k(kk, "fcdrop"), "macs_eff_m"))))
    assert fc["11-5-3"] > fc["3x3"] > fc["alt3-2"] > fc["2x2"]  # "with FC ... the order follows the kernel size"
    assert m(k("2x2", "fcdrop", "nobn")) < m(k("11-5-3", "fcdrop", "nobn"))  # "without BN it also trails"
    label = {"5x5": "5\\by5", "11-5-3": "11-5-3-3-3", "3x3": "3\\by3", "alt3-2": "Alternating 3-2", "2x2": "2\\by2"}
    def b(v, col):  # the highest FP32 of a column in bold (\best, the papers' preamble)
        return f"\\best{{{f(v)}}}" if v == max(col.values()) else f(v)

    rows = [f"{label[kk]} & {b(g[kk], g)} & {i(m(k(kk), 'macs_eff_m'))}M & {b(fc[kk], fc)} & "
            f"{i(m(k(kk, 'fcdrop'), 'macs_eff_m'))}M \\\\" for kk in ("5x5", "11-5-3", "3x3", "alt3-2", "2x2")]
    put(("gridRows", "\n".join(rows)))
    from scripts.phase11.design_figures import frame

    bands = noise_bands(frame())  # on core() runs, as factor_effects and the long article do (the width controls stay out)
    alex, vgg = bands[("alexnet", True)]["fp32"], bands[("vgg16", True)]["fp32"]
    put(("bandAlex", f(alex, 1)))
    put(("bandVgg", f(vgg, 1)))
    put(("bandResNet", f(bands[("resnet18", True)]["fp32"], 1)))
    put(("bandMean", f(alex / math.sqrt(3))))
    band3 = alex / math.sqrt(3)
    assert min(g["3x3"] - g["11-5-3"], g["alt3-2"] - g["3x3"], g["3x3"] - g["2x2"], g["11-5-3"] - g["2x2"]) > band3
    assert abs(med("Kernel 3×3 → alternado 3-2").fp32_median) < alex  # "the alternating 3-2 ties 3x3"
    assert min(stride.fp32_median, bn.fp32_median, med("Dropout 0 → 0,5 (só classificador FC)").fp32_median,
               med("Pré-treino ImageNet").fp32_median) > max(
        abs(med(c).fp32_median) for c in ("Kernel 11-5-3-3-3 → 3×3", "Kernel 3×3 → 2×2"))  # "each is larger than the kernel steps"

    # VGG16 / ResNet-18
    v = lambda kk, head="gap": m(f"vgg16_k{kk}_stride1_5pool2x2_map2_{head}_bn")  # noqa: E731
    put(("vggGapTwo", f(v("2x2"))))
    put(("vggGapThree", f(v("3x3"))))
    put(("vggGapCost", f(v("3x3") - v("2x2"))))
    put(("vggFcdTwo", f(v("2x2", "fcdrop"))))
    put(("vggFcdThree", f(v("3x3", "fcdrop"))))
    put(("vggFcCost", f(v("3x3", "fc") - v("2x2", "fc"))))
    assert abs(v("2x2", "fcdrop") - v("3x3", "fcdrop")) < band3 and v("3x3", "fc") > v("2x2", "fc")  # FC + Dropout tie; FC alone: 2x2 below
    # the AlexNet with two convs per stage (BN, one seed) keeps AlexNet's pattern: depth alone does not remove the FC penalty
    stk = lambda kk, head: m(f"alexnet_k{kk}stacked_stride2_2pool2x2_map8_{head}_bn")  # noqa: E731
    put(("stackFcCost", f(stk("3x3", "fcdrop") - stk("2x2", "fcdrop"))))
    put(("stackGapLead", f(stk("2x2", "gap") - stk("3x3", "gap"))))
    assert min(stk("3x3", "fcdrop") - stk("2x2", "fcdrop"), stk("2x2", "gap") - stk("3x3", "gap")) > alex  # both clear the one-seed band
    res = lambda kk: m(f"resnet18_k{kk}_stride2_1pool3x3_map2_gap_bn")  # noqa: E731
    put(("resTwo", f(res("2x2"))))
    put(("resThree", f(res("3x3"))))
    put(("resCost", f(res("3x3") - res("2x2"))))
    gap_costs = (g["3x3"] - g["2x2"], v("3x3") - v("2x2"), res("3x3") - res("2x2"))
    put(("gapCostLo", f(min(gap_costs), 1)))
    put(("gapCostHi", f(max(gap_costs), 1)))
    assert min(gap_costs) > 0
    blocks = {b: v("3x3") - m(f"vgg16_kblocks{'-'.join('2' if j == b else '3' for j in range(1, 6))}_stride1_5pool2x2_map2_gap_bn")
              for b in range(1, 6)}
    assert all(abs(blocks[b]) <= vgg / math.sqrt(3) for b in (1, 2, 3, 5)) and blocks[4] > vgg / math.sqrt(3)
    assert abs(v("2x2", "fcdrop") - v("3x3", "fcdrop")) < vgg / math.sqrt(3) and v("3x3", "fc") - v("2x2", "fc") > vgg  # FC alone: one seed
    put(("vggBlockFour", f(blocks[4])))

    # C. width controls, training accuracy, the probes, 5x5
    put(("ctrlLargeTwo", f(m(k("2x2", tail="_w150")))))
    put(("ctrlLargeThree", f(g["3x3"])))
    put(("ctrlLargeMacs", i(m(k("3x3"), "macs_eff_m"))))
    put(("ctrlSmallTwo", f(g["2x2"])))
    put(("ctrlSmallThree", f(m(k("3x3", tail="_w67")))))
    put(("ctrlSmallMacs", i(m(k("2x2"), "macs_eff_m"))))
    put(("ctrlParamsWide", f(m(k("2x2", tail="_w150"), "params_m"))))
    put(("ctrlParamsThree", f(m(k("3x3"), "params_m"))))
    put(("ctrlParamsNarrow", f(m(k("3x3", tail="_w67"), "params_m"))))
    put(("ctrlParamsTwo", f(m(k("2x2"), "params_m"))))
    assert abs(m(k("2x2", tail="_w150")) - g["3x3"]) < band3 and abs(g["2x2"] - m(k("3x3", tail="_w67"))) < band3  # GAP: they tie
    fw, fn = m(k("2x2", "fcdrop", tail="_w150")), m(k("3x3", "fcdrop", tail="_w67"))
    put(("fcWideTwo", f(fw)))
    put(("fcThree", f(fc["3x3"])))
    put(("fcNarrowThree", f(fn)))
    put(("fcTwo", f(fc["2x2"])))
    put(("fcCtrlHi", f(fc["3x3"] - fw)))
    put(("fcCtrlLo", f(fn - fc["2x2"])))
    assert fw < fc["3x3"] and fn > fc["2x2"] and fw - fc["2x2"] < (fc["3x3"] - fc["2x2"]) / 2  # "recovers less than half"
    for col in ("params_m", "macs_eff_m"):  # widened 2x2: more of both than the 3x3; narrowed 3x3: fewer than the 2x2
        assert m(k("2x2", "fcdrop", tail="_w150"), col) > m(k("3x3", "fcdrop"), col)
        assert m(k("3x3", "fcdrop", tail="_w67"), col) < m(k("2x2", "fcdrop"), col)
    put(("fcWideParams", i(m(k("2x2", "fcdrop", tail="_w150"), "params_m"))))
    put(("fcThreeParams", i(m(k("3x3", "fcdrop"), "params_m"))))
    put(("fcHeadParams", i(m(k("3x3", "fcdrop"), "params_m") - m(k("3x3"), "params_m"))))
    tf = (train(k("2x2", "fcdrop")), train(k("3x3", "fcdrop")))
    put(("fcTrainLo", f(min(tf), 1)))
    put(("fcTrainHi", f(max(tf), 1)))
    put(("trainFcWide", f(train(k("2x2", "fcdrop", tail="_w150")), 1)))
    put(("trainGapTwo", f(train(k("2x2")), 1)))
    put(("trainGapThree", f(train(k("3x3")), 1)))
    put(("trainGapWide", f(train(k("2x2", tail="_w150")), 1)))
    put(("trainGapNarrow", f(train(k("3x3", tail="_w67")), 1)))
    assert train(k("2x2", tail="_w150")) > train(k("2x2")) and train(k("3x3", tail="_w67")) < train(k("3x3"))  # follows capacity
    assert min(tf) > 95 and train(k("2x2", "fcdrop", tail="_w150")) > max(tf)  # FC: both nearly memorize, the widened most
    put(("noDropTrainTwo", f(train(k("2x2", "fc", "nobn")), 1)))
    put(("noDropTrainThree", f(train(k("3x3", "fc", "nobn")), 1)))
    put(("noDropCost", f(m(k("3x3", "fc", "nobn")) - m(k("2x2", "fc", "nobn")), 1)))
    one = lambda kk, head: m(f"alexnet_k{kk}_stride4_3pool3x3_map1_{head}_nobn")  # noqa: E731
    put(("oneMapFc", f(one("3x3", "fcdrop") - one("2x2", "fcdrop"), 1)))
    put(("oneMapGap", f(one("2x2", "gap") - one("3x3", "gap"), 1)))
    assert min(m(k("3x3", "fc", "nobn")) - m(k("2x2", "fc", "nobn")), one("3x3", "fcdrop") - one("2x2", "fcdrop"),
               one("2x2", "gap") - one("3x3", "gap")) > 0  # the probes: 2x2 "still loses", "loses" with FC, "gains" with GAP
    put(("fiveMacsRatio", f(m(k("5x5"), "macs_eff_m") / m(k("3x3"), "macs_eff_m"), 1)))
    put(("fiveCost", f(g["3x3"] - g["5x5"])))
    put(("fiveGap", f(g["5x5"])))
    assert g["3x3"] - g["5x5"] > band3  # 5x5 "lands below"
    put(("trainGapFive", f(train(k("5x5")), 1)))
    assert train(k("5x5")) > train(k("3x3")) + 10  # "fits far more of the training set": the 5x5 loss is overfitting
    put(("fiveFc", f(fc["5x5"])))  # one seed (42)
    put(("fiveFcOverThree", f(fc["5x5"] - fc["3x3"])))
    assert fc["5x5"] - fc["3x3"] > alex and abs(fc["5x5"] - fc["11-5-3"]) < alex  # with FC: "above 3x3, level with 11-5-3-3-3"

    # D. INT8 (the flag: best FP32 epoch before 80 % of training)
    dq = A.int8 - A.fp32
    clean = dq[~A.early_best]
    put(("nUnflagged", i(len(clean))))
    put(("nFlagged", i(A.early_best.sum())))
    put(("intLo", s(clean.min())))
    put(("intHi", s(clean.max())))
    put(("intMedian", s(clean.median())))
    put(("flagIntLo", s(dq[A.early_best].min())))
    put(("flagIntHi", s(dq[A.early_best].max())))
    put(("flagLastEarly", i(A[A.early_best].best_ep.max() + 1)))  # best_ep counts from 0, the logs and the text from 1
    put(("flagFirstLate", i(A[~A.early_best].best_ep.min() + 1)))
    std = ~R.early_best & (R.key != "mobilenetv2") & ~R.exp.str.startswith("qat_clip")  # the recipe's QAT only, not the clipped variants
    both = pd.concat([clean, (R.int8 - R.fp32)[std]])
    put(("intLoAbs", f(-both.min())))
    mnv = sorted(_agree(p) for p in ("pcad/phase_11/phase_11_families/mobilenetv2/results/mobilenetv2_summary.json",
                                     "pcad/phase_12_finetune_pretrained_lr1e3/mobilenetv2/results/mobilenetv2_summary.json",
                                     "pcad/phase_12_finetune_pretrained_lr1e4/mobilenetv2/results/mobilenetv2_summary.json"))
    assert max(mnv) < 0.90
    for name, a in zip("ABC", mnv):
        put((f"mnvAgree{name}", f(a, 3)))
    put(("mnvLossLow", f(r("finetune_pretrained_lr1e4", "mobilenetv2") - r("finetune_pretrained_lr1e4", "mobilenetv2", "int8"))))
    put(("mnvScratchAgree", f(_agree("pcad/phase_11/phase_11_families/mobilenetv2_scratch/results/mobilenetv2_scratch_summary.json"))))
    put(("mnvScratchFP", f(m("mobilenetv2_scratch"))))
    put(("mnvScratchINT", f(m("mobilenetv2_scratch", "int8"))))
    assert r("finetune_pretrained_lr1e4", "mobilenetv2") - r("finetune_pretrained_lr1e4", "mobilenetv2", "int8") > -both.min()
    assert _agree("pcad/phase_11/phase_11_families/mobilenetv2_scratch/results/mobilenetv2_scratch_summary.json") >= 0.90
    assert abs(m("mobilenetv2_scratch", "int8") - m("mobilenetv2_scratch")) < alex  # from scratch it "keeps its accuracy"
    clip = {"families": m("mobilenetv2", "int8"), "finetune_lr1e3": r("finetune_pretrained_lr1e3", "mobilenetv2", "int8"),
            "finetune_lr1e4": r("finetune_pretrained_lr1e4", "mobilenetv2", "int8")}
    ag = [_agree(f"pcad/phase_12_qat_clip_p9999_{e}/mobilenetv2/results/mobilenetv2_summary.json") for e in clip]
    gain = [r(f"qat_clip_p9999_{e}", "mobilenetv2", "int8") - base for e, base in clip.items()]
    assert min(ag) >= 0.90
    put(("clipAgreeLo", f(min(ag), 3)))
    put(("clipAgreeHi", f(max(ag), 3)))
    put(("clipGainLo", f(min(gain), 1)))
    put(("clipGainHi", f(max(gain), 1)))
    put(("clipScratch", f(r("qat_clip_p9999_families", "mobilenetv2_scratch", "int8"))))
    assert min(gain) > 0 and abs(r("qat_clip_p9999_families", "mobilenetv2_scratch", "int8") - m("mobilenetv2_scratch", "int8")) < alex

    # E. robustness (Phase 12): 3x3 -> 2x2 in every scenario of its figure 04
    lr = {e: {kk: r(e, k(kk)) for kk in ("11-5-3", "3x3", "2x2")} for e in ("lr_half", "lr_double")}
    seed42 = {kk: A[(A.key == k(kk)) & (A.seed == 42)].fp32.iloc[0] for kk in ("3x3", "2x2")}
    ca = lambda kk: rm(f"alexnet_k{kk}_stride2_2pool2x2_map4_gap_bn_in32")  # noqa: E731
    cv = lambda kk: rm(f"vgg16_k{kk}_stride1_5pool2x2_map1_gap_bn_in32")  # noqa: E731
    costs = [lr[e]["3x3"] - lr[e]["2x2"] for e in lr] + [seed42["3x3"] - seed42["2x2"], g["3x3"] - g["2x2"],
                                                         ca("3x3") - ca("2x2"), v("3x3") - v("2x2"), cv("3x3") - cv("2x2"),
                                                         res("3x3") - res("2x2")]
    put(("robCostLo", f(min(costs), 1)))
    put(("robCostHi", f(max(costs), 1)))
    assert min(costs) > 0  # "costs ... in every scenario"
    nb = [alex] * 3 + [band3] * 4 + [bands[("resnet18", True)]["fp32"] / math.sqrt(3)]  # one run, then 3-seed means
    assert [c > b for c, b in zip(costs, nb)] == [False] + [True] * 7  # "past the seed noise everywhere but at the halved rate"
    cf = lambda kk: rm(f"alexnet_k{kk}_stride2_2pool2x2_map4_fcdrop_bn_in32")  # noqa: E731
    put(("cifarFcCost", f(cf("3x3") - cf("2x2"))))
    # PHASE11_LOG 2026-12-11 rule: on CIFAR-100 the FC penalty recurs and the FC aggravates it, both past the 3-seed-mean band
    assert cf("3x3") - cf("2x2") > band3 and (cf("3x3") - cf("2x2")) - (ca("3x3") - ca("2x2")) > band3
    lc = [lr[e]["3x3"] - lr[e]["2x2"] for e in lr]
    put(("lrCostLo", f(min(lc))))
    put(("lrCostHi", f(max(lc))))
    assert min(lc) == lc[0] < alex < lc[1]  # "by lrCostLo and lrCostHi pp, the first inside the single-run band, the second past it"
    # the same rule at lr 0.005 / 0.02, one run each: past the single-run band, FP32 and INT8
    lf = {e: {kk: r(e, k(kk, "fcdrop")) for kk in ("11-5-3", "3x3", "2x2")} for e in lr}
    for e in lr:
        for col in ("fp32", "int8"):
            fcc = r(e, k("3x3", "fcdrop"), col) - r(e, k("2x2", "fcdrop"), col)
            assert fcc > alex and fcc - (r(e, k("3x3"), col) - r(e, k("2x2"), col)) > alex, (e, col)
    lfc = [lf[e]["3x3"] - lf[e]["2x2"] for e in lr]
    put(("lrFcCostLo", f(min(lfc))))
    put(("lrFcCostHi", f(max(lfc))))
    excess = [a - b for a, b in zip(lfc, lc)] + [(cf("3x3") - cf("2x2")) - (ca("3x3") - ca("2x2"))]
    put(("fcExcessLo", f(min(excess), 1)))
    put(("fcExcessHi", f(max(excess), 1)))
    fo = [lf[e]["11-5-3"] - lf[e]["3x3"] for e in lr]
    # "3x3 stays below the original kernels at both rates, as in the main study; on CIFAR-100 they tie"
    assert min(fo) > alex and fc["11-5-3"] - fc["3x3"] > band3 and abs(cf("3x3") - cf("11-5-3")) < band3
    put(("fcOrigLrLo", f(min(fo))))
    put(("fcOrigLrHi", f(max(fo))))
    # the linear probe (PHASE15_LOG 2026-12-11): 3x3 - 2x2 of a pooled linear probe on the frozen bodies, 3-seed means
    pb = pd.read_csv(RES / "phase_15_distillation/probe.csv").query("probe == 'pooled'")
    pg = pb.pivot_table(index=["trained", "seed"], columns="kernel", values="test_top1")
    pg = (pg["3x3"] - pg["2x2"]).groupby(level="trained").agg(["mean", "size"])
    assert (pg["size"] == 3).all()
    put(("probeFc", f(pg.loc["fcdrop", "mean"])))
    put(("probeGap", f(pg.loc["gap", "mean"])))
    # "more than the gap between the whole networks", and the two trainings differ past the band of 3-seed means
    assert pg.loc["fcdrop", "mean"] > fc["3x3"] - fc["2x2"] and pg.loc["fcdrop", "mean"] - pg.loc["gap", "mean"] > band3
    assert all(abs(lr[e]["3x3"] - lr[e]["11-5-3"]) <= alex for e in lr)
    assert min(g["3x3"] - g["11-5-3"], ca("3x3") - ca("11-5-3")) > -alex  # AlexNet: original -> 3x3 "ties or helps slightly"
    up_ = [lr["lr_double"][kk] - g[kk] for kk in ("11-5-3", "3x3", "2x2")]
    assert min(up_) > 0
    put(("lrUpLo", f(min(up_), 1)))
    put(("lrUpHi", f(max(up_), 1)))
    ro = med("Kernel 7-3 (ResNet) → 3×3").fp32_median
    assert abs(abs(ro) - bands[("resnet18", True)]["fp32"]) < 0.05  # "at the edge of the single-seed band" (2026-12-23)
    put(("resOrigThree", s(ro)))
    taus = [kendalltau([g[kk] for kk in ks], [fam(kk) for kk in ks]).statistic
            for ks, fam in ((("11-5-3", "3x3", "alt3-2", "2x2"), ca),)]
    vk = ("3x3", "alt3-2", "2x2")
    taus.append(kendalltau([m(f"vgg16_k{kk}_stride1_5pool2x2_map2_gap_bn") for kk in vk], [cv(kk) for kk in vk]).statistic)
    assert len(set(round(t, 6) for t in taus)) == 1
    put(("tauCifar", f(taus[0], 0) if taus[0] == 1 else f(taus[0])))
    ft = R[R.exp == "finetune_pretrained_lr1e3"]
    gains = []
    for row in ft.itertuples():
        lo = r("finetune_pretrained_lr1e4", row.key)
        assert row.fp32 > lo, row.key
        scratch = "mobilenetv2_scratch" if row.key == "mobilenetv2" else row.key.removesuffix("_pretrained")
        gains.append(row.fp32 - m(scratch))
    put(("ftVgg", f(r("finetune_pretrained_lr1e3", "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn_pretrained"))))
    put(("ftGainLo", f(min(gains), 1)))
    put(("ftGainHi", f(max(gains), 1)))

    # F. the Winograd share (stride 1, dilation 1, groups 1, 2x2 or 3x3: design_figures.winograd_share) and F(2,r) arithmetic
    def share(exp, key):
        return _share(_layers(exp, key), m(key, "macs_eff_m"))

    put(("shareThree", f(share("kernel_head_bn", k("3x3")), 1)))
    put(("shareTwo", f(share("kernel_head_bn", k("2x2")), 1)))
    put(("shareOrig", f(share("kernel_head_bn", k("11-5-3")), 1)))
    put(("shareVgg", f(share("vgg_kernel_head", "vgg16_k3x3_stride1_5pool2x2_map2_gap_bn"), 1)))
    put(("shareMnv", f(share("families", "mobilenetv2_scratch"), 1)))
    # (m + r - 1)^2 / (m^2 r^2): F(2,3) for 3x3; 2x2 under F(2,2) (same output tile) or F(3,2) (same 4x4 input tile as F(2,3),
    # the mode an F(2,3) engine runs 2x2 in: schmitz_iscas_2027)
    f22 = {3: 16 / 36, 2: 9 / 16}
    f32 = {3: 16 / 36, 2: 16 / 36}

    def wino(key, ratio=f22):
        el = _eligible(_layers("kernel_head_bn", key))
        return m(key, "macs_eff_m") - sum(mac for _, mac in el) / 1e6 + sum(mac * ratio[r_] for r_, mac in el) / 1e6

    put(("gapThreeMacs", i(m(k("3x3"), "macs_eff_m"))))
    put(("gapTwoMacs", i(m(k("2x2"), "macs_eff_m"))))
    put(("winoThree", i(wino(k("3x3")))))
    put(("winoTwo", i(wino(k("2x2")))))
    put(("winoTwoAlt", i(wino(k("2x2"), f32))))
    put(("directRatio", f(m(k("3x3"), "macs_eff_m") / m(k("2x2"), "macs_eff_m"), 1)))
    put(("winoRatio", f(wino(k("3x3")) / wino(k("2x2")), 1)))
    put(("winoRatioAlt", f(wino(k("3x3")) / wino(k("2x2"), f32), 1)))

    # The same with whole tiles, as an engine runs them: ceil(side / m)^2 tiles of (m + r - 1)^2 products per channel pair.
    # The eligible maps (16x16, 8x8) are multiples of 2, not of 3: F(3,2) then costs exactly what F(2,2) does.
    def tiled(key, tile):  # tile: kernel -> output tile m
        el = _eligible_layers(_layers("kernel_head_bn", key))
        mults = sum(math.ceil(_side(l) / tile[l["kernel_size"][0]]) ** 2
                    * (tile[l["kernel_size"][0]] + l["kernel_size"][0] - 1) ** 2 * l["in_channels"] * l["out_channels"]
                    for l in el)
        return m(key, "macs_eff_m") - sum(l["macs"] for l in el) / 1e6 + mults / 1e6

    assert math.isclose(tiled(k("3x3"), {3: 2}), wino(k("3x3"))) and math.isclose(tiled(k("2x2"), {2: 2}), wino(k("2x2")))
    assert math.isclose(tiled(k("2x2"), {2: 3}), wino(k("2x2")))  # F(3,2) with whole tiles = F(2,2) on these maps
    # tab:engine: direct MACs, the eligible share and the multiplications with m x m output tiles for both kernels (_engine,
    # as paper 3); the AlexNets' eligible maps (16, 8) are multiples of 2 and 4, so whole tiles cost exactly that
    eng = lambda exp, key, t: _engine(_layers(exp, key), m(key, "macs_eff_m"), t)  # noqa: E731
    for kk in ("3x3", "2x2"):
        for t in (2, 4):
            assert math.isclose(tiled(k(kk), {int(kk[0]): t}), eng("kernel_head_bn", k(kk), t))
    four = eng("kernel_head_bn", k("3x3"), 4) / eng("kernel_head_bn", k("2x2"), 4)
    assert four < wino(k("3x3")) / wino(k("2x2"))  # the text: the advantage shrinks further with 4x4 tiles
    put(("winoRatioFour", f(four, 1)))
    rows = [("AlexNet \\mbox{11-5-3-3-3}", "kernel_head_bn", k("11-5-3")), ("AlexNet $3\\times3$", "kernel_head_bn", k("3x3")),
            ("AlexNet alternating 3-2", "kernel_head_bn", k("alt3-2")), ("AlexNet $2\\times2$", "kernel_head_bn", k("2x2")),
            ("VGG16 $3\\times3$", "vgg_kernel_head", "vgg16_k3x3_stride1_5pool2x2_map2_gap_bn"),
            ("MobileNetV2$^\\dagger$", "families", "mobilenetv2_scratch")]
    assert all(A[A.key == key].seed.nunique() == (1 if "dagger" in name else 3) for name, _, key in rows)  # the caption's seeds
    put(("engRows", "\n".join(
        f"{name} & {f(m(key))} & {i(m(key, 'macs_eff_m'))} & {f(share(exp, key), 1)} & {f(eng(exp, key, 2), 1)} & "
        f"{f(eng(exp, key, 4), 1)} \\\\" for name, exp, key in rows)))  # one decimal: the text's ratios recompute from it
    # Cycles of the 3x3 net's eligible convs on the group's F(2,3) engine (bit-exact xsim, 64 px; the gate64 copy that
    # scripts/phase14/throughput_64px.py reads), and the 2x2 net's if a tile cost the same in the F(3,2) mode: per conv,
    # cycles * ceil(side / 3)^2 / ceil(side / 2)^2 -- an upper bound on the gain, as a conv's fixed cost does not shrink.
    g = json.loads((RES / "phase_14_winograd_numerics/gate64/f23/alexnet_3x3_fc_fpga.json").read_text())
    el3 = _eligible_layers(_layers("kernel_head_bn", k("3x3")))
    assert [(x["out"], x["n_ic"], x["c_out"]) for x in g["layers"]] == [
        (_side(l), l["in_channels"], l["out_channels"]) for l in el3]  # the record is this net's geometry
    cyc = sum(x["ciclos"] for x in g["layers"])
    assert g["bit_exact"] and cyc == g["cycles_total"]
    est = sum(x["ciclos"] * math.ceil(x["out"] / 3) ** 2 / math.ceil(x["out"] / 2) ** 2 for x in g["layers"])
    put(("cyclesThree", f"{cyc:,}".replace(",", "{,}")))
    put(("cyclesTwoEst", f"{round(est, -2):,.0f}".replace(",", "{,}")))
    put(("cyclesRatio", f(cyc / est, 1)))
    return out


# The compensation families of Phase 11 (seed 42; Fire, FireBypass, FinalBottleneckResidual also at 43 / 44 in Phase 13), as
# paper 3's table names them; "(FC)" = a large FC classifier, the rest end on GAP. Pretrained MobileNetV2 stays out: paper 1's.
FAMILIES = {"alexnet_small_kernel_with_bn": "SmallKernel + BN", "tinymobilenetv2": "TinyMobileNetV2",
            "alexnet_residual": "Residual (FC)", "alexnet_final_bottleneck_residual": "Bottleneck + skip",
            "alexnet_fire_bypass": "Fire + bypass", "alexnet_final_fire_residual": "Fire + skip",
            "alexnet_factorized": "Factorized (FC)", "alexnet_fire": "Fire", "vgg_style": "VGG-style",
            "alexnet_final_bottleneck_fire": "Bottleneck stem + Fire", "alexnet_bottleneck": "Bottleneck",
            "alexnet_dilated_gap": "Dilated", "tinyhybridnet": "TinyHybridNet", "mobilenetv2_scratch": "MobileNetV2",
            "alexnet_dilated_fc": "Dilated (FC)", "alexnet_depthwisesep": "Depthwise separable",
            "alexnet_groupconv": "Grouped (FC)", "alexnet_final_depthwise_fire": "Depthwise stem + Fire"}


@cache
def recovery():
    """Paper 3: the large first conv (Phase 11's large_stem), Phase 13 (the 24 hybrids, Bottleneck / Fire units), the
    compensation families (Phase 11, seeds 43 / 44 in Phase 13) and Phase 15 (distillation)."""
    from scripts.phase11.analyze_geometry import load, noise_bands
    from scripts.phase11.design_figures import frame

    A = pd.read_csv(RES / "phase_11_kernel_size_comparison/all_runs.csv")
    H = pd.read_csv(RES / "phase_13_hybrids/all_runs.csv")
    C = pd.read_csv(RES / "phase_13_hybrids/contrasts.csv")
    CS = pd.read_csv(RES / "phase_13_hybrids/contrasts_by_seed.csv")
    B = pd.read_csv(RES / "phase_13_bottleneck_fire/all_runs.csv")
    BC = pd.read_csv(RES / "phase_13_bottleneck_fire/contrasts.csv")
    KD = pd.read_csv(RES / "phase_15_distillation/gap_closed.csv").set_index(["kind", "seed"])
    out = []
    put = out.append

    def m(df, key, col="fp32", n=None):
        v = df[df.key == key][col]
        assert len(v) and (n is None or len(v) == n), (key, len(v))
        return acc(v.mean()) if col in ("fp32", "int8") else v.mean()

    def h(kern, body="", stride=2, head="gap"):  # a cell of the 64-px AlexNet with BN
        return f"alexnet_k{kern}{body}_stride{stride}_2pool2x2_map{8 if stride == 2 else 16}_{head}_bn"

    def g42(key):
        v = H[(H.key == key) & (H.seed == 42)].fp32
        assert len(v) == 1, key
        return v.iloc[0]

    bands = noise_bands(frame())
    alex = bands[("alexnet", True)]["fp32"]
    band3 = alex / math.sqrt(3)
    put(("bandAlex", f(alex, 1)))
    put(("bandMean", f(band3)))
    put(("itersK", i(math.ceil(500 * math.ceil(100_000 * 0.9 / 128) / 1000))))  # as kernel()
    two_body = "stacked|residual"

    # Fig. 1: the path (scripts/phase13/hybrids.py:PATH), from the unadapted AlexNet to the best hybrid
    put(("pathStart", f(m(H, "alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn"))))
    put(("pathKernelCost", f(m(H, h("11-5-3")) - m(H, h("2x2")))))
    put(("pathKernelMacs", i(100 * (1 - m(H, h("2x2"), "macs_eff_m") / m(H, h("11-5-3"), "macs_eff_m")))))

    # A. a large first conv on a small body (3 seeds each)
    st2, st3 = h("11-2"), h("11-3")
    put(("stemTwoFP", f(m(H, st2, n=3))))
    put(("stemTwoINT", f(m(H, st2, "int8", n=3))))
    put(("stemTwoMacs", i(m(H, st2, "macs_eff_m"))))
    put(("stemThreeFP", f(m(H, st3, n=3))))
    put(("stemThreeMacs", i(m(H, st3, "macs_eff_m"))))
    put(("baseTwoFP", f(m(H, h("2x2"), n=3))))
    put(("baseThreeFP", f(m(H, h("3x3"), n=3))))
    put(("baseThreeMacs", i(m(H, h("3x3"), "macs_eff_m"))))
    put(("baseOrigFP", f(m(H, h("11-5-3"), n=3))))
    put(("baseOrigMacs", i(m(H, h("11-5-3"), "macs_eff_m"))))
    assert m(H, st2) > max(m(H, h("3x3")), m(H, h("11-5-3"))) + band3
    assert m(H, st3) - m(H, h("3x3")) < m(H, st2) - m(H, h("2x2"))  # "on a 3x3 body it gains less"
    put(("stemShareTwo", f(_share(_layers("kernel_head_bn", h("2x2")), m(H, h("2x2"), "macs_eff_m")), 1)))
    put(("stemShareStem", f(_share(_layers("large_stem", st2), m(H, st2, "macs_eff_m")), 1)))
    fc2, fc11 = m(A, h("2x2", head="fcdrop"), n=3), m(A, h("11-2", head="fcdrop"), n=3)
    fc3 = m(A, h("3x3", head="fcdrop"), n=3)
    assert fc2 < fc11 < fc3
    put(("stemFcTwo", f(fc2)))
    put(("stemFcStem", f(fc11)))
    put(("stemFcThree", f(fc3)))

    # B. the 24 cells (seed 42): one row per factor, B - A over its matched pairs
    FACT = [("stride da conv1: 2 → 1", "conv1 stride $2\\rightarrow1$"),
            ("corpo: 5 convs → 2 por estágio", "5 convs $\\rightarrow$ two per stage"),
            ("kernel do corpo: 3×3 → 2×2", "Body $3\\times3\\rightarrow2\\times2$"),
            ("corpo: 2 por estágio → + atalho residual", "Two per stage $\\rightarrow$ + skip"),
            ("conv1: kernel do corpo → 11×11", "conv1 $\\rightarrow11\\times11$")]
    assert set(C.factor) == {fac for fac, _ in FACT}
    put(("factorRows", "\n".join(
        f"{label} & {s(c.d_fp32.median())} & {s(c.d_int8.median())} & {(c.d_fp32 > 0).sum()}/{len(c)} & "
        f"{s(c.d_fp32.min())} to {s(c.d_fp32.max())} \\\\" for fac, label in FACT for c in [C[C.factor == fac]])))
    fac = lambda name: C[C.factor == name]  # noqa: E731
    stride, stack = fac("stride da conv1: 2 → 1"), fac("corpo: 5 convs → 2 por estágio")
    assert (stride.d_fp32 > 0).all() and (stack.d_fp32 > 0).all()
    put(("strideMacs", i(stride.macs_change_pct.median())))
    put(("stackMacsLo", i(stack.macs_change_pct.min())))
    put(("stackMacsHi", i(stack.macs_change_pct.max())))
    kc = fac("kernel do corpo: 3×3 → 2×2")
    five, two = kc[~kc.A.str.contains(two_body)], kc[kc.A.str.contains(two_body)]
    assert (two.d_fp32 > 0).all()
    put(("kerFiveLo", s(five.d_fp32.min())))
    put(("kerFiveHi", s(five.d_fp32.max())))
    put(("kerTwoN", i(len(two))))
    put(("kerTwoLo", s(two.d_fp32.min())))
    put(("kerTwoHi", s(two.d_fp32.max())))
    put(("kerTwoMed", s(two.d_fp32.median(), 1)))
    put(("kerTwoOver", i((two.d_fp32 > alex).sum())))
    put(("kerMacs", i(-kc.macs_change_pct.median())))
    skip = fac("corpo: 2 por estágio → + atalho residual")
    assert skip.d_fp32.abs().max() < alex and (skip.d_fp32 > 0).any() and (skip.d_fp32 < 0).any()  # inside the band, "changes sign"
    sc = fac("conv1: kernel do corpo → 11×11")
    sfive, stwo = sc[~sc.A.str.contains(two_body)], sc[sc.A.str.contains(two_body)]
    s2p, s1p = sfive[sfive.A.str.contains("stride2")], sfive[~sfive.A.str.contains("stride2")]
    assert (s2p.d_fp32 > alex).all() and (s1p.d_fp32.abs() < alex).all()  # "beyond the band only at stride 2"
    put(("stemFiveSTwoThree", s(s2p[s2p.A.str.contains("k3x3")].d_fp32.iloc[0])))
    put(("stemFiveSTwoTwo", s(s2p[s2p.A.str.contains("k2x2")].d_fp32.iloc[0])))
    put(("stemTwoMed", s(stwo.d_fp32.median())))
    assert stwo.d_fp32.max() < alex < sfive.d_fp32.max()  # "helps only the five-convolution body"
    grid = set(C.A) | set(C.B)
    assert len(grid) == 24
    put(("cellsOne", i(sum(H[H.key == key].seed.nunique() == 1 for key in grid))))
    add = {}
    for name, kk in (("Three", "3x3"), ("Two", "2x2")):  # do the two largest gains add up?
        base = g42(h(kk))
        gs, g1 = g42(h(kk, "stacked")) - base, g42(h(kk, "", 1)) - base
        put((f"add{name}Base", f(base)))
        put((f"add{name}Stack", s(gs)))
        put((f"add{name}Stride", s(g1)))
        put((f"add{name}Sum", f(base + gs + g1)))
        put((f"add{name}Meas", f(g42(h(kk, "stacked", 1)))))
        assert g42(h(kk, "stacked", 1)) < base + gs + g1
        add[kk] = (gs, base + gs + g1, base + gs + g1 - g42(h(kk, "stacked", 1)))  # stacking gain, prediction, combination loss
    # the text: stacking helps the 2x2 body about twice as much, the prediction already puts it ahead, and it also loses less
    assert add["2x2"][0] > 1.8 * add["3x3"][0] and add["2x2"][1] > add["3x3"][1] and add["2x2"][2] < add["3x3"][2]
    # the shortfall is an interaction of four single runs (both - stack - stride + base): SD 2 sigma, so its band (2 SD) is
    # sqrt(2) times a two-run difference's; the text: beyond it on the 3x3 body, inside it on the 2x2 one
    band4 = alex * math.sqrt(2)
    put(("bandInter", f(band4)))
    put(("addThreeInter", s(-add["3x3"][2])))
    put(("addTwoInter", s(-add["2x2"][2])))
    assert add["3x3"][2] > band4 > add["2x2"][2]

    # the body kernel at stride 1, two per stage, at every seed
    by_seed = lambda factor, a: CS[(CS.factor == factor) & (CS.A == a)].sort_values("seed").d_fp32  # noqa: E731
    ns = by_seed("kernel do corpo: 3×3 → 2×2", h("3x3", "stacked", 1))
    sk = by_seed("kernel do corpo: 3×3 → 2×2", h("3x3", "residual", 1))
    assert len(ns) == len(sk) == 3 and (ns > 0).all() and (sk > 0).sum() == 2
    put(("seedPlainLo", s(ns.min())))
    put(("seedPlainHi", s(ns.max())))
    put(("seedSkipList", ", ".join(s(x) for x in sk)))
    r3 = H[(H.key == h("3x3", "residual", 1))].set_index("seed").fp32
    assert r3.idxmax() == 44
    put(("threeSkipBest", f(r3.max())))
    s3 = by_seed("corpo: 2 por estágio → + atalho residual", h("3x3", "stacked", 1))
    s2 = by_seed("corpo: 2 por estágio → + atalho residual", h("2x2", "stacked", 1))
    assert len(s3) == len(s2) == 3 and (s3 > 0).all() and (s2 > 0).any() and (s2 < 0).any()
    assert s3.mean() > band3 > abs(s2.mean())  # the Fire rule (same sign at 3 seeds, mean past the band): resolved on 3x3 only
    put(("skipThreeMean", s(s3.mean())))
    put(("skipThreeLo", s(s3.min())))
    put(("skipThreeHi", s(s3.max())))
    put(("skipTwoMean", s(s2.mean())))

    # C. the best cells against VGG16 3x3 (GAP + BN), 3 seeds each
    vgg = "vgg16_k3x3_stride1_5pool2x2_map2_gap_bn"
    best = {"Plain": h("2x2", "stacked", 1), "Skip": h("2x2", "residual", 1), "Stem": h("11-2", "residual", 1)}
    vbest = H[H.key == vgg].fp32.max()
    for name, key in best.items():
        assert H[H.key == key].fp32.min() > vbest, key
        put((f"best{name}FP", f(m(H, key, n=3))))
        put((f"best{name}INT", f(m(H, key, "int8", n=3))))
        put((f"best{name}Worst", f(H[H.key == key].fp32.min())))
    fps = [m(H, key) for key in best.values()]
    assert max(fps) - min(fps) < band3  # the three are tied
    put(("bestPlainParams", f(m(H, best["Plain"], "params_m"))))
    put(("bestPlainMacs", i(m(H, best["Plain"], "macs_eff_m"))))
    put(("vggFP", f(m(H, vgg, n=3))))
    put(("vggINT", f(m(H, vgg, "int8", n=3))))
    put(("vggBestSeed", f(vbest)))
    put(("vggParams", f(m(H, vgg, "params_m"))))
    put(("vggMacs", i(m(H, vgg, "macs_eff_m"))))
    put(("paramsRatio", f(acc(m(H, vgg, "params_m")) / acc(m(H, best["Plain"], "params_m")), 1)))  # of the printed values
    # the same two on a Winograd engine with m x m output tiles for both kernels: a 2x2 kernel saves less there than a 3x3
    lay2, layv = _layers("hybrids", best["Plain"], phase="phase_13_"), _layers("vgg_kernel_head", vgg)
    eng = {t: 100 * _engine(lay2, m(H, best["Plain"], "macs_eff_m"), t) / _engine(layv, m(H, vgg, "macs_eff_m"), t)
           for t in (2, 4, 6)}
    assert eng[2] < 100 < eng[6] and abs(eng[4] - 100) < 5, eng  # the text: "about as many multiplications" with 4x4 tiles
    for name, t in (("Two", 2), ("Four", 4), ("Six", 6)):
        put((f"engineVgg{name}", i(eng[t])))
    put(("plainThreeFP", f(m(H, h("3x3", "stacked", 1), n=3))))
    put(("skipThreeFP", f(m(H, h("3x3", "residual", 1), n=3))))
    assert m(H, vgg) - m(H, h("3x3", "stacked", 1)) > band3 and abs(m(H, h("3x3", "residual", 1)) - m(H, vgg)) < band3  # below / ties VGG16
    # that 3x3 net on the packed datapath (Phase 14's k3x3stacked arms): arm - FP32 after QAT, the mean of seeds 42-44
    # (PHASE14_LOG 2026-12-16 rule B: the assertion below on the 3-seed means)
    K = pd.read_csv(RES / "phase_14_winograd_numerics/k3x3stacked.csv")
    assert (K.net == h("3x3", "stacked", 1)).all() and sorted(K.seed.unique()) == [42, 43, 44]
    K = K.groupby("variant").d.mean()
    put(("packedTwo", s(K["f23"])))
    put(("packedFourC", s(K["f43c"])))
    put(("packedSixC", f(-K["f63c"])))
    assert min(K["f23"], K["f43c"]) > -alex and -K["f63c"] > alex  # "keeps its accuracy ... and loses packedSixC"
    # the 2x2 nets on the engine's 2x2 mode, F(3,2) (Phase 14 waves 3-4; PHASE14_LOG 2026-12-16 rule A): per net the mean of
    # seeds 42-44 of arm - same-seed FP32 after QAT
    d32 = _wino_mean("f32_pack")
    assert len(d32) == 4 and best["Plain"] in d32, sorted(d32)
    assert min(d32.values()) > -alex  # every mean above -bandAlex: "keep their accuracy"
    put(("twoModeBest", s(d32[best["Plain"]], 1)))
    put(("twoModeLo", s(min(d32.values()), 1)))
    put(("twoModeHi", s(max(d32.values()), 1)))
    put(("bestShare", f(m(B, best["Plain"], "winograd_pct"), 1)))
    # the strongest 3x3 nets under the same recipe: Phase 14's accelerator versions (stride-2 convs -> stride 1 + pool, GAP),
    # FP32 seed 42 (runs.csv, from each net's test logits); multiplications on a 4x4-tile engine as above
    W = pd.read_csv(RES / "phase_14_winograd_numerics/runs.csv")
    W = W[W.variant == "f23"].set_index("net").fp32
    ref = []  # tab:refs: (name, FP32, params M, MACs M, Winograd share %, multiplications M with 4x4 tiles)
    for name, key, lay in (("All-$2\\by2$ (Table~\\ref{tab:best})$^\\ast$", best["Plain"], lay2), ("VGG16$^\\ast$", vgg, layv)):
        mm = m(H, key, "macs_eff_m")
        ref.append((name, m(H, key, n=3), m(H, key, "params_m"), mm, _share(lay, mm), _engine(lay, mm, 4)))
    for name, net in (("GoogLeNet", "googlenet_fpga"), ("WRN-28-2", "wrn_28_2_fpga"), ("ResNet-18", "resnet18_fpga")):
        sm = _summary(f"*/phase_14_winograd_f23_pack/{net}/results/{net}_summary.json")
        lay, mm = _layers("f23_pack", net, phase="phase_14_winograd_"), sm["macs"] / 1e6
        ref.append((name, W[net], sm["params_m"], mm, _share(lay, mm), _engine(lay, mm, 4)))
    put(("refRows", "\n".join(f"{n} & {f(a)} & {f(p)} & {i(mm)} & {f(sh, 1)} & {i(e4)} \\\\" for n, a, p, mm, sh, e4 in ref)))
    R_ = {r[0]: r for r in ref}
    best_r, goog, wrn, res = R_[ref[0][0]], R_["GoogLeNet"], R_["WRN-28-2"], R_["ResNet-18"]
    put(("refGoogFP", f(goog[1])))
    put(("refGoogShare", i(goog[4])))
    put(("refWrnFP", f(wrn[1])))
    # the text: GoogLeNet above (past a single run's band), WRN-28-2 tied, ResNet-18 below; WRN-28-2 with fewer parameters,
    # GoogLeNet with more and more of its work outside the engine; all three need fewer 4x4-tile multiplications
    assert goog[1] - best_r[1] > alex and abs(wrn[1] - best_r[1]) < alex and res[1] < best_r[1]
    assert wrn[2] < best_r[2] < goog[2] and goog[4] < 80 < best_r[4] and max(r[5] for r in (goog, wrn, res)) < best_r[5]

    # D. Bottleneck and Fire units on the stride-1 body without skip
    one, twos = BC[BC.per_stage == 1], BC[BC.per_stage == 2]
    unit = one[one.factor != "Bottleneck → Fire"]
    assert (unit.d_fp32 < -alex).all()
    put(("oneLossLo", f(-unit.d_fp32.max())))
    put(("oneLossHi", f(-unit.d_fp32.min())))
    put(("oneParamsLo", i(-unit.params_change_pct.max())))
    put(("oneParamsHi", i(-unit.params_change_pct.min())))
    put(("oneMacsLo", i(-unit.macs_change_pct.max())))
    put(("oneMacsHi", i(-unit.macs_change_pct.min())))
    bf = lambda d, kk: d[(d.factor == "Bottleneck → Fire") & (d.kernel == kk)].d_fp32.iloc[0]  # noqa: E731
    assert bf(one, "3x3") < 0 and bf(one, "2x2") < 0 and bf(twos, "3x3") > 0 and bf(twos, "2x2") > 0
    put(("oneBotThree", f(-bf(one, "3x3"))))
    put(("oneBotTwo", f(-bf(one, "2x2"))))
    put(("twoFireThree", f(bf(twos, "3x3"))))
    put(("twoFireTwo", f(bf(twos, "2x2"))))
    u = lambda kk, un: f"alexnet_k{kk}{un}stacked_stride1_2pool2x2_map16_gap_bn"  # noqa: E731
    for name, kk in (("Two", "2x2"), ("Three", "3x3")):
        fire, plain = u(kk, "fire"), h(kk, "stacked", 1)
        d = [B[(B.key == fire) & (B.seed == sd)].fp32.iloc[0] - B[(B.key == plain) & (B.seed == sd)].fp32.iloc[0] for sd in (42, 43, 44)]
        assert len({x > 0 for x in d}) == 1 and abs(sum(d) / 3) > band3
        put((f"fire{name}Seeds", ", ".join(s(x) for x in d)))
        put((f"fire{name}FP", f(m(B, fire, n=3))))
        put((f"fire{name}PlainFP", f(m(B, plain, n=3))))
        put((f"fire{name}Diff", s(m(B, fire) - m(B, plain))))
        put((f"fire{name}INT", f(m(B, fire, "int8", n=3))))
        put((f"fire{name}PlainINT", f(m(B, plain, "int8", n=3))))
        put((f"fire{name}DiffINT", s(m(B, fire, "int8") - m(B, plain, "int8"))))
        assert abs(m(B, fire) - m(B, plain)) < 1  # the conclusion: "within a point of the plain body"
        put((f"fire{name}Cost", i(100 * m(B, fire, "macs_eff_m") / m(B, plain, "macs_eff_m"))))
        put((f"fire{name}Share", f(m(B, fire, "winograd_pct"), 1)))
    bot = lambda kk: twos[(twos.factor == "conv → Bottleneck") & (twos.kernel == kk)].d_fp32.iloc[0]  # noqa: E731
    put(("botTwoThree", s(bot("3x3"))))
    put(("botTwoTwo", s(bot("2x2"))))
    assert abs(bot("3x3")) < alex < -bot("2x2")  # "+0.40 (3x3, a tie)"
    assert abs(m(B, u("2x2", "fire")) - m(B, u("3x3", "fire"))) < band3 < abs(
        m(B, h("2x2", "stacked", 1)) - m(B, h("3x3", "stacked", 1)))  # with Fire the kernels "end together", the plain bodies apart
    units = B[B.key.str.contains("bottleneck|fire")]
    put(("unitsOne", i(sum(units.groupby("key").seed.nunique() == 1))))
    put(("unitsN", i(units.key.nunique())))
    bots = B[B.key.str.contains("bottleneck")].winograd_pct
    put(("botShareLo", i(bots.min())))
    put(("botShareHi", i(bots.max())))
    f3 = u("3x3", "fire")
    lay = _layers("bottleneck_fire", f3, phase="phase_13_")
    put(("fireThreeWinoM", i(sum(mac for _, mac in _eligible(lay)) / 1e6)))
    put(("fireThreeOneM", i(sum(l["macs"] for l in lay.values() if l["type"] == "Conv2d" and l["kernel_size"] == [1, 1]) / 1e6)))
    p3 = h("3x3", "stacked", 1)
    plain_w = m(B, p3, "macs_eff_m") * m(B, p3, "winograd_pct") / 100
    put(("plainThreeWinoM", i(plain_w)))
    put(("fireThreeWinoRatio", f(plain_w / (sum(mac for _, mac in _eligible(lay)) / 1e6), 1)))

    # E. the compensation families under the one recipe
    fam = pd.concat([A[A.exp == "families"], load(prefix="phase_13_families")], ignore_index=True)
    fam = fam[fam.key.isin(FAMILIES)]
    assert set(fam.key) == set(FAMILIES)
    agg = fam.groupby("key").agg(fp32=("fp32", "mean"), int8=("int8", "mean"), n=("seed", "nunique"),
                                 params=("params_m", "first"), macs=("macs_eff_m", "first"))
    agg[["fp32", "int8"]] = agg[["fp32", "int8"]].map(acc)
    agg["share"] = [_share(_layers("families", k_), agg.loc[k_, "macs"]) for k_ in agg.index]
    agg = agg.sort_values("fp32", ascending=False)

    def bold(v, col):  # the highest of an accuracy column in bold (\best, the papers' preamble)
        return f"\\best{{{f(v)}}}" if v == col.max() else f(v)

    put(("famRows", "\n".join(
        f"{FAMILIES[k_]}{'$^\\dagger$' if r_.n == 3 else ''} & {bold(r_.fp32, agg.fp32)} & {bold(r_.int8, agg.int8)} & "
        f"{f(r_.params)} & {i(r_.macs)} & "
        f"{f(r_.share, 1)} \\\\" for k_, r_ in agg.iterrows())))
    put(("famN", i(len(agg))))
    sd = fam.pivot_table(index="seed", columns="key", values="fp32")
    byp = (sd["alexnet_fire_bypass"] - sd["alexnet_fire"]).dropna()
    assert len(byp) == 3 and (byp > 0).all() and byp.mean() > band3
    put(("fireFP", f(agg.loc["alexnet_fire", "fp32"])))
    put(("bypassFP", f(agg.loc["alexnet_fire_bypass", "fp32"])))
    put(("bypassLo", s(byp.min())))
    put(("bypassHi", s(byp.max())))
    put(("bypassMean", s(agg.loc["alexnet_fire_bypass", "fp32"] - agg.loc["alexnet_fire", "fp32"])))  # the table's means
    put(("bypassMeanINT", s(agg.loc["alexnet_fire_bypass", "int8"] - agg.loc["alexnet_fire", "int8"])))
    fbr = agg.loc["alexnet_final_bottleneck_residual"]
    assert fbr.fp32 > agg.loc["alexnet_fire_bypass", "fp32"] + band3
    ahead = (sd["alexnet_final_bottleneck_residual"] - sd["alexnet_fire_bypass"]).dropna()
    assert len(ahead) == 3 and (ahead > 0).all()  # "stays ahead of Fire with bypass at three seeds"
    assert 0.25 < fbr.macs / agg.loc["alexnet_fire_bypass", "macs"] < 0.4  # "with a third of its MACs"
    put(("fbrFP", f(fbr.fp32)))
    put(("fbrMacs", i(fbr.macs)))
    put(("fbrShare", f(fbr.share, 1)))
    put(("bypassMacs", i(agg.loc["alexnet_fire_bypass", "macs"])))
    cheap = agg.loc[["alexnet_fire", "alexnet_fire_bypass", "alexnet_final_fire_residual", "alexnet_final_bottleneck_fire",
                     "alexnet_final_bottleneck_residual", "alexnet_bottleneck"]]
    put(("cheapLo", f(cheap.fp32.min())))
    put(("cheapHi", f(cheap.fp32.max())))
    top = agg.index[0]
    assert top == "tinymobilenetv2" and agg.fp32.max() < m(H, best["Plain"])
    put(("tmnFP", f(agg.loc[top, "fp32"])))
    put(("tmnMacs", i(agg.loc[top, "macs"])))
    put(("tmnShare", f(agg.loc[top, "share"], 1)))
    put(("skbFP", f(agg.loc["alexnet_small_kernel_with_bn", "fp32"])))
    put(("skbShare", f(agg.loc["alexnet_small_kernel_with_bn", "share"], 1)))
    dw = agg.loc[["alexnet_depthwisesep", "mobilenetv2_scratch", "alexnet_final_depthwise_fire", "tinyhybridnet"]]
    # the text: they sit at the bottom of the table with the grouped and dilated FC networks, and nothing else
    assert set(agg.fp32.nsmallest(len(dw) + 2).index) == set(dw.index) | {"alexnet_groupconv", "alexnet_dilated_fc"}
    put(("dwLo", f(dw.fp32.min())))
    put(("dwHi", f(dw.fp32.max())))

    # F. distillation (Phase 15): gap closed = gain(2x2) - gain(3x3), FP32 and INT8, 3 seeds
    soft, hard = KD.loc[("soft", "mean")], KD.loc[("hard", "mean")]
    hs = KD.loc["hard"].drop("mean").fp32_gap_closed.astype(float)
    ss = KD.loc["soft"].drop("mean").fp32_gap_closed.astype(float)
    assert (ss > 0.8).all() and soft.fp32_gap_closed > 0.8 and soft.int8_gap_closed > 0.8 and abs(hard.fp32_gap_closed) < 0.8
    # every number below from the four 3-seed means at their printed 2 decimals, so gap - gap after = gap closed on the page
    a = {f"{p}_{w}_{n}": acc(float(soft[f"{p}_{w}_{n}"])) for p in ("fp32", "int8") for w in ("base", "kd") for n in ("2x2", "3x3")}
    gain = {(p, n): a[f"{p}_kd_{n}"] - a[f"{p}_base_{n}"] for p in ("fp32", "int8") for n in ("2x2", "3x3")}
    closed = {p: gain[(p, "2x2")] - gain[(p, "3x3")] for p in ("fp32", "int8")}
    assert all(abs(closed[p] - soft[f"{p}_gap_closed"]) < 0.0101 for p in closed)  # = the per-seed mean, to the rounding
    put(("kdBaseTwo", f(a["fp32_base_2x2"])))
    put(("kdBaseThree", f(a["fp32_base_3x3"])))
    put(("kdGap", f(a["fp32_base_3x3"] - a["fp32_base_2x2"])))
    put(("kdGapINT", f(a["int8_base_3x3"] - a["int8_base_2x2"])))
    put(("kdSoftTwo", f(a["fp32_kd_2x2"])))
    put(("kdSoftThree", f(a["fp32_kd_3x3"])))
    put(("kdSoftGainTwo", f(gain[("fp32", "2x2")])))
    put(("kdSoftGainThree", f(gain[("fp32", "3x3")])))
    put(("kdSoftClosed", f(closed["fp32"])))
    # T = 2 / 8 at seed 42 against T = 4's seed 42 (PHASE15_LOG 2026-12-11 rule: one goes to seeds 43 / 44 only if it closes
    # more than BAND = 0.8 pp more; otherwise T = 4 stands)
    t4 = float(KD.loc[("soft", "42")].fp32_gap_closed)
    tt = {t: float(KD.loc[(f"soft_t{t}", "42")].fp32_gap_closed) for t in (2, 8)}
    assert max(tt.values()) - t4 <= 0.8  # the text: "neither did better at one seed"
    put(("kdSeedFourClosed", f(t4)))
    put(("kdTTwoClosed", f(tt[2])))
    put(("kdTEightClosed", f(tt[8])))
    ti = [float(KD.loc[(k, "42")].int8_gap_closed) for k in ("soft", "soft_t2", "soft_t8")]
    assert max(ti) - min(ti) < 0.8  # INT8: the three T within the band
    put(("kdTIntSpread", f(max(ti) - min(ti))))
    put(("kdSoftClosedINT", f(closed["int8"])))
    put(("kdSoftLo", f(ss.min())))
    put(("kdSoftHi", f(ss.max())))
    put(("kdGapAfter", f(a["fp32_kd_3x3"] - a["fp32_kd_2x2"])))
    put(("kdGapAfterINT", f(a["int8_kd_3x3"] - a["int8_kd_2x2"])))
    put(("kdUnder", f(a["fp32_base_3x3"] - a["fp32_kd_2x2"])))
    assert m(H, h("2x2"), n=3) > a["fp32_kd_2x2"]  # the text: the 2x2 GAP net without a teacher beats the distilled 2x2 FC one
    put(("kdHardClosed", s(hard.fp32_gap_closed)))
    put(("kdHardLo", s(hs.min())))
    put(("kdHardHi", s(hs.max())))
    put(("teacherTrain", f(_train(A, h("3x3", head="fcdrop")), 1)))
    return out


@cache
def winograd():
    """Paper 2: Phase 14, the packed Winograd-FPGA numerics on the one recipe (results/phase_14_winograd_numerics)."""
    from scripts.phase14.winograd_numerics import GATE64_NAMES

    W = RES / "phase_14_winograd_numerics"
    runs = pd.read_csv(W / "runs.csv")
    med = pd.read_csv(W / "medians.csv").set_index("variant")
    P = pd.read_csv(W / "placement.csv")
    S = pd.read_csv(W / "su_arms.csv").set_index(["net", "arm"])
    T = pd.read_csv(W / "throughput_64px.csv")
    pr = pd.read_csv(W / "f63_probe_summary.csv")
    pr = pr[pr.draw == "s0"].set_index(["net", "mode"])
    R, V, G = "resnet18_fpga", "vgg13_fpga", "googlenet_fpga"
    EARLY = "alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn"
    out = []
    put = out.append

    # A. what each tile costs after QAT, 16 nets (arm - FP32 on the test set)
    D = runs.pivot(index="net", columns="variant", values="d")
    top = runs.pivot(index="net", columns="variant", values="arm")
    fp32 = runs.groupby("net").fp32.first()
    assert (med.n == len(D)).all()
    put(("nNets", i(len(D))))
    for v, name in (("f23", "Two"), ("f43", "Four"), ("f43c", "FourC"), ("f63", "Six"), ("f63c", "SixC")):
        put((f"med{name}", s(med.loc[v].median_d, 1)))
        put((f"min{name}", s(med.loc[v].min_d, 1)))
        put((f"max{name}", s(med.loc[v].max_d, 1)))
    assert D.f23.idxmax() == EARLY and D.f43.idxmax() == EARLY  # the highest F(2,3) / F(4,3): the early-best cell
    assert (D.f43c > D.f43).all() and (D.f63c > D.f63).all() and (D.f43c >= D.f63c).all()
    put(("twoOverFourC", i((D.f23 >= D.f43c).sum())))
    put(("sixMinusFour", s((D.f63c - D.f43c).median(), 1)))
    assert D.f63c.idxmin() == "wrn_28_2_fpga"
    put(("worstSixC", s(D.f63c.min(), 1)))
    # the companion paper's stride-1 two-per-stage 3x3 net, seed 42, against the two-per-stage AlexNet of the 16
    # (PHASE14_LOG 2026-12-11 rule: arm - FP32 within 0.8 pp of the twin's = the same cost; otherwise more / less)
    K = pd.read_csv(W / "k3x3stacked.csv").query("seed == 42").set_index("variant").d  # seed 42, the twin's only seed
    twin = D.loc["alexnet_stacked_fpga"]
    for v, name in (("f23", "Two"), ("f43c", "FourC"), ("f63c", "SixC")):
        put((f"strideOne{name}", s(K[v])))
        put((f"twin{name}", s(twin[v])))
    assert abs(K.f23 - twin.f23) <= 0.8 and min(K.f43c - twin.f43c, K.f63c - twin.f63c) > 0.8  # "the same, then less"
    t63 = top.f63
    deep = t63[t63 < 1]
    put(("collapseN", i(len(deep))))
    assert set(deep.index) == {"vgg_style_fpga", "vgg13_fpga", "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn", "resnet18_fpga",
                               "wrn_16_4_fpga", "wrn_28_2_fpga"}  # the six the text names
    assert min(top.f43c.min(), top.f63c.min()) > 5  # calibrated: "no network collapses" (the rule: under 5 % = collapsed)
    put(("collapseLo", f(deep.min(), 1)))
    put(("collapseHi", f(deep.max(), 1)))
    put(("repvggSix", f(t63["repvgg_a0_fpga"], 1)))
    alex = t63[t63.index.str.startswith("alexnet")]
    put(("alexSixLo", i(alex.min())))
    put(("alexSixHi", i(alex.max())))
    put(("googSix", f(t63[G], 1)))
    for net, name in ((R, "Res"), (V, "Vgg")):
        put((f"fp{name}", f(fp32[net])))
        put((f"six{name}", f(top.f63[net])))
        put((f"sixC{name}", f(top.f63c[net])))
    put(("fourCRes", f(top.f43c[R])))

    # B. why F(6,3) collapses: epoch-0 probes, first 1000 test images (draw s0; s1 / s2 and a second CPU agree)
    q = lambda net, mode, col: pr.loc[(net, mode), col]  # noqa: E731
    put(("obsRes", i(q(R, "default", "max_absmax_ratio"))))
    put(("obsVgg", i(q(V, "default", "max_absmax_ratio"))))
    put(("obsGoog", f(q(G, "default", "max_absmax_ratio"), 1)))
    put(("uKeptDeep", f(100 * max(q(R, "default", "min_u_kept"), q(V, "default", "min_u_kept")), 1)))
    put(("uKeptGoog", i(100 * q(G, "default", "min_u_kept"))))
    gw = [q(R, "default", "gain_wino"), q(V, "default", "gain_wino")]
    put(("growLo", f(min(gw))))
    put(("growHi", f(max(gw))))
    ge = [q(R, "every2", "gain_exact3x3"), q(V, "every2", "gain_exact3x3")]
    put(("shrinkLo", f(min(ge))))
    put(("shrinkHi", f(max(ge))))
    put(("shrinkOne", f(q(G, "default", "gain_exact1x1"))))
    assert max(q(n, "default", "top1") for n in (R, V, G)) < 1  # "all three networks start QAT at chance"
    put(("obsEveryTwo", f(max(q(R, "every2", "max_absmax_ratio"), q(V, "every2", "max_absmax_ratio")), 1)))
    zero = [q(n, m_, "top1") for n in (R, V) for m_ in ("clean", "every2", "p999")]
    put(("zeroMax", f(max(zero), 1)))
    cal = [(n, q(n, "f63c", "max_absmax_ratio"), q(n, "f63c", "min_u_kept"), q(n, "f63c", "top1")) for n in (R, V, G)]
    put(("obsCal", f(max(c[1] for c in cal), 1)))
    put(("uKeptCal", i(100 * min(c[2] for c in cal))))
    for (n, *_, t1), name in zip(cal, ("Res", "Vgg", "Goog")):
        put((f"zeroCal{name}", f(t1, 1)))
        assert t1 > 10 * q(n, "default", "top1")

    # C. where the F(6,3) convs sit (worst-case scales; the halves at seeds 42-44)
    def arm(net, a, seed=42):
        v = P[(P.net == net) & (P.arm == a) & (P.seed == seed)].top1
        assert len(v) == 1, (net, a, seed)
        return v.iloc[0]

    def seeds(net, a):
        v = P[(P.net == net) & (P.arm == a)].set_index("seed").top1.sort_index()
        assert len(v) == 3, (net, a)
        return v

    nw = P[(P.arm == "f63_every2") & (P.seed == 42)].set_index("net")
    for net, name in ((R, "Res"), (V, "Vgg")):
        put((f"elig{name}", i(nw.loc[net, "n_eligible"])))
        put((f"half{name}", i(nw.loc[net, "n_wino"])))
        put((f"everyTwo{name}", f(arm(net, "f63_every2"))))
        put((f"everyTwoCost{name}", f(fp32[net] - arm(net, "f63_every2"), 1)))
        put((f"first{name}", f(arm(net, "f63_firsthalf"))))
        put((f"firstOverEvery{name}", s(arm(net, "f63_firsthalf") - arm(net, "f63_every2"), 1)))
        put((f"lastStage{name}", f(arm(net, "f63_laststage"))))
        put((f"lastStageOver{name}", s(arm(net, "f63_laststage") - arm(net, "f63_lasthalf"), 1)))
        put((f"everyThree{name}", f(arm(net, "f63_every3"))))
        put((f"everyThreeOver{name}", s(arm(net, "f63_every3") - arm(net, "f63_every2"), 1)))
        put((f"notLast{name}", f(arm(net, "f63_notlaststage"))))
        put((f"notLastN{name}", i(P[(P.net == net) & (P.arm == "f63_notlaststage")].n_wino.iloc[0])))
        put((f"everyThreeN{name}", i(P[(P.net == net) & (P.arm == "f63_every3")].n_wino.iloc[0])))
        put((f"firstTwoRest{name}", f(arm(net, "f63_firsthalf_f23rest"))))
        put((f"firstTwoRestDiff{name}", s(arm(net, "f63_firsthalf_f23rest") - arm(net, "f63_firsthalf"), 1)))
        put((f"ranked{name}", f(arm(net, "f63_ranked"))))
        put((f"rankedDiff{name}", s(arm(net, "f63_ranked") - arm(net, "f63_firsthalf"), 1)))
        put((f"rankedTwoDiff{name}", s(arm(net, "f63_ranked_f23rest") - arm(net, "f63_firsthalf_f23rest"), 1)))
        # its seeds 43 / 44 (PHASE14_LOG 2026-12-16, descriptive): the mean of seeds 42-44 against the first half's
        put((f"rankedMeanDiff{name}", s(seeds(net, "f63_ranked").mean() - seeds(net, "f63_firsthalf").mean(), 1)))
        assert arm(net, "f63_ranked") < arm(net, "f63_firsthalf") + 2  # the ranked arm's rule: +2 pp to earn seeds
        put((f"fourHalfDiff{name}", s(arm(net, "f43_lasthalf") - arm(net, "f43_firsthalf"), 1)))
        assert arm(net, "f63_firsthalf") > max(arm(net, "f63_every2"), 5)  # "neither collapses nor costs more than interleaving"
        assert min(arm(net, "f63_laststage") - arm(net, "f63_lasthalf"), arm(net, "f63_every3") - arm(net, "f63_every2")) > 0
        assert max(abs(arm(net, "f63_firsthalf_f23rest") - arm(net, "f63_firsthalf")),
                   abs(arm(net, "f43_lasthalf") - arm(net, "f43_firsthalf"))) < 2  # "barely changes"; "inside the threshold"
        fs, ls_ = seeds(net, "f63_firsthalf"), seeds(net, "f63_lasthalf")
        assert (ls_ < fs).all()
        put((f"firstMean{name}", f(fs.mean())))
        put((f"lastMean{name}", f(ls_.mean())))
        assert top.f63c[net] > fs.mean() > ls_.mean()  # the text: calibrated shifts on every conv beat either worst-case half
        put((f"halfGap{name}", f(fs.mean() - ls_.mean(), 1)))
        if net == R:  # the seed spread only where the halves differ
            assert ls_.max() - ls_.min() > fs.max() - fs.min()  # "the second half also varies more across seeds"
            put((f"halfGapLo{name}", f((fs - ls_).min(), 1)))
            put((f"halfGapHi{name}", f((fs - ls_).max(), 1)))
            put((f"lastLo{name}", f(ls_.min())))
            put((f"lastHi{name}", f(ls_.max())))
            put((f"firstLo{name}", f(fs.min())))
            put((f"firstHi{name}", f(fs.max())))
    assert seeds(R, "f63_firsthalf").mean() - seeds(R, "f63_lasthalf").mean() > 2  # the placement rule: 2 pp
    assert seeds(V, "f63_firsthalf").mean() - seeds(V, "f63_lasthalf").mean() < 2
    put(("halfGapVggSFortyTwo", f(arm(V, "f63_firsthalf") - arm(V, "f63_lasthalf"), 1)))
    f43h = [arm(n, a) for n in (R, V) for a in ("f43_firsthalf", "f43_lasthalf")]
    put(("fourHalfLo", f(min(f43h))))
    put(("fourHalfHi", f(max(f43h))))
    spread = max(seeds(n, "f63_firsthalf").max() - seeds(n, "f63_firsthalf").min() for n in (R, V))

    # the halves with the calibrated scales, seeds 42-44, each on its same-seed FP32 (PHASE14_LOG 2026-12-13 rule, read
    # 2026-12-15): "the second half costs more" if lasthalf - firsthalf has one sign at 3 of 3 seeds and a mean past 2 pp;
    # one sign within 2 pp = "a position effect under 2 pp"; the signs differ = "none resolvable at 3 seeds"
    def dseeds(net, a):  # arm - its seed's FP32, by seed
        v = P[(P.net == net) & (P.arm == a)].set_index("seed").sort_index()
        assert list(v.index) == [42, 43, 44], (net, a)
        return v.top1 - v.fp32

    for net, name in ((R, "Res"), (V, "Vgg")):
        put((f"cAll{name}", f(dseeds(net, "f63c").mean(), 1)))
        put((f"cFirst{name}", f(dseeds(net, "f63c_firsthalf").mean(), 1)))
        put((f"cLast{name}", f(dseeds(net, "f63c_lasthalf").mean(), 1)))
    gr = seeds(R, "f63c_lasthalf") - seeds(R, "f63c_firsthalf")
    gv = seeds(V, "f63c_lasthalf") - seeds(V, "f63c_firsthalf")
    assert (gr > 0).all() and gr.mean() < 2  # ResNet-18: a position effect under 2 pp, the second half now the cheaper
    assert (gv > 0).any() and (gv < 0).any()  # VGG-13: none resolvable at 3 seeds
    put(("cGapRes", s(gr.mean(), 1)))
    halves_c = [dseeds(n, a) for n in (R, V) for a in ("f63c_firsthalf", "f63c_lasthalf")]
    put(("cHalfLo", f(min(h.min() for h in halves_c), 1)))
    put(("cHalfHi", f(max(h.max() for h in halves_c), 1)))
    assert max(h.max() for h in halves_c) < 0  # "either half still costs"
    # F(2,3) and calibrated F(6,3) on every conv at three seeds: the one-seed ranking of the tiles holds
    two_s = pd.concat([dseeds(n, "f23") for n in (R, V)])
    six_s = pd.concat([dseeds(n, "f63c") for n in (R, V)])
    assert two_s.min() > six_s.max()
    put(("twoSeedLo", f(two_s.min(), 2)))
    put(("twoSeedHi", f(two_s.max(), 2)))
    put(("sixCSeedLo", f(six_s.min(), 1)))
    put(("sixCSeedHi", f(six_s.max(), 1)))

    # D. each F(6,3) conv's own error (1 - cosine with the exact conv on the same input), start and end of QAT
    def own(net, half, tag=""):
        d = json.loads((W / f"f63_probe_{net}_{half}{tag}_s0.json").read_text())
        return {c["name"]: 1 - c["cos_clean"] for c in d["new"]["f63"]["layers"]}, d["new"]

    for net, name in ((R, "Res"), (V, "Vgg")):
        (fe, _), (le, _) = own(net, "firsthalf"), own(net, "lasthalf")
        (fq, fqn), (lq, lqn) = own(net, "firsthalf", "qat"), own(net, "lasthalf", "qat")
        (l128, _) = own(net, "lasthalf", "128")
        med_ = lambda d: float(np.median(list(d.values())))  # noqa: E731
        assert med_(le) > med_(fe)
        put((f"ownFirst{name}", f(med_(fe))))
        put((f"ownLast{name}", f(med_(le))))
        put((f"ownWorst{name}", f(max(le.values()))))
        put((f"bigMap{name}", i(100 * abs(sum(l128.values()) / sum(le.values()) - 1))))
        put((f"qatFirst{name}", i(100 * float(np.median([1 - fq[c] / fe[c] for c in fe])))))
        put((f"qatLast{name}", i(100 * float(np.median([1 - lq[c] / le[c] for c in le])))))
        put((f"afterLast{name}", f(lqn["f63"]["top1"], 1)))
        put((f"afterLastExact{name}", f(lqn["exact_top1"], 1)))
        put((f"afterFirst{name}", f(fqn["f63"]["top1"], 1)))
        put((f"afterFirstExact{name}", f(fqn["exact_top1"], 1)))
        assert lqn["exact_top1"] > lqn["f63"]["top1"]
        assert fqn["f63"]["top1"] > fqn["exact_top1"] - 1  # in the first half the error left "costs nothing"
        assert np.median([1 - lq[c] / le[c] for c in le]) < np.median([1 - fq[c] / fe[c] for c in fe])  # QAT corrects late less

    # E. the U shift: worst case, the circuit's, per-conv calibrated, learned
    wc = [S.loc[(n, "f63_sulearned")] for n in (R, V)]  # sulearned never left its worst-case start
    assert len({(w.su_min, w.su_max, w.su_mean) for w in wc}) == 1
    put(("suWorstLo", i(wc[0].su_min)))
    put(("suWorstHi", i(wc[0].su_max)))
    put(("suWorstMean", f(wc[0].su_mean, 1)))
    put(("suCalMean", f(np.mean([S.loc[(n, "f63_sucal")].su_mean for n in (R, V)]), 1)))
    diffs = []
    for net, name in ((R, "Res"), (V, "Vgg")):
        for a, an in (("f63_sucal", "Cal"), ("f63_sushared", "Shared"), ("f63_sulearned", "Learned")):
            put((f"su{an}{name}", f(S.loc[(net, a)].top1)))
        cs = [S.loc[(net, a)].top1 for a in ("f63c", "f63_sucal", "f63_sushared")]
        diffs.append(max(cs) - min(cs))
        assert S.loc[(net, "f63_sulearned")].top1 < 1
    assert max(diffs) < spread
    put(("suDiffMax", f(max(diffs), 1)))
    put(("seedSpread", f(spread, 1)))

    # F. accuracy against time per image at 64 px (the layers all three circuits run)
    T["net"] = T.net.replace(GATE64_NAMES)
    us = T.pivot(index="net", columns="line", values="us_common")
    assert set(us.index) == set(D.index)
    fast = us.idxmin(axis=1).value_counts()
    put(("fastTwo", i(fast.get("f23", 0))))
    put(("fastFour", i(fast.get("f43", 0))))
    assert fast.get("f63", 0) == 0  # the text: "F(6,3) on none"
    rel = us.div(us.f23, axis=0)
    put(("relFour", f(rel.f43.median())))
    # cycles, before the clock: the larger tiles need fewer on most networks, so F(2,3) is fastest only by its higher fmax
    cyc = T.pivot(index="net", columns="line", values="cycles_common")
    cr = cyc.div(cyc.f23, axis=0)
    assert (cr.f43 < 1).sum() > len(cr) / 2 and (cr.f63 < 1).sum() > len(cr) / 2
    put(("cycFourFewer", i((cr.f43 < 1).sum())))
    put(("cycSixFewer", i((cr.f63 < 1).sum())))
    put(("cycFour", f(cr.f43.median())))
    put(("cycSix", f(cr.f63.median())))
    # the bold of the cost table (\\best in main.tex): F(2,3) loses least with worst-case shifts and is the fastest, F(4,3)
    # loses least with calibrated ones
    assert med.loc["f23"].median_d > max(med.loc["f43"].median_d, med.loc["f63"].median_d)
    assert med.loc["f43c"].median_d > med.loc["f63c"].median_d and min(rel.f43.median(), rel.f63.median()) > 1
    put(("relSix", f(rel.f63.median())))
    # the same at 224 px (throughput_224px.csv: the sibling's bit-exact records of 2026-10-28, same netlists and verified
    # Fmax): no map falls under a tile there, and the text says the order changes -- F(4,3) is the fastest
    T2 = pd.read_csv(W / "throughput_224px.csv")
    T2["net"] = T2.net.replace(GATE64_NAMES)
    us2 = T2.pivot(index="net", columns="line", values="us_common")
    assert set(us2.index) == set(D.index) and (T2.fmax_mhz.groupby(T2.line).first() == T.fmax_mhz.groupby(T.line).first()).all()
    fast2 = us2.idxmin(axis=1).value_counts()
    assert fast2.idxmax() == "f43" and fast2.get("f63", 0) == 0
    rel2 = us2.div(us2.f23, axis=0)
    put(("fastFourBig", i(fast2.get("f43", 0))))
    put(("relFourBig", f(rel2.f43.median())))
    put(("relSixBig", f(rel2.f63.median())))
    for line, name in (("f23", "Two"), ("f43", "Four"), ("f63", "Six")):
        fm = T[T.line == line].fmax_mhz.unique()
        assert len(fm) == 1
        put((f"fmax{name}", f(fm[0], 1)))
    # The clocks above are 1000/P of a routed run that closed timing at P (the sibling's rule 1b). The accelerator's paper
    # reports 1000/(P-WNS) of its authors' own routed runs (the sibling's fmax_thomas_mhz: per circuit, not per input size,
    # so the 224-px csv carries it). F(2,3) leads at 64 px only by its clock, so the text gives F(4,3)'s tie clock on the
    # median network and the 64-px order at the other convention's clocks.
    even = T[T.line == "f23"].fmax_mhz.iloc[0] * cr.f43.median()
    th = pd.read_csv(W / "gate224" / "gops_por_rede_224.csv").groupby("linha").fmax_thomas_mhz
    assert (th.nunique() == 1).all()
    th = th.first()
    fast_th = cyc.div(th[cyc.columns], axis=1).idxmin(axis=1).value_counts()
    assert T[T.line == "f43"].fmax_mhz.iloc[0] < even < th.f43  # the tie clock sits between the two conventions' F(4,3)
    assert fast_th.idxmax() == "f43" and fast_th.get("f63", 0) == 0  # "fastest on most"; "no network gains from F(6,3)"
    put(("fmaxEvenFour", i(even)))
    put(("fmaxThTwo", f(th.f23, 1)))
    put(("fmaxThFour", f(th.f43, 1)))
    put(("fastFourTh", i(fast_th["f43"])))
    # Post-route resources of the three netlists (copies, md5-checked 2026-12-06, of the sibling's
    # scripts/avaliacao_redes/vivado224/{f23/p4.0, f43v3/slr_p5.85_asl, f63c/p7.05_eto}/impl_utilization.rpt: the runs whose
    # verified Fmax the throughput uses); each one's DSPs = the --dsp its gate64 records simulated.
    use = {}
    for nl, name in (("f23", "Two"), ("f43v3", "Four"), ("f63c", "Six")):
        rpt = W / "vivado" / f"{nl}_impl_utilization.rpt"
        assert "xcu200-fsgd2104-2-e" in rpt.read_text()
        u = use[name] = _util(rpt)
        g = json.loads((W / "gate64" / nl / "alexnet_3x3_fc_fpga.json").read_text())
        assert u["dsp"] == int(re.search(r"--dsp (\d+)", g["config"]).group(1)), (nl, u["dsp"])
        put((f"dsp{name}", i(u["dsp"])))
        put((f"lut{name}", i(u["lut"] / 1e3)))
        put((f"ff{name}", i(u["ff"] / 1e3)))
        put((f"bram{name}", i(u["bram"])))
        put((f"uram{name}", i(u["uram"])))
    assert use["Two"]["dsp"] == use["Six"]["dsp"] < use["Four"]["dsp"]  # the text: F(4,3) has more DSPs than the other two
    put(("dspExtraFour", f(100 * (use["Four"]["dsp"] / use["Two"]["dsp"] - 1), 1)))
    # time x DSPs relative to F(2,3) (the median time ratio times the DSP ratio, a constant): the text, F(4,3) still faster at
    # 224 px per DSP, slower at 64 px
    dr = use["Four"]["dsp"] / use["Two"]["dsp"]
    assert rel.f43.median() * dr > 1 > rel2.f43.median() * dr
    put(("relFourDsp", f(rel.f43.median() * dr)))
    put(("relFourBigDsp", f(rel2.f43.median() * dr)))
    assert (D.f63c < D.f23).all()  # "on all 16 networks"
    put(("sixBelowTwo", i((D.f63c < D.f23).sum())))

    # The multiplication saving of each tile on every eligible 3x3 conv, the whole net in whole tiles (the slides' table):
    # direct MACs / multiplications, median over the 16 nets (winograd_numerics.mults; the arms' layer stats)
    from scripts.phase14.winograd_numerics import ELIGIBLE, mults

    eco = {t: [] for t in (2, 4, 6)}
    for net in D.index:
        L = json.loads((ROOT / f"outputs/pcad/phase_14_winograd_f63_pack/{net}/results/{net}_layer_stats.json").read_text())
        el = [n for n, l in L.items() if _eligible_layers({n: l}) and l["kernel_size"] == [3, 3]]
        assert net not in ELIGIBLE or el == ELIGIBLE[net], net  # the rule = the convs the placement arms ran
        for t in eco:
            eco[t].append(mults(L, {}) / mults(L, dict.fromkeys(el, t)))
    eco = {t: float(np.median(v)) for t, v in eco.items()}
    assert eco[6] <= eco[4]  # the slides: at 64 px F(6,3) saves no more than F(4,3)
    for t, name in ((2, "Two"), (4, "Four"), (6, "Six")):
        put((f"eco{name}", f(eco[t], 1)))

    # F(3,2), the F(2,3) engine's 2x2 mode, on the four 2x2 nets (wave 3, PHASE14_LOG 2026-12-14): arm - FP32, median (the
    # slides). The log's rule, fixed before any number: the mode costs what F(2,3) costs if the median (pack - nopack) is
    # within bandAlex of F(2,3)'s
    from scripts.phase11.analyze_geometry import noise_bands
    from scripts.phase11.design_figures import frame
    f32, f32n, f23n = _wino_arm("f32_pack"), _wino_arm("f32_nopack"), _wino_arm("f23_nopack")
    assert len(f32) == len(f32n) == 4 and sorted(f23n) == sorted(D.index), (len(f32), len(f32n), len(f23n))
    packing = abs(np.median([f32[n][0] - f32n[n][0] for n in f32]) - np.median([top.loc[n, "f23"] - f23n[n][0] for n in f23n]))
    assert packing <= noise_bands(frame())[("alexnet", True)]["fp32"], packing
    m32 = _wino_mean("f32_pack")  # PHASE14_LOG 2026-12-16 rule A: the 3-seed means, every one above -bandAlex
    assert min(m32.values()) > -noise_bands(frame())[("alexnet", True)]["fp32"], m32
    put(("medTwoMode", s(np.median(list(m32.values())), 1)))
    put(("minTwoMode", s(min(m32.values()), 1)))
    put(("maxTwoMode", s(max(m32.values()), 1)))
    # a net with both kernels on the F(2,3) engine (PHASE14_LOG 2026-12-16 "mixed kernels", descriptive, one seed): F(2,3) on
    # its stride-1 3x3 convs and the 2x2 mode F(3,2) on its 2x2 ones, against the all-3x3 twin with F(2,3)
    mix = {n: a - b for n, (a, b) in _wino_arm("f23f32_pack").items()}
    assert len(mix) == 4, sorted(mix)
    for head, name in (("gap", "Gap"), ("fcdrop", "Fc")):
        alt, three = (f"alexnet_{k}_stride2_2pool2x2_map8_{head}_bn" for k in ("kalt3-2", "k3x3"))
        put((f"alt{name}", s(mix[alt])))
        put((f"altThree{name}", s(mix[three])))
        assert mix[three] > mix[alt] > -noise_bands(frame())[("alexnet", True)]["fp32"]  # "within the band, below the twin"
    # BN folded into the weights (wave 3, PHASE14_LOG 2026-12-14 rule): median (bnfold - base arm), one seed, the 14 nets
    # with BN
    for exp, base, name in (("f23_bnfold_pack", "f23_pack", "Two"), ("f43c_bnfold_pack", "f43c_pack", "FourC"),
                            ("f63c_bnfold_pack", "f63c_pack", "SixC")):
        x, y = _wino_arm(exp), _wino_arm(base)
        assert len(x) == 14 and set(x) <= set(y), (exp, len(x))
        put((f"fold{name}", s(np.median([x[n][0] - y[n][0] for n in x]), 1)))
    # the engine's own 64-px coverage (wave 4 rule C): cover - base arm per net, one seed; a net past bandAlex is drawn from its
    # cover arm in Fig. 7 (winograd_numerics: dagger-dagger)
    C = pd.read_csv(W / "cover.csv")
    band = noise_bands(frame())[("alexnet", True)]["fp32"]
    held, moved = C[C.d_base.abs() <= band], C[C.d_base.abs() > band]
    assert len(C) == 7 and (moved.d_base > 0).all() and (moved.variant == "f63c").all(), C  # "all with F(6,3), gain"
    put(("coverRuns", i(len(C))))
    put(("coverHeldN", i(len(held))))
    put(("coverHeld", f(held.d_base.abs().max(), 1)))
    put(("coverMovedN", i(len(moved))))
    put(("coverMovedLo", f(moved.d_base.min(), 1)))
    put(("coverMovedHi", f(moved.d_base.max(), 1)))
    put(("packTwoMode", s(np.median([f32[n][0] - f32n[n][0] for n in f32]), 2)))
    put(("bandAlex", f(noise_bands(frame())[("alexnet", True)]["fp32"], 1)))
    # unpacked F(2,3) is bit-exact to a direct INT8 conv (tests/test_phase14_winograd.py): packed - unpacked = the packing
    # and the tile; unpacked - FP32 = the INT8 quantization of these convs and the 50 QAT epochs (16 nets, seed 42)
    pk = [top.loc[n, "f23"] - f23n[n][0] for n in f23n]
    put(("packTwo", s(np.median(pk), 2)))
    put(("packTwoMin", s(min(pk), 2)))
    put(("packTwoMax", s(max(pk), 2)))
    put(("unpackTwo", s(np.median([a - b for a, b in f23n.values()]), 1)))
    assert max(abs(x) for x in pk) < 0.5  # "the packing costs nothing measurable": every net within the 0.5 pp
    eco32 = []  # its saving, as eco: every stride-1 2x2 conv in F(3,2), whole tiles
    for net in f32:
        L = json.loads((ROOT / f"outputs/pcad/phase_14_winograd_f32_pack/{net}/results/{net}_layer_stats.json").read_text())
        el = [n for n, l in L.items() if _eligible_layers({n: l}) and l["kernel_size"] == [2, 2]]
        eco32.append((len(el), mults(L, {}) / mults(L, dict.fromkeys(el, 3))))
    assert sorted(n for n, _ in eco32) == [4, 4, 10, 10], eco32  # the convs the arms converted (PHASE14_LOG 2026-12-14)
    put(("ecoTwoMode", f(float(np.median([e for _, e in eco32])), 1)))
    return out


BUILDERS = {"kernel": kernel, "recovery": recovery, "winograd": winograd}


def render(paper, pairs):
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    lines = [f"% Do not edit by hand: `python -m scripts.papers.macros --build --paper {paper}` @ {head}",
             "% (results/*.csv and the runs' summaries; scripts/papers/macros.py says which number comes from where)"]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v in pairs]
    return "\n".join(lines) + "\n"


def check(paper, pairs):
    """Valid, unique names, each one used by the paper or the slides (LaTeX itself refuses a macro the .tex uses and
    numbers.tex lacks)."""
    names = [n for n, _ in pairs]
    assert all(NAME.match(n) and not n.startswith("end") for n in names), [n for n in names if not NAME.match(n) or n.startswith("end")]  # \newcommand refuses \end...
    assert len(names) == len(set(names)), {n for n in names if names.count(n) > 1}
    used = _names(TEX[paper]) | _names(TEX["slides"])
    assert not set(names) - used, f"{paper}: built but never used: {sorted(set(names) - used)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true", help="fail if a numbers.tex differs from what the data give now")
    ap.add_argument("--paper", choices=sorted(BUILDERS))
    a = ap.parse_args()
    stale = []
    for paper in [a.paper] if a.paper else sorted(BUILDERS):
        pairs = BUILDERS[paper]()
        check(paper, pairs)
        out, now = TEX[paper].with_name("numbers.tex"), render(paper, pairs)
        # the first line carries the commit the numbers last moved at: alone, it is no difference
        diff = list(difflib.unified_diff(out.read_text().splitlines()[1:] if out.exists() else [], now.splitlines()[1:],
                                         str(out.relative_to(ROOT)), "the data now", lineterm="", n=0))
        if a.build:
            if diff:
                out.write_text(now)
            print(f"{'wrote' if diff else 'unchanged'} {out.relative_to(ROOT)} ({len(pairs)} macros)")
        elif a.check:
            print("\n".join(diff) if diff else f"{paper}: {len(pairs)} macros, numbers.tex up to date")
            stale += [paper] if diff else []
        else:
            print(f"{paper}: {len(pairs)} macros OK")
    if stale:
        sys.exit(f"stale numbers.tex: {', '.join(stale)} -- rebuild with --build")


if __name__ == "__main__":
    main()

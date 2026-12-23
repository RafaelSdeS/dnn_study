"""The numbers of the kernel-cost paper (report/paper_kernel_cost); how they reach LaTeX: scripts/papers/macros.py."""
import json
import math
from functools import cache

import pandas as pd
from scipy.stats import kendalltau

from scripts.analysis.runs import _side, frame
from scripts.analysis.stats import noise_bands
from scripts.papers.common import RES, _eligible, _eligible_layers, _engine, _layers, _share, _summary, _train, acc, f, i, s


def _agree(path):
    d = _summary(path)
    return next(v for k, v in _walk(d) if k == "agreement_qat_int8")


def _walk(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v)
        else:
            yield k, v


@cache
def kernel():
    """Paper 1: Phases 11 + 12 (results/phase_11_kernel_size_comparison, results/phase_12_robustness)."""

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

    # F. the Winograd share (stride 1, dilation 1, groups 1, 2x2 or 3x3: analysis.runs.winograd_share) and F(2,r) arithmetic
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

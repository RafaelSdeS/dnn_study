"""The numbers of the recovery paper (report/paper_recovery); how they reach LaTeX: scripts/papers/macros.py."""
import math
from functools import cache

import pandas as pd

from scripts.analysis.runs import frame, load
from scripts.analysis.stats import noise_bands
from scripts.papers.common import RES, _eligible, _engine, _layers, _share, _summary, _train, _wino_mean, acc, f, i, s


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

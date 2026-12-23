"""The numbers of the Winograd-FPGA paper (report/paper_winograd_fpga); how they reach LaTeX: scripts/papers/macros.py."""
import json
import re
from functools import cache

import numpy as np
import pandas as pd

from scripts.analysis.runs import ROOT, frame
from scripts.analysis.stats import noise_bands
from scripts.papers.common import RES, _eligible_layers, _wino_arm, _wino_mean, f, i, s
from scripts.phase14.winograd_numerics import ELIGIBLE, GATE64_NAMES, mults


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


@cache
def winograd():
    """Paper 2: Phase 14, the packed Winograd-FPGA numerics on the one recipe (results/phase_14_winograd_numerics)."""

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

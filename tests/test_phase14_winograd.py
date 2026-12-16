"""Phase 14's arm - FP32 table on a fake run tree: two nets, one of them without its F63 arm yet."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.phase14 import winograd_numerics as wn


def _arm(runs, variant, net, arm_top1, agreement, fp32_correct, suffix=""):
    """An arm dir: FP32 logits that get `fp32_correct` of 10 images right (3 classes), and the arm's qat_wino summary."""
    res = runs / f"phase_14_winograd_{variant}_pack{suffix}" / net / "results"
    res.mkdir(parents=True)
    labels = np.arange(10) % 3
    logits = np.eye(3)[labels]
    logits[fp32_correct:] = np.eye(3)[(labels[fp32_correct:] + 1) % 3]  # the last ones are wrong
    np.savez(res / f"{net}_fp32_test_logits.npz", logits=logits, labels=labels)
    (res / f"{net}_qat_wino_summary.json").write_text(
        json.dumps({"test_eval": {"top1": arm_top1}, "agreement_fp32_qat_wino_test": agreement}))
    if net in wn.ELIGIBLE:  # the placement arms count multiplications from the layer stats: each conv 3x3, 100 -> 100, 8x8
        conv = {"type": "Conv2d", "macs": 8 * 8 * 9 * 10**4, "kernel_size": [3, 3], "in_channels": 100, "out_channels": 100}
        (res / f"{net}_layer_stats.json").write_text(json.dumps(dict.fromkeys(wn.ELIGIBLE[net], conv)))


def test_arm_minus_fp32_and_medians(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    for v, a, b in [("f23", 60.0, 59.0), ("f43", 55.0, 50.0), ("f43c", 58.0, None), ("f63", 40.0, None)]:
        _arm(runs, v, "net_a", a, 0.9, fp32_correct=6)  # FP32 60.0
        if b is not None:
            _arm(runs, v, "net_b", b, 0.8, fp32_correct=7)  # FP32 70.0
    wn.main(runs, out, tmp_path / "figs")
    assert (tmp_path / "figs" / "01_winograd_numerics.png").exists()
    r = pd.read_csv(out / "runs.csv").set_index(["net", "variant"])
    assert r.loc[("net_a", "f43"), "fp32"] == 60.0 and r.loc[("net_a", "f43"), "d"] == -5.0
    assert r.loc[("net_b", "f23"), "d"] == -11.0
    m = pd.read_csv(out / "medians.csv").set_index("variant")
    assert m.n.to_dict() == {"f23": 2, "f43": 2, "f43c": 1, "f63": 1}  # the calibrated arm: own row, own median
    assert r.loc[("net_a", "f43c"), "d"] == -2.0
    assert m.loc["f23", "median_d"] == -5.5 and m.loc["f63", "median_d"] == -20.0  # f63: only net_a's arm exists


def test_placement_arms(tmp_path, monkeypatch):
    """Figure 02's table: the placement arms that finished, each with its Winograd conv count and what the others are; one
    still out is absent; the F(4,3) halves go to the table, not the F(6,3) figure."""
    runs, out = tmp_path / "runs", tmp_path / "out"
    for arm, top1 in [("f63", 0.5), ("f63_every2", 44.0), ("f63_firsthalf", 51.0), ("f63_firsthalf_f23rest", 50.0),
                      ("f63_laststage", 1.0), ("f43_lasthalf", 55.0), ("f63c_lasthalf", 52.0), ("f43", 54.0)]:
        _arm(runs, arm, "resnet18_fpga", top1, 0.5, fp32_correct=6)  # FP32 60.0
    _arm(runs, "f63_notlaststage", "vgg13_fpga", 50.0, 0.6, fp32_correct=5)  # FP32 50.0
    _arm(runs, "f63_firsthalf", "resnet18_fpga", 49.0, 0.5, fp32_correct=7, suffix="_seed43")  # own FP32 70.0
    wn.main(runs, out, tmp_path / "figs")
    assert (tmp_path / "figs" / "02_f63_placement.png").exists()
    p = pd.read_csv(out / "placement.csv")
    r = "resnet18_fpga"
    seeded = p[(p.net == r) & (p.arm == "f63_firsthalf")].set_index("seed")  # a replicate: its own row, its own FP32
    assert seeded.top1.to_dict() == {42: 51.0, 43: 49.0} and seeded.fp32.to_dict() == {42: 60.0, 43: 70.0}
    assert (p[p.arm != "f63_firsthalf"].seed == 42).all()
    p = p[p.seed == 42].set_index(["net", "arm"])
    assert p.n_wino.to_dict() == {(r, "f63"): 19, (r, "f63_every2"): 10, (r, "f63_firsthalf"): 10, (r, "f63_firsthalf_f23rest"): 10,
                                  (r, "f63_laststage"): 4, (r, "f43_lasthalf"): 10, (r, "f63c_lasthalf"): 10, (r, "f43"): 19,
                                  ("vgg13_fpga", "f63_notlaststage"): 8}
    assert p.loc[(r, "f63_firsthalf_f23rest"), "rest"] == "f23" and p.loc[(r, "f63_firsthalf"), "rest"] == "exact"
    assert p.loc[(r, "f43_lasthalf"), "variant"] == "f43"
    assert p.loc[(r, "f63c_lasthalf"), "variant"] == "f63c"  # calibrated: placement.csv only, never figure 02's f63 rows
    assert p.loc[("vgg13_fpga", "f63_notlaststage"), "fp32"] == 50.0
    # whole tiles on an 8x8 map, per channel pair: F(6,3) 4 tiles of 64 products, F(4,3) 4 of 36, F(2,3) 16 of 16; direct 576
    mult = (p.mults_m * 100).round().astype(int)  # M -> per channel pair (10^4 pairs)
    assert (p.macs_m.loc[r] * 100).round().eq(19 * 576).all()
    assert mult[(r, "f63")] == 19 * 256 and mult[(r, "f43")] == 19 * 144
    assert mult[(r, "f63_every2")] == 10 * 256 + 9 * 576 and mult[(r, "f63_firsthalf_f23rest")] == 10 * 256 + 9 * 256
    monkeypatch.setenv("FIG_MEDIUM", "slides")  # the slide copy draws the smaller tiles' rows too
    wn.fig_placement(pd.read_csv(out / "placement.csv"), tmp_path / "slides")
    assert (tmp_path / "slides" / "02_f63_placement.png").exists()


def test_early_best_finds_the_phase_11_cell(tmp_path):
    """The ring of figure 01: a Phase 11 cell's FP32 run is read from its grouped dir (outputs/<runtime>/phase_11/<exp>/)."""
    def fp32(exp_dir, net, epochs):
        res = tmp_path / exp_dir / net / "results"
        res.mkdir(parents=True)
        (res / f"{net}_summary.json").write_text(json.dumps({"epochs": epochs, "epochs_budget": 500, "config": {"experiment": {"seed": 42}}}))
    fp32("phase_11/phase_11_dropout_pretraining", "cell", 100)  # best epoch 101 of 500: early
    fp32("phase_14_winograd_fp32", "net", 450)
    assert wn.early_best(tmp_path, "cell") and not wn.early_best(tmp_path, "net") and not wn.early_best(tmp_path, "absent")


def test_no_arm_yet(tmp_path, capsys):
    wn.main(tmp_path / "runs", tmp_path / "out")
    assert "no finished" in capsys.readouterr().out and not (tmp_path / "out").exists()



def test_f63_probe_helpers():
    """f63_collapse's probes that need no bridge: which convs stay Winograd (--wino-on), the swap of a qat_wino conv back to an
    exact conv with its weights, the 99.9th percentile of |x| (--observer p999) and the relative drift (the layer fields)."""
    import torch

    from ml.winograd_bridge import to_exact, wino_keep, wino_mask
    from scripts.phase14.f63_collapse import pct, rel

    assert wino_mask(5, "all") == {0, 1, 2, 3, 4} and wino_mask(5, "every2") == {0, 2, 4} and wino_mask(0, "every2") == set()
    assert wino_mask(5, "firsthalf") == {0, 1, 2} and wino_mask(0, "firsthalf") == set()
    assert wino_mask(5, "lasthalf") == {2, 3, 4} and wino_mask(0, "lasthalf") == set()
    for n in (10, 19):  # vgg13_fpga / resnet18_fpga: firsthalf / lasthalf keep every2's count, in a row at the start / end
        k = len(wino_mask(n, "every2"))
        assert wino_mask(n, "firsthalf") == set(range(k)) and wino_mask(n, "lasthalf") == set(range(n - k, n))
    assert wino_mask(19, "every3") == {0, 3, 6, 9, 12, 15, 18} and wino_mask(10, "every3") == {0, 3, 6, 9}
    # by name, on the two nets' real eligible convs (the arms' Slurm .err): the last stage is resnet18's layer4, vgg13's
    # last block; one yaml lists both nets' names
    last = "layer4,features.28,features.31"
    for net, n_last in (("resnet18_fpga", 4), ("vgg13_fpga", 2)):
        names = wn.ELIGIBLE[net]
        only, rest = wino_keep(names, f"only:{last}"), wino_keep(names, f"except:{last}")
        assert only == set(range(len(names) - n_last, len(names))) and rest == set(range(len(names))) - only
        assert wino_keep(names, "firsthalf") == wino_mask(len(names), "firsthalf")
    try:  # "layer4" is not a prefix of "layer40": a name list that matches nothing fails instead of keeping nothing

        wino_keep(["layer40.conv", "features.280"], f"only:{last}")
        raise AssertionError("a name list that matches nothing must fail")
    except ValueError:
        pass

    class Stub(torch.nn.Module):  # stands in for a qat_wino conv: weight (cout, cin, 3, 3) and an optional bias
        def __init__(self, bias):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(6, 4, 3, 3))
            self.bias = torch.nn.Parameter(torch.randn(6)) if bias else None

    torch.manual_seed(0)
    x = torch.randn(2, 4, 8, 8)
    for bias in (True, False):
        stub = Stub(bias)
        net = torch.nn.Sequential(torch.nn.Sequential(stub), torch.nn.ReLU())  # a nested name, "0.0", like resnet's conv1.0
        to_exact(net, ["0.0"])
        assert isinstance(net[0][0], torch.nn.Conv2d)
        want = torch.nn.functional.conv2d(x, stub.weight, stub.bias, padding=1)
        assert torch.allclose(net[0][0](x), want, atol=1e-6)

    v = torch.arange(1001.0) - 500  # |v| = 0, 1, 1, 2, 2, ..., 500, 500
    assert abs(pct(v).item() - 500) < 0.1 and abs(pct(v, 0.5).item() - 250) < 1
    assert abs(rel(torch.tensor([3.0, 4.0]), torch.tensor([3.0, 0.0])) - 4 / 3) < 1e-6


def test_keep_winograd():
    """ml.winograd_bridge.keep_winograd, the swap of the arm phase_14_winograd_f63_every2_pack and of f63_collapse --wino-on:
    every2 keeps Winograd on the 1st, 3rd, ... qat_wino conv in module order (an exact 1x1 in between does not count) and
    makes the others exact convs with the same output; "all" changes nothing."""
    import torch

    from ml.winograd_bridge import keep_winograd

    class Wino(torch.nn.Conv2d):  # stands in for a qat_wino conv: a 3x3 conv that carries an observer
        def __init__(self):
            super().__init__(4, 4, 3, padding=1)
            self.register_buffer("act_absmax", torch.ones(()))

    torch.manual_seed(0)
    net = torch.nn.Sequential(Wino(), torch.nn.ReLU(), torch.nn.Sequential(Wino(), torch.nn.Conv2d(4, 4, 1)), Wino())
    x = torch.randn(2, 4, 8, 8)
    want = net(x)
    assert keep_winograd(net, "all") == []
    assert keep_winograd(net, "every2") == ["2.0"]
    assert [type(m) is Wino for m in (net[0], net[2][0], net[3])] == [True, False, True]
    assert torch.allclose(net(x), want, atol=1e-6)
    net = torch.nn.Sequential(Wino(), torch.nn.ReLU(), torch.nn.Sequential(Wino(), torch.nn.Conv2d(4, 4, 1)), Wino())
    assert keep_winograd(net, "firsthalf") == ["3"]  # 3 eligible: the first two stay Winograd
    net = torch.nn.Sequential(Wino(), torch.nn.ReLU(), torch.nn.Sequential(Wino(), torch.nn.Conv2d(4, 4, 1)), Wino())
    assert keep_winograd(net, "lasthalf") == ["0"]  # the last two stay Winograd


def test_f63_kept_fractions():
    """scripts/phase14/f63_collapse.kept_fractions on one packed F(6,3) conv: an input filling the observer's INT8 range
    keeps its codes and most of U, a 6x6 map (resnet18's layer4) gets the forward's tile padding, and a signal far below
    the observer's absmax (the 2026-11-08 diagnosis: observers calibrated on the error-compounded activations) loses
    every code, so nothing reaches U."""
    import pytest
    import torch

    from ml.winograd_bridge import bridge_root, import_bridge_module
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")
    from scripts.phase14.f63_collapse import kept_fractions

    torch.manual_seed(0)
    conv = import_bridge_module("qat_wino").make_wino_conv("f63", pack=True, u_w=9, v_w=8)(4, 4, bias=False).eval()
    conv.act_absmax.fill_(1.0)
    x = torch.rand(2, 4, 12, 12) * 2 - 1
    xk, uk, vk = kept_fractions(conv, x)
    assert xk > 0.99 and uk > 0.5 and vk > 0.9, (xk, uk, vk)
    assert kept_fractions(conv, x[..., :6, :6])[1] > 0.5
    assert kept_fractions(conv, x * 0.002)[:2] == (0.0, 0.0)  # |x| <= 1/500 of absmax: every code rounds to 0
    # a synthesized netlist's fixed scales (--hw-params): `su` 1-3 bits under the analytic worst case keeps more of U, and
    # `sv` is the netlist's, not the one computed from V (a huge sv_hw leaves nothing of V)
    hw = import_bridge_module("qat_wino").make_wino_conv("f63", pack=True, u_w=9, v_w=8, hw_params="f63c")(4, 4, bias=False).eval()
    hw.act_absmax.fill_(1.0)
    assert kept_fractions(hw, x)[1] >= uk
    hw.sv_hw.fill_(30.0)
    assert kept_fractions(hw, x)[2] == 0.0


def test_f63_probe_summary_row(tmp_path):
    """scripts/phase14/f63_probe_summary: observers doubling at every Winograd conv -> growth x2 per conv; conv_gain's median
    drift_out / drift_in per kind (a conv with no drift reaching it is skipped); file names -> net / mode / draw."""
    import pytest

    from scripts.phase14.f63_probe_summary import row, rows

    layer = lambda i: dict(absmax_ratio=2.0 ** i, x_kept=1 - i / 10, u_kept=0.5 / (i + 1))
    cg = {"a": dict(kind="winograd", k=3, drift_in=0.0, drift_out=0.1), "b": dict(kind="winograd", k=3, drift_in=0.1, drift_out=0.2),
          "c": dict(kind="exact", k=1, drift_in=0.2, drift_out=0.1), "d": dict(kind="exact", k=3, drift_in=0.2, drift_out=0.3)}
    f63 = dict(top1=1.5, layers=[layer(i) for i in range(4)], conv_gain=cg)
    r = row(f63)
    assert r["growth_per_conv"] == pytest.approx(2.0) and r["max_absmax_ratio"] == 8.0
    assert r["min_x_kept"] == pytest.approx(0.7) and r["min_u_kept"] == pytest.approx(0.125)
    assert (r["gain_wino"], r["gain_exact1x1"], r["gain_exact3x3"]) == pytest.approx((2.0, 0.5, 1.5))
    (tmp_path / "f63_probe_vgg13_fpga_every2_s1.json").write_text(json.dumps({"new": {"f63": f63}}))
    (tmp_path / "f63_probe_vgg13_fpga_default_s0_draco1.json").write_text(json.dumps({"new": {"f63": f63}}))
    (tmp_path / "f63_collapse_vgg13_fpga_f63c.json").write_text(json.dumps({"net": "vgg13_fpga", "hw_params": {"f63": "f63c"},
                                                                            "new": {"f63": f63}}))
    assert sorted((x["net"], x["mode"], x["draw"]) for x in rows(tmp_path)) == [
        ("vgg13_fpga", "default", "s0_draco1"), ("vgg13_fpga", "every2", "s1"), ("vgg13_fpga", "f63c", "unseeded")]


def test_ranked_arms_keep_the_half_with_least_own_error():
    """The ranked arms (RANKED, their yamls' wino_on) keep F(6,3) on the ceil(n/2) eligible convs with the least
    1 - cos_clean alone at epoch 0, read from the firsthalf / lasthalf probes, whose union covers every conv."""
    from pathlib import Path

    from ml.winograd_bridge import wino_keep

    probes = Path(__file__).resolve().parents[1] / "results/phase_14_winograd_numerics"
    for net, names in wn.ELIGIBLE.items():
        err = {}
        for half in ("firsthalf", "lasthalf"):
            probe = json.loads((probes / f"f63_probe_{net}_{half}_s0.json").read_text())
            err.update({c["name"]: 1 - c["cos_clean"] for c in probe["new"]["f63"]["layers"]})
        assert set(err) == set(names), net
        k = (len(names) + 1) // 2
        assert wino_keep(names, f"only:{wn.RANKED}") == {names.index(c) for c in sorted(names, key=err.get)[:k]}, net


def test_su_mode_reaches_the_convs_and_pairs_with_hw_params(tmp_path):
    """ml.winograd_bridge.load_qat_wino_model hands qat_wino.su_mode to every converted conv: per layer never on a netlist's
    scales, shared only on one (and then one parameter for the whole net); the calibration dump records the su in use."""
    import pytest
    import torch

    from ml.config import QATWinoConfig
    from ml.winograd_bridge import bridge_root, dump_wino_calibration, load_qat_wino_model
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")

    ctor = lambda: torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(4, 4, 3, padding=1))
    torch.save(ctor().state_dict(), tmp_path / "tiny_best.pth")
    load = lambda **kw: load_qat_wino_model("tiny", {"ctor": ctor}, tmp_path, torch.device("cpu"),
                                            QATWinoConfig(variant="f63", pack=True, **kw))
    wino = lambda m: [c for c in m.modules() if hasattr(c, "su_mode")]
    assert {c.su_mode for c in wino(load(su_mode="layer_cal"))} == {"layer_cal"}
    shared = wino(load(su_mode="shared_learned", hw_params="f63c"))
    assert len(shared) == 2 and shared[0].su_log2 is shared[1].su_log2
    assert "su" in dump_wino_calibration(load(su_mode="layer_learned"))["0"]
    assert "su" not in dump_wino_calibration(load())["0"]
    for bad in (dict(su_mode="shared_learned"), dict(su_mode="layer_cal", hw_params="f63c")):
        with pytest.raises(ValueError):
            load(**bad)


def test_learned_su_arms_barely_moved():
    """The learned U-shift arms (PHASE14_LOG 2026-12-03), 50 QAT epochs at lr 1e-4: sulearned's per-conv su never left its
    analytic start (`su_from_bt`, u_w 9), so it is the worst-case arm again; sushared's one su for the net moved 1 bit at 4 of
    the 64 tile positions off the f63c netlist's SU_FLAT, the same in every conv -- what the article and figure 03 say."""
    from pathlib import Path

    import pytest
    import torch

    from ml.winograd_bridge import bridge_root, import_bridge_module
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")
    q = import_bridge_module("qat_wino")
    start = {"sulearned": q.su_from_bt(torch.as_tensor(q.variant_consts("f63")["BT"], dtype=torch.float64), 9).numpy(),
             "sushared": q.hw_scales("f63c", "f63")[0]}
    runs = Path(__file__).resolve().parents[1] / "outputs/pcad"
    for arm, su0 in start.items():
        for net in wn.SCALE_NETS:
            s = json.loads((runs / f"phase_14_winograd_f63_{arm}_pack/{net}/results/{net}_qat_wino_summary.json").read_text())
            su = np.array([c["su"] for c in s["calibration"].values()])
            assert len(su) == len(wn.ELIGIBLE[net]) and (su == su[0]).all(), (arm, net)
            moved = su[0] - su0
            assert np.abs(moved).max() <= 1 and np.count_nonzero(moved) == {"sulearned": 0, "sushared": 4}[arm], (arm, net)


@pytest.mark.parametrize("variant,k", [("f23", 3), ("f32", 2)])
def test_unpacked_winograd_is_a_direct_int8_conv(variant, k):
    """The INT8 baseline arms (phase_14_winograd_f23_nopack, and f32_nopack for the 2x2 nets, 2026-12-14): F(2,3) and its
    2x2 mode F(3,2) without packing give a direct INT8 convolution (3x3 'same', 2x2 'valid'), bit for bit. Integer input
    and weights (scales 1), post_shift = the transforms' own scale (2 bits), so the output is the integer convolution
    saturated to INT8."""
    import torch

    from ml.winograd_bridge import bridge_root, import_bridge_module
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")
    qw = import_bridge_module("qat_wino")
    ps = qw.variant_consts(variant)["POST_SHIFT"]
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-3, 4, (2, 4, 13, 13), generator=g).double()  # small: most outputs unsaturated; odd: a partial tile
    w = torch.randint(-3, 4, (6, 4, k, k), generator=g).double()
    x.view(-1)[0], w.view(-1)[0] = 127.0, 127.0  # absmax 127: scales exactly 1
    m = qw.make_wino_conv(variant, pack=False)(4, 6, bias=False, post_shift=ps).double().eval()
    m.weight.data.copy_(w)
    m.act_absmax.fill_(127.0)
    with torch.no_grad():
        y = m(x)
    ref = torch.nn.functional.conv2d(x, w, padding=(k - 1) // 2).clamp(-128, 127)
    assert ref.abs().lt(127).float().mean() > 0.5  # mostly unsaturated (else the check is vacuous)
    assert torch.equal(y, ref)


def test_f23_with_f32_rest_takes_both_kernels(tmp_path):
    """phase_14_winograd_f23f32_pack (2026-12-16): F(2,3) on the stride-1 3x3 convs, then rest_variant f32 with wino_on all
    takes the stride-1 2x2 ones -- alternating 3-2: conv2 / conv4 F(3,2), conv3 / conv5 F(2,3), conv1 (stride 2) exact; the
    all-3x3 twins take F(2,3) on their 4 and nothing else."""
    import torch

    from configs.loader import load_config
    from ml.config import QATWinoConfig
    from ml.model_registrations import MODEL_REGISTRY
    from ml.winograd_bridge import bridge_root, load_qat_wino_model
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")

    cfg = load_config("experiments/phase_14_winograd_f23f32_pack.yaml")
    for name in cfg["models"]:
        spec = MODEL_REGISTRY[name]
        torch.save(spec["ctor"]().state_dict(), tmp_path / f"{name}_best.pth")
        m = load_qat_wino_model(name, spec, tmp_path, torch.device("cpu"), QATWinoConfig(**cfg["qat_wino"]))
        wino = [c.weight.shape[-1] for c in m.modules() if hasattr(c, "act_absmax")]
        assert wino == ([2, 3, 2, 3] if "kalt3-2" in name else [3] * 4), (name, wino)
        assert [c.stride[0] for c in m.modules() if isinstance(c, torch.nn.Conv2d)] == [2], name  # conv1 alone stays exact


def test_fold_bn_keeps_fp32_outputs():
    """fold_bn (2026-12-14): every BN a conv feeds is folded into that conv on the 14 nets of the bnfold arms, the FP32
    outputs stay (random BN statistics, eval), and no conv -> BN pair is left. resnet18_fpga folds 19 of its 22 (the gate's
    count): the first block of layers 2-4 runs conv -> MaxPool -> BN, a BN no conv feeds, which stays in FP32."""
    import torch

    from configs.loader import load_config
    from ml.model_registrations import MODEL_REGISTRY
    from ml.winograd_bridge import fold_batchnorms

    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    for name in load_config("experiments/phase_14_winograd_f23_bnfold_pack.yaml")["models"]:
        torch.manual_seed(0)
        net = MODEL_REGISTRY[name]["ctor"]().eval()
        for bn in (m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)):
            for t in (bn.running_mean, bn.weight, bn.bias):
                t.data.normal_(0, 0.5)
            bn.running_var.data.uniform_(0.2, 2.0)
        with torch.no_grad():
            ref = net(x)
            folded = fold_batchnorms(net, torch.zeros(1, 3, 64, 64))
            out = net(x)
        assert folded and fold_batchnorms(net, torch.zeros(1, 3, 64, 64)) == [], name
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4 * ref.abs().max().item()), (name, (out - ref).abs().max())
        if name == "resnet18_fpga":
            assert len(folded) == 19 and not any(n.endswith(".0.bn1") and n[5] in "234" for n in folded)


def test_cover_skips_what_the_engine_skips(tmp_path):
    """wino_on=cover (wave 4, 2026-12-16): small_map_convs leaves out, per net, as many convs as the 64-px gate records of the
    calibrated netlists drop against F(2,3)'s (f43v3: output side under 4, f63c: under 6) on all 16 nets, so the cover arms
    and throughput_64px.csv cover the same layers; load_qat_wino_model makes exactly those convs exact, and refuses a net
    with none (the base arm already is that run)."""
    import torch

    from configs.loader import load_config
    from ml.config import QATWinoConfig
    from ml.model_registrations import MODEL_REGISTRY
    from ml.winograd_bridge import bridge_root, load_qat_wino_model, small_map_convs
    if not (bridge_root() / "qat_wino.py").exists():
        pytest.skip("Winograd-FPGA bridge not found (WINOGRAD_FPGA_ROOT)")

    gate = wn.DEFAULT_OUT / "gate64"
    twin = {"alexnet_tv_3x3": "alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn", "vgg16": "vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn"}
    layers = lambda nl, net: len(json.loads((gate / nl / f"{net}.json").read_text())["layers"])
    nets = sorted(p.stem for p in (gate / "f23").glob("*.json"))
    assert len(nets) == 16
    cover = {v: set(load_config(f"experiments/phase_14_winograd_{v}_cover_pack.yaml")["models"]) for v in ("f43c", "f63c")}
    for net in nets:
        model = MODEL_REGISTRY[twin.get(net, net)]["ctor"]()
        for v, nl, m in (("f43c", "f43v3", 4), ("f63c", "f63c", 6)):
            small = small_map_convs(model, m)
            assert len(small) == layers("f23", net) - layers(nl, net), (net, nl, small)
            assert bool(small) == (twin.get(net, net) in cover[v]), (net, v)  # the cover arms run every net that differs

    ctor = lambda: torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.MaxPool2d(16),
                                       torch.nn.Conv2d(4, 4, 3, padding=1))  # 64x64, then 4x4
    torch.save(ctor().state_dict(), tmp_path / "tiny_best.pth")
    load = lambda v: load_qat_wino_model("tiny", {"ctor": ctor}, tmp_path, torch.device("cpu"),
                                         QATWinoConfig(variant=v, pack=True, wino_on="cover"))
    net = load("f63")
    assert hasattr(net[0], "act_absmax") and type(net[2]) is torch.nn.Conv2d
    with pytest.raises(ValueError):
        load("f43")

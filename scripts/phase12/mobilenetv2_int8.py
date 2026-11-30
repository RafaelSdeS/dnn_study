"""Phase 12 -- why the pretrained MobileNetV2 trips the QAT -> INT8 agreement guard (MIN_QAT_INT8_AGREEMENT 0.90 in
scripts/train.py; 0.86-0.90 in its 3 runs, 0.94 for the from-scratch twin; plan 2026-11-30, docs/logs/PHASE11_LOG.md).

For each run: rebuild its QAT model from checkpoints/qat_<net>_best.pth (gitignored: rsync it from PCAD), convert it on
qnnpack (ml.quantization.convert_to_int8, as scripts/train.py) and, on the 10k test images,
  1. reproduce the logged test_qat_top1 / test_int8_top1 / agreement_qat_int8 and the saved logits' predictions -- the
     check that the rebuild is the run (`rebuild_ok`);
  2. SQNR (dB) of INT8 against QAT at every quantized point -- the QuantStub, each conv, each residual add (skip_add),
     the functional GAP's output (the classifier's input) and the logits -- on the first --n-sqnr test images: where the
     two models part and whether it grows with depth;
  3. the GAP counterfactual: torchvision's functional F.adaptive_avg_pool2d, which ml.quantization.requantize_avg_pools
     cannot reach (its docstring), swapped for _RequantizedPool -- float pool + its own observer, the alexnet_3x3_gap fix
     (PHASE11_LOG "Quantized GAP") -- whose observer alone calibrates on --n-calib train images, every weight and other
     observer frozen; then the QAT / INT8 top-1 and the INT8 agreement with the ORIGINAL QAT predictions (the guard's).
Reading fixed beforehand (PHASE11_LOG 2026-11-30): agreement >= 0.95 in the 3 pretrained runs with the counterfactual ->
the functional GAP is the cause; else the SQNR profile names the next suspect.

-> results/phase_12_robustness/mobilenetv2_int8_<experiment>_<net>.json. CPU only, a few minutes per run.

    python -m scripts.phase12.mobilenetv2_int8 [--runs <run dir> ...]
"""
import argparse
import copy
import json
import math
import types
from pathlib import Path

import numpy as np
import torch
import torch.ao.quantization as tq
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

import ml.model_registrations  # noqa: F401  (fills MODEL_REGISTRY)
from ml.data import _TinyImageNetVal, _val_transform
from ml.quantization import INT8_QAT_QCONFIG, _RequantizedPool, build_qat_from_model, convert_to_int8
from ml.registry import MODEL_REGISTRY
from ml.runtime import capture_provenance, ensure_dataset_path, load_profile

ROOT = Path(__file__).resolve().parents[2]
RUNS = [ROOT / "outputs/pcad" / p for p in (
    "phase_11/phase_11_families/mobilenetv2", "phase_12_finetune_pretrained_lr1e3/mobilenetv2",
    "phase_12_finetune_pretrained_lr1e4/mobilenetv2", "phase_11/phase_11_families/mobilenetv2_scratch")]
OUT = ROOT / "results/phase_12_robustness"


def load_qat(run):
    """The run's trained QAT model, observers off and eval, as scripts/train.py evaluates and converts it."""
    net = run.name
    qat = build_qat_from_model(MODEL_REGISTRY[net]["ctor"](), net, torch.device("cpu"))
    ck = torch.load(run / "checkpoints" / f"qat_{net}_best.pth", map_location="cpu", weights_only=False)
    qat.load_state_dict(ck.get("model_state_dict", ck))
    qat.apply(tq.disable_observer)
    return qat.eval()


def logits(model, loader):
    with torch.no_grad():
        return torch.cat([model(x) for x, _ in loader]).numpy()


def top1(z, labels):
    return 100 * float((z.argmax(1) == labels).mean())


def agree(a, b):
    return float((a.argmax(1) == b.argmax(1)).mean())


def points(int8):
    """The quantized points both graphs share, in module order (each name exists in the QAT model too)."""
    return ["base.quant"] + [n for n, m in int8.named_modules()
                             if isinstance(m, torch.ao.nn.quantized.Conv2d) or n.endswith("skip_add.activation_post_process")]


def capture(model, names, x, scales=None):
    """Every point's output on x (dequantized), the classifier's input (= the GAP's output) and the logits; `scales`
    (a dict) gets each quantized output's step."""
    got = {}
    hs = [model.get_submodule(n).register_forward_hook(lambda _m, _i, o, n=n: got.__setitem__(n, o)) for n in names]
    hs.append(model.get_submodule("base.classifier").register_forward_pre_hook(lambda _m, i: got.__setitem__("gap", i[0])))
    with torch.no_grad():
        got["logits"] = model(x)
    for h in hs:
        h.remove()
    if scales is not None:
        scales.update({k: v.q_scale() for k, v in got.items() if v.is_quantized})
    return {k: v.dequantize() if v.is_quantized else v for k, v in got.items()}


def sqnr(qat, int8, loader):
    """SQNR (dB) of int8 against qat at each point, summed over the loader's images, and `rms_steps`: the QAT signal's
    RMS in units of the point's INT8 step -- how many levels a typical value uses (few = a range stretched by rare
    peaks, where one step of difference weighs a lot)."""
    names = points(int8)
    sig, err, num, scales = {}, {}, {}, {}
    for x, _ in loader:
        a, b = capture(qat, names, x), capture(int8, names, x, scales)
        for k in a:
            sig[k] = sig.get(k, 0.0) + a[k].double().pow(2).sum().item()
            err[k] = err.get(k, 0.0) + (b[k].double() - a[k].double()).pow(2).sum().item()
            num[k] = num.get(k, 0) + a[k].numel()
    # a block without a residual never calls its skip_add: no entry
    return [{"point": k, "sqnr_db": 10 * math.log10(sig[k] / err[k]) if err[k] else math.inf,
             "rms_steps": math.sqrt(sig[k] / num[k]) / scales[k] if k in scales else None}
            for k in names + ["gap", "logits"] if k in sig]


def with_requantized_gap(qat, calib):
    """qat with the functional GAP replaced by _RequantizedPool; only its new observer calibrates (on calib)."""
    m = copy.deepcopy(qat)
    pool = _RequantizedPool(nn.AdaptiveAvgPool2d(1))
    pool.qconfig = INT8_QAT_QCONFIG
    tq.prepare_qat(pool.train(), inplace=True)
    m.base.gap = pool
    # torchvision's MobileNetV2._forward_impl with the module in place of F.adaptive_avg_pool2d
    m.base._forward_impl = types.MethodType(lambda self, x: self.classifier(torch.flatten(self.gap(self.features(x)), 1)), m.base)
    m.eval()
    with torch.no_grad():
        for x, _ in calib:
            m(x)
    pool.apply(tq.disable_observer)
    return m


def diagnose(run, test, sqnr_loader, calib, labels):
    net = run.name
    summary = json.loads((run / "results" / f"{net}_summary.json").read_text())
    saved = {s: np.load(run / "results" / f"{net}_{s}_test_logits.npz")["logits"] for s in ("qat", "int8")}
    qat = load_qat(run)
    z_qat = logits(qat, test)
    int8 = convert_to_int8(qat)  # qnnpack: ml.quantization.ACCURACY_ENGINE, the engine the INT8 numbers come from
    z_int8 = logits(int8, test)
    rebuild = dict(qat_top1=top1(z_qat, labels), int8_top1=top1(z_int8, labels), agreement_qat_int8=agree(z_qat, z_int8),
                   logged={k: summary[k] for k in ("test_qat_top1", "test_int8_top1", "agreement_qat_int8")},
                   agree_saved_qat=agree(z_qat, saved["qat"]), agree_saved_int8=agree(z_int8, saved["int8"]))
    rebuild["rebuild_ok"] = (abs(rebuild["agreement_qat_int8"] - summary["agreement_qat_int8"]) <= 0.01
                             and abs(rebuild["int8_top1"] - summary["test_int8_top1"]) <= 0.5)
    profile = sqnr(qat, int8, sqnr_loader)
    cf = with_requantized_gap(qat, calib)
    z_cf_qat = logits(cf, test)
    z_cf_int8 = logits(convert_to_int8(cf), test)
    counterfactual = dict(gap_scale=float(cf.base.gap.quant.activation_post_process.scale), qat_top1=top1(z_cf_qat, labels),
                          int8_top1=top1(z_cf_int8, labels), agreement_int8_vs_original_qat=agree(z_qat, z_cf_int8),
                          agreement_int8_vs_own_qat=agree(z_cf_qat, z_cf_int8))
    return dict(run=str(run.resolve().relative_to(ROOT)), net=net, rebuild=rebuild, sqnr=profile, gap_counterfactual=counterfactual)


def main(runs=RUNS, n_sqnr=1000, n_calib=400, bs=100, out=OUT):
    torch.manual_seed(0)
    train_dir = ensure_dataset_path(load_profile("local", "runtime"))
    tf = _val_transform(64)  # every MobileNetV2 run: data.img_size 64, no upscale_to (resolved_config.json)
    train = ImageFolder(train_dir, transform=tf)
    ds = _TinyImageNetVal(train_dir.parent / "val", train.class_to_idx, tf)
    test = DataLoader(ds, batch_size=bs)
    labels = np.array([y for _, y in ds.samples])
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:n_calib].tolist()
    calib = DataLoader(Subset(train, pick), batch_size=bs)
    sqnr_loader = DataLoader(Subset(ds, range(n_sqnr)), batch_size=bs)
    Path(out).mkdir(parents=True, exist_ok=True)
    for run in map(Path, runs):
        res = diagnose(run, test, sqnr_loader, calib, labels)
        res.update(n_sqnr=n_sqnr, n_calib=n_calib, provenance=capture_provenance())
        f = Path(out) / f"mobilenetv2_int8_{run.parent.name}_{run.name}.json"
        f.write_text(json.dumps(res, indent=1))
        r, c = res["rebuild"], res["gap_counterfactual"]
        print(f"{res['run']}: rebuild ok={r['rebuild_ok']} int8 {r['int8_top1']:.2f} (logged {r['logged']['test_int8_top1']:.2f}) "
              f"agreement {r['agreement_qat_int8']:.4f} (logged {r['logged']['agreement_qat_int8']:.4f}) | GAP requantized: "
              f"int8 {c['int8_top1']:.2f}, agreement vs original QAT {c['agreement_int8_vs_original_qat']:.4f} -> {f.name}",
              flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="+", type=Path, default=RUNS)
    p.add_argument("--n-sqnr", type=int, default=1000)
    p.add_argument("--n-calib", type=int, default=400)
    a = p.parse_args()
    main(a.runs, a.n_sqnr, a.n_calib)

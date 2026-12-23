"""The runs of Phases 11-17 as tables: load() (one row per run), frame() (+ each run's factors), the epochs (curves), the
per-image test hits, and the slices more than one script reads. Nothing here draws.

scripts/analysis/ is what the phase scripts, the papers and the slides share. It imports from none of them
(tests/test_analysis_layers.py), so a change in one phase's script cannot move another's numbers.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from configs.loader import load_config
from ml.runtime import experiment_dir

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/phase_11_kernel_size_comparison"  # Phase 11's: the tracked epochs (CURVES) are here
RUNS = (ROOT / "outputs/pcad", ROOT / "outputs/local")  # every runtime a run can come from (CLAUDE.md "Layout")
ARCHIVE = RUNS[0] / "archive_adamw_recipe"  # the superseded AdamW-recipe runs, flat phase_11_*/<model>/results (not grouped)
BASE_KEY = "alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn"  # torchvision's AlexNet, unadapted (1x1 map at 64 px), from scratch
# The same net at the 6x6 map it was designed for (Tiny ImageNet enlarged to 224, phase_11_input224): the AlexNet reference
# at a healthy map, drawn beside BASE_KEY wherever that one is a line -- BASE_KEY's 35.5% is the 1x1 map's, not AlexNet's
# (docs/logs/PHASE11_LOG.md "Progress 2026-10-19").
HEALTHY_KEY = "alexnet_k11-5-3_stride4_3pool3x3_map6_fcdrop_nobn_in224"
# A run whose best FP32 epoch falls before EARLY_FRAC of its budget was picked while the cosine LR was still high: QAT
# starts from that un-annealed checkpoint and its own LR decay adds 2-4 pp, so its FP32 -> INT8 is not a quantization
# effect (docs/logs/PHASE11_LOG.md "Early best FP32 epoch", 2026-10-13). The figures mark these runs; none is dropped.
EARLY_FRAC = 0.8


def load(*roots: Path, prefix: str = "phase_11_") -> pd.DataFrame:
    """One row per run, accuracies on the held-out test set (Tiny ImageNet's official val split; the 90/10 split of
    train/ only picked each run's best epoch). fp32/qat/int8 are NaN for a run without the current quant_protocol
    (ml/quantization.py:QUANT_PROTOCOL); qat_raw/int8_raw/fp32_val are its validation-split numbers, all the superseded
    runs have (design_figures --archive draws those). `results` is the run's results dir, where the per-image
    *_test_logits.npz live (factor_effects' McNemar tests). roots default to RUNS (every runtime: a cell may have run on
    PCAD or the laptop, never on both); ARCHIVE reads the superseded runs. prefix: the experiment dirs to read (Phase 12's
    robustness runs are phase_12_*: another recipe or dataset, so never mixed with the design's).
    lat_* = forward latency per image at batch 1 (ms): FP32 on the training GPU and on CPU, INT8 on CPU.
    params_eff_m/macs_eff_m/int8_eff_mb/fp32_eff_mb = the same costs without the FC-head weights that only multiply AdaptiveAvgPool
    copies (replicated_weights): the cost axes of the figures; the as-built ones stay for the tables."""
    from ml.quantization import QUANT_PROTOCOL

    rows = []
    # a live root holds phase_11_* under phase_11/ (ml/runtime.py:experiment_dir), ARCHIVE holds them flat: read both
    dirs = {d for r in (roots or RUNS) for d in (r, experiment_dir(r, prefix).parent)}
    for p in sorted(q for d in dirs for q in d.glob(f"{prefix}*/*/results/*_summary.json")):
        d = json.loads(p.read_text())
        prov, key = d["config"]["provenance"], p.parents[1].name
        post_fix = d.get("quant_protocol") == QUANT_PROTOCOL
        nan = float("nan")
        rows.append(dict(
            exp=p.parents[2].name.removeprefix(prefix), key=key, seed=d["config"]["experiment"]["seed"],
            fp32=d["test_fp32_top1"] if post_fix else nan, qat=d["test_qat_top1"] if post_fix else nan,
            int8=d["test_int8_top1"] if post_fix else nan, fp32_val=d["fp32_top1"], results=p.parent,
            qat_raw=d["qat_top1"], int8_raw=d["int8_top1"],
            params_m=d["params_m"], macs_m=d["macs"] / 1e6, fp32_mb=d["fp32_size_mb"], int8_mb=d["int8_size_mb"], best_ep=d["epochs"],
            qat_best_ep=d.get("qat_best_epoch"),  # 0-based like best_ep: the QAT epoch the INT8 model is converted from
            early_best=bool(d.get("epochs_budget")) and d["epochs"] + 1 < EARLY_FRAC * d["epochs_budget"],  # epochs is 0-based
            ece=d.get("test_fp32_ece") if post_fix else nan, post_fix=post_fix, git_hash=prov.get("git_hash", "")[:7],
            git_dirty=prov.get("git_dirty"), gpu=prov.get("gpu_name"),
            # where the latencies were measured: same GPU name, different CPUs on tupi1/2 vs tupi3-6 (no cpu_model
            # before 2026-10-06 -> hostname)
            machine=f"{prov.get('gpu_name')} / {prov.get('cpu_model') or prov.get('hostname')}",
            host=prov.get("hostname"),  # nyx and hefesto share one GPU / CPU model
            lat_gpu=d.get("fp32_bs1_latency_ms_per_image"),
            lat_cpu=d.get("fp32_cpu_bs1_latency_ms_per_image"), lat_int8=d.get("int8_bs1_latency_ms_per_image")))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    assert not df[df.post_fix & df.git_dirty].shape[0], df[df.post_fix & df.git_dirty][["exp", "key", "git_hash"]]
    twice = df[df.duplicated(["exp", "key"], keep=False)]  # one canonical result per cell (CLAUDE.md): archive the other
    assert twice.empty, twice[["exp", "key", "results"]]
    rep = df.key.map(replicated_weights) / 1e6  # one int8 byte per weight; int8_mb is MiB (ml.reporting.disk_mb)
    df["params_eff_m"], df["macs_eff_m"], df["int8_eff_mb"] = df.params_m - rep, df.macs_m - rep, df.int8_mb - rep * 1e6 / 2**20
    df["fp32_eff_mb"] = df.fp32_mb - 4 * rep * 1e6 / 2**20  # four bytes per FP32 weight
    df["drop_qat"] = df.fp32 - df.qat      # FP32 -> fake-quant (what QAT costs)
    df["drop_convert"] = df.qat - df.int8  # fake-quant -> real INT8 (what convert_to_int8 costs)
    df["drop_total"] = df.fp32 - df.int8
    return df


@lru_cache(maxsize=None)
def replicated_weights(key: str) -> int:
    """ml.reporting.replicated_fc_weights of a run's architecture, built on the meta device: shapes only, and a
    pretrained net is measured on its from-scratch twin's identical architecture, so no weights are downloaded."""
    import torch
    from ml.model_registrations import CELL_FACTORS
    from ml.registry import MODEL_REGISTRY
    from ml.reporting import replicated_fc_weights

    arch = next((k for k in (key.removesuffix("_pretrained"), f"{key}_scratch", key) if k in MODEL_REGISTRY), None)
    if arch is None:  # ponytail: an archived run whose name left the registry -- as built, only the --archive preview
        return 0
    side = CELL_FACTORS.get(arch, {}).get("input_size", 64)  # at 224 the FC head sees torchvision's 6x6: nothing copied
    with torch.device("meta"):
        return replicated_fc_weights(MODEL_REGISTRY[arch]["ctor"](), input_size=(1, 3, side, side))


def healthy_run():
    """HEALTHY_KEY's FP32 / INT8 test top-1 (seed 42, current quant protocol), None until that run has finished. It is
    outside core() (input_size 224), so its summary is read directly."""
    from ml.quantization import QUANT_PROTOCOL

    for root in RUNS:
        p = experiment_dir(root, "phase_11_input224") / HEALTHY_KEY / "results" / f"{HEALTHY_KEY}_summary.json"
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("quant_protocol") == QUANT_PROTOCOL:
                return {"fp32": d["test_fp32_top1"], "int8": d["test_int8_top1"]}


LOG_EPOCH = re.compile(r"Epoch\s+(?P<epoch>\d+)/(?P<budget>\d+) \| train_loss=(?P<train_loss>[\d.]+) train_acc=(?P<train_acc>[\d.]+)% "
                       r"\| val_loss=(?P<val_loss>[\d.]+) val_acc=(?P<val_acc>[\d.]+)% val_top5=(?P<val_top5>[\d.]+)%")
CURVES = "curves.csv.gz"  # in TABLES: every run stage's epochs, the tracked copy of what the gitignored logs hold
CURVE_ID, CURVE_COLS = ["exp", "key", "stage"], ["epoch", "budget", "train_loss", "train_acc", "val_loss", "val_acc", "val_top5"]


def update_curves(df) -> pd.DataFrame:
    """The per-epoch lines Trainer logs, one row per epoch of every run stage of df (epochs 1-based), kept in TABLES/CURVES.
    A stage whose log is here is read again, any other keeps its tracked rows; one with neither stops the script."""
    path = TABLES / CURVES
    kept = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=CURVE_ID + CURVE_COLS)
    kept = dict(list(kept.groupby(CURVE_ID))) if len(kept) else {}
    parts, missing = [], []
    for r in df.sort_values(["exp", "key"]).itertuples():
        for stage, name in (("fp32", f"{r.key}.log"), ("qat", f"qat_{r.key}.log")):
            log, run = r.results.parent / "logs" / name, (r.exp, r.key, stage)
            ep = {int(m["epoch"]): m.groupdict() for m in LOG_EPOCH.finditer(log.read_text(errors="ignore"))} if log.exists() else {}
            if ep:  # a resumed epoch keeps its last line
                part = pd.DataFrame([ep[e] for e in sorted(ep)], columns=CURVE_COLS).apply(pd.to_numeric)
                parts.append(part.assign(**dict(zip(CURVE_ID, run)))[CURVE_ID + CURVE_COLS])
            elif run in kept:
                parts.append(kept[run])
            else:
                missing.append(f"{r.exp}/{r.key} {stage}")
    if missing:
        raise SystemExit(f"{len(missing)} run stages have neither a log nor rows in {path}: {', '.join(missing[:10])}\nfetch the logs:\n"
                         "  rsync -a --prune-empty-dirs --include='*/' --include='phase_11_*/*/logs/*.log' --exclude='*' \\\n"
                         "      rsdsouza@gppd-hpc.inf.ufrgs.br:dnn_study/outputs/pcad/phase_11/ outputs/pcad/phase_11/")
    c = pd.concat(parts, ignore_index=True)
    c.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})  # mtime 0: the same rows give the same bytes
    return c


def curves() -> dict:
    """{(exp, key, stage): its epochs in order}, from the tracked file (exp without the phase_11_ prefix, as load() has it)."""
    path = TABLES / CURVES
    return _curves(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _curves(path, _mtime):
    return dict(list(pd.read_csv(path).groupby(CURVE_ID)))


def _f(kernels, family="alexnet", stride=2, pool_kernel=2, pool_count=2, head="fc", bn=False, dropout=False,
       pretrained=False, approx=False):
    return dict(family=family, kernels=kernels, stride=stride, pool_kernel=pool_kernel, pool_count=pool_count, head=head,
                bn=bn, dropout=dropout, pretrained=pretrained, approx=approx)


S4P3 = dict(stride=4, pool_kernel=3, pool_count=3)  # torchvision's AlexNet layout
LEGACY = {  # superseded run -> the factors of the cell it previews; approx = not layer-for-layer that cell
    "alexnet_adapted_orig_fc": _f("k11-5-3"), "alexnet_adapted_orig_gap": _f("k11-5-3", head="gap"),
    "alexnet_3x3_fc": _f("k3x3"), "alexnet_3x3_gap": _f("k3x3", head="gap"), "alexnet_3x3_gap_bn": _f("k3x3", head="gap", bn=True),
    "alexnet_adapted_2x2_fc": _f("k2x2", approx=True), "alexnet_adapted_2x2_gap": _f("k2x2", head="gap", approx=True),
    "alexnet_mixed_fc": _f("kalt3-2", approx=True), "alexnet_mixed": _f("kalt3-2", head="gap", approx=True),
    "alexnet_mixed_fc_bn": _f("kalt3-2", bn=True, approx=True), "alexnet_mixed_bn": _f("kalt3-2", head="gap", bn=True, approx=True),
    "alexnet_geo_s4_p3_fc": _f("k11-5-3", **S4P3), "alexnet_geo_s4_p3_gap": _f("k11-5-3", head="gap", **S4P3),
    "alexnet_geo_s4_p3_fc_k3": _f("k3x3", **S4P3), "alexnet_geo_s4_p2_fc": _f("k11-5-3", stride=4),
    "alexnet_geo_s2_p3_fc": _f("k11-5-3", pool_kernel=3, pool_count=3), "alexnet_geo_s2_p2_drop_fc": _f("k11-5-3", dropout=True),
    "alexnet_tv_scratch": _f("k11-5-3", dropout=True, **S4P3), "alexnet_tv": _f("k11-5-3", dropout=True, pretrained=True, **S4P3),
    "alexnet_tv_3x3": _f("k3x3", dropout=True, **S4P3), "alexnet_tv_2x2": _f("k2x2", dropout=True, approx=True, **S4P3),
    "alexnet_adapted_orig_fc_pt": _f("k11-5-3", pretrained=True),
    "alexnet_stacked": _f("k3x3stacked", bn=True), "alexnet_stacked_gap": _f("k3x3stacked", head="gap", bn=True),
    "vgg16": _f("k3x3", "vgg16", stride=1, pool_count=5, bn=True, dropout=True),
    "vgg16_2x2": _f("k2x2", "vgg16", stride=1, pool_count=5, bn=True, dropout=True, approx=True),
}


def core(df: pd.DataFrame) -> pd.DataFrame:
    """Figures 01-22's 64 px design: without the input-size block (phase_11_input224, Tiny ImageNet enlarged to 224), the
    VGG kernel blocks (phase_11_vgg_kernel_blocks) and the controls (phase_11_kernel_controls: width-scaled nets and the
    5x5 net -- the pairing of 04-11 has no width factor), whose questions get figures of their own."""
    return df[(df.input_size.fillna(64) == 64) & ~df.kernels.fillna("").str.startswith("kblocks")
              & (df.get("width", 1.0) == 1.0) & (df.kernels != "k5x5")]


def frame(archive: bool = False, everything: bool = False) -> pd.DataFrame:
    """load() + each run's factors; the families (phase_11_families.yaml) get family 'família' and no grid factors.
    pooling = '<n>pool<k>x<k>', the one pooling factor of the design (pool count and window always change together).
    Only the core() runs unless everything (the all-runs tables)."""
    if archive:
        df = load(ARCHIVE)
        # the old runs only have the validation split; no early-best mark: it is about the current recipe's cosine-to-0
        # SGD, and the previews stay as they were
        df = df.assign(fp32=df.fp32_val, qat=df.qat_raw, int8=df.int8_raw, early_best=False)
        facts = LEGACY
    else:
        from ml.model_registrations import CELL_FACTORS
        df, facts = load(*RUNS), CELL_FACTORS
    if df.empty:
        return df
    families = load_config("experiments/phase_11_families.yaml")["models"]
    df = df[df.key.isin(facts) | df.key.isin(families)]
    assert not df.duplicated(["key", "seed"]).any(), df[df.duplicated(["key", "seed"], keep=False)][["exp", "key", "seed"]]
    f = pd.DataFrame([{"key": k, **v} for k, v in facts.items()])
    df = df.merge(f, on="key", how="left")
    df["family"] = df.family.fillna("família")
    for c in ("bn", "dropout", "pretrained", "approx"):  # bool, so ~ / query("not bn") negate (object dtype would not)
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    df["width"] = df["width"].fillna(1.0) if "width" in df else 1.0  # only the controls' cells carry one
    df["hk"] = np.where(df.family == "família", "família", np.where(df.dropout, "fcdrop", df["head"]))
    df["pooling"] = [f"{n:.0f}pool{k:.0f}x{k:.0f}" if pd.notna(k) else None for n, k in zip(df.pool_count, df.pool_kernel)]
    return df if archive or everything else core(df)


def seed42(df):
    return df[df.seed == 42]


def grid_cells(df, family="alexnet", geom=(2, 2, 2)):
    """The from-scratch cells of one geometry with each head as the reference nets have it -- GAP, or FC with AlexNet's
    Dropout 0.5 (since 2026-10-07; the FC cells without Dropout are only the Dropout contrast): the main factorial's slice."""
    g = seed42(df)
    return g[(g.family == family) & (g.stride == geom[0]) & (g.pool_kernel == geom[1]) & (g.pool_count == geom[2])
             & ((g["head"] == "gap") | g.dropout.astype(bool)) & ~g.pretrained.astype(bool)]


def baseline(df):
    """AlexNet trained from scratch, torchvision's layout (with Dropout): the reference line of every figure."""
    g = seed42(df)
    b = g[(g.family == "alexnet") & (g.kernels == "k11-5-3") & (g.stride == 4) & (g.pool_kernel == 3) & g.dropout.astype(bool)
          & ~g.pretrained.astype(bool) & ~g.bn.astype(bool)]
    return b.iloc[0] if len(b) else None


def winograd_share(r):
    """% of a run's effective MACs (macs_eff_m, figure 13's x) in convs a Winograd F(m, r) engine runs, from its
    *_layer_stats.json: stride 1, dilation 1, groups 1, a 2x2 or 3x3 kernel -- the small kernels the study is about.
    ponytail: layer geometry only; Winograd-FPGA's eligibility_wino.audit_net also tiles the map, not modelled here."""
    p = r.results / f"{r.key}_layer_stats.json"
    if not p.exists():
        return np.nan
    ok = sum(v["macs"] for v in json.loads(p.read_text()).values()
             if v["type"] == "Conv2d" and v["stride"] == [1, 1] and v["dilation"] == [1, 1] and v["groups"] == 1
             and v["kernel_size"] in ([2, 2], [3, 3]))
    return 100 * ok / (r.macs_eff_m * 1e6)


def with_pooling(cells):
    return cells.assign(pooling=cells.pool_count.astype(int).astype(str) + "pool" + cells.pool_kernel.astype(int).astype(str)
                        + "x" + cells.pool_kernel.astype(int).astype(str))


def design_cells():
    """Every cell the phase_11_*.yaml files train (trained yet or not), with its factors."""
    from ml.model_registrations import CELL_FACTORS

    models = {m for p in (ROOT / "configs/experiments").glob("phase_11_*.yaml")
              for m in load_config(f"experiments/{p.name}")["models"]}
    cells = pd.DataFrame([{"cell": k, **f} for k, f in CELL_FACTORS.items() if k in models])
    # the controls (width-scaled nets, k5x5) share every FACTORS value with a design cell: out of the pairing, as in core()
    width = cells["width"].fillna(1.0) if "width" in cells else 1.0  # no control cell in the yamls yet: no column
    return with_pooling(cells[(width == 1.0) & (cells.kernels != "k5x5")])


@lru_cache(maxsize=None)  # each run is in many contrasts
def _test_hits(results, key, stage):
    """Per-image top-1 hits on the held-out test set, or None if the run did not write its test logits."""
    p = results / f"{key}_{stage}_test_logits.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["logits"].argmax(1) == z["labels"]


def _side(l):
    """A conv's square output side, from its MACs = side^2 * c_in * c_out * k^2."""
    cc = l["in_channels"] * l["out_channels"] * l["kernel_size"][0] ** 2
    side = round(math.sqrt(l["macs"] / cc))
    assert side * side * cc == l["macs"], l
    return side

"""What a run reports: sizes, FLOPs, ECE, agreement, per-layer stats, the summary JSON and comparison tables; also the paired
tests (Wilson, McNemar, Holm) and the log parsers. Sizes are weights only, never the optimizer state in *_best.pth."""
import io
import gzip
import json
import math
import re
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def compute_detection_summary(
    model, image_size: int, val_loader, device, checkpoint_path: str | Path | None = None,
) -> dict:
    """Params, FLOPs, disk size, and inference latency/throughput for a trained detection model.

    Mirrors the classification-side fields from make_run_summary (params_m, macs, flops,
    size, latency/throughput), adapted to detection models' list-of-tensors forward signature.
    FLOPs/benchmark are best-effort — SSD's custom ops can trip up fvcore, so failures degrade
    to None rather than crashing a finished training run.
    """
    model = model.eval().to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    macs = flops = None
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.zeros(3, image_size, image_size, device=device)
        analysis = FlopCountAnalysis(model, ([dummy],))
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        macs = analysis.total()
        flops = macs * 2
    except Exception:
        pass

    latency_ms = throughput = None
    try:
        with torch.no_grad():
            n_warmup = 0
            for images, _ in val_loader:
                model([img.to(device) for img in images])
                n_warmup += len(images)
                if n_warmup >= 20:
                    break

            total_images = 0
            t0 = time.perf_counter()
            for images, _ in val_loader:
                model([img.to(device) for img in images])
                total_images += len(images)
                if total_images >= 200:
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        if total_images > 0 and elapsed > 0:
            latency_ms = (elapsed / total_images) * 1000
            throughput = total_images / elapsed
    except Exception:
        pass

    return {
        "params_m": params_m,
        "macs": macs,
        "flops": flops,
        "model_size_mb": disk_mb(checkpoint_path) if checkpoint_path else None,
        "latency_ms_per_image": latency_ms,
        "throughput_img_per_s": throughput,
    }


def compute_segmentation_summary(
    model, image_size: int, val_loader, device, checkpoint_path: str | Path | None = None,
) -> dict:
    """Params, FLOPs, disk size, and inference latency/throughput for a trained segmentation model.

    Mirrors compute_detection_summary, adapted to DeepLabV3Segmenter's batched-tensor forward
    signature (model(images) -> logits) instead of detection's list-of-tensors one.
    """
    model = model.eval().to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    macs = flops = None
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.zeros(1, 3, image_size, image_size, device=device)
        analysis = FlopCountAnalysis(model, (dummy,))
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        macs = analysis.total()
        flops = macs * 2
    except Exception:
        pass

    latency_ms = throughput = None
    try:
        with torch.no_grad():
            n_warmup = 0
            for images, _ in val_loader:
                model(images.to(device))
                n_warmup += images.shape[0]
                if n_warmup >= 20:
                    break

            total_images = 0
            t0 = time.perf_counter()
            for images, _ in val_loader:
                model(images.to(device))
                total_images += images.shape[0]
                if total_images >= 200:
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        if total_images > 0 and elapsed > 0:
            latency_ms = (elapsed / total_images) * 1000
            throughput = total_images / elapsed
    except Exception:
        pass

    return {
        "params_m": params_m,
        "macs": macs,
        "flops": flops,
        "model_size_mb": disk_mb(checkpoint_path) if checkpoint_path else None,
        "latency_ms_per_image": latency_ms,
        "throughput_img_per_s": throughput,
    }


def _model_bytes(path: str | Path) -> bytes | None:
    """Serialized bytes of just the model weights; None if the file doesn't exist.

    save_checkpoint() stores optimizer + scheduler + history alongside the weights, and AdamW
    keeps two momentum buffers per parameter -- so a `{name}_best.pth` file is ~3x the model
    it holds. The INT8 artifact, by contrast, is model-only: its bare state_dict (a pickled
    torch.save(model, ...) until 2026-09-30, same bytes to within ~0.05%). Measuring both files raw made every FP32-vs-INT8 size comparison
    apples-to-oranges and inflated the compression ratio by ~3x (recorded ~11.9x where the
    true FP32->INT8 ratio is ~4x). Unwrapping model_state_dict here puts both sides on the
    same footing for every caller.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        # A legacy pickled nn.Module INT8 artifact -- already model-only, measure as-is.
        return p.read_bytes()
    if isinstance(obj, dict) and "model_state_dict" in obj:
        buf = io.BytesIO()
        torch.save(obj["model_state_dict"], buf)
        return buf.getvalue()
    return p.read_bytes()


def disk_mb(path: str | Path) -> float | None:
    """Model size in MB (weights only, see _model_bytes); None if file doesn't exist."""
    b = _model_bytes(path)
    return len(b) / (1024 ** 2) if b is not None else None


def gzip_mb(path: str | Path) -> float | None:
    """Gzip-compressed model size in MB (lossless, Deep Compression-style entropy coding on top
    of whatever precision the weights are already saved at); None if file doesn't exist."""
    b = _model_bytes(path)
    return len(gzip.compress(b)) / (1024 ** 2) if b is not None else None


def _sdpa_flop_jit(inputs, outputs):
    """MACs for aten::scaled_dot_product_attention (Phase 8 D7): fvcore has no built-in
    handler for this fused op -- nn.MultiheadAttention (vit_tiny/deit_tiny) dispatches to
    it directly, so without this handler every attention layer's QK^T + softmax*V MACs
    are silently dropped from compute_flops()'s total. Verified against the standard
    transformer FLOP-counting formula (2 * num_heads * seq_len^2 * head_dim per layer,
    e.g. Kaplan et al. 2020 Sec 2.1): exact match on vit_tiny (delta = 9,734,400 MACs
    for its 6 layers, batch=1). A no-op for every pre-Phase-8 model -- they contain no
    scaled_dot_product_attention call, so this handler is never invoked for them.
    """
    from fvcore.nn.jit_handles import get_shape
    q_shape, k_shape, v_shape = get_shape(inputs[0]), get_shape(inputs[1]), get_shape(inputs[2])
    *batch_dims, seq_q, head_dim = q_shape
    seq_k = k_shape[-2]
    head_dim_v = v_shape[-1]
    batch = 1
    for b in batch_dims:
        batch *= b
    return batch * seq_q * seq_k * head_dim + batch * seq_q * seq_k * head_dim_v


def compute_flops(model, input_size: tuple = (1, 3, 64, 64)) -> dict:
    """MACs and FLOPs via fvcore. Returns {"macs": int, "flops": int}."""
    from fvcore.nn import FlopCountAnalysis
    import torch
    inp = torch.zeros(input_size)
    # move to same device as model params if possible
    try:
        device = next(model.parameters()).device
        inp = inp.to(device)
    except StopIteration:
        pass
    analysis = FlopCountAnalysis(model, inp)
    analysis.unsupported_ops_warnings(False)
    analysis.uncalled_modules_warnings(False)
    analysis.set_op_handle("aten::scaled_dot_product_attention", _sdpa_flop_jit)
    macs = analysis.total()
    return {"macs": macs, "flops": macs * 2}


def replicated_fc_weights(model, input_size: tuple = (1, 3, 64, 64)) -> int:
    """Weights of a Linear fed by an upsampling AdaptiveAvgPool2d -- a k x k map resampled to more cells, as torchvision's
    AlexNet/VGG heads do at 64 px (1x1 -> 6x6 is 36 copies) -- that only multiply copies. The pool is linear, so that
    Linear folds exactly into one on min(k*k, cells) positions: these weights (= MACs per image, = bytes at INT8) are
    cost the function does not need. 0 without such a head. Works on the meta device (shapes only)."""
    order = []
    hooks = [m.register_forward_hook(lambda mod, i, o: order.append((mod, i[0].shape, o.shape)))
             for m in model.modules() if isinstance(m, (nn.AdaptiveAvgPool2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.zeros(input_size, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    return sum((y[-2] * y[-1] - x[-2] * x[-1]) * y[1] * lin.out_features
               for (pool, x, y), (lin, _, _) in zip(order, order[1:])
               if isinstance(pool, nn.AdaptiveAvgPool2d) and isinstance(lin, nn.Linear) and x[-2] * x[-1] < y[-2] * y[-1])


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """ECE: mean |accuracy - confidence| over n_bins equal-width softmax-confidence bins,
    weighted by bin occupancy. Standard calibration metric (Guo et al. 2017)."""
    probs = torch.softmax(logits.float(), dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(labels)
    edges = torch.linspace(0, 1, n_bins + 1)
    n = logits.size(0)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        acc_bin = correct[in_bin].float().mean().item()
        conf_bin = confidences[in_bin].mean().item()
        ece += (count / n) * abs(acc_bin - conf_bin)
    return ece


def prediction_agreement(path_a: str | Path, path_b: str | Path) -> float | None:
    """Fraction of identical top-1 predictions between two Trainer.evaluate(save_logits=...)
    .npz files (e.g. FP32 vs INT8 on the same val set). None if either file is missing."""
    path_a, path_b = Path(path_a), Path(path_b)
    if not path_a.exists() or not path_b.exists():
        return None
    pred_a = np.load(path_a)["logits"].argmax(axis=1)
    pred_b = np.load(path_b)["logits"].argmax(axis=1)
    return float((pred_a == pred_b).mean())


def wilson_ci(correct: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval (Wilson 1927) for an accuracy of correct/n, as fractions."""
    p, z2 = correct / n, z * z
    center, half = (p + z2 / (2 * n)) / (1 + z2 / n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return center - half, center + half


def mcnemar_p(correct_a, correct_b) -> float:
    """Exact two-sided McNemar p-value (Dietterich 1998) for two classifiers scored on the same images: a binomial
    test on the images exactly one of them gets right. correct_a/correct_b: boolean arrays, one entry per image."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n, k = n01 + n10, min(n01, n10)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvalues) -> list:
    """Holm's step-down adjusted p-values (Holm 1979, Scand. J. Statistics): family-wise error control for the many
    McNemar tests of one contrast table. NaNs (no test) pass through and don't count toward the family size."""
    idx = [i for i, p in enumerate(pvalues) if p == p]
    out, running = list(pvalues), 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (len(idx) - rank) * pvalues[i]))
        out[i] = running
    return out


def layer_stats(model: nn.Module, loader, device, n_batches: int = 10) -> dict:
    """Per Conv2d/Linear: geometry, params/MACs (fvcore by_module), weight range/std, and
    activation stats over up to n_batches of `loader` -- exact max|act| plus p99.9/p99.99 from
    up to 100k subsampled elements per batch (torch.quantile caps at 16M elements total, and a
    deep conv's activations alone can exceed that across many batches). This is the calibration
    data the Winograd-FPGA export (its plan's Sec 5.1) needs, captured once from a saved
    checkpoint so a later export never has to rerun inference to get it.
    """
    from fvcore.nn import FlopCountAnalysis

    model = model.eval().to(device)
    modules = {name: m for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}

    sample = next(iter(loader))[0][:1].to(device)
    flops = FlopCountAnalysis(model, sample)
    flops.unsupported_ops_warnings(False)
    flops.uncalled_modules_warnings(False)
    macs_by_module = flops.by_module()

    acc = {name: {"in_max": 0.0, "in_samples": [], "out_max": 0.0, "out_samples": []} for name in modules}

    def _track(entry: dict, prefix: str, x: torch.Tensor) -> None:
        flat = x.detach().abs().flatten().float()
        entry[f"{prefix}_max"] = max(entry[f"{prefix}_max"], flat.max().item())
        if flat.numel() > 100_000:
            flat = flat[torch.randperm(flat.numel())[:100_000]]
        entry[f"{prefix}_samples"].append(flat.cpu())

    def _hook(name):
        def fn(_m, inp, out):
            _track(acc[name], "in", inp[0])
            _track(acc[name], "out", out)
        return fn

    handles = [m.register_forward_hook(_hook(name)) for name, m in modules.items()]
    seen = 0
    with torch.no_grad():
        for data, _ in loader:
            model(data.to(device))
            seen += 1
            if seen >= n_batches:
                break
    for h in handles:
        h.remove()

    def _percentiles(entry: dict, prefix: str) -> dict:
        samples = torch.cat(entry[f"{prefix}_samples"]) if entry[f"{prefix}_samples"] else torch.zeros(1)
        return {
            "max": entry[f"{prefix}_max"],
            "p999": torch.quantile(samples, 0.999).item(),
            "p9999": torch.quantile(samples, 0.9999).item(),
        }

    stats = {}
    for name, m in modules.items():
        entry = {
            "type": type(m).__name__,
            "params": sum(p.numel() for p in m.parameters()),
            "macs": macs_by_module.get(name, 0),
            "weight_max_abs": m.weight.detach().abs().max().item(),
            "weight_std": m.weight.detach().std().item(),
            "activation_in": _percentiles(acc[name], "in"),
            "activation_out": _percentiles(acc[name], "out"),
        }
        if isinstance(m, nn.Conv2d):
            entry.update(
                kernel_size=list(m.kernel_size), stride=list(m.stride), padding=list(m.padding),
                groups=m.groups, dilation=list(m.dilation),
                in_channels=m.in_channels, out_channels=m.out_channels,
            )
        stats[name] = entry
    return stats


def _avg(values: list) -> float | None:
    """Mean of the non-None entries in values, or None if there are none."""
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def _total(values: list) -> float | None:
    """Sum of the non-None entries in values, or None if there are none."""
    clean = [v for v in values if v is not None]
    return sum(clean) if clean else None


def make_run_summary(
    name: str,
    mode: str,
    fit_results: dict,
    fp32_eval: dict,
    params_m: float,
    fp32_size_mb: float,
    int8_size_mb: float,
    fp32_benchmark: dict,
    flops_results: dict,
    int8_eval: dict | None = None,
    int8_benchmark: dict | None = None,
    fp32_gzip_mb: float | None = None,
    int8_gzip_mb: float | None = None,
    extra: dict | None = None,
) -> dict:
    """Assemble the full per-model run summary with FP32 and INT8 metrics.

    extra, if given, is merged in last -- scripts/train.py's QAT/ECE/agreement/latency-variant
    fields go through it instead of inflating this signature further.
    """
    history = fit_results.get("history", {})
    final_train_loss = history.get("train_loss", [None])[-1]
    epoch_times = history.get("epoch_time_s", [])
    if epoch_times:
        # ponytail: a suspended/hibernated machine leaves one epoch's wall-clock time.time()
        # delta covering the whole sleep (hours, vs. a normal epoch's seconds) -- drop anything
        # past 3x the median rather than letting one outlier skew the run's reported average.
        median_t = statistics.median(epoch_times)
        clean_times = [t for t in epoch_times if t <= median_t * 3] or epoch_times
        avg_epoch_time_s = sum(clean_times) / len(clean_times)
    else:
        avg_epoch_time_s = None
    peak_gpu_mem_mb = max(history.get("peak_gpu_mem_mb", [0]) or [0])
    avg_images_per_sec = _avg(history.get("images_per_sec", []))
    avg_batch_time_s = _avg(history.get("avg_batch_time_s", []))
    avg_cpu_percent = _avg(history.get("cpu_percent", []))
    avg_ram_used_mb = _avg(history.get("ram_used_mb", []))
    avg_gpu_power_w = _avg(history.get("gpu_power_avg_w", []))
    avg_gpu_utilization_pct = _avg(history.get("gpu_utilization_pct", []))
    avg_gpu_temp_c = _avg(history.get("gpu_temp_avg_c", []))
    total_gpu_energy_wh = _total(history.get("gpu_energy_wh", []))

    compression_ratio = (
        fp32_size_mb / int8_size_mb
        if int8_size_mb and int8_size_mb > 0
        else None
    )
    fp32_gzip_ratio = (
        fp32_size_mb / fp32_gzip_mb if fp32_gzip_mb and fp32_gzip_mb > 0 else None
    )
    int8_gzip_ratio = (
        int8_size_mb / int8_gzip_mb if int8_gzip_mb and int8_gzip_mb > 0 else None
    )
    best_top1 = fit_results.get("best_val_top1", fp32_eval.get("top1"))
    param_efficiency = best_top1 / params_m if (best_top1 and params_m) else None
    top1_top5_gap = (
        fp32_eval.get("top5", 0) - fp32_eval.get("top1", 0)
        if fp32_eval.get("top1") is not None and fp32_eval.get("top5") is not None else None
    )
    int8_top1_top5_gap = (
        int8_eval.get("top5", 0) - int8_eval.get("top1", 0)
        if int8_eval and int8_eval.get("top1") is not None and int8_eval.get("top5") is not None else None
    )

    summary = {
        "model_name": name,
        "mode": mode,
        "epochs": fit_results.get("best_epoch"),  # historical name: the 0-based BEST epoch, not a count
        "epochs_used": fit_results.get("epochs_used"),  # epochs actually trained (early stopping included)
        "epochs_budget": fit_results.get("epochs_budget"),  # the configured cap
        # FP32 training metrics
        "best_val_top1": fit_results.get("best_val_top1"),
        "best_val_top5": fit_results.get("best_val_top5"),
        "final_val_top1": fit_results.get("final_val_top1"),
        "final_val_top5": fit_results.get("final_val_top5"),
        "best_val_loss": fit_results.get("best_val_loss"),
        "final_train_loss": final_train_loss,
        # FP32 standalone eval
        "fp32_top1": fp32_eval.get("top1"),
        "fp32_top5": fp32_eval.get("top5"),
        "fp32_loss": fp32_eval.get("loss"),
        "fp32_top1_top5_gap": top1_top5_gap,
        # INT8 eval
        "int8_top1": int8_eval.get("top1") if int8_eval else None,
        "int8_top5": int8_eval.get("top5") if int8_eval else None,
        "int8_loss": int8_eval.get("loss") if int8_eval else None,
        "int8_top1_top5_gap": int8_top1_top5_gap,
        "quantization_drop_top1": (
            fp32_eval.get("top1", 0) - int8_eval.get("top1", 0)
            if int8_eval and "top1" in int8_eval else None
        ),
        # Model sizes & efficiency
        "fp32_size_mb": fp32_size_mb,
        "int8_size_mb": int8_size_mb,
        "params_m": params_m,
        "compression_ratio": compression_ratio,
        # Gzip (lossless entropy coding on top of the saved precision)
        "fp32_gzip_mb": fp32_gzip_mb,
        "int8_gzip_mb": int8_gzip_mb,
        "fp32_gzip_ratio": fp32_gzip_ratio,
        "int8_gzip_ratio": int8_gzip_ratio,
        "param_efficiency_top1_per_m": param_efficiency,
        # FLOPs
        "macs": flops_results.get("macs"),
        "flops": flops_results.get("flops"),
        # Inference benchmarks
        "fp32_latency_ms_per_image": fp32_benchmark.get("latency_ms_per_image"),
        "fp32_throughput_img_per_s": fp32_benchmark.get("throughput_img_per_s"),
        "int8_latency_ms_per_image": int8_benchmark.get("latency_ms_per_image") if int8_benchmark else None,
        "int8_throughput_img_per_s": int8_benchmark.get("throughput_img_per_s") if int8_benchmark else None,
        # Training efficiency
        "avg_epoch_time_s": avg_epoch_time_s,
        "total_training_time_s": fit_results.get("total_training_time_s"),
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "avg_images_per_sec": avg_images_per_sec,
        "avg_batch_time_s": avg_batch_time_s,
        # Hardware utilization (averaged/summed across training epochs)
        "avg_cpu_percent": avg_cpu_percent,
        "avg_ram_used_mb": avg_ram_used_mb,
        "avg_gpu_power_w": avg_gpu_power_w,
        "avg_gpu_utilization_pct": avg_gpu_utilization_pct,
        "avg_gpu_temp_c": avg_gpu_temp_c,
        "total_gpu_energy_wh": total_gpu_energy_wh,
    }
    if extra:
        summary.update(extra)
    return summary


_CLASSIFICATION_LOG_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+)/\d+ \| "
    r"train_loss=(?P<train_loss>[\d.]+) train_acc=(?P<train_acc>[\d.]+)% \| "
    r"val_loss=(?P<val_loss>[\d.]+) val_acc=(?P<val_acc>[\d.]+)% val_top5=(?P<val_top5>[\d.]+)% \| "
    r"lr=(?P<lr>[\d.eE+-]+) peak_mem=(?P<peak_mem_mb>[\d.]+)MB time=(?P<epoch_time_s>[\d.]+)s"
)


def parse_classification_log(path: str | Path) -> pd.DataFrame:
    """Reconstruct per-epoch history from a ml.trainer.Trainer / ml.distillation_trainer.DistillationTrainer
    text log -- both emit the same fixed line per epoch (see Trainer.fit's self.logger.info call).
    Only source of per-epoch curves for runs whose *_resume.pth (the sole checkpoint that ever
    held the full history list) is gone, which is the common case once a run finishes.
    """
    rows = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = _CLASSIFICATION_LOG_RE.search(line)
        if m:
            rows.append({k: (int(v) if k == "epoch" else float(v)) for k, v in m.groupdict().items()})
    return pd.DataFrame(rows)


_DETSEG_LOG_RE = re.compile(
    r"Epoch (?P<epoch>\d+)/\d+ \| Loss: (?P<loss>[\d.]+) \([^)]*\) \| "
    r"(?P<metric_name>mAP|mIoU): (?P<metric_value>[\d.]+)(?: \(@\.50: [\d.]+\))? \| "
    r"LR: (?P<lr>[\d.eE+-]+) \| Time: (?P<epoch_time_s>[\d.]+)s"
)


def parse_detseg_log(path: str | Path) -> pd.DataFrame:
    """Reconstruct per-epoch history from a ml.det_seg_trainer.DetectionTrainer/SegmentationTrainer
    text log. Detection logs mAP, segmentation logs mIoU -- whichever is present in the line comes
    back as `metric_name`/`metric_value` so callers don't need to know the task ahead of time.
    """
    rows = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = _DETSEG_LOG_RE.search(line)
        if m:
            d = m.groupdict()
            rows.append({
                "epoch": int(d["epoch"]), "loss": float(d["loss"]),
                "metric_name": d["metric_name"], "metric_value": float(d["metric_value"]),
                "lr": float(d["lr"]), "epoch_time_s": float(d["epoch_time_s"]),
            })
    return pd.DataFrame(rows)


def load_tensorboard_scalars(event_dir: str | Path) -> pd.DataFrame:
    """Every scalar scripts/train.py's SummaryWriter logged under event_dir, long-form
    (wall_time, step, tag, value). Needs `tensorboard` (in requirements.txt).
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    acc.Reload()
    rows = [
        {"wall_time": e.wall_time, "step": e.step, "tag": tag, "value": e.value}
        for tag in acc.Tags().get("scalars", [])
        for e in acc.Scalars(tag)
    ]
    return pd.DataFrame(rows)


def split_tensorboard_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Tag load_tensorboard_scalars's output with a `session` index per tag.

    scripts/train.py opens one SummaryWriter per model and reuses it across both the FP32
    and QAT stages, so `step` (the epoch number) resets back near 0 partway through the
    event file(s) when QAT starts -- plotting raw `step` would interleave two different
    stages' epochs into one sawtooth line. Every step decrease marks a new stage boundary;
    a SLURM requeue mid-stage does NOT trigger this, since Trainer.fit(resume_from=...)
    continues the epoch count instead of resetting it.
    """
    df = df.sort_values("wall_time").reset_index(drop=True)
    df["session"] = df.groupby("tag", group_keys=False)["step"].apply(lambda s: (s.diff() < 0).cumsum())
    return df


def build_comparison_table(rows: list[dict]) -> pd.DataFrame:
    """Build a sorted comparison DataFrame (by precision then descending top-1)."""
    df = pd.DataFrame(rows)
    sort_cols = [c for c in ["precision", "top1_%"] if c in df.columns]
    if not sort_cols:
        return df.reset_index(drop=True)
    ascending = [True] * len(sort_cols)
    if len(sort_cols) > 1 and "top1_%" in sort_cols:
        ascending[-1] = False
    return df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def create_results_summary(
    results: dict[str, Any],
    config,
    output_path: str | Path,
) -> None:
    """Save experiment results + config to JSON."""
    cfg_dict = asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"config": cfg_dict, **results}, f, indent=2, default=str)

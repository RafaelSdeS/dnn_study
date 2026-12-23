"""The training loop: fit() keeps the best epoch and reloads it before returning, evaluate() reports micro top-1 / top-5 and can
save the logits, benchmark() times the forward pass alone."""
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import psutil
import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .checkpoint import save_checkpoint, load_resume_state
from .config import TrainerConfig
from .profiling import GpuSampler
from .reporting import expected_calibration_error


@contextmanager
def frozen_observers(model: nn.Module):
    """QAT observers keep calibrating in eval() mode (FakeQuantize ignores it): without this, every validation
    pass fitted the activation ranges to the val split. Disables them for the block, then restores each flag."""
    fqs = [m for m in model.modules() if isinstance(m, tq.FakeQuantizeBase)]
    enabled = [m.observer_enabled.clone() for m in fqs]
    model.apply(tq.disable_observer)
    try:
        yield
    finally:
        for m, flag in zip(fqs, enabled):
            m.observer_enabled.copy_(flag)


class BaseTrainer:
    """
    Shared fit() loop for classification/detection/segmentation trainers: optimizer/scheduler/
    scaler construction, resume-state restore, per-epoch bookkeeping (GpuSampler, wandb,
    metrics_callback, early stopping, stop_requested), envelope checkpointing (both the
    per-epoch resume file and the best-metric file), and best-checkpoint reload before
    returning. Concrete subclasses implement the hooks below; each keeps its own fit()
    return shape via _shape_result() -- Trainer's is a tested, widely-consumed contract
    (ml/reporting.py::make_run_summary, several notebooks), so unifying the loop mechanism
    does not mean unifying every subclass's return keys.
    """

    LOGGER_PREFIX = "trainer"

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: TrainerConfig,
        device: torch.device,
        save_dir: Path | str,
        run_name: str,
        num_classes: int = 200,
        wandb_run=None,
        epoch_callback: Optional[Callable[[int, nn.Module], None]] = None,
        metrics_callback: Optional[Callable[[dict], None]] = None,
        log_file: Optional[Path] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        self.save_dir = Path(save_dir)
        self.run_name = run_name
        self.num_classes = num_classes
        self.wandb_run = wandb_run
        self.epoch_callback = epoch_callback
        self.metrics_callback = metrics_callback
        self.stop_requested = False
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(f"{self.LOGGER_PREFIX}.{run_name}")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            self.logger.addHandler(logging.StreamHandler())
            if log_file is not None:
                fh = logging.FileHandler(log_file)
                fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                self.logger.addHandler(fh)

    def request_stop(self) -> None:
        self.stop_requested = True

    # ── hooks concrete subclasses implement ─────────────────────────────
    def _build_criterion(self) -> Optional[nn.Module]:
        raise NotImplementedError

    def _init_history_schema(self) -> dict:
        raise NotImplementedError

    def _train_one_epoch(self, model, optimizer, scaler, criterion) -> dict:
        raise NotImplementedError

    def _validate(self, model, criterion) -> dict:
        raise NotImplementedError

    def _primary_metric_key(self) -> str:
        raise NotImplementedError

    def _log_epoch(self, epoch: int, epoch_metrics: dict) -> None:
        raise NotImplementedError

    def _shape_result(self, history: dict, best_epoch: int, epochs_run: int,
                       total_training_time_s: float, wandb_run_id) -> dict:
        raise NotImplementedError

    def fit(self, resume_from: Optional[Path] = None) -> dict:
        """Run train/val loop, checkpoint best, return this subclass's result dict."""
        cfg = self.cfg
        model = self.model.to(self.device)
        criterion = self._build_criterion()
        if cfg.optimizer == "sgd":  # AlexNet's recipe (Krizhevsky et al. 2012): momentum 0.9, L2 weight decay
            optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        else:
            assert cfg.optimizer == "adamw", cfg.optimizer
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if cfg.warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, total_iters=cfg.warmup_epochs
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.epochs - cfg.warmup_epochs, eta_min=cfg.eta_min
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_epochs]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)
        scaler = torch.amp.GradScaler("cuda") if cfg.use_amp else None

        primary_key = self._primary_metric_key()
        start_epoch = 0
        best_primary = -1.0
        best_epoch = 0
        patience_counter = 0
        wandb_run_id = self.wandb_run.id if self.wandb_run else None
        elapsed_time_s = 0.0
        history: dict[str, list] = self._init_history_schema()
        psutil.cpu_percent(interval=None)  # prime the delta-since-last-call counter

        # Load full training state if resuming
        if resume_from is not None and Path(resume_from).exists():
            state = load_resume_state(
                resume_from, model, optimizer, scheduler, scaler,
                device=str(self.device), reset_scheduler=cfg.reset_scheduler_on_resume,
            )
            start_epoch = state["epoch"] + 1
            best_primary = state["best_val_acc"]
            patience_counter = state["patience_counter"]
            elapsed_time_s = state["elapsed_time_s"]
            for k, v in state["history"].items():
                if k in history:
                    history[k] = v
            wandb_run_id = state["wandb_run_id"]
            # best_epoch isn't in the checkpoint -- recover it from the restored history so
            # the resumed run's summary reports the whole run, not just the segment after
            # the resume.
            if history[primary_key]:
                best_epoch = max(range(len(history[primary_key])), key=history[primary_key].__getitem__)
            else:
                best_epoch = start_epoch - 1
            if cfg.reset_scheduler_on_resume:
                # scheduler was just constructed fresh above (correct T_max for the new
                # cfg.epochs) but never stepped -- fast-forward it to start_epoch instead
                # of loading the checkpoint's stale, wrong-T_max scheduler state.
                for _ in range(start_epoch):
                    scheduler.step()

        best_path = self.save_dir / f"{self.run_name}_best.pth"
        resume_path = self.save_dir / f"{self.run_name}_resume.pth"
        meta_path = self.save_dir / f"{self.run_name}_meta.json"
        train_start = time.monotonic()

        epoch = start_epoch - 1  # ponytail: keeps epoch bound if resume already reached cfg.epochs
        # a run that already early-stopped resumes to a no-op, not one more epoch per requeue/re-run
        early_stopped = bool(cfg.early_stopping_patience) and patience_counter >= cfg.early_stopping_patience
        for epoch in range(start_epoch, start_epoch if early_stopped else cfg.epochs):
            epoch_start = time.monotonic()

            if self.epoch_callback is not None:
                self.epoch_callback(epoch, model)

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            with GpuSampler() as gpu_sampler:
                train_metrics = self._train_one_epoch(model, optimizer, scaler, criterion)
                val_metrics = self._validate(model, criterion)
            gpu_metrics = gpu_sampler.summary()
            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            epoch_time = time.monotonic() - epoch_start
            peak_mem = (
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                if self.device.type == "cuda" else 0.0
            )
            n_batches = len(self.train_loader)
            images_per_sec = (n_batches * self.train_loader.batch_size) / epoch_time if epoch_time > 0 else None
            avg_batch_time_s = epoch_time / n_batches if n_batches else None
            cpu_percent = psutil.cpu_percent(interval=None)
            ram_used_mb = psutil.virtual_memory().used / (1024 ** 2)

            epoch_metrics = {
                **train_metrics, **val_metrics,
                "lr": lr, "epoch_time_s": epoch_time, "peak_gpu_mem_mb": peak_mem,
                "images_per_sec": images_per_sec, "avg_batch_time_s": avg_batch_time_s,
                "cpu_percent": cpu_percent, "ram_used_mb": ram_used_mb,
                **gpu_metrics,
            }
            for key, value in epoch_metrics.items():
                history.setdefault(key, []).append(value)

            if self.wandb_run is not None:
                self.wandb_run.log(epoch_metrics, step=epoch + 1)

            if self.metrics_callback is not None:
                self.metrics_callback({"epoch": epoch + 1, **epoch_metrics})

            current_primary = epoch_metrics[primary_key]
            if current_primary > best_primary:
                best_primary = current_primary
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(best_path, model, optimizer, scheduler, epoch, val_metrics)
                self.logger.info("  ✓ Best %s so far! Saved to %s", primary_key, best_path)
                if self.wandb_run is not None:
                    self.wandb_run.log({f"best_{primary_key}": best_primary})
                    self.wandb_run.save(str(best_path))
            else:
                patience_counter += 1

            # Resume checkpoint every epoch, AFTER the best/patience update above: written before
            # it, a resumed run restarted with a stale best and could overwrite _best.pth with a
            # worse epoch.
            save_checkpoint(
                resume_path, model, optimizer, scheduler, epoch, val_metrics,
                scaler=scaler,
                best_val_acc=best_primary,
                history=history,
                wandb_run_id=wandb_run_id,
                patience_counter=patience_counter,
                elapsed_time_s=elapsed_time_s + (time.monotonic() - train_start),
            )
            # Write metadata sidecar for quick access
            meta_path.write_text(json.dumps({
                "epoch": epoch, f"best_{primary_key}": best_primary, "wandb_run_id": wandb_run_id,
            }))

            self._log_epoch(epoch, epoch_metrics)

            if cfg.early_stopping_patience and patience_counter >= cfg.early_stopping_patience:
                self.logger.info("Early stopping at epoch %d", epoch + 1)
                break

            if self.stop_requested:
                self.logger.info("Stop requested after epoch %d", epoch + 1)
                break

        # Restore the best checkpoint before returning. Without this, self.model keeps the
        # LAST epoch's weights, so a caller evaluating right after fit() (or building a
        # results summary from self.model) measures a different model than the one saved as
        # _best.pth -- the same checkpoint the QAT stage then picks up. See docs/REFERENCE.md's
        # 2026-08-29 Trainer.fit() bug note for the classification-side history of this.
        if best_path.exists():
            best_state = torch.load(best_path, map_location=str(self.device), weights_only=False)
            model.load_state_dict(best_state.get("model_state_dict", best_state))
            self.logger.info("Restored best checkpoint (epoch %d) into the model", best_epoch + 1)

        total_training_time_s = elapsed_time_s + (time.monotonic() - train_start)
        self.epochs_run = epoch + 1 - start_epoch  # this call's epochs: 0 for a resume of a finished run
        return self._shape_result(history, best_epoch, epoch + 1, total_training_time_s, wandb_run_id)


class Trainer(BaseTrainer):
    """
    Single training loop for FP32 and QAT runs.

    For QAT, pass use_amp=False in cfg and supply epoch_callback via
    make_qat_callback(freeze_bn_epoch, disable_observer_epoch).

    Skip/resume logic lives in the notebook loop — instantiate one Trainer
    per model and call fit(resume_from=...) when resuming.
    """

    def _build_criterion(self) -> nn.Module:
        return nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)

    def _init_history_schema(self) -> dict:
        return {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_top5": [],
            "epoch_time_s": [], "peak_gpu_mem_mb": [], "lr": [],
            "images_per_sec": [], "avg_batch_time_s": [], "cpu_percent": [], "ram_used_mb": [],
            "gpu_power_avg_w": [], "gpu_utilization_pct": [], "gpu_temp_avg_c": [],
            "gpu_memory_used_avg_mb": [], "gpu_energy_wh": [],
        }

    def _primary_metric_key(self) -> str:
        return "val_acc"

    def _log_epoch(self, epoch, m) -> None:
        self.logger.info(
            "Epoch %3d/%d | train_loss=%.4f train_acc=%.2f%% | "
            "val_loss=%.4f val_acc=%.2f%% val_top5=%.2f%% | "
            "lr=%.2e peak_mem=%.0fMB time=%.1fs",
            epoch + 1, self.cfg.epochs, m["train_loss"], m["train_acc"],
            m["val_loss"], m["val_acc"], m["val_top5"], m["lr"], m["peak_gpu_mem_mb"], m["epoch_time_s"],
        )

    def _shape_result(self, history, best_epoch, epochs_run, total_training_time_s, wandb_run_id) -> dict:
        # best_val_loss is the loss AT the best-accuracy epoch (not the minimum loss).
        best_val_acc = history["val_acc"][best_epoch] if history["val_acc"] else -1.0
        best_val_top5 = history["val_top5"][best_epoch] if history["val_top5"] else 0.0
        best_val_loss = history["val_loss"][best_epoch] if history["val_loss"] else float("inf")
        final_val_top1 = history["val_acc"][-1] if history["val_acc"] else 0.0
        final_val_top5 = history["val_top5"][-1] if history["val_top5"] else 0.0
        total_time_str = time.strftime("%H:%M:%S", time.gmtime(total_training_time_s))

        self.logger.info(
            "\n================= Run Summary =================\n"
            "Model          : %s\n"
            "Epochs         : %d\n"
            "Best Val Top-1 : %.2f%%\n"
            "Best Val Top-5 : %.2f%%\n"
            "Final Val Top-1: %.2f%%\n"
            "Final Val Top-5: %.2f%%\n"
            "Best Val Loss  : %.4f\n"
            "Total Time     : %s\n"
            "===============================================",
            self.run_name, epochs_run, best_val_acc, best_val_top5,
            final_val_top1, final_val_top5, best_val_loss, total_time_str,
        )

        return {
            "best_val_top1": best_val_acc,
            "best_val_top5": best_val_top5,
            "best_val_loss": best_val_loss,
            "final_val_top1": final_val_top1,
            "final_val_top5": final_val_top5,
            "best_epoch": best_epoch,
            "epochs_used": epochs_run,
            "epochs_budget": self.cfg.epochs,
            "total_training_time_s": total_training_time_s,
            "total_training_time": total_time_str,
            "history": history,
            "wandb_run_id": wandb_run_id,
        }

    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None, topk: tuple = (1, 5),
                 save_logits: Optional[Path] = None) -> dict:
        """Val loop returning {top1, top5, loss, ece} using torchmetrics.

        save_logits, if given, writes {logits (float16), labels} to that .npz path -- so any
        later accuracy metric (per-class, confusion matrix, cross-stage/cross-precision
        agreement) is derivable from disk without rerunning inference.
        """
        from torchmetrics.classification import MulticlassAccuracy
        from torchmetrics import MeanMetric

        loader = loader or self.val_loader
        model = self.model.eval().to(self.device)
        criterion = nn.CrossEntropyLoss()

        # average="micro": the standard top-k (fraction of images right), as _validate logs per epoch. torchmetrics
        # defaults to "macro" (mean of per-class accuracies), which the random 90/10 split's 31-78 images per class
        # pulled up to ~0.2pp off -- every summary top1/top5 until 2026-09-30 is macro
        accs = {
            k: MulticlassAccuracy(num_classes=self.num_classes, top_k=k, average="micro").to(self.device)
            for k in topk
        }
        loss_m = MeanMetric().to(self.device)
        all_logits, all_targets = [], []

        with frozen_observers(model):
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                out = model(data)
                loss_m.update(criterion(out, target))
                for acc in accs.values():
                    acc.update(out, target)
                all_logits.append(out.detach().to("cpu", torch.float16))
                all_targets.append(target.detach().cpu())

        logits = torch.cat(all_logits)
        targets = torch.cat(all_targets)
        if save_logits is not None:
            save_logits = Path(save_logits)
            save_logits.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_logits, logits=logits.numpy(), labels=targets.numpy())

        return {
            "loss": loss_m.compute().item(),
            **{f"top{k}": accs[k].compute().item() * 100 for k in topk},
            "ece": expected_calibration_error(logits.float(), targets),
        }

    @torch.no_grad()
    def benchmark(self, loader: Optional[DataLoader] = None, warmup: int = 10,
                  device: Optional[torch.device] = None, min_run_time_s: float = 2.0) -> dict:
        """Forward-pass latency on one batch of `loader` (val_loader by default) already on the device; data loading is
        not timed. `warmup` untimed passes, then torch.utils.benchmark's blocked_autorange (CUDA-synchronized), whose
        median per block is reported -- with its IQR -- at a fixed, recorded thread count. The batch size is the
        loader's: the val batch (data.batch_size) for throughput (MLPerf Inference's offline scenario), 1 (the bs1 loader) for single-stream latency
        (Reddi et al., "MLPerf Inference Benchmark", ISCA 2020, which reports single-stream latency as a percentile).

        device, if given, overrides self.device for this call only (e.g. an FP32-on-CPU number
        alongside the normal FP32-on-GPU one) -- the model is moved back to self.device before
        returning.
        """
        from torch.utils import benchmark as tb

        run_device = torch.device(device) if device is not None else self.device
        model = self.model.eval().to(run_device)
        x = next(iter(loader or self.val_loader))[0].to(run_device)
        for _ in range(warmup):
            model(x)
        m = tb.Timer("model(x)", globals={"model": model, "x": x},
                     num_threads=torch.get_num_threads()).blocked_autorange(min_run_time=min_run_time_s)

        if device is not None:
            model.to(self.device)

        n = x.size(0)
        return {
            "latency_ms_per_image": m.median / n * 1000, "latency_iqr_ms_per_image": m.iqr / n * 1000,
            "throughput_img_per_s": n / m.median, "batch_size": n,
            "device": str(run_device), "num_threads": torch.get_num_threads(),
        }

    def _train_one_epoch(self, model, optimizer, scaler, criterion) -> dict:
        model.train()
        cfg = self.cfg
        total_loss = correct = total = 0
        total_norm = 0.0

        for data, target in (bar := tqdm(self.train_loader, desc="Training")):
            data, target = data.to(self.device), target.to(self.device)
            optimizer.zero_grad()

            if cfg.use_amp and scaler:
                with torch.amp.autocast("cuda"):
                    out = model(data)
                    loss = criterion(out, target)
                scaler.scale(loss).backward()
                if cfg.grad_clip_norm:
                    scaler.unscale_(optimizer)
                    total_norm += nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm).item()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(data)
                loss = criterion(out, target)
                loss.backward()
                if cfg.grad_clip_norm:
                    total_norm += nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm).item()
                optimizer.step()

            total_loss += loss.item() * target.size(0)
            correct += out.argmax(1).eq(target).sum().item()
            total += target.size(0)
            bar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{100*correct/total:.2f}%")

        result = {"train_loss": total_loss / total, "train_acc": 100 * correct / total}
        if cfg.grad_clip_norm:
            result["grad_norm"] = total_norm / len(self.train_loader)
        return result

    @torch.no_grad()
    def _validate(self, model, criterion) -> dict:
        with frozen_observers(model):
            return self._validate_loop(model, criterion)

    def _validate_loop(self, model, criterion) -> dict:
        model.eval()
        total_loss = correct1 = correct5 = total = 0

        for data, target in (bar := tqdm(self.val_loader, desc="Validation")):
            data, target = data.to(self.device), target.to(self.device)
            out = model(data)
            total_loss += criterion(out, target).item() * target.size(0)
            correct1 += out.argmax(1).eq(target).sum().item()
            correct5 += out.topk(5, dim=1).indices.eq(target.unsqueeze(1)).any(dim=1).sum().item()
            total += target.size(0)
            bar.set_postfix(loss=f"{total_loss/total:.4f}", top1=f"{100*correct1/total:.2f}%", top5=f"{100*correct5/total:.2f}%")

        return {"val_loss": total_loss / total, "val_acc": 100 * correct1 / total, "val_top5": 100 * correct5 / total}

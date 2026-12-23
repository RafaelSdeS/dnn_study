"""Train the models of one experiment: FP32 -> QAT -> INT8 (or qat_wino), one summary JSON per model. Resubmitting a finished run
only re-evaluates it; a run directory with another protocol is refused. docs/REPRODUCE.md has the retraining recipe.

Usage:
    python -m scripts.train --experiment default --runtime local [--model NAME] [--dry-run]
    python -m scripts.train --experiment default --smoke        # 1 epoch per stage, output discarded"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import signal
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.ao.quantization as tq
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

import ml.model_registrations  # noqa: F401 — populates MODEL_REGISTRY
from configs.loader import load_config
from ml import (
    MODEL_REGISTRY,
    QUANT_ENGINE,
    QUANT_PROTOCOL,
    DataConfig,
    TrainerConfig,
    QATConfig,
    QATWinoConfig,
    Trainer,
    auto_resume_path,
    build_qat,
    build_runtime_paths,
    capture_provenance,
    dataset_fingerprint,
    compress_checkpoint,
    compute_flops,
    convert_to_int8,
    create_imagenet_loaders,
    create_results_summary,
    create_test_loader,
    disk_mb,
    gzip_mb,
    ensure_dataset_path,
    expand_path,
    int8_kernel_error_steps,
    layer_stats,
    load_profile,
    make_model_runs,
    make_qat_callback,
    make_run_summary,
    load_best_model,
    load_int8_model,
    prediction_agreement,
    save_resolved_config,
    set_global_seed,
)
from ml.distillation_trainer import DistillationTrainer
from ml.runtime import experiment_dir
from ml.winograd_bridge import bridge_provenance, dump_wino_calibration, load_qat_wino_model

DEFAULT_BENCHMARK_BS1_IMAGES = 1000
# QAT's premise (Jacob et al. 2018): the integer model computes what the fake-quant one simulated. On the test set, exact
# int32 kernels reproduced QAT's top-1 prediction on 97.5% of images, onednn's saturating ones on 64% (2026-10-06,
# docs/logs/PHASE11_LOG.md "Machine independence"). A run below this fails its job, its summary kept for diagnosis.
# ponytail: a sanity guard on the code, not a reported metric -- an empirical cut between those two; tighten it if a
# broken INT8 ever lands above
MIN_QAT_INT8_AGREEMENT = 0.90


def _bs1_loader(dataset, n: int = DEFAULT_BENCHMARK_BS1_IMAGES) -> DataLoader:
    """A batch-size-1 loader over the first min(n, len(dataset)) val images -- real per-image
    latency, not a batch-64 number divided by 64."""
    return DataLoader(Subset(dataset, range(min(n, len(dataset)))), batch_size=1, shuffle=False)


def _resolve_model_names(model_names: list[str] | str | None) -> list[str]:
    if not model_names or model_names == "all":
        return list(MODEL_REGISTRY.keys())
    if isinstance(model_names, str):  # `models: alexnet_fire` in YAML, not a one-item list
        model_names = [model_names]
    # Fail loudly: a typo in an experiment's models: list used to silently drop that
    # model, which on PCAD only shows up hours later as a missing summary.
    unknown = [name for name in model_names if name not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}; registered: {sorted(MODEL_REGISTRY)}")
    return list(model_names)


def _append_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    try:
        import pandas as pd
    except Exception:
        output_path.write_text(json.dumps(rows, indent=2, default=str))
        return
    df = pd.DataFrame(rows)
    if output_path.exists():  # one sweep job per model: keep the others' rows, replace only this run's (a resubmit)
        old = pd.read_csv(output_path)
        df = pd.concat([old[~old.model_name.isin(df.model_name)], df], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # ponytail: the rename keeps a half-written file from ever being read; two jobs finishing in the same instant can
    # still drop one's row (read-modify-write) -- scripts/aggregate_results.py rebuilds it from the summary JSONs
    tmp = output_path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, output_path)


def _maybe_init_wandb(enabled: bool, run_name: str, config: dict[str, Any], mode: str = "offline", group: str | None = None, resume_id: str | None = None):
    if not enabled:
        return None
    try:
        import wandb
    except Exception:
        return None

    return wandb.init(
        project=config.get("wandb_project", "alexnet_kernel_research"),
        name=run_name,
        group=group,
        mode=mode,
        id=resume_id,
        resume="allow" if resume_id else None,
        config=config,
    )


def _build_data_config(base_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> DataConfig:
    data_cfg = DataConfig(**base_cfg)
    overrides = experiment_cfg.get("data", {}) or {}
    for key, value in overrides.items():
        setattr(data_cfg, key, value)
    return data_cfg


def _build_trainer_config(base_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> TrainerConfig:
    trainer_cfg = TrainerConfig(**base_cfg)
    overrides = experiment_cfg.get("training", {}) or {}
    return replace(trainer_cfg, **overrides)


def _build_qat_config(base_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> QATConfig:
    qat_cfg = QATConfig(**base_cfg)
    overrides = experiment_cfg.get("qat", {}) or {}
    return replace(qat_cfg, **overrides)


def _build_qat_wino_config(base_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> QATWinoConfig:
    # QATWinoConfig (nao QATConfig): carrega tambem variant/pack/u_w/v_w/k_dsp,
    # que dizem CONTRA QUAL acelerador se treina. Sem isso `replace(cfg,
    # variant=...)` levantaria TypeError e a variante nunca sairia do default.
    qat_wino_cfg = QATWinoConfig(**base_cfg)
    overrides = experiment_cfg.get("qat_wino", {}) or {}
    return replace(qat_wino_cfg, **overrides)


def _apply_smoke_override(experiment_cfg: dict[str, Any]) -> dict[str, Any]:
    """Cap fp32/QAT/qat_wino epochs to 1 so a full pipeline run (data/model/checkpoint/
    QAT-convert) finishes in minutes locally, to catch bugs before a PCAD submission."""
    experiment_cfg["training"] = {**experiment_cfg.get("training", {}), "epochs": 1, "warmup_epochs": 0}
    experiment_cfg["qat"] = {**experiment_cfg.get("qat", {}), "epochs": 1}
    experiment_cfg["qat_wino"] = {**experiment_cfg.get("qat_wino", {}), "epochs": 1}
    return experiment_cfg


def _recover_fit_from_prior_summary(prior: dict[str, Any], field_map: dict[str, str]) -> dict[str, Any]:
    """Reconstruct a fit()-shaped dict from a previously-written {model}_summary.json, for a
    stage this run is skipping because its checkpoint already exists -- otherwise fit_results
    stays {} and this run's summary silently loses that stage's epoch/best-val provenance even
    though it's sitting right there in the file this run is about to overwrite."""
    return {target: prior.get(source) for target, source in field_map.items()}


# left side: fit()-shaped keys make_run_summary reads off fit_results (ml/reporting.py:400-408).
# right side: the matching field already in a written summary.json.
_FP32_FIT_FIELDS = {
    "best_epoch": "epochs", "epochs_used": "epochs_used", "epochs_budget": "epochs_budget",
    "best_val_top1": "best_val_top1", "best_val_top5": "best_val_top5",
    "final_val_top1": "final_val_top1", "final_val_top5": "final_val_top5",
    "best_val_loss": "best_val_loss",
}
# right side: the qat_* fields written into the `extra` dict below (scripts/train.py:~484-491).
_QAT_FIT_FIELDS = {
    "best_epoch": "qat_best_epoch", "epochs_used": "qat_epochs_used",
    "epochs_budget": "qat_epochs_budget", "best_val_top1": "qat_best_val_top1",
    "best_val_top5": "qat_best_val_top5", "total_training_time_s": "qat_total_training_time_s",
}
# Summary fields make_run_summary derives from the FP32 fit's history/timer (ml/reporting.py). A rerun that trains no new
# FP32 epoch (scripts/pcad/rerun_qat_fused.sh) keeps the original run's values: the skip path has no history to derive
# them from (vgg16's came back None), and the no-op resume adds its own reload time to total_training_time_s.
_FP32_TRAINING_FIELDS = (
    "final_train_loss", "avg_epoch_time_s", "total_training_time_s", "peak_gpu_mem_mb", "avg_images_per_sec",
    "avg_batch_time_s", "avg_cpu_percent", "avg_ram_used_mb", "avg_gpu_power_w", "avg_gpu_utilization_pct",
    "avg_gpu_temp_c", "total_gpu_energy_wh",
)
# Same for QAT: a rerun whose QAT trains no new epoch (its resume is a no-op, or its best checkpoint is reused) keeps the
# original time and energy -- the no-op resume would add its own reload time, the reuse has no history for the energy.
_QAT_TRAINING_FIELDS = ("qat_total_training_time_s", "qat_total_gpu_energy_wh")
# A run without the fp32 stage (e.g. qat_wino on a reused FP32 checkpoint) rewrites
# {model}_summary.json; without this its fp32_* fields would be overwritten with None.
_FP32_EVAL_FIELDS = {"top1": "fp32_top1", "top5": "fp32_top5", "loss": "fp32_loss", "ece": "fp32_ece"}


def _stop_requested(trainer: Trainer, stage: str, model_name: str, writer, wandb_run) -> bool:
    """True if a stop signal cut this stage's fit() short -- SIGUSR1 is Slurm's pre-timeout
    warning (train.sbatch), SIGTERM/SIGINT the rest. Going on to the next stage would build
    it on the truncated model and keep the process alive past the wall clock, so
    train.sbatch's requeue would never run. The caller ends the whole run instead (models
    already finished keep their summaries); the requeued job resumes this stage from its
    _resume.pth."""
    if not trainer.stop_requested:
        return False
    logging.getLogger(f"pcad_runner.{model_name}").warning(
        "Stop requested during %s of %s -- exiting before later stages and the summary.", stage, model_name)
    if writer is not None:
        writer.close()
    if wandb_run is not None:
        wandb_run.finish()
    return True


PROTOCOL_KEYS = ("data", "training", "qat")  # what every stage a run dir resumes or skips was trained with
MACHINE_KEYS = {"dataset_path"}  # the same dataset sits at a different path on each machine


def _protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = json.loads(json.dumps(cfg, default=str))  # the on-disk form (tuples -> lists), so the two compare as equals
    # a None field reads as absent: a config field added later (DataConfig.upscale_to, 2026-10-17) at its None default
    # leaves every run saved before it the same protocol; any real value still differs
    return {"seed": cfg.get("experiment", {}).get("seed"),
            **{k: {f: v for f, v in cfg.get(k, {}).items() if f not in MACHINE_KEYS and v is not None}
               for k in PROTOCOL_KEYS}}


def refuse_foreign_run_dir(run_root: Path, resolved_config: dict[str, Any]) -> None:
    """Stop if run_root already holds a run trained under another protocol. Its checkpoints are found by name, so
    without this a restored archive, an rsync to the wrong path or a reused experiment name would be resumed or skipped
    silently and mixed into this run. A Slurm requeue of the same run passes (same protocol), and so does a new QAT
    protocol on the same FP32 once the old QAT artifacts were archived (no qat_* checkpoint left): QAT is then redone
    from the FP32 checkpoint, which that protocol change does not touch."""
    prior = run_root / "resolved_config.json"
    if not prior.exists():
        return
    old, new = _protocol(json.loads(prior.read_text())), _protocol(resolved_config)
    if not any((run_root / "checkpoints").glob("qat_*")):
        old.pop("qat"), new.pop("qat")
    if old != new:
        diff = {f"{k}.{f}": (old.get(k, {}).get(f), new.get(k, {}).get(f)) for k in PROTOCOL_KEYS
                for f in set(old.get(k, {})) | set(new.get(k, {})) if old.get(k, {}).get(f) != new.get(k, {}).get(f)}
        if old["seed"] != new["seed"]:
            diff["seed"] = (old["seed"], new["seed"])
        raise SystemExit(f"{run_root} holds a run of another protocol (old, new): {diff} -- move it to an "
                         f"outputs/<runtime>/archive_*/ dir or use another experiment name")


def run_experiment(experiment_cfg: dict[str, Any], runtime_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    runtime_root = expand_path(runtime_cfg.get("root"), default="outputs/local") or Path("outputs/local")
    runtime_paths = build_runtime_paths(runtime_root)

    data_cfg = _build_data_config(load_config("data.yaml"), experiment_cfg)
    trainer_cfg = _build_trainer_config(load_config("training.yaml"), experiment_cfg)
    qat_cfg = _build_qat_config(load_config("qat.yaml"), experiment_cfg)
    qat_wino_cfg = _build_qat_wino_config(load_config("qat_wino.yaml"), experiment_cfg)
    uniform_hparams = bool(experiment_cfg.get("uniform_hparams", False))
    experiment_name = experiment_cfg.get("name") or "experiment"
    stage_list = experiment_cfg.get("stages", ["fp32", "qat", "int8"])
    selected_models = _resolve_model_names(experiment_cfg.get("models"))  # before the dataset: fail fast

    seed = int(experiment_cfg.get("seed", data_cfg.seed))
    data_cfg.seed = seed
    set_global_seed(seed)
    # FP32 means FP32 on every GPU: cuDNN runs FP32 convs as TF32 (10-bit mantissa) by default on Ampere and later (tupi's
    # 4090, the laptop's 4060), never on Pascal (beagle's 1080 Ti) -- PyTorch, "CUDA semantics: TensorFloat-32 (TF32) on
    # Ampere (and later) devices". So evaluation and QAT (no AMP) would depend on the GPU a job lands on; AMP's FP16
    # training is unaffected. Here, not in set_global_seed: Phase 6 profiling measures TF32 on purpose.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    dataset_path = ensure_dataset_path(runtime_cfg)
    data_cfg.dataset_path = str(dataset_path)

    train_ds, val_ds, train_loader, val_loader = create_imagenet_loaders(data_cfg, persistent_workers=runtime_cfg.get("persistent_workers", False))
    test_loader = create_test_loader(data_cfg, train_ds)
    bs1_loader = _bs1_loader(val_ds)

    results_rows: list[dict[str, Any]] = []
    device = torch.device(runtime_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    provenance = {**capture_provenance(), "dataset": dataset_fingerprint(dataset_path)}
    # *_fpga models and the qat_wino stage run Winograd-FPGA code (ml/winograd_bridge.py),
    # so this repo's git hash alone doesn't pin what trained them.
    if "qat_wino" in stage_list or any(name.endswith("_fpga") for name in selected_models):
        provenance["winograd_fpga"] = bridge_provenance()

    for model_name in selected_models:
        spec = MODEL_REGISTRY[model_name]
        model_run_name = f"{experiment_name}_{model_name}"
        run_root, checkpoints_dir, logs_dir, tb_dir, results_dir = make_model_runs(runtime_paths.root, experiment_name, model_name)
        prior_summary_path = results_dir / f"{model_name}_summary.json"
        prior_summary = json.loads(prior_summary_path.read_text()) if prior_summary_path.exists() else {}

        # uniform_hparams (Fase 2 do plano): o registry tem lr/weight_decay
        # por-modelo (register_model(lr=...), tunado para o melhor resultado de
        # cada rede) -- o protocolo de budget unico exige o MESMO valor para
        # todas, senao "mesmo lr entre redes" seria furado em silencio aqui.
        model_cfg = trainer_cfg if uniform_hparams else replace(
            trainer_cfg,
            lr=spec.get("lr", trainer_cfg.lr),
            weight_decay=spec.get("weight_decay", trainer_cfg.weight_decay),
        )
        resolved_config = {
            "experiment": experiment_cfg,
            "runtime": runtime_cfg,
            "data": asdict(data_cfg),
            "training": asdict(model_cfg),
            "qat": asdict(qat_cfg),
            "qat_wino": asdict(qat_wino_cfg),
            "selected_model": model_name,
            "stage_list": stage_list,
            "provenance": provenance,
        }
        refuse_foreign_run_dir(run_root, resolved_config)
        # every earlier job on this run dir (the training, its Slurm requeues, re-evaluations): rewriting the config
        # must not erase which commit/host/job trained the checkpoints a rerun reuses
        prior_config_path = run_root / "resolved_config.json"
        prior_config = json.loads(prior_config_path.read_text()) if prior_config_path.exists() else {}
        resolved_config["provenance_history"] = prior_config.get("provenance_history", []) + (
            [prior_config["provenance"]] if "provenance" in prior_config else [])
        save_resolved_config(run_root, resolved_config)

        log_file = logs_dir / f"{model_name}.log"
        writer = SummaryWriter(log_dir=str(tb_dir / model_name)) if runtime_cfg.get("tensorboard", True) else None
        epoch_metrics: list[dict[str, Any]] = []

        def metrics_callback(metrics: dict[str, Any]) -> None:
            epoch_metrics.append(metrics)
            epoch = metrics.get("epoch")
            for key, value in metrics.items():
                if key == "epoch" or value is None or writer is None:
                    continue
                if isinstance(value, (int, float)):
                    writer.add_scalar(key, value, epoch)

        logger = logging.getLogger(f"pcad_runner.{model_name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(stream)

        trainer = None

        def _request_stop(_signum, _frame):
            # 1st signal: stop after this epoch (resume checkpoint stays valid). A 2nd one, or one
            # before any trainer exists, aborts now -- like a plain Ctrl+C.
            if trainer is None or trainer.stop_requested:
                raise KeyboardInterrupt
            trainer.request_stop()

        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGUSR1, _request_stop)  # Slurm pre-timeout warning (see train.sbatch)

        fp32_fit = {}
        fp32_eval = {}
        new_epochs = {"fp32": 0, "qat": 0}  # epochs this job trained; 0 = the record of an earlier job is kept
        if "fp32" not in stage_list and prior_summary:
            fp32_eval = _recover_fit_from_prior_summary(prior_summary, _FP32_EVAL_FIELDS)
        qat_fit = {}
        qat_eval = None
        int8_eval = None
        int8_kernel_err = None
        int8_benchmark = None
        int8_bs1_benchmark = None
        fp32_benchmark = {"latency_ms_per_image": None, "throughput_img_per_s": None}
        fp32_bs1_benchmark = {"latency_ms_per_image": None, "throughput_img_per_s": None}
        fp32_cpu_benchmark = None
        fp32_cpu_bs1_benchmark = None
        best_model_path = checkpoints_dir / f"{model_name}_best.pth"
        int8_path = checkpoints_dir / f"qat_{model_name}.pth"
        wandb_run = _maybe_init_wandb(
            runtime_cfg.get("wandb", False),
            model_run_name,
            resolved_config,
            mode=runtime_cfg.get("wandb_mode", "offline"),
            group=experiment_name,
        )

        test_evals: dict[str, dict[str, Any]] = {}

        def _test_eval(t: Trainer, stage: str) -> None:
            """The same metrics on the held-out test set (ml.data.create_test_loader), logits kept for later stats."""
            test_evals[stage] = t.evaluate(loader=test_loader, topk=(1, 5),
                                           save_logits=results_dir / f"{model_name}_{stage}_test_logits.npz")

        def _fp32_extra(trainer: Trainer):
            """eval (+ saved logits/ECE) and the three extra benchmark points (bs64-GPU already
            covered by the caller; bs1, and both again on CPU when training ran on GPU) -- so a
            later CPU-vs-GPU or bs1-vs-bs64 comparison never needs to rerun inference."""
            eval_result = trainer.evaluate(topk=(1, 5), save_logits=results_dir / f"{model_name}_fp32_val_logits.npz")
            _test_eval(trainer, "fp32")
            bench = trainer.benchmark()
            bench_bs1 = trainer.benchmark(loader=bs1_loader)
            bench_cpu = bench_cpu_bs1 = None
            if device.type == "cuda":
                bench_cpu = trainer.benchmark(device="cpu")
                bench_cpu_bs1 = trainer.benchmark(loader=bs1_loader, device="cpu")
            return eval_result, bench, bench_bs1, bench_cpu, bench_cpu_bs1

        if "fp32" in stage_list:
            resume_from = auto_resume_path(checkpoints_dir, model_name)
            if best_model_path.exists() and resume_from is None:
                logger.info("Skipping FP32 stage for %s; best checkpoint exists.", model_name)
                fp32_fit = _recover_fit_from_prior_summary(prior_summary, _FP32_FIT_FIELDS) if prior_summary else {}
                cached_model = load_best_model(model_name, spec["ctor"], checkpoints_dir, device)
                trainer = Trainer(
                    cached_model,
                    train_loader,
                    val_loader,
                    model_cfg,
                    device,
                    checkpoints_dir,
                    model_name,
                    num_classes=data_cfg.num_classes,
                    wandb_run=wandb_run,
                    metrics_callback=metrics_callback,
                    log_file=log_file,
                )
                fp32_eval, fp32_benchmark, fp32_bs1_benchmark, fp32_cpu_benchmark, fp32_cpu_bs1_benchmark = _fp32_extra(trainer)
            else:
                trainer_cls, distill_kw = Trainer, {}
                if model_cfg.distill_teacher:  # Phase 15: the FP32 stage learns from a trained teacher's logits
                    t_exp, t_name = model_cfg.distill_teacher.split("/")
                    t_root = expand_path(runtime_cfg.get("teacher_root") or runtime_cfg.get("root"), default="outputs/local")
                    t_dir = experiment_dir(t_root, t_exp) / t_name / "checkpoints"
                    logger.info("Distilling %s from %s (alpha=%s, temperature=%s)", model_name, t_dir,
                                model_cfg.distill_alpha, model_cfg.distill_temperature)
                    trainer_cls = DistillationTrainer
                    distill_kw = dict(teacher=load_best_model(t_name, MODEL_REGISTRY[t_name]["ctor"], t_dir, device),
                                      alpha=model_cfg.distill_alpha, temperature=model_cfg.distill_temperature)
                trainer = trainer_cls(
                    spec["ctor"]().to(device),
                    train_loader,
                    val_loader,
                    model_cfg,
                    device,
                    checkpoints_dir,
                    model_name,
                    num_classes=data_cfg.num_classes,
                    wandb_run=wandb_run,
                    metrics_callback=metrics_callback,
                    log_file=log_file,
                    **distill_kw,
                )
                fp32_fit = trainer.fit(resume_from=resume_from)
                new_epochs["fp32"] = trainer.epochs_run
                if _stop_requested(trainer, "fp32", model_name, writer, wandb_run):
                    break
                fp32_eval, fp32_benchmark, fp32_bs1_benchmark, fp32_cpu_benchmark, fp32_cpu_bs1_benchmark = _fp32_extra(trainer)

        qat_model = None
        if "qat" in stage_list:
            qat_model = build_qat(model_name, save_dir=checkpoints_dir, device=device,
                                  act_clip_percentile=qat_cfg.act_clip_percentile)
            qat_cfg_run = replace(model_cfg, epochs=qat_cfg.epochs, lr=qat_cfg.lr, eta_min=qat_cfg.eta_min,
                                  weight_decay=qat_cfg.weight_decay, use_amp=False)
            resume_from = auto_resume_path(checkpoints_dir, f"qat_{model_name}")
            qat_best_path = checkpoints_dir / f"qat_{model_name}_best.pth"
            if qat_best_path.exists() and resume_from is None:
                logger.info("Skipping QAT stage for %s; best checkpoint exists.", model_name)
                qat_fit = _recover_fit_from_prior_summary(prior_summary, _QAT_FIT_FIELDS) if prior_summary else {}
                # build_qat() started from the FP32 weights; without this the int8 stage would
                # convert an untrained, uncalibrated QAT model
                qat_best = torch.load(qat_best_path, map_location=str(device), weights_only=False)
                qat_model.load_state_dict(qat_best.get("model_state_dict", qat_best))
            else:
                trainer = Trainer(
                    qat_model,
                    train_loader,
                    val_loader,
                    qat_cfg_run,
                    device,
                    checkpoints_dir,
                    f"qat_{model_name}",
                    num_classes=data_cfg.num_classes,
                    wandb_run=wandb_run,
                    epoch_callback=make_qat_callback(qat_cfg.freeze_bn_epoch, qat_cfg.disable_observer_epoch),
                    metrics_callback=metrics_callback,
                    log_file=logs_dir / f"qat_{model_name}.log",
                )
                qat_fit = trainer.fit(resume_from=resume_from)
                new_epochs["qat"] = trainer.epochs_run
                if _stop_requested(trainer, "qat", model_name, writer, wandb_run):
                    break
                trainer.logger.info("QAT training complete for %s", model_name)

            # Fake-quant accuracy, on a DEEPCOPY with observers/BN stats forced off: the live
            # qat_model may have observers still enabled (load_state_dict doesn't restore that
            # plain module attribute, see make_qat_callback), and evaluating it directly would
            # recalibrate them from val data and change what int8-convert produces below.
            qat_eval_model = copy.deepcopy(qat_model)
            qat_eval_model.apply(tq.disable_observer)
            qat_eval_model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
            qat_eval_trainer = Trainer(
                qat_eval_model, train_loader, val_loader, replace(model_cfg, use_amp=False),
                device, checkpoints_dir, f"qat_{model_name}", num_classes=data_cfg.num_classes,
            )
            qat_eval = qat_eval_trainer.evaluate(
                topk=(1, 5), save_logits=results_dir / f"{model_name}_qat_val_logits.npz")
            _test_eval(qat_eval_trainer, "qat")

        if "qat_wino" in stage_list:
            # Fase 2 do plano de avaliacao Winograd (accelerator-numeric QAT,
            # not fbgemm's per-channel one): fine-tune with the FPGA's own
            # per-tensor pow2 requant + F(4,3) transform in the forward, via
            # Winograd-FPGA/scripts/avaliacao_redes/qat_wino.py, the sibling
            # repo (via ml/winograd_bridge.py). No int8-convert step here -- unlike
            # the fbgemm path, WinoQuantConv2d.forward() already simulates the
            # quantized pipeline in eval mode, so evaluating this checkpoint directly
            # *is* the accelerator-numeric accuracy (top1_int8_accel proxy).
            qat_wino_model = load_qat_wino_model(model_name, spec, checkpoints_dir, device,
                                                 qat_wino_cfg)
            # eta_min as in the QAT stage: Phase 14 runs qat_wino on the QAT recipe (cosine to 1/100 of its lr, Wu et al.
            # 2020 App. A.2); until 2026-11-05 it was dropped here and the cosine went to the FP32 floor (0)
            qat_wino_cfg_run = replace(
                model_cfg, epochs=qat_wino_cfg.epochs, lr=qat_wino_cfg.lr, eta_min=qat_wino_cfg.eta_min,
                weight_decay=qat_wino_cfg.weight_decay, use_amp=False,
            )
            wino_best_path = checkpoints_dir / f"qat_wino_{model_name}_best.pth"
            resume_from = auto_resume_path(checkpoints_dir, f"qat_wino_{model_name}")
            qat_wino_fit: dict[str, Any] = {}
            trainer = Trainer(
                qat_wino_model,
                train_loader,
                val_loader,
                qat_wino_cfg_run,
                device,
                checkpoints_dir,
                f"qat_wino_{model_name}",
                num_classes=data_cfg.num_classes,
                wandb_run=wandb_run,
                metrics_callback=metrics_callback,
                log_file=logs_dir / f"qat_wino_{model_name}.log",
            )
            if wino_best_path.exists() and resume_from is None:
                logger.info("Skipping qat_wino fit for %s; best checkpoint exists.", model_name)
                wino_ckpt = torch.load(wino_best_path, map_location=str(device), weights_only=False)
                qat_wino_model.load_state_dict(wino_ckpt.get("model_state_dict", wino_ckpt))
            else:
                qat_wino_fit = trainer.fit(resume_from=resume_from)
                if _stop_requested(trainer, "qat_wino", model_name, writer, wandb_run):
                    break
                trainer.logger.info("qat_wino training complete for %s", model_name)
            qat_wino_logits_path = results_dir / f"{model_name}_qat_wino_val_logits.npz"
            qat_wino_eval = trainer.evaluate(topk=(1, 5), save_logits=qat_wino_logits_path)
            _test_eval(trainer, "qat_wino")  # the held-out test set, like every other stage (2026-11-05)
            wino_summary = {
                "name": model_name,
                "stage": "qat_wino",
                "fit": qat_wino_fit,
                "eval": qat_wino_eval,
                "test_eval": test_evals["qat_wino"],
                "calibration": dump_wino_calibration(qat_wino_model),
                "checkpoint": str(wino_best_path),
                "agreement_fp32_qat_wino": prediction_agreement(
                    results_dir / f"{model_name}_fp32_val_logits.npz", qat_wino_logits_path),
                "agreement_fp32_qat_wino_test": prediction_agreement(
                    results_dir / f"{model_name}_fp32_test_logits.npz",
                    results_dir / f"{model_name}_qat_wino_test_logits.npz"),
            }
            create_results_summary(wino_summary, resolved_config, results_dir / f"{model_name}_qat_wino_summary.json")

        if "int8" in stage_list:
            for split in ("val", "test"):  # this summary must never read an earlier INT8 evaluation's logits
                (results_dir / f"{model_name}_int8_{split}_logits.npz").unlink(missing_ok=True)
            if qat_model is not None:
                # a pickled quantized module can't be loaded back; the state_dict loads on any engine. Observers off, as
                # in the QAT evaluation above: convert() runs each weight through its fake-quant, and an observer still
                # on (the protocol keeps them on through QAT) would move the INT8 grid off the evaluated one
                qat_model.apply(tq.disable_observer)
                torch.save(convert_to_int8(qat_model, engine=QUANT_ENGINE).state_dict(), int8_path)

            if int8_path.exists():
                # the INT8 number must be Jacob et al.'s int32 arithmetic on whatever CPU this job landed on; a CPU whose
                # kernels are not exact stops here (FP32/QAT checkpoints are saved: resubmit elsewhere to evaluate)
                int8_kernel_err = int8_kernel_error_steps()
                if int8_kernel_err > 1:
                    raise SystemExit(f"INT8 kernels off by {int8_kernel_err} steps on this CPU "
                                     f"({capture_provenance().get('cpu_model')}): INT8 accuracy would be wrong")
                int8_trainer = Trainer(
                    load_int8_model(model_name, checkpoints_dir),  # the saved artifact on exact int32 kernels
                    train_loader,
                    val_loader,
                    replace(model_cfg, use_amp=False),
                    torch.device("cpu"),
                    checkpoints_dir,
                    f"qat_{model_name}",
                    num_classes=data_cfg.num_classes,
                    wandb_run=wandb_run,
                    log_file=logs_dir / f"qat_{model_name}_int8.log",
                )
                int8_eval = int8_trainer.evaluate(
                    topk=(1, 5), save_logits=results_dir / f"{model_name}_int8_val_logits.npz")
                _test_eval(int8_trainer, "int8")
                int8_trainer.model = load_int8_model(model_name, checkpoints_dir, engine=QUANT_ENGINE)  # latency only
                int8_benchmark = int8_trainer.benchmark()
                int8_bs1_benchmark = int8_trainer.benchmark(loader=bs1_loader)

        fp32_model = load_best_model(model_name, spec["ctor"], checkpoints_dir, device) if best_model_path.exists() else spec["ctor"]().to(device)
        side = data_cfg.upscale_to or data_cfg.img_size
        flops_results = compute_flops(fp32_model, input_size=(1, 3, side, side))
        fp32_size_mb = disk_mb(best_model_path)
        int8_size_mb = disk_mb(int8_path) if int8_path.exists() else None
        compress_checkpoint(best_model_path)
        if int8_path.exists():
            compress_checkpoint(int8_path)
        fp32_gzip_mb = gzip_mb(best_model_path)
        int8_gzip_mb = gzip_mb(int8_path) if int8_path.exists() else None

        layer_stats_path = results_dir / f"{model_name}_layer_stats.json"
        if best_model_path.exists():
            layer_stats_result = layer_stats(fp32_model, val_loader, device)
            layer_stats_path.write_text(json.dumps(layer_stats_result, indent=2, default=str))
        else:
            layer_stats_path = None

        fp32_logits_path = results_dir / f"{model_name}_fp32_val_logits.npz"
        # equal epoch counts alone are not enough: a QAT redone on archived artifacts trains its 50 epochs anew, and until
        # 2026-10-07 it inherited the old QAT's time and energy
        no_new_fp32_epoch = (bool(prior_summary) and not new_epochs["fp32"]
                             and fp32_fit.get("epochs_used") == prior_summary.get("epochs_used"))
        no_new_qat_epoch = (bool(prior_summary) and not new_epochs["qat"]
                            and qat_fit.get("epochs_used") == prior_summary.get("qat_epochs_used"))
        extra = {
            **({k: prior_summary.get(k) for k in _FP32_TRAINING_FIELDS} if no_new_fp32_epoch else {}),
            "fp32_ece": fp32_eval.get("ece") if fp32_eval else None,
            "fp32_bs1_latency_ms_per_image": fp32_bs1_benchmark.get("latency_ms_per_image"),
            "fp32_bs1_throughput_img_per_s": fp32_bs1_benchmark.get("throughput_img_per_s"),
            "fp32_cpu_latency_ms_per_image": fp32_cpu_benchmark.get("latency_ms_per_image") if fp32_cpu_benchmark else None,
            "fp32_cpu_throughput_img_per_s": fp32_cpu_benchmark.get("throughput_img_per_s") if fp32_cpu_benchmark else None,
            "fp32_cpu_bs1_latency_ms_per_image": fp32_cpu_bs1_benchmark.get("latency_ms_per_image") if fp32_cpu_bs1_benchmark else None,
            "int8_ece": int8_eval.get("ece") if int8_eval else None,
            "int8_bs1_latency_ms_per_image": int8_bs1_benchmark.get("latency_ms_per_image") if int8_bs1_benchmark else None,
            "int8_bs1_throughput_img_per_s": int8_bs1_benchmark.get("throughput_img_per_s") if int8_bs1_benchmark else None,
            # what Trainer.benchmark measured the latencies with (OMP_NUM_THREADS = the job's cpus_per_task) and how much
            # they spread -- without them a latency can't be compared across jobs
            "benchmark_num_threads": torch.get_num_threads(),
            "int8_kernel_max_err_steps": int8_kernel_err,  # vs exact int32 on this CPU, <= 1 (ml.quantization)
            **{f"{name}_latency_iqr_ms_per_image": b.get("latency_iqr_ms_per_image") if b else None
               for name, b in (("fp32", fp32_benchmark), ("fp32_bs1", fp32_bs1_benchmark), ("fp32_cpu", fp32_cpu_benchmark),
                               ("fp32_cpu_bs1", fp32_cpu_bs1_benchmark), ("int8", int8_benchmark),
                               ("int8_bs1", int8_bs1_benchmark))},
            "qat_top1": qat_eval.get("top1") if qat_eval else None,
            "qat_top5": qat_eval.get("top5") if qat_eval else None,
            "qat_ece": qat_eval.get("ece") if qat_eval else None,
            "qat_best_val_top1": qat_fit.get("best_val_top1"),
            "qat_best_val_top5": qat_fit.get("best_val_top5"),
            "qat_best_epoch": qat_fit.get("best_epoch"),
            "qat_epochs_used": qat_fit.get("epochs_used"),
            "qat_epochs_budget": qat_fit.get("epochs_budget"),
            "qat_total_training_time_s": qat_fit.get("total_training_time_s"),
            "qat_total_gpu_energy_wh": sum(
                (e for e in qat_fit.get("history", {}).get("gpu_energy_wh", []) if e is not None), 0.0
            ) or None,
            "agreement_fp32_qat": prediction_agreement(
                fp32_logits_path, results_dir / f"{model_name}_qat_val_logits.npz"),
            "agreement_fp32_int8": prediction_agreement(
                fp32_logits_path, results_dir / f"{model_name}_int8_val_logits.npz"),
            "layer_stats_path": str(layer_stats_path) if layer_stats_path else None,
            # held-out test set (the official val split): what the paper reports; the val fields above picked the epoch
            **{f"test_{stage}_{k}": e.get(k) for stage, e in test_evals.items() for k in ("top1", "top5", "ece")},
            # INT8 kernels vs. the fake-quant they should reproduce, same test images
            "agreement_qat_int8": prediction_agreement(
                results_dir / f"{model_name}_qat_test_logits.npz", results_dir / f"{model_name}_int8_test_logits.npz"),
            # which QAT/INT8 definition built these numbers (ml/quantization.py); analysis treats any other as superseded
            "quant_protocol": QUANT_PROTOCOL,
            **({k: prior_summary.get(k) for k in _QAT_TRAINING_FIELDS} if no_new_qat_epoch else {}),
        }

        summary = make_run_summary(
            name=model_name,
            mode="/".join(stage_list),
            # fp32_fit stays {} when "fp32" is in stage_list but this run skipped it (checkpoint
            # already existed, e.g. a resubmission that only redoes QAT) -- falling back to
            # qat_fit there would mislabel QAT's epoch/best_val numbers as FP32's. Only fall back
            # when fp32 was never requested at all (a genuine qat/int8-only run).
            fit_results=fp32_fit if "fp32" in stage_list else qat_fit,
            fp32_eval=fp32_eval or {"top1": None, "top5": None, "loss": None},
            params_m=sum(p.numel() for p in fp32_model.parameters()) / 1e6,
            fp32_size_mb=fp32_size_mb or 0.0,
            int8_size_mb=int8_size_mb or 0.0,
            fp32_benchmark=fp32_benchmark,
            flops_results=flops_results,
            int8_eval=int8_eval,
            int8_benchmark=int8_benchmark,
            fp32_gzip_mb=fp32_gzip_mb,
            int8_gzip_mb=int8_gzip_mb,
            extra=extra,
        )
        create_results_summary(summary, resolved_config, results_dir / f"{model_name}_summary.json")
        results_rows.append(summary)
        if writer is not None:
            writer.flush()
            writer.close()
        if wandb_run is not None:
            wandb_run.finish()

    _append_csv(results_rows, runtime_paths.aggregates / f"{experiment_name}_comparison.csv")
    return results_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a reproducible training experiment locally or on PCAD.")
    parser.add_argument("--experiment", default="default", help="Experiment config file name or path")
    parser.add_argument("--runtime", default="local", help="Runtime profile name or path")
    parser.add_argument("--device", default=None, help="Override device, e.g. cuda or cpu")
    parser.add_argument("--model", default=None, help="Restrict the experiment to a single registered model name")
    parser.add_argument("--dry-run", action="store_true", help="Load configs and print the resolved run plan")
    parser.add_argument("--smoke", action="store_true", help="Cap epochs to 1 for a fast local pipeline check before a PCAD submission")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    experiment_cfg = load_profile(args.experiment, "experiments")
    runtime_cfg = load_profile(args.runtime, "runtime")
    if args.device:
        runtime_cfg["device"] = args.device
    if args.model:
        experiment_cfg["models"] = [args.model]
    if args.smoke:
        experiment_cfg = _apply_smoke_override(experiment_cfg)
        runtime_cfg["wandb"] = False  # smoke runs discard all output; an offline wandb run would escape the temp dir
    if args.dry_run:
        print(json.dumps({"experiment": experiment_cfg, "runtime": runtime_cfg}, indent=2, default=str))
        return 0
    if args.smoke:
        # Everything run_experiment() writes (checkpoints/logs/tensorboard/resolved_config.json/
        # aggregates CSV) lands under this temp root and is discarded on exit -- a smoke run
        # must never touch or overwrite a real run's output. On failure, the exception's
        # traceback still prints to stderr before cleanup, which is the "error message" a smoke
        # run should surface -- no separate error log needed.
        with tempfile.TemporaryDirectory(prefix="smoke_") as tmp_root:
            # a teacher (training.distill_teacher) is a real run: read it from the configured root, write to the temp one
            runtime_cfg["teacher_root"] = runtime_cfg.get("root")
            runtime_cfg["root"] = tmp_root
            run_experiment(experiment_cfg, runtime_cfg)
    else:  # not on --smoke: a 1-epoch model's near-flat logits can't reproduce anything at 90%
        rows = run_experiment(experiment_cfg, runtime_cfg)
        off = {r["model_name"]: r["agreement_qat_int8"] for r in rows
               if r.get("agreement_qat_int8") is not None and r["agreement_qat_int8"] < MIN_QAT_INT8_AGREEMENT}
        if off:
            raise SystemExit(f"INT8 does not reproduce QAT (agreement_qat_int8 < {MIN_QAT_INT8_AGREEMENT}): {off}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

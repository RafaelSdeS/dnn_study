"""Plumbing every CLI shares: seeds, provenance (commit, machine, dataset sha256), config profiles, dataset path and the run
directory layout. `experiment_dir` is the only place that knows Phase 11's runs sit one level deeper."""
from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from configs.loader import load_config


@dataclass(frozen=True)
class RuntimePaths:
    root: Path
    logs: Path
    aggregates: Path


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def expand_path(value: str | None, default: str | Path | None = None) -> Path | None:
    raw = value if value not in {None, ""} else default
    if raw in {None, ""}:
        return None
    return Path(os.path.expandvars(os.path.expanduser(str(raw)))).resolve()


def build_runtime_paths(root: str | Path) -> RuntimePaths:
    base = Path(root).resolve()
    # ponytail: only these two are read; per-model checkpoints/tensorboard dirs
    # live under <root>/<experiment>/<model>/ and are made by make_model_runs below
    paths = RuntimePaths(
        root=base,
        logs=base / "logs",
        aggregates=base / "aggregates",
    )
    for path in paths.__dict__.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def load_runtime_root(runtime_name: str) -> Path:
    """Resolve a runtime profile's output root (configs/runtime/<name>.yaml's `root` field)."""
    cfg = load_config(f"runtime/{runtime_name}.yaml")
    return expand_path(cfg.get("root"), default=f"outputs/{runtime_name}")


# What a run *is*: a change anywhere else (outputs/, results/, report/, docs/) doesn't change what trains.
CODE_PATHS = ("ml", "models", "scripts", "configs", "requirements.txt")


def code_changes() -> str:
    """`git status --porcelain` restricted to CODE_PATHS (untracked files there included); empty means the
    checkout's HEAD is exactly the code that runs. Until 2026-09-30 git_dirty used the whole tree, so every
    run on PCAD was "dirty" from its own sibling runs' outputs alone and the flag carried no information."""
    return subprocess.run(["git", "status", "--porcelain", "--", *CODE_PATHS], capture_output=True, text=True,
                          check=True, cwd=Path(__file__).resolve().parents[1]).stdout.strip()


def capture_provenance() -> dict[str, Any]:
    """Git hash, code-dirty flag (+ which files), hostname, UTC timestamp, and the training environment
    (torch/torchvision/CUDA/cuDNN versions, GPU name, Python, CPU model and count, SLURM job id) -- so a run is
    still reproducible months later without re-deriving what it ran on."""
    import torchvision

    try:
        git_hash = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        git_hash = "unknown"
    try:
        dirty_files = code_changes().splitlines()
    except Exception:
        dirty_files = ["<git status failed>"]
    return {
        "git_hash": git_hash,
        "git_dirty": bool(dirty_files),
        "git_dirty_files": dirty_files[:50],
        "hostname": socket.gethostname(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        # CPU/INT8 latency depends on it: tupi1/2 (Xeon E5-2620 v4) and tupi3-6 (i9-14900KF) share the same GPU name
        # ponytail: Linux /proc/cpuinfo (laptop, tupi, beagle); None elsewhere rather than failing the run
        "cpu_model": next((ln.split(":", 1)[1].strip() for ln in (Path("/proc/cpuinfo").read_text().splitlines()
                           if Path("/proc/cpuinfo").exists() else []) if ln.startswith("model name")), None),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def dataset_fingerprint(train_dir: str | Path) -> dict[str, Any]:
    """SHA-256 over the sorted (relative path, size) of every file in the Tiny ImageNet train/ and val/ dirs next to
    train_dir -- the exact dataset version a run saw, which the ML reproducibility checklist asks to record (Pineau et
    al., JMLR 2021). Equal hashes = same files, same split inputs; the kagglehub mirror's own version is not enough."""
    import hashlib

    root, h, n = Path(train_dir).parent, hashlib.sha256(), 0
    for sub in ("train", "val"):
        for dirpath, dirnames, filenames in os.walk(root / sub):
            dirnames.sort()
            for f in sorted(filenames):
                p = Path(dirpath) / f
                h.update(f"{p.relative_to(root)}\t{p.stat().st_size}\n".encode())
                n += 1
    return {"root": str(root), "sha256": h.hexdigest(), "n_files": n}


def resolve_dataset_train_path(dataset_root: str | Path | None) -> Path | None:
    if dataset_root in {None, ""}:
        return None
    root = Path(os.path.expandvars(os.path.expanduser(str(dataset_root)))).resolve()
    if not root.exists():
        return None
    if (root / "tiny-imagenet-200" / "train").exists():
        return root / "tiny-imagenet-200" / "train"
    if (root / "train").exists():
        return root / "train"
    return root


def load_profile(name_or_path: str, subdir: str) -> dict[str, Any]:
    """configs/<subdir>/<name>.yaml, or the file itself when name_or_path is an existing path -- both via
    load_config, so `extends:` works either way (resolved next to the file; it used to be silently ignored on a
    path, so a file extending a protocol trained with the bare defaults)."""
    path = Path(name_or_path)
    if path.exists():
        return load_config(str(path.resolve()))
    return load_config(f"{subdir}/{name_or_path}.yaml")


def ensure_dataset_path(runtime_cfg: dict[str, Any]) -> Path:
    """Tiny ImageNet's train/ dir from the runtime profile's dataset_root, else a KaggleHub download."""
    dataset_root = expand_path(runtime_cfg.get("dataset_root"))
    dataset_train = resolve_dataset_train_path(dataset_root) if dataset_root else None
    if dataset_train is not None:
        return dataset_train

    if not runtime_cfg.get("use_kagglehub_fallback", True):
        raise FileNotFoundError("dataset_root is unset and KaggleHub fallback is disabled")

    import kagglehub

    dataset_path = kagglehub.dataset_download(runtime_cfg.get("kaggle_dataset", "akash2sharma/tiny-imagenet"))
    return Path(dataset_path) / "tiny-imagenet-200" / "train"


GROUPED_PHASE = "phase_11"  # its experiments live under <root>/phase_11/<experiment>/ (26 dirs, grouped 2026-11-28)


def experiment_dir(root: Path, experiment_name: str) -> Path:
    """<root>/<experiment>, or <root>/phase_11/<experiment> for a phase_11_* experiment."""
    if experiment_name.startswith(GROUPED_PHASE + "_"):
        return root / GROUPED_PHASE / experiment_name
    return root / experiment_name


def make_model_runs(root: Path, experiment_name: str, model_name: str) -> tuple[Path, Path, Path, Path, Path]:
    """Create <experiment_dir>/<model>/{checkpoints,logs,tensorboard,results}; returns (run_root, *those)."""
    run_root = experiment_dir(root, experiment_name) / model_name
    checkpoints = run_root / "checkpoints"
    logs = run_root / "logs"
    tensorboard = run_root / "tensorboard"
    results = run_root / "results"
    for path in (checkpoints, logs, tensorboard, results):
        path.mkdir(parents=True, exist_ok=True)
    return run_root, checkpoints, logs, tensorboard, results


def save_resolved_config(run_root: Path, config: dict[str, Any]) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "resolved_config.json").write_text(json.dumps(config, indent=2, default=str))
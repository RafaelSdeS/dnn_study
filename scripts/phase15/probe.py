"""Phase 15 -- why does the 2x2 body generalize worse with an FC head? (docs/logs/PHASE15_LOG.md "2026-12-11"). A linear probe
on frozen bodies, no network trained: the FP32 *_best.pth of the 2x2 / 3x3 AlexNet cells trained with FC + Dropout + BN and
with GAP + BN (phase_11_kernel_head_bn{,_seed43,_seed44}: 12 bodies). Each body's last conv map (256 x 8 x 8) is read once per
image without augmentation, and two linear heads are trained on it:

    pooled  GAP -> Linear(256, 200): what a GAP head can read from the body
    flat    the map's 6x6 average (what the FC head's first Linear reads), flattened -> Linear(9216, 200): one weight per position

on the seed's own 90 % split (the run's), the epoch picked by its 10 %, scored on the test set (Tiny ImageNet's val, 10k).
Check: the pooled probe on a GAP-trained body is that run's own head retrained without augmentation, so it must land within
TOLERANCE of the run's test top-1 (asserted after the table is written).

    probe.csv   seed, kernel, trained (fcdrop / gap), probe (pooled / flat), val_top1, test_top1, run_test_top1 (the run's own)

On PCAD (the checkpoints are there only), from ~/dnn_study, a GPU job of well under an hour:
    sbatch -p tupi --gres=gpu:1 -q short -t 2:00:00 --wrap ". .venv/bin/activate && python -m scripts.phase15.probe"
"""
import json
import os
from itertools import product

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import ml.model_registrations  # noqa: F401 -- populates MODEL_REGISTRY
from ml.config import DataConfig
from ml.data import create_imagenet_loaders, create_test_loader
from ml.registry import MODEL_REGISTRY
from ml.runtime import ensure_dataset_path, experiment_dir
from scripts.phase11.analyze_geometry import ROOT

RUNS = ROOT / "outputs/pcad"
OUT = ROOT / "results/phase_15_distillation"
CELL = "alexnet_{}_stride2_2pool2x2_map8_{}_bn".format
SEEDS = (42, 43, 44)
EPOCHS = 30        # probe epochs, the best on the 10 % split kept
LR = 1e-3          # AdamW
WEIGHT_DECAY = 1e-4
BATCH = 512
TOLERANCE = 2.0    # pp: the pooled probe on a GAP-trained body against the run's own test top-1


def features(model, ds, device):
    """(GAP of the last conv map, its 6x6 adaptive average flattened, labels) of every image of ds, fp16 on device."""
    body, gap, six = model.features[:-1].eval(), nn.AdaptiveAvgPool2d(1), nn.AdaptiveAvgPool2d(6)
    g, f, y = [], [], []
    with torch.no_grad():
        for x, t in DataLoader(ds, batch_size=BATCH, num_workers=4):
            m = body(x.to(device))
            g.append(gap(m).flatten(1).half())
            f.append(six(m).flatten(1).half())
            y.append(t.to(device))
    return torch.cat(g), torch.cat(f), torch.cat(y)


def fit_probe(xtr, ytr, xval, yval, xte, yte):
    """A Linear trained on (xtr, ytr); returns (best val top-1, test top-1 at that epoch), in %."""
    torch.manual_seed(0)
    head = nn.Linear(xtr.shape[1], 200).to(xtr.device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best = (-1.0, 0.0)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(xtr), device=xtr.device).split(BATCH):
            loss = nn.functional.cross_entropy(head(xtr[i].float()), ytr[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            top1 = lambda x, y: 100 * (head(x.float()).argmax(1) == y).float().mean().item()  # noqa: E731
            if (v := top1(xval, yval)) > best[0]:
                best = (v, top1(xte, yte))
    return best


def main():
    path = ensure_dataset_path({"dataset_root": os.environ.get("PCAD_DATASET_ROOT", "")})
    device = "cuda"
    rows = []
    for seed in SEEDS:
        exp = "phase_11_kernel_head_bn" + ("" if seed == 42 else f"_seed{seed}")
        cfg = DataConfig(dataset_path=str(path), seed=seed)
        train_ds, val_ds, _, _ = create_imagenet_loaders(cfg)  # the run's own 90/10 split of train/
        full, test = val_ds.dataset, create_test_loader(cfg, train_ds).dataset  # train/ and the test set, eval transform
        tr, va = torch.tensor(train_ds.indices, device=device), torch.tensor(val_ds.indices, device=device)
        for kernel, trained in product(("k2x2", "k3x3"), ("fcdrop", "gap")):
            key = CELL(kernel, trained)
            run = experiment_dir(RUNS, exp) / key
            model = MODEL_REGISTRY[key]["ctor"]()
            state = torch.load(run / "checkpoints" / f"{key}_best.pth", map_location="cpu", weights_only=False)
            model.load_state_dict(state.get("model_state_dict", state))
            model.to(device)
            (g, f, y), (gt, ft, yt) = features(model, full, device), features(model, test, device)
            own = json.loads((run / "results" / f"{key}_summary.json").read_text())["test_fp32_top1"]
            for probe, x, xt in (("pooled", g, gt), ("flat", f, ft)):
                v, t = fit_probe(x[tr], y[tr], x[va], y[va], xt, yt)
                rows.append(dict(seed=seed, kernel=kernel[1:], trained=trained, probe=probe, val_top1=v, test_top1=t,
                                 run_test_top1=own))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "probe.csv", index=False, float_format="%.4f")
    w = df.pivot_table(index=["trained", "probe", "seed"], columns="kernel", values="test_top1")
    print("3x3 - 2x2 under each probe, mean over seeds (PHASE15_LOG's G):")
    print((w["3x3"] - w["2x2"]).groupby(["trained", "probe"]).mean().round(2).to_string())
    own = df[(df.trained == "gap") & (df.probe == "pooled")]
    assert ((own.test_top1 - own.run_test_top1).abs() < TOLERANCE).all(), own


if __name__ == "__main__":
    main()

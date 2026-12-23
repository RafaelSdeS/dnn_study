# Kernel size, Winograd and quantization in CNNs

How restricting the **convolution kernel size** affects the accuracy, efficiency and quantization of CNNs. The motivation is Winograd-accelerated
convolution, which is efficient for small kernels (2×2, 3×3) and scales poorly to large ones. The study measures the trade-off and recommends
Winograd-friendly networks: classification on Tiny ImageNet-200 (64×64, 200 classes), FP32 → quantization-aware training (QAT) → INT8.

## I want to...

| | Go to |
|---|---|
| see the results and the recommended networks | `docs/plans/BEST_MODELS.md` |
| redo a table, a figure or a paper's number | `docs/REPRODUCE.md` (`scripts/regenerate.sh` redoes all of Phases 11-17) |
| train a network, or repeat a run | `docs/REPRODUCE.md` "Level C" |
| find a run's numbers | `results/runs_index.csv` (one row per run), `results/phase_*/all_runs.csv` |
| know why something was decided | `docs/logs/PHASE<N>_LOG.md`; every protocol value and its reference: `docs/plans/PROTOCOL.pdf` |
| know what is still open | `TODO.md` |
| find a file | the layout in `CLAUDE.md`; what a file does is in its docstring |
| know the conventions, the models or the cluster | `docs/REFERENCE.md` |
| read the texts | `report/paper_{kernel_cost,winograd_fpga,recovery}/`, `report/artigo_kernel/`, `report/ic_report/`; slides in `presentation/` |

## Phases

| Phases | Question | Decisions |
|---|---|---|
| **11** | **the main study**: what does each kernel size cost, all else equal? One recipe, 152 runs | `docs/logs/PHASE11_LOG.md` |
| 12 | does the answer survive another learning rate, fine-tuning and CIFAR-100? | `docs/logs/PHASE11_LOG.md` |
| 13 | which techniques recover what small kernels lose, and do they add up? | `docs/logs/PHASE13_LOG.md` |
| 14 | what do the Winograd-FPGA accelerator's numerics cost? | `docs/logs/PHASE14_LOG.md` |
| 15 | does distillation close the 2×2 networks' gap? | `docs/logs/PHASE15_LOG.md` |
| 16 | does the kernel's cost depend on the image size? | `docs/logs/PHASE16_LOG.md` |
| 17 | what does a MAC buy when the network gets wider? | `docs/logs/PHASE17_LOG.md` |
| 1-5, 10 | exploration: baselines, kernel restriction, compensation blocks, final hybrids, summaries (older protocols) | `notebooks/` |
| 6 | latency, power and GPU use | `docs/plans/PHASE6_PLAN.md` |
| 7 | detection and segmentation | `docs/PHASE7_GUIDE.md`, `docs/logs/PHASE7_LOG.md` |
| 8 | windowed attention against small-kernel CNNs | `docs/logs/PHASE8_LOG.md` |
| 9 | bypass, pruning, compression | `docs/plans/PHASE9_PLAN.md` |

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
scripts/regenerate.sh                                          # redraw every table and figure of Phases 11-17
python -m scripts.train --experiment default --runtime local   # train: FP32 → QAT → INT8
pytest tests/test_config.py -q                                 # tests run one file at a time
```

Two rules hold the tree together: **`outputs/` is raw and `results/` is curated**, and **each phase has one slug** (`phase_N_description`), the same in
`configs/experiments/`, `outputs/`, `results/` and `notebooks/`.

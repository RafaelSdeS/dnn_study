# How to reproduce every result

Three levels. Most questions stop at A.

| Level | What it redoes | Needs | Command |
|---|---|---|---|
| **A. Redraw** | every table, figure and paper number of Phases 11-17 | this repository, CPU, minutes | `scripts/regenerate.sh` |
| **B. Recompute** | the few measurements that read a trained network | a checkpoint, a GPU or the Winograd-FPGA repo | table below |
| **C. Retrain** | a run | a GPU, hours to days | `python -m scripts.train --experiment <exp> --model <net>` |

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
scripts/regenerate.sh          # all phases; or e.g. `scripts/regenerate.sh 13 15`
```

It ends by listing the files under `results/` and `report/` that changed. On a clean tree the list is empty.

## Level A: which command writes what

Everything is read from `outputs/<runtime>/<experiment>/<net>/results/` (tracked). Tables go to `results/<phase>/`, figures to
`results/figures_generated/<phase>/`, and the English copies the papers use to `results/figures_generated_en/<phase>/`.

| Phase | `python -m scripts.` | Tables | Figures |
|---|---|---|---|
| 11 | `phase11.analyze_geometry` | `all_runs`, `design_status`, `convergence`, `main_grid`, `kernel_geometry`, `curves.csv.gz` | 12 |
| 11 | `phase11.design_figures` | | 13-20, 24-26, 29, 30 |
| 11 | `phase11.factor_effects` | `factor_effects`, `factorial_cells`, `factorial_pairs`, `factorial_pair_summary` | 04-11, 21, 23 |
| 11 | `phase11.plot_kernel_comparison` | | 01-03, 27, 28 |
| 11 | `phase11.receptive_field` | | 22 |
| 12 | `phase12.robustness` | `all_runs` | 01-05 |
| 13 | `phase13.hybrids` | `all_runs`, `contrasts`, `contrasts_by_seed` | 01, 02 |
| 13 | `phase13.bottleneck_fire` | `all_runs`, `contrasts`, `contrasts_by_seed` | 01 |
| 13 | `phase13.mixed_kernels` | `cells`, `contrasts` | |
| 14 | `phase14.throughput_64px` | `throughput_64px`, `throughput_224px` | |
| 14 | `phase14.f63_probe_summary` | `f63_probe_summary` | |
| 14 | `phase14.winograd_numerics` | `runs`, `medians`, `placement`, `cover`, `su_arms`, `k3x3stacked` | 01-09 |
| 15 | `phase15.distillation` | `gap_closed`, `verdict` | 01 |
| 16 | `phase16.resolution` | `all_runs`, `contrasts`, `verdict` (once an arm has its 3 seeds at both sizes) | 01 |
| 17 | `phase17.width_scaling` | `cells`, `ladder`, `designs` | 01 |
| all | `build_runs_index` | `results/runs_index.csv` | |
| all | `build_cross_phase_results` | `results/results_aggregate/` | |
| papers | `papers.macros --build` | `report/paper_*/numbers.tex`: every number the three papers quote | |

- **A number in a paper:** find its macro in `report/paper_<name>/numbers.tex`, then the `put(("<macro>", ...))` line in
  `scripts/papers/{kernel,recovery,winograd}.py`, which says the table and the row it reads.
- **A new analysis:** `scripts/analysis/runs.py` loads the runs, `stats.py` has the noise bands and `style.py` has `savefig` and the colours. Add the
  script to `scripts/regenerate.sh` and to the table above.
- **A sync brought new runs:** fetch their logs too (they are not in git), run `scripts/regenerate.sh <phase>` and commit what moved.
  `phase11.analyze_geometry` copies each log's epochs into `curves.csv.gz`; after that the log is not needed.
- **The long article** (`report/artigo_kernel/`) takes its figures from level A, but its numbers were typed by hand.
- **The presented slides** (`presentation/`) are frozen and not redrawn.

## Level B: what reads a trained network

Its output is tracked, so level A does not need it again. Checkpoints are on PCAD at the same relative path:
`rsync -avP rsdsouza@gppd-hpc.inf.ufrgs.br:dnn_study/<path> <path>`.

| Command (`python -m scripts.`) | Needs | Writes |
|---|---|---|
| `phase11.receptive_field --compute` | 9 FP32 `*_best.pth` (it prints the paths), Tiny ImageNet | `receptive_field.npz`, which figure 22 is drawn from |
| `phase12.mobilenetv2_int8` | `qat_mobilenetv2_best.pth` of its runs | `phase_12_robustness/mobilenetv2_int8_*.json` |
| `phase14.f63_collapse` | FP32 `*_best.pth`, `WINOGRAD_FPGA_ROOT` | `phase_14_winograd_numerics/f63_{collapse,probe}_*.json` |
| `phase15.probe` | 12 FP32 `*_best.pth`, a GPU | `phase_15_distillation/probe.csv` |
| `profile_hardware` | the machine being measured | `outputs/<runtime>/phase_6_hardware_profiling/` |
| `phase7.measure_true_model_size_{detection,segmentation}` | Phase 7 checkpoints | `true_size_mb` in each run's `metrics.json` |

`phase_14_winograd_numerics/{gate64,gate224,vivado}/` come from the Winograd-FPGA repo (its `run_gate64.sh` and Vivado runs).

## Level C: training a run again

1. Every `*_summary.json` holds `config.provenance`: the commit (`git_hash`), the dataset (`sha256`), the machine and the versions.
   All 865 summaries of Phases 11-17 come from a clean tree. `resolved_config.json`, beside it, is the full configuration.
2. `git checkout <git_hash>`, then `python -m scripts.train --experiment <exp> --model <net> --runtime local` (or `scripts.cluster submit` on
   PCAD). The yaml in `configs/experiments/<exp>.yaml` fixes the seed; seeds 43 and 44 have their own yamls.
3. Compare `test_{fp32,qat,int8}_top1` with the tracked summary. A different GPU moves a retrained net within the seed noise band, not to
   the last digit; evaluating the same checkpoint gives the same number anywhere (INT8 on qnnpack is exact).

### Datasets

| Used by | Data | How to get it | `provenance.dataset.sha256` |
|---|---|---|---|
| all but the rows below | Tiny ImageNet-200 | downloaded by `kagglehub` on first use | `932bfab8d48c...` |
| `phase_12_cifar100*` | CIFAR-100 as folders | `phase12.export_cifar100 OUT_DIR` | `3ae5a0556885...` |
| `phase_16_resolution_in64*` | Tiny's 200 classes from ImageNet, 64 px | `phase16.export_imagenet200` | `571c54042474...` |
| `phase_16_resolution_in128*` | the same images at 128 px | `phase16.export_imagenet200` | `1e06c6962208...` |
| Phase 7 | PASCAL VOC 07+12 | `docs/PHASE7_GUIDE.md` | not recorded |

The CIFAR-100 and Phase 16 runs need `PCAD_DATASET_ROOT`. Without it a CIFAR-100 run stops (100 classes, not 200), but a Phase 16 run
trains on Tiny ImageNet without a warning; `phase16.resolution` refuses it afterwards.

### Winograd-FPGA (Phase 14)

The `qat_wino` stage imports the sibling repo through `WINOGRAD_FPGA_ROOT` (its `scripts/avaliacao_redes/`). Each summary records the commit in
`config.provenance.winograd_fpga`:

| Commit | Arms |
|---|---|
| `f44da9a5` | F23 / F43 / F63 packed, `f43c`, `f63c`, placement, `fp32` |
| `a77a2791` | `f63_su{cal,learned,shared}` |
| `7e4b8723` | seeds 43 / 44, `f63c` halves, `cover`, BN folded, `f23_nopack` |
| `9610a4d2` | F(3,2): `f32`, `f23f32` |

## Phases 1-10

Older protocols, kept as a record. Their notebooks (`notebooks/phase_*/`) carry their outputs and were not run again in this cleanup;
their tables are in `results/phase_<N>_*/`, and the runs are in `results/runs_index.csv` with the commit of each. The IC report's figures come from
`report/ic_report/generate_figures.py` and `generate_architecture_figures.py`, its hardware statistics from
`python -m scripts.phase6.phase6_eixo3_stats`.

## What a fresh clone does not show

- `*.pth` and logs are not in git: PCAD only.
- One-off fixes already applied, the per-run training-curve figures of Phases 1-9 and `environment.yml` were removed on 2026-12-23. The last commit
  that has them is `7c2a46d3`: `git show 7c2a46d3:scripts/oneoff/backfill_model_size.py`.
- This laptop hides some tracked files (`.git/info/sparse-checkout`): INT8 weights, validation logits and part of the test logits. Level A
  does not read them. `git sparse-checkout disable` brings them back.

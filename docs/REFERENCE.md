# Reference: artifacts, conventions, models and machines

What does not fit in a file's own docstring. Other questions have their own place (table in `README.md`): the layout is in `CLAUDE.md`, how to
redo a result in `docs/REPRODUCE.md`, why something was decided in `docs/logs/PHASE<N>_LOG.md`, and what a file does in its docstring. The long
version of this document, with a note per file and its fix history, is `git show 7c2a46d3:docs/REFERENCE.md`.

## Artifacts

`outputs/` is raw per-run output; `results/` is the curated tracked tree that feeds `report/` and `presentation/`.

- **`outputs/{local,pcad,notebooks}/`** splits by where the artifacts are kept, not by the machine that ran: Phase 11 / 12 runs from nyx sit in
  `outputs/pcad`, because PCAD keeps their checkpoints. The machine of each run is data: `host` in `results/runs_index.csv`.
- **Per run:** `outputs/<runtime>/<experiment>/<model>/{checkpoints,logs,tensorboard,results}/`. Phase 11 sits one level deeper,
  `outputs/<runtime>/phase_11/<experiment>/<model>/`; `ml/runtime.py:experiment_dir` is the only place that knows it.
- **One slug per phase**, `phase_N_description`, the same in `notebooks/`, `results/`, `results/figures_generated/`, `outputs/*/` and
  `configs/experiments/`. The experiment's name is its output directory: rename the experiment, never the folder.
- **One canonical result per model + phase + protocol.** Same protocol twice: more completed epochs wins. Another protocol is another experiment.
- **Superseded runs** go to `outputs/<runtime>/archive_<what>/` and `results/archive_<what>/`, each with a `SUPERSEDED.md`. The index gives them
  `superseded=<dir>`, and only the live `phase_*` directories are read. `scripts/train.py:refuse_foreign_run_dir` stops a run directory
  from being resumed with another protocol.
- **Resubmitting a finished run only re-evaluates it.** Checkpoints and training fields stay, and `provenance_history` keeps every job.
- **Tracked:** `metrics.json`, `config.yaml`, `git_hash.txt`, `resolved_config.json`, `*_summary.json`, `*_meta.json`, `*_logits.npz` and
  the small INT8 `qat_*.pth.gz`. **Ignored:** `*.pth`, logs, `*_best.pth.gz` (it carries the optimizer state, about 3x the weights) and VGG16's
  FC-head INT8 files, which are over GitHub's 100 MB.

### Where the big files are

PCAD (`~/dnn_study`) holds every `*.pth` and log, at the same relative path, and is the only copy. To fetch one:
`rsync -avP rsdsouza@gppd-hpc.inf.ufrgs.br:dnn_study/<relpath> <relpath>`. Compare md5, not size, before deleting a checkpoint: two runs of a model have
the same size. What the laptop hides with sparse-checkout is in `CLAUDE.md` "Artifacts".

### `git pull` on PCAD

`git pull --ff-only` stops on files of runs that were committed from the laptop and still sit there untracked. Move exactly those paths to
`~/dnn_study_prepull_untracked_<date>/`, pull, `cmp` each with the checked-out copy, then delete the copies. For an aggregate CSV that PCAD changed
and the pull also changes: copy it aside, `git checkout --` it, pull, compare the rows. Two kinds of change stay there on purpose: rows that jobs append to
`outputs/pcad/aggregates/*_comparison.csv`, and 74 re-evaluated files under `archive_adamw_recipe/`.

## Key patterns

```python
data_cfg = DataConfig(**load_config("data.yaml"))
fp32_cfg = replace(TrainerConfig(**load_config("training.yaml")), lr=spec["lr"], epochs=2)

register_model("alexnet_fp32", build_alexnet, fuse_map=[["0", "1"], ["3", "4"]], fuse_root_attr="features", lr=1e-4)
# fuse_map: Conv-BN(-ReLU) groups. Hand-written for flat nets, find_fuse_groups(model()) for nested blocks.

trainer = Trainer(model, train_loader, val_loader, cfg=fp32_cfg, device=device, save_dir=d, run_name=name, num_classes=200)
trainer.fit()                      # saves {name}_best.pth and reloads it before returning
trainer.evaluate(topk=(1, 5))      # {top1, top5, loss}; save_logits=path also writes the logits
trainer.benchmark(warmup=100)      # latency / throughput
```

**QAT:** FP32 `fit` → `build_qat(name, save_dir, device)` (load best, copy, fuse, prepare) → `fit(epoch_callback=make_qat_callback(...))` →
`convert_to_int8(qat_model)` (eval, CPU) → `evaluate` on a CPU loader. ReLU `inplace=False`; residual adds through
`nn.quantized.FloatFunctional()`; BN right after its Conv; the logits Linear keeps INT8 input / weights and an FP32 output.

**INT8 engines:** accuracy on qnnpack, latency on onednn. onednn and fbgemm add u8×s8 pairs in int16 and saturate on CPUs without VNNI (beagle, tupi1/2),
which cost 1-5 pp until 2026-10-06. The reasons are beside the constants in `ml/quantization.py`.

**Data:** seeded 90/10 split that only picks the best epoch. The test set is Tiny ImageNet's official val split (10k), the number the papers use.
`DataConfig.train_aug`: `legacy` (Phases 1-10) or `crop_flip_autoaug` (Phase 11 on). `num_workers: 4` for every run: another count changes
the augmentation stream.

**Machine independence** (PHASE11_LOG "Machine independence and reproducibility"): a number must not depend on the node. `scripts/train.py` turns TF32
off, checks the INT8 kernels against exact int32 before every INT8 evaluation, and fails a job whose `agreement_qat_int8` is under 0.90. Latency is
compared only within a machine. The same seed, GPU and code retrain a GAP net bit for bit; FC nets do not (`AdaptiveAvgPool2d`'s backward uses
atomics), and the seed noise band covers that.

**Metrics:** every stage writes its logits, ECE, layer statistics and latencies, so a later question never needs a rerun. QAT is evaluated on a deep copy:
evaluating the live model would recalibrate its observers. W&B is offline; sync by hand with `wandb sync --sync-all`.

## Models

`docs/plans/MODELS.md` describes the architectures. Phase 11-17 nets are named by what they are,
`alexnet_<kernels>_stride<s>_<n>pool<k>x<k>_map<m>_<gap|fc|fcdrop>_<bn|nobn>[_pretrained]` (also `vgg16_...`, `resnet18_...`), parsed by
`ml/model_registrations.py:CELL_FACTORS` and checked against the built net in `tests/test_registry.py`.

| Phase | Where | Nets |
|---|---|---|
| 1 | `models/baselines.py` | AlexNetTV, VGGStyleCNN, ResNet18TV, MobileNetV2TV |
| 2 | `models/alexnet_variants.py` | AlexNet 3x3 / 2x2 (FC, GAP), stacked, mixed, SmallKernel |
| 3 | `models/compensation.py`, `models/tinyhybridnet.py` | Bottleneck, Factorized, GroupConv, DepthwiseSep, Residual, Fire, SE, Dilated; TinyHybridNet, TinyMobileNetV2, FireMobileResidual |
| 4 | `models/final_architecture.py` | AlexNetFinal{BottleneckFire, FireResidual, BottleneckResidual, DepthwiseFire} |
| 6 | `ml/profiling.py` | the nets above, profiled |
| 7 | `ml/det_seg_models.py` | Bottleneck / Fire / AlexNetTV + SSD or DeepLabv3 head |
| 8 | `models/vit_variants.py` | swin_pico_{w2,w4,w8,poolmixer}, hybrid_bottleneck_swin; vit_tiny / deit_tiny (their notebook only) |
| 11, 12 | `models/baselines.py`, `models/alexnet_variants.py:AlexNetAdapted` | kernel x geometry x head x BN cells of AlexNet, VGG16 and ResNet-18; families; `_w150` / `_w67` width controls; `_in32` for CIFAR-100 |
| 13 | `models/alexnet_variants.py:AlexNetStacked`, `models/compensation.py` | two convs per stage, skip, 11x11 or stride-1 conv1, Fire / Bottleneck / MBConv / depthwise / MixConv units |
| 14 | the Winograd-FPGA repo, through `ml/winograd_bridge.py` | 14 `*_fpga` nets + Phase 11 / 13 cells. To add one: write it there, then one `register_model` line here |
| 15 | Phase 11's FC + BN cells | teacher and students, `ml/distillation_trainer.py` |
| 16 | Phase 11 / 13 cells + `_in128` twins | `RESOLUTION_NETS` |
| 17 | Phase 11's GAP + BN cell | channels scaled by 0.44 to 3.38 (`_w44` ... `_w338`) |

Every stride-1 2x2 conv pads with `models/baselines.py:SymmetricPad2d`. The seed yamls (`*_seed43`, `*_seed44`) also define the noise band
(`scripts/analysis/stats.py:noise_bands`), so they are part of the analysis.

## Machines

**PCAD** (`ssh rsdsouza@gppd-hpc.inf.ufrgs.br`, `~/dnn_study`): Slurm only, nothing computed on the login node. QOS `normal` takes 10 jobs; `short` has a
4-hour wall and higher priority, for re-evaluations and QAT-only arms. Commit, push and pull there before a real submission.

| `--slurm` | Use |
|---|---|
| `tupi_4090` | the default (`tupi_4090_short`: the same in QOS `short`) |
| `tupi_beagle` | AlexNet-size nets, on whichever partition frees first. beagle (2x 1080 Ti, one job per node) is 2-3x slower per epoch, with the same accuracy protocol |
| `tupi36` | re-evaluations whose latency must compare: one CPU type, tupi4 left out |

- **`exclude: tupi4`** (decided 2026-11-06, PHASE13_LOG): 10 of its 126 long jobs died by signal, against 9 of 903 elsewhere. A run killed by a signal on an
  i9 node (tupi3-6) is rerun from scratch, not resumed: a resume does not restore the random state.
- **Queue:** `scripts/pcad/feed_queue.sh` submits the lines of a text file as slots free. Files and logs: `~/queue_*.{txt,log}`.
- **A pending job to beagle:** `scontrol update JobId=<id> MinMemoryNode=15360`, then `Partition=tupi,beagle`.
- **Winograd-FPGA runs** need `WINOGRAD_FPGA_ROOT` in the shell that submits; `docs/REPRODUCE.md` lists the commit each arm used. PCAD keeps one unpacked copy per
  version, `~/winograd_bridge*/avaliacao_redes`. Never use `~/winograd_bridge`: it does not pack.
  Make a new one with `Winograd-FPGA/scripts/package_avaliacao_bridge_for_pcad.sh`, and check it with `python -m scripts.pcad.preflight_budget_unico`.

**Without Slurm** (nyx, off the network since 2026-10-31): `scripts/lab/run_queue.sh` runs a queue one line at a time and waits while anyone else uses the GPU.

**Environment:** `.venv` from `requirements.txt` on every machine; there is no conda. If notebook imports start failing, reinstall from it.

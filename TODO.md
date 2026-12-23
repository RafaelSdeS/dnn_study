# Experimental Phases

Each experiment follows the same pipeline:

1. Train the model in **FP32**.
2. Fine-tune using **Quantization-Aware Training (QAT)**.
3. Convert to **INT8**.
4. Evaluate both FP32 and INT8 models.
5. Compare accuracy, efficiency, model size, and quantization impact.

---

# High Priority

## Notebook Output

- ✅ Reduce notebook output volume.
  - ✅ Remove or greatly reduce per-batch `print()` statements, but keep it trackable so I know it is running.
  - ✅ Use `tqdm` progress bars instead of creating new output lines.

- ✅ Separate logs from notebook output.
  - ✅ Save training logs to a `.log` file — `Trainer.__init__(log_file=...)` writes timestamped logs.
  - ✅ Continue logging metrics to Weights & Biases — now includes LR, epoch time, peak GPU memory, `grad_norm` (when `grad_clip_norm` is set).
  - ✅ Save the final run summary to a JSON or CSV file — per-model summary JSON via `make_run_summary()`.

- ✅ Keep notebooks lightweight.
  - ✅ Avoid storing thousands of lines of training logs in the notebook.

- ✅ Improve experiment reporting.
  - ✅ Save a concise `run_summary` (Top-1, Top-5, loss, training time, etc.) as a standalone file.
  - ✅ Aggregate all experiment summaries into a single CSV for easy comparison — comparison CSV still exists; individual summaries are JSON for crash-safety.

- ✅ Verify notebook execution.
  - ✅ Ensure execution errors are written to the log file and are easy to locate — `log_file` handler captures all logging.
  - ✅ Ensure the final run summary is always printed and saved, even if notebook output is collapsed — logged to file + console + W&B.

- ✅ Weights & Biases (W&B)
  - ✅ Always initialize W&B runs with clear, descriptive names and complete metadata (project, group, tags, config with num_classes/img_size/dataset, model, params).
  - ✅ Use clear, descriptive, and consistent names for all W&B artifacts so they are easy to identify and distinguish.

---

## Metrics to Add

### Efficiency

- ✅ Report FP32 model size (MB) — `disk_mb(SAVE_DIR / f"{name}_best.pth")`.
- ✅ Report INT8 model size (MB) — `disk_mb(SAVE_DIR / f"{name}.pth")`.
- ✅ Measure inference latency (ms/image) — `Trainer.benchmark()` returns `latency_ms_per_image`.
- ✅ Measure throughput (images/s) — `Trainer.benchmark()` returns `throughput_img_per_s`.
- ✅ Measure memory usage (GPU) — peak GPU memory per epoch tracked in `history["peak_gpu_mem_mb"]`, logged to W&B.
- ✅ Report MACs/FLOPs — `compute_flops(model)` via fvcore, includes in `make_run_summary()`.
- ✅ Report parameter count — via `torchinfo.summary()`, included in per-model summaries.

### Architecture Comparison

- ✅ Receptive field -- covered by the effective receptive field (Phase 11 figure 22, `scripts/phase11/receptive_field.py`,
  the article's `fig:erf`); the theoretical one per architecture was not computed and is not needed (2026-11-30).
- ✅ Compute parameter efficiency (Top-1 accuracy per million parameters) — `param_efficiency_top1_per_m` in `make_run_summary()`.
- ✅ Compute accuracy drop from FP32 → INT8 (Top-1 and Top-5) — `quantization_drop_top1`, `int8_top1_top5_gap` in summary.
- ✅ Report Top-1 / Top-5 gap — `fp32_top1_top5_gap`, `int8_top1_top5_gap` in summary.

---

## Run Summary

✅ Per-model summaries implemented via `make_run_summary()`. Includes all fields below, saved to `{RESULTS_DIR}/{name}_summary.json`:

- ✅ Model name
- ✅ Training mode (FP32 / QAT / INT8 evaluation)
- ✅ Number of epochs
- ✅ Best validation Top-1
- ✅ Best validation Top-5
- ✅ Final validation Top-1
- ✅ Final validation Top-5
- ✅ Best validation loss
- ✅ Final training loss
- ✅ FP32 model size (MB)
- ✅ INT8 model size (MB)
- ✅ Number of parameters (M)
- ✅ Compression ratio (FP32 size / INT8 size)
- ✅ MACs/FLOPs (via fvcore)
- ✅ Inference latency (ms/image, FP32 GPU + INT8 CPU)
- ✅ Throughput (images/s, FP32 GPU + INT8 CPU)
- ✅ Epoch time (average per epoch, seconds)
- ✅ Total training time (seconds)
- ✅ Peak GPU memory (MB)
- ✅ FP32 vs INT8 Top-1 accuracy drop
- ✅ Top-1 / Top-5 gap (both FP32 and INT8)
- ✅ Parameter efficiency (Top-1 per M params)

---

## Analysis

- ✅ Generate a single CSV summarizing every experiment — `final_comparison.csv` per phase.
- ✅ Cross-phase figures in `results/figures_generated/` (accuracy_vs_macs, fp32_vs_int8_bar, efficiency_accuracy_per_mb, training curves, etc.).
- [ X ] Full cross-phase ranking once Phase 3 results are in:
  - [ X ] Top-1 accuracy ranking
  - [ X ] Top-5 accuracy ranking
  - [ X ] Model size ranking
  - [ X ] Inference latency ranking
  - [ X ] Parameter efficiency ranking
  - [ X ] Accuracy loss after quantization ranking
  - [ X ] Overall efficiency (accuracy vs compute).

---

## Phase 1 — Reference Architectures ✅

Establish baseline performance using representative CNN families.

Models:

- ✅ AlexNet (pretrained)
- ✅ VGG-style CNN
- ✅ ResNet-18 (pretrained)
- ✅ MobileNetV2 (pretrained)

For each model:

- ✅ FP32 training — results in `results/phase_1_baseline/final_comparison.csv`
- ✅ QAT fine-tuning (partial — MobileNetV2, ResNet18 skipped; VGGStyle, AlexNetTV completed)
- ✅ INT8 conversion
- ✅ FP32 vs INT8 evaluation
- ✅ Record latency, model size, and quantization accuracy drop

**Results:** MobileNetV2 (57.99%), ResNet18 (53.91%), VGGStyle (51.81%), AlexNetTV (32.88%)

---

## Phase 2 — Kernel Restriction Study ✅

Investigate the impact of restricting convolution kernels while keeping the architecture as controlled as possible.

Models:

- ✅ AlexNet (3×3)
- ✅ AlexNet (2×2)
- ✅ AlexNet (stacked 3×3)
- ✅ AlexNet (mixed kernels)
- ✅ AlexNetSmallKernel (compact all-small-kernel)

For each variant:

- ✅ FP32 training
- ✅ QAT fine-tuning
- ✅ INT8 conversion
- ✅ FP32 vs INT8 comparison
- ✅ Compare against the original AlexNet

Results in `results/phase_2_kernel_restriction/` (57 epochs, full QAT + INT8).

Closed by the Phase 11 redesign (2026-10-03/04, `docs/logs/PHASE11_LOG.md` "One recipe", "Minimal design"): the old
`phase_11_geometry_controls` / `_geometry_factorial` / `_geometry_seeds_*` runs are archived (`outputs/pcad/archive_adamw_recipe/`),
and the one-recipe design has what they were for -- the large-kernel control at the adapted geometry (`alexnet_k11-5-3_stride2_...`)
and Bottleneck / Fire next to their parents under one recipe (`phase_11_families`). ✅ 2026-11-10: `report/ic_report/ic_report.tex` no longer
quotes the archived Phase 11 numbers (it covers Phases 1-10 only and cites the article for the controlled comparison; user, 2026-11-10).

M7 extension (2026-09-25, `docs/logs/PHASE11_LOG.md` "M7 extension"): ✅ reproducible from `main` since 2026-10-19 (the qat_wino-only
fix is f87b6a7, the 14-model `wino_f{23,43,63}_pack.yaml` lists d5084d9). The `budget_unico` `≠HW` tables: dropped, `budget_unico` was
archived 2026-11-09 and Phase 14 replaces it.

---

## Phase 3 — Compensation Mechanisms ✅

Evaluate architectural modifications that compensate for the reduced receptive field caused by small kernels.

Implemented variants:

- ✅ Bottleneck — **Best**: 44.62% FP32, 9.93 Acc/MB, –0.08pp QAT drop
- ✅ Factorized convolutions — 42.89% FP32, stable QAT (–0.29pp)
- ✅ Group convolutions — Poor results (29.18% FP32)
- ✅ Depthwise separable convolutions — 44.39% FP32, high efficiency (12.15 Acc/MB) but QAT unstable (–2.92pp)
- ✅ Residual connections — **Best accuracy**: 48.01% FP32, but large (694 MB)
- ✅ Fire modules — **Excellent**: 43.98% FP32, quantization gain (+0.33pp), tiny (6 MB)
- ✅ Global Average Pooling — Moderate (38.74% FP32)
- ✅ Squeeze-and-Excitation (SE) — **Failed** training (collapsed to 0.5%)

For each variant:

- ✅ FP32 training
- ✅ QAT fine-tuning
- ✅ INT8 conversion
- ✅ FP32 vs INT8 comparison

**Results:** See `docs/plans/BEST_MODELS.md` for comprehensive analysis. Bottleneck & Fire are Pareto-optimal (tiny, competitive accuracy, quantization-stable).

---

## Phase 4 — Final Architecture

Combine the most successful architectural ideas from previous phases into a final AlexNet-inspired network.

Tasks:

- [ X ] Design the final architecture
- [ X ] FP32 training
- [ X ] QAT fine-tuning
- [ X ] INT8 conversion
- [ X ] Compare with all previous models
- [ X ] Perform complete ablation study

---

## Phase 5 — Final Analysis

Summarize the complete experimental study.

Produce:

- [ X ] FP32 ranking
- [ X ] INT8 ranking
- [ X ] Quantization accuracy-drop analysis
- [ X ] Model size comparison
- [ X ] Latency comparison
- [ X ] Winograd compatibility discussion
- [ X ] Final conclusions and recommendations

---

## Phase 6 — Hardware Profiling & Winograd Efficiency Validation ✅ (RTX 4090 only)

**The open items below are postponed (user, 2026-11-30):** they measure cuDNN's Winograd on GPUs, not the Winograd-FPGA
accelerator the article is about; the accelerator's throughput is simulated instead (Phase 14, `results_gate64`).

**Status:** Executed on RTX 4090 (PCAD `tupi5`) only. The RTX 4060 cross-GPU comparison below was
never collected — flagged as an open limitation in the Phase 6 notebook itself, not silently
dropped. Results test hypotheses H1–H4 (Winograd signal on dense 3×3, absence on depthwise,
Pareto-frontier accuracy-vs-latency, FP32→INT8 latency-ranking stability). See
`notebooks/phase_6_hardware_profiling/hardware_profiling_phase6.ipynb`,
`results/phase_6_hardware_profiling/`, `docs/plans/PHASE6_PLAN.md`.

Measure actual latency, memory bandwidth, and power consumption on **RTX 4060 (laptop, bandwidth-limited)** and **RTX 4090 (PCAD tupi nodes, compute-rich)** to empirically validate Winograd acceleration claims across contrasting hardware. Compare theoretical vs real-world efficiency gains across kernel sizes, and identify whether small-kernel gains hold on both GPU classes or only on the bandwidth-limited one.

Benchmarks (run on both RTX 4060 and RTX 4090):

- ✅ Profile single-layer latency for Conv(k=2×2), Conv(k=3×3), Conv(k=5×5) — RTX 4090 only, not RTX 4060
- [ ] Measure memory bandwidth utilization (NVIDIA Nsight Compute or similar) — not done, GpuSampler uses nvidia-smi (util/power/temp/mem), not Nsight Compute
- ✅ Profile full forward pass for Phase 1–5 reference architectures (AlexNet, MobileNetV2, TinyHybridNet, etc.) — RTX 4090 only
- ✅ Profile INT8 vs FP32 inference latency on CPU (fbgemm backend) — H4, Spearman rank-correlation test
- ✅ Identify which layers contribute most to latency (Winograd signal concentrated/distributed) — RTX 4090 only; cross-GPU differential not addressed
- [ ] Measure Winograd reordering overhead (input/output packing costs) — figures use a synthetic estimate, not a direct packing-cost measurement
- ✅ Profile power consumption under sustained inference — via nvidia-smi `GpuSampler`, not RAPL

Outputs:

- ✅ Latency heatmap: kernel size vs layer depth — RTX 4090 only
- [ ] Speedup ratio: (Conv 5×5 time) / (Conv 3×3 time), RTX 4060 vs RTX 4090 — no RTX 4060 data
- [ ] Winograd feasibility threshold: break-even point for reordering overhead, per GPU — not formally computed
- ✅ CPU INT8 latency ranking (identify bottleneck layers)
- [ ] Cross-GPU comparison: does small-kernel efficiency hold on compute-rich hardware (RTX 4090), or only on bandwidth-limited hardware (RTX 4060)?
- ✅ Revised efficiency recommendations based on empirical data — H1–H4 verdicts + Limitations section in the Phase 6 notebook

---

## Phase 7 — Detection & Segmentation Kernel Study ✅ (detection done, segmentation infrastructure-only)

**Status:** Detection is trained and evaluated end-to-end (FP32 → QAT → INT8) on PASCAL VOC with
an SSD head over 3 backbones. Segmentation has data-loading + trainer scaffolding built
(`create_voc_segmentation_loaders`, `docs/logs/PHASE7_LOG.md` Stage 6) but no actual segmentation
training run yet — "Full segmentation if detection is stable" is still an open follow-on per that
log. CLI: `scripts/train_det_seg.py`. Results: `outputs/pcad/phase_7_detection_segmentation/`. Analysis
joining detection to Phase 3 classification: `notebooks/phase_7_detection_segmentation/`, `docs/plans/PHASE7_PLAN.md`,
`docs/logs/PHASE7_LOG.md`, `docs/logs/PHASE7_QUICKSTART.md`, `docs/logs/PHASE7_MULTINODE.md`.

Extend the kernel-restriction findings (Phases 2–3) to object detection and semantic segmentation, testing whether the accuracy/efficiency trade-off observed in classification holds for denser prediction tasks. Directly addresses the research objective's detection/segmentation scope, which Phases 1–6 (classification only) do not cover.

Models: reuse Phase 3's Pareto-optimal backbones (Bottleneck, Fire) as feature extractors, paired with a lightweight detection head (e.g., SSD-lite/YOLO-tiny) and segmentation head (e.g., small U-Net/DeepLab-lite decoder). Compare against a large-kernel baseline backbone (AlexNetTV or VGGStyle).

- ✅ Pick a detection/segmentation dataset compatible with small-scale training — PASCAL VOC (2007+2012 detection, 2012 segmentation)
- ✅ FP32 training (backbone + head) — detection, 3 backbones (Bottleneck, Fire, AlexNetTV)
- ✅ QAT fine-tuning — detection
- ✅ INT8 conversion — detection
- ✅ FP32 vs INT8 evaluation (mAP for detection) — segmentation mIoU not yet run
- ✅ Compare small-kernel vs large-kernel backbones on mAP, latency, and model size
- ✅ Quantization robustness comparison (does the QAT-stability ranking from Phase 3 transfer to detection heads?) — H1–H4 in `notebooks/phase_7_detection_segmentation/phase7_results_analysis.ipynb`
- ✅ Determine whether the classification kernel-size trade-off transfers to dense prediction tasks — detection only; segmentation still open

---

## Phase 8 — Efficient Vision Transformers & Hybrid Attention Architectures ✅ (done)

Explore whether attention-based models can match or exceed CNN efficiency within Winograd constraints. Investigate local-attention Vision Transformers as an alternative paradigm to small-kernel CNNs.

**Status:** All 7 models trained, results in (see `docs/plans/BEST_MODELS.md`'s Phase 8 section). FP32 accuracy for the 5 CLI-trained models was corrected 2026-08-29 after a `Trainer.fit()` checkpoint-restore bug (see `ml/trainer.py`, `scripts/oneoff/backfill_best_epoch_eval.py`); `vit_tiny`/`deit_tiny` were unaffected. Hypotheses H1–H5 and the D6 QAT-for-attention revision are tracked in `docs/plans/PHASE8_PLAN.md` / `docs/logs/PHASE8_LOG.md`, not here.

Models:

- ✅ Vision Transformer (ViT-Tiny)
- ✅ DeiT-Tiny (Knowledge-distilled ViT, H4)
- ✅ Hybrid CNN-Transformer (small-kernel CNN stem + local transformer blocks, H2)
- ✅ Swin-style local-window variants: `swin_pico_{w2,w4,w8}` (H1 window sweep), `swin_pico_poolmixer` (H5)

For each variant:

- ✅ FP32 training
- ✅ QAT fine-tuning
- ✅ INT8 conversion
- ✅ FP32 vs INT8 evaluation
- ✅ Compare accuracy, latency, model size, and quantization robustness vs Phase 5–6 CNNs
- ✅ Assess Winograd deployment feasibility (attention ops, memory layout) — H5 confirmed (no Winograd trigger), but not attention-specific: no model has a stride-1 3×3 conv, the only structure that triggers `F(2×2,3×3)`
- ✅ Determine whether attention can substitute for large receptive fields in resource-constrained inference — mixed: `deit_tiny` (46.38%) is competitive with `VGGStyle` at similar size but 5–7× larger than Pareto-optimal compensation CNNs

---

## Phase 9 — SqueezeNet-Style Bypass Ablation + Structured Compression ✅ (Tasks 1–3)

Isolates whether Phase 4's `AlexNetFinalFireResidual` accuracy gain over Phase 3's `AlexNetFire`
comes from the residual bypass alone, or requires its stem change too — the two were previously
changed simultaneously, so the gain couldn't be attributed. Separately measures structured
(channel-level, Winograd-safe) pruning and weight-compression headroom beyond plain gzip. Full
plan: `docs/plans/PHASE9_PLAN.md`.

- ✅ **Task 1 — Bypass ablation:** `AlexNetFireBypass` (Fire + identity shortcut only, no stem
  change) trained and compared against `AlexNetFire` and `AlexNetFinalFireResidual`. **Result:
  bypass alone accounts for ~55% of Phase 4's full gain.** Runs:
  `outputs/pcad/phase_9_bypass_ablation/`, results: the run's own
  per-model summary JSON, `outputs/pcad/phase_9_bypass_ablation/fire_bypass_large_scale/alexnet_fire_bypass/results/alexnet_fire_bypass_summary.json`
  (the `results_phase_9_fire_bypass*.csv` aggregates were git-ignored and removed by a later
  repo cleanup; the JSON carries the same numbers and is tracked).
- ✅ **Task 2 — Structured channel pruning** (`scripts/phase9/prune_channels.py`): prunes
  `_AlexBottleneck`'s internal squeeze width. Verified against the real PCAD-trained checkpoint at
  ratio 0.4: params 385,000 → 207,399 (53.9% reduction), forward pass OK, every remaining conv
  stays `groups=1`. Accuracy collapses without fine-tuning (top1=0.50%), as expected — a
  fine-tuning loop to recover accuracy is out of scope for this phase.
- ✅ **Task 3 — Compression measurement** (`scripts/phase9/measure_compression.py`): compares nominal
  INT8 vs Shannon-entropy vs k-means weight-clustering (16/32/64 clusters) bits/weight. Full table
  for `alexnet_fire`: INT8 nominal 8.00 bits/weight (0.489 MB) vs. entropy 7.19 (0.440 MB) vs.
  k-means k=16/32/64 at 4/5/6 bits (0.245/0.306/0.367 MB).

---

## Phase 11 — Kernel size comparison (all 152 runs done, 2026-10-30)

- ✅ FC + BN column at 3 seeds (2026-11-16 -> 2026-11-22, plan front A): the 4 kernels' `..._map8_fcdrop_bn` in `phase_11_kernel_head_bn_seed43/44` (8 runs): seed 43 synced 2026-11-18, seed 44 (838388-838391) 2026-11-22; 2x2 - 3x3 -5.03 FP32 / -4.80 INT8 over 3 seeds (same sign in 3 of 3), 2x2 - 11-5-3 -6.56; the AlexNet-with-BN noise band moved to 0.79 FP32 / 0.85 INT8; analyses, figures and indexes rerun (PHASE11_LOG "FC + BN column: seed 44 in"). 
- ✅ Article with the FC + BN column at 3 seeds (2026-11-22): `sec:controles` (2x2 w150 2,66 under / 3x3 w67 1,90 over, 3 seeds), `tab:grade` FC column at 3 seeds, the "6,5" -> 6,6 (abstract, `sec:geometria`, conclusion), `tab:ruido` (AlexNet and VGG16 merged: ±0,8 / ±0,5), the bands cited in the text (±0,7 -> ±0,8, ±0,4 -> ±0,5 / ±0,46), the "uma seed só" limitation dropped, `tab:blocos` (+8), the unmarked INT8 runs 126 -> 140 (166 runs - 26 marked; the 126 dated from 152 runs on 2026-11-14 and had not followed the 6 FC controls + FC + BN seeds), RTX 4090 97 -> 105 (from `provenance_history`). Phase 13 analyses rerun for the new band (figures 01 / 02 / bottleneck_fire redrawn; the pair counts above the band unchanged). Front C's why-paragraph was not touched: it lives in PHASE11_LOG only.
- ✅ FC capacity control (`phase_11_kernel_controls_fc` + `_seed43` / `_seed44`, k2x2 fcdrop_bn w150 and k3x3 fcdrop_bn w67): **6 of 6 synced**
  (the last, s44 2x2 w150 836331, on 2026-11-17; PHASE11_LOG "2026-11-16" and "2026-11-17"). With FC the 2x2 loses by the kernel: 2x2 w150
  48.02 (3 seeds) vs 3x3 50.75, 3x3 w67 47.55 (3 seeds) vs 2x2 45.68. Article (3-seed mean, no `\pendente`, counts 158 / 299), analyses done.

Status: `results/phase_11_geometry_analysis/design_status.csv`; findings: `docs/plans/BEST_MODELS.md` "Cross-phase synthesis",
`docs/logs/PHASE11_LOG.md` "Progress ...".

- ✅ All 152 runs are on the laptop (tracked provenance files + the gitignored logs figures 18 / 19 / 29 read), `scripts/phase11/*` figures rerun and `results/runs_index.csv` rebuilt (2026-10-30). Dropped: `aggregate_results` per `phase_11_<block>` (it would only duplicate `analyze_geometry`'s `all_runs.csv`; nothing reads `results/<exp>/*_final_comparison.csv`) and regenerating figure 22 (its 9 seed-42 cells have not changed since it was drawn on 2026-10-26).
- ✅ (2026-11-28) The 26 flat `outputs/pcad/phase_11_*` dirs grouped as `outputs/<runtime>/phase_11/<experiment>/<model>/` (the experiment dir keeps its full slug): `ml/runtime.py:experiment_dir` is the one rule (`make_model_runs`, `aggregate_results`, `analyze_geometry.load` / `healthy_run`), `.gitignore`'s VGG16 FC-head pattern followed, `git mv --sparse` on the laptop (2145 renames, the 156 sparse-hidden `qat_*.pth.gz` kept hidden) and the gitignored `*.pth` / logs moved on PCAD after its pull. `archive_adamw_recipe/` stays flat. PHASE11_LOG "Run dirs grouped under phase_11/".
- ✅ Pilot 828512/828513/828514 ran with `tupi,beagle` eligibility: figure 17 compares latency within one machine only (it names the machines it leaves out), and INT8 accuracy is machine-independent on qnnpack.

## Phase 12 — Robustness (39 of 39 runs done, 2026-10-31)

- ✅ VGG16's fine-tune at lr 1e-4 (job 834496, the last Phase 12 run) synced and figure 02 rerun (2026-10-31): 62.87 FP32, under lr 1e-3's 67.27 like every other net.
- ✅ Pretrained MobileNetV2 trips `MIN_QAT_INT8_AGREEMENT` (0.90) in all 3 runs and, fine-tuned, loses 1.2-1.5 pp FP32 -> INT8, present from QAT epoch 1 and not recovered by the 10-epoch QAT at 1/100 of the lr. Decided 2026-10-30: recorded only; guard and recipe unchanged (PHASE11_LOG "Progress 2026-10-30").
- ✅ (2026-11-30) Why: `scripts/phase12/mobilenetv2_int8.py` (PHASE11_LOG "Pretrained MobileNetV2 under the INT8 guard: why"). The rebuild reproduces each run exactly; the functional GAP is not the cause (requantized, the agreement does not move); from block 8 the pretrained runs' activations use 2-7 INT8 steps (the scratch twin 10-27): per-tensor scales stretched by rare peaks, so the one-step QAT / INT8 rounding differences add up (the INT8 logits differ from the QAT ones by 15-16 % of their RMS, vs 9 % for the from-scratch twin). Article updated. Not tested: a QAT with percentile observers / clipping.
- ✅ (2026-11-30 -> 2026-12-01) The clipping test: QAT redone with activation ranges from the 99.9 / 99.99th percentile instead of the max, on the 3 pretrained runs + the scratch twin (8 QAT-only runs, `phase_12_qat_clip_*`, PCAD 842099-842106, synced 2026-12-01). Both percentiles work by the rule fixed beforehand: the 3 pass the guard (0.939-0.974) with INT8 at or above the source's (p99.99: 61.23 / 62.15 / 52.10), the twin holds (47.92 at p99.99; 47.38, on the limit, at p99.9); `mobilenetv2_int8 --runs` confirms the mechanism (blocks 8-14 use 3-8x more steps, logits' difference 15-16 % -> 4-7 %). PHASE11_LOG "QAT with clipped activation ranges: result"; article (`sec:int8`, limitations, future work, `tab:blocos` 364), BEST_MODELS item 5.
- ✅ (2026-12-01) Decided (user): the canonical MobileNetV2 runs stay the originals, on the one QAT recipe every net shares; the clipped QAT is a separate test (`phase_12_qat_clip_*`), reported as such and never mixed into tables, figures or rankings.

## Phase 13 — Hybrids (18 of 18 runs at seed 42, 2026-11-04; seeds 43 / 44: 8 of 8 synced 2026-11-07, + `k11-2residual` 2 of 2 2026-11-16; `docs/logs/PHASE13_LOG.md`)

- ✅ All 18 cells at seed 42 (best FP32 `k2x2residual` stride 1, 60.75; best INT8 `k11-2residual` stride 1, 60.85, then `k2x2stacked` stride 1, 60.79; the top four within ±0.7 -- corrected 2026-11-11, the article review). nyx's loan (2026-10-31..11-02) finished 4 of them; `ssh nyx` still times out.
- ✅ Seeds 43 / 44, 2×2 side, synced 2026-11-06: `k2x2residual` s43 + s44, `k2x2stacked` s43; 3×3 side: `k3x3stacked` s43, `k3x3residual` s44. Tables and figure 01 regenerated.
- ✅ The last three seed runs (`k2x2stacked` s44, `k3x3residual` s43, `k3x3stacked` s44) synced 2026-11-07, tables / figure 01 regenerated, PHASE13_LOG "all eight seed runs are in".
- ✅ Stage B (`phase_13_bottleneck_fire`, PHASE13_LOG "Stage B"): Bottleneck / Fire units x one / two per stage x 3x3 / 2x2 at stride 1, 8 cells, 7 new runs (`k3x3fire` = `alexnet_fire`, read). **7 of 7 synced** (2026-11-11 / 11-12 / 11-13, the last `k3x3bottleneck` 835674) + `outputs/pcad/aggregates/phase_13_bottleneck_fire_comparison.csv`; `bottleneck_fire` rerun, figure 01 complete (PHASE13_LOG "2026-11-13"). One unit per stage loses 1.7-3.6 pp everywhere; two per stage Fire keeps (2x2) or beats (3x3) the plain body.
- ✅ Seeds 43 / 44 of `k2x2firestacked` and `k3x3firestacked` (`phase_13_bottleneck_fire_seed43/44`), all 4 synced (the 3x3 pair 2026-11-16: Fire - plain +0.87 FP32 / +0.81 INT8 over 3 seeds, same sign in 3 of 3; article updated, PHASE13_LOG "2026-11-16"). History: `k2x2firestacked` 3 of 3 synced 2026-11-14 (s44 = 836101; Fire - plain body -0.66 FP32 / -1.06 INT8 over 3 seeds, same sign in all 3, PHASE13_LOG "2026-11-14"). Seeds 43 / 44 of `k3x3firestacked` (2026-11-12, user): s43 = 837758 (beagle, QAT, ends ~2026-11-14 11:30); s44 the last line of `~/queue_followups.txt`. When in: sync (+ `outputs/pcad/aggregates/phase_13_bottleneck_fire_seed43/44_comparison.csv`), rerun `bottleneck_fire` (`contrasts_by_seed.csv` picks them up). Then the article (`report/artigo_kernel/`, `sec:unidades` + Figure `fig:unidades`, which redraws itself with the seeds): the 2x2 Fire pair at 3 seeds is in (2026-11-14, total 288; the same day the whole text became running prose without bold run-in labels); left: the 3x3 pair's `\pendente`, `tab:blocos` (+N) and the total.
- ✅ Seeds 43 / 44 of `alexnet_k11-2residual_stride1_2pool2x2_map16_gap_bn`, synced 2026-11-16: 60.53 / 60.75 over 3 seeds, tied with the two all-2x2 nets (article, BEST_MODELS, PHASE13_LOG "2026-11-16"). History: (2026-11-11, the third net tied with the two best at seed 42;
  added to `phase_13_hybrids_seed43/44.yaml`), in `~/queue_followups.txt` (s43 = 836175). When in: sync, `scripts.phase13.hybrids`, the
  article's "As melhores redes", the "Poucas seeds" limitation, `docs/plans/BEST_MODELS.md`.
- The July deck (`presentation/2026-07_fases_1-4/`) covers Phases 1-4; the 2026-12-15 talk (moved from 2026-12-02; `presentation/2026-12_fases_11-14/slides.tex`, beamer, 17 pages; figures from `results/figures_generated_slides/`, `FIG_MEDIUM=slides` on the phase scripts, `scripts/slides.py`) presents the article's methodology and results without a per-phase breakdown. The Narrativa / `proximos` slide are not in this repo -- update those where they live.

## Phase 14 — Winograd numerics on the one recipe (`docs/logs/PHASE14_LOG.md`)

- ✅ Canary: the 3 arms of `alexnet_k3x3_stride4...` (F23 / F43 / F63) done and synced 2026-11-06: 35.32 / 32.00 / 21.05 test top-1 (cell's FP32 31.52, INT8 35.08).
- ✅ 14 FP32 (`phase_14_winograd_fp32`, 500 ep, no early stop): all done and synced 2026-11-07 (37.86-61.85 test top-1).
- ✅ 48 of 48 arms (16 nets × F23 / F43 / F63) done on PCAD by 2026-11-09 01:16 and synced; `winograd_numerics` run: median arm − FP32 on the test set F23 −0.16 (n = 16, −0.69..+3.79), F43 −6.30 (−8.57..+0.47), F63 −40.09 (−59.84..−10.48) pp. F63: 6 deep nets at 0.4-0.6 %, repvgg 4.2 %, AlexNet-class 11-28 %, googlenet 48.5 %.
- ✅ 2026-11-09: the article's "2x2 ou 3x3?" paragraph rewritten on the 48-arm numbers (no `\pendente` left), future work and limitations updated, PDF rebuilt; `budget_unico` / `wino_f*_pack` archived (`outputs/{pcad,local}/archive_winograd_old_recipe/`).
- ✅ 2026-11-10: PCAD pulled main (`4c114ce`; 405 untracked `phase_14_winograd_*_pack` files cmp-identical to the checkout, 3 aggregate CSVs identical) and the 75 gitignored checkpoints of `budget_unico` (+ its logs and the PCAD-only `vgg13_fpga_broken_novbn_20260914`) were moved to `outputs/pcad/archive_winograd_old_recipe/`; `wino_f*_pack` had none.
- ✅ 2026-11-11: `f63_collapse` on `vgg13_fpga` (compounds like resnet18, stays at chance) and `googlenet_fpga` (does not compound, recovers to 48.5 %): `results/phase_14_winograd_numerics/f63_collapse_<net>.json`, article paragraph updated (PHASE14_LOG 2026-11-11).
- ✅ Calibrated scales on every net (2026-11-16 → 2026-11-22; `phase_14_winograd_f43c_pack` new with `hw_params: f43v3`, `phase_14_winograd_f63c_pack` widened to the 16 nets): 31 arms done on PCAD, synced, aggregates and `scripts.phase14.winograd_numerics` / `build_runs_index` / `build_cross_phase_results` regenerated 2026-11-22. Medians (arm − FP32, 16 nets): F43c −0.83, F63c −4.58 (analytic F43 −6.30, F63 −40.09). PHASE14_LOG "2026-11-22".
- ✅ Article with the calibrated arms (2026-11-22): abstract, contribution bullet, methods (two extra arms per net), `tab:blocos` (Winograd 63 -> 94; total 299 -> 338), `sec:numerica` (F43c −0,8 / F63c −4,6, 16 nets, no collapse; figure caption), "2x2 ou 3x3?", limitations, conclusion, future work (the calibrated-scales item dropped for the open question of why the F63 error accumulates). PDF rebuilt (22 pp).
- ✅ Calibrated scales `f63c`: the `resnet18_fpga` arm (836205) synced 2026-11-16, 54.66 % (F63 default 0.56, F43 55.26, FP32 59.22); article (abstract, F(6,3) paragraph, "2x2 ou 3x3?", limitation, future work) and PHASE14_LOG updated. History: ✅ `f63_collapse --hw-params f63=f63c` on resnet18 / vgg13 / googlenet done and synced 2026-11-13 (epoch 0, first 1000 test images: new base 0.3 / 0.1 / 0.3 -> 23.7 / 16.4 / 38.1 %, no conv starves; PHASE14_LOG "2026-11-13"). Left: the `qat_wino` arm `phase_14_winograd_f63c_pack` (`resnet18_fpga`, job 836205, pending). Then the F(6,3) paragraph, the line "inutilizável sem recalibrar as escalas" and the limitation.
- ✅ (2026-11-24) Why the packed F(6,3) error compounds in resnet18 / vgg13 and not in googlenet (PHASE14_LOG "2026-11-23" / "2026-11-24"): F(6,3) convs in sequence with nothing between them that shrinks the error, and observers that follow it up; googlenet puts an exact 1x1 (x0.8) before each, and F(6,3) on every second conv, clean or 99.9th-percentile observers each stop the compounding (none takes resnet18 / vgg13 out of chance at epoch 0). 45 probe JSONs + R1 (code unchanged, exact) + R2 (draco1 = bali2, exact) in `results/phase_14_winograd_numerics/`, table `f63_probe_summary.csv`; seeds 0-2 bit-identical in 14 of 15 cells, the tracked JSONs differ by the machine (AVX2 vs AVX-only floats). Article `sec:numerica` and future work updated. ✅ (2026-11-28) The QAT arm with exact convs between the F(6,3) ones, `phase_14_winograd_f63_every2_pack` (PCAD 840409 / 840410, F(6,3) on every second conv, analytic scales, one seed): `resnet18_fpga` 44.51 %, `vgg13_fpga` 46.17 % (all-F63 0.56 / 0.48, f63c 54.66 / 53.78, FP32 59.22 / 58.37): the exact convs save both nets after QAT, but 7.6-10.2 pp under f63c; the arm halves the F(6,3) convs, so "chained" vs "how many" stays open (the article's future work). Synced, article (`sec:numerica`, "2x2 ou 3x3?", limitations, future work, `tab:blocos` 340), BEST_MODELS, the 2026-12-02 slides (PHASE14_LOG "2026-11-28"). ✅ (2026-11-29) `phase_14_winograd_f63_firsthalf_pack` (PCAD 841757 / 841758; every2's count of F(6,3) convs in a row, the first ceil(n/2) eligible): `resnet18_fpga` 50.90 %, `vgg13_fpga` 51.02 %, 6.39 / 4.85 pp above every2: by the rule fixed beforehand neither "chained" (< 5 %) nor "the count" (±2 pp), and in a row loses less, so the collapse needs F(6,3) on all convs; the arm also puts them all early, so "chained" vs "where" stays open (the article's future work). Synced, article (methods, `sec:numerica`, "2x2 ou 3x3?", limitations, future work, `tab:blocos` 342, abstract), BEST_MODELS, the slides, runs_index +4 (PHASE14_LOG "2026-11-29"). ✅ (2026-11-30) `f63_lasthalf` + the six-arm wave (14 runs, PCAD 841852-841886; `f63_firsthalf_f23rest`, `f63_laststage` / `f63_notlaststage`, `f63_every3`, `f43_firsthalf` / `f43_lasthalf`): count and position both matter -- resnet18 with F(6,3) in the 2nd half 38.65 % vs 50.90 % in the 1st (vgg13 48.97 vs 51.02, borderline); vgg13 with all but the last stage 4.00 %; every3 beats every2; F(2,3) in the rest and the F(4,3) halves show no resolvable effect. One seed. Synced, figure 02 redone, article (356 runs), BEST_MODELS, slides, runs_index +28 (PHASE14_LOG "2026-11-30"). Open, not planned: why resnet18's late F(6,3) convs cost more, and more seeds (the article's future work).

- ✅ (2026-12-02, all three below done) (2026-11-30, user: the article's future work; plan PHASE14_LOG "2026-11-30 (later)") Three fronts:
  1. ✅ (2026-12-01, PHASE14_LOG "seeds in": resnet18 the second half costs more, -13.65 pp over 3 seeds, same sign in 3 of 3;
     vgg13 a position effect under 2 pp, -1.07; synced, figure 02, article 376 runs, BEST_MODELS, slides, runs_index +12)
     **Seeds 43 / 44 of the halves**, end to end: `phase_14_winograd_fp32_seed43/44` (resnet18_fpga, vgg13_fpga; 4 FP32, ~4.3 h each
     on a 4090), then `phase_14_winograd_f63_{firsthalf,lasthalf}_pack_seed43/44` (8 QATs, each on its same-seed FP32, copied in as
     the yaml header says). `winograd_numerics` reads them (`placement.csv` column `seed`, figure 02 bar = mean, a tick per seed).
  2. ✅ (2026-11-30, PHASE14_LOG "probes in": not the map size; the late convs err more alone and QAT corrects them less) **Why resnet18's late F(6,3) convs cost more**: `f63_collapse --wino-on firsthalf|lasthalf` at epoch 0, the same at
     `--img-size 128` (maps x2, channels the same), and `--qat-ckpt` on the two arms' trained checkpoints (PCAD, CPU, QOS short).
  3. ✅ (2026-12-02, PHASE14_LOG "throughput in": on the layers all three run, F(2,3) fastest in 11 of 16 nets, F(4,3) in 5;
     article `sec:hardware`) **Simulated throughput at 64 px** in the sibling Winograd-FPGA repo (`run_net_gate.py` + xsim on Hestia, f23 / f43v3 / f63c x
     16 nets, Fmax from `vivado224/`), into `results/phase_14_winograd_numerics/throughput_64px.csv`.
     (2026-12-01) Stopped at its first cell: the 66 px input row is 3 words, the RTL needs a power of 2. Fix committed in the
     sibling (1168df59, `run_net_gate --pad-wpr`: the row padded to 4 words); checked in xsim (66 px layers bit-exact, 34 px cycles
     unchanged) and the cron resumed 2026-12-01 16:58; 48 of 48 bit-exact 2026-12-02 04:36. PHASE14_LOG 2026-12-01.

## After Phase 13 (in this order; user, 2026-10-30)

1. ✅ (decided 2026-11-06, closed 2026-11-30) `exclude: tupi4` in `configs/slurm/tupi_4090.yaml` / `tupi_beagle.yaml`: **keep it (decision 2026-11-06).** Over every user's jobs of >= 30 min since 2026-10-01, tupi4 lost 10 of 126 to a signal vs 9 of 903 elsewhere, and the i9 nodes (tupi3-6) 19 of 678 vs 0 of 351 on the Xeons (PHASE13_LOG "2026-11-06"). Drop it only after the GPPD admin checks the node (dmesg/MCE, BIOS microcode, memtest) or several long real runs finish there. Open: ask the admin about tupi4 (and tupi3 / tupi5); a short stress job on tupi4 with tupi5/6 as control, if wanted (a submission: needs the user's go).
2. ✅ (2026-11-17: all 152 measured on RTX 4090 / i9-14900KF and synced -- `mobilenetv2`, 838021, failed the 0.90 guard as expected after writing its summary; figure 17 in the article as `fig:latencia`; PHASE11_LOG "2026-11-17") Re-evaluate the 152 Phase 11 cells on one machine type so latency compares across cells (docs/REFERENCE.md "Running": tupi3-6). Resubmitting a finished run only re-evaluates it. **Postponed (user, 2026-11-06)** until the more important runs (Phase 13 seeds, Phase 14) are done; the 2-cell pilot (one beagle-trained, one nyx-trained cell) **ran 2026-11-10** (835989 / 835990, tupi6, 3.5-4 min each in QOS `short`; accuracy unchanged, latency only; synced 2026-11-11, PHASE11_LOG "Re-evaluation pilot"). **The other 150 queued 2026-11-11; 117 done 2026-11-16 (`mobilenetv2` FAILED the 0.90 guard as expected, no signal death)** (`~/queue_phase11_reeval.txt`, `--slurm tupi36`, QOS `short`): the feeder waits until no normal-QOS training job is pending (Stage B started), then feeds 8 at a time; log `~/queue_phase11_reeval.log`. When done: check `sacct` for signal deaths (rerun those), sync the 152 run dirs, regenerate figure 17. tupi3-6 are the nodes with crashes: a re-evaluation killed by a signal is rerun, never resumed.
3. ~~Report (`report/ic_report/ic_report.tex`): an Eixo 8 for Phases 11-13~~ -- **dropped (user, 2026-11-07): `ic_report.tex` is not changed with the Phase 11-14 data**; those results go to the article (`report/artigo_kernel/artigo_kernel.tex`, branch `docs/article-phases-11-13`) only.
4. ✅ (2026-11-24) Hestia's `~/dnn_study_backup` (286 GB): `outputs/` (283 GB) checked against PCAD by path + size (2026-11-23) and by md5 (PCAD job 840196 + a local `xargs md5sum`): of the 3889 files with a PCAD counterpart, 3580 md5-identical, 304 `.gz` differing only in gzip's header time (same CRC32 + size), 5 October versions of files PCAD and git hold in their 2026-11-17 one-machine re-evaluation (2355437); the other 545 were older versions of logs / json / npz. **`outputs/` deleted with the user's OK** (disk 90 % -> 57 %). `laptop_only/` (git bundles of the pre-2026-11-10 history, `wandb_staging_20260624`, 16 offline wandb runs) exists nowhere else: kept.

## Papers

- ✅ (2026-12-06: three drafts written and pushed -- `report/paper_kernel_cost/` 9 pp, `report/paper_recovery/` 8 pp,
  `report/paper_winograd_fpga/` 7 pp; 2026-12-07: checked against the data, the code and the logs, every macro rebuilt equal,
  text fixed in 25c8acb / d0fb95d; PAPERS_PLAN "Estado (2026-12-07)", PHASE14_LOG "2026-12-07"). Left, not ours: paper 2's
  four `\TODO` for the accelerator group (author order, their OK on the datapath subsection, the fmax: both clock conventions now
  in the text, PHASE14_LOG "2026-12-14"; left for them: does F(4,3) close above 193 MHz, which builds the final ISCAS reports;
  their funding). Open for the user: the authors' email (the papers and the group's ISCAS paper write `rassouza@`, the long
  article `rafael.souza@inf.ufrgs.br`). The long article got the same fixes on 2026-12-07 (PHASE14_LOG "2026-12-07").
  (decided by the user 2026-12-03) Split the project into three ~8-10 page papers, reusing `report/ic_report/`
  and the rest of the project where it does not depend on the old protocol (PAPERS_PLAN "O que se aproveita"), in this order: 1. the cost of
  restricting the kernel (Phases 11 + 12, ready); 2. packed Winograd on the FPGA, accuracy and throughput per tile (Phase 14, ready:
  the su / ranked arms came in 2026-12-03); 3. recovering the loss with small kernels (Phase 13 + families + Phase 15, ready: the family seeds and
  the 12 KD runs came in 2026-12-06). Rationale, what each takes and what stays out: `docs/plans/PAPERS_PLAN.md`.
- ✅ (2026-12-13) Content review of the three papers, no new runs (45186c9 and the follow-up): engine multiplications, kernel
  Table III in place of the Winograd-share figure, the FC width controls in kernel Fig. 6, placement qualified as worst-case
  only, one label per MACs row in recovery Figs. 3 / 5; slides updated the same day. PAPERS_PLAN "Revisão de 2026-12-13".
  Page cuts wait for a venue (user).
- ✅ (2026-12-19) Papers and the long article brought up to the synced runs (559 runs, 30 pp; Phase 16 waits for its
  128-px seeds). The 2026-12-15 slides are frozen (presented). PHASE14_LOG "2026-12-19 (papers + long article)".

## Runs for the papers' stated limitations (planned and submitted 2026-12-11, user)

Each rule is in its log, fixed before any number. Wave 1 ~250–290 GPU-h; then Phase 16 seeds 43 / 44 (~270–380 GPU-h).

- [x] FC penalty under other lrs and on CIFAR-100: AlexNet FC + Dropout + BN cells in `phase_12_lr_{half,double}` (6) and
  `phase_12_cifar100{,_seed43,_seed44}` (9, `_fcdrop_bn_in32`); PHASE11_LOG "FC penalty under the robustness conditions".
  Done 2026-12-13: recurs and the FC aggravates it in all three scenarios (3x3 - 2x2 with FC: lr 0.005 5.04, lr 0.02 4.94,
  CIFAR-100 4.00 pp FP32). paper_kernel_cost, its EN Fig. 4 and the slides' FC bullet updated the same day, the linear probe
  included.
- [x] Why the 2x2 body generalizes worse with FC: `scripts/phase15/probe.py`, a linear probe on the 12 frozen bodies (one PCAD GPU
  job); PHASE15_LOG "2026-12-11". Done 2026-12-11: the deficit is in the body's features (pooled-probe gap 6.10 pp FC-trained
  vs 1.41 GAP-trained, 3/3 seeds); in paper_kernel_cost since 2026-12-13 (the frozen article stays without it).
- [ ] Resolution: `phase_16_resolution_in{64,128}` (Tiny's 200 classes rebuilt from ImageNet, `scripts/phase16/export_imagenet200.py`
  first, a CPU job; 7 nets x 2 sides, seed 42, then 43 / 44); `docs/logs/PHASE16_LOG.md`.
  Seed 42: 14 of 14 synced 2026-12-16, `scripts.phase16.resolution` run; one seed, no rule read (PHASE16_LOG "2026-12-16").
  Seeds 43 / 44 submitted 2026-12-16 (64 px 845564-845577, QOS short / beagle; 128 px through `~/queue_wave2_normal.txt`'s
  feeder); the rule reads at 3 seeds (PHASE16_LOG "2026-12-16").
  2026-12-23: `k3x3stacked` 64 px seed 44 had been scored on the wrong dataset; re-evaluation 847085 (PHASE16_LOG).
- [x] KD at T = 2 / 8: `phase_15_kd_soft_t{2,8}` (4 runs, seed 42); PHASE15_LOG "2026-12-11". Done 2026-12-12: gap closed
  1.99 / 2.02 pp vs T = 4's 2.90 at seed 42, so T = 4 stands, no seeds 43 / 44; in paper_recovery's limitations.
  2026-12-16: seeds 43 / 44 queued anyway (user), descriptive only: `phase_15_kd_soft_t{2,8}_seed{43,44}` (8 runs).
- [x] Seeds 43 / 44 of the ranked F(6,3) arm, `phase_14_winograd_f63_ranked_pack_seed{43,44}` (4 QATs; 2026-12-16, user;
  beyond its rule, descriptive only). 2026-12-19: in; ranked - first half -1.1 / -2.2 pp over three seeds (resnet18 / vgg13).
- [x] Phase 13's stride-1 two-per-stage 3x3 net on the accelerator: `phase_14_winograd_{f23,f43c,f63c}_k3x3stacked_pack` (3 QATs,
  FP32 copied from `phase_13_hybrids`); PHASE14_LOG "2026-12-11". Done 2026-12-13: +0.18 / +0.19 / -2.15 pp (f23 / f43c / f63c),
  the same cost as its stride-2 twin with F(2,3), less with the calibrated larger tiles; in paper_winograd_fpga and paper_recovery.

## Wave 2 for the papers' limitations (planned 2026-12-13, user)

Rules in the logs, fixed before any number; ~150 GPU-h now, plus Phase 16 seeds 43 / 44 above once seed 42 is in.

- [x] Placement with the netlist's calibrated scales: `phase_14_winograd_f63c_{firsthalf,lasthalf}_pack{,_seed43,_seed44}` and
  `phase_14_winograd_f63c_pack_seed{43,44}` (16 QATs, resnet18_fpga / vgg13_fpga); PHASE14_LOG "2026-12-13". Done 2026-12-15:
  resnet18 a position effect under 2 pp (the second half now costs less), vgg13 none resolvable; either half -2 to -3 pp
  (PHASE14_LOG "2026-12-15"); in paper_winograd_fpga since 2026-12-16.
- [ ] Soft KD on the GAP + BN cells: `phase_15_kd_soft_gap{,_seed43,_seed44}` (6 runs); PHASE15_LOG "2026-12-13".
  2026-12-15: queued (845040-45, QOS normal behind the short Phase 14 arms).
- [ ] Seeds 43 / 44 of single-seed claims: `phase_11_stacked_seed43/44` (8), the 5x5 FC net in `phase_11_kernel_controls_seed43/44`
  (2), VGG16 FC without Dropout in `phase_11_vgg_kernel_head_seed43/44` (4), two Bottleneck units per stage in
  `phase_13_bottleneck_fire_seed43/44` (4); PHASE11_LOG / PHASE13_LOG "2026-12-13".

## Wave 3 for the papers' limitations (prepared and submitted 2026-12-14, user)

Rules in the logs before any number. `~/wave3_chain.sh` on PCAD: gates 845054 (bnfold) and 845053 (f32), teacher 845052; the seeds wait for the B1 rule.

- [x] Seeds of f23 and B1 (rule met 2026-12-14, median 0.14 pp): `phase_14_winograd_{f23_pack,f23_nopack}_seed{43,44}` (8 QATs,
  resnet18_fpga / vgg13_fpga). Done 2026-12-15: f23 within -0.54 .. +0.25 pp at every seed; B1 at 16/16 median -0.04 pp.
- [ ] BN folded into the weights: `phase_14_winograd_{f23,f43c,f63c}_bnfold_pack`, `f23_nopack_bnfold` (56 QATs, 14 nets,
  bridge `_m7`); PHASE14_LOG "2026-12-14 (wave 3)". 2026-12-16: 50 of 56 synced; f23 (-0.20 pp) and f43c (-0.54) read,
  f63c 13/14 (-4.14 so far) and f23_nopack_bnfold 9/14 wait; **then** paper_winograd_fpga's scope ("BatchNorm left in FP32").
  2026-12-19: 56/56; medians -0.20 / -0.54 / -4.75 pp (f23 / f43c / f63c), unpacked -0.03; in the paper's scope.
- [x] F(3,2) for the 2x2 nets: `phase_14_winograd_f32_{pack,nopack}` (8 QATs, bridge `~/winograd_bridge_f32` from sibling
  9610a4d2). Done 2026-12-15, rule met: the 2x2 mode costs what F(2,3) costs (arm - FP32 median -0.26 pp, saving 1.8x); in the
  slides (table, escada) and, 2026-12-16, paper_winograd_fpga (with the B1 packing and the f23 / f63c seeds) and
  paper_recovery's limitations.
- [ ] KD alpha 0.5 and a teacher without label smoothing: `phase_15_kd_soft_a05`, `phase_15_teacher_nols` ->
  `phase_15_kd_soft_nolsteacher` (5 runs of 500 epochs, QOS normal); PHASE15_LOG "2026-12-14 (wave 3)".
  2026-12-23: the teacher is in (48.90 FP32, 1.85 pp under the recipe's); the four students are queued.

## Mixed 2x2 / 3x3 nets (prepared 2026-12-16, user: "prepare todos os 4")

Rules in the logs before any number (PHASE11 / 13 / 14_LOG "2026-12-16").

- [x] Winograd on a net with both kernels: `phase_14_winograd_f23f32_pack` (4 QATs: kalt3-2 and its 3x3 twins, map8 GAP / FC,
  F(2,3) on the 3x3 convs + F(3,2) on the 2x2 ones, bridge `_f32`). 2026-12-19: in; arm - FP32 kalt3-2 GAP / FC -0.76 / -0.72,
  3x3 -0.12 / -0.11 pp (one seed, PHASE14_LOG).
- [ ] Seeds 43 / 44 of the single-seed alternating cells (14 runs): VGG16 kalt3-2 GAP / FC, the four multi-2x2-block VGG16
  patterns, ResNet-18 kalt3-2 (added to `phase_11_{vgg_kernel_head,vgg_kernel_blocks,resnet_kernel_stem}_seed{43,44}`).
  2026-12-23: 10 of 14 in, three cells read (PHASE11_LOG); left: seed 44 of VGG16 kalt3-2 FC and of three block patterns, then
  `scripts.papers.macros --build --paper kernel` (the VGG16 noise band moves with them).
- [x] `phase_13_mixed_kernels(_seed43/44)` (15 runs): AlexNet kalt2-3 GAP / FC, a 3x3 and a 2x2 per stage (kalt3-2stacked /
  kalt2-3stacked, stride 1), VGG16 kalt2-3 GAP. 2026-12-23: in; 3x3 first wins (by 0.7-3.4 pp), a mixed stage ties 3x3 and stays
  1.4-1.8 pp below all-2x2 (PHASE13_LOG "2026-12-23"). Not in the papers.

## Unit hybrids (prepared 2026-12-19, user: "todas as ondas ... prioridade baixa, 3 seeds"; PHASE13_LOG "2026-12-19 (unit hybrids)")

- [ ] `phase_13_unit_hybrids(_seed43/44)` (39 runs, end of PCAD's `~/queue_wave2_normal.txt`): Fire / Bottleneck + skip at 3x3 / 2x2,
  the 3x3 + 2x2 stage in the residual / Fire / Bottleneck bodies, MBConv and depthwise-separable units at 3x3 / 2x2, MixConv on
  the stride-1 body and on Phase 11's 5-conv body. Gate: each unit type's first run past epoch 1. When in: sync, extend
  `scripts/phase13/bottleneck_fire.py` (`CELLS` / `CHANGES`), read the matched pairs by the log's rule.

## Wave 4 for the papers' limitations (prepared 2026-12-16, user: "faça todas"; PHASE14_LOG "2026-12-16 (wave 4)")

QAT-only, FP32 already on PCAD; rules in the log before any number.

- [x] F(3,2) seeds 43 / 44: `phase_14_winograd_f32_pack_seed{43,44}` (8 QATs, the four 2x2 nets, bridge `_f32`). 2026-12-19:
  rule A holds (3-seed means -0.61 .. +0.37 pp); papers drop "at one seed".
- [x] Phase 13's stride-1 3x3 net on the engine, seeds 43 / 44: `phase_14_winograd_{f23,f43c,f63c}_k3x3stacked_pack_seed{43,44}`
  (6 QATs, bridge `_m7`). 2026-12-19: rule B holds (means +0.36 / -0.07 / -2.46 pp).
- [x] The engine's own 64-px coverage: `phase_14_winograd_{f63c,f43c}_cover_pack` (7 QATs, `wino_on: cover`, the 6 / 1 nets
  with a map under the tile); then `scripts.phase14.winograd_numerics` -> `cover.csv`, paper_winograd_fpga's scope sentence.
  2026-12-19: 4 of 7 within 0.3 pp, 3 F(6,3) arms gain 0.8-1.3 pp -> Fig. 7 (09) draws them from the cover arm (rule C).

## Phase 17 — width scaling (prepared 2026-12-16, user; `docs/logs/PHASE17_LOG.md`)

- [ ] `phase_17_width_scaling(_seed43/44)` (24 runs): the AlexNet 64px GAP + BN ladder 33M -> 840M, 2x2 and 3x3 at equal MACs
  on every level, the alternating 3-2 at widths 0.67 / 1.5. Then `scripts.phase17.width_scaling` (figure 01 "O que um MAC
  compra?", rule in the log). 2026-12-23: 1 of 24 in.

## Phase 10 — Extended Architecture Search (Future)

Note: unrelated to `notebooks/phase_10_final_summary/` / `results/phase_10_final_summary/` (a completed cross-project rollup);
same number, two things -- the rollup got there first. Originally numbered "Phase 9", renumbered when Phase 9 (bypass ablation,
pruning, compression) was executed.

Status (2026-11-30, user): a list of ideas, never started as a phase. Several were done since, inside other phases;
`docs/plans/EFFICIENCY_IDEAS.md` (written before Phase 14) is the catalogue.

Done elsewhere:
- ✅ Winograd-aware training -- Phase 14's `qat_wino`: QAT with the accelerator's packed F(m,3) arithmetic in the loop, on Phase
  11's recipe, 16 nets x F23 / F43 / F63, the netlists' calibrated scales (f43c / f63c) and the placement arms (Winograd on part
  of the convs; `docs/logs/PHASE14_LOG.md`).
- ✅ Per-layer kernel-size choice, by hand: Phase 11 `phase_11_vgg_kernel_blocks` (9 one-kernel-per-block VGG16 patterns), Phase 13
  (11x11 conv1 + 2x2 body, two convs per stage); the tile size per conv: Phase 14's placement arms. No automated search.
- ✅ Distillation -- `ml/distillation_trainer.py` (Phase 8, H4: DeiT-tiny from the MobileNetV2 teacher, hard labels); never tried
  on the small-kernel CNNs.
- ✅ Binary / ternary weights, INT4 and mixed precision -- Phase 4.1, `ml/quantization_advanced.py` (fake-quant simulation).
- ✅ Structured (channel) pruning -- Phase 9.

Open, if wanted (none planned):
- ✅ (2026-12-03, PHASE14_LOG "2026-12-03": no arm past +2 pp over f63c, no wave 2 -- sucal +0.53 / -0.33, sushared +0.70 / -0.18
  (its shared su moved 1 bit at 4 of 64 positions), sulearned at chance (its per-conv su never left the analytic start at lr 1e-4);
  the F(6,3) cost left after f63c is not U's scale; figure 03, `su_arms.csv`, article) F(6,3) scales beyond the
  worst-case or the netlist's calibrated ones (extends Phase 14): `phase_14_winograd_f63_{sucal,sulearned,sushared}_pack`,
  resnet18 / vgg13 first (6 QATs); needs the sibling's `su_mode` commit on PCAD's bridge.
- ✅ (2026-12-03, same entry: ranked - firsthalf -0.96 / -3.57 pp, f23rest -1.30 / -0.42; no net past +2, no seeds 43 / 44, the
  front stops; figures 02 / 04, article) A search over which convs take F(6,3): the half with the least own error
  (`phase_14_winograd_f63_ranked{,_f23rest}_pack`, 4 QATs).
- ✅ (2026-12-06: 12 of 12 -- soft KD closes part of the 2x2 gap: gap closed +2.76 pp FP32 / +2.04 INT8 (3-seed means, 3 of 3
  positive; 5.03 -> 2.27 pp FP32), the distilled 2x2 (50.25 %) 0.44 pp under the undistilled 3x3; hard KD does nothing (-0.15 / -0.44,
  none resolvable); `scripts.phase15.distillation`, figure `phase_15_distillation/01`, article `sec:controles`;
  `docs/logs/PHASE15_LOG.md` "2026-12-06") Distillation on the 2x2 FC nets, soft and hard,
  with the 3x3 self-distillation control: `phase_15_kd_{soft,hard}{,_seed43,_seed44}` (12 runs, ~100-150 GPU-h).
- ✅ (2026-12-06: 6 of 6 -- the bypass helps, by little: FireBypass - Fire +0.62 / +0.81 / +0.78 pp FP32 (mean +0.74, INT8 +0.80),
  3 of 3 positive; FinalBottleneckResidual 55.93 FP32 (3-seed mean) vs FireBypass 55.39, so the best-accuracy-per-parameter pick
  holds; PHASE13_LOG "2026-12-06", article) Seeds 43 / 44 of FireBypass, Fire and FinalBottleneckResidual
  (`phase_13_families_seed43/44`, 6 runs, ~40 GPU-h, `--slurm tupi_beagle`, ahead of the KD runs not yet submitted): is the
  bypass's +0.6 pp real, and does the best-accuracy-per-parameter pick hold at 3 seeds?
- [ ] Lower priority, they change the recipe or have little to do with the kernel question: ghost modules, channel shuffle,
  Tucker / CP decomposition, Mixup / CutMix, self-distillation across QAT stages, N:M sparsity, soft weight-sharing.
- ~~NAS / evolutionary search over kernel / depth / width / attention~~ -- not planned: costly, and it breaks the one-recipe
  comparison; Phase 11's grid and Phase 14's placement arms answer most of it by hand.

### Deployment Fine-Tuning -- will not be done (user, 2026-11-30)

- ~~**Mobile:** TFLite export of AlexNetBottleneck / AlexNetFire, on-device latency~~
- ~~**Edge:** AlexNetSmallKernel's QAT drop (-9.89pp), per-channel / mixed-precision INT8~~ -- also out of date: the drop came from
  the old protocols; on Phase 11's one recipe INT8 costs almost nothing (weights are per-channel already).
- ~~**Server:** batch / throughput for MobileNetV2, distillation~~
- ~~**Format conversion:** ONNX, TensorRT, Core ML, ONNX-RT~~

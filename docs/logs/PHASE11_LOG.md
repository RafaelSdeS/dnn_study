# Phase 11 Implementation Log

Decision continuity across `/compact` boundaries. Append per finding.

---

## Run 1 — Kernel size sweep on PCAD (2026-09-13 → 2026-09-15) ✓

Submitted via `python -m scripts.cluster submit-sweep --experiment
phase_11_kernel_size_comparison --runtime pcad`, jobs 821242-821245 (AlexNets)
+ 821270-821271 (VGGs). All 5 models completed FP32 (500ep) + QAT (100ep),
no early stopping (`_protocols/no_patience.yaml`).

| Model | FP32 Top-1 | FP32 Top-5 | QAT Top-1 | QAT Top-5 | INT8 Top-1 | INT8 Top-5 |
|-------|-----------:|-----------:|----------:|----------:|-----------:|-----------:|
| alexnet_tv_scratch (orig. 11×11/5×5/3×3) | 27.51% | 52.28% | 23.55% | 46.46% | 22.91% | 46.72% |
| alexnet_tv_3x3 | 24.84% | 48.47% | 23.60% | 46.51% | 23.13% | 46.35% |
| alexnet_tv_2x2 | 23.93% | 46.26% | 22.50% | 44.90% | 22.03% | 44.64% |
| **vgg16_original** (native 3×3) | 47.71% | 70.22% | **0.50%** | **2.50%** | **0.50%** | **2.50%** |
| vgg16_2x2 | 54.26% | 75.96% | 49.03% | 69.09% | 48.29% | 67.73% |

Results aggregated to `results/phase_11_kernel_size_comparison/` and
`results/runs_index.csv` via `scripts/build_runs_index.py`. Renamed the
`vgg16` run dir/model slot to `vgg16_original` (both PCAD and local) once the
naming ambiguity with `vgg16_2x2` became confusing to read in tables.

## Finding — vgg16_original's QAT stage collapses to random-guess (2026-09-15)

**Symptom:** FP32 47.71% top-1 → QAT/INT8 0.50% (= 1/200, exactly random).
vgg16_2x2, same fuse map, same lr, same QAT schedule, degrades normally
(54.26% → 49.03%, a typical ~5pp QAT drop).

**Root-cause investigation** (PCAD job 821270 stderr,
`outputs/pcad/logs/phase_11_kernel_size_comparison/train.sbatch-821270.err`):

- QAT epoch 1 val_acc is *already* 0.50% — the model is broken before any
  fine-tuning happens, at the moment fake-quantization is enabled.
- Epochs 1-5 (observers still active) oscillate near-randomly; at epoch 6
  (`disable_observer_epoch: 5` in `configs/qat.yaml`) the loss locks to
  exactly `ln(200) = 5.2983` bit-for-bit for the remaining 94 epochs.
  `disable_observer` isn't the cause — it just freezes an already-broken
  state permanently (compare vgg16_2x2, which is *already climbing* by
  epoch 1 — 4.74% → 6.47% — and jumps to 31.70% the instant observers
  disable at epoch 6).
- No NaN/Inf in the logs — this is a silent quantization-range collapse,
  not a crash.
- Checked `BatchNorm.running_var` directly off the two FP32 `_best.pth`
  checkpoints (no forward pass needed): vgg16_original runs 2-12x hotter
  than vgg16_2x2 across nearly every conv stage, e.g. `features.18`
  216 vs 19.9, `features.21` 219 vs 18.9, `features.25` 275 vs 29.9; the
  final stage (`features.41`) hits running_var ~15,384 vs ~5,429.

**Hypothesis:** kernel_size=3 with `padding=1` on *every* one of the 13
conv layers (VGG16's native design, see `models/baselines.py:_vgg16_features`)
preserves spatial size at every stage with no padding-parity break, letting
activation variance compound layer-to-layer far more than the kernel_size=2
variant (which alternates 1/0 padding per stage). With INT8 fake-quant's
fixed ~256-level range, a BN-fused conv layer with this much activation
variance saturates almost every activation to the same quantization bin,
and with 13 such layers in series the information loss compounds into a
fully collapsed (uniform-output) network from the very first QAT forward
pass — well before any gradient step could plausibly cause it.

**Status:** not a code bug — this looks like a genuine numerical instability
in quantizing the native (unrestricted) VGG16 kernel size, arguably itself
a relevant Phase 11 finding (kernel restriction can be *required* for
quantizability, not just efficiency). Left as-is; not retrained.

**If revisited**, options in decreasing preference: (1) report the failure
as-is as a finding, (2) swap `MovingAverageMinMaxObserver` for
`HistogramObserver` in `ml/quantization.py`'s qconfig (more outlier-robust,
untested here), (3) retrain FP32 with stronger weight decay / lower BN
momentum to control activation variance, then redo QAT.

## Revisit — classifier fusion, a partial fix (2026-09-15)

Option (2) above was tried directly on PCAD (uncommitted `ml/quantization.py`
+ `ml/model_registrations.py` edit, `HistogramObserver` swap with
`quant_max=127`) and resubmitted as job 821600. It collapsed identically —
val_acc pinned at 0.49% from epoch 1, loss locked to `ln(200)` from epoch 6.
Cancelled. This ruled out the BN-running_var/observer-choice hypothesis:
no per-tensor affine observer, however chosen, can fix what turned out to be
a different layer entirely.

**Real root cause** (`outputs/pcad/.../vgg16_original/results/vgg16_layer_stats.json`):
`classifier.0` (`Linear(25088→4096)`, the first FC layer after the conv
stack — **not** a conv layer, so outside the BN-variance hypothesis) has a
genuinely heavy-tailed raw output: `p999 ≈ 27,153`, `p9999 ≈ 68,322`,
`max ≈ 115,465`. But `classifier.3`'s *input* — i.e. what's left after
`classifier.0 → ReLU → Dropout` — tops out at `0.49`. Nearly all of that
huge magnitude sits on units ReLU zeroes; only a small positive remainder
survives.

The bug: `classifier`'s `Linear→ReLU` was never fused for QAT (true for
*every* model in this codebase, `fuse_root_attr` only ever covers
`features`) — unlike the conv stack, which is always Conv-BN-ReLU fused.
So the fake-quant observer sat on the *raw pre-ReLU* Linear output, forced
to size an INT8 range around ±115k to cover values ReLU discards anyway,
crushing the real signal (~0–0.5 post-ReLU) into 0–1 quant levels. This is
a latent gap in every model's classifier, but only vgg16's classifier.0
output is extreme enough to actually collapse training; e.g. alexnet_tv's
classifier is equally unfused and trains fine.

**Fix, part 1 — necessary, not sufficient (see Revisit 2)** (`ml/quantization.py` `prepare_qat_model`/`build_qat_from_model`,
`ml/model_registrations.py`): added an optional `classifier_fuse_map`
registry field; when set, `classifier`'s Linear-ReLU pairs get fused
(`nniqat.LinearReLU`) same as the conv stack, moving the observer to the
post-ReLU value. Applied to both `vgg16` and `vgg16_2x2` (shared classifier
head, `CLASSIFIER_FUSE_MAP_VGG16 = [["0","1"], ["3","4"]]`; `classifier.6`
has no ReLU after it and stays a standalone quantized Linear) — re-running
`vgg16_2x2`'s QAT stage too so both kernel sizes share the same graph for a
fair comparison, even though `vgg16_2x2` trained fine under the old
(unfused) graph; its 49.03%/69.09% QAT/INT8 numbers above are superseded
once the rerun lands. Every other registered model is untouched
(`classifier_fuse_map` defaults to `None` → identical qconfig/fuse
behavior as before). Regression test:
`tests/test_quantization.py::test_vgg16_classifier_linear_relu_fusion_for_qat`.
No FP32 retrain needed — both models reuse their existing FP32 checkpoints.

## Revisit 2 — the observer-freeze trap (2026-09-15)

Resubmitted with the classifier fusion as job 821691. It learned while
observers were active — val_acc 0.66 → 0.82 → 0.86 → 1.32 → 1.53% over
printed epochs 1-5 (the unfused original was flat at 0.50%) — then collapsed
at printed epoch 6 (0.47%), with val_loss locked to 5.2983 = ln(200) from
epoch 9. Cancelled at epoch 11.

`Trainer.fit` calls `epoch_callback(epoch, model)` at the start of each epoch
with a 0-based index, so `disable_observer_epoch: 5` takes effect exactly at
printed epoch 6 — the collapse point in all three runs (821270, 821600,
821691). The trigger is the observer freeze, not the observer type
(MovingAverageMinMax and Histogram both collapsed) and not the BN freeze
(`freeze_bn_epoch: 3` = printed epoch 4, where 821691 kept improving).

What differs from vgg16_2x2 (FP32 `layer_stats`, `activation_in` p999 — the
post-BN-ReLU value a fused layer's observer actually sees; the Conv2d
`activation_out` figures, e.g. `features.40` max 55,422, are hooked on the raw
conv *before* BN and are not):

| layer | vgg16 | vgg16_2x2 |
|---|---:|---:|
| `features.37` | 3.37 | 2.47 |
| `features.40` | 65.1 | 0.94 |
| `classifier.0` | 250.3 | 0.015 |

vgg16's last conv block feeds the classifier activations 70× to 16,000×
hotter than vgg16_2x2's.

Mechanism (consistent with the data, not directly measured): once scales
freeze, a per-tensor scale sized for that range ends up coarser than the
logits' spread as training shrinks it; every logit rounds to the same value,
the output is uniform, loss is exactly ln(200), and no weight step smaller
than one quant step changes the forward pass, so training never escapes.
While observers are active the scale shrinks along with the signal.
vgg16_2x2, whose ranges are small, instead *jumps* (6.47% → 31.70%) when its
observers freeze.

**Fix, part 2 (vgg16 only):** `qat_disable_observer_epoch=None` in its
registry entry → `make_qat_callback` never disables observers (BN still
freezes at epoch 3). **Protocol deviation, recorded on purpose:** vgg16's QAT
keeps observers active for all 100 epochs, so activation ranges also update
during validation passes (already true for the first 5 QAT epochs of every
other model). vgg16_2x2 and the AlexNets keep the standard schedule.

Gate for the resubmission: val_loss must not lock at 5.2983 past epoch 6, and
val_acc must still be climbing (> ~3%) at epoch 15; otherwise cancel. Next
options if it fails: learnable ranges (LSQ via `_LearnableFakeQuantize`,
INT8-convert compatibility untested), report the collapse as a Phase 11
finding, or retrain FP32 with stronger weight decay.

## Revisit 3 — gate passed, final numbers (2026-09-15, job 821696)

Gate cleared: no lock, val_acc climbing throughout, best epoch 99/100 (not an
early-epoch fluke). Combined fix (classifier fusion + observers never frozen)
holds through the full 100-epoch QAT budget:

| Model | FP32 Top-1 | QAT Top-1 | INT8 Top-1 |
|-------|-----------:|----------:|-----------:|
| vgg16 (fixed) | 47.71% | 44.65% | 44.77% |
| vgg16_2x2 (rerun, same graph) | 54.26% | 49.07% | 48.36% |

`vgg16` and `vgg16_2x2` now both quantize like every other Phase 11 model —
a normal few-point drop, not a collapse. `vgg16_original`'s checkpoint dir is
kept (model_name field renamed to `vgg16_original` in its summary.json to
stop it colliding with the fixed `vgg16` row in `aggregate_results.py`'s glob)
purely as the pre-fix collapse's provenance; it's excluded from
`results/phase_11_kernel_size_comparison/` and the cross-phase rollup.

Separately found and fixed while syncing this run's data: `scripts/train.py`'s
`make_run_summary(fit_results=fp32_fit or qat_fit, ...)` silently mislabeled
QAT's epoch/best-val numbers as FP32's whenever the FP32 stage was skipped
because a checkpoint already existed (exactly this resubmission's case) —
`vgg16`'s and `vgg16_2x2`'s `results/*_summary.json` briefly reported
`epochs_used: 100`/`best_val_top1: <QAT's value>` instead of FP32's real
500/47.74 (54.29). Fixed to only fall back to `qat_fit` when FP32 was never
in `stage_list` at all; the two affected summaries were corrected from their
still-intact `checkpoints/*_meta.json` sidecars. Unrelated to the
classifier-fusion/observer-freeze bug above — a reporting bug, not a training
one.

## Finding — alexnet_tv_mixed_early2's FP32 stage collapses to random-guess (2026-09-17, job 822065)

`phase_11_mixed_kernel_comparison.yaml`'s sweep (8 models, jobs 822062-822069)
completed 7/8 cleanly. `alexnet_tv_mixed_early2` (2x2 kernels on the first 3
conv layers, 3x3 on the last 2 — see `_ALEXNET_KERNEL_SPECS` in
`models/baselines.py`) never learned: `val_loss` locked at `ln(200)=5.298` and
`val_acc` at chance (~0.3%) from epoch 1 through the full 500-epoch FP32
budget, LR decayed to 0, no recovery.

This is the same "no-BN, from-scratch net stuck at ln(200)" pattern as
`vgg16_original`'s QAT collapse above and the plain-VGG16 FP32 stall noted in
CLAUDE.md — `AlexNetTV` has no BatchNorm and `alexnet_tv_mixed_early2` trains
from scratch (`pretrained=False`), so a bad random init can saturate every
ReLU from step 1 with nothing to rescale activations and let it escape.
~~Seed-luck, not an architectural property.~~ **First diagnosis was wrong** —
see the next section. The retry at `seed: 43` (job 822325) collapsed
identically, which ruled seed luck out. The dead run's checkpoints were moved
aside to `alexnet_tv_mixed_early2_dead_seed42/` (kept for provenance, same
treatment as `vgg16_original` above) because `scripts/train.py` skips FP32
training whenever `{model}_best.pth` already exists — resubmitting into the
same directory without moving the dead checkpoint out would have skipped
straight to QAT on the collapsed FP32 weights.

## Root cause — torchvision's AlexNet ships no weight init (2026-09-17)

Reproduced locally against the real data pipeline (Tiny ImageNet, same
AMP/AdamW/label-smoothing/wd as the protocol). The result that broke the seed
theory: **`mixed_early3` died locally at seed 42 while `mixed_early2` trained
fine** — the exact inverse of PCAD. Which model dies is a coin flip, so it is
a property of the family, not of a kernel layout.

The mechanism, measured:

1. `torchvision.models.AlexNet` defines **no weight initialization at all**
   (verified by source inspection), so every conv falls back to PyTorch's
   `nn.Conv2d` default, `kaiming_uniform_(a=sqrt(5))` → `std=sqrt(1/(3*fan_in))`.
   That is `sqrt(6)` ≈ 2.45x smaller per layer than He, and it compounds: a
   from-scratch `AlexNetTV` produces logits with std ≈ 0.01.
2. Those near-zero logits put the net *on* the `loss = ln(200)` plateau from
   step 0, where the gradient reaching conv0 is ~1e-4 (measured).
3. Adam normalizes that tiny, noisy gradient into full-size `lr` steps — a
   random walk. The dead-ReLU fraction then creeps up monotonically
   (measured: 69% → 77% over one epoch).
4. With no BatchNorm to rescale, 100% dead ReLUs is an **absorbing state**:
   conv0's gradient hits *exactly* `0.00e+00` (measured), and from then on only
   weight decay acts, so the loss stays pinned at `ln(200)` forever.

Every run is therefore a race between escaping the plateau and ReLU death.
`alexnet_tv_scratch/3x3/2x2/mixed_alt/mixed_early3` won that race on PCAD; the
suspiciously flat 23.9–27.5% band they all landed in is consistent with having
spent a long time on the plateau first. torchvision's **VGG** never hits any of
this because its constructor *does* apply He init — which is exactly why
`vgg16` trains from scratch here (47.71%) while the AlexNetTV family is a coin
flip, and why CLAUDE.md's plain no-BN VGG16 note ("stuck at ln(200) for 22
epochs") is the same phenomenon one notch weaker.

**Fix:** `models/baselines.py:he_init`, applied when `pretrained=False` (never
over pretrained weights — `alexnet_tv`'s conv0 was verified bit-identical to
torchvision's after the change). Same for the hand-written no-BN CNNs in
`models/alexnet_variants.py` (`AlexNetStacked`/`AlexNetMixed`/
`AlexNetSmallKernel`), which had no init either. It is torchvision VGG's recipe
verbatim: `kaiming_normal_(fan_out, relu)` on convs, `normal_(0, 0.01)` on
Linears. (He on the Linears too was tried and reverted — it does not rescue the
`alexnet_stacked_fc_nobn` case it was meant for, see below, and it inflates the
initial logits from std 0.08 to 3.77.)

Validated on the real data pipeline at seed 42 — `alexnet_tv_mixed_early2`, the
model that died twice on PCAD, escapes the plateau by step ~600 and reaches
loss 4.92 after 2 epochs (vs. pinned at 5.2989 before), with conv0's gradient at
~1.3 instead of ~1e-4 and dead ReLUs flat at ~78% instead of climbing.
`mixed_early3` likewise recovers.

**Scope note:** BN variants are insensitive to this (BN normalizes the previous
layer's scale away), so the fix changes only the no-BN cells — the broken ones.
But every from-scratch `AlexNetTV`-family result already in
`results/phase_11_kernel_size_comparison/` and
`phase_11_mixed_kernel_comparison` predates it and carries the old init.

## Finding — no-BN + 3-layer-FC head is a second, harder case (2026-09-17)

`alexnet_stacked_fc_nobn` (a head/BN ablation cell added the same day: 10 convs,
no BN, FC head) hit the identical `ln(200)` lock on PCAD — 27 epochs at 0.31%
(job 822332, cancelled). He init on the convs alone does **not** rescue it: the
forward signal is healthy (activation std ~0.22–0.30 through all 10 convs,
measured) but the gradient dies on the way back through the FC head. Its
siblings isolate the two causes exactly — `alexnet_stacked` (same convs, *with*
BN) and `alexnet_stacked_gap_nobn` (same convs, no BN, but a *single* Linear)
both train fine. So depth alone is fine and no-BN alone is fine; it is no-BN
*and* a 3-layer FC head together that fails. Tried and rejected: He on the
Linears as well (conv0's gradient still reaches exactly 0, by step 700, and it
stays there for 4 full epochs — measured), and larger/Xavier classifier inits
(same plateau). This looks like the head/BN ablation's actual answer rather than
a bug to paper over: BN's role in this architecture family is what makes the
deep FC variant trainable at all. Treat that cell as "does not train" unless
the protocol itself changes (warmup, lower LR, or BN).

## Rerun after the init fix (2026-09-17, jobs 822344-822360)

Everything trained from scratch in the AlexNet family predates `he_init`, so it
was resubmitted rather than kept. Old outputs are preserved under
`outputs/pcad/archive_old_init/<experiment>/<model>/` — moved, not deleted,
because `scripts/train.py` skips the FP32 stage whenever `{model}_best.pth`
already exists and would otherwise have run QAT straight off the old weights.

| What | Jobs | Note |
|------|------|------|
| `alexnet_tv_mixed_early2` | 822344 | the originally broken model |
| `phase_11_head_bn_ablation`, all 11 cells | 822345-822355 | restarted from scratch; `alexnet_mixed`/`alexnet_stacked` added as reference cells so all 8 factorial cells share one init |
| `alexnet_tv_scratch`/`_3x3`/`_2x2` | 822356-822358 | `phase_11_kernel_size_comparison` |
| `alexnet_tv_mixed_alt`/`_early3` | 822359-822360 | `phase_11_mixed_kernel_comparison` |

`vgg16`/`vgg16_2x2` are untouched: torchvision's VGG already applied He init, so
they never had the bug — they are the control that made it visible.

**Not yet updated:** the curated `results/phase_11_*` trees, the cross-phase
rollup and `report/ic_report.tex` still carry the pre-fix numbers (the 23.9–27.5%
band). Re-aggregate once these land.

## Post-fix results land + mixed-kernel/head-BN comparison figures (2026-09-19 to 2026-09-21)

`results/phase_11_kernel_size_comparison_final_comparison.csv` and
`phase_11_mixed_kernel_comparison_final_comparison.csv` re-synced from the
he_init reruns above (jobs 822531-822533 range). `alexnet_tv_scratch_dead_heinit`
is kept as a row (0.5% top-1) — a second seed-42 retry that still died despite
the fix, alongside the surviving `alexnet_tv_scratch` (27.51% FP32); both are
preserved rather than overwritten so the plateau's non-determinism stays visible
in the data, not just in prose.

**Still not updated:** `results/results_aggregate/` (cross-phase rollup) and
`report/ic_report.tex` — neither has a commit since 45e8ba9, which predates this
resync. Re-run `scripts/build_cross_phase_results.py` and regenerate the report
figures before citing Phase 11 numbers from either.

`alexnet_tv_mixed_early2_gap` registered (`ml/model_registrations.py`) and added
to `phase_11_head_bn_ablation.yaml`, closing the last FC/GAP pairing gap in the
mixed-kernel sweep (the seed-43 retry for its non-GAP twin had been held back
pending exactly this confirmation — see the finding above). PCAD result landed
(26.51% FP32, 26.48% INT8) at
`outputs/pcad/phase_11_head_bn_ablation/alexnet_tv_mixed_early2_gap/` but has
**not** been folded into `phase_11_head_bn_ablation_final_comparison.csv` yet —
run `scripts/aggregate_results.py` for that experiment to pick it up.

New `scripts/phase11/plot_kernel_comparison.py` renders 10 single-question PNGs
(kernel pattern × head × architecture family) straight from the three curated
Phase 11 result trees into
`results/figures_generated/phase_11_kernel_size_comparison/`, since the FC/GAP
pairing for the mixed-kernel models spans two separate experiment configs and
no single `models:` list covers it.

## M7 — Winograd variant/packing accuracy cost (2026-09-19)

Added `QATWinoConfig` (`ml/config.py`) on top of `QATConfig`: `variant`
(`f23`/`f43`/`f63`) and `pack`/`u_w`/`v_w`/`k_dsp`, threaded through
`load_qat_wino_model(..., cfg=)` into `qat_wino.convert()`. Until this point the
bridge called `convert(model)` bare, which silently pinned F(4,3) with **no**
packing — every one of budget_unico's 14 accuracy runs is that one combination,
while the deploy bitstream packs (2 mult/DSP). `cfg=None` keeps that old
behavior so existing callers are unaffected.

Three new experiments, `configs/experiments/wino_f{23,43,63}_pack.yaml`, rerun
just the `qat_wino` stage (FP32 checkpoint reused from budget_unico, same
weights/seed) at the iso-DSP-budget packed point (`u_w=9, v_w=8, k_dsp=2` —
`u_w + 2*v_w <= 25` is the shared ceiling across all three, per the DSP48E2 port-A
budget) on 2 models (`alexnet_fire_bypass_fpga`, `vgg_style_fpga`). Results
(best val top-1 vs. the existing un-packed-F43 FP32 numbers):

| Variant | alexnet_fire_bypass_fpga | vgg_style_fpga |
|---------|--------------------------|-----------------|
| F23, packed | +0.09pp | -0.14pp (~unchanged) |
| F43, packed | -3.93pp | -8.28pp (moderate) |
| F63, packed | -15.65pp | -30.55pp (severe) |

This resolves budget_unico's `≠HW` caveat for these two models: packing itself
costs little, F(6,3) is the expensive choice. Full analysis in the sibling
Winograd-FPGA repo's `achados_varredura.md §6`.

## Finding — geometry confound: AlexNetTV vs. the adapted AlexNet family (2026-09-24)

Shape-traced every AlexNet-family model at 64×64 (forward pass on a zero tensor, no training).
"Kernel size is the only variable" is **false** both for Phase 11's `alexnet_tv_*` trio and for the
report's `AlexNet3x3-FC` vs. the pretrained baseline:

| Model | conv1 | pools | map into classifier | Dropout |
|-------|-------|-------|---------------------|---------|
| torchvision AlexNet @224 | 11×11 s4 | 3× MaxPool(3, s2) | 6×6 (55→27→13→6) | 2 |
| `AlexNetTV` @64 (orig / k=3 / k=2) | s4 | 3× MaxPool(3, s2) | **1×1** (15\|16→7→3→1), AAP(6,6) replicates it | 2 |
| `AlexNet3x3FC/GAP`, `Mixed`, `Stacked`, `Bottleneck`, `FinalFireResidual` | s2 | 2× MaxPool(2) | 8×8 (`Mixed` 6×6) | 0 |
| `AlexNetSmallKernel`, `Fire`, `FireBypass` | s1 | 2× MaxPool(2) | 16×16 (→ higher MACs) | 0 |
| `VGG16` k=3 / k=2 | s1 | 5× MaxPool(2) | 2×2 → AAP(7,7) upsample | 2 |

1. **Geometry is worth ~17pp, at matched conditions.** `alexnet_mixed` (adapted, GAP, no BN, 3-2-3-2-3) 45.28%
   vs. `alexnet_tv_mixed_alt_gap` (original geometry, GAP, no BN, 2-3-2-3-2) 27.90% FP32 — both in
   `phase_11_head_bn_ablation`, so same protocol and `he_init`; single seed, kernel order differs (the other
   two TV-GAP patterns land at 26.5–28.3%, so order barely matters). The original geometry is not broken
   (27.5% vs. 0.5% chance) but far below the adapted layout.
2. **`AlexNetTV(kernel_size=3/2)` is not overlap-preserving.** conv1 keeps stride 4, so it reads 3 of every 4
   input columns (k=3) or 2 of 4 (k=2): 56% / 25% of the pixels, vs. 100% for the original 11×11. Part of the
   27.51→26.50→25.03% trend is pixel loss, not kernel size.
3. **The trio mixes inits.** `alexnet_tv_scratch` is the pre-`he_init` run (job 821243, git 4e91e77; its
   `he_init` retry died — `alexnet_tv_scratch_dead_heinit`), while `_3x3`/`_2x2` are the `he_init` reruns (jobs
   822532/822533; the recorded git hash 120c5da predates `he_init` but `git_dirty: true`, and both accuracies
   moved vs. the pre-fix table at the top: 24.84→26.50, 23.93→25.03).
4. **The report's 35.79% vs. 26.50% (`AlexNet3x3-FC` vs. `alexnet_tv_3x3`, 9.3pp) is not "only stride/pool".**
   Dropout (2× vs. 0), init (`he_init` vs. PyTorch default) and protocol (Phase 2: early stopping, patience 5,
   37 ep; Phase 11: 500 ep) also differ. Protocol alone is worth ~+7pp on the same model: `alexnet_3x3_gap`
   40.32→46.82, `alexnet_2x2_gap` 33.15→40.27, `alexnet_mixed` 38.74→45.46 (Phase 2 vs. Phase 11 runs).
5. **The report's "3×3 gains 2.9pp over the baseline" (32.89→35.79) is confounded** by pretraining, geometry,
   Dropout and epochs (79 vs. 37); there is no adapted-geometry AlexNet with 11×11/5×5/3×3 kernels to isolate
   the kernel. The only same-geometry kernel evidence is item 2's trio (−1.0pp / −2.5pp), with items 2–3 caveats.
6. **BN confounds the compensation claim in the report.** `AlexNet3x3-GAP` has no BatchNorm; `AlexNetBottleneck`
   and `AlexNetFire` have 15 BN layers (shape trace). The report's "bottleneck adds +4.3pp over 3x3-GAP" therefore
   mixes the block with BN, and BN alone is worth +2.8 to +4.6pp in `phase_11_head_bn_ablation`
   (`alexnet_mixed` 45.28→`_bn` 48.37, `_fc` 37.20→`_fc_bn` 40.00, `alexnet_stacked_gap_nobn` 48.95→`_gap` 53.52;
   different protocol from the report's, same direction). Learning rate is a second confound: the report ran
   Bottleneck/Fire at 1e-3 (registry lr) and 3x3-GAP at 3e-4. The params/MACs advantage (0.39M / 39.5M vs.
   2.30M / 167.0M) is measured fact and unaffected.
7. `VGG16` here is torchvision cfg D **plus BatchNorm** (the original has none) and its 2×2 features are
   upsampled to 7×7 by AAP(7,7) at 64×64 — degenerate too, but milder than AlexNetTV's 1×1.

Corrected in this pass (nothing committed): `report/ic_report.tex` (architectures list, new "Geometria a 64×64"
paragraph, kernel-cost discussion, Limitações (i)), `docs/plans/MODELS.md`, `docs/plans/BEST_MODELS.md`,
`models/alexnet_variants.py`/`models/baselines.py` docstrings, `configs/experiments/phase_11_kernel_size_comparison.yaml`,
`TODO.md`, `CLAUDE.md`. `report/ic_report.pdf` and the Phase 11 figures were not rebuilt. Still open: the
missing controls listed in `TODO.md` (Phase 2 section) — none run.

## Controls submitted — geometry / kernel / BN (2026-09-24, PCAD jobs 824460-824467)

**Design history.** A first submission (jobs 824444-824447: 3 seeds × 9 models under the report's protocol — 100 ep,
early stopping patience 5, FP32 only) was cancelled while still pending, after checking "is the lr the same and how
many epochs?": the lr is only the *initial* lr — `ml/trainer.py` uses `CosineAnnealingLR(T_max=epochs)`, so
early-stopped runs stop at different points of the decay (stop at ep 37 of 100 → lr ≈ 2.1e-4; at 76 → ≈ 0.4e-4),
which makes epochs and lr-at-stop per-model variables. The ~+7pp "protocol" effect of item 4 holds for the GAP models (+6.5-7pp); the first finished control shows only +1.8pp for an FC model (`alexnet_3x3_fc` 35.79% with early stopping -> 37.60% at 500 ep), so "a schedule that finishes annealing" is at most part of the story and is not established. The controls therefore
use the Phase 11 protocol itself, so they pair with `alexnet_tv_*`, the mixed-kernel and head/BN runs.

**Models** (`models/alexnet_variants.py:AlexNetAdapted`, default init — no `he_init`): `alexnet_adapted_orig_{fc,gap}`
(kernels 11-5-3-3-3, the missing large-kernel control), `alexnet_adapted_2x2_{fc,gap}` (2×2 at the *same* 8×8 maps —
asymmetric `ZeroPad2d` before conv2-5, unlike the legacy `AlexNet2x2FC/GAP` whose maps shrink to 4×4), and
`alexnet_3x3_gap_bn` (3x3-GAP + BN). `tests/test_registry.py` checks that `kernels=(3,)*5` is `AlexNet3x3FC/GAP` layer
for layer, that every control ends on an 8×8 map, that each hand-written `fuse_map` points at Conv→(BN→)ReLU and
covers all 5 convs, and that FP32 → QAT → INT8 convert runs (the padded 2×2 net included). Side note: in this torch
build a no-BN Conv-ReLU `fuse_map` leaves `qat.Conv2d` + `ReLU` after `prepare_qat` — identical to the existing
`alexnet_3x3_fc`, so that is the pipeline's existing behavior, not something these models changed.

**Experiment** `phase_11_geometry_controls` (`extends: _protocols/no_patience`): 500 ep FP32 / 100 ep QAT (lr 1e-5,
`freeze_bn_epoch` 3, `disable_observer_epoch` 5 — every other Phase 11 run used all 100 QAT epochs with the same
settings) / INT8, no early stopping, seed 42, uniform lr 3e-4, weight decay 5e-4, batch 64. One job per model:

| Job | Model | Job | Model |
|-----|-------|-----|-------|
| 824460 | `alexnet_adapted_orig_fc` | 824464 | `alexnet_adapted_2x2_gap` |
| 824461 | `alexnet_adapted_orig_gap` | 824465 | `alexnet_3x3_gap_bn` |
| 824462 | `alexnet_3x3_fc` | 824466 | `alexnet_bottleneck` |
| 824463 | `alexnet_adapted_2x2_fc` | 824467 | `alexnet_fire` |

`alexnet_3x3_gap` is *not* re-run: it already exists at 500 ep / seed 42 / default init
(`phase_11_mixed_kernel_comparison`, 46.82%). Cost, from Phase 11's measured `avg_epoch_time_s`: ≈ 5–6 h per GAP
model and ≈ 9–10 h per FC model for the 500 FP32 epochs (Bottleneck/Fire not measured), plus QAT; ~65 GPU-h in all.

Read-outs once they land: kernel effect at fixed geometry = adapted_orig vs. 3x3 vs. adapted_2x2 (FC: `alexnet_3x3_fc`;
GAP: existing `alexnet_3x3_gap`); BN effect = `alexnet_3x3_gap` vs. `alexnet_3x3_gap_bn`; block effect =
`alexnet_3x3_gap_bn` vs. bottleneck/fire; geometry(+Dropout) effect at 11-5-3 kernels = `alexnet_adapted_orig_fc` vs.
`alexnet_tv_scratch` (both default init), at 3×3 = `alexnet_3x3_fc` vs. `alexnet_tv_3x3` (+ init: `he_init` there).
Variables that remain, by design or cost: `alexnet_fire` has a stride-1 stem (16×16 maps), so vs. `alexnet_3x3_gap_bn` it
is BN + block + geometry; seed 42 only, so no noise estimate — a second seed needs its own experiment name
(`outputs/<runtime>/<experiment>/<model>/` has no seed in its path).
Code reached PCAD by rsync (its tree was already dirty at 120c5da and had no line the local HEAD lacked), so the runs'
`git_hash` is 120c5da with `git_dirty: true`; commit + push and `git pull` there before relying on the hash.

## Geometry factorial + seed replicates submitted (2026-09-25, PCAD jobs 824667-824684)

First read of `phase_11_geometry_controls` (4 of 8 finished, seed 42, top-1 FP32): kernel effect at the adapted geometry is small
and points the other way from the report's story — FC 3x3 37.60 vs 11-5-3 36.16; GAP 3x3 46.82 vs 11-5-3 45.49 vs 2x2 44.00 — and
the protocol-matched geometry gap is 8.65pp at 11-5-3 (`alexnet_adapted_orig_fc` 36.16 vs `alexnet_tv_scratch` 27.51, geometry + Dropout
only) and 11.10pp at 3x3 (`alexnet_3x3_fc` 37.60 vs `alexnet_tv_3x3` 26.50, + init). Not yet decomposed, and the report's pretrained
baseline row was still on a different regime. This submission closes those:

`models/alexnet_variants.py:AlexNetAdapted` gained `stem_stride`, `stem_padding`, `pool_kernel`, `pool_count`, `dropout`, `pretrained`
(defaults = the adapted layout, so every earlier model is unchanged — `tests/test_registry.py` still asserts `kernels=(3,)*5` is
`AlexNet3x3FC/GAP` layer for layer; and that `alexnet_geo_s4_p3_fc` + Dropout is `AlexNetTV(pretrained=False)`'s exact layout: conv/pool
kernel-stride-padding, Linear shapes, 57.82M params). All default init, 11-5-3-3-3 kernels, FC, no BN unless the name says so.

| Experiment (seed 42) | Job | Model | Isolates (vs) |
|---|---|---|---|
| `phase_11_geometry_factorial` | 824667 | `alexnet_geo_s4_p3_fc` (torchvision geometry, no Dropout; 1x1 map) | Dropout (`alexnet_tv_scratch`) + corner of stride x pooling |
| | 824668 | `alexnet_geo_s2_p3_fc` (stride 2, torchvision pools; 3x3 map) | stride alone |
| | 824669 | `alexnet_geo_s4_p2_fc` (stride 4, adapted pools; 3x3 map) | pooling alone |
| | 824670 | `alexnet_geo_s2_pk3n2_fc` (pool kernel 3, 2 pools; 7x7) | pool kernel |
| | 824671 | `alexnet_geo_s2_pk2n3_fc` (pool kernel 2, 3 pools; 4x4) | pool count |
| | 824672 | `alexnet_geo_s4_p3_gap` | head x geometry (vs s4_p3_fc, adapted fc/gap) |
| | 824673 | `alexnet_geo_s2_p2_drop_fc` (adapted + Dropout 0.5) | Dropout x geometry interaction (`alexnet_adapted_orig_fc`) |
| | 824674 | `alexnet_geo_s4_p3_fc_k3` (3x3 kernels, torchvision geometry) | geometry at 3x3 without the init/Dropout confound (`alexnet_3x3_fc`) |
| | 824675 | `alexnet_tv` (ImageNet-pretrained) | pretraining at the original geometry (`alexnet_tv_scratch`) |
| | 824676 | `alexnet_adapted_orig_fc_pt` (pretrained convs + first 2 Linears, adapted geometry) | pretraining at the adapted geometry (`alexnet_adapted_orig_fc`) |
| `phase_11_geometry_seeds_s43` / `_s44` | 824677-80 / 824681-84 | `alexnet_3x3_fc`, `alexnet_adapted_orig_fc`, `alexnet_3x3_gap`, `alexnet_adapted_orig_gap` | noise bar on the 1-3pp kernel effect (seed 42 = `phase_11_geometry_controls` / `phase_11_mixed_kernel_comparison`) |

**Same protocol as every earlier Phase 11 run, checked, not assumed:** all three files `extends: _protocols/no_patience` and
`tests/test_config.py::test_geometry_experiments_share_the_phase_11_protocol_exactly` asserts that, once name/models/seed are removed, they
equal `phase_11_kernel_size_comparison`'s resolved config (500 ep FP32, `early_stopping_patience: null`, 100 ep QAT, `uniform_hparams`,
stages fp32/qat/int8; lr 3e-4, wd 5e-4, batch 64, label smoothing 0.1, AMP, QAT lr 1e-5 / `freeze_bn_epoch` 3 / `disable_observer_epoch` 5 come
from the unchanged `training.yaml`/`qat.yaml`/`data.yaml`, md5-identical on PCAD). The training/QAT code path for these families did not change
since the reference runs: `git log` for `ml/trainer.py`, `ml/quantization.py`, `ml/data.py`, `scripts/train.py`, the configs since 2026-09-13 shows only
vgg16-specific QAT fixes (a registry-only `qat_disable_observer_epoch`, default unchanged), reporting/resume fixes, and the `qat_wino`-only change.
Seeds 43/44 also re-draw the 90/10 split, so compare within a seed.

Remaining limits: seed 42 only for everything except the four kernel-pair models; "pooling" is split into kernel vs count but not finer;
pretraining at the adapted geometry reuses weights learned at stride 4, so a gain there is "transfer despite mismatch"; a run that stays on the
ln(200) plateau is a result. Cost ≈ 170-200 GPU-h for the 18 runs (FC ~8-15 h each incl. QAT, GAP ~6-8 h, from Phase 11's measured epoch times),
~2 days wall if the 6 shared 4090s are free. Read-outs are listed in each yaml header.
Code reached PCAD by rsync (md5-checked); runs record `git_dirty: true` on a stale HEAD until the tree is reconciled.

## M7 extension — packed `qat_wino` on the other 14 networks (2026-09-24; results synced 2026-09-25)

M7 (above) measured what matching the deploy bitstream costs on 2 models. The same experiments were then run for **14 further
networks** — the 12 other `budget_unico` models plus Phase 11's `alexnet_tv_3x3` and `vgg16` (with `alexnet_fire_bypass_fpga` and
`vgg_style_fpga` that is the 16 networks `scripts/winograd_fpga/dump_layer_configs.py` covers): `wino_f{23,43,63}_pack`, `qat_wino` only,
`pack: true`, `u_w=9, v_w=8, k_dsp=2`, 15 ep at lr 5e-5, seed 42, FP32 reused from `budget_unico` (12 models) / Phase 11 (the other two).
Data: `outputs/pcad/wino_f{23,43,63}_pack/<model>/results/`, 42 summaries (3 variants x 14 models). Top-1 change vs. FP32, in pp (the last
column is `budget_unico`'s original F(4,3) **without** packing, same models, for contrast):

| Model | FP32 | F23 pack | F43 pack | F63 pack | F43 no-pack |
|-------|-----:|---------:|---------:|---------:|------------:|
| alexnet_3x3_fc_fpga | 36.13 | +0.62 | -10.35 | -24.29 | +0.08 |
| alexnet_bottleneck_fpga | 42.78 | -0.03 | -4.69 | -17.88 | +0.21 |
| alexnet_final_bottleneck_residual_fpga | 43.14 | +0.12 | -4.31 | -16.37 | +0.15 |
| alexnet_final_fire_residual_fpga | 44.30 | -0.02 | -3.65 | -13.20 | +0.32 |
| alexnet_fire_fpga | 44.76 | -0.23 | -3.83 | -17.14 | +0.05 |
| alexnet_stacked_fpga | 44.88 | +0.11 | -8.15 | -25.21 | +0.08 |
| googlenet_fpga | 56.68 | +1.32 | -1.61 | -9.96 | +1.36 |
| repvgg_a0_fpga | 55.06 | +0.27 | -2.69 | -10.54 | +0.52 |
| resnet18_fpga | 54.91 | +0.64 | -2.73 | -17.38 | +0.61 |
| vgg13_fpga | 50.60 | -0.53 | -5.55 | -19.93 | -0.28 |
| wrn_16_4_fpga | 56.13 | +0.14 | -6.02 | -29.61 | -0.31 |
| wrn_28_2_fpga | 53.87 | -0.05 | -5.96 | -27.09 | +0.32 |
| alexnet_tv_3x3 (Phase 11) | 26.50 | -1.06 | -16.41 | -26.00 | — |
| vgg16 (Phase 11) | 47.71 | -3.03 | -16.00 | -47.08 | — |

- **F23 ~ free:** median +0.05pp, 11 of 14 within +-1pp, worst `vgg16` -3.03. **F43 packed is a real loss:** median -5.12pp, range -1.61
  (`googlenet_fpga`) to -16.41 (`alexnet_tv_3x3`); **F63 packed is severe:** median -18.90pp, range -9.96 to -47.08, and the two plain
  no-BN-style Phase 11 nets collapse (`alexnet_tv_3x3` 0.50%, `vgg16` 0.63% top-1). Same ordering as the 2-model M7 pair; the spread across
  architectures is large, BN-carrying / residual nets (googlenet, repvgg, resnet18) lose least.
- **The `≠HW` caveat is now quantified:** `budget_unico`'s F(4,3) numbers (no packing) sit within ~+-1.4pp of FP32 for all 12 of its models, but
  matching the deploy bitstream's packing costs 3.9-10.4pp at F43 on those same models — so those `budget_unico` accuracies overstate what the
  bitstream delivers, model by model (`alexnet_3x3_fc_fpga` -10.4, `alexnet_stacked_fpga` -8.2, `wrn_28_2_fpga` -6.3 ... `alexnet_fire_fpga` -3.9).
- Caveats: one seed, val-split accuracy, 15-epoch fine-tune; the ranking of close models is not established.
- `vgg13_fpga` is usable now: the 2026-09-14 memory note had its FP32 at chance (0.50%, plain VGG13 without BN); `budget_unico` now holds
  50.60% FP32 / 50.32% F43 no-pack, i.e. it was retrained.

**Provenance / reproducibility gap (closed 2026-10-19: the fix is `f87b6a7` on `main`, the 14-model lists of PCAD's `d5084d9` are applied
to `wino_f{23,43,63}_pack.yaml` here; the follow-ups `wino_f*_hw`, `wino_f63_hw_lr`, `budget_unico_orig` / `_s43` stay only in
`~/dnn_study_m7`; what follows is the situation of 2026-09-25).** These runs did not come from the `~/dnn_study` checkout: PCAD has a second one,
`~/dnn_study_m7` (main @ `c9750c0`, bridge `~/winograd_bridge_m7`, Winograd-FPGA `fde71c7`, clean). That checkout holds **one commit that is not
on `origin`** — `c9750c0`, "qat_wino-only runs crashed in the run summary and would clobber fp32_top1" (`ml/reporting.py` None-safe gap guards +
`scripts/train.py` recovering `fp32_eval` from the prior summary) — plus **uncommitted** edits to `wino_f{23,43,63}_pack.yaml` (the 14-model
`models:` lists). This repo's `wino_f*_pack.yaml` still list only the original 2 models, and its `scripts/train.py` lacks the fix. The first
attempt (13 jobs, 824390-824402) died on exactly that crash; the 42 jobs 824403-824443 (one per model per variant, via `--model`) completed.
Until that commit and the yaml lists are brought into this repo (or at least pushed from PCAD), these results are not reproducible from `main`.
The two F23 `wrn_*` summaries were missing from the first local sync and were fetched from `~/dnn_study_m7` on 2026-09-25.

## QAT fusion bug + single protocol / full factorial (2026-09-30)

**Bug.** `ml/quantization.py:prepare_qat_model` deep-copied the model and then fused `fuse_root` -- a submodule of the
*original* (`build_qat_from_model` passes `getattr(model, "features")`). Every registry entry with `fuse_root_attr` (43
models: `alexnet_3x3_*`, `adapted_*`, `geo_*`, `stacked*`, `mixed`/`mixed_fc`, `smallkernel*`, `alexnet_tv*`, `vgg16*`,
`vgg_style`, `depthwisesep`, `factorized`, `groupconv`, `dilated_*`) therefore trained QAT with **no fusion at all**:
the activation observer sat on the pre-ReLU conv output and BN stayed unfolded. The `find_fuse_groups` models
(`bottleneck`, `fire`, `fire_bypass`, `residual`, `final_*`, `*_bn` controls) were fused correctly. Present since
ebe7c60 (2026-06-28); `prepare_sim` (`ml/quantization_advanced.py`) had the same pattern. Confirmed by building the QAT
model: `alexnet_3x3_gap` -> `Conv2d, ReLU` (unfused) vs `alexnet_3x3_gap_bn` -> `ConvBnReLU2d`.
Consequences: FP32 is untouched (every 500-ep FP32 checkpoint stays valid), but every INT8/ΔQAT number of those 43
models is suspect. The report's Eixo 5 split "compensation robust vs naive fragile" coincides exactly with the
fused/unfused split, the 8-25pp *conversion* loss of the no-BN GAP models (fig. 13) is unexplained until re-measured,
and vgg16's QAT collapse (BN unfolded while observers froze -- see "Revisit 2") is the likely same root cause.
**Fix:** both functions re-locate `fuse_root` inside the copy by name; `tests/test_quantization.py::
test_fuse_root_models_are_fused_in_the_qat_copy_not_the_input` fails on the old code.
`scripts/phase11/analyze_geometry.py:load` masks qat/int8 to NaN for runs made before the fix whose model needed it.

**Provenance.** `git_dirty` used `git status --porcelain` on the whole tree, so every PCAD run was "dirty" from its own
sibling runs' outputs -- the flag carried no information. Now `ml/runtime.py:code_changes()` limits it to
`ml/ models/ scripts/ configs/ requirements.txt` and the summary also records `git_dirty_files`; `scripts/cluster.py`
refuses to submit with uncommitted code/config (`--allow-dirty` to override; `--smoke`/`--dry-run` exempt). A run made
with this commit is recognisable by `git_dirty_files` in its provenance, and the analysis asserts none of those is dirty.

**Single protocol for the report.** Every classification CNN of the report on `_protocols/no_patience` (500 ep FP32 /
100 ep QAT, no early stopping, uniform lr 3e-4, seed 42). `tests/test_config.py` now globs every `phase_11_*.yaml`
against that protocol and forbids any per-model training override: vgg16's `qat_disable_observer_epoch=None` (its QAT
collapse workaround) is dropped -- the gate reruns vgg16's QAT with the default schedule, and it comes back only if that
still collapses. `configs/runtime/pcad.yaml` gets `persistent_workers: false`: every Phase 11 run used it (edited on PCAD,
never committed; origin said `true`), and the loader must stay identical.

**Full factorial** (`ml/model_registrations.py`, `alexnet_fx_<kernel>_s<stride>_pk<k>n<n>_<head>[_bn][_d][_pt]`):
AlexNetAdapted, kernel {11-5-3-3-3, 3x3, 2x2, 3-2-3-2-3} x stem stride {2, 4} x pool kernel {2, 3} x pool count {2, 3}
x head {FC, GAP} x BN, + Dropout(0.5) on FC, + ImageNet pretraining on the 11-5-3 FC no-BN net = 208 cells. 19 already
exist under other names (`FX_EXISTING`, checked layer for layer by `tests/test_registry.py`), incl. `alexnet_tv_scratch`
and the default-init `alexnet_tv_3x3` from `archive_old_init` (AlexNetTV(pretrained=False) == those cells). `AlexNetAdapted`
now allows a 2x2 stride-4 stem (64 -> 16, like `AlexNetTV(kernel_size=2)`). Fuse maps are derived from the module list
(`_conv_groups`), not hand-counted.

**Reuse search** (all of PCAD `$HOME` + laptop `outputs/`, 316 checkpoints): wandb holds only symlinks (263 live, 53 dead);
`archive_legacy_phases`, `fire_bypass_large_scale` (T_max 1000), `outputs/notebooks` (100 ep), `budget_unico*` (100 ep,
patience 10) are other protocols; only the two AlexNetTV runs above are new factorial reuse. Free side contrasts
(FP32 only): he_init vs default init on 6 identical architectures. `alexnet_se` is out: its SE block can't convert to INT8.

**Waves** (tupi only): 0 = gate (`scripts/pcad/rerun_qat_fused.sh` on `alexnet_3x3_gap`, `alexnet_adapted_orig_gap`,
vgg16 without its observer override: pass if QAT->INT8 conversion loses < 1pp and FP32 fields are unchanged);
1 = the 44 QAT reruns in that script + `phase_11_families.yaml` (17 models); 2 = `phase_11_factorial_core.yaml` (36);
3 = `phase_11_factorial_ext.yaml` (153). Analysis: `python -m scripts.phase11.factor_effects` -> every matched pair per
factor (`results/phase_11_geometry_analysis/factorial_pair_summary.csv`, fig. 17).
Status: committed/pushed (855a492, 6bb41a5); local smoke (`alexnet_fx_k2_s4_pk3n3_gap_bn`, CPU, FP32->fused QAT->INT8) exit 0;
29 tests pass on PCAD. PCAD synced to 6bb41a5 with clean code (backup `~/dnn_study_prepull_backup_20260930.tar.gz`, old
rsynced edits in `git stash`, 269 identical untracked files moved to `~/dnn_study_prepull_untracked_20260930/`).
Gate submitted 2026-09-30: jobs 826909 (`mixed_kernel_comparison/alexnet_3x3_gap`), 826910
(`geometry_controls/alexnet_adapted_orig_gap`), 826911 (`kernel_size_comparison/vgg16`, no observer override).

Waves submitted without waiting for the gate (2026-09-30): the gate only tests QAT/INT8, and FP32 -- most of each new
run's cost -- doesn't depend on it; if the gate fails, those runs only redo QAT (same archive + resubmit). Held for the
gate: the 41 other QAT-only reruns (pure QAT, wasted whole if the fix isn't enough). PCAD's QOS caps a user at **50 jobs
pending + running** (MaxSubmitJobs; the association shows none, the QOS does), so submit-sweep stopped after 50:
`phase_11_families` 17 (826912-826928), `phase_11_factorial_core` 30 (826929-826958). The other 6 core + 153 ext cells go
through `scripts/pcad/feed_queue.sh ~/queue_phase11.txt` (setsid/nohup on the PCAD login node, log `~/queue_phase11.log`):
one submit per free slot, max 48 queued, QOS rejections requeued at the head. After the gate passes, the 41 QAT reruns
are prepended (`scripts/pcad/rerun_qat_fused.sh <experiment>/<model>`, one line each).

Login-node load (measured 2026-09-30): the feeder idles at 3 MB + one 0.02 s `squeue` per 10 min, but every real submit
cost ~9 s CPU / ~640 MB because the dirty-code guard imported `ml` (torch). `scripts/cluster.py` now runs the git check
itself (its `CODE_PATHS` asserted equal to `ml.runtime.CODE_PATHS` in tests/test_config.py), and `feed_queue.sh` re-execs
under `nice -n 19 ionice -c3` and waits 60 s after each submit, so a burst of freed slots is one light submit a minute.

## Fused-QAT gate result + quantized GAP + val-calibrated observers (2026-09-30)

**Gate (jobs 826909-826911, code 9900c8a).** Fusion works: fused `alexnet_3x3_gap` INT8 35.52 -> 44.14, fused
`alexnet_adapted_orig_gap` 31.51 -> 42.39, INT8 ECE ~0.21 -> ~0.05, FP32 fields unchanged. But the conversion still lost
2.4 / 3.1pp (fake-quant 46.57 / 45.54), and `vgg16` without its override collapsed (QAT 0.50%). Neither is fusion.
All three runs were deleted and their QAT redone with the fixes below; the 48 jobs queued behind them were cancelled
before any started (all 3 used pre-fix code).

**Quantized GAP (root cause of the 2-3pp, measured by inference on the gate checkpoints).** Layer by layer, INT8 matches
fake-quant to < 0.04 LSB on average except at `AdaptiveAvgPool2d`: eager fbgemm pooling keeps its *input's* qparams, and
QAT has no observer after the pool, so the fake-quant model never sees that rounding. The GAP input's per-tensor scale is
set by rare peaks (1.13 / 1.74 from maxima ~144 / ~220), so 58% / 66% of channel means fall below one step and round to 0.
Top-1 over the 10k val split:

| | alexnet_3x3_gap | alexnet_adapted_orig_gap |
|---|---|---|
| fake-quant (QAT eval) | 46.55 | 45.24 |
| fake-quant, GAP rounded as in INT8 | 44.70 | 42.51 |
| INT8 as converted | 44.21 | 42.36 |
| INT8, float GAP + fitted requant | 46.45 | 45.13 |

Fix: `ml/quantization.py:requantize_avg_pools` (called by `prepare_qat_model`) wraps every AvgPool2d/AdaptiveAvgPool2d as
DeQuantStub -> pool -> QuantStub, i.e. int32 accumulate + requantize to the pool output's own scale -- what integer-only
inference does (TFLite's MEAN, TensorRT), and QAT now simulates it exactly (Jacob et al. 2018: training must simulate the
inference arithmetic). Check on the gate checkpoints (only the new observer calibrated, on train batches): INT8 46.47 vs
fake-quant 46.63, and 45.17 vs 45.08; fake-quant/INT8 top-1 agreement 0.75 -> 0.91. >= 96 of the 207 queued models have a
real-averaging pool on the INT8 path (GAP heads and several FC heads), so without it the head/BN factors' INT8 effects
would carry this artifact. A pool fed a float tensor after convert (Phase 8's attention-excluded heads) stays a float pool.
`tests/test_quantization.py::test_int8_avg_pool_requantizes_instead_of_inheriting_its_input_scale` fails on the old code.

**Val-calibrated observers.** `FakeQuantize` ignores `eval()`, so every per-epoch validation pass updated the activation
ranges from the val split -- for the first 5 QAT epochs of every model, and all 100 of vgg16's. `ml/trainer.py:
frozen_observers` now disables them in `_validate`/`evaluate` and restores each flag
(`test_validation_does_not_calibrate_qat_observers_on_val_data`).

**vgg16 (not fusion).** Its FP32 last stage is heavy-tailed: `features.37` max ~398, p99.9 ~114, typical values < 1. The
per-tensor 7-bit minmax scale (2.6) zeroes 96% of the nonzero activations, so the freshly calibrated QAT model (no step
taken) is already at 0.49%; SQNR through `classifier.0/3` is ~0 dB. `qat_disable_observer_epoch=None` is back as the one
documented protocol deviation (allowed by name in `tests/test_config.py`); with the val fix, its live observers now
adapt on train data only. Untested fused -- vgg16 is in the new gate. More principled alternatives (learned clipping:
PACT, LSQ) would change every model's QAT and were not taken.

**Rerun scope.** Every Phase 11 QAT now comes from one code version: `scripts/pcad/rerun_qat_fused.sh` gains the 5 runs
that were fused correctly all along but share the GAP/val defects (`alexnet_3x3_gap_bn`, `alexnet_bottleneck`,
`alexnet_fire`, `alexnet_mixed_bn`, `alexnet_mixed_fc_bn`; `alexnet_stacked_fc_nobn` is skipped -- its FP32 is dead at
0.5%). Queue (one `feed_queue.sh`): gate (the 3 runs above) -> `phase_11_families` -> `factorial_core` -> `factorial_ext`
-> the other 46 QAT reruns. Move those 46 up once the gate passes: INT8 within ~0.5pp of fake-quant on both AlexNets,
and vgg16's QAT climbing past ~3% by epoch 15.

Known limitation, unchanged and uniform across runs: the best epoch is selected on the same val split that is reported
(no held-out test split), a small optimistic bias.

## Saving audit before the rerun (2026-09-30)

A 1-epoch local run of `alexnet_fx_k3_s2_pk2n2_gap`, `resnet18tv` and `vgg16` (outputs kept, every artifact reopened)
plus a simulated `rerun_qat_fused.sh` on it found three pre-existing saving defects, all fixed before any job of the
rerun started (the 27 already-submitted jobs were held, the feeder paused, then both resumed on the fixed commit):

- **INT8 artifact unloadable.** `torch.save(int8_model)` pickled the module; quantized convs don't unpickle their
  nn.Module internals (`'ConvReLU2d' object has no attribute '_modules'`), so no `qat_<m>.pth(.gz)` ever written could be
  loaded back -- same machine, same torch. Metrics were unaffected (computed in-process). Now a state_dict (loads with
  `weights_only=True`), rebuilt by `ml.quantization.load_int8_model`; size identical to ~0.05%, so `int8_size_mb` stays
  comparable. Every `qat_*.pth.gz` committed before this is a dead pickle; the QAT best checkpoint (PCAD) regenerates it.
- **QAT rerun wiped the FP32 training record.** The summary is rewritten; its FP32 training fields come from the fit
  history. With no `<m>_resume.pth` (vgg16's PCAD dir) the skip path had none -> `final_train_loss`, `avg_epoch_time_s`,
  hardware/energy averages became None; with one, the no-op resume added its reload time to `total_training_time_s`.
  A run that trains no new FP32 epoch now keeps the prior summary's values (`_FP32_TRAINING_FIELDS`, scripts/train.py).
- **Summary top1/top5 were macro-averaged.** `Trainer.evaluate` used torchmetrics' default `average="macro"` (mean of
  per-class accuracy); the random 90/10 split has 31-78 val images per class, so it drifted up to ~0.2pp from the
  standard (micro) top-1 that `_validate` logs per epoch -- e.g. the gate's `alexnet_3x3_gap` best_val_top1 46.95 vs
  fp32_top1 46.82 on the same weights. Now micro. Every committed summary top1/top5 is macro; for runs with saved logits
  (Phase 11, 2026-09-13+) micro is recomputable from `*_val_logits.npz`, and every Phase 11 rerun re-evaluates FP32.

Tests: `test_saved_int8_artifact_reloads_and_reproduces_the_reported_int8_logits`,
`test_qat_rerun_keeps_the_fp32_training_record[resume|no resume]`, `test_evaluate_reports_the_standard_micro_top1`
(each fails on the old code).

## Gate on d2f4fdc + vgg16_2x2 joins vgg16's observer deviation (2026-10-01)

**Gate (jobs 827240-827242, code d2f4fdc).** Both AlexNets pass, conversion now within 0.4pp of fake-quant (FP32 fields
preserved, provenance clean):

| run | FP32 | QAT | INT8 | INT8 before (unfused, 2026-09) |
|---|---|---|---|---|
| `mixed_kernel_comparison/alexnet_3x3_gap` (827240) | 46.95 | 46.79 | 46.39 | 35.52 |
| `geometry_controls/alexnet_adapted_orig_gap` (827241) | 45.50 | 45.44 | 45.34 | 31.51 |

`vgg16` (827242) with live observers: QAT val 1.96% at epoch 10 -> 27.4% at 15 -> 48.0% at 45 (FP32 47.71).

**Queue audit.** The 255 feeder lines (`~/queue_phase11.txt` + `.done`) are exactly the expected set -- 17 families,
36 core, 153 ext, the 49 `rerun_qat_fused.sh` runs -- no duplicate, each through the right path (rerun vs fresh
submit), every one of the 208 factorial cells in core/ext/`FX_EXISTING`. Only `head_bn_ablation/alexnet_stacked_fc_nobn`
(dead FP32) is out, on purpose. Local structural check of the 246 queued models (fused QAT copy: no free BN; every
module avg pool wrapped; INT8 converts and runs): all pass. `mobilenetv2`/`resnet18tv` drift more between fake-quant
and INT8 on synthetic calibration (logit rel. error 0.21/0.11 vs <= 0.07 elsewhere) -- per module the INT8 output is
within ~0.2 LSB mean of its QAT twin, so it is depth accumulation, not a mis-simulated op. `mobilenetv2`'s functional
GAP (torchvision) is not wrapped by `requantize_avg_pools`; turning it into a module changed neither error. Check both
models' QAT -> INT8 gap when they land.

**vgg16_2x2.** It was in the rerun list on the default schedule (observers frozen at epoch 5), the schedule that
collapsed fused `vgg16`. Freshly calibrated fused QAT, no step taken, on the PCAD FP32 checkpoints (1024 val images,
8 train batches of calibration):

| | FP32 | eval-mode calibration | train-mode calibration (BN batch stats) |
|---|---|---|---|
| vgg16 | 47.6 | 47.8 | 3.4 |
| vgg16_2x2 | 55.0 | 2.0 | 1.3 |

So `vgg16_2x2` starts worse off than `vgg16`, and the pair is the Phase 11 VGG kernel contrast -- different QAT
schedules would add a second variable to its INT8 delta. `vgg16_2x2` now registers `qat_disable_observer_epoch=None`
too (`tests/test_config.py` allows exactly the pair). Correction to "Fused-QAT gate" above: the 0.49% "before any step"
reproduces only with train-mode calibration; the same `vgg16` checkpoint calibrated in eval mode keeps 47.8%, so the
start-of-QAT collapse is a BN batch-stat vs running-stat range mismatch, not the per-tensor scale alone.

**Queue reordered (the 46 QAT reruns first, as planned once the gate passed).** Prepending them to the feeder file
alone would not have moved them: the 50-job QOS cap was full with 47 never-started families/core jobs (~7 h each), so
the reruns (~1 h each) would have entered Slurm only after those, ~5-7 days later. Feeder stopped, the 47 *pending*
jobs cancelled (`scancel --state=PENDING`; none had started, nothing lost), `~/queue_phase11.txt` rewritten (backup
`.bak_20261001`) as 46 reruns -> 17 families -> 36 core -> 153 ext, `vgg16_2x2` last among the reruns so it starts
after vgg16's INT8 lands; feeder restarted (first reruns 827742-827744). Stale-checkpoint audit before that: the
family/factorial run dirs hold no checkpoint yet; each of the 46 reruns has a complete FP32 (`epochs_used` = 500, so
its FP32 "resume" is a no-op) and all three old QAT files, which `rerun_qat_fused.sh` moves to the archive before
submitting (checked on the first two: 0 `qat_*.pth` left in the run dir). Every checkpoint load is strict, so an
architecture drift fails the job loudly; a forward-only drift would show as the rerun's re-evaluated `fp32_top1`
differing from the old summary's `best_val_top1` (same weights, same split -- the gate: 46.95/46.95, 45.50/45.49).

**Protocol audit** (every Phase 11 summary's recorded config; the 3 gate runs from their archived copy, which holds
the FP32 run's config). Identical across all 55 FP32 runs: `training` (500 ep, lr 3e-4, wd 5e-4, label smoothing 0.1,
AMP, no early stopping, no warmup, cosine T_max = epochs), `data` (bs 64, 4 workers, 90/10 split), `qat` (100 ep,
lr 1e-5, BN freeze 3, observer freeze 5), uniform_hparams, stages; all on tupi RTX 4090, same torch/CUDA/cuDNN/Python;
every one at `epochs_used` = 500. Differences, all known: seed 43/44 (the replicates); `persistent_workers` -- 50 runs
recorded **true**, 5 false, so `configs/runtime/pcad.yaml`'s "every Phase 11 run used false" was wrong (comment fixed,
value kept: every run since 2026-09-30, all QAT and all new FP32, uses false). It does not change training: the four
train augmentations draw only from torch's RNG (checked in torchvision 0.20's source), which the loader reseeds every
epoch either way; `worker_init`'s `random.seed` reaches nothing. The FP32 loop (optimizer, scheduler, loss, AMP,
augmentation, sampler, best-epoch selection) is unchanged from 120c5da to HEAD -- only `frozen_observers` (no-op
without FakeQuantize), the micro `evaluate` (reporting) and qat_wino code moved -- so the 206 new FP32 runs train
like the reused ones. Every QAT/INT8 of the report now comes from the current code: QAT starts from `<m>_best.pth`
(the best FP32 epoch, `build_qat`), INT8 converts the best QAT epoch (`fit()` reloads `qat_<m>_best.pth`, observer
scales included). Starting points by design: init per architecture family (`AlexNetAdapted` and so every factorial
cell = PyTorch default; the two AlexNetTV runs mapped into the factorial predate `he_init`, so default too; the
`kernel_size_comparison` trio still mixes inits, see "Geometry confound" item 3), ImageNet weights for the `_pt`
cells, `alexnet_tv`, `mobilenetv2` and `resnet18tv`. Not bitwise reproducible (AMP, no
`torch.use_deterministic_algorithms`), and a QAT rerun starts from a different RNG state than a same-job QAT.

Left as is, not worth changing code under 206 pending jobs: `scripts/train.py`'s `no_new_fp32_epoch` (an FP32
retrain with the same `epochs_used` over an old summary would keep the old timing fields -- no queued run does that),
and `analyze_geometry.load`'s `post_fix = "git_dirty_files" in prov` (true for 855a492..9900c8a too, but no run made
on those commits survives).

## Float logits layer (2026-10-02)

**Audit of the 15 runs done on d2f4fdc/eb2557d** (the 3 gates + 12 reruns). Data and artifacts check out:
- the 90/10 split reproduces exactly on the laptop (same labels in all 15 `*_val_logits.npz`, no train/val
  overlap, per-class sd 6.97 ≈ binomial);
- top-1, ECE and agreement recomputed from the saved logits match the summaries;
- `load_int8_model` on the saved `qat_<m>.pth` reproduces the saved INT8 logits **bit for bit** (5 AlexNets + vgg16).

One measurement artifact: the logits Linear's output got the same 8-bit fake-quant as every activation. So QAT/INT8
logits had only 8–31 distinct values per image (FP32: 95–160, fp16-limited). Consequences:
- 14–31% of val images tied for top-1 (vgg16 7%), and 47–82% tied at the 5th/6th place, so the reported top-5 depended
  on the tie-break (torch.topk vs argpartition: up to 0.5 pp);
- best-epoch selection picks the luckiest tie-break, putting the reported QAT top-1 on average +0.20 pp (14/15
  positive) above the random-tie-break expectation, and INT8 +0.10 pp;
- re-evaluating the saved QAT checkpoints with only the last fake-quant disabled cost nothing on the GAP heads (top-1
  −0.6..+0.0 pp vs the reported first-index number). `alexnet_smallkernel_fc` gained +0.40 top-1 and +0.97 top-5
  (44.55→44.95, 65.19→66.16);
- corr(FP32→INT8 drop, % ties) = −0.61. Part of "FC heads lose more under INT8" was this grid, not weight/activation
  quantization.

**Change.** `ml/quantization.py:keep_logits_float`, applied by `build_qat_from_model`, the path of every real run:
- the logits layer is the last Conv/Linear to run on a 64×64 probe, found in execution order (quantizable ResNet18
  registers its input QuantStub after `fc`);
- it becomes DeQuantStub → float Linear (`qconfig=None`);
- any head other than "Linear followed only by DeQuantStub" fails loudly.

Checked on every registry model: the 91 non-factorial ones plus one per factorial cell type. Every Phase 11 head is a
Linear + DeQuantStub. The only failures predate the change: `*_fpga`/`*_orig` never take the fbgemm INT8 path, and
`alexnet_se`.

INT8 now means every conv and hidden Linear in INT8 and the logits layer in FP32. `int8_size_mb` grows by that layer's
FP32 weights: +0.14 MB (+6%) on the GAP AlexNets, +2.3 MB (+4%) on the FC ones.

Summaries carry `qat_float_logits: true`, and `analyze_geometry.load` treats any qat/int8 without it as superseded.
That replaces the `git_dirty_files` proxy, which every run since 09-30 satisfies.

Not changed: `quantization_advanced.prepare_sim` (Phase 9 mixed-precision PTQ), `qat_wino`, Phase 7's own QAT
builders (backbone only, heads already FP32), and the INT8 results already recorded for phases 6/9.

**Rerun scope.** The 15 runs above, archived with
`ARCHIVE=outputs/pcad/archive_quantized_logits_qat scripts/pcad/rerun_qat_fused.sh RUN...` and resubmitted. Every
queued job (34 QAT reruns, 206 new runs) imports the new code at start; the 48 pending were held before the pull.
Gate first: `mixed_kernel_comparison/alexnet_3x3_gap` (GAP) and `head_bn_ablation/alexnet_smallkernel_fc` (FC). The
other 47 stay held until both pass:
- exit 0, QAT 100/100;
- `fp32_top1` unchanged (46.95 / 45.55);
- the flag present, with clean provenance;
- ~200 distinct logits per image;
- QAT−INT8 < ~0.5 pp;
- `int8_size_mb` ≈ 2.37 / 56.8.

**Update (2026-10-02 ~11:30).** Gate skipped at the user's request: all 49 jobs released at once. The criteria
above became first-landing checks, not a hold.

## VGG factorial + wave-1 priority (2026-10-02)

**Why.** The AlexNet factorial (`alexnet_fx_*`, 208/208 cells queued or reused) had no counterpart in a deeper,
natively-3×3 family, and only one mixed pattern (3-2-3-2-3). `VGG16(kernel_size=2)` can't be extended to it: its 1/0
padding alternation keeps the pooled sizes only under MaxPool 2×2, so with a 3×3 pool the map size would depend
on the kernel pattern.

**Model.** `models/baselines.py:VGGAdapted` is VGG16 (cfgs["D"] + BN) with one knob per factor:
- kernels: 3 or 2 per conv. 2×2 uses a right/bottom ZeroPad2d, as `AlexNetAdapted` does, and pads 0 on a strided stem.
- stem_stride: 1 / 2.
- pool_kernel: 2 / 3. The 3 is MaxPool(3, 2, padding=1), which changes only the overlap, never the map size.
- pool_count: 5 / 4.
- head: GAP / FC / FC + Dropout 0.5.

Final map at 64×64, identical across kernel patterns and pool kernels: s1/n5 2×2, s1/n4 4×4, s2/n5 1×1, s2/n4 2×2.
s1/n5 and s2/n4 both end at 2×2, which separates final map size from where the resolution drops.

The defaults are `VGG16(kernel_size=3)` layer for layer, with the same init. So vgg16's run is the
`vgg_fx_k3_s1_pk2n5_fc_d` cell (`VGG_FX_EXISTING`), and `vgg16_2x2` is not a cell.

BN is fixed, not a factor: a plain VGG16 stays at ln(200) from scratch (jobs 821246/7).

`pretrained=True` loads torchvision's `vgg16_bn`: its convs and BNs, plus the first two Linears when the head is FC.
vgg16_bn's conv bias is folded into BN's running_mean, since our convs are bias-free; the test checks the eval
output matches. The weights were copied into PCAD's `~/.cache/torch/hub/checkpoints`, md5 checked.

**Cells.** `ml/model_registrations.py` registers all 168:
- 6 patterns × 2 strides × 2 pool kernels × 2 pool counts × 3 heads;
- + 24 `_pt` cells (3×3 only).

The 6 patterns are k3, k2, alt32, alt23, early3 (stages 1–3 at 3×3) and early2. The four mixed ones each put 6–7 of
the 13 convs at 3×3, so they compare order and position at roughly equal proportion.

Every cell keeps vgg16's live QAT observers, so the family has one protocol. `tests/test_config.py` now allows the
deviation for `vgg_fx_*` as well.

**Wave 1** (`configs/experiments/phase_11_vgg_factorial.yaml`, 32 runs):
- kernel {k3, k2, alt32} × stride {1, 2} × pool count {5, 4} × head {FC, GAP}, with pool 2×2 and no Dropout: 24 runs;
- {alt23, early3, early2} × VGG's own geometry × {FC, GAP}: 6 runs;
- 2 pretrained cells, each paired with a from-scratch twin: `k3_s1_pk2n5_fc_d_pt` with vgg16, and
  `k3_s1_pk2n5_gap_pt` with `k3_s1_pk2n5_gap`.

Later waves (pool kernel 3, Dropout, the mixed patterns at other geometries) need only a yaml.

**AlexNet wave 1, same four factors.** kernel {orig, k3, k2, mix} × stride {2, 4} × pool {adapted pk2n2, torchvision
pk3n3} × head {FC, GAP}, with no BN, Dropout or pretraining. That is 32 cells: 11 reused, 21 queued. On PCAD those 21
lines were moved to the head of `~/queue_phase11.txt` (backup `.bak_20261002_wave1`).

**Queue on PCAD** (code 40937c0, pulled; `~/queue_phase11.txt` 238 lines, backup `.bak_20261002_vgg`):

| Order | What | Where |
|---|---|---|
| 1 | 49 QAT reruns | already submitted, pending in Slurm |
| 2 | 21 AlexNet wave-1 cells | queue lines 1–21 |
| 3 | 32 VGG wave-1 runs | queue lines 22–53 |
| 4 | 17 families, then the other 168 core/ext cells (BN, crossed pools, Dropout, pretraining) | lines 54 onward |

The reruns stay ahead because the feeder only submits below 48 queued jobs, and the reruns are older. Holding them
wouldn't free slots: held jobs still count toward the QOS limit.

The `vgg16_bn` ImageNet weights were copied into PCAD's shared `~/.cache/torch/hub/checkpoints` (md5 checked), so
the `_pt` jobs don't depend on network access from a compute node.

`num_workers` stays at 4 (`configs/data.yaml`), like every other run (user decision, 2026-10-02). The FP32 stage is
loader-bound (4–40% GPU utilization on the 4090s), but more workers would change each worker's augmentation random
stream relative to the runs already trained.

### QAT rerun coverage audit (2026-10-02)

The question: does every Phase 11 run with a usable FP32 get a QAT/INT8 from the current code? The inputs were
pulled from PCAD: every `phase_11_*` run dir's summary and checkpoint list, `squeue` (job → experiment via its
StdOut path) and the queue file. Result:
- **49 run dirs with a 500-epoch FP32 = 49 pending reruns**, matched one to one. Every pending run has its
  `<m>_best.pth` and no `qat_<m>_best/_resume.pth` left over. A leftover would make `scripts/train.py` skip QAT and
  leave the old INT8 in place.
- None is valid yet. The 15 that had finished on the 09-30 code were archived in wave 2 (float logits) and resubmitted.
- The 20 cells the factorials reuse from earlier runs (19 in `FX_EXISTING`, `vgg16` in `VGG_FX_EXISTING`) are all
  among the 49.
- Every model of every finished Phase 11 yaml is covered, with three explained exceptions:
  - `alexnet_stacked_fc_nobn` (FP32 0.50%, dead) is left out on purpose.
  - `mixed_kernel_comparison.yaml` still lists `alexnet_mixed`/`alexnet_stacked`. Their default-init runs were moved
    aside as `*_preheinit`, and the canonical `he_init` runs are `head_bn_ablation`'s, which are pending.
  - `mixed_kernel_comparison_early2_retry.yaml` files into `mixed_kernel_comparison/alexnet_tv_mixed_early2` via its
    `name:`, which is pending.
- The other run dirs are kept only for provenance and are not cells of anything: `vgg16_original`,
  `alexnet_tv_scratch_dead_heinit`, `alexnet_tv_mixed_early2_dead_seed42`, `alexnet_{mixed,stacked}_preheinit`.
- `families`, `factorial_core/_ext` and `vgg_factorial` have no FP32 yet: they are new runs in the feeder queue.

Check as they land: `qat_float_logits` true, QAT 100/100, `fp32_top1` equal to the archived summary's, QAT−INT8 < ~0.5 pp.

## Literature-standard INT8 + held-out test set (2026-10-03)

**Why.** Every choice in the QAT/INT8 path and in the evaluation should be one a reference already justifies, so
the paper needs a citation, not an explanation. An audit against the references found five deviations:
- activations were **7-bit**: `tq.get_default_qat_qconfig("fbgemm")` sets `reduce_range=True` (0..127), fbgemm's
  workaround for int16 saturation on CPUs without AVX-512 VNNI (checked in torch 2.5.1's source);
- the logits Linear had **FP32 weights**;
- every FC head except vgg16's ran its **Linear-ReLU unfused** (observer before the ReLU) -- an INT8 handicap only
  FC heads had, i.e. a confound in the head factor's INT8 effect; residual blocks ran add then a standalone ReLU;
- the best epoch was **picked and reported on the same 90/10 split**, which also moves with the seed;
- `Trainer.benchmark` timed the **DataLoader** along with the model.

**Change** (QAT/INT8/eval side; the FP32 recipe changed the same day -- next section -- so every Phase 11 run is
retrained, not only the 49 QATs):

| Choice | Reference |
|---|---|
| 8-bit per-tensor affine activations, EMA min/max, BN folding (`INT8_QAT_QCONFIG`, onednn's QAT qconfig) | Jacob et al., CVPR 2018; Krishnamoorthi 2018; affine costs activations nothing over scale quantization (Wu et al. 2020 Sec. 3.3) |
| Per-channel symmetric weights in [-127, 127] | Wu et al. 2020 Sec. 6; LiteRT int8 spec |
| Inputs and weights of every Conv/Linear quantized; logits output FP32 (`_FloatLogits`: INT8 input + weights, stored as int8); pools requantized as the next layer's input | Wu et al. 2020 Sec. 4 ("An operation is quantized by quantizing all of its inputs (e.g. weights and activations). The output of a quantized operation is not quantized to int8 because the operation that follows it may require higher precision") and Sec. 3.3 (Eq. 10: integer GEMM, then a floating-point rescale). Not Sec. 5.1 (Partial Quantization: inputs and computation left in float), cited here until 2026-10-04 |
| Activation fused into its producer (`fuse_sequential_relus`, `FloatFunctional.add_relu`) | Jacob 2018; PyTorch `fuse_modules`; LiteRT fused activations |
| QAT 50 ep (1/10 of FP32's 500 ep), same optimizer, lr 1e-4 (1/100 of FP32's 0.01) cosine to 1e-6 (1/100 of that) (`_protocols/no_patience.yaml`) | Wu et al. 2020 App. A.2 |
| Observers update during the first 4 QAT epochs, BN stats during the first 3 | torchvision `references/classification/train_quantization.py` defaults (`--num-observer-update-epochs 4`, `--num-batch-norm-update-epochs 3`, "number of total epochs to update"); its loop freezes after epoch N, i.e. one epoch later (5 and 4) |
| Best epoch on the 90/10 split, reported on Tiny ImageNet's official val (`create_test_loader`, 10k) | Cawley & Talbot, JMLR 2010 |
| 95% Wilson CI; exact McNemar between two models on the same test images (`ml/reporting.py`) | Wilson 1927; Dietterich, Neural Computation 1998 |
| Seed-to-seed spread as the noise floor (`noise_band`); bootstrap CI of the factorial's matched-pair medians | Bouthillier et al., MLSys 2021; Efron & Tibshirani 1993 |
| Latency: `torch.utils.benchmark` median + IQR on one device-resident batch, fixed threads | PyTorch benchmark utilities |
| 15-bin ECE; mixed-precision training, FP32 eval (unchanged) | Guo et al. 2017; Micikevicius et al. 2018 |

Kernels: `QUANT_ENGINE = "onednn"`, set by `convert_to_int8` (the runtime yamls' `quantized_engine` is gone). INT8 vs
its own fake-quant on this laptop (i7-13650HX, AVX-VNNI but no AVX-512), random weights, SQNR in dB:

| | alexnet_3x3_gap | alexnet_mixed_fc_bn | alexnet_residual | resnet18tv | mobilenetv2 |
|---|---|---|---|---|---|
| onednn, 8-bit (now) | 50.8 | 18.0 | 18.7 | 24.4 | 13.2 |
| fbgemm, 7-bit (until today) | 48.4 | 12.7 | 13.2 | 19.3 | 7.2 |
| fbgemm, 8-bit | 42.7 | 14.2 | 17.3 | 21.6 | 10.0 |

onednn is the most faithful everywhere; fbgemm at 8 bits is worse than at 7, the saturation `reduce_range` exists for.
The low numbers of the BN/residual nets are backend-independent: per-block hooks on resnet18 show the error growing
~3 dB per block from 42 dB at conv1, i.e. 1-LSB rounding differences amplified by random weights, not one broken op.
The real check is on trained weights: summaries now carry `agreement_qat_int8` (test set).

Summaries carry `quant_protocol: "2026-10-03"`, `test_{fp32,qat,int8}_{top1,top5,ece}` and `*_test_logits.npz`;
`analyze_geometry.load` reads the test numbers and treats any other protocol as superseded (shown faded, from its
validation-split numbers). `build_cross_phase_results` labels Phases 1-9's INT8 `legacy` (7-bit activations,
validation split) -- kept, not rerun.

**Rollout** (superseded by the next section). The 49 pending QAT reruns were held (`scontrol hold`) before any could
start on the old code; with the FP32 recipe changing too they were cancelled, never run.

## One recipe, every number from a reference (2026-10-03)

**Why.** Every QAT was being redone anyway, so the FP32 recipe was the only thing still without a citation -- and
the cheapest moment to change it (49 of the program's runs existed). The old recipe had three unreferenced choices:
AdamW lr 3e-4 with wd 5e-4 (decoupled, so it shrank the weights only ~5% over 500 epochs; the usual AdamW value is
0.01-0.05), RRC(0.7-1) + 15° rotation + AutoAugment, and PyTorch's default init in the factorial cells but He init
elsewhere. Decision (user, 2026-10-03): adopt a fully referenced recipe and retrain the whole Phase 11 program on it,
gated by a pilot of the cells most likely to break.

**FP32 recipe** (`configs/experiments/_protocols/no_patience.yaml`; every `phase_11_*.yaml` extends it and
`tests/test_config.py` fails any that drifts):

| Choice | Value | Reference |
|---|---|---|
| Optimizer | SGD, momentum 0.9, L2 weight decay 5e-4 | Krizhevsky et al., NeurIPS 2012 (AlexNet); same values in Simonyan & Zisserman, ICLR 2015 (VGG) |
| LR, batch | 0.01, 128, for every net | Krizhevsky et al. 2012 (VGG's paper: the same 0.01 at batch 256) |
| Schedule | cosine annealing to 0, no warmup | Loshchilov & Hutter, ICLR 2017 (replaces AlexNet's /10 on plateau); warmup is for large-minibatch LR scaling (Goyal et al. 2017), AlexNet used none at this lr/batch |
| Budget | 500 epochs, fixed, no early stopping; best epoch picked on the 90/10 split | Li, Yumer & Ramanan, ICLR 2020 (fixed budget, LR decayed to zero by its end); Cawley & Talbot, JMLR 2010; the 90/10 hold-out of the train set: He et al., CVPR 2016 Sec. 4.2 ("determined on a 45k/5k train/val split") |
| Augmentation | 4-px pad + random crop + horizontal flip, then AutoAugment's ImageNet policy | He et al., CVPR 2016 Sec. 4.2; Cubuk et al., CVPR 2019 |
| Init | He normal (fan_out) on convs, N(0, 0.01) on Linears, in every from-scratch model | He et al., ICCV 2015; Krizhevsky et al. 2012 (the Linear std); torchvision's VGG init |
| Loss | cross-entropy, label smoothing 0.1 | Szegedy et al., CVPR 2016 |
| Precision | mixed-precision training, FP32 evaluation | Micikevicius et al., ICLR 2018 |
| Pretrained cells (`_pt`) | the same recipe -- pretraining is the only variable of their contrast | design choice of the factorial; at lr 0.01 x 500 epochs it is retraining from a pretrained init, where a long from-scratch schedule closes the gap (He, Girshick & Dollar, ICCV 2019, "Rethinking ImageNet Pre-training") |

QAT, INT8 and evaluation: the table of the previous section (QAT = Wu et al. 2020 App. A.2 applied to this recipe:
50 ep, SGD, lr 1e-4 cosine to 1e-6).

**What no single reference fixes.** The 500-epoch budget: no Tiny ImageNet paper prescribes one. 500 epochs = 352k
iterations at batch 128, between CIFAR's long schedules (WRN 200 ep = 78k, DenseNet 300 ep = 234k) and ImageNet's
(ResNet 600k at batch 256, AlexNet ~844k at batch 128); returns diminish with budget (Wightman et al. 2021: 100/300/600
ep -> 78.1/79.8/80.4%, though their A3/A2/A1 procedures differ in more than epochs, e.g. A3 trains at 160 px). Under the old recipe all 51 finished FP32 runs had converged (median best epoch 423, median
gain of the last 100 epochs +0.09 pp, max +0.53). Under the new one this is re-checked per run, not assumed:
`analyze_geometry.convergence()` flags any run whose last-20%-of-epochs gain exceeds the seed noise band
(Bouthillier et al., MLSys 2021). Batch size, `num_workers` (4) and the 90/10 split are protocol constants, identical
for every run.

**Code.** `TrainerConfig.optimizer/momentum/eta_min`, `DataConfig.train_aug` (old values kept as the defaults, so
Phases 1-10 configs are unchanged); `he_init` in every from-scratch class -- an init audit over all 279 Phase 11
models (last Linear std == 0.01) caught `AlexNetTV`'s GAP head still on PyTorch's default, fixed (resnet18tv /
mobilenetv2 are pretrained, their new head on torchvision's default); `load_profile` now resolves `extends:` when
given a file path (it silently trained a path-loaded config on the bare defaults); `dataset_fingerprint` (SHA-256 of
train/ and val/ file list + sizes) in the provenance (Pineau et al., JMLR 2021); `holm()` adjusts the contrast
table's ~35 McNemar p-values (Holm 1979); worker seeding follows PyTorch's reproducibility notes (`seed_worker`).
Not adopted: `torch.use_deterministic_algorithms` -- `AdaptiveAvgPool2d`'s CUDA backward has no deterministic kernel,
and PyTorch promises no bit-exactness across versions/platforms anyway; seeds, `cudnn.deterministic`, pinned
`requirements.txt` and the recorded git/CUDA/GPU/dataset provenance are what the checklists ask for.
`phase_11_reuse_old_init.yaml` and `phase_11_mixed_kernel_comparison_early2_retry.yaml` are deleted: the first
re-QAT'd a superseded checkpoint, the second trained the same slot as its parent yaml (He init is now universal).

**Smoke** (laptop, 2026-10-03, real data, `alexnet_3x3_gap_bn` + `alexnet_3x3_fc`, 2 FP32 + 2 QAT epochs): resolved
config = the table above; lr 0.01 -> 5e-3 -> 0, QAT 1e-4 -> 5.05e-5 -> 1e-6; FP32 -> QAT -> INT8 -> test set end to
end; INT8 artifact 1/4 of FP32 (the logits weights are int8 too); INT8 vs its fake-quant: logit SQNR 40.2 / 38.4 dB,
top-1 agreement 0.980 / 0.979. The disagreements are near-ties of a 2-epoch model (median QAT top-2 margin 0.005 on
them vs 0.14 over all images), so the `agreement_qat_int8 >= 0.99` gate applies to trained runs.

**Superseded.** Every `outputs/pcad/phase_11_*` run (old recipe) moves to `outputs/pcad/archive_adamw_recipe/` on
PCAD before anything is submitted (`scripts/train.py` would otherwise resume from the old checkpoints). The tracked
summaries stay in git until each new run overwrites its own; `analyze_geometry.load` shows none of their numbers
(no `quant_protocol`).

**Program = the full factorial.** `phase_11_vgg_factorial_ext.yaml` (135 cells) completes the VGG factorial, so every
registered cell of both factorials is queued: AlexNet 208 (kernel {11-5-3-3-3, 3x3, 2x2, 3-2-3-2-3} x stem stride
{2, 4} x pool kernel {2, 3} x pool count {2, 3} x head {GAP, FC, FC + Dropout} x BN, + pretraining on the 11-5-3 FC
no-BN cells), VGG 168 (6 kernel patterns x stem stride {1, 2} x pool kernel x pool count {5, 4} x head, +
pretraining on the 3x3 cells), plus the families, mixed-kernel, head/BN and seed-43/44 experiments: 424 runs. Cost,
from the old logs' 35-78 s/epoch on a 4090: ~5-11 h per AlexNet FP32 run, ~3,000-3,500 GPU-h in total, i.e. weeks on
tupi's six 4090s.

**Pilot first** -- the cells most at risk under a fixed, untuned lr 0.01 (every earlier collapse was a no-BN net stuck
at ln(200)): `alexnet_adapted_orig_fc` (11-5-3 no-BN FC) and `alexnet_adapted_2x2_fc` (2x2 no-BN FC) in
`phase_11_geometry_controls`, `vgg16` (deepest; its QAT collapsed with frozen observers under the old QAT) and
`alexnet_tv_scratch` (stride 4, original layout) in `phase_11_kernel_size_comparison`, `alexnet_3x3_gap_bn` (BN
folding on trained weights) in `phase_11_geometry_controls`. Gate: each FP32 leaves ln(200) early (val top-1 far above
the 0.5% chance level by epoch ~20); on completion exit 0, QAT 50/50, `quant_protocol` + test fields present,
`agreement_qat_int8 >= 0.99`. A cell that does not train is fixed globally (lr for all), never per cell. Then the
rest, in the existing priority: the earlier experiments' runs, AlexNet wave 1 (kernel x stride x pool x head), VGG
wave 1, families, the rest of the AlexNet factorial, VGG wave 2. (Superseded the same day by the next section: the
pilot jobs 828503-828507 were cancelled before starting and resubmitted under the new names.)

## Reduced design, descriptive names (2026-10-03)

**Why.** The old runs (AdamW recipe, validation split, seed 42) already sort the factors into two groups:

| Factor (matched pairs) | Effect on FP32 top-1 |
|---|---|
| Head GAP vs FC | +8 to +9 pp |
| Geometry (conv1 stride, pooling) | up to ~12 pp |
| ImageNet pretraining | +7 to +8 pp |
| BN | +3 pp |
| Dropout 0.5 on the FC head | +2 pp |
| **Kernel 11-5-3 / 3x3 / 2x2 at fixed geometry** | **1 to 3 pp** |
| Seed-to-seed noise band (2*sqrt(2)*pooled SD, 4 models x 3 seeds) | 1.0 to 1.8 pp |

The 424-run full factorial spent most of its runs crossing geometry with everything at one seed: precise where the
answer is already plain, unresolved on the study's own question -- the kernel effect sits inside the noise band, and
single-seed differences that small are not evidence (Bouthillier et al., MLSys 2021). Decision (user): keep only the
most informative runs, replicate the main contrast, and name every run by what it is.

**Design** -- 130 runs instead of 424 (~1,000 GPU-h instead of ~3,400), in queue priority:

| # | Experiment | Question | Runs |
|---|---|---|---|
| 1 | `phase_11_kernel_head_bn` (+ `_seed43`, `_seed44`) | Main question: what the kernel restriction costs, and whether head/BN change it. Kernel {11-5-3, 3x3, 2x2, alternating 3-2} x head {GAP, FC} x BN, 64px geometry (8x8 map), 3 seeds | 48 |
| 2 | `phase_11_kernel_geometry` | Does the kernel effect depend on how the net downsamples? 4 kernels x head x the other 3 of stride {2, 4} x pooling {two 2x2, three 3x3}, no BN (incl. torchvision's layout, where a 2x2 kernel at stride 4 reads 25% of the pixels) | 24 |
| 3 | `phase_11_vgg_kernel_head` (+ `_seed43`, `_seed44`) | Does it replicate in a deeper BN net? VGG16 + BN at its own geometry: 6 kernel patterns x head {GAP, FC}, + VGG16's own FC + Dropout head for 3x3 and 2x2, + the 3x3 pretrained twin; 3x3 vs 2x2 x head at seeds 43/44 | 15 + 8 |
| 4 | `phase_11_dropout_pretraining` | The original AlexNet's other levers: FC + Dropout for the 4 kernels at both layouts (the 11-5-3 original-layout cell is AlexNet from scratch, every figure's baseline), + 2 pretrained/scratch pairs | 10 |
| 5 | `phase_11_stacked_narrow` | Compensating a 3x3-only net: depth (two 3x3 per stage x head x BN) and a narrow cheap net (x head) | 6 |
| 6 | `phase_11_families` | The compensation/hybrid tables of the report (+ `alexnet_bottleneck`, `alexnet_fire`) | 19 |

A fractional factorial (Box, Hunter & Hunter 2005; Montgomery 2017) was the alternative, but its resolution-V
estimates assume negligible 3-factor interactions, and the old geometry cells show a strong one (stride x pool kernel x
pool count set the final map together, and the FC head's size with it).

**Names** (`ml/model_registrations.py`, `CELL_FACTORS` holds each cell's factors):
`alexnet_<kernels>_stride<s>_<n>pool<k>x<k>_map<m>_<gap|fc|fcdrop>_<bn|nobn>[_pretrained]` and the same with `vgg16_`.
E.g. `alexnet_k2x2_stride4_3pool3x3_map1_fc_nobn` = 2x2 kernels, conv1 stride 4, three 3x3 max-pools, 1x1 last map, FC
head, no BN. `map` is computed from the built net (it depends on the kernel at stride 4: 3x3 for 11-5-3, 4x4 for the
small kernels with two 2x2 pools). `tests/test_registry.py::test_every_cell_name_says_what_the_net_is` reads every
factor back off all 382 built cells; `test_named_reference_cells_are_the_reference_nets` checks that the cells named
after AlexNet/VGG16 are those nets layer for layer.

**Removed.** The 11 superseded `phase_11_*.yaml` (factorial_core/_ext, geometry_controls/_factorial/_seeds_s43/_s44,
head_bn_ablation, kernel_size_comparison, mixed_kernel_comparison, vgg_factorial/_ext), `FX_EXISTING` /
`VGG_FX_EXISTING` (nothing is reused now), and the `alexnet_tv_mixed_*` / `AlexNetMixed` runs (the `kalt3-2` cells
cover mixed kernels at both layouts). The legacy registry names stay, for the archived runs.

**Pilot** (same 5 risky cells, new names): `alexnet_k11-5-3_stride2_2pool2x2_map8_fc_nobn`,
`alexnet_k2x2_stride2_2pool2x2_map8_fc_nobn`, `alexnet_k3x3_stride2_2pool2x2_map8_gap_bn` (kernel_head_bn),
`vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn` (= VGG16, vgg_kernel_head), `alexnet_k11-5-3_stride4_3pool3x3_map1_fcdrop_nobn`
(= AlexNet from scratch, dropout_pretraining). Gate as in the previous section.

**Analysis.** `factor_effects.factorial_cells` / matched pairs now read `CELL_FACTORS` (both families + stacked, with a
3x3 -> stacked contrast) and `analyze_geometry.BASE_KEY` is the new AlexNet-from-scratch name. The other figure code
(`plot_kernel_comparison.py`, `analyze_geometry`'s geometry/kernel-seed tables, `factor_effects`' hand-picked contrast
table) still keys on the legacy names: it gets rebuilt on these blocks when the first results land (core: mean and
95% CI over the 3 seeds, kernel x head x BN).

## Old runs archived, runs kept apart on every machine (2026-10-03)

The superseded Phase 11 runs sat at the live paths in git (`outputs/pcad/phase_11_*`, 319 tracked files) while PCAD had
already moved them to `outputs/pcad/archive_adamw_recipe/`, and their curated tables/figures sat where the new results
will land (`results/phase_11_*`, `results/figures_generated/phase_11_kernel_size_comparison/`). Now:
- git and PCAD hold them at the same path, `outputs/pcad/archive_adamw_recipe/` (+ `results/archive_adamw_recipe/`), each
  with a `SUPERSEDED.md`; PCAD's older superseded states (`archive_old_init`, `archive_unfused_qat`,
  `archive_quantized_logits_qat`) got one too. `.gitignore`'s one-off vgg16 QAT exception follows the move, plus a
  pattern for every VGG16 FC-head cell of the new design (~134M params, INT8 artifact over GitHub's 100 MB limit).
- `build_runs_index` indexes runs under a `SUPERSEDED.md` with `superseded=<archive>` and no phase (54 rows);
  `build_cross_phase_results` reads one label per live `results/phase_11_*` dir (seed replicates share model names) and
  never the archive; both CSVs regenerated -- the only rows that left are the 5 old Phase 11 ones.
- `scripts/train.py:refuse_foreign_run_dir`: a run dir whose `resolved_config.json` differs in data/training/qat/seed
  (the dataset path excepted) stops the run instead of being resumed or skipped -- a restored archive, an rsync to the
  wrong path or a reused experiment name can no longer mix two protocols. A Slurm requeue passes.

## Minimal design, symmetric 2x2 padding, scratch twins (2026-10-04)

**Why.** A review of the 2026-10-03 program found: two pretrained nets with no from-scratch twin, a 2x2 padding artifact
the size of the kernel effect, text that cited the wrong sections, and a 130-run program that would take weeks. User:
the fewest runs that still draw every figure, no seed replicates beyond a noise floor, every pretrained net with a
from-scratch twin, the 21 families kept, and the queue held until the pilot's full gate passes.

**2x2 padding: fixed, not only cited.** Every stride-1 2x2 conv of `AlexNetAdapted`/`VGGAdapted` was padded right/bottom
only (`ZeroPad2d((0, 1, 0, 1))`). Wu et al., NeurIPS 2019 ("Convolution with even-sized kernels and symmetric padding")
show that this shifts the map 0.5 px per layer toward one corner ("the shift problem", Sec. 3.1-3.2: the post-ReLU
values drift to the top-left), that such C2 nets fall behind C3 and saturate as depth grows (Sec. 4.1), and that their
symmetric padding (C2sp: four channel groups padded at four different corners, Sec. 3.3) gains 2.5% on ImageNet over C2
(Sec. 6). The kernel effects measured here are 1-3 pp, so the old padding would bias the 2x2 cost upward by about the
effect itself. `models/baselines.py:SymmetricPad2d` is C2sp; it replaces the old pad 1:1 (same Sequential indices, so the
fuse maps hold), stems with stride > 1 stay unpadded, and the conv after it is still a plain 2x2 conv (Winograd
F(m, 2)-eligible). VGG's stride-1 RGB stem has 3 channels, so it fills 3 of the 4 corners (Wu's exact symmetry needs
channels % 4 == 0). INT8: the cat of slices of one quantized tensor keeps its qparams, so no observer is needed;
converted and run in tests. The archived 2x2 runs used the old pad (their git_hash points at that code).

**Scratch twins.** `mobilenetv2` / `resnet18tv` load ImageNet weights by default (their Phase 1 meaning), so
`phase_11_families` trained them pretrained next to from-scratch compensation nets. `mobilenetv2_scratch` /
`resnet18tv_scratch` join the families. `tests/test_config.py::test_every_pretrained_phase_11_net_has_a_scratch_twin` reads
`pretrained` off each Phase 11 ctor (explicit or class default) and requires the twin.

**Same maps for every kernel.** At conv1 stride 4 with two 2x2 pools, torchvision's 11x11 pad-2 conv1 ended the 11-5-3
cells on 3x3 against 4x4 for the small kernels. That pad is now kept only in torchvision's own layout (three 3x3 pools,
1x1 map for every kernel); elsewhere k // 2, so `alexnet_k11-5-3_stride4_2pool2x2_map3_*` became `..._map4_*`.

**Design: 76 runs (seed 42 + a 4-run noise floor), ~560 GPU-h** (from the old logs: ~7 h per AlexNet / family run,
~10 h per VGG16 run on a 4090), down from 130 / ~1,000:

| Block | Runs | Figures |
|---|---|---|
| `phase_11_kernel_head_bn`: kernel {11-5-3, 3x3, 2x2, alt 3-2} x head {GAP, FC} x BN, 64px layout | 16 | 03, 05, 10, 13, 14 |
| `phase_11_kernel_geometry`: torchvision's layout x 4 kernels x {GAP, FC} (8) + stride 4 / two 2x2 pools and stride 2 / three 3x3 pools, FC, x 4 kernels (8) | 16 | 02, 06, 07, 13 |
| `phase_11_vgg_kernel_head`: {3x3, 2x2, alt 3-2} x {GAP, FC} (6) + FC + Dropout 3x3 (= VGG16) and 2x2 (2) + pretrained 3x3 (1) | 9 | 04, 05, 09 |
| `phase_11_dropout_pretraining`: FC + Dropout x 4 kernels at torchvision's layout (incl. AlexNet from scratch) + 2 pretrained | 6 | 02, 08, 09 |
| `phase_11_stacked`: {3x3, 2x2} two convs per stage x {GAP, FC}, BN | 4 | 11, 14 |
| `phase_11_families`: the 19 + 2 scratch twins | 21 | 01, 11 |
| `phase_11_kernel_head_bn_seed43/44`: k3x3 and k2x2, GAP + BN (`noise_band`) | 4 | noise floor |

Out: the VGG kalt2-3 / k3x3then2x2 / k2x2then3x3 cells (no factor figure reads them), FC + Dropout at 64px (Dropout's
effect is measured where the real AlexNet has it), the no-BN stacked nets, the "narrow" AlexNetSmallKernel cells (width,
stride and map change together -- not a one-factor contrast), and the seed replicates of the rest (40 runs); the
`_vgg_kernel_head_seed43/44` files are deleted, `phase_11_stacked_narrow` is now `phase_11_stacked`. New:
`alexnet_k2x2stacked_*` (`AlexNetStacked(kernel_size=2)`), the 2x2 counterpart of the depth compensation.

**Rollout.** The k2x2 pilot cell (828513) was held until PCAD pulled this commit; the other four pilot cells contain no
2x2 conv, so they are unchanged. Queue file regenerated (71 lines, without the 5 pilot cells); the feeder stays stopped
until the pilot's full gate passes.

## Figures by factor; the pilot overflows to beagle (2026-10-04)

**Pilot.** tupi's six 4090s had ~23 day-long jobs of other users queued ahead (~3-4 days of wait), so the four AlexNet
pilot cells became eligible for `tupi,beagle` (beagle: 2x GTX 1080 Ti, node-exclusive, 32 GB -- memory lowered to 16/15
GB); 828512 (`alexnet_k11-5-3_stride2_2pool2x2_map8_fc_nobn`) started there at once, at ~116 s/epoch, off ln(200) from
epoch 1. 828513 (the 2x2 cell) was held until PCAD pulled the C2sp commit. Caveat: beagle's GPU/CPU latencies and its INT8
kernel path (Sandy Bridge, no AVX2) differ from tupi's; if INT8 crawls or crashes there, only the INT8 stage is redone on
tupi (scripts/train.py skips stages whose best checkpoint exists). The vgg16 pilot stays on tupi.

**Figures.** Every Phase 11 figure now picks its runs by their factors (`CELL_FACTORS`, via `design_figures.frame`),
never by name, so the 76-run design needs no per-name tables:
- new (`scripts/phase11/design_figures.py`): 16 accuracy x cost Pareto front, 17 kernel x head x BN grid (delta vs
  11-5-3-3-3, inside the seed band greyed out), 18 kernel x geometry, 19 INT8 robustness (+ the worst layer-input
  max/p99.9 from `*_layer_stats.json`), 20 measured batch-1 latency vs MACs, 21 training curves. Previewed first on the
  superseded runs (`--archive`, `results/archive_adamw_recipe/figures_generated/phase_11_preview/`; validation split,
  pre-fix INT8, approximate twins marked †) and approved;
- adapted: 02-04 (kernel per layout/head/BN), 05-11 (one figure per factor over every matched pair of the design, plus
  `FAMILY_CONTRASTS`: Bottleneck/Fire vs 3x3 + BN + GAP, MobileNetV2/ResNet-18 scratch vs pretrained), 14 (every
  matched pair per contrast, now with the seed noise band), 15 and the tables (`main_grid.csv`, `kernel_geometry.csv`);
- retired: 01 (16 plots every run against MACs and size), 12 (~100 rows with every matched pair; 14 summarizes them), 13
  (17/18 show the interactions with more data).
`tests/test_phase11_figures.py` renders all 18 on a fake run tree -- the whole design and a half-finished queue (the 5
pilot cells) -- since no real run had finished yet.

## History moved from CLAUDE.md (2026-10-05)

Verbatim from CLAUDE.md's Model Inventory row for Phase 11 (everything before the 2026-10-04 minimal design); the dated sections above have the details.

History: `AlexNetTV(kernel_size=None\|3\|2)` (original 11×11/5×5/3×3, 3×3, 2×2, no BN) and `VGG16(kernel_size=3\|2)` (torchvision cfgs["D"] + BatchNorm -- plain (no-BN) VGG16 from scratch measured stuck at ln(200) loss for 22 epochs on PCAD, 2026-09-13; kernel_size=3 is VGG's own native design) — all 5 trained from scratch, no early stopping, via `configs/experiments/phase_11_kernel_size_comparison.yaml` (`_protocols/no_patience.yaml`: 500ep FP32 / 50ep QAT since 2026-10-03, Wu et al. 2020). **Mixed-kernel + head/BN ablation extension:** `alexnet_variants.py`'s `AlexNetMixed`/`AlexNetStacked`/`AlexNetSmallKernel` and `AlexNetTV(kernel_size="mixed_alt"\|"mixed_early2"\|"mixed_early3")` cross kernel pattern × GAP/FC head × BN on/off, via `phase_11_mixed_kernel_comparison.yaml` and `phase_11_head_bn_ablation.yaml`. `models/baselines.py:he_init` (2026-09-17, `docs/logs/PHASE11_LOG.md`) fixes a from-scratch dead-ReLU plateau that killed several no-BN cells (`alexnet_stacked_fc_nobn` still doesn't train — BN turns out load-bearing for that depth+FC-head combination, treated as a finding not a bug). `alexnet_tv_mixed_early2_gap` (added 2026-09-19) closes the last FC/GAP pairing gap, 26.51% FP32 on PCAD — not yet folded into the curated `results/phase_11_head_bn_ablation_final_comparison.csv`. `scripts/phase11/{plot_kernel_comparison,factor_effects,analyze_geometry,design_figures}.py` render the 18 figures (see the scripts/phase11/ entry above). **Geometry caveat (verified 2026-09-24, `docs/logs/PHASE11_LOG.md` "Geometry confound"):** `AlexNetTV` keeps the 224×224 stride/pool layout, which collapses to a 1×1 map before the classifier at 64×64 (and with `kernel_size=3/2` its stride-4 conv1 reads only 56%/25% of the pixels), while `AlexNet3x3FC/GAP`/`Mixed`/`Stacked` and the compensation family use an adapted layout (stem s2, 2× MaxPool(2), no Dropout) — ~17pp better at matched protocol (`alexnet_mixed` 45.28% vs. `alexnet_tv_mixed_alt_gap` 27.90%). So "AlexNet compacto" vs. `alexnet_tv_*`, and `AlexNet3x3-FC` vs. the pretrained AlexNetTV baseline, are NOT pure kernel-size comparisons (Dropout, init, protocol, pretraining also differ); never describe either as a single-variable kernel ablation, and don't extrapolate the 64×64 absolutes to 224×224 AlexNets. Controls for that confound: `models/alexnet_variants.py:AlexNetAdapted` (`alexnet_adapted_orig_{fc,gap}` = 11-5-3-3-3 kernels, `alexnet_adapted_2x2_{fc,gap}` = 2×2 at the same 8×8 maps, `alexnet_3x3_gap_bn` = BN control) run via `phase_11_geometry_controls.yaml` (`_protocols/no_patience.yaml`: 500 ep / QAT 50 ep, seed 42, one job per model); submitted 2026-09-24, results pending (`docs/logs/PHASE11_LOG.md`). **Geometry factorial + seed replicates** (2026-09-25): `AlexNetAdapted` also takes `stem_stride`/`stem_padding`/`pool_kernel`/`pool_count`/`dropout`/`pretrained` (defaults = adapted layout), registered as `alexnet_geo_<stem>_<pool>_<head>[_drop|_k3]` + `alexnet_adapted_orig_fc_pt`; run via `phase_11_geometry_factorial.yaml` (10 models incl. pretrained `alexnet_tv`) and `phase_11_geometry_seeds_s43/_s44.yaml` (4 kernel-pair models each) — same `_protocols/no_patience.yaml` protocol, enforced by `tests/test_config.py`; results in. **QAT fusion bug + full factorial (2026-09-30, `docs/logs/PHASE11_LOG.md`):** `prepare_qat_model` fused the caller's original instead of the QAT copy, so every `fuse_root_attr` model (43, incl. all hand-mapped AlexNets/VGGs) trained QAT unfused -- their INT8/ΔQAT are invalid until rerun (`scripts/pcad/rerun_qat_fused.sh`, old artifacts -> `outputs/pcad/archive_unfused_qat/`); FP32 is unaffected. **Float logits layer (2026-10-02):** the 15 QATs finished on the 09-30 code are rerun too (old artifacts -> `outputs/pcad/archive_quantized_logits_qat/`, gate `alexnet_3x3_gap` + `alexnet_smallkernel_fc` first), so every Phase 11 QAT/INT8 comes from one commit. The report's classification CNNs all move to this protocol: `phase_11_families.yaml` + the 208-cell `alexnet_fx_*` AlexNetAdapted factorial (`phase_11_factorial_core/_ext.yaml`, 19 cells reused via `FX_EXISTING`); analysis `scripts/phase11/factor_effects.py`. **VGG factorial (2026-10-02):** `models/baselines.py:VGGAdapted` (VGG16+BN, per-conv 3/2 kernels with ZeroPad'd 2×2, stem stride 1/2, MaxPool 2 or 3/s2/p1, 5/4 pools, GAP/FC/FC+Dropout, `vgg16_bn` pretraining) -> 168 `vgg_fx_*` cells registered, `vgg16` reused as `vgg_fx_k3_s1_pk2n5_fc_d`; wave 1 = `phase_11_vgg_factorial.yaml` (32 runs). PCAD queue order: QAT reruns -> the 21 AlexNet wave-1 cells (kernel×stride×pool×head, no BN/Dropout/pt) -> VGG wave 1 -> families -> rest of core/ext (`docs/logs/PHASE11_LOG.md` "VGG factorial"). QAT coverage audited 2026-10-02: the 49 Phase 11 runs with a usable FP32 = the 49 pending reruns, incl. all 20 reused factorial cells; only `alexnet_stacked_fc_nobn` (dead FP32) is left out on purpose

## INT8 accuracy engine (2026-10-06)

**Why.** The first three runs on the 2026-10-03 protocol (all three INT8-evaluated on beagle) lost 1-5pp from QAT to
INT8 (test: 38.23 -> 33.04, 35.80 -> 33.48, 34.57 -> 33.69), with only 64-74% of top-1 predictions surviving the
conversion. On 1000 test images, re-running each INT8 layer in float64 from the kernel's own int8 input and weights
(exact int32 arithmetic) showed the cause: only the first conv was wrong (7-13% of its outputs off by >=2 steps, up to
137), and the exactly-computed network matched fake-quant (97-98% agreement; top-1 37.3/33.8/35.2 vs fake-quant
37.0/33.7/35.2 vs onednn 32.5/31.4/32.2). Emulating int16 saturation of the (c0, c1) input-channel pair sums reproduces
onednn's first-conv output to within one rounding step: without VNNI it computes u8*s8 with VPMADDUBSW, which sums products in pairs into
int16 and saturates (255*127*2 = 64770 > 32767). Only the first conv is hit because its input carries the image's zero
point (~114), so most u8 values are large; post-ReLU inputs have zero point 0. The old 7-bit `reduce_range` (until
2026-10-03) could not saturate (127*127*2 = 32258).

| Reference | What it says |
|---|---|
| oneDNN Developer Guide, "Nuances of int8 Computations" | AVX2/AVX-512 without DL Boost: VPMADDUBSW "accumulates the result into s16 with potential saturation"; "it is the user's responsibility to choose the quantization parameters so that no overflow/saturation occurs" (u7 activations or s7 weights); with VNNI, VPDPBUSD is exact |
| pytorch/pytorch#103646 (2023) + PR #103653 | onednn's 8-bit default "silently causes numeric saturation on CPUs without avx512_vnni"; PyTorch's docs now recommend onednn with 8-bit activations only on VNNI CPUs, `reduce_range` otherwise |
| Jacob et al., CVPR 2018 | integer-only inference accumulates u8*s8 products in int32 -- the arithmetic the reported INT8 number must come from |

PCAD CPUs (the INT8 stage runs on the training node's CPU): beagle Xeon E5-2650 (AVX only), tupi1/tupi2 Xeon E5-2620 v4
(AVX2, no VNNI), tupi3-6 i9-14900KF (AVX-VNNI, not verified with oneDNN 3.5.3); the laptop's i7-7700K (AVX2, no VNNI)
saturates identically. So INT8 accuracy depended on the node a job landed on. *Correction (same day, "Machine
independence" below): the laptop is an i7-13650HX with AVX-VNNI, where onednn is exact -- only fbgemm saturates there.*

**Change.** INT8 accuracy comes from QNNPACK (`ml/quantization.py:ACCURACY_ENGINE`, `convert_to_int8`'s default): on the
laptop it has no output off by >=2 steps and agrees 99% with the exact emulation (top-1 40.8 vs 40.6 on 500 test
images; onednn 35.0). INT8 latency stays on onednn (`QUANT_ENGINE`): saturation changes its results, not its speed.
Kept 8-bit activations rather than PyTorch's `reduce_range` fix, which would retrain every QAT and leave the
literature's 8-bit definition. `scripts/train.py` saves the INT8 state_dict (engine-independent), evaluates it rebuilt on
QNNPACK, benchmarks it rebuilt on onednn, and deletes the run's INT8 logits before re-evaluating, so a summary never reads
an older evaluation's. `tests/test_quantization.py` checks the default engine against an exact int32 reference on the
saturating case (it fails with onednn on this laptop). `QUANT_PROTOCOL` = "2026-10-06": analysis drops every run still
on "2026-10-03" until it is re-evaluated.

**Reruns.** Training is unaffected (FP32 and QAT train on GPU with fake-quant), so nothing is retrained: a 2026-10-03
run is resubmitted, FP32 and QAT "resume" at 500/500 and 50/50 (no-ops), and only the evaluations run again. Their old
summaries and INT8 logits go to `outputs/pcad/archive_saturated_int8/<experiment>/<model>/` first. A probe of that path
found two records a rerun overwrote, both fixed with a test that resubmits a finished run and allows only the
re-measured latencies to change (`test_resubmitting_a_finished_run_reevaluates_it_without_touching_its_training_record`):
`qat_total_training_time_s` (the no-op resume added its reload time; now kept like the FP32 training fields) and the
provenance of the job that trained the checkpoints (`resolved_config.json` was rewritten; its `provenance_history` now
keeps every earlier job). The four reruns go to `--slurm beagle`, where they trained (GTX 1080 Ti, whole node), so
their FP32/QAT evaluations must reproduce the archived numbers exactly -- the check that reuse changed nothing.

## C2sp receptive field, latency machine, best-epoch tie-break (2026-10-06)

**C2sp receptive field.** Measured from input gradients (all-ones weights, max-pool read as average pool): each C2sp
channel group sees a different 2x2 of the 3x3 window, so a stack of stride-1 C2sp 2x2 convs has exactly a 3x3 stack's
receptive field (5x5 after 2 layers, 9x9 after 4, 17x17 after 8; one-sided 2x2: 3x3, 5x5, 9x9). Its gradient-weighted
width is 0.87x the 3x3 stack's at every depth (one-sided: 0.61x). The centre unit of the 8x8 map sees 60-64 px of the
64 px image in every AlexNet kernel cell (effective width k11-5-3 12.6 px, k3x3 11.8, kalt3-2 11.3, k2x2 10.4). So in
this design the kernel factor 2x2 vs 3x3 measures weights/MACs per filter at a near-equal receptive field, not a
smaller one: a 2x2 cost here must not be explained by receptive field, and the archived one-sided 2x2 runs had a
different receptive field, so they are not a reference for the current cells. VGG's 3-channel stride-1 stem (three
corners filled) shifts the map -1/6 px at that layer only (the next layers have >= 64 channels, symmetric) -- negligible
next to the old 0.5 px per layer.

**Latency machine.** Figure 20 grouped machines by `gpu_name`, but tupi1/2 (Xeon E5-2620 v4, 16 threads) and tupi3-6
(i9-14900KF) share "RTX 4090": on the archived runs the same model's INT8 batch-1 latency was 1.6-3.7x higher on tupi1/2
(old benchmark, DataLoader included, so the size is indicative), and ~27% of those runs landed there. Provenance now
records `cpu_model`, `analyze_geometry.load` builds `machine` = GPU / CPU model (hostname before this), and figure 20
fills only the most common machine. Summaries now carry `benchmark_num_threads` and each benchmark's
`*_latency_iqr_ms_per_image` (Trainer.benchmark measured them; train.py dropped them), and `configs/slurm/beagle.yaml`
asks 8 CPUs like tupi_4090 (it asked 4, so a `--slurm beagle` re-evaluation timed CPU latency at half the threads of
the overflowed tupi job that trained the run). 829186/829187/829211 were submitted with 4 and keep it, recorded.

**Best-epoch tie-break.** A summary's `epochs` is the 0-based BEST epoch (`ml/reporting.py`), but
`scripts/build_cross_phase_results.py:_epochs` and `report/generate_figures.py` used it as "completed epochs" to pick
between duplicate summaries; both now prefer `epochs_used`. No duplicate existed in either tree, so no table changed.

## Machine independence and reproducibility (2026-10-06)

Runs will land on tupi1-6 (RTX 4090; Xeon E5-2620 v4 on tupi1/2, i9-14900KF on tupi3-6), beagle (GTX 1080 Ti, Xeon
E5-2650 without AVX2) and the laptop (RTX 4060 Laptop, i7-13650HX), maybe others. A cell's numbers must be a function of
its protocol, not of the node. What can depend on the machine, and how each is handled:

| Factor | Handling | Reference |
|---|---|---|
| Data | Same files (dataset sha256 `932bfab8...` on the laptop and PCAD), split from `torch.Generator(seed)`, workers seeded (`ml/data.py:_seed_worker`), `persistent_workers: false` on both runtimes | Pineau et al., JMLR 2021 (record the dataset version) |
| Software | torch 2.5.1+cu121 / torchvision / numpy / pillow identical on both; torch loads cuDNN 9.1.0 on both. Provenance records torch/torchvision/CUDA/cuDNN/Python, git hash + dirty files, host, GPU, CPU model, Slurm job | PyTorch "Reproducibility" notes (no guarantee across releases or platforms) |
| FP32 arithmetic | `scripts/train.py` turns TF32 off (`cudnn.allow_tf32`, `cuda.matmul.allow_tf32`): cuDNN defaults to TF32 convs (10-bit mantissa) on Ampere and later (4090, 4060), never on Pascal (1080 Ti), so evaluation and QAT (no AMP) would depend on the GPU. AMP's FP16 training is unaffected. Phase 6 profiling keeps TF32 (it measures it). | PyTorch "CUDA semantics: TF32 on Ampere"; Micikevicius et al., ICLR 2018 (FP16 compute, FP32 evaluation) |
| INT8 arithmetic | Accuracy on qnnpack (exact int32 on any CPU). `ml/quantization.py:int8_kernel_error_steps` measures the kernels against exact int32 on the saturating first-conv case, a depthwise conv and an FC-head Linear; `scripts/train.py` runs it before every INT8 evaluation, records `int8_kernel_max_err_steps`, and stops the run if > 1 step (resubmit elsewhere; FP32/QAT are saved) | Jacob et al., CVPR 2018; oneDNN dev guide, "Nuances of int8 computations" |
| Latency | Machine-bound by nature: compared only within a machine (figure 20, GPU + CPU model), with `benchmark_num_threads` and IQRs recorded | Hoefler & Belli, SC 2015 (report the system and threads; medians with nonparametric spread) |
| GPU nondeterminism | GAP cells: none -- same seed, same machine retrains bit for bit (measured below). FC cells: `AdaptiveAvgPool2d`'s CUDA backward uses atomics whenever the map does not divide the 6x6/7x7 output (8->6, 1->6, 4->6, VGG 2->7: all FC heads here), and PyTorch has no deterministic kernel for it, so a same-seed retrain differs. Not chased bit by bit; the seed noise floor (`_seed43/_seed44`, on whatever nodes they land) measures seed + machine + nondeterminism together | PyTorch "Reproducibility"; Zhuang et al., MLSys 2022 (tooling variance comparable to seed variance); Bouthillier et al., MLSys 2021 |
| Where runs live | `analyze_geometry.RUNS` reads `outputs/pcad` and `outputs/local`; the same cell in both stops the analysis (one canonical result per cell) | -- |

**Measured: one beagle run re-evaluated on the laptop** (`alexnet_k11-5-3_stride2_2pool2x2_map8_fc_nobn`, same
checkpoints, official test set, batch 128; scratchpad script, not part of the pipeline):

| Evaluation | Laptop top-1 | Beagle top-1 | Prediction agreement with beagle | Max logit difference |
|---|---|---|---|---|
| FP32, RTX 4060, TF32 off | 38.27 | 38.27 (FP32) | 99.97% | 0.004 (the fp16 the logits are stored in) |
| FP32, RTX 4060, TF32 on | 38.26 | 38.27 (FP32) | 99.98% | 0.012 |
| INT8, qnnpack | 38.15 | 38.23 (QAT fake-quant) | 97.5% | 0.36 |
| INT8, onednn (exact here: AVX-VNNI) | 38.17 | 38.23 (QAT fake-quant) | 97.5% | 0.37 |
| INT8, qnnpack | 38.15 | 33.06 (onednn, saturated) | 64.0% | 8.9 |

The FP32 number reproduces across GPU generations; TF32 triples the logit deviation but moved top-1 by 0.01 pp on this
run, so turning it off costs little and closes the one GPU-dependent arithmetic path. Exact INT8 reproduces QAT to 97.5%
of predictions, as the float64 emulation did; qnnpack and onednn agree on 99.1% of predictions, which is the rounding gap
between two exact engines and why the engine is part of the protocol (`QUANT_PROTOCOL`). The beagle re-evaluation
(829186) should match the laptop's qnnpack logits up to the float logits layer's CPU rounding; check when it finishes.
**Checked 2026-10-09:** 829186's summary (now in `archive_qat_bnfreeze/`) has test INT8 38.15, `agreement_qat_int8`
0.9749 and 1 kernel error step, the laptop's numbers; the logits themselves were not compared.

**The laptop's CPU, corrected.** The section above and the 2026-10-06 test docstrings called the laptop an i7-7700K
without VNNI. `/proc/cpuinfo` says i7-13650HX with AVX-VNNI (as the 2026-10-03 entry has it). There
`int8_kernel_error_steps` gives qnnpack 1, onednn 0, fbgemm 103 (98% of outputs >= 2 steps off): only fbgemm saturates.
The "onednn 35.0 on 500 images" above does not reproduce on this machine (the full test set gives onednn 38.17).
Saturation needs a CPU without VNNI (beagle, tupi1/2); tupi3-6 (AVX-VNNI, same generation as the laptop) are probably
exact under onednn too, so the archived runs' INT8 depended on tupi1/2 vs tupi3-6 as well as beagle.

**Measured: same seed, same machine, twice** (the identical-seed replica design of Pham et al., ASE 2020 and Zhuang et
al., MLSys 2022). `alexnet_k3x3_stride2_2pool2x2_map8_gap_bn` on the laptop, Phase 11's protocol cut to 10 FP32 epochs,
two runs of `scripts/train.py` from scratch (TF32 off, `cudnn.deterministic`): every epoch's train loss and val accuracy
equal, all 32 weight tensors of the last epoch bitwise equal, val and test logits bitwise equal (test top-1 23.32 both).
The op alone, 30 backward passes on the GPU: `AdaptiveAvgPool2d(1)` on 8x8 is bitwise stable; `AdaptiveAvgPool2d(6)` on
8x8, 4x4 or 1x1 and `AdaptiveAvgPool2d(7)` on 2x2 are not, and `torch.use_deterministic_algorithms(True)` rejects them
("adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation"). So a GAP cell retrained on the same
GPU and code reproduces exactly; an FC cell reproduces within its nondeterminism, which a same-seed FC pair would size.

**Measured: how large the FC nondeterminism is.** Its GAP twin `alexnet_k3x3_stride2_2pool2x2_map8_fc_bn`, same setup
(laptop, 10 FP32 epochs), three runs: seed 42, seed 42 again, seed 43. The same-seed pair already differs in epoch 1
(train loss 4.9005 vs 4.8995) and its val accuracy differs by up to 0.46 pp at equal epochs. After 10 epochs, on the test
set:

| Pair | Test predictions that differ | Test top-1 difference | Median relative weight distance |
|---|---|---|---|
| same seed (nondeterminism only) | 17.9% | 0.23 pp (36.02 vs 36.25) | 0.19 |
| different seed (42 vs 43) | 32.8% | 0.21 pp (36.02 vs 35.81) | 1.41 |

One pair each, early in training, so indicative only -- but it agrees with Zhuang et al. (MLSys 2022): nondeterminism
alone moves accuracy about as much as a new seed, while the weights stay much closer. Consequence for the design: the
noise floor (`_seed43/_seed44`) reruns two GAP cells, which are deterministic, so it measures seed variance only; an FC
cell's run-to-run spread adds nondeterminism of comparable size, and the GAP-based band can understate it. Not acted
on (decided 2026-10-06): differences of this size don't matter here; what has to reproduce is the macro -- every
quantization stage the literature's, correctly applied, on any machine (next section).

## INT8 correctness: every stage, every model, every machine (2026-10-06)

What must hold for a reported INT8 number, and what now enforces it:

| Stage | Definition | Enforced by |
|---|---|---|
| QAT graph | weights 8-bit symmetric per-channel in [-127, 127], activations 8-bit affine 0..255 (Jacob et al., CVPR 2018; Wu et al. 2020 Sec. 6); Conv-BN(-ReLU) folded (Jacob Sec. 3.2; Krishnamoorthi 2018); every ReLU fused into its producer | `tests/test_quantization.py::test_every_phase_11_model_is_the_literature_int8_through_qat_and_convert`, over every model the design trains (72, read from the phase_11_*.yaml, so a new cell is covered when added) |
| Conversion | every Conv/Linear but the logits layer an int8 kernel with codes in [-127, 127]; no float Conv/Linear, no BatchNorm left; the logits layer int8 weights + FP32 output | the same test (72/72 pass; 79 s) |
| Kernels on this CPU | int32-exact accumulation (Jacob et al. 2018) for the three int8 GEMM kinds the design runs: first conv (image zero point, the saturating case), depthwise conv, FC-head Linear | `int8_kernel_error_steps()` before every INT8 evaluation in `scripts/train.py`; the run stops if > 1 step |
| The trained model | its INT8 reproduces its QAT (the premise of QAT, Jacob et al. 2018) | `scripts/train.py` fails the job if `agreement_qat_int8` < `MIN_QAT_INT8_AGREEMENT` = 0.90, summary kept (`tests/test_train_cli.py`) |

Kernel exactness measured on the laptop (i7-13650HX, AVX-VNNI), max steps off exact int32: qnnpack 1 / 1 / 0 (first
conv / depthwise / Linear 9216), onednn 0 / 1 / 0, fbgemm 69-103 / 97 / 12; residual `add_relu` 0 on all three. The
0.90 agreement cut is empirical, not a literature number: exact kernels reproduced QAT on 97.5% of test predictions,
saturating onednn on 64% (the beagle run above). The structure is code, the same on every machine; the kernels and
the trained model's agreement are what a machine could change, and both are now checked on the machine the job runs on.
Replaces two single-model tests (the QAT-definition and fake-quant-present checks) that the 72-model test covers.

## Protocol audit (2026-10-07)

**Why.** The user asked for an audit of the whole infrastructure after the qnnpack fix: no choice without a reference
(or, if unavoidable, justified and written down), and no hidden trap that could invalidate a result. Focus on what can
change a conclusion, not on run-to-run noise.

**The INT8 fix holds.** The k3x3 gap_bn pilot's QAT checkpoint re-evaluated on the laptop: qnnpack INT8 = beagle's
qnnpack INT8 on 99.98% of test predictions (max logit difference 0.008), the local GPU fake-quant = the pilot's QAT
logits on 99.87%; INT8 0.06 pp under QAT. The 4 pilots: INT8 within 0.22 pp of QAT and 0.3 pp of FP32. 229 tests pass.
Why `agreement_qat_int8` was 0.96-0.975 and not the pilot gate's 0.99: PyTorch's fused fake-quant (qconfig version 1,
the default -- also torch's own `get_default_qat_qconfig`) computes per-channel symmetric weight scales in C++ (255/254
of the observer's, ±0.39%), while `convert()` quantizes with the observer's `calculate_qparams()`: the INT8 weights left
the grid QAT trained on. Converting with the fused scales lifted the agreement 0.9614 -> 0.9850 (top-1 +0.01 pp); the rest
is fp32 rounding (fake-quant on GPU vs CPU agree on 98.6%). Fixed: `INT8_QAT_QCONFIG` from `version=0` (plain
FakeQuantize, scale == calculate_qparams, mismatch 0 measured), and `scripts/train.py` switches the trained QAT model's
observers off before converting (convert runs each weight through its fake-quant; an observer still on moved the grid).

**Decisions** (references in `_protocols/no_patience.yaml`'s header):

| Choice | Value | Reference / reason |
|---|---|---|
| Optimizer | SGD m0.9, lr 0.01, wd 5e-4, bs 128, every net | Krizhevsky et al. 2012 Sec. 5; Simonyan & Zisserman 2015 Sec. 3.1 used the same values |
| Schedule, loss | cosine to 0, label smoothing 0.1 | He, T. et al. CVPR 2019 ("Bag of Tricks") Sec. 5, the two together across ResNet/Inception/MobileNet. The original AlexNet recipe was considered (2012 + its author's fixed schedule, x 250^(-1/3) at 25/50/75%, Krizhevsky 2014) and rejected: its regularization was set for 1.2M images x 90 epochs, here ~100k x 500, so FC heads would be compared by how they overfit |
| One recipe for every net | controlled comparison | Radosavovic et al. ICCV 2019. Limitation stated: not MobileNetV2's (wd 4e-5) or ResNet's (lr 0.1, wd 1e-4) own recipe; recipes can reorder architectures (Bello et al. 2021; Wightman et al. 2021) |
| Data | Tiny ImageNet 64x64 (speed); shifts up to 4 px + flip + AutoAugment | Chrabaszcz et al. 2017 Sec. 3 (ImageNet 64x64: "random image shifts (up to 4 pixels)"; downsampled-ImageNet hyperparameter conclusions carry over); = AlexNet's crop range relative to the image (32/256 = 8/64); Cubuk et al. 2019 |
| Budget | 500 epochs | the author's choice, so every model converges (352k iterations, < AlexNet's ~844k); checked per run (`convergence()`) |
| Init | He | deviation from AlexNet's fixed N(0, 0.01), whose starting signal scale grows with sqrt(fan-in) -- with the kernel size this study varies; He et al. 2015 Eq. 10 normalizes by the fan |
| FC head | with Dropout 0.5 | AlexNet's and VGG's own head (Krizhevsky 2012 Sec. 4.2; Simonyan 2015). The FC-without-Dropout level (every main-grid FC cell until today) is a head no reference uses: the FC pilots memorized the training set (train 99.87% / val 38.5%). It stays only as the Dropout contrast: 64px no-BN x 4 kernels (2 already trained) and VGG 3x3/2x2. Total runs unchanged |
| Noise floor | 4 kernels x GAP + BN x seeds 42/43/44 (+4 runs) | Bouthillier et al. MLSys 2021. The kernel effect (1-3 pp in the old runs) was the size of the seed band; now every kernel has 3 replicates in one cell |
| Sanity guard | `MIN_QAT_INT8_AGREEMENT` 0.90 | a check that the code is right, not a reported metric |

**Effective cost of FC heads.** `AdaptiveAvgPool2d(6)` (VGG: 7) upsamples small maps: a 1x1 map becomes 36 copies, and
fc1 multiplies each with its own weights. The pool is linear, so fc1 folds exactly into a Linear on min(k*k, 36) positions
(`tests/test_registry.py::test_replicated_fc_weights_fold_away_exactly`). In 18 of the 34 FC cells 36-74% of the
parameters (and the same number of MACs and INT8 bytes) are such copies -- torchvision's AlexNet at 64 px: 57.8M
parameters, 21M of which compute the function; VGG16 at a 2x2 map: 94M of 135M. `ml.reporting.replicated_fc_weights`
counts them; `analyze_geometry.load` adds `params_eff_m`/`macs_eff_m`/`int8_eff_mb`, which figures 03, 16, 20 and the
factor contrasts' cost changes use; the as-built numbers stay in the tables.

**Operations.** `configs/slurm/tupi_beagle.yaml` (partition `tupi,beagle`, 15G): AlexNet/family jobs start on whichever
frees first, replacing the manual `scontrol update`; `beagle.yaml` gets 24 h + requeue/signal (8 h without requeue
before, shorter than a 16 h beagle run). `scripts.cluster` passes `exclude`. `refuse_foreign_run_dir` lets a run dir take
a new QAT protocol on its FP32 once its `qat_*` checkpoints are archived. Latency: once every run is done, all are
re-evaluated on one machine type (`exclude: tupi1,tupi2` -> tupi3-6), so figure 20 compares every cell; Phase 11 cells no
longer run on the laptop (everything in `outputs/pcad`). PCAD is the only copy of the checkpoints: tracked outputs are
rsynced to the laptop and committed, and the final checkpoints get a second copy.

**Pre-registered analysis** (written before the results):
- Primary endpoint: top-1 on the test set (Tiny ImageNet's official val), FP32 and INT8.
- Kernel effect: GAP + BN cell, 3 seeds per kernel; each kernel vs 11-5-3-3-3 as the mean difference with a 95% CI from
  the pooled replicate SD (pure error, 8 df; Montgomery, Design and Analysis of Experiments).
- Every other single-seed contrast (matched pairs, `factor_effects`): judged against the noise band
  2*sqrt(2)*pooled SD; inside it = "no evidence of a difference", never a ranking.
- Per pair, exact McNemar on the test images (Dietterich 1998), Holm across the contrast table (Holm 1979).

**QAT and BN, measured** (laptop, the k3x3 gap_bn pilot's FP32 checkpoint from PCAD, the real `scripts/train.py` with a
scratch runtime root; validation top-1 per QAT epoch, FP32 = 54.62):

| QAT BN handling | Epochs 1-3 | Rest of the run |
|---|---|---|
| updated, frozen after 3 epochs (protocol until today) | 54.07 / 54.27 / 54.25 | 52.8-53.6 after the freeze |
| statically folded from the start (Nagel 2021, the first plan) | 53.03 / 53.08 / 53.30 | 52.5-53.3 (stopped at epoch 10) |
| **intact, never frozen (Wu 2020; Nagel 2021 per-channel)** | 53.93 / 54.08 / 53.99 | 53.9-54.5 for all 50 epochs |

Training with BN frozen at lr 1e-4 costs ~1.5 pp whenever it starts -- not the freeze event. So the protocol keeps BN
intact (`freeze_bn_epoch: null`), which also takes the whole QAT stage from one reference: Wu et al. leave BN an
unquantized layer during QAT, and Nagel et al. (Sec. 4.2, eq. 41, Table 7) show that with per-channel weights it folds
into each channel's scale afterwards, on par or better than static folding. In PyTorch that is the fused Conv-BN never
frozen: the per-channel symmetric grid of W*gamma/sigma is gamma/sigma times the grid of W. Lr 1e-5 with static folding
(Krishnamoorthi 2018's fine-tuning step) was the alternative, rejected as a second source for one stage and a value
picked on one cell. The BN-intact run, criteria fixed before it ran: test FP32 53.50 (= PCAD's, the FP32 reuse is exact),
QAT 53.68, INT8 53.64; `agreement_qat_int8` 0.9892 (0.9617 with the fused fake-quant and the old QAT; >= 0.98 required);
best QAT epoch 16; `int8_kernel_max_err_steps` 1.

**Tests that look for the errors that would invalidate a result** (2026-10-07, after a review of the code the runs
execute). The review found one more bug: the head contrast had vanished from the analysis. `factor_effects.pairs_of`
pairs cells equal in every other factor, and after the FC -> FC + Dropout swap GAP (no Dropout) and the FC head (Dropout)
differ in two -- the head contrast fell from 17 matched pairs to the 6 no-Dropout ones. Fixed: a PAIRS level may move two
columns, and the head contrast is GAP vs FC + Dropout (`FC_HEAD`/`GAP_HEAD`). New tests, each shown to fail on the bug
it is for:

| Test | Checks | Shown to catch |
|---|---|---|
| `test_quantization.py::test_every_int8_layer_computes_what_its_qat_layer_simulated` (72 models) | per layer, same quantized input: INT8 kernel within 1 step of exact int32, the QAT layer within 1 step of it, logits layer equal | the fused fake-quant (version=1): "QAT != INT8 definition"; fbgemm's int16 saturation: "INT8 kernel off exact int32" |
| `test_phase11_figures.py::test_the_design_has_every_contrast_and_no_orphan_cell` | matched pairs per contrast pinned to the design; every cell in some contrast; the noise floor's 4 cells in both seed yamls | the head contrast above (6 pairs vs 17) |
| `test_phase11_runs.py` (new) | every synced run on the current QUANT_PROTOCOL: protocol == its yaml's, every job clean and in this branch's history, 500/50 epochs, alive (top-1 >> chance, finite loss), INT8 kernel and agreement guards, all logits; one dataset; older-protocol runs listed as a warning | a run on uncommitted code (the laptop diagnostic run) |
| `test_phase11_runs.py::test_the_test_set_and_the_split_are_what_the_protocol_says` | test set 50 per class through the train class indices; 90/10 split disjoint and fixed by the seed | -- (holds on the real data) |
| `test_train_pipeline.py::test_two_fresh_runs_with_the_same_seed_train_the_same_weights` | two runs from scratch, bit-identical FP32 and QAT weights | `set_global_seed` removed: QAT weights differ |
| `test_train_pipeline.py::test_a_qat_redone_on_archived_artifacts_records_its_own_training_time` | a re-QAT records its own time, FP32's kept | the bug fixed in 01349d2 |

`test_phase11_runs.py` reads the tracked outputs, so it checks the real runs once they are synced from PCAD into git.
Full suite: 309 passed, 1 skipped (no current-protocol run synced yet).

## Three jobs dropped by a Slurm outage; the feeder now waits one out (2026-10-08)

**What happened.** On 2026-10-07 at 15:55 PCAD's Slurm controller was unreachable for about a minute. `squeue` failed,
`scripts/pcad/feed_queue.sh` read that as 0 jobs queued and kept popping lines, and each `sbatch` ("Unable to contact
slurm controller") sent its line to `~/queue_phase11_full.txt.failed`, which is never retried. Dropped: the 2026-10-07
QAT redo of two pilots, `alexnet_k3x3_stride2_2pool2x2_map8_gap_bn` (seed 42, the noise floor's reference cell) and
`alexnet_k2x2_stride2_2pool2x2_map8_fc_nobn`, and the new cell `alexnet_k11-5-3_stride2_2pool2x2_map8_fcdrop_nobn`. The
other two pilots' redo (829369, 829370) had been submitted at 11:22. Found 2026-10-08 while auditing the synced runs: the
4 pilots' live summaries are still on QUANT_PROTOCOL 2026-10-06 (their QAT in `archive_qat_bnfreeze/`) and none of the 3
was queued anywhere.

**Fix.** A failing `squeue` now waits `SLEEP` instead of counting 0 jobs, and a submit that fails with a transient Slurm
error (controller unreachable, socket timeout, "temporarily unable") goes back to the head of the queue like the QOS
limit, logged as `RETRY`. `tests/test_feed_queue.py::test_feed_queue_waits_out_a_slurm_controller_outage` replays the
outage and fails on the old script (both lines in `.failed`). The 3 lines went back to the head of the queue file and the
feeder was restarted on this commit.

## First 9 runs checked; the observer warning is harmless (2026-10-09)

**Runs.** The 9 finished runs on PCAD (7 on QUANT_PROTOCOL 2026-10-07; the pilots `alexnet_k3x3_stride2_2pool2x2_map8_gap_bn`
and `alexnet_k2x2_stride2_2pool2x2_map8_fc_nobn` still on 2026-10-06, their QAT redo queued as 829694/829744) were checked
from their logs and test logits. Curves: 500/500 FP32 and 50/50 QAT epochs, no duplicate or missing epoch, no NaN, LR on
the cosine (0.01 -> 0, QAT 1e-4 -> 1e-6), best FP32 epoch 445-485. Top-1/top-5/ECE recomputed from the logits match the
summaries to 0.03 pp; the labels are the same in every run (50 per class), no class goes unpredicted, and per-class accuracy
correlates 0.80-0.88 between runs. The ~10% of test predictions FP32 and QAT disagree on are low-margin images (73-87% of
them in the lowest-margin fifth) and cancel out (right->wrong ~ wrong->right). The best QAT epoch on the validation split
is 1-20: 8-bit QAT costs these nets ~0, so the 50 epochs barely move it.

**The warning.** Every job that reaches INT8 logs the torch UserWarning "must run observer before calling
calculate_qparams" right after "QAT training complete". It comes from
`load_int8_model` (`scripts/train.py:558`): it converts a freshly built QAT graph whose observers never ran (by design, to
get the weight shapes) and then loads the saved `state_dict`, which overwrites every scale and zero point. Reproduced
locally on `alexnet_k3x3_stride2_2pool2x2_map8_gap_nobn`: 7 warnings, and the loaded INT8 model's output equals the
directly converted one bit for bit. `int8_kernel_error_steps` and `convert_to_int8` on a trained graph raise none.

## Early best FP32 epoch in no-BN cells: runs kept, shown in figures and text (2026-10-13)

**Finding.** Of the 44 runs finished on PCAD, 9 no-BN cells have their best FP32 epoch on the 90/10 split at 56-197 of
500 (LR 6.6e-3-9.7e-3), and their test top-1 rises 2.3-3.6 pp from FP32 to QAT; in the other 35 the best epoch is
396-499 and FP32 -> QAT is -0.34 to +0.51 pp. The 9: `alexnet_{k11-5-3,kalt3-2,k2x2}_stride2_2pool2x2_map8_fcdrop_nobn`,
`alexnet_{k11-5-3,k3x3,k2x2,kalt3-2}_stride4_2pool2x2_map4_fcdrop_nobn`, `alexnet_{k3x3,kalt3-2}_stride4_3pool3x3_map1_gap_nobn`.
Borderline: `alexnet_kalt3-2_stride2_2pool2x2_map8_fc_nobn` (best epoch 396, LR 1e-3, +0.51 pp).

**Mechanism.** These nets overfit while the LR is still high: val top-1 peaks early, falls as train top-1 climbs to ~98%,
and comes back to a second, nearly equal peak as the cosine anneals. The early peak won by 0.05-0.5 pp, below the 90/10
split's own sampling error (~0.5 pp at 10k images and ~44%); in `alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_nobn` the late
one won by 0.31 pp and QAT gains +0.08. QAT loads only the weights (fresh optimizer, its own lr 1e-4 -> 1e-6; it inherits
no LR from FP32), so from an early, unannealed checkpoint its 50 epochs also do the LR decay the FP32 stage had not done
at that point. Evidence, from the existing artifacts only (nothing retrained):
- Spearman(LR at the best FP32 epoch, FP32 -> QAT test gain) = 0.74 over the 44 runs;
- the early best epochs are spikes: 0.7-1.05 pp above the median of their +-5 epochs (0.05-0.5 pp in the other runs);
- QAT's first epoch already gains 0.8-2.1 pp on val (-0.7 to +0.1 elsewhere, the usual fake-quant cost) and training
  loss falls (2.64 -> 2.10 in `k11-5-3` s2 fcdrop): the net fits better, where a regularizer would do the opposite;
- FP32/QAT test agreement 0.66-0.70 (0.88-0.95 elsewhere); QAT moves the weights ~3% (relative L2) while the epoch-500
  model is ~100% away: QAT settles the early solution in place;
- no-BN cells that overfit as much but peaked late (`alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_nobn` and the three
  finished `stride2_3pool3x3_map3_fcdrop_nobn`) gain -0.13 to +0.10: fake-quant alone does not produce the gain.

Not old runs: every data/training/qat key of `resolved_config.json` is identical across the 44, the 9 trained on d5c76e1
(2026-10-10/11) on both 4090 and 1080 Ti. QAT -> INT8 <= 0.1 pp and `agreement_qat_int8` >= 0.98 in every run.

**Decision.** The runs stay as they are: FP32, QAT and INT8 are valid under the protocol (best epoch on the 90/10 split,
reported on test, the same pipeline for every cell), and nothing in `scripts/train.py`, `ml/` or the protocol changes.
Rejected: QAT from the epoch-500 model (drops the best-epoch selection the protocol chose), more seeds (each one flips
the early/late coin again), dropping these runs' INT8 from the analysis. Only the reading changes, in figures and text:
- in these cells FP32 -> INT8 is extra low-LR training, not quantization: QAT -> INT8 is their conversion cost, and
  FP32 -> INT8 is not quantization robustness (figures 15 and 19, `factor_effects.py`'s `dqat`); a conclusion like
  "no BN / Dropout is more robust to INT8" would be spurious;
- INT8 kernel rankings in the s2 map8 fcdrop_nobn, s4 map4 fcdrop_nobn and s4 map1 gap_nobn blocks partly reflect which
  peak won (s4 map1 gap_nobn: k2x2 ahead of k3x3 by 1.4 pp in FP32, behind it by 1.1 pp in INT8);
- the cells are marked by best epoch (`epochs`, 0-based, against `epochs_budget` in each summary); the two peaks' values
  need the per-epoch logs, which live only on PCAD (rsync in `analyze_geometry.convergence()`'s docstring).

`convergence()` does not catch this case: it flags gains in the last 20% of the epochs, and here the best epoch is early.
No-BN cells still queued (`alexnet_{k3x3,k2x2,kalt3-2}_stride4_3pool3x3_map1_fcdrop_nobn` and the two `_pretrained`)
may add cases.

**In the figures.** `analyze_geometry.load` gives every run `early_best` = best FP32 epoch before `EARLY_FRAC` (80%) of
its `epochs_budget` -- the 9 plus the borderline `kalt3-2_stride2_2pool2x2_map8_fc_nobn`, 10 runs. Nothing is dropped;
the INT8 of these runs is marked wherever it is drawn: a grey ring (14, 16, 18's INT8 panel, 19), a hatched bar (02-04,
05-11's INT8 bars, 15's FP32 -> QAT bar), an asterisk on the INT8 value (17, also on a Δ whose reference is marked), with
a legend entry (or, in 17, a title line) only when the figure has a marked run. `all_runs.csv`, `main_grid.csv` and
`kernel_geometry.csv` carry the column; `analyze_geometry` prints the list. Checked: with no run marked, every figure is
byte-identical to before (the test's fake tree without `epochs_budget`, and `design_figures --archive`, which never marks
the old AdamW runs); `tests/test_phase11_figures.py` marks its `*_fcdrop_nobn` fake runs so every mark is drawn. Figures
regenerated from the 44 runs synced from PCAD (summaries, layer stats, FP32/INT8 test logits, logs, resolved configs);
09 and 11 wait for their first pairs.

## Noise floors per regime and a ResNet block (2026-10-13, written before any of these runs)

**Why.** Three weak points of the 80-run design, found reading the 44 finished runs:
- **No-BN cells were judged by a GAP + BN band.** `noise_band` pooled only the 4 GAP + BN kernel cells (seeds 42-44):
  pooled SD 0.21 pp, band 2*sqrt(2)*SD = 0.60 pp. The design's 30 no-BN cells were judged against it, but there a run
  moves 2-4 pp between its own FP32 and QAT (the early best epoch, previous entry): in the s2 map8 fcdrop_nobn cells the
  3x3 vs 11-5-3 difference is -0.8 pp in FP32 and -4.3 pp in QAT, same seed. "Machine independence" (2026-10-06)
  already noted that the GAP band can understate an FC cell's spread; not acted on then. The previous entry rejected
  more seeds *as a fix* for the early/late coin; these seeds do the opposite job: they measure how far that coin moves a
  single-seed result, which is what a band is. User decision, 2026-10-13.
- **VGG had no band of its own**, and its headline is an equivalence: at VGG16's own head (FC + Dropout) 2x2 vs 3x3 is
  +0.23 pp at seed 42 (GAP: -2.51 pp). One seed cannot bound an equivalence. Its seed replicates were cut on 2026-10-04.
- **The kernel was tested only in plain nets** (AlexNet, VGG16). ResNet-18 is the residual net of the study (families).

**Not added: GAP + BN seeds.** The pre-registered kernel test is resolved at 3 seeds: each kernel vs 11-5-3-3-3 in FP32
is +0.74 (3x3) / -0.49 (2x2) / +1.51 (alt 3-2) pp against a 95% CI of +-0.40 pp (8 df); INT8 +0.99 / -0.54 / +1.62
against +-0.46. More seeds there after seeing a result near the edge would be optional stopping.

**Runs (18 new; the design goes from 80 to 98).**

| Block | Cells | Seeds | Runs | Slurm |
|---|---|---|---|---|
| `phase_11_kernel_head_bn_seed43/44` (no-BN floor) | `alexnet_{k11-5-3,k3x3,k2x2,kalt3-2}_stride2_2pool2x2_map8_fcdrop_nobn` | 43, 44 | 8 | `tupi_beagle` |
| `phase_11_vgg_kernel_head_seed43/44` (VGG floor) | `vgg16_{k3x3,k2x2}_stride1_5pool2x2_map2_fcdrop_bn` | 43, 44 | 4 | `tupi_4090` |
| `phase_11_resnet_kernel_stem` | 8 ResNet-18 cells below (2 moved from families) | 42 | 6 | `tupi_beagle` |

The fcdrop_nobn cell sits in 8 of the design's 12 contrast types (kernel x3, head, BN, Dropout, stride, pooling; the GAP
+ BN cell in 6), has the reference nets' FC + Dropout head (so its spread includes `AdaptiveAvgPool`'s nondeterministic
backward) and 3 of its 4 kernels had the early best epoch. Four kernels, not two: 8 df like the GAP + BN floor, and a
spread per kernel (the 3x3 one was the only cell of the four without the QAT jump).

**ResNet-18 block** (`models/baselines.py:ResNetAdapted`, `ml/model_registrations.py:RESNET_FX_KERNELS`). torchvision's
geometry for every cell (stem stride 2, MaxPool 3x3/s2, 2x2 map at 64px, GAP + BN), as VGG keeps its own; one seed,
since GAP + BN is the regime of the reference floor. Blocks are torchvision's `QuantizableBasicBlock` (FloatFunctional
add_relu), 2x2 convs with C2sp before every stride-1 one and none before a stride-2 one.

| Cell `resnet18_<k>_stride2_1pool3x3_map2_gap_bn` | Stem | Blocks (conv1, conv2) | Why |
|---|---|---|---|
| `k7-3` | 7x7 s2 | 3x3, 3x3 | ResNet-18 itself = `resnet18tv_scratch`, bit for bit at the same seed (`tests/test_registry.py`) |
| `k7-3 ..._pretrained` | 7x7 s2 | 3x3, 3x3 | = `resnet18tv`: keeps the pretraining contrast (now a `PAIRS` pair, not a `FAMILY_CONTRASTS` row) |
| `k3x3` | 3x3 s2 | 3x3, 3x3 | 7x7 -> 3x3 in the stem only |
| `k2x2` | 2x2 s2 | 2x2, 2x2 | the Winograd question, 3x3 -> 2x2 |
| `kalt3-2` | 3x3 s2 | 2x2, 3x3 | the alternating level of the AlexNet and VGG blocks |
| `k7-2` | 7x7 s2 | 2x2, 2x2 | stem and blocks apart; an accelerator that runs the first layer outside its Winograd engine |
| `k3x3deepstem` | 3x3 s2, 3x3, 3x3 (32-32-64) | 3x3, 3x3 | ResNet-C (He, T. et al., CVPR 2019 "Bag of Tricks" Sec. 4.2): the literature's small-kernel stem |
| `k2x2deepstem` | 2x2 s2, 2x2, 2x2 (C2sp) | 2x2, 2x2 | the same depth compensation in 2x2 |

`resnet18tv` / `resnet18tv_scratch` leave `phase_11_families.yaml` (21 -> 19 nets) for the block, before either ran:
the same nets under cell names, no duplicate run. Stems left out: the stride-1 / no-pool 64px stem (a geometry change,
~16x the MACs; geometry is the AlexNet geometry block's question), patchify stems (a 4x4/s4 conv is not a Winograd
candidate), ResNet-D (a shortcut change, not a stem). New contrasts: 7-3 -> 3x3, 7-3 -> 2x2, blocks 3x3 -> 2x2 under
the 7x7 stem, stem 7x7 -> 2x2 under 2x2 blocks, 3x3 -> 2x2 with deep stems, and single -> deep stem in 3x3 and 2x2 (the
two last ones in the compensation figure, with stacked); 3x3 -> 2x2, 3x3 -> alt and pretraining gain one pair each.

**Analysis rule, fixed now.** `analyze_geometry.noise_bands`: one floor per regime (family, BN) from the cells of every
`phase_11_*_seed43.yaml` -- AlexNet with BN (the reference), AlexNet without BN, VGG16. A cell's band is its regime's,
or the reference's when its regime has none (families, ResNet). A single-seed difference between cells a and b is
judged against `pair_band` = sqrt((band_a^2 + band_b^2)/2) = 2*sqrt(sd_a^2 + sd_b^2) -- the old 2*sqrt(2)*sd when both
share a regime. Until a floor's replicates run its band is NaN and nothing in that regime is judged: the 0.6 pp is no
longer applied to no-BN cells. Figure 17 greys each column by its own band; figure 14 draws one span per regime and
draws a pair hollow when it falls inside its own band; `factor_effects.csv` gets `band_fp32` / `band_int8` per
contrast. `convergence()` keeps the reference (strictest) band.

Open, not done here: the pre-registered kernel-effect CI (mean difference, pooled replicate SD, 8 df; "Protocol audit")
has no code yet -- the numbers above were computed by hand from the summaries.

## Figures readable without the code (2026-10-14)

Figure 14 did not say what a point is. Every Phase 11 figure now states its arithmetic and which side is better, with
one sign convention: **a difference is B - A for an A -> B contrast, and INT8 - FP32 for quantization; negative =
loses**. Figure 15 is flipped to it (it plotted FP32 - QAT and QAT - INT8 as "loss": the early-best gains were bars
going down); it now stacks QAT - FP32 and INT8 - QAT, the bar ending at INT8 - FP32, as in 14 and 19. Figures 05-10
name A and B in the legend, print B - A under each group and draw B in one colour (`B_COLOR`) instead of a per-factor
one that reused the kernel colours. 16 numbers the Pareto front with a key beside it (the names overlapped); 18 draws
GAP as points only (its line crossed the two geometries it was never trained at); 20 and 21 no longer say "top-1 on
the test set" (latency; validation-split curves). No number changed; `factor_effects.csv`'s `factor` label for the
head and pooling rows now names their levels, like the figures.

## Figures renumbered 01-19, and a QAT-curves figure (2026-10-14)

The numbering had the gaps of retired figures (01, 12, 13). Now 01-19 without gaps; every entry above this one uses
the old numbers. Old -> new: 02-11 -> 01-10 (kernel 01-03, factors 04-09, compensation 10, still waiting on its runs),
14 -> 11 (matched pairs), 15 -> 12 (QAT vs conversion), 16 -> 13 (Pareto), 17 -> 14 (main grid), 18 -> 15 (kernel x
geometry), 19 -> 16 (INT8 robustness), 20 -> 17 (latency), 21 -> 18 (FP32 curves). The PNGs were moved, not redrawn
under new names; `results/archive_adamw_recipe/figures_generated/phase_11_preview/` keeps the old 16-21 names (a
`--archive` rerun would write 13-19 next to them).

New figure 19 (`design_figures.fig_qat_curves`): the 50 QAT epochs of figure 18's nets, validation top-1 with
fake-quant, the FP32 best it starts from (dotted) and the real INT8 as a diamond at the epoch it comes from. That epoch
is QAT's best on the validation split (`qat_best_epoch`, now `qat_best_ep` in `all_runs.csv`), not its last: checked
on two runs, `qat_top1` = the log's maximum and the INT8 sits 0.05 and 0.11 pp under it. No train curve: ~20 pp above
validation, it would flatten the 0.1-3 pp the QAT moves. The early-best FC no-BN cells show their +2-3 pp as QAT
curves climbing from the FP32 line for ~20 epochs.

## The baseline in every figure; latency on one machine (2026-10-14)

The AlexNet original from scratch (`BASE_KEY`) is now the comparison point wherever a figure lacked it, drawn one way:
one dashed line at its top-1 named on the plot with both numbers (`reference_lines`: its FP32 and INT8 sit ~0.2 pp
apart, the old dashed + dotted pair overlapped), or a big black ring where it is a point (13, 15, 16, 17), or its
validation curve in black (18); 14 states its numbers in the title. 11 and 19 stay without (11 plots B - A only; at
35% it would undo 19's zoom). Figure 17 keeps only the runs of its most common machine (tupi3-6 today; the 15 measured
on beagle or tupi1/2 wait for the one-machine re-measurement, latency compares within a machine only) and draws the
baseline's ms per MAC as a slope-1 line: above it = slower per MAC than the AlexNet original. Figure 15 drops GAP
(trained at the two layouts only; figures 01/02 have it) and names the design's cells still queued.

## Three figures from the literature (2026-10-14)

What the figures did not show yet, each with its reference:
- **20, INT8 prediction flips** (Hooker et al. 2019, "What Do Compressed Deep Neural Networks Forget?"): the % of test
  images right in FP32 and wrong in INT8, and back, from the tracked test logits. First read: a net with INT8 - FP32
  near 0 still flips 1.5-4% of the test images each way; the early-best FC no-BN cells flip 10-12%.
- **21, critical-difference diagram** (Demšar, JMLR 2006): the 4 kernels' mean rank over the 8 AlexNet configurations
  that trained all four, Friedman + Nemenyi at alpha 0.05 (`studentized_range`, CD 1.66 at N = 8). First read: FP32
  ranks 11-5-3-3-3 1.50, 3x3 2.25, alternating 2.50, 2x2 3.75 (Friedman p = 0.006); only 11-5-3-3-3 vs 2x2 clears
  the CD. INT8 the same order but alternating before 3x3. Beside each diagram, the table it averages (each kernel's
  position and top-1 per configuration): 11-5-3-3-3 is 1st in every FC configuration and 3rd at 64px GAP, where the
  alternating kernel is 1st -- a kernel x head interaction the mean rank hides.
- **22, effective receptive field** (Luo et al., NeurIPS 2016; RepLKNet's Fig. 1): |d centre unit of the last conv /
  d pixel| over 200 test images, from the FP32 checkpoints (fetched from PCAD, gitignored). Half the influence sits in
  25.1% of the image for 11-5-3-3-3, 23.5% for 3x3, 22.3% for alternating, 17.8% for 2x2 (64px, GAP + BN); 34.2% for
  the AlexNet original, the same kernels at its stride-4 + three-pool layout: its last conv units step 16 px, the
  64px layout's 8 px. The theoretical field covers the whole 64x64 image for every net. Stacked cells (2026-10-19): 33.1% for
3x3 stacked and 29.8% for 2x2 stacked, against 23.5% / 17.8% for the single-kernel nets.

## Large stem, small-kernel body (2026-10-14)

Figures 14 and 21: the 11-5-3-3-3 kernels lead in every FC configuration, but nothing says whether the lead is the
11x11 conv1's or the 5x5 conv2's. It matters for the accelerator: conv1 has stride 2 in every 64px cell and standard
Winograd F(m,r) is for stride-1 convs, so restricting conv1's kernel buys no Winograd eligibility. If the lead is
conv1's, "AlexNet's conv1, a 3x3 / 2x2 body" is the Winograd-friendly design. The ResNet block asks it of ResNet-18
(k7-3 -> k7-2 -> k2x2); AlexNet had no such cell. New block `phase_11_large_stem`, 4 runs, the mirror of
`phase_11_stacked` (which compensates with depth): kernels `k11-3` = (11, 3, 3, 3, 3) and `k11-2` = (11, 2, 2, 2, 2)
(`FX_KERNELS`; the grid registers them at every geometry, only these 4 run) x head {GAP, FC + Dropout}, BN, 64px
geometry (stride 2, two 2x2 pools, 8x8 map). BN because that regime has its seed floor (GAP + BN, 3 seeds) and the
cleanest 11-5-3-3-3 vs 3x3 gap (FC + Dropout + BN, +1.5 pp). Four new contrasts, B - A, 2 pairs each (GAP, FC +
Dropout), in figure 11: conv1 3x3 -> 11x11 (body 3x3), conv1 2x2 -> 11x11 (body 2x2), conv2 3x3 -> 5x5 (conv1 11x11),
body 3x3 -> 2x2 (conv1 11x11 kept); the head contrast gains 2 pairs (17 -> 19). Colour: purple = a large conv1 / stem
before a small-kernel body, as ResNet's k7-2; darker = 2x2 body. Figure 22 gets their panels (GAP + BN). Queued on
PCAD after the 8 AlexNet no-BN noise-floor seeds (moved to the head of the queue the same day: without them every
no-BN contrast has no band), ahead of the families.

## Input 224 and VGG kernel blocks, on nyx (2026-10-17)

Two new blocks, 18 runs, trained on nyx (the lab's RTX 4060 Ti 16 GB / Ryzen 7 9700X box), since PCAD's queue held 37
lines and tupi was full.

**Input size** (`phase_11_input224`, 5 runs). torchvision's AlexNet layout collapses to a 1x1 map at 64 px: scratch
35.47 / pretrained 36.82 % test, against 44.00 / 51.89 at the 64px layout's 8x8 map; pretraining buys +1.3 pp there
against +7.9. The block feeds the 5 torchvision-layout cells of `phase_11_dropout_pretraining` (4 kernels with AlexNet's
FC + Dropout head, + the pretrained 11-5-3) Tiny ImageNet enlarged to 224x224, the input the layout was designed for
(Krizhevsky et al. 2012): the map is 6x6 again (cells `..._map6_..._in224[_pretrained]`, map computed at 224).
`DataConfig.upscale_to`: training augments at 64 px as every run does (pad-4 crop, flip, AutoAugment) and resizes last
(bilinear); Resize draws no random number, so from the same seed each sample is its 64px twin's sample enlarged
(`tests/test_phase11_runs.py` checks it bit for bit); val/test are resized to 224 too. Enlarging adds no information,
so the contrast isolates the geometry. Cost: 0.095 -> ~0.71 GMACs. New contrast "Entrada 64 -> 224 px", 5 pairs;
`input_size` joins the pairing factors, so no other contrast mixes the two sizes (the 4 AlexNet kernel contrasts and
pretraining gain one 224 pair each).
Precedent for enlarging small images to feed an ImageNet net: BiT's fine-tuning rule (Kolesnikov et al., ECCV 2020
Sec. 3.3, "We resize input images with area smaller than 96x96 pixels to 160x160 pixels, and then take a random crop of
128x128 pixels"). BiT resizes first and crops at the large size; augmenting at 64 px and resizing last is this study's
choice, so each 224 sample is its 64px twin's and the input size is the only variable. Limitation: the pretrained cell
is fine-tuned with the from-scratch recipe (SGD lr 0.01, 500 epochs), not a fine-tuning one (BiT: lr 0.003, 500-20k
steps), as its 64px twin was -- the 64 -> 224 contrast is fair, the absolute pretrained number is not the best a
fine-tuning recipe would give (the one-recipe limitation of `_protocols/no_patience.yaml`: Bello et al. 2021, Wightman
et al. 2021).

**VGG kernel blocks** (`phase_11_vgg_kernel_blocks`, 9 runs). One kernel per VGG16 block (2, 2, 3, 3, 3 convs),
`kblocks<5 kernels>` -- kalt3-2 alternates conv by conv instead: alternating blocks 3-2-3-2-3 / 2-3-2-3-2, early vs
late 3-3-3-2-2 / 2-2-2-3-3 (the unrun `k3x3then2x2` / `k2x2then3x3`, renamed), and one 2x2 block in a 3x3 net at each of
the 5 positions (at 64 px blocks 3 and 4 hold 60% of the conv MACs, block 5 9%). GAP + BN only: at seed 42, 3x3 -> 2x2
costs 2.5 pp with GAP (59.35 -> 56.84) and nothing with FC + Dropout (59.22 / 59.45; kalt3-2 59.30), so only GAP can
rank the patterns. Its floor: `phase_11_vgg_kernel_head_seed43/44` gain the 3x3 / 2x2 GAP + BN cells (4 runs). Each
pattern is one contrast, 3x3 -> blocks, 1 pair.

**Machines, one tree.** The nyx runs use `--runtime pcad` with `PCAD_DATASET_ROOT` at the dataset rsynced from PCAD
(each run's provenance records its sha256; `test_every_run_saw_the_same_dataset` checks they all match), so they land at
`outputs/pcad/<experiment>/<model>/`, the path they have on PCAD, which keeps their checkpoints and logs (rsynced after
each run). The tree is organised by experiment whatever the machine; the machine is data: each run's provenance
(hostname, GPU, CPU), `all_runs.csv` (`host`, new: nyx and hefesto share one GPU / CPU model) and the new
`design_status.csv` (one row per planned run of the phase_11 yamls: where it ran, its test top-1, blank while pending).
Accuracy is machine-independent by the 2026-10-06 measures (TF32 off, exact INT8 kernels, both checked per run);
latency still compares only within one machine (the final re-evaluation on tupi3-6). `scripts/lab/run_queue.sh` runs
the nyx queue one job at a time and, between runs, waits while anyone else computes on the GPU.

**Compatibility.** With the new config field, `scripts/train.py:_protocol` reads a None field as absent: every run saved
before it has no `upscale_to`, and would otherwise be refused on a re-evaluation (`refuse_foreign_run_dir`) and fail
`test_every_finished_run_is_the_protocol`. Existing cell names, protocols and figures 01-22 are unchanged: the figures
read `design_figures.core()` (64 px, no kernel blocks); the two new questions get figures of their own when their runs
land.

## Progress 2026-10-19: 70 of 120 runs, the FC + Dropout noise floor, two figure fixes

**Status.** 70 of the 120 planned runs (14 yamls) are finished and all 70 sit in PCAD's tree and on the laptop (the 3
`phase_11_vgg_kernel_blocks` runs were rsynced nyx -> PCAD whole, checkpoints and logs included, then compared with an
rsync dry run: identical). The 50 left, at 08:30: PCAD has 1 running (seed 44 `kalt3-2` FC + Dropout, no BN, on
beagle), 7 submitted (`large_stem` x 4, `k2x2stacked` FC + Dropout + BN, `alexnet_bottleneck`, `alexnet_fire`) and 29 in
the feeder's file (17 `families`, 8 `resnet_kernel_stem`, the 4 FC + Dropout VGG seeds); nyx has `kblocks2-2-2-3-3`
running and 12 queued (the 4 GAP VGG seeds, 5 `kblocks`, 3 `input224`). Every pending run has a place; none is
unassigned.

**New numbers** (test top-1, seed 42, FP32 / INT8):
- *Stacked, GAP + BN.* 3x3 -> two 3x3 per stage: 53.5 -> 55.9 / 53.6 -> 56.2 (+2.4 FP32), 167 -> 451M MACs. 2x2 -> two
  2x2: 52.4 -> 57.3 / 52.4 -> 57.6 (+4.9), 74 -> 201M MACs. The stacked 2x2 net is ahead of the stacked 3x3 net
  (57.25 vs 55.87) at less than half its MACs, on one seed (GAP + BN floor: 0.6 pp).
- *VGG kernel blocks, GAP + BN* (nyx), against 3x3 at 59.35 / 59.47 and 2x2 at 56.84 / 56.90: 3-2-3-2-3 58.73 / 58.85,
  2-3-2-3-2 58.67 / 58.30, 3-3-3-2-2 58.79 / 58.83. FP32 sits 0.56-0.68 pp under 3x3 for every pattern -- a quarter of
  the 2.5 pp the full 2x2 costs, 2-3-2-3-2 included (8 of 13 convs are 2x2). Whether that is above the floor waits for
  the GAP seeds 43/44 (queued on nyx); 3 of the 9 patterns are in.
- *Input 224* (nyx): the scratch 11-5-3 net trains to 49.54 / 49.72 at 224 against 35.47 / 35.68 at 64 px (same layout,
  6x6 map instead of 1x1). The pretrained twin's 53.42 / 60.11 is not comparable on INT8: its best FP32 epoch is the
  10th of 500 (`early_best`), so QAT trains an un-annealed checkpoint and the 6.7 pp is QAT's extra training, not
  quantization (the one-recipe limitation noted on 2026-10-17; ringed in the figures).

**Noise floor, FC + Dropout, no BN.** Seeds 42/43/44 now exist for 3 of the 4 kernels (2 for `kalt3-2`, seed 44
running): the band is +-0.8 pp FP32 and +-3.7 pp INT8 (GAP + BN: +-0.6 / +-0.7). The INT8 band is not quantization noise.
9 of the 11 runs peak at FP32 epoch 55-80 of 500 and gain +2.7 to +3.8 pp from QAT's extra training; the 2 that peaked
late (seed 42 3x3 at 462, seed 44 11-5-3 at 474) gain -0.1 / +0.1. Which side of that line a seed falls on decides its
INT8, so single-seed INT8 contrasts in this regime need the ring (figures 02, 11, 14, 16) before they are read.

**Figures.** 01-21 regenerated on the 70 runs (`analyze_geometry`, `plot_kernel_comparison`, `factor_effects`,
`design_figures`; the 141 gitignored logs for 18/19 fetched by `analyze_geometry.convergence`'s rsync); 22 not, since
it reads the FP32 checkpoints of the 4 kernels and none of those runs changed. `10_compensation_block.png` is drawn for
the first time (3 stacked pairs). Two defects the new runs exposed, both fixed in `design_figures.py`:
(1) figure 15's subtitle said "ainda na fila: 11-5-3-3-3 e 3x3 e 2x2 e alternado 3-2 em layout original", cells that
had finished: `fig_geometry`'s pending filter matched the `phase_11_input224` cells too (same stride and pools as the
layout original, added 2026-10-17), now `input_size == 64`; (2) the x labels "3x3 empilhado" / "2x2 empilhado" of 16/20 ran
into each other once the 2x2 stacked cell landed, `group_ticks` now wraps labels at 10 characters.
`tests/test_phase11_figures.py` passes (4 tests).

**Still without figures.** `phase_11_vgg_kernel_blocks` and `phase_11_input224`: no figure code exists for them (the
2026-10-17 note said "when their runs land"), and `design_figures.core()` keeps them out of every existing figure and of
`factor_effects`' contrasts, though the contrasts themselves are defined (`PAIRS`' "Entrada 64 -> 224 px", one `kblocks`
pair each). They get figures once more of the 18 runs are in.

**Baseline reference lines (2026-10-19).** The dashed line every AlexNet figure drew, "AlexNet original (do zero)" at 35.5
/ 35.7 %, is torchvision's AlexNet with nothing adapted to 64 px, and 35.5 is the 1x1 map's number, not AlexNet's. The run
is converged and not a training fault: validation sits at 34-36 % from epoch ~100 while train accuracy climbs 40.8 ->
70.4 -> 94.7 % (epochs 100 / 250 / 500), i.e. it memorises (57.8M parameters, 90k images, no BN). The same net, kernels,
head and recipe reach 44.0 at the 64px layout (8x8 map, train 98.2 %) and 49.5 / 49.7 with the input enlarged to 224 (6x6
map, train 98.5 %): the 1x1 map costs 8.5-14 pp on its own, the "geometry is worth ~17 pp" of 2026-09-24. Read against 35.5,
nearly every adapted net "beats AlexNet" by 8-23 pp, which is the geometry and says nothing about kernels. Changes:
`BASE_LABEL` is now "AlexNet torchvision sem adaptar (mapa 1x1)" (the run itself is unchanged), and
`analyze_geometry.reference_lines` draws a second, dotted line beside it at `HEALTHY_KEY` (the 224 run: FP32 and INT8 agree
within 0.2 pp, `best_ep` 455 -- the 64px-layout twin's INT8 47.7 is QAT's extra training, so it makes a worse reference),
labelled "AlexNet torchvision com entrada ampliada a 224 px (mapa 6x6)". It is drawn in the AlexNet rows of figures 01, 02, 04-10 and 15
(VGG and ResNet rows keep their own single reference), named in figure 14's title, and read straight from the run's summary
since the 224 block is outside `core()`. Kernel contrasts are unaffected: their reference was already the 11-5-3-3-3 of the
same cell. Caveat: the 224 line is the 64px images enlarged, no new information, so it is "AlexNet at its design geometry",
not "AlexNet on 224 px images". Figure 22 (receptive fields) was redrawn the same day (see "Figures 22-24" below). Figure 15 gains 2 pp of headroom at the top for the new label. The factor figures (04-10) are at least 13 in wide now (11 before):
the longer label outside the axes squeezed figure 10's three groups until their tick labels ran into each other.

**Figures 22-24 (2026-10-19).** Three changes, all on the 70 finished runs.
- *23_input_224.png* (new): `factor_effects` now builds its contrast table from `frame(everything=True)`, so the "Entrada (64 -> 224 px)"
  pairs and the 9 `kblocks` contrasts exist (the latter only in `factor_effects.csv`; figures 11 and 21 stay on `core()`). Two pairs so far:
  scratch 35.5 -> 49.5 FP32 (+14.1 pp, INT8 +14.0) and pretrained 36.8 -> 53.4 (+16.6; INT8 +22.9 is QAT's extra training, hatched).
  `cell_label` now says "224 px" on a 224 cell, so figure 08's pretraining pairs at 64 and 224 px no longer carry the same label.
- *24_vgg_kernel_blocks.png* (new, `design_figures.fig_kblocks`): a dot plot (FP32 filled, INT8 hollow) of VGG16 + BN + GAP, seed 42: all
  3x3, the finished `kblocks` patterns ordered by how many of the 13 convs are 2x2, the conv-by-conv alternation, all 2x2, with the 3x3
  floor band (AlexNet + BN's +-0.6 pp stands in, named in the legend, until the VGG16 seeds finish). 3 of 9 patterns so far: 5/13, 6/13
  and 8/13 convs at 2x2 sit 0.56-0.68 pp under 3x3 in FP32, at the lower edge of that band, a quarter of the 2.5 pp the all-2x2 net loses.
  Unfinished patterns are named in the title.
- *22_effective_receptive_field.png* redrawn with the new baseline name (shortened to "AlexNet sem adaptar" in the panel title) and the
  two stacked nets, whose field is wider: half the influence in 33.1% (3x3 stacked) and 29.8% (2x2 stacked) of the image vs 23.5% / 17.8%.
  Running `receptive_field` without the FP32 checkpoints still overwrites the PNG with empty "checkpoint so no PCAD" panels (it did, once,
  and `git checkout` restored it); the 7 checkpoints were fetched from PCAD, used and deleted.
- Backup: Hestia's `~/dnn_study_backup` now has the 105 files (15.5 GB) of runs finished after 2026-10-16 (size-checked against PCAD: 0
  missing, 0 different); the one running seed-44 cell was left out on purpose (its checkpoint changes under `--size-only`).

## Progress 2026-10-20: 75 of 120 runs, the no-BN floor closed, early best epochs outside the floor cells

**Status.** 75 of 120 done (`design_status.csv`). The 4 nyx runs finished since 10-19 (`vgg16_kblocks2-2-2-3-3`, the seed 43
3x3 / 2x2 GAP pair, seed 44 3x3 GAP) were rsynced nyx -> PCAD whole (84 files, 2.2 GB; an `rsync -c` dry run afterwards: 0
differences) and to the laptop without `*.pth` / `*_best.pth.gz`, like every other run here; PCAD's seed 44 `kalt3-2` FC +
Dropout no-BN run came down too. The 45 left: PCAD 1 running (`large_stem` k11-3 GAP + BN, beagle), 7 submitted, 28 in the
feeder's file (16 `families`, 8 `resnet_kernel_stem`, the 4 FC + Dropout VGG seeds); nyx 1 running (seed 44 2x2 GAP), 8 queued (5 `kblocks`, 3
`input224`). PCAD moves ~3 runs a day: tupi5 is down and tupi1-4/6 are held by other users' jobs.

**Audit of the 75 (nothing found).** One training config, one QAT config, one data config (the 2 `input224` runs add
`upscale_to: 224`; the 3 runs saved before that field carry it as null); the seed is the experiment's in every run;
`git_dirty` false and `quant_protocol` 2026-10-07 everywhere; 500 / 50 epochs used; `int8_kernel_max_err_steps` <= 1;
`agreement_qat_int8` >= 0.98; |INT8 - QAT| <= 0.4 pp; best val - test FP32 between -1.0 and +1.3 pp; no NaN in any log.
The 7 commits the runs trained on differ, from 49a66f5 to a216556, in `ml/` and `scripts/train.py` only by `upscale_to` and
bookkeeping (CSV rows, epoch counts): no change to the training of an existing cell. The 4 runs with two earlier jobs in
`provenance_history` are the pilots (FP32 on beagle, QAT redone on d5c76e1, 2026-10-09/10); the 2x2 one trained on 8d7aca0,
which already has C2sp. The seed 42 / 43 VGG GAP 3x3 runs land 0.02 pp apart (59.35 / 59.37), as do the 2x2 ones (56.84 /
56.86): different runs (top-1 agreement 0.64, best epochs 472 / 482), a coincidence.

**No-BN floor closed (FC + Dropout, 4 kernels x 3 seeds).** Seed 44 `kalt3-2` peaked late (best epoch 495): band +-0.80 pp
FP32, **+-4.40 pp INT8** (+-3.7 with 11 runs on 10-19). Each kernel against 11-5-3-3-3 of the same seed (42 / 43 / 44):

| | FP32 | INT8 |
|---|---|---|
| 3x3 | -0.83 / -1.25 / -1.62 | **-4.40 / -1.23 / +1.88** |
| 2x2 | -4.71 / -3.88 / -4.91 | -5.05 / -4.48 / -0.97 |
| alt 3-2 | -1.29 / -1.45 / -1.69 | -1.63 / -1.96 / -1.51 |

The INT8 3x3 contrast changes sign with the seed: it follows which of the two nearly equal val peaks (epoch ~60 / ~460) each
run picked. Alt 3-2 looks stable in INT8 only because both of its runs fell on the same side in every seed (early, early,
late). In this regime the kernel effect is read in FP32 (stable within 0.8 pp, same sign in all 3 seeds) and the quantization
cost as QAT -> INT8; a single-seed INT8 contrast of a no-BN cell under ~4.4 pp is not evidence either way.

**Early best epochs outside the floor cells.** The 2026-10-13 entry expected the queued no-BN cells "may add cases"; they
did, 20 runs marked now (`analyze_geometry` prints them):
- *Torchvision layout (map 1x1), FC + Dropout, no BN* (`phase_11_dropout_pretraining`): 3x3, 2x2 and alt 3-2 peaked at epoch
  110 / 165 / 135, the 11-5-3-3-3 baseline late. Here the early peak beat the late one by 0.7-1 pp (not the 0.05-0.5 pp of the
  map-8 cells). Against the baseline, FP32 -3.95 / -7.65 / -3.86 pp, INT8 -0.60 / -5.27 / -1.94: in figure 01's INT8 bars
  3x3 looks even with the original kernels, while FP32 puts it 4 pp behind.
- *Pretrained cells, another shape.* Not two equal peaks: one early peak, and the run never gets back to it. Val peaks at epoch
  11 (s2 map 8, 0-based) / 10 (`_in224`); the best val after epoch 200 is 4.4 / 1.3 pp lower. At lr 0.01 the pretrained
  features are lost in the first epochs and the run continues like a scratch one; QAT (lr 1e-4) is what fine-tunes the
  epoch-10/11 checkpoint, +5.0 / +6.7 pp. The pretraining gain therefore depends on the stage read: s2 map 8 +7.9 FP32 /
  +9.2 INT8 (its scratch twin is early too), 224 px **+3.9 FP32 / +10.4 INT8**, map 1 +1.4 / +1.5 (both late). The 64 px map-1
  pretrained twin peaked late (best epoch 469), so figure 23's pretrained 64 -> 224 pair is fair in FP32 (+16.6) and not in
  INT8 (+22.9, hatched since 10-19). This is the measured size of the one-recipe limitation noted on 2026-10-17 (a fine-tuning
  lr is outside the protocol); no change to the runs.

**VGG16 floor (GAP + BN), 5 of 6 runs.** 3x3 59.35 / 59.37 / 59.09 (seeds 42 / 43 / 44), 2x2 56.84 / 56.86 (seed 44
running): band +-0.31 pp FP32 / +-0.56 INT8 (`factor_effects`' `noise bands`), now figure 24's own band instead of AlexNet +
BN's +-0.6 standing in. New pattern `kblocks2-2-2-3-3` (7/13 convs 2x2): 58.46 / 58.49. The 4 finished patterns sit 0.56-0.89
pp under 3x3 in FP32, beyond VGG's band, at 22-35% of the 2.51 pp the all-2x2 net loses.

**Figures.** `analyze_geometry`, `plot_kernel_comparison`, `factor_effects` and `design_figures` rerun on the 75 runs: 02, 03,
11 and 24 changed (new runs and bands), plus `all_runs`, `convergence`, `design_status`, `factor_effects`, `factorial_pairs`
and `main_grid` CSVs; 23 has no new pair; 22 not rerun (it needs the FP32 checkpoints, none of its runs changed).
`tests/test_phase11_figures.py` passes (4 tests).

## Figures made lighter, figure 18's train line, accuracy x size (2026-10-20)

User request: every figure clear and self-explanatory; 11 was too heavy; is 18's "treino (com augmentation)" right; an
accuracy x size plot. What changed, one place each:
- *Early-best label* (`analyze_geometry.EARLY_LABEL`, every legend that has the mark): "INT8 inflado pelo QAT (melhor época FP32
  antes de 80% do treino)" -- it was the longest line of nearly every legend.
- *11* (`factor_effects.fig_matched_pairs`): FP32 and INT8 only -- the INT8 - FP32 panel is per net in 12 / 16; the 3 grey seed
  spans (one per regime, overlaid) are gone, each pair is still judged by its own two cells' band (hollow = inside); the k/n
  column moved into the CSV (`factorial_pair_summary.csv`, `*_n_positive`) and the row label says how many pairs; an INT8 pair
  with an early-best cell is grey instead of ringed. Legend: 9 entries -> 4.
- *13 / 25* (`design_figures.fig_pareto`, one figure per cost): 13 = top-1 INT8 x MACs, new 25 = top-1 x model size in two panels,
  FP32 x FP32 MB and INT8 x INT8 MB (`analyze_geometry.load`'s new `fp32_eff_mb`; INT8 x size was 13's right panel, not found). No faint FP32 markers; the marker is the family (AlexNet / VGG16 / ResNet-18 / other), replacing
  head-as-marker + a black VGG outline; the head stays in the front's key. Both state that the costs are the effective ones
  (`int8_eff_mb`/`macs_eff_m`: without the FC weights that only multiply AdaptiveAvgPool copies). 17 uses the same markers.
  25 draws every net, `frame(everything=True)`: the 224 px pretrained AlexNet (53.4 FP32 / 60.1 INT8, early best) was missing
  from it under `core()`, though a net's size does not depend on its input; the VGG kernel-block patterns come in too (grey,
  2 of them on the front: blocos 3-3-3-2-2 and 3-2-3-2-3). A pretrained net gets a black outline in 13 and 25.
- *18*: the dashed line is `Trainer`'s `train_acc` -- the running mean over the epoch, in train mode, on the augmented batches,
  so with Dropout on in the FC heads (`ml/trainer.py:_train_one_epoch`). "com augmentation" was right but incomplete: in the FC
  + Dropout panels the train - val gap includes Dropout. Label now "treino: média da época, com augmentation (e Dropout ligado na
  cabeça FC)".
- *15*: the reference lines' labels sat on the kernels' lines inside the axes; now line only on FP32, labels outside on INT8.
- *16*: single panel; the max / p99.9 scatter (a null result, Spearman ρ = -0.05, n = 36) is one sentence in its title.
- *04-10, 23*: the "parâm. / MACs %" line left the tick labels (cost has 13 / 25).
Unchanged: 01-03, 12, 14, 19-21, 24 (shorter early label only); 22 (needs the FP32 checkpoints). `tests/test_phase11_figures.py`
expects 25 figures; passes.

**Machines after the push (2026-10-20, 57e926c).** PCAD's `~/dnn_study` pulled 8dd735c -> 57e926c: the 247 tracked files of
the runs committed since 10-16 sat there untracked and blocked the pull; they were moved to
`~/dnn_study_prepull_untracked_20261020/` (961 MB), and after the pull all 247 `cmp` equal to the checked-out copies (the
moved copies are redundant). nyx's sparse clone pulled a216556 -> 57e926c. The code PCAD's pending jobs will import changes
the training path only by `DataConfig.upscale_to` (None by default) and bookkeeping -- what nyx has run since 10-17, same
protocol. Both checkouts clean in ml/models/scripts/configs. `large_stem` k11-3 GAP + BN (job 832113) finished at 09:40:
54.55 FP32 / 54.24 INT8 test, best epoch 481, agreement_qat_int8 0.991 -- on PCAD only, not brought to the laptop or
figures yet (user: not yet). Queues: PCAD 8 jobs (k11-3 FC + Dropout running on beagle) + 27 lines, nyx 1 running + 8,
0 failed on either.

## Controls and robustness runs (2026-10-21): 71 runs, queued the same day

**Why.** At 80 of 120 runs, the open doubts the log itself lists: most contrasts have one seed (3 seeds only for 8 AlexNet cells and VGG16's
3x3 / 2x2); ResNet-18 and the VGG kernel blocks have no floor of their own; no-BN INT8 is +-4.4 pp; the pretrained cells peak at epoch 10-11
(lr 0.01 erases the pretraining, "Progress 2026-10-20"); the kernel ranking might be the single recipe's; 2x2 loses 4/9 of the MACs together with
its kernel; and everything is Tiny ImageNet. The user approved all eight proposals; the first plan (65 runs) became 71 when the fine-tuning
lr turned out to need two values (below).

| # | experiment (yaml) | cells | runs |
|---|---|---|---|
| 1 | `phase_11_vgg_kernel_blocks_seed43/44` | the 5 one-2x2-block patterns (`kblocks2-3-3-3-3` ... `3-3-3-3-2`), VGG16 GAP + BN; wave 1 = the 2 finished patterns (4 runs, nyx), wave 2 = the 3 queued ones after their seed 42 | 10 |
| 2 | `phase_11_large_stem_seed43/44` | k11-3 / k11-2 x {GAP, FC + Dropout}, BN (k11-3 GAP + BN: +1.7 pp over 11-5-3-3-3 at seed 42, band +-0.6) | 8 |
| 3 | `phase_11_resnet_kernel_stem_seed43/44` | `resnet18_k3x3`, `resnet18_k2x2` | 4 |
| 4 | `phase_12_finetune_pretrained[_in224]_lr1e3` / `_lr1e4` | the 6 pretrained twins (AlexNet map 1 / map 8, VGG16 3x3 FC + Dropout, ResNet-18 k7-3, MobileNetV2; AlexNet at 224 px) | 12 |
| 5-6 | `phase_11_kernel_controls` (+ `_seed43/44`) | `k2x2_w150`, `k3x3_w67`, `k5x5` GAP + BN (3 seeds each), `k5x5` FC + Dropout (seed 42) | 10 |
| 7 | `phase_12_lr_half` / `_lr_double` | AlexNet GAP + BN k11-5-3 / 3x3 / 2x2 at lr 0.005 / 0.02, seed 42 | 6 |
| 8 | `phase_12_cifar100` (+ `_seed43/44`) | AlexNet k11-5-3 / 3x3 / 2x2 / alt 3-2 + VGG16 3x3 / 2x2 / alt 3-2, GAP + BN, `_in32` | 21 |

Phase 11 gains 32 planned runs (120 -> 152, 23 yamls), Phase 12 has 39 (9 yamls).

**Why two slugs.** `analyze_geometry.load()` reads `phase_11_*`, and `design_figures.frame()` asserts that no (model, seed) appears twice:
an lr-0.005 run of `alexnet_k3x3_..._gap_bn` seed 42 next to the lr-0.01 one would stop every Phase 11 figure. A run on another recipe or
dataset is therefore its own experiment, `phase_12_*` (CLAUDE.md: one slug per phase, a different protocol is never filed into another's
slot); `load(prefix="phase_12_")` reads them, `scripts/phase12/robustness.py` draws them. `tests/test_config.py` pins each phase_12 yaml to the
Phase 11 recipe plus one declared override (`PHASE_12_OVERRIDES`); every `phase_11_*.yaml` stays the exact protocol.

**Decisions and their references.**
- *Fine-tuning lr (#4).* Li, Chaudhari, Yang, Lam, Ravichandran, Bhotika, Soatto, "Rethinking the Hyperparameters for Fine-tuning" (ICLR 2020): the
  best fine-tuning hyperparameters, the effective lr above all, depend on the target dataset and on its similarity to the source, unlike
  from scratch -- so no single lr is claimed. Their grid (App. D, eta in {0.02, 0.01, 0.005, 0.001, 0.0001}); the two points run are 1e-3 and 1e-4,
  and each net is read at the lr with the better *validation* top-1 (the 90/10 split, never the test set). Our own evidence for the small end: QAT at
  lr 1e-4 recovered +5.0 / +6.7 pp from the epoch-10 / 11 checkpoint of the pretrained cells ("Progress 2026-10-20"). 100 epochs, same SGD /
  momentum / weight decay / cosine / label smoothing / augmentation; QAT by the protocol's own rule (Wu et al. 2020 App. A.2: ~1/10 of the
  steps, 1/100 of the initial lr): 10 epochs at 1e-5 -> 1e-7 (lr 1e-3) and 1e-6 -> 1e-8 (lr 1e-4). Kornblith et al. (CVPR 2019) was looked up
  for a default lr and gives none here, so it is not cited as support.
- *lr octave (#7).* lr 0.005 and 0.02, one octave either side of 0.01; QAT unchanged, so only the FP32 lr moves.
- *Width control (#5).* Conv MACs at the 64px layout, 3x3: 9 x 18.55M = 166.9M; 2x2: 4 x 18.55M = 74.2M. A 2x2 net at width w has
  4 x (0.197M w + 18.35M w^2) = 166.3M at w = 1.5 (-0.4%); a 3x3 net at w = 2/3 (channels 43-128-256-171-171) 74.8M (+0.8%). Hand-computed from the
  layer shapes; `tests/test_registry.py::test_controls_and_cifar_cells_are_what_their_names_say` checks the built nets within 2%.
  The weights match as well (same k^2 Cin Cout). The 3 input channels never scale.
- *CIFAR-100 (#8).* The exporter writes the 50 000 training images and the 10 000 official test images in Tiny ImageNet's folder layout, so
  ml/data.py, runtime.py and scripts/train.py are untouched; `PCAD_DATASET_ROOT` picks the data (as on nyx) and the path lands in
  `resolved_config.json`. One line in ml/data.py asserts `len(classes) == data.num_classes`. Hold-out 90/10 of train = He et al. (CVPR 2016
  Sec. 4.2)'s CIFAR 45k/5k, already the protocol's reference. Recipe identical (pad-4 crop + flip + AutoAugment's ImageNet policy: kept so that only
  the data differs; Cubuk et al. publish a CIFAR-10 policy, which would be a second change). Same nets as at 64 px (stride-2 stem, two 2x2 pools:
  map 4x4; VGG16: map 1x1), not CIFAR-style nets: the question is whether the contrast moves with the data. Cells are named `_in32` (fed 32x32).
  The loader, not the GPU, bounds these runs (4 workers, AutoAugment): ~3-4 h each, estimated.

**What changes in the analysis.**
- `core()` and `factor_effects.design_cells()` leave out `width != 1` and `k5x5`: the pairing of figures 04-11 has no width factor, and a
  `k2x2_w150` cell would join the plain 2x2 one in every contrast. Figure 26 (`design_figures.fig_controls`) draws them: (a) the width-matched pairs,
  (b) 2x2 -> 3x3 -> 5x5 with 11-5-3-3-3. Figure 24 now draws every seed of a replicated block pattern.
- Noise bands are computed from `core()`, so the seeds of the block patterns and of the controls do not enter any pool; the `large_stem` replicates
  join AlexNet + BN's, and ResNet-18 gets a regime of its own (`REGIME_LABEL.get` already tolerates it). Expect AlexNet + BN's band
  (+-0.6 pp FP32) to move a little, ResNet-18's to appear.
- `test_phase11_figures.py` expects 26 figures plus Phase 12's three on a fake tree; `test_quantization.py` runs the new cells through QAT -> INT8
  (`_in32`: 100 classes).

**Done 2026-10-21.** (1) A 1-epoch `--smoke` of one cell per new kind (`_w150`, `k5x5`, `_in32` AlexNet and VGG16, a fine-tune cell, an lr cell):
6 of 6 passed FP32 -> QAT -> INT8, nothing written to `outputs/`. (2) Committed and pushed (5771212 code/tests/docs, 512b834 the 18 yamls);
`git pull --ff-only` on nyx and on PCAD, where 26 committed run files (the `large_stem` k11-3 cells) sat untracked: `cmp` found 0 different and the
copies were deleted. CIFAR-100 was exported once, on nyx (`scripts/phase12/export_cifar100.py`), and its 60 001 files match the laptop's export by
md5 manifest; nyx -> PCAD by rsync (`_raw` left out), checksum dry run 0 differences (the laptop's ~100 kB/s link is never the path). (3) Queued: PCAD
`~/queue_phase11_full.txt` (24 lines before, `--slurm tupi_beagle`, VGG16 on `tupi_4090`) and nyx `~/queue_nyx.txt` (5 before). The 71 runs went to the
machine that has what they need: the fine-tunes of VGG16 / ResNet-18 / MobileNetV2 to PCAD (nyx's torch cache holds only AlexNet's weights), the VGG16
cells to nyx (a cell on PCAD's 4090s takes 6-13 h, on nyx's 4060 Ti 7.7-8.2 h, measured on the Phase 11 seeds).

*Throughput, measured the same day, and the rebalancing it forced.* PCAD feeds the queue by the jobs that finish: `queue_phase11_full.log` shows 6
submissions in 61 h (~2.4 a day), with 4 jobs running and 4 pending for a GPU of the shared `tupi`; `sacct` (10-12 .. 10-21): an AlexNet 64 px cell
takes ~5 h on a 4090 and ~16 h on beagle. 74 lines would have taken ~30 days there, against ~6 days for nyx's 26. 18 AlexNet lines (the 12 CIFAR-100
cells, the 6 lr cells -- from scratch, no weights needed) therefore moved from PCAD's tail to nyx, after wave 1 of #1, lr first (the first AlexNet
64 px cell on nyx, which times it). Final state: PCAD 56 lines (32 new), nyx 44 (39 new); each of the 71 cells is in exactly one queue. Wave 2 of #1
sits behind the seed-42 runs of the same patterns in nyx's sequential queue, so it starts after they land. *Stage 2, open:* when the first lr cell
ends on nyx, if an AlexNet 64 px cell takes <= 8 h there, `large_stem` seeds (8) and `kernel_controls` (10) move too, while still far from PCAD's head.
Runs that finish on nyx reach PCAD by one idempotent `rsync -a` of `outputs/pcad/phase_1[12]_*` per day (`ssh -A rafael@nyx`), then their tracked files
go to the laptop; no key nyx -> PCAD is installed. *Not yet exercised on a cluster:* the 6 smokes ran on the laptop, so the first new job of each machine is
the real test (the inline `PCAD_DATASET_ROOT` reaching a Slurm job through `--export ALL`, the cached pretrained weights). Both queues keep the old lines
in front: the first new cell starts in ~2 days on nyx (2 seed-42 VGG16 + 3 AlexNet in224 first) and in ~10 days on PCAD (24 old lines at ~2.4 a day).

## Progress 2026-10-23: 114 of 152 runs, `input224` closed, 18 of 19 families, two jobs that did not finish clean

**Status.** 114 of 152 done (93 at the 10-22 commit; `design_status.csv`). 21 new: PCAD 16 (11 `families`, `resnet_kernel_stem` k7-3 and
k3x3, the FC + Dropout VGG16 head seeds: 3x3 seed 43, 2x2 seeds 43 / 44), nyx 5 (the last 3 `input224` cells, `kblocks2-3-3-3-3` and `kblocks3-2-3-3-3`
seed 43). Their tracked files came to the laptop without `*.pth` / `*_best.pth.gz` / `*.log` / the FC VGG16 INT8 artifacts over 100 MB (PCAD's 16: 619 MB;
nyx's: 255 MB, then the 5th run).
**nyx -> PCAD, done the same day** (`ssh -A rafael@nyx`, `rsync -a` of `outputs/pcad/phase_1[12]_*`, `setsid nohup` on nyx): 189 files, 10.1 GB at ~110 MB/s --
the 4 runs above that had not reached PCAD (the 3 `input224` cells, `kblocks2-3-3-3-3` seed 43) plus 8 files each that 5 earlier nyx runs lacked there --, 0 deleted;
`rsync -c` dry run afterwards: 0 differences. The running cell was left out and sent alone when it finished (630 MB, `-c` dry run: 0). Laptop, PCAD and nyx
now agree: a size-only `rsync -n` of `phase_1[123]_*` from each machine to the laptop lists only the runs still training (PCAD: `resnet18_k7-3` pretrained,
VGG16 3x3 FC + Dropout seed 44, the `mobilenetv2_scratch` dir of the failed job; nyx: `kblocks2-3-3-3-3` seed 44). The 38 left: PCAD 30 (2 running --
`resnet18_k7-3` pretrained on beagle, VGG16 3x3 FC + Dropout seed 44 on tupi5 --, 7 submitted, 21 in the feeder's file), nyx 8 (`kblocks` seed 43 x 3 and
seed 44 x 5, 1 running).

**Audit of the 21.** `quant_protocol` 2026-10-07 in all 21; `git_dirty` false; 500 / 50 epochs used in every run; `int8_kernel_max_err_steps` <= 1;
|INT8 - QAT| <= 0.46 pp; `agreement_qat_int8` >= 0.96 in 20 (the 21st: below). Two commits: 04c9b9d (11) and 512b834 (10). `git diff a216556 04c9b9d`
over `ml/ models/ scripts/train.py` (read, `tests/` not rerun): `ml/data.py` gains the class-count assert (no-op at 200 classes),
`models/compensation.py:_ResBlock` and `models/alexnet_variants.py` gain `kernel_size` / `first_kernel` / `width` / `stem_*` / `residual` whose defaults
build the same layers in the same order (a k=3 `_conv_bn` is the old Conv(pad 1, no bias) + BN), plus new registrations. No change to the training of an
existing cell found.

**Two jobs that did not finish clean.**
- `mobilenetv2` (pretrained, job 832731, tupi6): FP32 56.43 -> QAT 61.02 -> INT8 60.56 (test). Its best FP32 epoch falls before 80% of the budget
  (`early_best`, like the pretrained AlexNet cells): QAT started from an un-annealed checkpoint, so the -4.13 pp is not quantization. **`agreement_qat_int8`
  = 0.8885 < `MIN_QAT_INT8_AGREEMENT` (0.90)**: the job exited 1 *after* writing its summary and logits, so the numbers exist. The 10-20 audit had every
  agreement >= 0.98; the other 20 new runs are >= 0.96, and the kernel error of all 21 is <= 1 step. INT8 evaluation is deterministic on qnnpack and the checkpoints are fixed,
  so a resubmission should trip the same guard: not resubmitted. Open: whether the guard should stop an early-best pretrained run.
- `mobilenetv2_scratch` (job 832753, tupi4): after "QAT training complete", `UserWarning: must run observer before calling calculate_qparams`, then
  `Segmentation fault`; no `results/`, FP32 and QAT checkpoints saved. Resubmitted 2026-10-23 as **832951** on `tupi_4090` (re-evaluation only: FP32 / QAT
  resume as no-ops). A second segfault would point at convert / INT8 evaluation for this net on tupi, not at chance.

**What the 21 say (seed 42 unless stated).**
- *Families, 11 new (18 of 19 done).* The 10 non-pretrained lose at most 0.23 pp FP32 -> INT8. FP32 / INT8: `tinymobilenetv2` 57.96 / 58.00 (969M MACs),
  `final_bottleneck_residual` 55.83 / 55.63, `fire_bypass` 55.19 / 55.27, `final_fire_residual` 54.96 / 54.85, `vgg_style` 54.53 / 54.49,
  `final_bottleneck_fire` 54.40 / 54.17, `dilated_gap` 51.86 / 51.93, `dilated_fc` 47.45 / 47.57; the depthwise nets are the weakest:
  `tinyhybridnet` 48.36 / 48.45, `final_depthwise_fire` 45.76 / 45.56.
- *ResNet-18 stem.* k7-3 43.63 / 43.68 against k3x3 42.68 / 43.26: 3x3 -0.95 pp FP32, -0.42 INT8 (`factor_effects`, "Kernel 7-3 (ResNet) -> 3x3", n = 1). The
  ResNet-18 noise band is still empty (`noise_bands` -> NaN): it needs the seed 43 / 44 pairs (4 runs pending), so this pair is not evidence yet.
- *Input 224 closed (5 of 5).* FC + Dropout, no BN, map 6x6, against 11-5-3-3-3 (49.54 FP32 / 49.72 INT8): 3x3 46.74 (-2.80 / -3.02), 2x2 43.86
  (-5.68 / -5.60), alt 3-2 45.73 (-3.81 / -3.98). The same contrasts at 64 px in the original layout (map 1x1) were -3.95 / -7.65 / -3.86 FP32: with the
  map back at 6x6 the 2x2 deficit shrinks 1.97 pp, the 3x3 one 1.15, alt 3-2 0.05. One seed, no-BN FP32 band +-0.80 pp per run: only the 2x2 change is clearly
  outside it. Every net gains +14 to +17 pp from the larger input (figure 23; the pretrained twin +16.6).
- *VGG16 floors.* GAP + BN, 3 seeds: 3x3 59.35 / 59.37 / 59.09, 2x2 56.84 / 56.86 / 56.83 (3x3 - 2x2 = +2.43 pp on the means, ~9x the 3x3 seed range).
  FC + Dropout, seed 43: 3x3 58.93, 2x2 58.78; 2x2 seeds 42 / 43 / 44 59.45 / 58.78 / 59.29; the 3x3 seed 44 is still training. Bands now:
  VGG16 + BN +-0.62 FP32 / +-0.52 INT8; AlexNet + BN +-0.60 / +-0.69; AlexNet no-BN +-0.80 / +-4.40 (unchanged).
- *VGG16 kernel blocks (seed 43 replicates, FP32 / INT8).* `kblocks2-3-3-3-3`: seed 43 59.37 / 59.57, seed 42 59.57 / 59.19 (best epochs 469 / 482);
  `kblocks3-2-3-3-3`: seed 43 59.19 / 59.39 (agreement QAT / INT8 0.986), seed 42 59.43 / 59.70 (best epochs 476 / 478). The two replicates land 0.20 and 0.24 pp
  below their seed 42 run in FP32, inside the VGG16 + BN band.
- `early_best` marks 22 of 114 runs; of the 21 new, only `mobilenetv2`.

**Regenerated.** `analyze_geometry`, `design_figures`, `factor_effects`, `plot_kernel_comparison`: figures 03, 04, 11, 13, 16, 17, 20, 23, 24, 25 and the
`results/phase_11_geometry_analysis/` tables changed. 18 / 19 (curves, read from each run's gitignored `logs/*.log`, PCAD only) came out unchanged, so
the new runs are not in them; 22 (needs the FP32 checkpoints) was not run. `26_kernel_controls.png` is drawn for the first time (references only, the
control cells say "pendente"). `outputs/pcad/aggregates/` got the comparison CSVs of these experiments: PCAD's for its runs, nyx's for its own
(`input224`, `vgg_kernel_blocks`, `vgg_kernel_blocks_seed43`). Two experiments are split between the machines, `vgg_kernel_head_seed43` / `_seed44` (FC + Dropout rows
on PCAD, GAP rows on nyx): here the two are merged by appending nyx's rows (same header, no repeated model); PCAD's and nyx's own copies keep only theirs.
No figure reads these CSVs.

## Figures simpler, 27 / 28 / 29 (2026-10-24)

User request: the figures easy to read, without hard-to-decode detail; 11 too big; split if needed; plan for the 38 runs still
out (114 / 152); "don't forget the ResNet training curve". No number changed (the tables are byte-identical); 01-03, 12, 18, 19,
21, 24 came out byte-identical; 22 not run (needs the FP32 checkpoints). What changed, one place each:
- *11* (`factor_effects.fig_matched_pairs`): only the contrasts with >= `MIN_PAIRS` = 3 pairs -- a median and CI over 1-2 pairs are
  the pairs themselves. 17 rows -> 10 (4 kernel, 6 other factors, a thin line between), and no longer growing: the ResNet block
  would have taken it to 23 rows of 1 pair. The dropped contrasts have bar figures: stacked in 10, large stem in 27, ResNet in 28;
  `factorial_pair_summary.csv` keeps every contrast.
- *04-10, 23* (`fig_factor`), the user's choice among three forms: FP32 bars only (A blue, B red), B - A in FP32 and INT8 under
  each group, `*` on the INT8 delta where a side's best epoch came early (the note in the legend). Four bars a group made 04 four
  rows tall (now 3); INT8 tracks FP32 except the starred pairs, and its levels are in 01-03 / 14. The title states only the
  layout definitions its labels use (`analyze_geometry.LAYOUTS` is now a dict), and "seed 42 (média das seeds onde replicada)":
  the VGG pairs were already seed means. `wrap_dots` breaks a term longer than the width (10's labels overlapped).
- *16, 20* (`kernel_groups` / `run_point` / `run_handles`): x = 7 fixed kernel groups (`KGROUPS`: original 11-5-3-3-3 / 7-3,
  3x3, 2x2, alternating, conv1 / stem large + small body, deeper (stacked / deep stem), other families), every family pooled,
  marker = family as in 13 / 17 / 25, colour = the group. Before: 14 (family, kernel) groups with overlapping ticks, 19 once
  the ResNet block lands; head-as-marker and BN-as-fill dropped; legend 14 entries -> 4-6. 16's Spearman sentence (a null result,
  rho = +0.01, n = 60) is printed, not drawn.
- *13 / 17 / 25*: `legend_kernels` names the kernels that share a colour in one entry ("11-5-3-3-3 / 7×7 + 3×3 (original)" was
  two identical orange entries). `KCOLOR["k7-2"]` -> the dark purple of the 2x2-body large stems, as its own comment's rule says
  (it was conv1 11x11 + 3x3's purple).
- *14*: title 4 lines -> 3. *26*: panel (a) dots like (b), one shared zoomed y (bars from 0 hid the ~1 pp it asks about);
  the "pendente" ticks no longer fall outside the axes.
- *New 27* (`plot_kernel_comparison`, large stem: 11-5-3-3-3 | conv1 11x11 + 3x3 | 3x3 | conv1 11x11 + 2x2 | 2x2, GAP and FC +
  Dropout, BN) and *28* (ResNet-18, the 7 stem / block kernels), both through `fig_kernel`; a kernel the design plans for a
  panel (`factor_effects.design_cells`, 64 px) without a seed-42 run is a "pendente" tick, so 28 shows its whole block now
  (2 of 7 trained) and fills in as runs land; the seed dots of 27 come with `large_stem_seed43/44`.
- *New 29* (`fig_resnet_curves`, through `fig_curves`, now panel-generic; 18 unchanged): the ResNet-18 FP32 curves, kernels
  without a final result named in the title. Logs fetched from PCAD for it (rsync of `phase_11_resnet_kernel_stem*/*/logs`).
  First read: train reaches ~100% by epoch 400 while validation peaks ~43% near epoch 40, dips to ~40% and recovers to ~44% as the
  cosine anneals -- the ResNet-18 at 64 px memorizes the training set (AlexNet GAP + BN ends ~80% train / ~53% val in 18): a
  first lead, not yet a cause, for its 43.6% test top-1.
  PCAD also had logs of k2x2 / k7-2 (QAT logs present) and the deep stems / alternating (halfway); their summaries are not on the
  laptop yet, so they are not drawn.
`tests/test_phase11_figures.py` expects 29 figures; passes.

## Progress 2026-10-24: 119 of 152 runs

**Synced.** Five runs finished since 10-23. From PCAD: ResNet-18 k2x2, k7-2 and k7-3 pretrained, and VGG16 3x3 FC + Dropout seed 44.
From nyx: the VGG kernel blocks 2-3-3-3-3 seed 44, first copied nyx -> PCAD (21 files, 606 MB on both sides). The laptop got
their tracked files plus logs, without `*.pth` / `*_best.pth.gz`. Every one is on the current quant protocol, clean code
(04c9b9d on PCAD, 512b834 on nyx), agreement_qat_int8 0.948-0.986.
`outputs/pcad/aggregates/`: the new rows were appended, and nyx's `vgg_kernel_blocks_seed44` file copied. PCAD writes the same
values with other float text than the laptop's committed lines, so those lines were kept as they were (checked value by value).

**What they say** (test top-1, FP32 / INT8):
- *ResNet-18 kernels* (seed 42 only; its own floor waits for `resnet_kernel_stem_seed43/44`):

  | net | FP32 | INT8 |
  |---|---|---|
  | 7-3 | 43.6 | 43.7 |
  | 3x3 | 42.7 | 43.3 |
  | 2x2 | 42.0 | 41.7 |
  | stem 7x7 + 2x2 blocks | 44.7 | 44.6 |

  2x2 blocks behind the 7x7 stem lose nothing (+1.0 vs 7-3). The all-2x2 net's -2.6 vs 7-2 is the stem's, the same shape as
  AlexNet's large stem (figure 27). One seed: AlexNet + BN's ±0.6 pp is only a guide.
- *Pretrained ResNet-18*: 49.7 / 55.8, best FP32 epoch 29 of 500, so it is flagged early best. Its INT8 +6.2 is QAT's extra
  training, as for the pretrained 224 px AlexNet.
- *VGG16 3x3 FC + Dropout* seed 44: 58.3 (seeds 42 / 43: 59.2 / 58.9). VGG16's FP32 floor goes 0.6 -> 0.83 pp.
- *VGG kernel blocks 2-3-3-3-3*, now 3 seeds: 59.6 / 59.4 / 59.7 FP32, inside the band of the all-3x3 net.

**Regenerated** with `analyze_geometry`, `plot_kernel_comparison`, `factor_effects` and `design_figures`; 22 was not run (needs
the FP32 checkpoints). Figure 11 stays at 10 rows (3x3 -> 2x2 now 13 pairs, pretraining 4). Figure 28 has 4 of its 7 ResNet
kernels, figure 29 has 4 curves.
Left: 33 runs, among them ResNet alternating / deep stems (2 running on PCAD), mobilenetv2_scratch, the large-stem and
kernel-control seeds, and 7 VGG kernel-block seeds.

**Machines after the push (a69af25).** PCAD's `~/dnn_study` pulled 174f2b9 -> a69af25, which also brings the 10-24 commits
e96862e / af7f99d / c4dd50e. Only `scripts/phase11/` changed among ml / models / configs / scripts, so the queued jobs run the
same training code.

The pull would have stopped on two kinds of file:
- 337 committed files present untracked: the run dirs of both 10-24 syncs and 3 aggregate CSVs.
- 1 tracked file modified by the jobs that the pull also changes: `phase_11_families_comparison.csv`. It was copied aside and
  `git checkout --`.

All 338 went to `~/dnn_study_prepull_untracked_20261024/`. After the pull, 335 `cmp` equal; `phase_11_families_comparison.csv`
is among them. The 3 that differ are the aggregate CSVs the laptop merges from PCAD + nyx rows: `resnet_kernel_stem` and
`vgg_kernel_head_seed43` / `_seed44`. Every PCAD row is still there, the values equal, one float written with one more digit.
The copies (838 MB) were deleted. PCAD's code dirs are clean; the only modified tracked files left are the intentional ones
(other aggregates, the 74 `archive_adamw_recipe/` files). nyx's sparse clone stays at 512b834: it has the training code, and
only the analysis changed.

## Progress 2026-10-25: 125 of 152 runs

Six Phase 11 runs landed (test top-1, FP32 / INT8):
- PCAD: `large_stem_seed43` 11x11 + 3x3 GAP + BN 54.33 / 54.08 and FC + Dropout 52.38 / 52.17; ResNet-18 alternating 3-2
  43.68 / 43.82 and 3x3 deep stem 45.97 / 46.11.
- nyx: `vgg_kernel_blocks_seed43` 3-3-2-3-3 59.24 / 59.29 and `_seed44` 3-2-3-3-3 59.41 / 59.55.

Phase 12 (same commit, nyx), seed 42 only: lr x0.5 and x2 for the three AlexNet kernels (51.6-52.3 and 53.2-54.2 in FP32,
3x3 > 11-5-3-3-3 > 2x2 at both, as at 0.01), the 7 CIFAR-100 nets (AlexNet 62.3-63.6, VGG16 70.3-71.0, INT8 within 0.4 pp)
and the first fine-tune (AlexNet in224 pretrained, lr 1e-3: 62.23 / 63.13). `scripts.phase12.robustness` drew its figures
01-03 for the first time; the seeds and the other 11 fine-tunes are queued.

**Where the rest runs.** nyx's queue ends ~23:00 Sunday (CIFAR-100 trains fast there: an AlexNet 500 + 50 epochs in ~32 min, a
VGG16 in ~65-77 min), so five kernel-control cells moved from PCAD's queue to nyx's tail: `phase_11_kernel_controls` w150 /
w67, `_seed43` w150 / w67, `_seed44` w150. Each line was removed from PCAD's queue first (one cell, one machine) and carries a
latest-start guard of Mon 05:45, so none runs into the 07:45 stop; a line past it lands in `.failed` and goes back to PCAD.
nyx's clone (512b834) builds both nets exactly as main does (parameters, state_dict shapes and module repr compared). The
k5x5 cells and `_seed44` w67 stay on PCAD (42 lines left).

**Sync and pull.** The 11 runs that existed only on nyx were rsynced to PCAD whole (checksums equal); the laptop took the
tracked files of 20 runs from PCAD (checksums equal) and appended their rows to 8 aggregate CSVs (rows of a model present on
both sides numerically equal). PCAD's `~/dnn_study` pulled a69af25 -> 6362d41 (no code change): 261 committed files present
untracked, all identical, plus `phase_11_resnet_kernel_stem_comparison.csv` (modified by the jobs, same 7 rows as the commit)
went aside, the pull ran, all 261 `cmp` equal, the copies were deleted.

## Progress 2026-10-26: 133 of 152 runs

**Synced to Hestia** (a desktop without a GPU; the laptop was not touched): the tracked files and logs of 23 runs, without
`*.pth` / `*_best.pth.gz` -- nyx 18, PCAD 5 -- `rsync -c` dry run 0 differences against both sources. Audit: quant_protocol
2026-10-07, git_dirty false, full budgets, int8_kernel_max_err_steps 1, agreement_qat_int8 0.988-0.995. Aggregates: 6 new CSVs,
2 rows appended to `large_stem_seed43` (the rows on both sides equal). Hestia also took the 176 per-run logs it lacked (figures
18 / 19 / 29, convergence.csv); one of them, `vgg_kernel_blocks` 3-2-3-3-3 seed 42, exists only on nyx.

New numbers (test top-1, FP32 / INT8):
- *Large stem seeds.* 11x11 + 2x2 GAP + BN 56.10 / 56.03 (seed 43), 56.06 / 56.46 (seed 44); FC + Dropout seed 43 50.06 / 49.85;
  11x11 + 3x3 seed 44 GAP 53.54 / 53.70, FC + Dropout 52.30 / 52.35.
- *Kernel controls.* 2x2 at 1.5x channels (167M MACs, 3x3's) 53.97 / 54.02 (seed 42), 53.71 / 53.80 (seed 43), against 3x3's
  53.81 (3 seeds); 3x3 at 0.67x (75M, 2x2's) 52.44 / 52.53, against 2x2's 52.58. At equal MACs the kernel gap is gone.
- *CIFAR-100, 3 seeds* (FP32 means): AlexNet alternating 63.42, 3x3 63.34, 11-5-3-3-3 63.00, 2x2 62.09; VGG16 3x3 71.08,
  alternating 70.99, 2x2 70.31.
- *Fine-tune* AlexNet in224 pretrained, lr 1e-4: 60.50 / 60.58 (lr 1e-3: 62.23 / 63.13).

**The two nyx lines past their guard.** `kernel_controls_seed43` w67 and `_seed44` w150 met the Mon 05:45 latest-start guard
(06:58 / 07:01) and went to `~/queue_nyx.txt.failed`; neither had started anywhere (not in PCAD's queue, `.done`, `.failed` or
outputs). Both were prepended to `~/queue_phase11_full.txt` (39 lines, backup `.bak_20261026`) after a `--dry-run`, while the
Slurm queue was full (8 / 8): the feeder could not pop in between.

**Open.** PCAD has only the tracked files of `vgg_kernel_blocks/vgg16_kblocks3-2-3-3-3` seed 42 and none of the 18 nyx runs
above: nyx keeps their only weights and logs until the next nyx -> PCAD rsync. `~/queue_nyx.log` on nyx is 2.3 GB.

## Figures as one story (2026-10-26)

User request: review every figure, are they easy to read, do they tell one story, is there a further Phase 12 figure worth
having; nothing changed drastically without asking. 32 figures reviewed; the plan was approved with the user's three choices
(21 per regime, Phase 12's 03 in figure 26's form, three new figures). No number changed: every CSV under results/ came out
byte-identical.

**Reading order** -- the numbers stay; this is the order the story is told in:
1. The starting point is broken and geometry outweighs the kernel: 01 (AlexNet unadapted, 1x1 map, 35.5%), 05, 06, 23, 15.
2. With healthy training (GAP + BN) the kernel weighs little: 02, 14, 03, 28; 11 sets the kernel deltas against the other
   factors; 21 per regime.
3. 2x2 loses by capacity (MACs), not by its kernel: 26; in VGG16 a single 2x2 block costs <= 0.8 pp: 24.
4. A small-kernel body gets it back: large conv1 + 2x2 body (27, 28), stacking (10); the effective receptive field in 22.
5. INT8 costs ~0 for every kernel; the large "gains" are QAT training from an un-annealed checkpoint: 16, 12, 19, 20.
6. Cost and hardware: 13, 25, 17, and 30 (the share of MACs a Winograd engine runs).
7. It holds: Phase 12's 01 (lr), 03 and 05 (CIFAR-100), 02 (fine-tuning), and 04 -- the whole story in one figure.
Appendix: 18, 19, 29 (convergence); 04, 07-09 are the per-factor bars behind 11.

**What changed.**
- *21*: pooled, the 7 no-BN configurations outvoted the 2 with BN, and 11-5-3-3-3 "won overall" (mean rank 1.29) where it only
  wins without BN; with BN, 11-5-3-3-3, 3x3 and alternating tie at 2.00 and 2x2 is last. Now the two regimes apart: without BN
  the CD diagram and its table, with BN the table only (2 configurations, under `MIN_FRIEDMAN` = 3); seed 42 in both, as before.
- *13 / 25*: the INT8 front leaves out the early-best runs -- it ran through the pretrained MobileNetV2 (60.6% INT8 = QAT's extra
  training). It now passes the large conv1 + 2x2 body and the stacked 2x2.
- *30, new*: top-1 INT8 against the % of effective MACs in stride-1, dilation-1, groups-1 2x2 / 3x3 convs (`*_layer_stats.json`):
  MobileNetV2 0% (depthwise + 1x1), the original-kernel AlexNets 33-57%, large conv1 + 2x2 body 75%, the 64px small-kernel
  AlexNets ~98%, VGG16 98-100%. The front is all VGG16 at >= 98%: the most accurate nets are almost entirely Winograd-eligible.
  Layer geometry only; Winograd-FPGA's `eligibility_wino.audit_net` also tiles the map.
- *Phase 12 04, new*: a forest plot of 3x3 -> 2x2 and original -> 3x3 (B - A, paired by seed) per scenario, plus 3x3 -> 2x2 at
  equal MACs. 3x3 -> 2x2 costs 0.7-2.4 pp in every scenario (AlexNet at 3 lrs, VGG16, ResNet-18, CIFAR-100) and ~0 at equal MACs
  (+0.09 over 2 seeds, -0.05 over 1).
- *Phase 12 05, new*: Tiny ImageNet against CIFAR-100, seed means +- SD, one panel per family: Kendall's tau = +1.00 for AlexNet
  (4 nets) and VGG16 (3).
- *Phase 12 03*: a dot per seed and a tick at the FP32 mean, zoomed y (figure 26's form, `design_figures.seed_dots`); bars from 0
  hid the ~1 pp, and seed 42's VGG16 3x3 (70.4) sat level with 2x2 while the 3-seed means are 71.1 and 70.3.
- *Text and layout*: 26's subtitle said "seed 42" (each dot is a seed); 03 / 28 say bars = seed 42, dots = each seed; Phase 12's
  01 / 03 titles no longer touch the panel titles, 01's legend moved below; 08 says its pretraining ran the one recipe (lr 0.01)
  and points to Phase 12's 02; `reference_lines` rescales y after drawing (05 / 06's 224 px line sat on the frame: axhline only
  rescales when the line falls outside the limits).
- *17*: INT8 on the CPU at batch 1 is slower than FP32 at batch 1 (AlexNet 3x3 15 ms vs 1.2 ms, ResNet-18 ~105 ms vs 2.4 ms),
  while the same INT8 nets take 0.2-0.3 ms per image batched. Said on the panel; the cause is not investigated (needs a
  benchmark on a tupi3-6 node).
- *22*: conv1 11x11 + 2x2 showed "pendente" although it had trained -- drawn now (half the influence in 18.5% of the image); the
  4 FP32 checkpoints were fetched from PCAD and deleted afterwards (md5 equal to PCAD's).

`tests/test_phase11_figures.py` expects 30 Phase 11 and 5 Phase 12 figures (its fake `layer_stats` now carry the real geometry
fields); passes.

## Progress 2026-10-27: 137 of 152 runs

**Synced to Hestia** from PCAD: the tracked files and logs of 4 runs, without `*.pth` / `*_best.pth.gz`, `rsync -c` dry run
0 differences. Audit: quant_protocol 2026-10-07, 7a9afd7 clean, full budgets (500 + 50), int8_kernel_max_err_steps 1,
agreement_qat_int8 0.94-0.99. Aggregates: 3 rows appended (`families`, `large_stem_seed44`, `resnet_kernel_stem`), new
`resnet_kernel_stem_seed43`; the rows on both sides numerically equal. nyx's 55 runs: all on PCAD (size + checksum dry run)
and on Hestia (598 tracked files, md5 equal); its queue is empty.

New numbers (test top-1, FP32 / INT8):
- `mobilenetv2_scratch` 47.83 / 47.88 (the pretrained twin's from-scratch partner).
- 11x11 + 2x2 FC + Dropout seed 44 49.76 / 49.90 (seeds 42 / 43: 49.82 / 49.98, 50.06 / 49.85).
- ResNet-18 2x2 deep stem 45.92 / 45.69 (3x3 deep stem 46.0, 7x7 + 3x3 43.6).
- ResNet-18 3x3 seed 43 42.51 / 48.82: early best -- the FP32 checkpoint is a lone validation peak at epoch 37 (43.54%; never
  above 42.83 afterwards), QAT from it gains +6.3 pp (seed 42: best epoch 431, 42.68 / 43.26). Kept as is and marked.

**Figure fix.** `plot_kernel_comparison` drew every seed's INT8 as a dot but marked only the seed-42 bar, so an early-best
seed-43 / 44 dot looked like a plain INT8 -- against "the INT8 of these runs is marked wherever it is drawn" (above). Its seed
dots now get the grey ring (`early_ring`, as `design_figures.seed_dots`), with a legend entry when a figure has one: 02 (the
6 no-BN FC + Dropout seed runs) and 28 (ResNet 3x3 seed 43); 01 / 03 / 27 come out byte-identical.

**Queue.** The 209 runs the `phase_1[123]_*` yamls plan, against PCAD: 166 done; every one of the other 43 is queued once --
Slurm 2 running + 6 pending (incl. nyx's two lines past their guard), `~/queue_phase11_full.txt` 35 (Phase 11 seeds 7, Phase 12
fine-tunes 10, Phase 13 18); none duplicated, done or unplanned. PCAD's 7a9afd7 differs from main in one yaml comment only.

**Later the same day: 138 of 152.** ResNet-18 2x2 seed 43 (job 833124, beagle, 7a9afd7 clean, quant_protocol 2026-10-07,
500 + 50 epochs, int8_kernel_max_err_steps 1, agreement_qat_int8 0.98) synced from PCAD the same way (md5 equal), its row
appended to `resnet_kernel_stem_seed43`. Test top-1 41.81 / 47.35: early best again, FP32 checkpoint at epoch 66 -- here a
plateau, not a lone peak (41.97% val; 41.87 at most afterwards), and QAT from it gains +5.5 pp, as the 3x3 seed 43 did. Marked
(ring in 28). In FP32 the ResNet 3x3 -> 2x2 contrast now has two seeds and they agree: -0.66 pp (42), -0.70 pp (43).
The figure scripts read the gitignored logs: 124 of them (phase_1[12]_* runs synced without logs) were fetched from PCAD
(6.5 MB, kept) before regenerating -- without them `convergence.csv` loses 48 rows and 29 its curves. Left: 7 Phase 11 runs
in Slurm (ResNet seed 44 x2, kernel controls x5), 7 in `~/queue_phase11_full.txt`, then Phase 12 fine-tunes 10, Phase 13 18.

## Progress 2026-10-28: 143 of 152 runs

**PCAD pulled** from 2e3a039 to 01fe1e1: the 13 files of ResNet-18 2x2 seed 43 sat there untracked (moved aside, `cmp` equal
after the pull); `resnet_kernel_stem_seed43_comparison.csv` differed in float text only. **5 runs synced to the laptop** from
PCAD, without `*.pth` / `*_best.pth.gz`, logs included. Audit: quant_protocol 2026-10-07, git_dirty false (2e3a039; ResNet 3x3
seed 44 on 7a9afd7), 500 + 50 epochs, int8_kernel_max_err_steps 1, agreement_qat_int8 0.96-0.99. Aggregates: PCAD's
`kernel_controls` / `_seed43` CSVs hold every laptop row plus the new ones (float text only differs), taken as they are; new
`kernel_controls_seed44`, `resnet_kernel_stem_seed44`.

New numbers (test top-1, FP32 / INT8):
- *5x5 everywhere* (GAP + BN, 464M MACs): 49.16 / 49.30 (seed 42), 49.24 / 49.01 (seed 43), against 3x3's 53.81 (3 seeds,
  167M): -4.6 pp for 2.8x the MACs. Capacity is not MACs spent on kernel size -- widening the 2x2 net to 3x3's MACs ties, a
  larger kernel with the same layout loses (figure 26 (b)). Its FC + Dropout cell and seed 44 still run.
- *2x2 at 1.5x channels*, seed 44: 53.81 / 53.49; 3 seeds 53.83 +- 0.13 against 3x3's 53.81 +- 0.27.
- *ResNet-18 seed 44*: 3x3 43.43 / 43.48; 2x2 41.75 / 47.46, early best (FP32 epoch 77), ringed in 28 like both seed-43 runs.
  3x3 -> 2x2 in FP32 over three seeds: -0.66 / -0.70 / -1.68 pp (mean -1.01); ResNet's FP32 band is now +-1.0 pp.
- INT8 - FP32 over the 117 runs without the early-best flag: median +0.04, range -0.38 to +0.58 pp; 26 of 143 early best.

**Figure fix.** `plot_kernel_comparison` put a bar's INT8 value above the highest seed dot; with an early-best ring 5 pp up
(28: ResNet 3x3 / 2x2, 02) the value sat on the ring and read as the ring's. It now sits above the bar and the dots that are
not early best; 02 and 28 changed, 01 / 03 / 27 byte-identical.

**Left: 9 Phase 11 runs**, all on PCAD -- kernel controls (3x3 at 0.67x seeds 43 / 44, 5x5 FC + Dropout seed 42, 5x5 GAP seed
44) and 5 VGG kernel-block seeds -- then Phase 12's 10 fine-tunes and Phase 13's 18. nyx idle: its `wino_f43v3_hw` /
`wino_f63c_hw` VGG16 lines finished on 2026-10-27.

## Progress 2026-10-28 (later): 146 of 152 runs

**3 runs synced to the laptop** from PCAD, without `*.pth` / `*_best.pth.gz`, logs included. Audit: quant_protocol
2026-10-07, git_dirty false (2e3a039), 500 + 50 epochs, int8_kernel_max_err_steps 1, agreement_qat_int8 0.990-0.993, none
early best. Their 3 rows appended to the `kernel_controls` / `_seed43` / `_seed44` aggregate CSVs (same header as PCAD's).

New numbers (test top-1, FP32 / INT8):
- *3x3 at 0.67x channels* (75M MACs, 2x2's), seeds 43 / 44: 52.90 / 53.07, 52.42 / 52.17; 3 seeds 52.59 +- 0.27 against
  2x2's 52.58 +- 0.16. At equal MACs the kernel gap is gone in both directions, 3 seeds each (figure 12-04: +0.02 / -0.01 pp).
- *5x5 everywhere, FC + Dropout + BN* (519M MACs), seed 42: 52.14 / 51.91, train 98.1 %. With GAP the 5x5 loses 4.6 pp to
  3x3; with FC it beats 3x3 FC (50.75) and ties 11-5-3-3-3 FC (52.23) -- the head rule (with FC the large kernel wins) holds
  for 5x5 too.

**Figure 26.** Black lines join FP32 means in both panels: (a) each equal-MACs pair (flat = same accuracy), (b) the 2x2 ->
3x3 -> 5x5 series (was grey); one legend entry. Regenerated: 25, 26, 30, Phase 12's 04; 18 / 19 / 29 byte-identical; 22 not
rerun (needs checkpoints).

**Number audit (deck + Narrativa).** Corrected against the CSVs: QAT -> INT8 conversion moves at most 0.20 pp over the
non-early-best runs (0.46 worst, `mobilenetv2` pretrained, early best) -- not 0.32; of the 27 runs with INT8 - FP32 > +0.6,
26 are early best (the non-early max is +0.76, `lr_half` 3x3); INT8 - FP32 median +0.04 over 148 non-early runs of Phases 11 +
12; VGG16 Winograd-eligible share 95-100 % (2x2 FC heads 95 %), not 98-100; AlexNet small-kernel GAP 98-99 %, FC 57-89 %.

**Why the 64px layout has no third pool** (user question): inherited from Phase 2-4's AlexNet3x3FC (stride 2, two 2x2
pools, 8x8 map; a third 2x2 pool would give 4x4), never optimized. Its only test is the pooling contrast at stride 2 (figure
06, FC + Dropout, no BN): three 3x3 pools (3x3 map) beat the two 2x2 by 0.5-2.0 pp FP32 with 24-34 % fewer MACs. Untested with
GAP + BN; stated as a caveat in the deck and the Narrativa.

**Left: 6 Phase 11 runs** on PCAD -- 5x5 GAP seed 44 and 5 VGG kernel-block seeds -- then Phase 12's 10 fine-tunes and Phase
13's 18 (34 of 209).

## Progress 2026-10-30: 152 of 152 runs, Phase 11 complete; Phase 12 at 38 of 39

**15 runs synced to the laptop** from PCAD, without `*.pth` / `*_best.pth.gz`, logs included; `rsync -n` afterwards: 0
differences. Phase 11: the last 6 (5x5 GAP seed 44, VGG kernel blocks 3-3-3-2-3 / 3-3-3-3-2 seed 43 and 3-3-2-3-3 / 3-3-3-2-3 /
3-3-3-3-2 seed 44). Phase 12: 9 of the 10 fine-tunes (VGG16 at lr 1e-4, job 834496, still pending). Audit: quant_protocol
2026-10-07, git_dirty false (01fe1e1), every budget used (500 + 50, fine-tunes 100 + 10), int8_kernel_max_err_steps 1;
agreement_qat_int8 0.970-0.992 except both MobileNetV2 fine-tunes (below). Rows appended to the `kernel_controls_seed44` /
`vgg_kernel_blocks_seed43` / `_seed44` aggregate CSVs (PCAD's text for the rows already here differs only in float digits,
<= 1e-13 relative, kept as committed); `phase_12_finetune_pretrained_lr1e3` / `_lr1e4` CSVs copied as they are. The VGG16 lr
1e-3 fine-tune's `qat_*.pth.gz` is 104.5 MB, over GitHub's limit: `.gitignore` gains
`outputs/*/phase_12_finetune_pretrained*/vgg16_*_fc*/checkpoints/qat_*.pth.gz`, like the Phase 11 VGG16 FC cells.

New numbers (test top-1, FP32 / INT8):
- *5x5 everywhere, GAP + BN*, seed 44: 49.36 / 49.37; 3 seeds 49.25 (49.16-49.36), 4.6 pp under 3x3's 53.81. Figure 26 (b) now
  has 3 seeds at every kernel.
- *VGG16 kernel blocks* (one 2x2 block, 3 seeds per pattern, GAP + BN; 3x3 everywhere 59.27): block 1 59.54, block 2 59.34, block 3
  59.05, block 5 59.18, block 4 (3-3-3-2-3) 58.56 -- the only one below its 3x3 twin at every seed (-0.82 / -0.85 / -0.47). None
  early best. Figure 24.
- *Fine-tunes* (Phase 12 figure 02), lr 1e-3 / lr 1e-4, against the one recipe's lr 0.01 and the scratch twin: AlexNet 64px
  layout 56.33 / 53.26 (51.89, 44.00), original layout 40.94 / 35.57 (36.82, 35.47), ResNet-18 57.42 / 51.34 (49.66, 43.63),
  MobileNetV2 62.68 / 52.47 (56.43, 47.83), VGG16 67.27 / pending (61.38, 59.22). lr 1e-3 wins everywhere, also on validation
  (the star). 4 of the 5 lr 1e-3 runs are early best (best FP32 epoch 39-73 of 100), the original-layout AlexNet is not (84); no lr
  1e-4 run is.

**MobileNetV2 pretrained trips the agreement guard in every run.** Both fine-tunes exit 1 after writing summary and logits:
agreement_qat_int8 0.8992 (lr 1e-3, QAT 61.43 -> INT8 61.52) and 0.8594 (lr 1e-4, 51.32 -> 50.98), after 0.8885 under the one
recipe (2026-10-23); the scratch twin has 0.9396. The lr 1e-4 run's best FP32 epoch is 98 of 100, so the early-best explanation
suggested for the first one does not hold: the low agreement comes with the pretrained MobileNetV2 weights, not with an
un-annealed start. Its |INT8 - QAT| (0.34 pp) is the largest of the 159 non-early-best runs of Phases 11 + 12 (next 0.20). Fine-tuned,
it is also the only net that loses in INT8: FP32 -> INT8 -1.16 pp (lr 1e-3, 62.68 -> 61.52, early best) and -1.49 (lr 1e-4, 52.47 ->
50.98), nearly all in the 10-epoch QAT (-1.25 / -1.15). The other 158 non-early-best runs of Phases 11 + 12 stay within -0.38 / +0.76 pp
(median over all 159: +0.03); of the 31 early-best runs, 30 gain 0 to +6.69 pp. Not
resubmitted (deterministic).

**Where the fine-tuned MobileNetV2 loses it (logs only, no new run).** The QAT validation is already ~1 pp under the FP32 best
at QAT epoch 1 -- 62.76 -> 61.82 (lr 1e-3), 53.25 -> 51.54 (lr 1e-4) -- and stays flat over the 10 epochs (61.1-62.2, 51.4-51.9):
the error is there as soon as fake-quant is on, and QAT at 1/100 of the fine-tuning lr (1e-5 / 1e-6) is too weak to train it
away. The other nets' QAT under the same schedule does not need to. User, 2026-10-30: record it, change nothing in the recipe;
the guard stays as it is (it exits only after the summary and logits are written, so nothing is lost).

**Figures.** `analyze_geometry`, `plot_kernel_comparison`, `factor_effects`, `design_figures` and Phase 12's `robustness` rerun:
24, 26 and Phase 12's 02 changed, the rest byte-identical; 22 not rerun (needs checkpoints). `design_status.csv`: 152 of 152.

**Left:** Phase 12's VGG16 fine-tune at lr 1e-4 and Phase 13's 18 (the first running on beagle since 2026-10-30 ~13:00, 6
pending, 11 in the feeder file).

## Progress 2026-10-31: Phase 12 complete (39 of 39)

**2 runs synced to the laptop** from PCAD, md5 identical (25 files), without `*.pth` / `*_best.pth.gz` / tensorboard: Phase 12's
last, VGG16 fine-tuned at lr 1e-4 (job 834496, tupi1, logs included; its 109.6 MB `qat_*.pth.gz` stays on PCAD, gitignored), and
Phase 13's first (PHASE13_LOG "Status 2026-10-31"). Audit: quant_protocol 2026-10-07, git_dirty false, every budget used (100 + 10),
int8_kernel_max_err_steps 1, agreement_qat_int8 0.983, best FP32 epoch 91 of 100 (not early best). Its row appended to
`phase_12_finetune_pretrained_lr1e4_comparison.csv` (the 4 committed rows kept; PCAD's text differs in float digits only).

*VGG16 fine-tuned at lr 1e-4*: 62.87 / 62.89 (FP32 / INT8, test top-1), against 67.27 at lr 1e-3, 61.38 at the one recipe's lr 0.01
and 59.22 from scratch. lr 1e-3 wins for all 5 nets at 64 px, on test and on validation (the star in Phase 12 figure 02); none of the
lr 1e-4 runs is early best. The other fine-tunes: "Progress 2026-10-30".

**Updated.** Phase 12's `robustness` rerun (02 changed, the rest byte-identical; `all_runs.csv` +1 row); `results/runs_index.csv`
483 -> 485 rows (the 54 `archive_adamw_recipe` rows carried over again, sparse-checkout still hides that archive). BEST_MODELS,
TODO, CLAUDE.md.

**Left:** Phase 13's other 17 (PHASE13_LOG).

## INT8 noise floor without the early-best jump (2026-10-31)

Figure 11's points are seed-42 pairs, each differing in one factor only (all 115 checked against `CELL_FACTORS`; the head
contrast moves head + Dropout, pooling moves the map with it): a row's spread is the factor's interaction with the rest of the
net, not seed noise -- the 26 replicated cells span 0.32 pp FP32 (median), 1.01 at most. Seeds of one cell do differ by
3-6 pp in INT8, but only where one seed is early best and its twin is not (QAT keeps training the un-annealed checkpoint):
5 cells, e.g. `resnet18_k3x3` INT8 43.3 / 48.8 / 43.5 over FP32 42.7 / 42.5 / 43.4.

`noise_band` pooled those jumps into the INT8 floor: AlexNet no-BN +-4.40 pp, ResNet-18 +-9.15 (FP32 0.80 / 1.02), so figure
11's INT8 panel drew real no-BN effects (kernel 3x3 -> 2x2: -3.4 to -4.2 pp) hollow, "inside the noise". The INT8 floor now
pools seeds of the same QAT start only (`groupby(["key", "early_best"])`; no-BN has no cell with two normal seeds, so its
early ones set it): AlexNet no-BN 0.85, BN 0.73, VGG16 0.75, ResNet-18 0.35 (two cells). INT8 hollow pairs: 21 of 115. The
FP32 floors are unchanged; only figure 11 and `factor_effects.csv` / `factorial_pairs.csv` read the INT8 one
(`design_figures`, Phase 13's `hybrids` read FP32). Test: `test_int8_noise_band_leaves_early_best_out`.

## Re-evaluation pilot, 2 cells (2026-11-10; recorded 2026-11-11)

TODO "After Phase 13" item 2's pilot ran on 2026-11-10 (submitted 11:25, not logged then): two finished cells resubmitted on `tupi`
(QOS `short`, `exclude: tupi1,tupi2,tupi4`), both on tupi6 (RTX 4090 / i9-14900KF): `phase_11_kernel_controls_seed43` `k3x3 ... w67`
(835989, trained on beagle, 833271) in 3 min 31 s and `phase_11_kernel_controls` `k2x2 ... w150` (835990, trained on nyx) in 4 min 04 s.
Both only re-evaluated (FP32 / QAT resumed as no-ops, `provenance_history` keeps the training provenance), so the foreign run dirs
pass `refuse_foreign_run_dir` and fit QOS `short` with room to spare. Accuracy holds: test INT8 top-1 identical on both (qnnpack);
QAT, evaluated on the GPU, moves by 0.01 pp on `w67` (test 53.04 -> 53.05, `agreement_qat_int8` 0.9904 -> 0.9906) and not at all on
`w150`. Only the latencies change. Both run dirs synced (summaries md5-identical to PCAD's), `runs_index` rebuilt; PCAD's appended
`kernel_controls(_seed43)` aggregate rows left as they are. Figure 17 is not regenerated: it waits for the full 152-cell re-evaluation.

## Article review and figures at their printed size (2026-11-11)

A review of `report/artigo_kernel.tex` (three agents on the numbers and the figures, plus a read of the text) found no wrong table
number: the errors were claims stronger than the data (VGG16 "se inverte" for a tie, "essas conclusões se repetem" for a kernel-only
robustness test, "as melhores redes usam kernels 2x2" when `k11-2residual` s1 is second in FP32 and first in INT8, "o custo sobe de 130
a 150%" for +169% GAP / +97-127% FC, the GPU count before the re-evaluation pilot), a dozen imprecisions, and figures printed at
0.29-0.62 of their drawn size (2-5 pt text). Fixed (user's plan, same day):
- Text: the claims above; the factor table's INT8 column is now the median without the pairs holding an early-best cell
  (`factor_effects.summarize_pairs`: `int8_clean_median` / `int8_clean_n` in `factorial_pair_summary.csv`; max-pools +2.6 -> -1.3,
  one pair left); FP32 GPU counted by the GPU that trained it (`provenance_history`): 4090 91, 1080 Ti 35, 4060 Ti 26; F(6,3)
  mechanism at its measured strength (from the 7th conv, 13 of 19); five appendix figures cut (04 head, 09 BN, 23 input 224,
  29 ResNet curves, 07/08 Dropout / pretraining: user), 18 / 19 now cited in "Treinos marcados".
- Figures: each article figure drawn near its printed size (figsize ~ printed width / 0.8, `layout="constrained"`, text >= 9 pt);
  `tests/test_phase11_figures.py::test_article_figures_print_at_a_readable_scale` fails one printed below 0.75 of its drawn size.
  `analyze_geometry.savefig` now also writes a true minus sign and "64 px" (`pt_br`) and wraps a long suptitle (it widened the PNG
  under `bbox_inches="tight"`); reference lines are named in the legend (`reference_handles`) instead of beside the axes; early best
  is a ring in every scatter figure (no grey dots: grey = inside the seed noise only); the unadapted AlexNet is a square. Colours
  unchanged (user: the vivid palette stays). Figure 17 (latency) was left as it was: it waits for the full re-evaluation. Article
  trims re-cut (`tests/test_artigo_trim.py` 19 passed); the PDF went from 21 to 20 pages.

**Full re-evaluation queued (2026-11-11).** The 150 Phase 11 runs the pilot left (every `phase_11_*.yaml` model but its two cells)
in `~/queue_phase11_reeval.txt` on PCAD, one `scripts.cluster submit ... --slurm tupi36 --model <m>` line each (QOS `short`,
tupi3/5/6, 2 h; dry-run checked). QOS `short` outranks `normal`, so the feeder waits behind Stage B (user: "na fila"): a loop
on the login node polls every 10 min and starts `feed_queue.sh` (QOS=short, MAX=8) only once no normal-QOS `train-` job is
pending. Before it, PCAD pulled 7770117: the 36 untracked Stage B files and the 20 pilot files it had modified moved aside, pulled,
all 56 `cmp`-identical to the checkout, copies deleted.

## Factor table becomes the matched-pairs figure; legends compacted (2026-11-11, later)

User's request: the article's factor table (`tab:fatores_efeito`) replaced by the matched-pairs figure, and the figures whose legend
took more room than the plot made readable. The figure (`11_factorial_matched_pairs.png`, `fig:pares`) moves from the Appendix to the
table's place and carries everything the table had:
- `MIN_PAIRS` 3 -> 2: the four 2-pair rows of the table (two per stage, conv1 11x11) plus two it left out (conv2 5x5 under conv1 11x11,
  body 3x3 -> 2x2 under conv1 11x11); with 2 pairs no CI bar (all six are the GAP + BN and FC + Dropout + BN pairs).
- INT8 median and CI without the pairs holding an early-best cell, as the table did (`int8_clean_median`). Before, the figure's INT8
  diamond kept them and disagreed with the table (11-5-3-3-3 -> 2x2: -5.1 in the figure, -2.8 in the table).
- Pairs, median MACs and parameter change in a column beside the INT8 panel. No number changes: the CSVs regenerate byte-identical.

Legends: one row, or one column beside the plot, with short labels whose long form is in the caption (`EARLY_SHORT`, "AlexNet sem
adaptar", "outras redes"); `EARLY_LABEL` itself is unchanged, so the figures not touched here keep it. Figure 16 has its legend inside
the empty top band; 13 / 30 (`fig_pareto`) one column beside the axes with the numbered front names at its end (the separate key box is
gone); 20 one row; Phase 12's 04 shorter row labels ("AlexNet, taxa 0,005 (1)", Tiny ImageNet unless a row says CIFAR-100, the seed
count in parentheses). 13, 16, 20, 30 and the pairs figure now print at `\textwidth`; trims re-measured. Not in the article:
15_kernel_by_geometry and 17_latency_vs_macs change only through the shared labels (`BASE_HANDLE`, `FLABEL`), 25_accuracy_vs_size
also gets `fig_pareto`'s legend column. The article goes from 20 to 21 pages. Follow-up (user): figure 20 drawn taller
(figsize height 3.4 -> 4.4, same trim); the legend's baseline square shrunk (`BASE_HANDLE` ms 13 -> 10) and, in `fig_pareto`'s
tight column, listed apart from the early-best ring: stacked, the two overlapped.

## FC capacity control queued; figure 17 at its printed size (2026-11-11, later)

The article leaves open why the FC head penalizes 2x2 on AlexNet (FC + Dropout + BN: 3x3 50.75 vs 2x2 45.68, seed 42); the width control
was only run with GAP. `ml/model_registrations.py`: the width pair again with `head="fc"` (Dropout 0.5, BN), `alexnet_k2x2_stride2_2pool2x2_
map8_fcdrop_bn_w150` and `alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_bn_w67`; `phase_11_kernel_controls_fc.yaml` (+ `_seed43` / `_seed44`),
4636092. Only the convs' MACs match (166.9M vs 167.3M, 75.0M vs 74.5M): FC1 takes channels x 6 x 6, so in total 241.1M MACs / 76.5M params
against the 3x3 net's 222.6M / 57.6M, and 117.9M / 43.8M against the 2x2 net's 129.9M / 56.4M (no replicated FC weights at an 8x8 map). The
yamls carry the `phase_11_` prefix, so every Phase 11 reader picks the runs up (152 -> 158 runs; the 304-cell and DESIGN_PAIRS tests skip
`width != 1`); the seed-43/44 cells join the "AlexNet com BN" noise pool -- check `tab:ruido` when they land. Submitted through
`~/queue_followups.txt` on PCAD (`--slurm tupi_4090`): 836181 (2x2 w150) / 836182 (3x3 w67) at seed 42, the four seed runs queued behind.
If 2x2 w150 lands within ~1 pp of 3x3, the two base FC cells need seeds 43 / 44 too (4 runs) for a 3-seed comparison.
Figure 17 (latency x MACs) redrawn at its printed size (8.9 in, constrained layout, one legend under the panels; 0.79 at `\textwidth`,
96a3f84) for the article's latency paragraph once the one-machine re-evaluation is in; that re-evaluation's feeder now also waits
behind these runs (it starts only with no normal-QOS training job pending).

## FC capacity control: 5 of 6 in (2026-11-16)

Synced from PCAD (run dirs without `*.pth`; the gitignored logs too, for `convergence`) with the three `phase_11_kernel_controls_fc*`
aggregate CSVs: seed 42 836181 (2x2 w150) / 836182 (3x3 w67), seed 43 836207 / 836248, seed 44 3x3 w67 836438, all COMPLETED on RTX 4090
nodes (tupi2/3/6); seed 44 2x2 w150 (836331, tupi5) at FP32 epoch 358 of 500 on 2026-11-16 09:00. Test top-1 FP32 / INT8:

| cell | seeds | FP32 | INT8 | params | MACs (total) | against (1 seed) |
|---|---|---|---|---|---|---|
| 2x2 w150 FC | 42, 43 | 47.95, 47.85 (mean 47.90) | 48.09, 47.76 | 76.5 M | 241.1 M | 3x3 FC 50.75 / 50.62 (57.6 M, 222.6 M): **-2.85** |
| 3x3 w67 FC | 42, 43, 44 | 47.64, 47.63, 47.39 (mean 47.55) | 47.94, 47.54, 47.49 | 43.8 M | 117.9 M | 2x2 FC 45.68 / 45.67 (56.4 M, 129.9 M): **+1.87** |

With FC + Dropout + BN the width control does not close the gap (with GAP + BN it does, figure 26): at the same conv MACs 3x3 wins both
ways, by 2-3 pp, although the widened 2x2 has more params and total MACs than the 3x3 net and the narrowed 3x3 fewer than the 2x2 one.
Widening the 2x2 net recovers 2.2 of its 5.07 pp. So with FC the 2x2 cost is the kernel, not capacity. The 2026-11-11 rule (seeds 43 / 44
of the base FC cells if 2x2 w150 lands within ~1 pp of 3x3) does not fire: 2.85 pp against a ±0.7 single-run floor; the controls' own
seeds spread 0.10 / 0.25 pp. The seed cells do not move `tab:ruido`: `noise_bands` runs on `core()`, which drops `width != 1` cells
(with them the AlexNet-BN FP32 band would be 0.65 instead of 0.69).

Reruns: `analyze_geometry` (design status 157 / 158; `all_runs` +5, and the 2 pilot re-evaluated `kernel_controls` rows it had not picked up
since 2026-11-11; `convergence` unchanged after fetching 3 ResNet-18 seed logs Hestia lacked), `design_figures` (12, 25, 30 gain the two FC
points; 26 is GAP only, unchanged), `factor_effects` (no FC pair: controls stay out of the pairing). Article: methods (the FC pair), the
"O 2x2 perde pelo kernel ou pela capacidade?" answer for FC (with a `\pendente` for s44), the FC kernel-cost paragraph, abstract,
conclusions, limitation and future work; `tab:blocos` 6 (+9), principal 157, RTX 4090 runs 96. When s44 lands: sync, rerun, drop the
`\pendente`, 3-seed mean, counts 158 / 299.

## FC + BN column at 3 seeds; why the 2x2 loses with FC (2026-11-16)

User's plan (`~/.claude/plans/ticklish-wondering-blanket.md`, fronts A and C): the article's future work, the items this study can close.

**A. Seeds 43/44 of the AlexNet FC + Dropout + BN column.** The FC capacity control (`phase_11_kernel_controls_fc*`, 3 seeds) is read
against `alexnet_{k3x3,k2x2}_stride2_2pool2x2_map8_fcdrop_bn`, which had seed 42 only (the article's limitation "as duas redes de
referência com FC têm uma seed só"); the "6,5 p.p." of the conclusion also reads `k11-5-3`. The 4 kernels' `fcdrop_bn` cells join
`phase_11_kernel_head_bn_seed43/44` (the 2026-10-13 precedent: the FC no-BN column joined the same yamls), so the whole FC + BN column
has 3 seeds like the GAP + BN and FC no-BN columns; `tests/test_phase11_figures.py` pins the new set. Side effect: `NOISE_KEYS` reads
every `*_seed43.yaml`, so these cells join the AlexNet-with-BN floor (`REFERENCE_REGIME`, which already pools the FC width controls);
the band may move a little -- check the band numbers the article cites after the sync. 8 runs, ~11-13 h each on `tupi_4090`.

**C. Why the 2x2 loses with FC: the tables already say most of it (no run).** Seed 42, AlexNet, from `convergence.csv` (final
FP32 train accuracy, augmented, Dropout on) and `all_runs.csv` (INT8 test):

| head | train 2x2 / 3x3 (%) | test 2x2 - 3x3 (pp) |
|---|---|---|
| GAP + BN, map 8 | 57.8 / 73.6 | -1.9 |
| FC no Dropout, no BN | 99.6 / 99.8 | -2.8 |
| FC + Dropout + BN | 96.5 / 97.6 | -4.5 |
| FC + Dropout no BN, map 1x1 | 84.3 / 88.8 | -3.2 (GAP on the same map: +1.1) |
| two per stage, FC + BN | -- | -3.3 (GAP: +1.6) |

With GAP the 2x2 sits far below the 3x3 on its own training set: a capacity loss, and the width control ties. With the FC head both
nets memorize the training set and the loss is in generalization: the 2x2 body's features generalize worse once the head can memorize,
so matching capacity does not close it. The 1x1 map rules out a spatial explanation (the FC head sees no position there and the loss
stays); the FC head without Dropout rules out Dropout as the main cause. To redo with 3 seeds once A lands (`analyze_geometry`; the
logs live on PCAD only), then a paragraph in the article's `sec:controles`. No new run: a pair with a more regularized FC head only if
a reviewer asks.

## FC capacity control 6 of 6; one-machine re-evaluation synced, latency in the article (2026-11-17)

**FC control, last seed.** 836331 (seed 44, `alexnet_k2x2_stride2_2pool2x2_map8_fcdrop_bn_w150`, tupi5, 14 h 04, COMPLETED 2026-11-16 14:07):
FP32 48.26 / INT8 48.23, `agreement_qat_int8` 0.9912. 2x2 w150 over 3 seeds: 47.95, 47.85, 48.26, mean **48.02** -> **-2.73 pp** under the 3x3
FC net's 50.75 (was -2.85 at 2 seeds); widening recovers 2.34 of the 5.07 pp; the controls' seed spread is now up to 0.41 pp (w150) / 0.25
(w67). Synced with its logs and `aggregates/phase_11_kernel_controls_fc_seed44_comparison.csv`. Article: the 3-seed mean, "de 1,9 a 2,7 p.p."
(abstract, contributions, conclusion), no `\pendente` left, counts 158 / 299, `tab:blocos` 6 (+10), RTX 4090 runs 97.

**Re-evaluation.** The 150 cells fed from `~/queue_phase11_reeval.txt` (QOS `short`, `--slurm tupi36`) all ended by 2026-11-16 14:17:
149 COMPLETED (tupi3 91, tupi6 54, tupi5 4), `mobilenetv2` (838021) FAILED the 0.90 guard as expected, after writing its summary; no
signal death (`sacct`). With the 2-cell pilot, all 152 cells now carry latencies from one machine type, RTX 4090 / i9-14900KF (of the 158
summaries only the FC control `seed43 w67`, trained on a Xeon node, is elsewhere; figure 17 reads seed 42 only, so it leaves none out).
What the re-evaluation changed (against Hestia's copies, before the sync): test INT8 top-1 identical in all 157 (qnnpack); QAT (evaluated
on the GPU) moved by up to 0.09 pp in 32 cells and FP32 by up to 0.02 pp in 3 (`k11-5-3 gap_bn` 52.81 -> 52.83, `k11-5-3 in224` 49.54 ->
49.55, `kblocks2-2-2-3-3` 58.46 -> 58.45), as in the pilot; the logits of 55 cells (those trained on another machine) changed by up to
0.004. Synced: summaries, `resolved_config`, layer stats and the logits (consistent with the summaries; ~1.25 GB of new blobs). Not
synced: the 151 rewritten `qat_*.pth.gz` -- same CRC32 and uncompressed size on both sides (`gzip -lv`), only the gzip header's mtime
differs. PCAD's re-evaluated `phase_11_*` aggregate CSVs left as they are (like the pilot's).

Reruns: `analyze_geometry` (the AlexNet-with-BN FP32 band 0.65 -> 0.66: `tab:ruido` still ±0,7 / ±0,4; one `converged` flag flips at the
band's edge), `design_figures`, `factor_effects`, `phase12.robustness`, `phase13.bottleneck_fire`, `build_runs_index` (642 rows, the 54
archive rows kept), `build_cross_phase_results`. Article numbers that moved: 49,54 -> 49,55; 53,07 -> 53,08 (two places); 3x3 over
11-5-3-3-3 0,74 -> 0,73; 2x2 under 11-5-3-3-3 0,49 -> 0,50; 52,81 -> 52,83 (two tables); INT8 - FP32 range low end -0,38 -> -0,40 (two places).

**Latency (figure 17 -> `fig:latencia`, end of `sec:hardware`).** 82 seed-42 nets, batch 1: on the GPU latency does not follow MACs
(0.15-3.4 ms, Spearman 0.0 with effective MACs; launch-bound); FP32 on the CPU follows them more (0.6), 77 of 82 nets below the AlexNet
original's ms per MAC; INT8 on the CPU is slower than FP32 in 75 of 82 (median 2.9x; ResNet-18 ~86 ms median), yet batched it is
faster in 82 of 82 (median 0.29 vs 0.78 ms per image) -- the batch-1 slowness is not investigated. The article keeps MACs as its cost
measure; limitation and future work updated (the "reavaliar ... latência" item dropped). PDF 22 pages.
Figure 17's legend spacing tightened (`columnspacing` 1.0, `handlelength` 1.5, still 9 pt): with all 82 nets the merged kernel labels
widened it to 9.9 in, 0.72 at `\textwidth` (`test_article_figures_print_at_a_readable_scale` wants >= 0.75); now 9.4 in, 0.76.

## FC + BN column: seed 43 in (2026-11-18)

838378-838381 (`phase_11_kernel_head_bn_seed43`, the 4 kernels' `..._map8_fcdrop_bn`) COMPLETED 2026-11-17 19:55 .. 11-18 05:59 on
tupi1 / tupi2 (RTX 4090), 8.5-8.7 h each, `agreement_qat_int8` 0.989-0.992. Synced (run dirs without `*.pth`; the 4 rows appended to
the local `aggregates/phase_11_kernel_head_bn_seed43_comparison.csv`, PCAD's re-evaluated copy left as it is). Seed 44 (838388-838391)
pending on tupi. Test top-1 FP32 / INT8, seeds 42 and 43:

| kernel | s42 | s43 | mean FP32 / INT8 | final train acc s42 / s43 |
|---|---|---|---|---|
| 11-5-3 | 52.23 / 51.92 | 51.64 / 51.54 | 51.93 / 51.73 | 97.71 / 97.61 |
| 3x3 | 50.75 / 50.62 | 50.56 / 50.31 | 50.65 / 50.47 | 97.58 / 97.62 |
| alt 3-2 | 50.00 / 49.79 | 49.66 / 49.69 | 49.83 / 49.74 | 97.48 / 97.37 |
| 2x2 | 45.68 / 45.67 | 45.77 / 45.97 | 45.73 / 45.82 | 96.48 / 96.47 |

2x2 - 3x3 -4.93 FP32 / -4.65 INT8 (seed 42: -5.07 / -4.95); 2x2 - 11-5-3 -6.21 FP32 (the conclusion's "6,5" is seed 42); 3x3 - 11-5-3
-1.28. Seed 43 repeats front C's picture: both nets memorize the training set (train 96.5 / 97.6) and the 2x2 loses on test.
Against the FC width control: 2x2 w150 (48.02, 3 seeds) is now 2.63 under the 3x3 FC net's 2-seed mean, 3x3 w67 (47.55) 1.82 over the
2x2 one -- same story as at one seed.

Reruns: `analyze_geometry` (design status 162 / 166; the AlexNet-with-BN FP32 band 0.66 -> 0.73, INT8 0.69: `tab:ruido` still ±0,7 /
±0,4), `design_figures` (04 and 09 redrawn; none of the article's figures changed), `factor_effects` (the FC + BN kernel pairs now at
n = 2), `build_runs_index` (645 rows, the 54 archive rows kept), `build_cross_phase_results` (unchanged). `convergence` used to rebuild
`convergence.csv` from the logs present only (the laptop keeps none: the first rerun here left 8 of 244 rows; refetched the 468 Phase 11 logs,
~25 MB, reran, deleted them). Fixed: a run stage without its log keeps its row from the previous `convergence.csv` (`converged` re-judged at
the current band; read with `float_precision="round_trip"`, so a rerun without any log rewrites the file byte for byte), and the stages with
neither are printed; `test_convergence_keeps_the_row_of_a_run_whose_log_is_gone`. New runs still need their logs once. Article untouched until seed 44: then the 3-seed
means in `sec:controles`, drop the "uma seed só" limitation, the "6,5 p.p.", `tab:blocos` (+8), the run counts, front C's paragraph.

## FC + BN column: seed 44 in, the column at 3 seeds (2026-11-22)

838388-838391 (`phase_11_kernel_head_bn_seed44`, the 4 kernels' `..._map8_fcdrop_bn`) COMPLETED 2026-11-18 14:42 .. 22:16 on tupi3 / tupi1 / tupi2
(RTX 4090; 5.3-9.5 h each), `agreement_qat_int8` 0.988-0.992. Synced 2026-11-22 (run dirs without `*.pth` / logs; the 4 rows appended to the local
`aggregates/phase_11_kernel_head_bn_seed44_comparison.csv`, PCAD's re-evaluated copy of the other 8 rows left as it is). The column
is now at 3 seeds, 166 of 166 planned runs done (`design_status.csv`). Test top-1 FP32 / INT8:

| kernel | s42 | s43 | s44 | mean FP32 / INT8 (SD) | final train acc s44 |
|---|---|---|---|---|---|
| 11-5-3 | 52.23 / 51.92 | 51.64 / 51.54 | 52.77 / 52.79 | 52.21 / 52.08 (0.57 / 0.64) | 97.57 |
| 3x3 | 50.75 / 50.62 | 50.56 / 50.31 | 50.74 / 50.93 | 50.68 / 50.62 (0.11 / 0.31) | 97.61 |
| alt 3-2 | 50.00 / 49.79 | 49.66 / 49.69 | 49.69 / 49.78 | 49.78 / 49.75 (0.19 / 0.06) | 97.43 |
| 2x2 | 45.68 / 45.67 | 45.77 / 45.97 | 45.49 / 45.83 | 45.65 / 45.82 (0.14 / 0.15) | 96.61 |

3-seed means: 2x2 - 3x3 -5.03 FP32 / -4.80 INT8 (per seed -5.07 / -4.79 / -5.25 FP32; -4.95 / -4.34 / -5.10 INT8: same sign and size in 3 of 3);
2x2 - 11-5-3 -6.56 FP32 / -6.26 INT8 (the conclusion's "6,5" was seed 42; the 3-seed mean rounds to 6,6); 3x3 - 11-5-3 -1.53 FP32 / -1.46 INT8.
Seed 44 repeats seeds 42 / 43: both nets memorize the training set (train 96.6 / 97.6) and the 2x2 loses on test. Against the FC width control: 2x2 w150
(48.02, 3 seeds) is 2.37 over the plain 2x2 FC net (45.65) and still 2.66 under the 3x3's 3-seed mean (50.68); 3x3 w67 (47.55) is 3.13 under the 3x3
and 1.90 over the 2x2: the capacity story of 2026-11-16 holds at 3 seeds on both sides.

Reruns: `analyze_geometry` (the FC + BN rows now n = 3 in `factor_effects` / `factorial_pairs`; the AlexNet-with-BN noise band moved **0.73 -> 0.79 FP32
and 0.69 -> 0.85 INT8** (no-BN 0.80 / 0.85, ResNet-18 1.02 / 0.35, VGG16 0.83 / 0.75): `tab:ruido` in the article, still ±0,7 / ±0,4, needs the new
values), `design_figures` (04, 09, 11 and 14 redrawn; 18 / 19 / 29 read the per-epoch logs, so all Phase 11 logs were refetched, ~25 MB, the figures
came out byte-identical to HEAD, the logs deleted), `factor_effects`, `build_runs_index` (the 54 `archive_adamw_recipe` rows merged back from git
-- the script drops them while the dir is sparse-checkout-hidden), `build_cross_phase_results` (unchanged). `convergence.csv`: +8 rows (the 4 runs x
FP32 / QAT: the 4 QAT stages converged, the 4 FP32 ones did not -- their last 20 % of epochs still gained 0.85-1.18 pp against the 0.79 band),
3 `converged` flags re-judged at the new band, all False -> True (`alexnet_kalt3-2` conv1 stride 2 with 3 pools 3×3 and FC no BN, `vgg16_kalt3-2` GAP + BN, `vgg16_k2x2` FC + Dropout seed 43).
Article untouched: the 3-seed means in `sec:controles`, drop the "uma seed só" limitation, the "6,5 p.p.", `tab:ruido` ±, `tab:blocos` (+8) and the
run counts, front C's paragraph (TODO).

Article (2026-11-22): `report/artigo_kernel/artigo_kernel.tex` carries the 3-seed FC + BN column (`tab:grade`, `sec:controles`, abstract, conclusion), the new noise band
(AlexNet with BN 0.73 -> 0.79 FP32, INT8 0.69 -> 0.85; `tab:ruido` now one row for AlexNet and VGG16, ±0,8 / ±0,5; the text's ±0,7 -> ±0,8 and ±0,4 -> ±0,5), 166 main-study runs
(`tab:blocos`, total 338 with Phase 14's 94), 140 unmarked INT8 runs (166 - 26 marked; the article's 126 was the 2026-11-14 count of 152 runs, stale since the 6 FC controls and FC + BN seeds 43 / 44 -- checked 2026-11-22 against `all_runs.csv`: 126 at 9653625, 140 now; range -0.40..+0.58 and median +0.04 unchanged; training GPUs read from `resolved_config.json:provenance_history`: 105 RTX 4090 / 35 GTX 1080 Ti / 26 RTX 4060 Ti). `scripts.phase13.{hybrids,bottleneck_fire}` rerun
for the band: `02_caminho` (the + BN step is now the 3-seed FC + BN column, 52.2 %, +8.1) and the two figures' band note redrawn; their contrasts unchanged.

## Run dirs grouped under phase_11/ (2026-11-28)

The TODO's optional item, done now that no Phase 11 job is queued (`squeue` empty): the 26 flat `outputs/pcad/phase_11_*` experiment dirs
moved to `outputs/pcad/phase_11/phase_11_*/` (the experiment dir keeps its full slug, so a grep for an experiment name still finds its runs,
and `build_runs_index` still reads the experiment from the model dir's parent). One rule, in one place: `ml/runtime.py:experiment_dir(root,
experiment)` returns `<root>/phase_11/<experiment>` for a `phase_11_*` name and `<root>/<experiment>` otherwise; `make_model_runs` (so
`scripts/train.py`, its `refuse_foreign_run_dir` and the Phase 9 scripts), `scripts/aggregate_results.py` and
`scripts/phase11/analyze_geometry.py` (`load` reads both `<root>/` and `<root>/phase_11/`, since `archive_adamw_recipe/` keeps its flat
`phase_11_*` dirs; `healthy_run`) go through it, so Phases 12 / 13, which read Phase 11 through `load`, follow. `.gitignore`'s VGG16 FC-head
`qat_*.pth.gz` pattern (over GitHub's 100 MB) moved with the dirs -- without it the next commit would have tried to add them.
Laptop: `git mv --sparse` per dir, 2145 renames (1989 checked out + the 156 sparse-hidden `qat_*.pth.gz`, still hidden at the new path), the
gitignored training logs moved with them (2321 files under `phase_11/`). The same loader counts before and after: 166 Phase 11 runs (166 / 166
planned done), 39 Phase 12, 39 Phase 13, 166 FP32 logs found, `convergence` misses none, `healthy_run` unchanged. Tests: `test_train_cli`
(+ `test_phase_11_runs_are_grouped_under_phase_11`), `test_build_runs_index` (the live run of the archive test now grouped),
`test_phase11_figures` (the fake tree uses `experiment_dir`), `test_phase13_bottleneck_fire`, `test_config` pass; `test_phase11_runs` 169
passed, 1 failed -- `phase_11_families/mobilenetv2`'s `agreement_qat_int8` 0.8885 < 0.90, the known guard failure (Phase 12 / TODO
"2026-11-17"), the same data before the move. `runs_index.csv` rebuilt (the 54 sparse-hidden archive rows merged back from git): the same 711
rows with the new paths, + 4 of Phase 14's every2 arm. No figure or table redrawn: none carries a run path (`all_runs.csv` drops `results`).
PCAD, the same day (after `c0d9159` / `bd06869` were pushed; `squeue` empty): the pull would have stopped on the 140 `qat_*.pth.gz` PCAD holds
modified in the old dirs (its re-evaluated copies) and on the 19 every2 files it had untracked, so the 140 were copied aside and `git checkout --`,
the 19 moved aside, `git pull --ff-only` to `bd06869` (git renamed the 2145 tracked files), then the 1504 files git does not track (`*.pth`, logs,
tensorboard) moved old -> new with `mv -n` (0 left, the 26 old dirs removed empty), the 140 PCAD copies put back at the new paths (cmp identical) and
the 19 cmp-identical to the checkout (copies deleted). 3649 files / 230,497,716 KB under Phase 11 before and after, and `git status` the same 692
lines but for the path (and the every2 files, now tracked).

## Why the 2x2 loses with FC, at 3 seeds: generalization, not fit (2026-11-28)

Front C of 2026-11-16 redone now that the FC + BN column has 3 seeds (no new run). Final FP32 train accuracy = the last epoch's
training-mode top-1 (AutoAugment on, Dropout on where there is one) from `convergence.csv`, and for the width controls (not in the core
design `convergence` reads) from their logs (`outputs/pcad/phase_11/phase_11_kernel_controls*/<key>/logs/<key>.log`, `LOG_EPOCH`);
test = FP32 test top-1 from `all_runs.csv`. AlexNet, 64 px layout (stride 2, map 8) unless noted; means over seeds.

| head | seeds | train 2x2 / 3x3 (%) | test 2x2 / 3x3 (%) | test 2x2 - 3x3 (pp) |
|---|---|---|---|---|
| GAP + BN | 3 | 57.8 / 73.6 | 52.58 / 53.81 | -1.23 |
| GAP + BN, 2x2 w150 vs 3x3 | 3 | 70.6 / 73.6 | 53.83 / 53.81 | +0.02 |
| GAP + BN, 2x2 vs 3x3 w67 | 3 | 57.8 / 59.8 | 52.58 / 52.59 | -0.01 |
| FC + Dropout + BN | 3 | 96.5 / 97.6 | 45.65 / 50.68 | -5.04 |
| FC + Dropout + BN, 2x2 w150 vs 3x3 | 3 | 97.8 / 97.6 | 48.02 / 50.68 | -2.66 |
| FC + Dropout + BN, 2x2 vs 3x3 w67 | 3 | 96.5 / 96.1 | 45.65 / 47.55 | -1.91 |
| FC + Dropout, no BN | 3 | 95.7 / 97.7 | 39.60 / 42.87 | -3.27 |
| FC, no Dropout, no BN | 1 | 99.6 / 99.8 | 34.61 / 38.05 | -3.44 |
| GAP, no BN | 1 | 56.0 / 74.1 | 48.60 / 50.43 | -1.83 |
| FC + Dropout, no BN, original layout (map 1x1) | 1 | 84.3 / 88.8 | 27.82 / 31.52 | -3.70 |
| GAP, no BN, original layout (map 1x1) | 1 | 44.3 / 71.6 | 33.23 / 31.84 | +1.39 |
| two per stage, FC + BN | 1 | 98.8 / 98.5 | 56.89 / 58.90 | -2.01 |
| two per stage, GAP + BN | 1 | 90.8 / 97.0 | 57.25 / 55.87 | +1.38 |

The 2026-11-16 reading holds at 3 seeds and the width controls make it sharper: with GAP the nets are far from fitting the (augmented)
training set and both train and test follow capacity (the widened 2x2 trains at 70.6 %, the narrowed 3x3 at 59.8 %; test ties); with
the FC head (~55M parameters) both nearly memorize it, the widened 2x2 even trains above the 3x3 (97.8 vs 97.6 %) and still tests
2.66 pp under it -- the loss is generalization, so capacity does not fix it. FC without Dropout (99.6 / 99.8 % train, -3.44) rules out
Dropout; the 1x1 map (the FC head sees no position: -3.70 with FC, +1.39 with GAP) rules out the spatial information FC keeps and GAP
drops. The seed spread of the train accuracy is <= 0.5 pp in every 3-seed cell (0.5 = the widened GAP 2x2, 70.4-70.9). Article: one paragraph in `sec:controles` after the FC
controls, the FC bullet of the introduction (+ "a perda é de generalização"), the limitation ("vem do kernel e é de generalização, mas
não por que...") and the future-work item (now: why the 2x2 body's features generalize worse with an FC head). The 2026-12-02 slide
"Kernel ou Capacidade?" got one sentence (figure 0.92 -> 0.80 of the width so the frame fits). Not done: a pair with a more regularized
FC head (the 2026-11-16 note: only if a reviewer asks). 22 pp, no warning; test_artigo_trim 21 passed.

## Figures checked against the data; a miss of the grouping fixed (2026-11-28)

Every data figure regenerated into a scratch dir (the Phase 11 / 12 / 13 analyses and `scripts.phase14.winograd_numerics`, output dirs
redirected) and pixel-compared with the tracked PNGs: 18 of the 20 the article and the 2026-12-02 slides use are identical, and the 16
tables are byte-identical. Figure 27 (and the unused 02) lacked the seed dots on the FC + BN bars -- drawn before that column's seeds
43 / 44 landed; the bars (3-seed means) are unchanged and the caption already says "pontos: cada seed" -- so both were redrawn; 01 differed
only in the labels' text antialiasing (<= 12 / 255) and was redrawn too. Figure 22 was not regenerated (it needs the checkpoints, PCAD
only; its 9 cells have not changed since 2026-10-26). The regeneration also caught a miss of the grouping above:
`scripts/phase14/winograd_numerics.early_best` globbed `phase_1[14]_*/<net>/`, so the two Phase 11 cells' FP32 summaries were no longer
found and figure 01's "inflated by QAT" ring (AlexNet 3x3, original layout) would have silently vanished at the next rerun. Fixed (it now
reads `phase_11/phase_11_*/` and `phase_14_*/`) with `test_early_best_finds_the_phase_11_cell`; after the fix the figure regenerates
pixel-identical to the tracked one. A sweep of every other `glob` / `rglob` under `scripts/` and `ml/` found no other flat-path pattern.

## Pretrained MobileNetV2 under the INT8 guard: why (2026-11-30)

The article's future work ("investigar a MobileNetV2 pré-treinada em INT8"; plan PHASE14_LOG "2026-11-30 (later)"). The three
pretrained runs (`phase_11_families/mobilenetv2`, `phase_12_finetune_pretrained_lr1e3` / `_lr1e4`) end under the 0.90 QAT -> INT8
agreement guard (0.889 / 0.899 / 0.859); the from-scratch twin passes (0.940). `scripts/phase12/mobilenetv2_int8.py` (Hestia CPU,
the four `qat_<net>_best.pth` rsynced from PCAD, gitignored) rebuilds each run's QAT model, converts it on qnnpack and measures,
on the 10k test images, -> `results/phase_12_robustness/mobilenetv2_int8_<exp>_<net>.json`:

- **The rebuild is the run**: INT8 top-1 equal to the logged one in all four (60.56 / 61.52 / 50.98 / 47.88), agreement within
  0.0014 of the logged (0.8883 / 0.8999 / 0.8603 / 0.9409), 98.0-99.3 % of the saved QAT predictions and 99.9 % of the INT8 ones.
- **Not the functional GAP** (the suspect fixed beforehand: torchvision's `F.adaptive_avg_pool2d`, which `requantize_avg_pools`
  cannot reach): with it replaced by `_RequantizedPool` and only that observer calibrated (400 train images), the agreement does not
  move (0.8878 / 0.9000 / 0.8600 / 0.9409; INT8 top-1 within 0.08 pp). Rule "agreement >= 0.95 in the 3 runs" not met.
- **Where it is**: SQNR of INT8 against QAT at every quantized point (first 1000 test images). The four runs track each other up to
  block 7 (~20-40 dB); from block 8 the pretrained runs fall to 12-16 dB (blocks 10-14) and stay there (features.18 12.0-13.3 dB,
  logits 15.8-16.4 dB) while the twin holds 22-28 dB (logits 21.1 dB). There the typical activation uses few INT8 steps: the QAT
  signal's RMS is 2-7 steps at blocks 8-14 in the pretrained runs (e.g. `features.10.conv.2` 2.0 / 3.3 / 2.8) vs 10-27 in the twin
  (10.4); median over all points 10.6 / 14.6 / 12.3 vs 22.0. A per-tensor scale stretched by rare peaks (the FP32 layer stats'
  max / p99.9 up to 25 at `features.11.conv.2`, 20 at the 13 / 14 depthwise) leaves a coarse grid, so each one-step difference
  between QAT's float rounding and INT8's integer requantization (every layer exact within one step,
  `tests/test_quantization.py::test_every_int8_layer_computes_what_its_qat_layer_simulated`) weighs more, and the error builds up
  with depth. Same architecture, same pipeline, the twin passes: the ImageNet weights bring the peaks. Not a bug of ours.
- Not tested (would need a new QAT): percentile observers or clipping for those activations. Decision unchanged: the runs and the
  guard stay as they are; the article states the cause instead of "não investigamos a causa".

### QAT with clipped activation ranges: plan and rule (2026-11-30, before any number)

The user asked to test the clipping (2026-11-30). `qat.act_clip_percentile` (ml/config.py; None = the max, every earlier run) makes
every activation observer a `_PercentileObserver` (ml/quantization.py): the EMA min/max observer on each batch's (100-p, p)
percentiles (a fixed-stride sample of <= 1M values), so values past them clip to the ends of the 8-bit range in QAT and INT8 alike;
weights unchanged. Eight QAT-only runs (`configs/experiments/phase_12_qat_clip_{p999,p9999}_{families,finetune_lr1e3,finetune_lr1e4}.yaml`):
p = 99.9 and 99.99 on the 3 pretrained runs plus the from-scratch twin (`phase_11_families/mobilenetv2_scratch`) as control, each on
its source run's FP32 checkpoint (copied in with its summary; train.py skips the FP32 training, re-evaluates it and trains the QAT
anew) with the source's own QAT recipe and seed: paired with the source. PCAD, `--slurm tupi_4090_short` (QOS short, 4 h), so the
Phase 14 seed chains keep QOS normal's 10 slots.
Rule, per percentile:
- **works**: the 3 pretrained runs reach agreement_qat_int8 >= 0.90 with test INT8 top-1 >= their source's - 0.5 pp (60.56 / 61.52 / 50.98);
- **control**: the twin keeps INT8 top-1 >= 47.88 - 0.5 and agreement >= 0.90;
- agreement up but INT8 top-1 down by more than that = a **trade-off**, not a fix;
- **mechanism**: `scripts/phase12/mobilenetv2_int8.py --runs <the 8>`: the typical value's steps at blocks 8-14 should rise and the
  logits' INT8-vs-QAT difference (15-16 % of the signal now) fall towards the twin's 9 %; if it works without that, the peaks were
  not the reason.
Whatever comes out, the canonical runs and the guard stay; adopting the clipping is the user's call.

### QAT with clipped activation ranges: result (2026-12-01)

The 8 runs (PCAD 842098 smoke, 842099-842106; tupi1/5/6, 15 min - 2.2 h each, all COMPLETED; commit dd3526e) synced to Hestia
with their `qat_<net>_best.pth` (deleted again after the analysis; PCAD keeps them). Each is paired with its source: same FP32
checkpoint (FP32 test top-1 identical), same QAT recipe and seed, and the percentile observer draws no RNG, so only the observer
differs. Test top-1 (%), INT8 change vs the source, agreement_qat_int8:

| run | source INT8 / agr. | p99.9 INT8 (Δ) / agr. | p99.99 INT8 (Δ) / agr. |
|---|---|---|---|
| families / mobilenetv2 | 60.56 / 0.889 | 60.87 (+0.31) / 0.974 | 61.23 (+0.67) / 0.962 |
| finetune lr1e3 | 61.52 / 0.899 | 61.78 (+0.26) / 0.967 | 62.15 (+0.63) / 0.957 |
| finetune lr1e4 | 50.98 / 0.859 | 51.50 (+0.52) / 0.956 | 52.10 (+1.12) / 0.939 |
| scratch twin (control) | 47.88 / 0.940 | 47.38 (-0.50) / 0.964 | 47.92 (+0.04) / 0.959 |

- **Rule: both percentiles work.** The 3 pretrained runs pass the guard with INT8 above their source's; the control holds at
  p99.99 and sits exactly on the limit at p99.9 (47.38 = 47.88 - 0.50, 50 images fewer; the rule's `>=` passes it). No trade-off:
  INT8 top-1 rose with the agreement. p99.99 gives the higher INT8 in all 3 (+0.36 / +0.37 / +0.60 over p99.9) and leaves the
  twin unchanged; p99.9 the higher agreement. Single seed: the +0.3 to +1.1 pp are inside a seed's noise band, so "no loss" is the
  claim, not "a gain".
- **Mechanism confirmed** (`scripts/phase12/mobilenetv2_int8.py --runs <the 8>`, -> `results/phase_12_robustness/
  mobilenetv2_int8_phase_12_qat_clip_*.json`; every rebuild reproduces the logged INT8 exactly and the agreement within 0.0016).
  The median QAT-signal RMS in INT8 steps over blocks 8-14's quantized points rises from 5.5 / 10.8 / 8.8 to 28-30 (p99.99) and
  43-44 (p99.9), the projection convs' minimum (`features.*.conv.2`) from 2.0-3.3 to 8.8-10.3 / 21-22; the logits' INT8-vs-QAT
  difference falls from 15-16 % of the signal to 5.3-6.8 % (p99.99) and 3.6-5.0 % (p99.9), below the twin's 8.9 % (the twin's own
  drops to 6.1 / 4.9 %). The peaks stretching the per-tensor scales were the reason; the GAP counterfactual again moves nothing.
- Decision (user, 2026-12-01): **the canonical runs stay the originals**, on the one QAT recipe every net shares; the clipped QAT is
  a separate experiment (`phase_12_qat_clip_*`), reported as a test in `sec:int8` and never mixed into tables, figures or
  rankings. The guard stays.

## FC penalty under the robustness conditions (2026-12-11, plan; rule fixed before any number)

Phase 12's lr and CIFAR-100 runs used GAP + BN only, so AlexNet's FC penalty of 2x2 (5.03 pp under 3x3 with FC + Dropout + BN,
3 seeds) was never repeated outside the main study -- a limitation the kernel-cost paper states. Plan (user, 2026-12-11): the FC +
Dropout + BN cells join the existing Phase 12 yamls, same recipe and slugs (the `k11-2residual` precedent in
`phase_13_hybrids_seed43/44`): `alexnet_k{11-5-3,3x3,2x2}_stride2_2pool2x2_map8_fcdrop_bn` in `phase_12_lr_{half,double}` (seed 42,
6 runs) and the new `alexnet_k{11-5-3,3x3,2x2}_stride2_2pool2x2_map4_fcdrop_bn_in32` in `phase_12_cifar100{,_seed43,_seed44}` (9
runs; the FC head resamples the 4x4 map to 6x6, as it does the 8x8 one at 64 px). ~50 GPU-h. `scripts/phase12/robustness.py`:
figure 04 gets the "AlexNet FC" rows (lr 0.01 / 0.005 / 0.02, CIFAR-100) once one FC robustness run is in; figures 03 / 05 stay
GAP only. The papers' macros read explicit GAP keys: no number moves until the runs land.

Rule, per scenario (lr 0.005, lr 0.02, CIFAR-100), FP32 and INT8 test top-1: the FC penalty **recurs** if 3x3 - 2x2 with FC is
positive and past the band (±0.8 pp for a single run at lr 0.005 / 0.02; ±0.46 pp, the band of 3-seed means, on CIFAR-100); **the
FC aggravates it** if (FC - GAP) of that contrast in the same scenario is past the same band. Otherwise: not resolved.

2026-12-12, CIFAR-100 in (the 9 FC runs, 3 seeds; `results/phase_12_robustness/all_runs.csv`, test top-1, 3-seed means): 3x3 - 2x2
with FC = 4.00 pp FP32 / 4.05 pp INT8 (64.18 / 60.17 and 64.29 / 60.25), with GAP 1.25 / 1.39 pp; FC - GAP = 2.76 / 2.65 pp. Both
past ±0.46: on CIFAR-100 the FC penalty **recurs** and **the FC aggravates it**. lr 0.005 / 0.02: 1 of 6 runs in (lr_half
11-5-3, 52.55 / 52.48), not resolved yet. Figure 04 now has the "AlexNet FC" rows (lr 0.01, CIFAR-100); the papers' macros
moved only in the run counts (`nRuns` 213 -> 223, `nRunsAll` 404 -> 414).

2026-12-12 (evening sync): lr_half 2x2 FC in (45.74 / 45.76, job 844518), 2 of 6 FC lr runs; lr 0.005 still lacks its 3x3 FC
(844517, FP32 epoch 399 at 17:30), lr 0.02 its three (844673 in INT8 eval, 844680 / 844577 at FP32 epochs 64 / 182). Not
resolved yet. `nRuns` 223 -> 224, `nRunsAll` 414 -> 419 (with Phase 15's four T runs).

2026-12-13, the four lr FC runs in (lr_half 3x3 FC 844517; lr_double 11-5-3 / 3x3 / 2x2 FC 844577 / 844673 / 844680, synced),
6 of 6 (`results/phase_12_robustness/all_runs.csv`, test top-1, seed 42). 3x3 - 2x2 with FC, FP32 / INT8: lr 0.005 **5.04 /
4.88** (50.78 / 45.74, 50.64 / 45.76), lr 0.02 **4.94 / 5.04** (50.60 / 45.66, 50.54 / 45.50); with GAP 0.70 / 1.81 and 1.00 /
0.90; FC - GAP 4.34 / 3.07 and 3.94 / 4.14. All past ±0.8: at both learning rates, as on CIFAR-100, the FC penalty **recurs**
and **the FC aggravates it**. The rule is resolved in all three scenarios. Side readings, descriptive: with FC, 3x3 stays 1.77 /
1.75 pp below 11-5-3 at lr 0.005 / 0.02 (FP32; 1.53 in the main study, 3 seeds), and ties it on CIFAR-100 (+0.27); the GAP
cost at lr 0.005 (0.70) stays inside the single-run band, as the 2026-12-12 review noted. paper_kernel_cost updated as the
TODO listed (abstract, contribution (ii), setup, Sec. robustness, Fig. 4 caption, scope, conclusion, the linear probe after the
generalization paragraph with `alain_probes_2016`); macros `lrFcCostLo/Hi`, `fcExcessLo/Hi`, `fcOrigLrLo/Hi`, `probeFc` /
`probeGap`, each claim asserted. `nRuns` 224 -> 228, `nRunsAll` 419 -> 426 (with Phase 14's three k3x3stacked arms).

- 2026-12-13 (plan, user: "inclua também algumas seeds daquelas que só têm 1"; rules fixed before any number): seeds 43 / 44 for
  the Phase 11 cells whose single-seed contrasts carry a paper_kernel_cost claim past the 0.8 pp band but not by much.
  (a) `phase_11_stacked_seed43/44` (new, the 4 nets): two convs per stage, 2x2 - 3x3 = FC -2.01 / GAP +1.38 pp at seed 42, the
  paper's "depth alone does not remove the FC penalty". (b) `alexnet_k5x5_stride2_2pool2x2_map8_fcdrop_bn` added to
  `phase_11_kernel_controls_seed43/44`: with FC, 5x5 is 1.46 pp above 3x3 (3 seeds already). (c) VGG16 FC without Dropout
  (`vgg16_k{3x3,2x2}_stride1_5pool2x2_map2_fc_bn`) added to `phase_11_vgg_kernel_head_seed43/44`: 2x2 -1.12 pp at seed 42
  (tests/test_phase11_figures.py now holds the VGG seeds to every from-scratch 3x3 / 2x2 head). 14 runs, ~4.7 h (AlexNet) /
  ~7.2 h (VGG16) each on a 4090, ~75 GPU-h. The model lists are not protocol (`scripts/train.py:_protocol`), so the seed
  files' finished runs are untouched. Rule, the same for each: a contrast keeps its seed-42 sign if its 3-seed mean has that sign and is past the band of a
  3-seed mean (0.8 / sqrt(3) = 0.46 pp, PHASE11's pooled 2*sqrt(2)*SD over sqrt(3)); a mean inside it = a tie at 3 seeds;
  the opposite sign past it = the seed-42 reading was wrong. FP32 and INT8 test top-1.

- 2026-12-16 (plan, user: "prepare todos os 4" on the mixed 2x2 / 3x3 nets; rule fixed before any number): seeds 43 / 44 of the
  alternating cells that had seed 42 alone. `vgg16_kalt3-2_stride1_5pool2x2_map2_{gap,fcdrop}_bn` added to
  `phase_11_vgg_kernel_head_seed43/44` (GAP 58.64 vs 3x3 59.27 / 2x2 56.84, FC + Dropout 59.30 vs 58.83 / 59.17), the four
  patterns with two or three 2x2 blocks (`vgg16_kblocks{2-3-2-3-2,3-2-3-2-3,2-2-2-3-3,3-3-3-2-2}`, 58.45-58.79 %) to
  `phase_11_vgg_kernel_blocks_seed43/44`, `resnet18_kalt3-2_stride2_1pool3x3_map2_gap_bn` (43.68 vs 3x3 42.87, 3 seeds) to
  `phase_11_resnet_kernel_stem_seed43/44`. 14 runs (12 VGG16, ~7.2 h each on a 4090). The new mixed nets themselves (kalt2-3,
  a 3x3 and a 2x2 per stage) are an extra study, `phase_13_mixed_kernels` (PHASE13_LOG), and their Winograd arm Phase 14's
  `f23f32_pack`. Rule, the 2026-12-13 one: a contrast keeps its seed-42 sign if its 3-seed mean has that sign and is past the
  band of a 3-seed mean (0.46 pp); inside it = a tie at 3 seeds; the opposite sign past it = the seed-42 reading was wrong.
  For the block patterns: whether the four multi-block patterns separate from each other, or only from 3x3 / 2x2.

- 2026-12-23 (sync): 10 of the 14 runs of 2026-12-16 in; seed 44 of `vgg16_kalt3-2` FC + Dropout and of
  `vgg16_kblocks{2-3-2-3-2,3-2-3-2-3,3-3-3-2-2}` still queued (846493 / 846494 / 846504 / 846509). By the rule (3-seed means,
  band 0.46 pp), test top-1 FP32 / INT8:
  - VGG16 GAP alternating 3-2, 58.96 / 59.04: **ties** 3x3 (-0.31 / -0.40) at -32 % MACs, above 2x2 (+2.12 / +2.04).
  - ResNet-18 alternating 3-2, 43.96 FP32: **above** 3x3 (+1.08; +1.00 / +1.44 / +0.81 by seed) and 2x2 (+2.10) at -24 % MACs vs
    3x3. INT8 not read on the means: 3x3 seed 43 and 2x2 seeds 43 / 44 are early-best runs (47-49 % after QAT).
  - VGG16 blocks 2-2-2-3-3, 58.57 / 58.53: **below** 3x3 (-0.70 / -0.91), above 2x2 (+1.72 / +1.53).
  - Two seeds only, not read: blocks 2-3-2-3-2 58.65, 3-2-3-2-3 58.32, 3-3-3-2-2 58.43; FC alternating 59.36 (FP32). Whether the
    four multi-block patterns separate waits for seed 44.
  - Noise floors (they pool every replicated cell): VGG16 FP32 +-0.8 -> **+-0.9**, ResNet-18 +-1.0 -> **+-0.95**. No median and no
    conclusion of paper_kernel_cost changes, but two sentences did: it gave one band for AlexNet and VGG16 (now `bandAlex` 0.8 /
    `bandVgg` 0.9), and ResNet-18's 7-3 -> 3x3 (-0.95, one seed) is now "at the edge of", not "inside", the single-seed band.
    `nRuns` 228 -> 238; still 10 pp. The VGG16 floor moves again with the four runs left: `macros --build --paper kernel` then.
  - `tests/test_phase11_figures.py` had expected the VGG16 seed yamls without kalt3-2 since 192b7fa: fixed.

- 2026-12-24 (sync): the last 4 of the 14 runs of 2026-12-16 are in, seed 44 of `vgg16_kalt3-2` FC + Dropout and of
  `vgg16_kblocks{2-3-2-3-2,3-2-3-2-3,3-3-3-2-2}`. By the rule (3-seed means, band 0.46 pp), test top-1 FP32 / INT8:
  - VGG16 FC + Dropout alternating 3-2, 59.51 / 59.63: **above** 3x3 (+0.68 / +0.76; FP32 +0.08 / +0.49 / +1.47 by seed, so 3x3's
    low seed 44, 58.34, carries much of it), **ties** 2x2 (+0.34 / +0.39).
  - Blocks 2-3-2-3-2 58.61 / 58.62, 2-2-2-3-3 58.57 / 58.53, 3-3-3-2-2 58.52 / 58.52, 3-2-3-2-3 58.17 / 58.23: the four multi-block
    patterns **do not separate from each other** (0.44 / 0.39 between the extremes). All four are below 3x3 (-0.66 to -1.10 /
    -0.83 to -1.21) and above 2x2 (+1.33 to +1.76 / +1.23 to +1.61).
  - The VGG16 noise floor stays at +-0.9 as printed (`bandVgg`). In paper_kernel_cost only two counts moved: `nRuns` 238 -> 242,
    `nUnflagged` 150 -> 154.

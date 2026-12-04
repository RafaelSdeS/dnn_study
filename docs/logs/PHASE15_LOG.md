# Phase 15 — distillation on the 2×2 FC nets (`phase_15_distillation`)

An extra study, kept apart from Phase 11 like Phases 13 and 14: it reuses Phase 11's recipe and reads its
`phase_11_kernel_head_bn{,_seed43,_seed44}` runs (teachers and no-distillation references), but no Phase 11 yaml, figure, table or
log reads these runs. Yamls `configs/experiments/phase_15_kd_{soft,hard}{,_seed43,_seed44}.yaml`.

## Why (2026-12-01)

With FC + Dropout + BN the 2×2 cell loses 5.03 pp to the 3×3 (45.65 vs 50.68 %, 3 seeds), and the FC capacity control says the
loss is generalization, not fit: both nets nearly memorize the training set (96.5 / 97.6 %), and the widened 2×2 fits it better
than the 3×3 and still tests 2.66 pp under it (article `sec:controles`). Distillation is the classic regularizer for exactly that
gap: does a 3×3 teacher close it? (TODO "Phase 10 — Extended Architecture Search", user 2026-12-01: both kinds, the control in.)

## Design (2026-12-01, before any number)

- Teacher: the 3×3 FC + BN cell (`alexnet_k3x3_stride2_2pool2x2_map8_fcdrop_bn`) **of the student's seed** -- the seed also sets the
  90/10 split the teacher trained on. Loaded from its `*_best.pth` (PCAD only), eval mode, frozen; it sees the student's augmented
  batch.
- Students: the 2×2 cell (`alexnet_k2x2_stride2_2pool2x2_map8_fcdrop_bn`) and, as the self-distillation control (born-again
  networks, Furlanello et al. 2018), the 3×3 cell itself.
- Two kinds (`ml/distillation_trainer.py`): **soft** (Hinton et al. 2015): (1-a) CE(label) + a T² KL(teacher_T ‖ student_T), T = 4,
  a = 0.9 (the KD baseline of Tian et al., ICLR 2020); **hard** (DeiT, Touvron et al. 2021, the Phase 8 loss): (1-a) CE(label) + a
  CE(teacher argmax), a = 0.5. Expected near zero for hard: the teacher fits ~97.6 % of the training set.
- Distillation in the FP32 stage only (`training.distill_*`, all None by default so no saved run changes protocol); QAT and INT8
  are the recipe's. 3 seeds × 2 kinds × 2 students = 12 runs, ~6-12 h each on a 4090 (the teacher's forward on top).
- Caveat: the teacher trained with label smoothing 0.1, which makes worse teachers (Müller et al. 2019); kept, so the teacher is
  Phase 11's own cell.

## Rule (fixed before any number)

Per seed, gain = the distilled student - the same cell without distillation at that seed (the Phase 11 run); gap closed = gain(2×2)
- gain(3×3). Over the 3 seeds: mean gap closed past 0.8 pp (2× the 0.41 pp seed band of these cells) with the same sign in 3 of 3 =
**distillation closes part of the 2×2 gap**; gains alike in both students (gap closed within ±0.8 pp) = **it helps any FC net, not
the kernel**; otherwise = none resolvable at 3 seeds. Per kind, on FP32 and on INT8 test top-1.

## Log

- 2026-12-01: coded and tested (`python -m ml.distillation_trainer`, `tests/test_config.py`), not submitted.
- 2026-12-01 (later): smoke 842383 (`phase_15_kd_soft`, the 2x2 student, `tupi_4090_short`, tupi3, 8 min, COMPLETED): the
  teacher loaded from `phase_11/phase_11_kernel_head_bn/<3x3>` through FP32 distillation, QAT and INT8 (446abc3: `--smoke` reads the
  teacher from the configured root). The 12 runs appended to the PCAD feeder `~/queue_optional.txt`, behind the Phase 14 arms
  (soft then hard, seeds 42 / 43 / 44, the 2x2 student before the 3x3).
- 2026-12-02: 8 of the 12 submitted by the feeder once the Phase 14 arms moved to QOS short (user), `tupi_4090`, QOS normal, pending on
  Priority: soft s42 842546 (2x2) / 842547 (3x3), soft s43 842548 / 842549, soft s44 842550 / 842551, hard s42 842552 / 842553.
  The other 4 (`phase_15_kd_hard_seed43/44`) wait in `~/queue_optional.txt` behind the 4 Phase 13 family seed lines put at its head
  (user, PHASE13_LOG "2026-12-02").
- 2026-12-04: soft s42 running (842546 2x2 on tupi5 since 01:11, 842547 3x3 on tupi3 since 04:29); 842548-842553 pending on Priority.
- 2026-12-04 (later): **1 of 12 in: the 3x3 self-distillation control, soft, seed 42 (842547, tupi3, 4:58, best FP32 epoch 418 of
  500, not early-best): 52.43 FP32 / 53.15 QAT / 53.19 INT8, vs the same cell undistilled (`phase_11_kernel_head_bn`, seed 42)
  50.75 / 50.58 / 50.62: gain(3x3) = +1.68 FP32 / +2.57 INT8.** Soft KD from the same-seed 3x3 teacher already lifts the 3x3 FC
  student itself, so the 2x2's gain has to beat this by 0.8 pp to count as closing the 2x2 gap. No gap-closed number yet: the 2x2
  student at seed 42 (842546) is still running. Synced (run dir with its `qat_*.pth.gz`, added with `git add --sparse`, and
  `aggregates/phase_15_kd_soft_comparison.csv`, new on the laptop; md5 = PCAD's); runs_index +1; cross_phase unchanged.
  The slot it freed went to the feeder's next line, FireBypass s44 (843085, beagle, PHASE13_LOG).

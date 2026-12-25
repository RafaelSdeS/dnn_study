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
- 2026-12-05: **5 of 12 in; soft KD closes ~3 pp of the 2x2 gap at the 2 seeds with both students.** New: soft s42 2x2 (842546,
  tupi5, 11:38 wall vs ~5 h for the same run on tupi3), soft s43 2x2 / 3x3 (842548 / 842549), soft s44 2x2 (842550), all tupi
  4090s, git 5ef85f2, no early-best FP32 (best epochs 418-489 of 500); agreement QAT-INT8 0.99 each. Test top-1 FP32 / INT8, gain
  = the distilled student - the same cell undistilled (`phase_11_kernel_head_bn{,_seed43,_seed44}`):

  | seed | 2x2 KD | gain(2x2) | 3x3 KD | gain(3x3) | gap closed | 3x3 - 2x2, undistilled -> distilled |
  |---|---|---|---|---|---|---|
  | 42 | 50.26 / 50.50 | +4.58 / +4.83 | 52.43 / 53.19 | +1.68 / +2.57 | **+2.90 / +2.26** | 5.07 -> 2.17 / 4.95 -> 2.69 |
  | 43 | 50.22 / 50.50 | +4.45 / +4.53 | 52.04 / 52.55 | +1.48 / +2.24 | **+2.97 / +2.29** | 4.79 -> 1.82 / 4.34 -> 2.05 |
  | 44 | 50.26 / 50.03 | +4.77 / +4.20 | running | | | |

  Both seeds pass the rule's 0.8 pp on FP32 and INT8, same sign; the verdict waits for the s44 3x3 control (842551, in QAT). KD
  lifts both students, the 2x2 about 3x more: the distilled 2x2 (50.2-50.3 FP32) lands 0.3-0.5 pp under the *undistilled* 3x3
  (50.56-50.75), and the 3x3 - 2x2 distance shrinks from ~5 to ~2 pp. The s44 2x2's QAT best epoch is 4 of 50 (val-picked), so its
  INT8 50.03 is the only one under its FP32. Synced (the 4 run dirs with their `qat_*.pth.gz`, added with `git add --sparse`;
  `aggregates/phase_15_kd_soft_comparison.csv` gained only the 2x2 row -- PCAD's copy rewrote the 3x3 row with floats re-rounded
  in the last digit, the committed row kept -- and `_seed43` / `_seed44` new on the laptop; run files md5 = PCAD's);
  runs_index +4; cross_phase unchanged. No Phase 15 figure or table yet: they come with the 12 runs. Queue: soft s44 3x3 842551
  (QAT epoch 15 of 50 at 08:41) and hard s42 842552 / 842553 (FP32 epochs 120 / 44 of 500) running; hard s43 843381 / 843388
  pending (QOSMaxJobsPerUserLimit); hard s44's 2 lines left in `~/queue_optional.txt`.
- 2026-12-06: **12 of 12 in. Soft KD closes part of the 2x2 gap; hard KD does nothing.** New: soft s44 3x3 (842551, tupi3, 5:25),
  hard s42 2x2 / 3x3 (842552 tupi6 5:22 / 842553 tupi5 12:40), hard s43 (843381 tupi6 5:53 / 843388 tupi3 6:53), hard s44 (843396
  tupi2 11:45 / 843402 tupi5 13:11); all RTX 4090, git 5ef85f2 clean, no early-best FP32 (best epochs 432-499 of 500), agreement
  QAT-INT8 0.989-0.993. Test top-1 FP32 / INT8 (`results/phase_15_distillation/gap_closed.csv`, from `scripts.phase15.distillation`):

  | kind | seed | 2x2 KD | gain(2x2) | 3x3 KD | gain(3x3) | gap closed |
  |---|---|---|---|---|---|---|
  | soft | 42 | 50.26 / 50.50 | +4.58 / +4.83 | 52.43 / 53.19 | +1.68 / +2.57 | +2.90 / +2.26 |
  | soft | 43 | 50.22 / 50.50 | +4.45 / +4.53 | 52.04 / 52.55 | +1.48 / +2.24 | +2.97 / +2.29 |
  | soft | 44 | 50.26 / 50.03 | +4.77 / +4.20 | 53.09 / 53.55 | +2.35 / +2.62 | +2.42 / +1.58 |
  | soft | mean | 50.25 / 50.34 | +4.60 / +4.52 | 52.52 / 53.10 | +1.84 / +2.48 | **+2.76 / +2.04** |
  | hard | 42 | 45.37 / 45.25 | -0.31 / -0.42 | 50.59 / 50.60 | -0.16 / -0.02 | -0.15 / -0.40 |
  | hard | 43 | 45.55 / 45.48 | -0.22 / -0.49 | 50.85 / 50.92 | +0.29 / +0.61 | -0.51 / -1.10 |
  | hard | 44 | 45.70 / 45.98 | +0.21 / +0.15 | 50.73 / 50.90 | -0.01 / -0.03 | +0.22 / +0.18 |
  | hard | mean | 45.54 / 45.57 | -0.11 / -0.25 | 50.72 / 50.81 | +0.04 / +0.19 | **-0.15 / -0.44** |

  Rule (`verdict.csv`): soft, FP32 and INT8, mean past 0.8 pp with the same sign in 3 of 3 = **distillation closes part of the 2x2
  gap**: the 3x3 - 2x2 distance falls from 5.03 to 2.27 pp FP32 (4.80 -> 2.75 INT8), and the distilled 2x2 (50.25 %) ends 0.44 pp
  under the undistilled 3x3 (50.68 %). The 3x3 control gains too (+1.84, self-distillation), so part of the lift is any FC net's,
  but the 2x2 gains 2.5x more at every seed. Hard, FP32 and INT8: **none resolvable at 3 seeds** (gains of both students within
  ±0.3 pp FP32; the -1.10 INT8 at s43 comes from the undistilled 3x3's INT8, converted at QAT epoch 8, 50.31), as the design
  expected: the teacher fits 97.6 % of the training set, so its argmax is nearly the label. The rule's "gains alike in both
  students" branch is read as both mean gains past the same 0.8 pp (`verdict()`), so a no-effect kind is not called "helps any FC
  net". Synced (7 run dirs with their `qat_*.pth.gz`, added with `git add --sparse`; `aggregates/phase_15_kd_hard{,_seed43,_seed44}`
  new on the laptop, `kd_soft_seed44` +1 row -- PCAD's copy re-rounds the committed 2x2 row in the 15th digit, kept; run files md5 =
  PCAD's); runs_index +7; cross_phase unchanged. New: `scripts/phase15/distillation.py` (table, verdict, figure
  `results/figures_generated/phase_15_distillation/01_distillation.png`), `tests/test_phase15_distillation.py`. Article: the
  distillation study in `Desenho dos experimentos` and `tab:blocos` (+12, total 404), the result in `sec:controles`, abstract,
  intro and conclusion sentences, a limitation (one setting, a label-smoothed teacher, Müller et al. 2019), future work; 4 bib
  entries (Hinton 2015, Touvron 2021, Furlanello 2018, Müller 2019); PDF 27 -> 28 pp. Slides: a "Destilar Recupera a Perda com
  FC?" frame with figure 01, conclusions and next steps updated.
- 2026-12-11 (plan, user; rules fixed before any number): two follow-ups to the papers' limitations.
  - **Why the 2x2 body generalizes worse with FC** (the article's future work 1): `scripts/phase15/probe.py`, a linear probe on
    the 12 frozen FP32 bodies of `phase_11_kernel_head_bn{,_seed43,_seed44}` ({2x2, 3x3} x {fcdrop_bn, gap_bn}), no training of
    theirs; two heads on each body's last conv map, without augmentation: **pooled** (GAP -> Linear 256->200) and **flat** (the
    6x6 average the FC head reads, flattened -> Linear 9216->200). One PCAD GPU job (QOS short), `results/phase_15_distillation/
    probe.csv`; the pooled probe on a GAP-trained body must land within 2 pp of that run's own test top-1 (asserted). Rule: G =
    the 3-seed mean of 3x3 - 2x2 under a probe. With the pooled probe, |G(FC-trained) - G(GAP-trained)| <= 0.46 pp (the band of
    3-seed means) = **the FC-trained 2x2 body's features are as good as the GAP ones: the loss is in how the FC head reads the
    map**; G(FC-trained) within 0.46 of 5.03 = **the loss is in the features themselves**; between = both, in that proportion.
    The flat probe then says whether position-specific weights reproduce the gap.
  - **Another temperature** (the papers: "one setting of T and alpha"): `phase_15_kd_soft_t2` / `_t8`, `phase_15_kd_soft` with
    T = 2 / 8, the same two students and teacher, seed 42 (4 runs, ~35 GPU-h). `distillation.py` reads them as kinds soft_t2 /
    soft_t8 (gap_closed.csv), no verdict below 3 seeds, figure 01 unchanged. Rule: a T goes to seeds 43 / 44 if its seed-42 gap
    closed beats T = 4's seed-42 gap closed by more than 0.8 pp (BAND), FP32; otherwise T = 4 stands and the papers say T = 2 /
    8 did not do better at one seed.
- 2026-12-11 (result, the linear probe; job 844501, 10 min on tupi6, `results/phase_15_distillation/probe.csv`): the check holds
  (the pooled probe on the six GAP-trained bodies lands 0.90-1.26 pp under each run's own test top-1). G = 3x3 - 2x2, test top-1,
  seeds 42 / 43 / 44 and mean: pooled on the FC-trained bodies 6.32 / 5.75 / 6.24 = **6.10**; pooled on the GAP-trained bodies
  1.22 / 1.44 / 1.58 = **1.41** (the main study's GAP gap is 1.23); flat 4.86 (FC-trained) and 3.41 (GAP-trained). Against the
  rule: |G(FC) - G(GAP)| = 4.69, far past 0.46, so it is not how the FC head reads the map; G(FC) is 1.07 pp *past* 5.03, a case
  the rule did not foresee (it assumed G(FC) <= 5.03), so the "within 0.46 of 5.03" branch fails by the letter. Read: **the 2x2
  deficit with FC is in the body's features**: under one linear readout the FC-trained 2x2 body is 6.10 pp behind the 3x3, more
  than the whole net's 5.03 (the nonlinear FC head recovers ~1 pp rather than losing it), while the same kernel trained with GAP is
  1.41 behind; the head the body trains with decides it. Caveat: a linear probe measures linear readability only; on the
  FC-trained bodies it lands far under the net (2x2 ~37 vs 45.7 %), so its absolute numbers are not the net's. The flat probe (one
  weight per position) widens the GAP-trained gap 1.41 -> 3.41: a position-specific readout costs the 2x2 map more. Not yet in the
  article or the papers.
- 2026-12-12 (result, another temperature; jobs 844511-844514, synced, `results/phase_15_distillation/gap_closed.csv`): seed 42,
  FP32 gap closed = gain(2x2) - gain(3x3): T = 2 **1.99** (students 49.69 / 52.77), T = 8 **2.02** (49.26 / 52.31), against
  T = 4's seed-42 **2.90**. Neither beats T = 4 by more than 0.8 pp (both fall 0.9 pp short of it): by the rule **T = 4 stands**,
  no seeds 43 / 44. paper_recovery's limitations now say so (`kdTTwoClosed`, `kdTEightClosed`, `kdSeedFourClosed`, asserted in
  `scripts/papers/macros.py`); figure 01 unchanged; the long article stays frozen.

- 2026-12-13 (plan, user; rule fixed before any number): **soft KD on the GAP + BN cells**, paper_recovery's limitation
  "distillation was tried with FC only". `phase_15_kd_soft_gap{,_seed43,_seed44}`: students
  `alexnet_k{2x2,3x3}_stride2_2pool2x2_map8_gap_bn`, teacher the 3x3 GAP + BN cell of the same seed
  (`phase_11_kernel_head_bn*`, all three on PCAD), a = 0.9, T = 4; soft only (hard closed nothing with FC). 6 runs, ~5-6 h each.
  The rule is this log's, unchanged ("Rule": gap closed = gain(2x2) - gain(3x3), 3-seed mean past 0.8 pp with the same sign in
  3 of 3, FP32 and INT8); with GAP the whole 2x2 gap is 1.23 pp (52.58 vs 53.81 %), so "closes part" means 0.8 of those 1.23.
  `distillation.py`: the reference filter takes both classifiers' cells, the verdict says "helps any GAP net" for this kind;
  the kind goes to the tables, figure 01 keeps soft / hard.

- 2026-12-14 (wave 3, plan, user; rule fixed before any number; nothing submitted yet): two more soft settings for the papers'
  "one setting of alpha" and "the teacher was trained with label smoothing". `phase_15_kd_soft_a05`: `phase_15_kd_soft` with
  alpha 0.5 (half the loss on the labels). `phase_15_teacher_nols`: Phase 11's 3x3 FC + BN cell with label smoothing 0 and
  nothing else (FP32 -> QAT -> INT8; label smoothing erases the class similarity the soft targets carry, Mueller et al.
  2019), and `phase_15_kd_soft_nolsteacher`: `phase_15_kd_soft` distilled from it (the students keep the recipe's 0.1 on their
  label term). Seed 42, both students each (2x2 cell + 3x3 self-distillation control): 5 runs of 500 epochs, QOS normal;
  the nolsteacher students wait for the teacher's best.pth (`~/kd_nols_chain.sh` on PCAD). `tests/test_config.py` checks all
  three. Rule (the T = 2 / 8 one): a setting goes to seeds 43 / 44 only if its seed-42 FP32 gap closed beats alpha 0.9 / T 4's
  seed-42 2.90 by more than 0.8 pp (BAND); otherwise the papers say it did not do better at one seed.
- 2026-12-14 (wave 3 submitted, user's OK): `~/wave3_chain.sh` submitted the teacher without label smoothing, **845052**
  (phase_15_teacher_nols, QOS normal), and started the feeder of the two alpha-0.5 students (`~/queue_wave3_kd_a05.txt`,
  MAX 8); when 845052 is COMPLETED with `"label_smoothing": 0.0` in its resolved_config and a best.pth, it feeds the two
  nolsteacher students (`~/queue_wave3_kd_nols.txt`).
- 2026-12-16 (user: "na dúvida é melhor rodar e ter do que esperar"; "sim coloque"): seeds 43 / 44 of KD at T = 2 and T = 8,
  `phase_15_kd_soft_t{2,8}_seed{43,44}` (8 runs, the teacher of each seed), beyond the 2026-12-11 rule, which kept T = 4 and
  asked for no seeds. Descriptive only: the rule's decision stands whatever they show. Queued in `~/queue_wave2_normal.txt`.
- 2026-12-19 (user: "faça tudo"): 845052 (the teacher without label smoothing) sat PENDING behind the QOS-short jobs; moved
  as the Phase 16 runs were (`scontrol update JobId=845052 Partition=tupi,beagle MinMemoryNode=16384`) and started on beagle
  the same morning (beagle runs ~2-3x slower than a 4090).
- 2026-12-23 (sync): the teacher without label smoothing is in (846868 on beagle; 845052 had died with the node, NODE_FAIL
  2026-12-19): 48.90 FP32 / 48.81 INT8 at seed 42, 1.85 / 1.81 pp under the recipe's teacher (50.75 / 50.62). Its two students
  wait: 847065 (2x2) in Slurm, the 3x3 control in `~/queue_wave3_kd_nols.txt`. `distillation.py` now reads `kd_*` experiments only: a
  teacher entered `gap_closed.csv` as a kind of its own.
- 2026-12-24 (sync): soft KD on the GAP + BN cells, seed 42 (845040 / 845041), FP32 / INT8: the 2x2 student **loses** 1.11 / 0.59 pp
  (52.39 -> 51.28 FP32) and the 3x3 one gains 0.84 / 0.18 (53.50 -> 54.34), so the gap widens: gap closed -1.95 / -0.77, against +2.90 /
  +2.26 with FC at the same seed. One seed, the rule is not read; but it asks for the same sign in 3 of 3, so "closes part of the
  gap" is already out for GAP. Seeds 43 / 44 (845042-845045) decide between "nothing resolvable" and "widens it".
- 2026-12-25 (sync): soft KD on the GAP + BN cells, seed 43, 2x2 student only (845042): it loses again, 1.32 / 0.20 pp FP32 / INT8 (52.64 -> 51.32
  FP32), after 1.11 / 0.59 at seed 42. Its 3x3 control (845043) is running, so there is no gap closed at this seed yet.

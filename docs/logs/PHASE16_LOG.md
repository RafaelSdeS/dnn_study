# Phase 16 — resolution (`phase_16_resolution`)

An extra study, kept apart from Phase 11 like Phases 13–15: Phase 11's recipe and nets, its own data; no Phase 11 yaml, figure,
table or log reads these runs. Yamls `configs/experiments/phase_16_resolution_in{64,128}.yaml` (seeds 43 / 44 added after seed 42 is
read).

## Why (2026-12-11)

Every paper and the long article say "the data are 64 px" (Tiny ImageNet; CIFAR-100 at 32 px; the 224-px runs only upsample). A
kernel-size study at one small resolution invites the obvious objection: a larger image needs a larger receptive field, so the
cost of a small kernel may grow with the image. PCAD holds the full ImageNet-1k (`~/datasets/imagenet_hf`, packed by the
Winograd-FPGA repo's `prep_imagenet_hf.sh`), so the same images can be had at two resolutions. (Recommended 2026-12-11; the user
chose the data, the nets and the seeds.)

## Design (2026-12-11, before any number)

- Data: Tiny ImageNet's 200 classes (its `wnids.txt`) rebuilt from full-resolution ImageNet by
  `scripts/phase16/export_imagenet200.py`: 500 training images per class drawn once (seed 0) from ImageNet's train split, ImageNet's
  50 val images per class as the test set (10 000), each image resized and center-cropped to a square (shorter side to s,
  bicubic) at s = 64 and 128 in one pass. The two arms see the same images and differ in resolution alone; the data budget is
  Tiny ImageNet's (100k / 10k), and the 64 px arm checks the export against Tiny ImageNet. Tiny's layout, so `ml/data.py` loads it
  unchanged; `PCAD_DATASET_ROOT` picks the arm's tree, and `resolution.py` asserts that each run read its own.
- Nets (`ml/model_registrations.py:RESOLUTION_NETS`): AlexNet GAP + BN at 11-5-3 / 3x3 / 2x2 and FC + Dropout + BN at 3x3 / 2x2
  (the kernel-cost paper: the GAP cost is capacity, the FC cost the kernel's), the stride-1 two-per-stage 3x3 / 2x2 bodies (the
  recovery paper: 2x2 overtakes 3x3 there). The 128 px arm runs the same ctors as `_in128` cells (GAP, or the FC head's adaptive
  6x6 pool): only the map side doubles.
- Recipe: Phase 11's, untouched (pad-4 crop + flip + AutoAugment at the image size, 500 + 50 epochs); `phase_16_resolution_in128`
  differs from the 64 px file in `data.img_size` alone (`tests/test_config.py`).
- Cost (from `sacct`): at 64 px a run costs what it did in Phases 11 / 13 (~5–6 h, 4.7 h for the stride-1 nets); at 128 px ~4× the
  compute, the stride-1 nets ~17–20 h (tupi's 24 h limit, requeue and resume). Seed 42: 14 runs, ~135–190 GPU-h; seeds 43 / 44
  ~270–380 GPU-h. Two `--smoke` jobs (a stride-1 net at 128 px, a net at 64 px) first, for the epoch time and the 128 px
  FP32 → QAT → INT8 path.

## Rule (fixed before any number)

Contrasts (B − A, FP32 and INT8 test top-1): GAP 3x3 → 2x2, GAP 11-5-3 → 3x3, FC 3x3 → 2x2, two-per-stage 3x3 → 2x2. Read at 3
seeds on both sides (`scripts/phase16/resolution.py`, `verdict.csv`): the contrast **holds at 128 px** if its 3-seed mean has the
sign it has at 64 px and is past the band of its 3-seed mean (the 2√2·SD band of its two nets / √3); it **changes with the
resolution** if |d128 − d64| is past the two bands in quadrature. The 64 px arm against Tiny ImageNet (Phases 11 / 13) is a check
of the export only, not a rule.

## Log

- 2026-12-11: export, `_in128` cells, yamls, analysis and tests written (`tests/test_phase16.py`, `tests/test_config.py`,
  `tests/test_registry.py`); nothing on PCAD yet.
- 2026-12-11: export 844516 (shared, 4 h 15) done; both smokes (844574 at 128 px, 844575 at 64 px) failed in epoch 1:
  `ValueError: Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK`. Pillow copied each source JPEG's ICC profile
  (`im.info`) into the PNG through `convert` / `ImageOps.fit`, and some are past what it reads back. The chain stopped before
  queueing the seed-42 runs.
- 2026-12-12: `save(..., icc_profile=None)` (`tests/test_phase16.py` packs JPEGs with a profile). The pixels are byte-identical
  with or without the chunk (Pillow 12.2.0, no colour management on read), so the images and the Design are unchanged; the
  trees were deleted and re-exported, and `~/phase16_chain.sh` restarted on the new export.
- 2026-12-12 / 13: re-export 844681 done (3 h 56). Smoke 64 px (844741) COMPLETED in 12:40, FP32 -> QAT -> INT8. Smoke 128 px
  (844740, stride-1 `k3x3stacked_in128`) hit QOS short's 4 h: one FP32 and one QAT epoch ran (QAT epoch 3:38), then it spent
  >= 3.6 h after QAT (QAT eval, INT8 convert, the qnnpack INT8 val + test evaluation on CPU) and was killed; the same net at 64
  px took 31 min there (job 834631), so at 128 px that stage is >= 7x, not 4x. The chain stopped on the TIMEOUT.
  `train.sbatch`'s USR1 trap waits for the child, which only stops at an epoch's end: a wall-clock limit inside the INT8 stage
  ends as TIMEOUT with no requeue, and a resubmit then only re-evaluates.
- 2026-12-13 09:22 (user: "coloque todas as runs possíveis para rodar"): the 14 seed-42 runs submitted by hand, not through the
  chain. 128 px 844789-844795 on `tupi_4090` (QOS normal, 24 h; 5 started at once, 2 wait on the 5-running cap); 64 px
  844796-844802 on `tupi_4090_short` (QOS short, its own 10-running cap; ~5 h = at most one requeue), then `scontrol update
  Partition=tupi,beagle MinMemoryNode=16384` (844796 started on beagle). Watch the 128 px stride-1 runs (~21 h+ with the INT8
  stage): one that times out inside INT8 is resubmitted. Seeds 43 / 44 wait for seed 42 (user).
- 2026-12-13 17:08: 1 of 14 done (`k11-5-3_..._map16_gap_bn_in128`, FP32 -> QAT -> INT8). Running: four 128 px nets
  (844789, 844790, 844792, 844793, 7 h 40 of 24 h) and two 64 px (844798 on tupi3, 844799 on beagle). Pending: 128 px 844794 /
  844795 (Priority) and 64 px 844796 / 844797 / 844800-844802. Nothing synced yet.
- 2026-12-13 (later): `phase_16_resolution_in{64,128}_seed{43,44}.yaml` written (tests/test_config.py: only the seed differs).
  Submitted once seed 42's 14 runs are in and `scripts.phase16.resolution` reads them (user).
- 2026-12-14 16:00: 12 of 14 done (all seven 64 px, five 128 px). 844794 (`k3x3_..._map16_fcdrop_bn_in128`) running on tupi6;
  844795 (`k3x3_..._map16_gap_bn_in128`) sat behind the QOS-short Phase 14 arms (sprio: short 30000, normal 300) while beagle
  was idle, so it was moved there (`scontrol update Partition=tupi,beagle MinMemoryNode=16384`, user's OK; started on beagle
  at once). Nothing synced yet.
- 2026-12-15: 13 of 14 seed-42 runs synced (844795, `k3x3_..._gap_bn_in128`, still running) + the two aggregates;
  `scripts.phase16.resolution` run (first `results/phase_16_resolution/`, figure 01). One seed, no rule read: FC 3x3 -> 2x2
  -4.67 pp at 64 px, -4.61 at 128; two per stage 3x3 -> 2x2 +1.15 / +0.60; GAP 3x3 -> 2x2 -1.25 at 64 (128 waits for 844795).
  Not in the slides (user, 2026-12-15).
- 2026-12-16: 844795 done; seed 42 complete (14/14), synced, `scripts.phase16.resolution` rerun. One seed, no rule read:
  GAP 3x3 -> 2x2 -1.25 pp at 64 px, **-3.10 at 128**; original -> 3x3 +2.09 / +1.65; FC 3x3 -> 2x2 -4.67 / -4.61; two per stage
  3x3 -> 2x2 +1.15 / +0.60 (FP32). Seeds 43 / 44 not submitted: they wait for the user's OK.
- 2026-12-16 (user: "pode submeter tudo. Na dúvida é melhor rodar e ter do que esperar"): seeds 43 / 44 submitted (PCAD at
  6d15091, dry-runs first). 64 px: 845564-845577 on `tupi_4090_short` (QOS short, 4 h wall with requeue), then `scontrol
  update Partition=tupi,beagle MinMemoryNode=16384` as seed 42. 128 px (QOS normal, 24 h: the INT8 stage alone is near QOS
  short's 4 h): the 14 lines interleaved with wave 2's 18 in `~/queue_wave2_normal.txt`, whose feeder (QOS=normal, MAX=8)
  submits them as slots free. Short jobs outrank normal ones (sprio 30000 vs 300), so the normal queue (KD GAP, the no-LS
  teacher, wave 2 seeds, these 128 px) waits for the short jobs to drain.
- 2026-12-19 (sync): 64 px seeds 43 / 44, 13 of 14 in (845572, `k3x3stacked_..._in64` seed 44, hit its 4 h wall inside the INT8
  test on beagle; resubmitted as 846384 on `tupi_4090_short`, tupi only: a re-evaluation). `scripts.phase16.resolution` rerun.
  64 px at 3 seeds (two per stage at 2), FP32 mean difference [band of 3-seed means]: GAP 3x3 -> 2x2 -1.79 [0.68],
  original -> 3x3 +2.42 [0.66], FC 3x3 -> 2x2 -4.52 [0.23], two per stage 3x3 -> 2x2 +1.51 [0.87]. 128 px still at seed 42 only
  (its seeds in `~/queue_wave2_normal.txt`): the rule waits for them.
- 2026-12-23 (sync): **846384 evaluated on the wrong dataset.** It was resubmitted (2026-12-19) without `PCAD_DATASET_ROOT`, so
  `k3x3stacked_..._in64` seed 44 was scored on Kaggle's Tiny ImageNet (35.72 FP32) and not on `imagenet200_64`; `resolution.py`'s
  dataset assertion caught it. FP32 and QAT were trained by 845572 on the right data (`provenance_history`), so only the
  evaluation is redone: **847085**, same command with `PCAD_DATASET_ROOT=$HOME/datasets/imagenet200_64`. The wrong copy was not
  kept on the laptop; PCAD's is overwritten by 847085 (its aggregate row too: check it on the next sync). The other 26 runs of
  this sync read the right dataset, and every Phase 16 line left in `~/queue_wave2_normal.txt` sets the variable. 64 px therefore
  stays at 13 of 14, 128 px at seed 42 only.
- 2026-12-24 (sync): 847085 is in and read `imagenet200_64`: `k3x3stacked_..._in64` seed 44 is 62.09 FP32 / 62.45 INT8. 64 px is
  complete, 7 nets x 3 seeds. Two per stage 3x3 -> 2x2 at 3 seeds: +1.44 [0.64] FP32 / +1.18 [0.67] INT8 (it was +1.51 [0.87] FP32 at
  two); the other contrasts did not move. 128 px still at seed 42 only: the rule waits. Its 14 seed runs stay in QOS normal (846428
  in Slurm, 13 in `~/queue_wave2_normal.txt`), because their INT8 stage alone is near QOS short's 4 h.

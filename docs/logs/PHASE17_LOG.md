# Phase 17 — width scaling (`phase_17_width_scaling`)

An extra study, kept apart from Phase 11 like Phases 13–16: Phase 11's recipe, layout and nets, only the width changes; no
Phase 11 yaml, figure, table or log reads these runs. Yamls `configs/experiments/phase_17_width_scaling{,_seed43,_seed44}.yaml`;
analysis `scripts/phase17/width_scaling.py` -> `results/phase_17_width_scaling/`, figure
`results/figures_generated/phase_17_width_scaling/01_width_scaling.png`.

## Why (2026-12-16)

The user's question: inside one architecture, is there a clear relation between MACs and accuracy? Phase 11's width controls
(`phase_11_kernel_controls`, AlexNet 64px layout: conv1 stride 2, two 2x2 pools, GAP + BN, 3 seeds each) put 2x2 and 3x3 at
equal MACs on one line: 75M 52.58 (2x2) / 52.59 (3x3 at width 2/3), 167M 53.83 (2x2 at 1.5) / 53.81 (3x3), ~1.07 pp per
doubling of MACs -- along the width axis the kernel is only a point on the MACs axis. The layout's other designs fall far from
that line at their MACs: the alternating 3-2 +1.27 pp (120M), the 11x11 conv1 + 2x2 body +2.94 (98M), both 3 seeds; past 167M
(the original 11-5-3-3-3, 5x5, the stacked bodies) the line would have to be extrapolated. With an FC head the relation breaks
(Phase 11's `kernel_controls_fc`: 2x2 widened to 3x3's conv MACs 48.02 vs 50.68). Two levels make a line by construction.

## Design (2026-12-16, user: the full option, 3 seeds from the start; rule fixed before any number)

A ladder x1.5 in width (x2.25 in MACs), so 3x3 at width w and 2x2 at 1.5w share the MACs of every level (measured, 64 px):

| level | 3x3 | 2x2 | alternating 3-2 |
|---|---|---|---|
| 33M | w44 (4/9) 32.9M | w67 33.5M | w67 54.0M |
| 75M | w67 (Phase 11) | w100 (Phase 11) | w100 120.2M (Phase 11) |
| 167M | w100 (Phase 11) | w150 (Phase 11) | w150 268.7M |
| 375M | w150 374.9M | w225 374.3M | |
| 840M | w225 841.0M | w338 (27/8) 840.1M | |

8 new cells (`ml/model_registrations.py`, the controls loop) x seeds 42 / 43 / 44 = 24 runs, ~1.5-7 h each on a 4090. The curve
runs 33M -> 840M and covers every design of the layout without extrapolation (5x5 464M, 3x3 stacked 451M).

Analysis: the cells are picked by `CELL_FACTORS` (the layout), read from phase_11_*, phase_13_*, phase_17_*. The width curve =
linear in log(MACs) between the level means (both kernels' means at a level), never extrapolated. Designs: the alternating 3-2 at
its three widths and 2-3 (phase_13_mixed_kernels), conv1 11x11 + 2x2 / + 3x3, the original 11-5-3-3-3, 5x5, two 2x2 / 3x3 per
stage (seeds 43 / 44 of these two queued in phase_11_stacked_seed43/44).

Rule. Band = 0.8 pp (AlexNet + BN's single-run difference floor, PHASE11_LOG) / sqrt(n); at 3 seeds 0.46 pp.
- The kernel vanishes at equal MACs at a level if |2x2 - 3x3| <= its band (0.46 at 3 + 3 seeds); "a single curve" if it does
  at all five levels.
- A design buys more (less) per MAC than width if its mean - the curve at its MACs is past +band (-band).
- The alternating 3-2 is "a curve above" if it is past +band at all three widths; above at some only = says where it stops.
- Saturation is descriptive: the gain per doubling of MACs, level to level (75M -> 167M: 1.07 pp).
FP32 test top-1 is the reading; INT8 in the tables (|INT8 - FP32| <= 0.5 pp in this layout, Phase 11 finding 5).

- 2026-12-16: first run of `scripts.phase17.width_scaling` on the existing runs (no phase_17 run yet): the two Phase 11 levels
  (75M d = -0.01, 167M +0.02 pp: both collapse), the alternating 3-2 +1.27 and the 11x11 conv1 + 2x2 +2.94 above the curve,
  the five designs past 167M "fora da curva" until the 375M / 840M levels land.
- 2026-12-23 (sync): 1 of 24 in, 3x3 at w44 (33M) seed 42: 49.09 FP32 / 48.85 INT8. One seed, one kernel at the level: no rule
  read. Descriptive: 33M -> 75M gives 3.01 pp per doubling of MACs against 1.07 from 75M to 167M. The alternating 2-3
  (`phase_13_mixed_kernels`, 3 seeds, 122M) falls **below** the width curve (-0.76, band 0.46), the 3-2 above it (+1.27).
- 2026-12-24 (sync): 12 of 24 in (7 at seed 42, 5 at seed 43). Not final: only 75M and 167M have 3 seeds of both kernels.
  - Equal MACs, 2x2 - 3x3 in FP32 [band]: 33M -0.03 [0.57, 2 seeds], 375M -0.28 [0.57, 2 seeds], 840M -0.66 [0.80, 1 seed]; with 75M
    -0.01 and 167M +0.02 [0.46], all five levels collapse so far. 840M in INT8 is -1.28, past its band, at one seed.
  - Gain per doubling of MACs: 33M -> 75M +3.26 pp, 75M -> 167M +1.07, 167M -> 375M -0.28, 375M -> 840M -0.30. Width seems to stop
    paying past 167M (level means 53.82, 53.49, 53.14).
  - Alternating 3-2: above the curve at all three widths, +1.03 (w67) and +1.14 (w150) at one seed [0.80], +1.27 at three [0.46].
  - The designs past 167M now have a curve to be read against (its 375M / 840M ends are at 2 and 1 seeds): two 2x2 per stage +3.51 and
    two 3x3 +2.46 (one seed) above; 11x11 conv1 + 3x3 on it (+0.37); the original 11-5-3-3-3 -0.60 and 5x5 -4.14 below.
  - 846548 (3x3 w225, seed 42) hit QOS short's 4 h inside the INT8 stage, after 500 + 50 epochs: 847300 re-evaluates it. 846859 (2x2 w225,
    seed 43) got USR1 in the same stage, finished with a complete summary and was requeued anyway: cancelled.
- 2026-12-25 (sync): 16 of 24 in (7 at seed 42, 8 at seed 43, 1 at seed 44). Still not final: 33M, 375M and 840M lack seeds.
  - Equal MACs, 2x2 - 3x3 in FP32 [band]: 33M -0.03 [0.57], 75M -0.01 [0.46], 167M +0.02 [0.46], 375M -0.17 [0.52], 840M -0.40 [0.69, 3x3 at
    one seed]: all five collapse. INT8 at 840M is -0.98, past its band (-1.28 yesterday), and still rests on that one 3x3 seed.
  - Gain per doubling of MACs: +3.26, +1.07, -0.33, -0.14 pp (level means 48.81, 52.58, 53.82, 53.44, 53.27).
  - Alternating 3-2 above the curve at all three widths: +1.21 (w67, 2 seeds) [0.57], +1.27 (w100, 3 seeds) [0.46], +1.09 (w150, 2 seeds) [0.57].
  - Seed 44's 3x3 w225 (847166) hit QOS short's 4 h at QAT epoch 35 and was not requeued: Slurm's USR1 most likely came after the FP32 fit's
    stop check and before the QAT trainer existed, so it marked the finished trainer and was lost. Resubmitted (847405), it resumes
    there. 847079 (3x3 w150, seed 44) finished with a complete summary and was requeued anyway: cancelled.

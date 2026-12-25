# Summary

Results after implementing phases 1–4, 6, 8, and 9. **Most baselines (MobileNetV2, ResNet18, VGGStyle) show superior accuracy to pure AlexNet models, but Phase 2–4 AlexNet variants achieve competitive accuracy at 100–1000× smaller model sizes.** Phase 4's final hybrid architectures push AlexNet-family accuracy past 49% for the first time — within 3pp of VGGStyle — while Phase 9 shows a single residual bypass, with zero added parameters, now *exceeds* that hybrid's own FP32 gain outright (see Phase 9 below; corrected 2026-08-29 after a `Trainer.fit()` checkpoint-restore bug, `ml/trainer.py`). Phase 7 detection has completed a valid retrain (anchor-recall bug fixed) across all 3 backbones — see the Phase 7 section below; segmentation has also completed PCAD runs for all 3 backbones, not yet analyzed. Phase 8 (does local self-attention match small-kernel CNNs?) has results in for all 7 models — see the Phase 8 section below. Phase 5 is this document plus `results/phase_5_cross_phase_analysis/`. **A cross-phase synthesis (2026-10-30, with what is and is not established) follows the size note below; Phase 11's one-recipe contrasts are the evidence to trust there, and under that recipe Fire, FireBypass and the Phase 4 hybrids land within 1.5 pp of each other.**

>**Size convention (corrected 2026-09-02).** All `Size (MB)` figures are **weights only**
>(the serialized `model_state_dict`). They previously reported the raw `{model}_best.pth`
>training checkpoint, which also carries AdamW's two momentum buffers — ~3x the model — while
>the INT8 column was already weights-only, so every FP32-vs-INT8 size claim was inflated ~3x
>(recorded ~11.9x compression where the true FP32->INT8 ratio is ~4x). Fixed in
>`ml/reporting.py`; data backfilled by `7c2a46d3:scripts/oneoff/backfill_model_size.py`. Accuracies, params
>and MACs are unaffected, and no ranking changed.

---

## Cross-phase synthesis (2026-10-31; Phase 11 complete, 166 runs; Phase 12 complete, 39 runs)

What the project supports so far, strongest evidence first. **Phases 11-13 are the only phases run under one recipe** (500 epochs,
no early stopping, SGD, one augmentation, the literature's INT8, reported on Tiny ImageNet's official val split as the test set;
every value and its reference in `docs/plans/PROTOCOL.tex`), with a seed noise floor measured per regime: ±0.8 pp FP32 for AlexNet
+ BN, ±0.8 pp without BN, ±0.8 pp for VGG16 + BN. Their contrasts are the ones to trust. The Phase 1-4 and 9 numbers in the
sections below come from earlier protocols (early stopping, BN / geometry / head differences between the compared models, see
`docs/logs/PHASE11_LOG.md` 2026-09-24): compare models within a phase, not across phases.

### Phase 11: one factor at a time (median B − A over matched pairs of the design, seed 42)

| A → B | Pairs | Δ FP32 (pp) | 95% CI | B above A | Δ INT8 (pp) | MACs | Params |
|---|---|---|---|---|---|---|---|
| Kernel 11-5-3-3-3 → 3×3 | 9 | −1.5 | [−3.3, +0.7] | 2/9 | −0.8 | −25% | −1% |
| Kernel 3×3 → 2×2 | 13 | −2.5 | [−3.7, −1.1] | 2/13 | −1.7 | −54% | −20% |
| Kernel 11-5-3-3-3 → 2×2 | 9 | −4.7 | [−6.5, −0.7] | 0/9 | −5.1 | −56% | −5% |
| Kernel 3×3 → alternating 3-2 | 12 | 0.0 | [−0.7, +0.5] | 6/12 | +0.1 | −24% | −6% |
| 3×3 → two 3×3 per stage (stacked) | 2 | +5.3 | [+2.4, +8.1] | 2/2 | +5.4 | +148% | +65% |
| 2×2 → two 2×2 per stage (stacked) | 2 | +8.0 | [+4.9, +11.2] | 2/2 | +8.2 | +133% | +62% |
| conv1 2×2 → 11×11, 2×2 body | 2 | +3.7 | [+3.3, +4.1] | 2/2 | +3.9 | +24% | +1% |
| conv1 3×3 → 11×11, 3×3 body | 2 | +1.3 | [+1.0, +1.6] | 2/2 | +1.4 | +12% | 0% |
| Head FC + Dropout → GAP | 19 | +2.1 | [+0.3, +5.4] | 15/19 | +1.4 | −25% | −96% |
| BatchNorm no → yes | 8 | +5.2 | [+3.5, +7.6] | 8/8 | +3.8 | 0% | 0% |
| conv1 stride 4 → 2 | 8 | +9.7 | [+8.1, +12.4] | 8/8 | +9.0 | +202% | +50% |
| 3 max-pools 3×3 → 2 max-pools 2×2 | 8 | +0.8 | [−1.3, +2.7] | 4/8 | +2.6 | +57% | +88% |
| Dropout 0 → 0.5 (FC head only) | 6 | +4.9 | [+0.2, +5.6] | 5/6 | +6.7 | 0% | 0% |
| ImageNet pretraining | 4 | +4.1 | [+1.4, +7.9] | 4/4 | +5.7 | 0% | 0% |

Source: `results/phase_11_kernel_size_comparison/factorial_pair_summary.csv`, figure 11. A pair is two nets equal in every other
factor; pairs pool the kernel / head / BN / geometry cells that exist in the design. INT8 contrasts in the FC + Dropout, no-BN
regime carry a ±4.4 pp band, and an early-best net's INT8 is QAT's extra training (finding 5): read those with the rings of
figures 02, 11, 14 and 16.

1. **Restricting the kernel costs little, and what it costs is compute.** 11-5-3-3-3 → 3×3 loses ~1.5 pp (the CI includes zero)
   for −25% MACs; 3×3 → 2×2 loses another ~2.5 pp (CI excludes zero) for −54% MACs; alternating 3-2 equals 3×3 at −24% MACs. The
   width-matched controls (`phase_11_kernel_controls`, GAP + BN) remove the 2×2 deficit: a 2×2 net widened to 3×3's MACs reaches
   53.83% (3 seeds) against 3×3's 53.81% (3 seeds), and a 3×3 net narrowed to 2×2's MACs 52.59% (3 seeds) against 2×2's 52.58%
   (3 seeds), figure 26. The other direction does not buy accuracy: 5×5 in every conv (464M MACs, 2.8× 3×3's) reaches 49.25%
   (3 seeds, 49.16-49.36), 4.6 pp under 3×3 -- MACs pay off as width, not as kernel size. Only with an FC + Dropout head does the 5×5
   pay (52.14%, 1 seed, above 3×3 FC 50.75% and level with 11-5-3-3-3 FC 52.23%). With FC + Dropout + BN the width control does
   **not** remove the 2×2 deficit (`phase_11_kernel_controls_fc`, 2026-11-16; only the convs' MACs match, the FC head grows with the
   width): 2×2 widened to 3×3's conv MACs 48.02% (3 seeds, 47.85-48.26) against 3×3's 50.75% (1 seed) -- -2.73 pp with more
   params (76 vs 58 M) and total MACs (241 vs 223 M); 3×3 narrowed 47.55% (3 seeds, 47.39-47.64) against 2×2's 45.68% (1 seed) --
   +1.87 pp with fewer params (44 vs 56 M). With FC the 2×2 loss is the kernel, not capacity (widening recovers 2.3 of its 5.1 pp). In VGG16 + GAP + BN the all-2×2 net costs 2.4 pp
   (56.84 vs 59.27%, 3 seeds each); a single 2×2 block costs nothing measurable except in block 4 (3 seeds per pattern: block
   1 / 2 / 3 / 5 59.54 / 59.34 / 59.05 / 59.18%, block 4 58.56%, −0.71 pp, below its 3×3 twin at all three seeds) (figure 24).
2. **Kernel size is a second-order factor.** conv1 stride, BatchNorm, Dropout and pretraining move accuracy by 4-10 pp, the kernel
   by 1.5-2.5 pp. The original-AlexNet baseline's 35.5% is mostly its 1×1 final map at 64 px (the same net, kernels and recipe reach
   44.0% at the 64px layout and 49.5% with the input enlarged to 224): 8.5-14 pp that belong to the geometry, not to AlexNet.
   Figures draw both references (`docs/logs/PHASE11_LOG.md` "Baseline reference lines"). A kernel contrast's own reference is
   always the 11-5-3-3-3 of the same cell.
3. **A small-kernel body gets the loss back.** Two small convs per stage add +5.3 (3×3) / +8.0 pp (2×2) for +130-150% MACs; at GAP
   + BN the stacked 2×2 net (57.3%) is ahead of the stacked 3×3 (55.9%) at less than half its MACs (one seed each). AlexNet's
   11×11 conv1 in front of a 2×2 body reaches 55.93% at GAP + BN (3 seeds, 98M MACs), above the all-3×3 net (53.81%, 167M); conv1
   has stride 2, outside a Winograd transform anyway. ResNet-18: 3×3 → 2×2 costs 1.0 pp FP32 (−0.66 / −0.70 / −1.68 over
   seeds 42-44); seed 42: 2×2 blocks behind the 7×7 stem lose nothing (+1.0 pp vs 7-3), the all-2×2 net's −2.6 pp is the stem's, and a ResNet-C deep stem adds +3.3 / +3.9 pp (3×3 / 2×2).
4. **Compensation under one recipe (`families`, 19 nets, seed 42), FP32 / INT8.** TinyMobileNetV2 57.96 / 58.00 (969M MACs),
   AlexNetSmallKernelWithBN 57.20, AlexNetResidual 55.96, AlexNetFinalBottleneckResidual 55.83 / 55.63 (0.57M params, 54M MACs),
   AlexNetFireBypass 55.19 / 55.27 (0.52M, 178M), FinalFireResidual 54.96, Factorized 54.85, Fire 54.57, VGGStyle 54.53,
   FinalBottleneckFire 54.40, Bottleneck 53.71 / 53.57 (0.38M, 40M MACs); the depthwise / grouped nets come last (TinyHybridNet
   48.36, MobileNetV2 from scratch 47.83, DepthwiseSep 46.53, GroupConv 46.12, FinalDepthwiseFire 45.76). Fire, FireBypass and the
   Fire / Bottleneck hybrids now sit within 1.5 pp of each other, against ~6 pp between Fire and FireBypass / FinalFireResidual
   in the earlier protocols (finding 12). Seeds 43 / 44 of Fire, FireBypass and FinalBottleneckResidual (`phase_13_families_seed43/44`):
   the bypass is a small real gain, +0.74 pp FP32 / +0.80 INT8 (3 of 3 positive), and FinalBottleneckResidual stays ahead
   (55.93 / 55.82 vs FireBypass 55.39 / 55.30, Fire 54.66 / 54.50, 3-seed means; PHASE13_LOG "2026-12-06").
5. **INT8 is robust, and the big "INT8 gains" are not quantization.** 26 of 166 runs reach their best FP32 epoch before 80% of the
   budget (most no-BN FC + Dropout cells, 4 of the 6 pretrained nets, both ResNet-18 seed 43 runs and the 2×2 seed 44); QAT starts there from an un-annealed
   checkpoint and gains up to +6 pp from its extra training. Everywhere else |INT8 − FP32| stays within ~±0.5 pp (the 18
   non-pretrained families lose at most 0.23 pp) and shows no dependence on kernel size (Spearman ρ = +0.06 between a net's worst
   activation outlier ratio and its INT8 change, over the 66 runs without the early-best flag, figure 16). One exception to watch: pretrained MobileNetV2's INT8 disagrees with its own
   QAT model on 10-14% of test images in all 3 of its runs (one recipe, fine-tuned at lr 1e-3 / 1e-4; the scratch twin 6%), tripping
   the 0.90 agreement guard, while INT8 − QAT stays ≤ 0.34 pp. Fine-tuned (Phase 12, QAT 10 epochs at 1/100 of the lr) it is also the
   one net that loses in INT8: −1.49 / −1.16 pp FP32 → INT8 at lr 1e-4 / 1e-3, nearly all in QAT itself (−1.15 / −1.25); the other
   173 non-early-best runs of Phases 11-12 stay within −0.40 / +0.76 pp (median +0.04 over all 174). The only pretrained depthwise
   net. Its QAT validation is already ~1 pp under FP32 at QAT epoch 1 (62.76 → 61.82, 53.25 → 51.54) and stays flat for the 10
   epochs: QAT at 1/100 of the lr does not train the quantization error away. Recipe kept as is (user, 2026-10-30). Why (2026-11-30,
   `scripts/phase12/mobilenetv2_int8.py`, PHASE11_LOG): not the functional GAP (requantized, the agreement does not move); from block 8
   the pretrained runs' activations use 2-7 INT8 steps vs 10-27 in the scratch twin -- per-tensor scales stretched by rare peaks, so the
   one-step QAT / INT8 rounding differences add up with depth (the INT8 logits differ from the QAT ones by 15-16 % of their RMS, vs 9 % for the from-scratch twin). The ImageNet weights bring the peaks.
   Tested (2026-12-01, PHASE11_LOG "QAT with clipped activation ranges: result"): the QAT redone with each activation's range from
   the 99.99th (or 99.9th) percentile instead of the max, same FP32, recipe and seed, passes the guard in all 3 (0.939-0.962;
   0.956-0.974 at p99.9) with INT8 at or above the original (61.23 / 62.15 / 52.10 vs 60.56 / 61.52 / 50.98); the scratch twin is
   unchanged (47.92). Blocks 8-14 now use 3-5x more steps and the logits' difference falls to 5-7 %. Decided (user, 2026-12-01):
   the canonical runs stay the originals (one QAT recipe for every net); the clipped QAT is a separate test.
6. **It holds under another lr and another dataset (Phase 12).** At lr ×0.5 and ×2 the AlexNet order 3×3 > 11-5-3-3-3 > 2×2 stays
   (52.27 / 52.15 / 51.57 and 54.22 / 53.89 / 53.22, one seed each). On CIFAR-100 (3 seeds) AlexNet alternating 63.42 ≈ 3×3 63.34 >
   11-5-3-3-3 63.00 > 2×2 62.09, VGG16 3×3 71.08 ≈ alternating 70.99 > 2×2 70.31: Kendall's τ against the Tiny ImageNet order is
   +1.00 for both families (Phase 12 figure 05). 3×3 → 2×2 costs 0.7-2.4 pp in every scenario and ~0 at equal MACs (Phase 12
   figure 04). Fine-tuning the pretrained AlexNet at 224 px: 62.23 / 63.13 at lr 1e-3 and 60.50 / 60.58 at 1e-4, against 53.42 FP32
   when the one recipe's lr 0.01 trains it (best epoch 10). At 64 px, lr 1e-3 beats 1e-4 for every net (FP32: AlexNet 64px
   layout 56.33 vs 53.26, original layout 40.94 vs 35.57, ResNet-18 57.42 vs 51.34, MobileNetV2 62.68 vs 52.47, VGG16 67.27 vs
   62.87) and lr 0.01 (51.89 / 36.82 / 49.66 / 56.43 / 61.38). Fine-tuned, pretraining is worth +5.5 to +14.9 pp over the
   scratch twin, more than the +4.1 of the factor table, which lr 0.01 measures (Phase 12 figure 02). 4 of the 5 lr 1e-3 runs peak
   before 80% of their 100 epochs (early best: read their INT8 with the ring).
7. **The most accurate nets are almost all Winograd-eligible.** Share of effective MACs in stride-1, dense 2×2 / 3×3 convs
   (figure 30, layer geometry only, no tiling): VGG16 98-100%, the 64px small-kernel AlexNets ~98%, large conv1 + 2×2 body 75%, the
   original-kernel AlexNets 33-57%, MobileNetV2 0%. The INT8 accuracy front is all VGG16 at ≥ 98%.

### Hardware and other tasks

8. **Phase 6 (RTX 4090): kernel size alone does not predict Winograd friendliness.** Acceleration needs dense (`groups=1`) stride-1
   3×3 convs: depthwise nets (MobileNetV2, DepthwiseSep) get none. 3×3 is systematically faster than 5×5 (Wilcoxon p = 4.7e-10),
   but the stricter 1.8×-margin criterion holds in only 31% of layer groups (bar: 60%), so H1 is PARTIAL. FP32 latency ranks nets like
   INT8 latency (ρ = 0.9999). conv1 has stride 2 in every 64px cell, so restricting its kernel buys no eligibility.
9. **Winograd-FPGA numerics (Phase 14, on Phase 11's one recipe): the transform size, not the kernel, sets the accuracy cost of the
   accelerator.** Packed `qat_wino` arms at the iso-DSP point, arm − FP32 on the test set, median over 16 networks (48 of 48 arms,
   2026-11-09; `docs/logs/PHASE14_LOG.md`, `results/phase_14_winograd_numerics/medians.csv`): F(2,3) −0.16 pp (−0.69..+3.79),
   F(4,3) −6.30 (−8.57..+0.47), F(6,3) −40.09 (−59.84..−10.48). F(6,3) is not a uniform drop: the plain-conv deep nets (VGG, WRN,
   ResNet-18, `vgg_style`) fall to chance (< 1 %), RepVGG-A0 keeps 4.2 %, the AlexNet-class nets 11-28 % and GoogLeNet 48.5 %. Not a pipeline bug: the
   observers, calibrated on the Winograd net's own activations, are inflated by the compounded error until almost no signal crosses
   the net (`scripts/phase14/f63_collapse.py` on `resnet18_fpga`, `vgg13_fpga`, `googlenet_fpga`). It compounds where F(6,3) convs
   follow one another (resnet18, vgg13); GoogLeNet puts an exact 1x1 before each, which shrinks the error, and F(6,3) on every second
   conv stops it in the other two at epoch 0 (PHASE14_LOG 2026-11-24, `f63_probe_summary.csv`) and after QAT too: the `every2` arm
   (`phase_14_winograd_f63_every2_pack`, analytic scales, one seed) reaches 44.51 % on `resnet18_fpga` and 46.17 % on `vgg13_fpga`
   (all-F63 0.56 / 0.48, `f63c` 54.66 / 53.78, FP32 59.22 / 58.37; PHASE14_LOG 2026-11-28) -- it also halves the F(6,3) convs, so
   it does not separate "chained" from "how many". The `firsthalf` arm (`phase_14_winograd_f63_firsthalf_pack`, the same count in a row:
   the first ceil(n/2) eligible convs, one seed) reaches 50.90 / 51.02 %, 6.39 / 4.85 pp above every2 (PHASE14_LOG 2026-11-29): half the
   convs in F(6,3) in a row neither collapses nor costs more than alternated, so the collapse needs F(6,3) on all of them; the arm also
   puts every F(6,3) conv early. Seven more placement masks (2026-11-30, 14 runs, one seed each; `placement.csv`, figure 02) show
   that **count and position both matter**: the same count in a row at the end gives 38.65 / 48.97 % (resnet18 12.25 pp under the
   start; vgg13 2.05, borderline at +-2), the last stage alone 52.29 / 56.92, every third conv 53.60 / 51.41 (9.1 / 5.2 pp above
   every2); all but the last stage gives 46.17 on resnet18 but 4.00 on vgg13 (8 of 10 convs; it leaves chance late, unlike all-F63).
   F(2,3) in firsthalf's other convs (51.21 / 50.00) and F(4,3) on one half only (55.12-57.60; all-F43 55.26 / 53.87) show no
   resolvable position or mixing effect (PHASE14_LOG 2026-11-30). Why the end costs more (12 probes, PHASE14_LOG "probes in"): not the
   map size (maps x2 move the late convs' error 4-11 %); the late, many-channel convs err more on their own (median 0.18 / 0.21 vs
   0.14 / 0.13, up to 0.54 / 0.44) and QAT removes a quarter of it vs half early; what is left costs 7.5 / 6.7 pp late vs ~0 early
   (against the same trained net run exact). Seeds 43 / 44 of the halves, end to end (2026-12-01, PHASE14_LOG "seeds in"):
   resnet18 firsthalf 50.66 (50.20-50.90) vs lasthalf 37.01 (33.21-39.18), last - first -11.0 / -12.3 / -17.7 = **the second
   half costs more** (3 of 3, mean -13.65); vgg13 50.03 vs 48.97, -0.5 / -0.6 / -2.1 = a position effect under 2 pp (3 of 3,
   mean -1.07; seed 42 was the largest). The netlist's
   calibrated shifts (`f63c`) remove the
   starvation: at epoch 0 (first 1000 test images, no QAT; ranges over machines and seeds) `resnet18_fpga` 0.3-0.6 -> 23.5-24.4 %,
   `vgg13_fpga` 0.1-0.8 -> 16.4 %, `googlenet_fpga` 0.2-0.3 -> 38.1-38.4 %; the `f63c` QAT arm on
   `resnet18_fpga` (`phase_14_winograd_f63c_pack`, 50 of 50 epochs, one seed) reaches 54.66 % (F63 default 0.56, F43 55.26, F23 59.00, FP32
   59.22): the collapse is the worst-case scales, while the larger tile still costs (−4.56 pp vs −0.22 F23 / −3.96 F43, F43 on default scales). On all 16 nets (2026-11-22, `phase_14_winograd_{f43c,f63c}_pack`, one seed each) the calibrated arms give median −0.83 pp for F(4,3) (−1.54..+3.19) and −4.58 for F(6,3) (−6.60..+0.28), beating the analytic scales on 16 of 16 nets; no net collapses on `f63c` and F(2,3) stays ahead of `f43c` on 15 of 16. Calibrating the U shift per conv and position instead
   (`phase_14_winograd_f63_sucal_pack`, 2026-12-02, one seed) gives 55.19 / 53.45 %, +0.53 / −0.33 pp over `f63c` on resnet18 / vgg13:
   the F(6,3) cost left after `f63c` is not the U scale the convs share (PHASE14_LOG "2026-12-02"). The learned U shifts
   (2026-12-03, one seed): `sushared` (one su per position for the net, from f63c's) moved 1 bit at 4 of 64 positions and gives
   55.36 / 53.60 (+0.70 / −0.18); `sulearned` (per conv, from the analytic su) never left its start at the QAT lr and stays at
   chance (0.40 / 0.50). Choosing the F(6,3) half by each conv's own error at epoch 0 (`f63_ranked`) gives 49.94 / 47.45 %, under
   firsthalf (−0.96 / −3.57; with F(2,3) in the rest −1.30 / −0.42): no gain, the front stops (PHASE14_LOG "2026-12-03"). The AdamW-recipe numbers this item used to quote (F(4,3) −5.1, F(6,3) −18.9, 14 nets) are archived in
   `outputs/pcad/archive_winograd_old_recipe/`; the `~/dnn_study_m7` follow-ups (`_hw` / `_orig` / `_s43`) are not summarized here.
10. **Detection (Phase 7): compensation transfers only partly.** Bottleneck is the best detector (20.98 mAP FP32, 20.85 INT8) and
   quantization-stable; Fire is the worst (8.94 mAP) and loses 2.6 pp in QAT; the 223 MB AlexNetTV backbone does not turn its size
   into a proportional lead. Segmentation (VOC2012 mIoU 17.8 / 17.0 / 16.3 for bottleneck / fire / tv) separates the backbones far
   less than detection does and its FP32 → INT8 drift is ≤ 0.13 pp, so Fire's loss looks specific to the detection task or head (Phase 7 section; cause not isolated).
11. **Local attention (Phase 8): window size behaves like kernel size, but attention does not beat compensation CNNs at equal size.**
   Accuracy rises with the window (32.95 → 33.53 → 36.75% for w = 2, 4, 8); `hybrid_bottleneck_swin` reaches 40.2% at ~0.55 MB where
   `AlexNetFireBypass` reaches 49.9%. DeiT distillation adds +6 pp. 5 of 7 models gain under INT8 (H3 came out inverted; the
   mechanism is speculative, see the Phase 8 section). No model is Winograd-eligible, and neither are CNNs without a stride-1 3×3.
12. **Mechanisms do not add (Phases 4 and 9), and under one recipe the gaps mostly close.** 3 of the 4 combinations of Phase 3
   mechanisms land below their best single parent; one identity bypass on Fire matched the whole Phase 4 hybrid (+6.6 vs +5.8 pp over
   Fire; 152 vs 77 epochs, so part of it was training budget). Under Phase 11's recipe the same nets give Fire 54.57, FireBypass
   55.19, FinalFireResidual 54.96, FinalBottleneckFire 54.40 (one seed, ±0.7 pp floor): the bypass's +0.6 pp is not resolved, and
   most of the earlier gains were protocol.

### What is not established yet

- **Mixed kernels (2026-12-23, `phase_13_mixed_kernels`, 3 seeds; PHASE13_LOG "2026-12-23").** They do not change the ranking: a
  3x3 + 2x2 stage reaches 58.8-59.1 % FP32, level with the 3x3 body and 1.4-1.8 pp below the all-2x2 one (60.47, fewer MACs).
  Alternating conv by conv, 3x3 must come first (2x2 first loses 0.7-3.4 pp).
- **VGG16 with mixed kernels, 3 seeds (2026-12-24, PHASE11_LOG).** They do not change the ranking. GAP: the four patterns with two or three
  2x2 blocks reach 58.2-58.6 % FP32, not separable from each other, below 3x3 (59.27) and above 2x2 (56.84). FC + Dropout: the
  alternating 3-2 reaches 59.51 / 59.63, above 3x3 (58.83 / 58.87), level with 2x2 (59.17 / 59.24).
- **Width (Phase 17, 16 of 24 runs, 2026-12-25, PHASE17_LOG).** So far 2x2 and 3x3 tie at equal MACs from 33M to 840M, and widening the 64px
  GAP + BN net past 167M MACs adds nothing. Read it as final only at three seeds.
- **Nothing out on PCAD (2026-12-06).** Last in: Phase 15's 12 distillation runs (PHASE15_LOG "2026-12-06": soft KD from the
  same-seed 3x3 closes part of the 2x2 FC + BN gap, +2.76 pp FP32 / +2.04 INT8 in 3 of 3 seeds, 5.03 -> 2.27 pp; the distilled 2x2,
  50.25 %, sits 0.44 pp under the undistilled 3x3; hard KD does nothing) and Phase 13's seeds 43 / 44 of FireBypass, Fire and
  FinalBottleneckResidual (`phase_13_families_seed43/44`, PHASE13_LOG "2026-12-06": the bypass helps by +0.74 pp FP32 / +0.80 INT8,
  3 of 3 positive; the best-accuracy-per-parameter pick below holds, 55.93 vs FireBypass 55.39 at 3 seeds). Done and synced: Phase 14's `sucal` arm (2026-12-02), `sulearned` / `sushared` and `ranked` / `ranked_f23rest`
  (2026-12-03); Phase 11 FC + BN seeds 43 / 44, Phase 14's calibrated arms `f43c` / `f63c` and all its placement arms (`every2`, `firsthalf`, `lasthalf` and the six-arm wave; PHASE14_LOG "2026-11-30"). Done: the FC-head width control (6 of 6) and the one-machine latency re-evaluation of the
  Phase 11 cells (RTX 4090 / i9-14900KF, synced 2026-11-17; batch 1: GPU latency does not follow MACs, Spearman 0.0 over 82 nets; INT8 on the
  CPU is slower than FP32 in 75 of 82, median 2.9x, but faster batched in 82 of 82). Phase 13 (do two convs per stage, a residual skip, an 11×11
  conv1 and conv1 stride 1 add up?, `docs/logs/PHASE13_LOG.md`): 18 of 18 at seed 42 (the last, `k11-2residual` stride 1: 60.48 FP32 / 60.85 INT8, 954 M MACs, PCAD job 835178).
  Stride 1 is the largest factor (+3.0 pp median, 12 of 12 pairs, at 4× the MACs); two convs per stage next (+2.1 pp, 8 of 8);
  3×3 → 2×2 wins on all 8 two-conv pairs (+0.5 to +1.8 pp, 51-55% fewer MACs) and loses on the 5-conv body (−1.1 / −1.3); a residual skip
  adds +0.4 pp median but 2 of 8 pairs are negative, all inside the noise; the 11×11 conv1 adds nothing once the body has two convs per stage
  (median −0.1). The gains add up only partly (each big step keeps 37-82% of its gain once the other is in). Best: all-2×2 residual at stride 1,
  60.75 FP32 / 60.46 INT8 at 862 M MACs and 2.5 M params, and all-2×2 stacked at stride 1, 60.35 / 60.79 at 803 M, against VGG16 3×3 GAP + BN
  59.35 (14.8 M, 1255 M) -- those are seed 42. With seeds 43 / 44 (all 8 in 2026-11-07, PHASE13_LOG "all eight seed runs are in"), stride 1, FP32 / INT8 mean over 3 seeds: all-2×2 stacked 60.47 / 60.63, all-2×2 residual 60.35 / 60.34, against the 3×3 twins' 59.39 / 59.50 (residual) and 58.70 / 58.61 (stacked), VGG16 59.27 / 59.45; 3×3 → 2×2 wins in 3 of 3 seeds with the stacked body (+1.7 to +1.8 FP32) and in 2 of 3 with the residual one (one 3×3 run at 60.10), so quote it as +1 to +2 pp; the factor order is unchanged (stride +3.0, two convs per stage +2.1, 3×3 → 2×2 +1.2, skip +0.4, 11×11 −0.1 pp, medians over matched pairs). Phase 13 Stage B (`phase_13_bottleneck_fire`, every conv of the stride-1 body a Bottleneck or Fire unit, 7 of 7 runs in 2026-11-13, PHASE13_LOG "2026-11-13"), seed 42: one unit per stage loses 1.7-3.6 pp in all four cells; at two per stage Fire keeps or beats the plain body at a quarter to a fifth of the params -- `k3x3firestacked` 60.20 / 59.88 (1.00 M params, 368 M MACs) against `k3x3stacked`'s 3-seed 58.70 / 58.61, `k2x2firestacked` 60.11 / 59.80 (0.60 M, 211 M) against `k2x2stacked`'s 60.47 / 60.63. Over seeds 42-44 (2026-11-16): `k3x3firestacked` 59.57 / 59.42, +0.87 / +0.81 over its plain body (same sign in 3 of 3 seeds, +0.31 to +1.67 FP32; seed 42 overstated it); `k2x2firestacked` 59.81 / 59.57, −0.66 / −1.06 (3 of 3). Conv1 11×11 + 2×2 residual stride 1 (`k11-2residual`) over seeds 42-44: 60.53 / 60.75, tied with the two all-2×2 nets (+0.18 FP32 over the 2×2 residual, sign changes; +0.41 INT8, 3 of 3).
- **Seeds.** Most contrasts are seed 42 against a pooled floor of ±0.7-0.8 pp FP32; differences below ~1.5 pp are not resolved, and
  the 11-5-3-3-3 → 3×3 point is one of them. ResNet-18's floor rests on 3 seeds of 2 cells (±1.0 pp FP32); its INT8 band is wide (3 of the 6 runs early best).
- **Scope.** Two low-resolution datasets (Tiny ImageNet at 64 px, CIFAR-100 at 32 px; the 224 runs are enlarged 64 px images, no
  new information), AlexNet / VGG / ResNet / compact families, one recipe plus lr ×0.5 / ×2. Latency is measured on a GPU / CPU,
  not on the FPGA accelerator; the accelerator's 64 px throughput is simulated (PHASE14_LOG 2026-12-02: on the layers all three
  circuits run, F(2,3) fastest in 11 of 16 nets, F(4,3) in 5, F(6,3) never; `throughput_64px.csv`); INT8 on the CPU at batch 1 is slower than FP32 (figure
  17), cause not investigated.

### Recommendation for a Winograd-friendly design

Dense stride-1 3×3 convs with BatchNorm and a GAP head; to save MACs, put a 2×2 body behind a large-kernel stride-2 conv1 or stack
two small convs per stage instead of enlarging kernels; avoid depthwise where Winograd is the target; F(2,3) is the only tile with
no measured accuracy cost. A 2×2 kernel costs only the MACs it saves (equal-MAC controls), but it is outside the 3-tap F(m,3)
transforms of the FPGA study. INT8 is not the bottleneck. Best accuracy per parameter under one recipe:
`AlexNetFinalBottleneckResidual` (0.57M params, 54M MACs, 55.93% FP32 / 55.82% INT8, 3 seeds); the earlier protocols' pick,
`AlexNetFireBypass`, gives 55.39 / 55.30% (3 seeds) at a similar size and ~3× the MACs.

---

## Overall Rankings — FP32 Top-1 Accuracy

| Rank | Model | Phase | Accuracy | Params (M) | Size (MB) | Efficiency (Acc/MB) |
|------|-------|-------|----------|-----------|-----------|-------------------|
| 1 | **MobileNetV2** | 1 | 57.99% | 2.48 | 9.69 | 5.98 |
| 2 | **ResNet18** | 1 | 53.91% | 11.28 | 43.07 | 1.25 |
| 3 | **VGGStyle** | 1 | 51.81% | 2.41 | 9.21 | 5.63 |
| 4 | **AlexNetFireBypass** | 9 | **50.57%** | 0.52 | 2.01 | 25.16 |
| 5 | **AlexNetFinalFireResidual** | 4 | **49.79%** | 0.70 | 2.71 | 18.34 |
| 6 | **AlexNetResidual** | 3 | **48.01%** | 60.67 | 231.49 | 0.21 |
| 7 | **deit_tiny** | 8 | **46.38%** | 2.76 | 10.55 | 4.39 |
| 8 | **AlexNetSmallKernel** | 2 | **45.84%** | 1.60 | 6.12 | 7.49 |
| 9 | **AlexNetFinalBottleneckResidual** | 4 | **45.10%** | 0.57 | 2.24 | 20.17 |
| 10 | **AlexNetBottleneck** | 3 | **44.62%** | 0.39 | 1.51 | **29.54** |
| 11 | **AlexNetStacked** | 2 | **44.56%** | 60.48 | 230.77 | 0.19 |
| 12 | **AlexNetDepthwiseSep** | 3 | **44.39%** | 0.31 | 1.23 | **36.07** |
| 13 | **AlexNetFire** | 3 | **43.98%** | 0.52 | 2.01 | 21.88 |
| 14 | **AlexNetFinalDepthwiseFire** | 4 | **43.46%** | 0.47 | 1.85 | 23.52 |
| 15 | **AlexNetFinalBottleneckFire** | 4 | **42.29%** | 0.51 | 1.97 | 21.44 |
| 16 | **vit_tiny** | 8 | 40.35% | 2.76 | 10.55 | 3.82 |
| 17 | **hybrid_bottleneck_swin** | 8 | 40.23% | 0.27 | 1.05 | 38.34 |
| 18 | **swin_pico_w8** | 8 | 36.75% | 0.32 | 1.38 | 26.55 |
| 19 | **swin_pico_w4** | 8 | 33.53% | 0.32 | 1.26 | 26.63 |
| 20 | **swin_pico_w2** | 8 | 32.95% | 0.32 | 1.25 | 26.36 |
| 21 | **swin_pico_poolmixer** | 8 | 30.98% | 0.23 | 0.89 | 34.97 |

Rows 4, 5, 9, 14, and 15 are the Phase 4/9 additions; rows 7 and 16–21 are Phase 8's seven
attention models (`deit_tiny`/`vit_tiny` global attention, the rest local/windowed). Row 4's
FP32 accuracy was corrected 2026-08-29 (was 49.03%) — see the Phase 9 section below. **Both the
"Analysis by Dimension" section and the "Recommended Models to Continue Investigating" tiers
below still discuss the Phase 1–3-only picture** (written before Phase 4/8/9 existed) — read
them with the new rows above in mind; Phase 4, 8, and 9 get their own dedicated analysis
further down instead.

---

## Analysis by Dimension

### 1. **Accuracy-First** (Prioritize prediction quality)

**Best models for Winograd-accelerated deployment where accuracy is paramount:**

- **AlexNetResidual** (48.01%): Best AlexNet-family model overall. Residual connections help gradient flow and accuracy recovery. Large model (~60M params).
- **AlexNetSmallKernel** (45.84%): 45.8% at just 1.6M params—competitive with MobileNetV2 at 50× smaller size.
- **AlexNetStacked** (44.56%): Stacked small-kernel layers compensate for kernel restrictions; 60M params.

**Baselines remain best:**
- **MobileNetV2** (57.99%, 2.48M params): Highest accuracy, efficient, well-studied.
- **ResNet18** (53.91%, 11.28M params): Balanced accuracy and moderate size.

---

### 2. **Efficiency-First** (Maximize accuracy per MB)

**Best bang-for-buck in terms of model size:**

| Model | Acc/MB | Accuracy | Size (MB) | Quantization Drop |
|-------|--------|----------|-----------|------------------|
| **AlexNetDepthwiseSep** | 36.07 | 44.39% | 1.23 | –2.92pp ⚠️ |
| **AlexNetBottleneck** | 29.54 | 44.62% | 1.51 | –0.08pp ✓ |
| **AlexNetFire** | 21.88 | 43.98% | 2.01 | +0.33pp ✓ |
| **AlexNetSmallKernel** | 7.49 | 45.84% | 6.12 | –9.89pp ⚠️ |
| **VGGStyle** | 5.63 | 51.81% | 9.21 | –0.63pp ✓ |
| **MobileNetV2** | 5.98 | 57.99% | 9.69 | — |

**Verdict:** **AlexNetBottleneck** and **AlexNetFire** are Pareto-optimal: tiny (~1.5–2 MB), competitive accuracy (43–44%), and **quantization-stable** (minimal INT8 drop).

---

### 3. **Quantization Stability** (Minimal FP32 → INT8 accuracy drop)

**Most robust models under INT8 conversion:**

| Model | FP32 Acc | INT8 Acc | Drop | Status |
|-------|----------|----------|------|--------|
| **AlexNetBottleneck** | 44.62% | 44.54% | –0.08pp | ✓ **Excellent** |
| **AlexNetFire** | 43.98% | 44.30% | +0.33pp | ✓ **Gain** |
| **AlexNetResidual** | 48.01% | 47.27% | –0.74pp | ✓ **Good** |
| **AlexNetMixed** | 38.74% | 37.99% | –0.75pp | ✓ Good |
| **VGGStyle** | 51.81% | 51.19% | –0.63pp | ✓ Good |
| **AlexNetStacked** | 44.56% | 42.79% | –1.77pp | ⚠️ Moderate |
| **AlexNetSmallKernel** | 45.84% | 35.95% | **–9.89pp** | ❌ **Poor** |
| **AlexNet3x3GAP** | 38.74% | 37.60% | –1.14pp | ✓ Good |
| **AlexNet3x3FC** | 35.79% | 36.19% | +0.40pp | ✓ Gain |
| **AlexNet2x2GAP** | 30.02% | 30.89% | +0.87pp | ✓ Gain |

**Key insight:** Small-kernel models (**SmallKernel, 2x2, 3x3**) quantize either poorly or counterintuitively. Compensation mechanisms (**Bottleneck, Fire, Residual**) quantize much better, possibly due to richer feature representations.

---

### 4. **Kernel Restriction Impact** (Phase 2 — AlexNet Variants)

| Kernel(s) | Model | Accuracy | Drop vs Baseline | Size | Notes |
|-----------|-------|----------|------------------|------|-------|
| 3×3 + FC head | **AlexNet3x3FC** | 35.79% | –48.61pp | 659 MB | Large but poor accuracy |
| 3×3 + GAP head | **AlexNet3x3GAP** | 38.74% | –45.48pp | 2.23 MB | GAP head enables size reduction |
| 2×2 + GAP head | **AlexNet2x2GAP** | 30.02% | –49.95pp | 1.04 MB | Severely limited by kernel size |
| 3×3 stacked | **AlexNetStacked** | 44.56% | –26.92pp | 692 MB | Stacked compensates; 60M params |
| Small kernel mixed | **AlexNetSmallKernel** | 45.84% | –26.74pp | 18 MB | **Best small-kernel result** |
| Mixed (var. kernel) | **AlexNetMixed** | 38.74% | –41.34pp | 20 MB | Moderate mixed approach |

**Verdict:** 
- Pure 3×3 or 2×2 restrictions are costly without compensation.
- **Caveat (2026-09-24):** these Phase 2 models use a 64×64-adapted stride/pool layout and no Dropout, unlike the
  AlexNetTV baseline (original 224×224 layout, 1×1 map before the classifier at 64×64, pretrained, Dropout),
  so a gap to that baseline is not a pure kernel-size effect. See the geometry note in `docs/plans/MODELS.md`.
- **Head type matters:** AlexNet3x3GAP (8.79 MB) vs AlexNet3x3FC (219.75 MB) shows GAP's 25× compression benefit.
- **AlexNetSmallKernel** (custom small-kernel design) recovers well and reaches 45.84% at tiny size.
- Stacking small kernels helps but requires more params.

---

### 5. **Compensation Mechanisms** (Phase 3 — Which techniques work best?)

| Mechanism | Model | Accuracy | Size (MB) | Params (M) | Eff. (Acc/MB) | QAT Drop | Status |
|-----------|-------|----------|-----------|-----------|---------------|----------|--------|
| **Bottleneck** | AlexNetBottleneck | 44.62% | 1.51 | 0.39 | 29.54 | –0.08pp | ✓✓ **Best** |
| **Fire (squeezenet)** | AlexNetFire | 43.98% | 2.01 | 0.52 | 21.88 | +0.33pp | ✓✓ **Excellent** |
| **Depthwise Sep** | AlexNetDepthwiseSep | 44.39% | 1.23 | 0.31 | 36.07 | –2.92pp | ⚠️ Unstable |
| **Residual** | AlexNetResidual | 48.01% | 231.49 | 60.67 | 0.21 | –0.74pp | ✓ Best overall accuracy |
| **Factorized** | AlexNetFactorized | 42.89% | 217.73 | 57.07 | 0.20 | –0.29pp | ✓ Good |
| **Group Conv** | AlexNetGroupConv | 29.18% | 213.34 | 55.92 | 0.14 | –1.47pp | ❌ Poor |
| **SE (Squeeze-Excite)** | AlexNetSE | **0.50%** | 219.91 | 57.65 | — | — | ❌ **Failed** |

**Note:** **AlexNet3x3GAP** (moved to Phase 2) is a simple head-type variant (GAP vs FC), not a compensation mechanism; see Phase 2 section above.

**Key findings:**
- **Bottleneck & Fire** are the sweet spot: tiny, competitive accuracy, quantization-stable.
- **Depthwise Separable** is too aggressive; loses 2.92pp to quantization.
- **Residual** recovers the most accuracy but at cost of large model size.
- **SE attention** failed to train (collapsed to 0.5%); likely requires careful initialization.
- **Group Convolution** provided negligible benefit.

---

## Recommended Models to Continue Investigating

### **Tier 1: Production-Ready (Accuracy + Efficiency + Stability)**
1. **MobileNetV2** — Industry standard; 57.99% accuracy, proven quantization.
2. **AlexNetBottleneck** — Tiny (1.5 MB), 44.62% accuracy, rock-solid QAT (–0.08pp drop).
3. **AlexNetFire** — Tiny (2 MB), 43.98% accuracy, quantization *gain* (+0.33pp).
4. **AlexNetSmallKernel** — Efficient (45.84%, 6.1 MB), but watch QAT stability (–9.89pp drop).

### **Tier 2: High-Accuracy Alternatives**
5. **AlexNetResidual** — Best AlexNet variant (48.01%), good QAT stability (–0.74pp), but large (231 MB).
6. **ResNet18** — Balanced baseline (53.91%), moderate size, baseline QAT reference.

### **Tier 3: Exploratory / Requires Tuning**
7. **AlexNetDepthwiseSep** — Highest efficiency (36.07 Acc/MB) but poor quantization drop (–2.92pp); needs QAT tuning.
8. **AlexNetStacked** — Good accuracy (44.56%) via stacking, but large and moderate QAT drop (–1.77pp).
9. **AlexNetMixed** — Balanced compromise (38.74%, 6.7 MB), stable QAT (–0.75pp).
10. **VGGStyle** — Competitive baseline (51.81%), stable QAT (–0.63pp).

### **Not Recommended**
- **AlexNetSE** — Training failure; do not pursue without debugging.
- **AlexNet3x3FC / AlexNet2x2GAP** — Poor accuracy (30–35%) without compensation; not a clean kernel-restriction effect (see the caveat under "Kernel Restriction Impact": geometry, Dropout, pretraining and protocol also differ from the AlexNetTV baseline).
- **AlexNetGroupConv** — Negligible benefit, poor QAT.

---

## Next Steps

1. **Investigate AlexNetSmallKernel QAT** — Diagnosed: fuse_map is correct and QAT fake-quant
   training tracks FP32 closely (no drop during training); the damage is isolated to the real
   INT8 `convert()` step. The model has no BatchNorm (by design, for a controlled Phase 2
   comparison), so fbgemm's per-tensor activation observer likely has no bounded range to
   calibrate against. `AlexNetSmallKernelWithBN` (`models/compensation.py`) already exists to
   test this and is now registered as `alexnet_small_kernel_with_bn` in
   `notebooks/phase_3_compensation_and_hybrids/compensation_qat.ipynb` (Section 11) —
   not yet trained.
2. **Debug AlexNetSE** — Diagnosed: collapse is immediate and total from epoch 1 (loss pinned at
   exactly `ln(200)`, never moves) — not init (identical default init to every sibling), not LR
   (matches the best-performing sibling). Root cause hypothesis: no BatchNorm + 5 serially-chained
   saturating Sigmoid SE gates crush gradient flow through the trunk from the first step.
   `AlexNetResidual(use_se=True)` already has the same `_SEBlock` on a BN-backed scaffold and was
   only ever trained with `use_se=False`; now registered as `alexnet_residual_se` in the same
   notebook (Section 11) to test whether BN fixes it — not yet trained.
3. ~~**Benchmark Winograd compatibility** — Verify that Bottleneck & Fire leverage small-kernel acceleration on actual hardware.~~ **Done — see Phase 6.**
4. **Architecture search** — AutoML over compensation mechanisms for Pareto-optimal size/accuracy/quantization trade-offs. Not started (see "Phase 10" in `TODO.md`, contingent on Phase 8).
5. ~~**Task transfer** — Test best models on object detection and semantic segmentation.~~ **Detection done (valid A4 retrain, all 3 backbones) — see Phase 7. Segmentation PCAD runs also done and analysed, all 3 backbones.**
6. **Fine-tune Tier 1 models** for deployment scenarios (mobile, edge, server). Not started.
7. ~~**Extend the H1–H4 analysis notebook to segmentation** now that results are on disk.~~ **Done — notebook Part B and report Eixo 6.**

---

## Phase 6 — Hardware Profiling (Winograd Efficiency)

Measured on a real RTX 4090 (PCAD `tupi5`), batch=1, 64×64 input — the first phase to check hardware
behavior directly instead of relying on FLOPs/params as a proxy. Full methodology, statistical tests, and
data-quality corrections in `notebooks/phase_6_hardware_profiling/hardware_profiling_phase6.ipynb`;
hypotheses/acceptance-criteria source in `docs/plans/PHASE6_PLAN.md`.

| Model | Winograd-eligible | FP32 Latency (ms) | INT8 Latency (ms) | FP32 GFLOP/s | FP32 Top-1 | Efficiency (Acc/ms) |
|---|---|---|---|---|---|---|
| `alexnet_tv` | ⚠️ Only trailing 3×3 layers | 0.49 | 0.98 | 390.1 | 32.89% | 67.6 |
| `alexnet_depthwisesep` | ❌ None (depthwise) | 0.96 | 0.94 | 42.7 | 44.39% | 46.3 |
| `alexnet_bottleneck` | ✅ Dense 3×3 branch | 1.54 | 0.86 | 52.7 | 44.62% | 28.9 |
| `alexnet_final_bottleneck_residual` | ✅ Dense 3×3 branch | 1.93 | 1.27 | 57.8 | 45.10% | 23.4 |
| `alexnet_final_fire_residual` | ✅ Fire expand branch | 1.81 | 1.14 | 61.9 | 49.79% | 27.5 |
| `vgg_style` | ✅ Fully (every conv) | 1.15 | 1.29 | 405.5 | 51.81% | 45.2 |
| `mobilenetv2` | ❌ None (depthwise) | 1.47 | 4.24 | 37.3 | 57.99% | 39.4* |
| `alexnet_fire` | ✅ Fire expand branch | 1.65 | 0.79 | 218.1 | 43.98% | 26.6 |

\*`mobilenetv2` INT8 top-1 accuracy is unmeasured (Phase 1–4 training gap, unrelated to Phase 6) — its
INT8 latency (4.24ms) is unusually high, plausibly an uncalibrated-quantization fusion penalty specific
to its inverted-residual/depthwise structure; efficiency column is FP32-only for this model.

**Hypothesis results** (full statistical detail in the notebook):

- **H1 (dense 3×3 gets Winograd acceleration): PARTIAL.** A paired Wilcoxon test across 32 layer-config
  groups confirms 3×3 is *systematically* faster than 5×5 (p=4.7e-10) — a real, structural effect, not
  noise. But the stricter per-group signal (3×3 beats 2×2 *and* clears a 1.8× margin vs. 5×5) only holds
  in 31% of groups, well under a 60% bar — the effect is real but inconsistent across batch/resolution
  combinations, likely because larger batches/resolutions become memory-bound rather than compute-bound.
  The kernel-name trace detector (`profile_kernel_trace`) never fired at all — best-effort as documented,
  provides no confirmation either way.
- **H2 (depthwise doesn't benefit): PASS (n=2, case-study level).** `alexnet_depthwisesep`/`mobilenetv2`
  median 40.0 GFLOP/s vs. 91.2 GFLOP/s for the dense-conv group.
- **H3 (Pareto frontier beats baseline on accuracy/latency): 4/5 PASS.** `alexnet_bottleneck`,
  `alexnet_final_bottleneck_residual`, `alexnet_final_fire_residual`, and `vgg_style` all beat
  `alexnet_tv`'s accuracy/latency ratio. `mobilenetv2` does not — `alexnet_tv`'s FP32 latency turned out
  to be the fastest of all 16 profiled configs (0.49ms despite a 221MB model), and `mobilenetv2`'s INT8
  accuracy can't be checked (unmeasured). Not smoothed over — see notebook for full discussion.
- **H4 (INT8 preserves latency ranking vs. FP32): PASS, unambiguous.** Spearman ρ=0.9999 (n=96 layer
  configs) — FP32 latency is a reliable proxy for INT8 latency ranking.

**Practical takeaway:** kernel size alone doesn't predict Winograd-friendliness — `alexnet_depthwisesep`
and `mobilenetv2` use 3×3 kernels but see none of the acceleration `vgg_style`/the bottleneck-fire hybrids
show, because Winograd requires *dense* (`groups=1`) convolutions. `alexnet_fire` (INT8: 456 GFLOP/s) and
`alexnet_tv` (FP32: 390 GFLOP/s) post the highest raw compute throughput in this sweep, though `vgg_style`
is the most consistently Winograd-eligible architecture (100% dense 3×3).

**Known limitations:** single-GPU (RTX 4090 only, no RTX 4060 cross-comparison yet); uncalibrated INT8
observers (±5–10% latency bias per `PHASE6_PLAN.md`); `winograd_speedup_info` in the raw JSONL is not
per-kernel-size (see notebook Phase 1 for the correction applied). Full details in the notebook's
Limitations section.

---

## Phase 4 — Final Architecture & Compression

Combines Phase 3's best mechanisms (Bottleneck, Fire, Residual, Depthwise-Separable) into four
hybrid architectures, then separately tests how far each can be compressed below plain INT8. Full
data: `results/phase_4_compression_and_final_architecture/`; notebooks:
`notebooks/phase_4_compression_and_final_architecture/`.

### Final hybrid architectures — FP32 vs INT8

| Model | Mechanisms combined | FP32 Top-1 | INT8 Top-1 | QAT Δ | Size (MB) | Acc/MB |
|---|---|---|---|---|---|---|
| **AlexNetFinalFireResidual** | Fire + residual shortcuts | 49.79% | 49.20% | –0.59pp | 2.71 | 18.34 |
| AlexNetFinalBottleneckResidual | Bottleneck + residual shortcuts | 45.10% | 45.98% | +0.88pp ✓ | 2.24 | 20.17 |
| AlexNetFinalDepthwiseFire | Depthwise-separable stem + Fire body | 43.46% | 42.79% | –0.67pp | 1.85 | 23.52 |
| AlexNetFinalBottleneckFire | Bottleneck stem + Fire body | 42.29% | 44.00% | +1.71pp ✓✓ | 1.97 | 21.44 |

### Ablation — does combining mechanisms help, or does one alone explain the gain?

Each hybrid compared against its two single-mechanism Phase 3 parents (no retraining, direct lookup):

| Hybrid | Hybrid FP32 | Best single-mechanism parent | Parent FP32 | Δ vs best parent |
|---|---|---|---|---|
| **AlexNetFinalFireResidual** | 49.79% | AlexNetResidual | 48.01% | **+1.78pp — only combo that beats both parents** |
| AlexNetFinalBottleneckFire | 42.29% | AlexNetBottleneck | 44.62% | –2.34pp — combining hurts |
| AlexNetFinalBottleneckResidual | 45.10% | AlexNetResidual | 48.01% | –2.91pp — combining hurts |
| AlexNetFinalDepthwiseFire | 43.46% | AlexNetDepthwiseSep | 44.39% | –0.93pp — combining hurts |

**Only Fire+Residual beats its best single-mechanism parent; the other three combinations
underperform their own ancestor.** Combining mechanisms isn't automatically additive, and can
actively hurt accuracy (Bottleneck+Residual: –2.91pp; Bottleneck+Fire: –2.34pp) — see Phase 9 below
for how much of Fire+Residual's win is attributable to the bypass alone vs. its added stem.

### Compression (Phase 4.1) — how far below plain INT8 can these go?

5 models (`mobilenetv2`, `alexnet_bottleneck`, `alexnet_fire`, `alexnet_depthwisesep`,
`alexnet_final_fire_residual`) pushed through INT8/INT4/INT2/ternary/binary, both PTQ and QAT, plus
per-layer mixed precision. Mean across all 5 models per method:

| Method | Mean Top-1 | Mean Drop (pp) | Mean Ratio | Mean Acc/MB |
|---|---|---|---|---|
| INT8 (anchor) | 47.40% | 0.76pp | 3.97× | 90.8 |
| **Mixed INT4/8 (per-layer)** | 44.52% | **–0.19pp (gain)** | 7.05× | 215.3 |
| INT4 QAT | 43.31% | 1.02pp | 7.86× | 230.2 |
| INT4 PTQ | 25.31% | 22.85pp | 7.86× | 106.2 |
| Ternary QAT | 26.06% | 22.10pp | 15.42× | 205.4 |
| INT2 QAT | 17.40% | 30.75pp | 15.42× | 145.4 |
| Binary QAT | 10.73% | 37.43pp | 29.70× | 164.8 |

**Verdict:** Mixed-precision INT4/8 is the actual Pareto winner among the aggressive options — it
beats plain INT8 on *both* accuracy (slight gain) and size (7.05× vs. 3.97×) by keeping the
sensitive ~30% of layers at INT8 and pushing the rest to INT4. Pure INT4 QAT is close behind and
simpler (uniform bit-width, no sensitivity analysis needed). Below INT4, retraining recovers
meaningfully more than PTQ at the same bit-width (ternary QAT 26.1% vs. INT4 PTQ 25.3%, despite
ternary being *more* aggressive) — but ternary/binary still cost 22–37pp and aren't viable without
further work. Full per-model breakdown: `.../pareto_frontier.csv`.

---

## Phase 7 — Detection: A4 retrain complete (valid numbers); Segmentation: PCAD runs complete and analysed (notebook Part B, report Eixo 6)

**Root cause found and fixed** (`docs/logs/PHASE7_LOG.md` Stage 9): anchor recall was originally
0.76–0.80 for all 3 backbones (well under the 95% acceptance bar), caused by a tap-index bug
producing duplicate/degenerate pyramid levels plus `DefaultBoxGenerator`'s `min_ratio`/`max_ratio`
linear scale interpolation badly mismatched to VOC's actual box-size distribution. Fixed via
corrected tap indices + explicit percentile-matched anchor scales; recall is now 0.991/0.991/0.932
(bottleneck/fire/alexnet_tv) at 512px. The A4 retrain (FP32 → QAT → INT8, all 3 backbones, plain
+ ImageNet-pretrained-backbone variants) has since completed on PCAD against the fixed config —
these are real, citable numbers:

| Model | Variant | FP32 mAP | QAT mAP | INT8 mAP | Size FP32/INT8 (MB) |
|---|---|---|---|---|---|
| alexnet_bottleneck | scratch | 20.98% | 21.00% | 20.85% | 5.96 / 3.35 |
| alexnet_bottleneck | pretrained | 20.83% | 20.15% | 19.79% | 5.97 / 3.35 |
| alexnet_fire | scratch | 8.94% | 6.38% | 6.40% | 6.46 / 3.47 |
| alexnet_fire | pretrained | 8.93% | 7.79% | 7.54% | 6.46 / 3.47 |
| alexnet_tv | scratch | 16.94% | 14.73% | 14.50% | 223.4 / 221.5 |
| alexnet_tv | pretrained | 18.10% | 17.24% | 16.96% | 223.4 / — |

**Reading it:** bottleneck is both the best detector and quantization-stable (FP32→INT8 within
0.2pp, matching its classification-phase behavior); fire is the worst detector and takes a real
QAT hit (–2.6pp scratch) that backbone pretraining partly recovers; tv (the largest backbone by
far, ~223MB vs. ~6MB) doesn't convert its size advantage into a proportional mAP lead over
bottleneck. Backbone pretraining helps tv and fire's QAT/INT8 stages but has ~no effect on
bottleneck. This is a first read of the raw numbers, not yet the H1–H4 hypothesis analysis — see
`notebooks/phase_7_detection_segmentation/phase7_results_analysis.ipynb` for that.

Segmentation (Part B) has a fully implemented model/trainer/CLI (`build_deeplabv3_segmenter`,
`SegmentationTrainer`, `run_segmentation` — no longer placeholders) and PCAD runs are now complete
for all 3 backbones × FP32/QAT/INT8 (`outputs/pcad/phase_7_detection_segmentation/seg_*`), and they are
analysed in the notebook's Part B (stage bars, size, efficiency; outputs stored) and in `report/ic_report/ic_report.tex` Eixo 6
(`tab:phase_7_segmentation`), VOC2012 val:

| Backbone | FP32 mIoU | QAT mIoU | INT8 mIoU | Size FP32 / INT8 (MB) |
|---|---|---|---|---|
| alexnet_bottleneck | 17.84% | 17.90% | **17.91%** | 12.13 / 11.19 |
| alexnet_fire | 17.03% | 17.12% | 17.05% | 12.63 / 11.31 |
| alexnet_tv | 16.34% | 16.33% | 16.21% | 10.26 / 9.32 |

**Reading it:** quantization transfers to segmentation (FP32 → INT8 drift ≤ 0.13 pp for all three, the Phase 5 "INT8 barely
costs accuracy" finding), and the spread between backbones is small (1.5 pp of mIoU against 12 pp of mAP in detection): Fire's
detection collapse (8.94 mAP) does not appear in segmentation, so it is specific to the detection task or head rather than a
general weakness of the backbone (an inference: the cause was not isolated).

---

## Phase 9 — Bypass Ablation: does Phase 4's whole architecture change matter, or just the bypass?

Phase 4's `AlexNetFinalFireResidual` (49.79% FP32) beats Phase 3's `AlexNetFire` (43.98% FP32) by
+5.81pp — but it changes two things at once versus Fire: it adds a 3×3 stride-2 stem *and* wraps
every Fire stage in a residual shortcut. `AlexNetFireBypass` isolates the shortcut alone (Fire's
exact stem, one identity bypass added, zero extra parameters) to find out which change is doing the
work. Full plan: `docs/plans/PHASE9_PLAN.md`.

| Run | Epochs | FP32 Top-1 | INT8 Top-1 | Quant. Δ |
|---|---|---|---|---|
| Initial (PCAD job 806654) | 66 | 47.05% | 47.16% | +0.11pp (gain) |
| **Large-scale (final, corrected)** | **152** | **50.57%** | **49.86%** | **–0.71pp (drop)** |

**Corrected 2026-08-29:** the large-scale run's FP32 number was originally read as 49.03% —
`Trainer.fit()` returned the last epoch's weights instead of reloading the best checkpoint, so
FP32 (measured post-fit) and INT8 (measured from a QAT run that correctly started from the best
checkpoint) were scored on different weights. `ml/trainer.py` is fixed and this run's FP32 was
re-evaluated from the surviving best checkpoint (`7c2a46d3:scripts/oneoff/backfill_best_epoch_eval.py`); INT8 is
unchanged (the QAT stage already started from the correct checkpoint). See `docs/logs/PHASE8_LOG.md`
Stage 11 and `report/ic_report/ic_report.tex` Eixo 4.

**The bypass-alone fraction of Phase 4's total gain grew substantially with more training — and
the correction pushes it further still.** The original ~55% estimate (git commit `924d553`) came
from the 66-epoch initial run. The 152-epoch large-scale run's isolated shortcut now *exceeds* the
full hybrid's FP32 gain outright: +6.59pp over `AlexNetFire` vs. the full hybrid's +5.81pp
(previously read as closing ~87% of that gap, not surpassing it). It also still beats the hybrid
on raw INT8 accuracy (49.86% vs. 49.20%). But unlike the pre-correction reading, it does **not**
keep Fire's quantization-gain property — corrected FP32 is *higher* than INT8, a –0.71pp drop,
close to the full hybrid's own –0.59pp drop (see Phase 4 table above). Zero added parameters
(0.516M, identical to `AlexNetFire`) either way.

**Training-budget caveat, now more load-bearing:** `AlexNetFireBypass` ran 152 epochs vs.
`AlexNetFinalFireResidual`'s 77 (PCAD's larger epoch budget vs. what was available locally) — part
of the larger FP32 gain may reflect that longer training, not the residual shortcut alone.

**Practical implication:** the stem change in `AlexNetFinalFireResidual` contributes comparatively
little once training is run to completion — a plain Fire backbone plus one residual shortcut gets
most or all of the benefit at Fire's exact parameter count — but, corrected, it no longer quantizes
better doing it; both the isolated shortcut and the full hybrid lose a comparable amount under QAT.

**Task 2 — structured channel pruning** (`scripts/phase9/prune_channels.py`, `alexnet_bottleneck`,
ratio 0.4): 385,000 → 207,399 params (53.9%), forward-passes cleanly, every remaining `Conv2d`
stays `groups=1` (Winograd-eligible by construction). Unfine-tuned accuracy collapses as expected
(top1=0.50%, top5=2.35%) — this is a mechanics/Winograd-eligibility check, not a competitive
pruned-accuracy result. `scripts/phase9/prune_channels.py --finetune-epochs` already implements the
fine-tuning loop (full FP32→QAT→INT8, mirrors `scripts/train.py`) but every PCAD submission
attempt (jobs 812276-812278) crashed before Python ran — `scripts/slurm/prune_channels.sbatch`
used a stale `TRAIN_REPO_ROOT`/conda-activate pattern that broke in a non-interactive batch shell.
Fixed to match `det_seg.sbatch`'s proven `git rev-parse`+`.venv` pattern; not yet resubmitted.

**Task 3 — compression headroom** (`scripts/phase9/measure_compression.py`, `alexnet_fire`): real INT8
weights use 7.19 bits/weight (vs. 8.00 nominal); k-means weight-sharing at 16/32/64 clusters
(4/5/6-bit) all beat the real on-disk gzip ratio (1.18×), with up to ~2.2× headroom at 16 clusters
(weights-only) — gzip's DEFLATE is only capturing a fraction of the achievable compression on top
of INT8. H3's acceptance criterion is met; per D6 no changes were made to `ml/checkpoint.py`, this
is a measurement-only signal that a real weight-sharing pipeline would be worth building.

Full tables and methodology: `docs/plans/PHASE9_PLAN.md` (Tasks 1–3). Reproducible analysis notebook:
`notebooks/phase_9_bypass_ablation/phase9_ablation_analysis.ipynb`.

---

## Phase 8 — Efficient Local Attention: does windowed self-attention match small-kernel CNNs?

Tests whether local self-attention (windowed Swin / ViT) reproduces small-kernel CNNs'
accuracy/efficiency/quantization profile, and whether it's structurally Winograd-incompatible
regardless of window size. 7 models (`models/vit_variants.py`); hypotheses H1–H5 and build
history: `docs/plans/PHASE8_PLAN.md`, `docs/logs/PHASE8_LOG.md`.

**Note on corrected data:** FP32 accuracy for 5 of these 7 models (all but `vit_tiny`/`deit_tiny`,
which used the notebook's `load_best_model()` path and were unaffected) was corrected 2026-08-29
after finding `Trainer.fit()` returned the last epoch's weights instead of reloading the best
checkpoint — see the Phase 9 section above and `7c2a46d3:scripts/oneoff/backfill_best_epoch_eval.py`. INT8 numbers
for these 5 could not be rebuilt (no full-precision QAT-best checkpoint survived) and are left as
previously measured.

| Model | Params (M) | MACs (M) | FP32 Top-1 | INT8 Top-1 | ΔQAT | Size (MB) | Acc/MB |
|---|---|---|---|---|---|---|---|
| **deit\_tiny** | 2.76 | 185.5 | **46.38%** | 47.66% | +1.28pp | 10.55 | 4.39 |
| vit\_tiny | 2.76 | 185.5 | 40.35% | 42.44% | +2.10pp | 10.55 | 3.82 |
| hybrid\_bottleneck\_swin | 0.27 | 30.3 | 40.23% | 40.18% | –0.06pp | 1.05 | **38.34** |
| swin\_pico\_w8 | 0.32 | 35.3 | 36.75% | 36.99% | +0.24pp | 1.38 | 26.55 |
| swin\_pico\_w4 | 0.32 | 31.8 | 33.53% | 33.89% | +0.36pp | 1.26 | 26.63 |
| swin\_pico\_w2 | 0.32 | 30.9 | 32.95% | 33.25% | +0.31pp | 1.25 | 26.36 |
| swin\_pico\_poolmixer | 0.23 | 21.2 | 30.98% | 30.76% | –0.22pp | 0.89 | 34.97 |

**Hypothesis results** (full detail in `docs/plans/PHASE8_PLAN.md`):

- **H1 (window size is attention's kernel-size analogue): CONFIRMED.** Accuracy grows
  monotonically with window ∈ {2,4,8} in both FP32 (32.95→33.53→36.75%) and INT8
  (33.25→33.89→36.99%) — restricting the local receptive field costs accuracy here too.
- **H2 (CNN stem + local attention beats both pure paradigms): PARTIAL.**
  `hybrid_bottleneck_swin` beats max-window Swin (`swin_pico_w8`) by +3.19pp INT8 at similar size
  (0.542 vs. 0.803 MB), but doesn't close the gap to compensation CNNs at equal size —
  `AlexNetFireBypass` occupies nearly the same INT8 footprint (~0.55 MB) and hits 49.86% vs. the
  hybrid's 40.18%.
- **H3 (attention is less quantization-robust than Phase 3's patterns): REJECTED, opposite of
  expected.** 5 of 7 models *gain* accuracy under INT8 (+0.24 to +2.10pp: the three
  `swin_pico_{w2,w4,w8}`, `vit_tiny`, `deit_tiny`); only `swin_pico_poolmixer` (–0.22pp) and
  `hybrid_bottleneck_swin` (–0.06pp, near-zero) drop, and only slightly. Plausible mechanism:
  keeping LayerNorm/attention in FP32 and converting only Linear/Conv turns QAT fine-tuning into
  extra regularization on the converted fraction — speculative, and doesn't explain the two
  non-gaining models.
- **H4 (DeiT distillation recovers most of the data-hungriness gap): CONFIRMED.** `deit_tiny`
  beats `vit_tiny` (identical architecture/hyperparameters, distillation loss only) by +6.04pp
  FP32 / +5.22pp INT8; the gain from a frozen `MobileNetV2` teacher survives quantization, making
  `deit_tiny` this axis's strongest model.
- **H5 (attention is structurally Winograd-incompatible): CONFIRMED, but not attention-specific.**
  No model triggers a Winograd kernel in any config — expected, since none contain a stride-1 3×3
  conv (the only structure that triggers `F(2×2,3×3)`; patch-embed convs use stride = kernel
  size). Doesn't isolate attention as the cause: pure CNNs without stride-1 3×3
  (`AlexNetBottleneck`, `ResNet18`) also never trigger Winograd.

**Size-based Pareto frontier:** `hybrid_bottleneck_swin` is the steepest single step on the whole
7-model FP32 frontier (+9.25pp for +0.47MB over `swin_pico_poolmixer`) — ahead of even the final
jump to `MobileNetV2` (+6.18pp). Under INT8 the frontier shrinks from 7 to 5 models and only
`swin_pico_poolmixer` survives as a local-attention point; `hybrid_bottleneck_swin` gets dominated
by `AlexNetDepthwiseSep` (smaller *and* more accurate). `swin_pico_poolmixer` is no longer the
worst model in the study — it edges out Phase 2's `AlexNet2x2`/`AlexNet2x2-FC` — but still trails
every other `swin_pico` variant, including the most window-restricted one.

**Key caveat:** `vit_tiny`/`deit_tiny` carry 2.76M params — ~9× the `swin_pico` family
(0.23–0.32M) and close in scale to `VGGStyle` (2.41M) — 5–7× the Pareto-optimal compensation CNNs
(`AlexNetBottleneck` 0.39M, `AlexNetFire`/`AlexNetFireBypass` 0.52M) they compete with on
accuracy. `deit_tiny`'s headline number should be read against that size, not as a free win.

Full methodology, hypothesis acceptance criteria, and build history: `docs/plans/PHASE8_PLAN.md`,
`docs/logs/PHASE8_LOG.md`. Cross-phase comparison data:
`results/phase_8_efficient_vit/phase8_comparison.csv`.
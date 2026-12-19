# Phase 14 — Winograd-FPGA numerics on the one recipe

Slug `phase_14_winograd_numerics`. An extra study, kept apart from Phases 11–13 (nothing there reads these runs).

## Why (2026-11-05)

The article on Phases 11–13 (`report/artigo_kernel.tex`, "2×2 ou 3×3?") cites the accuracy cost of the Winograd-FPGA
accelerator numerics: F(2,3) +0.05, F(4,3) −5.1, F(6,3) −18.9 pp vs FP32, median over 14 nets (PHASE11_LOG "M7
extension"). Those numbers come from the old protocol: `budget_unico` trained the FP32 nets up to 100 epochs with AdamW
and early stopping, and `wino_f{23,43,63}_pack` fine-tuned `qat_wino` 15 epochs at lr 5e-5, measured on the validation
split. The user asked for everything on one recipe, so this phase reruns them on `_protocols/no_patience.yaml`.

## Design

- **FP32** — `phase_14_winograd_fp32`: the 14 `*_fpga` nets of `budget_unico` (the M7 pair `alexnet_fire_bypass_fpga` /
  `vgg_style_fpga` included), stage `fp32` only, exactly the Phase 11 recipe (500 epochs, SGD lr 0.01, batch 128,
  crop-flip-AutoAugment, no early stopping). They have no fbgemm QAT path; their quantized contract is `qat_wino`.
- **Arms** — `phase_14_winograd_f{23,43,63}_pack`: stage `qat_wino` only, on the reused FP32, so the three arms differ in the
  numerics alone. `qat_wino` = the recipe's QAT (50 epochs, same SGD, lr 1e-4 cosine to 1e-6, Wu et al. 2020 App. A.2),
  packed, `(u_w, v_w, k_dsp) = (9, 8, 2)` as in M7. 16 nets: the 14 above plus the one-recipe twins of M7's two Phase 11
  nets, whose FP32 already exists — `alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn` (`phase_11_dropout_pretraining`,
  for `alexnet_tv_3x3`) and `vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn` (`phase_11_vgg_kernel_head`, for `vgg16`).
- `tests/test_config.py::test_phase_14_runs_the_phase_11_recipe_on_the_winograd_numerics` holds the four files to that.

## Code changes it needed

- `scripts/train.py`, `qat_wino` stage: passes `eta_min` (it was dropped, so the cosine went to the FP32 floor, 0), and
  evaluates on the held-out test set like every other stage (`test_qat_wino_*` in the summary, `test_eval` and
  `agreement_fp32_qat_wino_test` in `<model>_qat_wino_summary.json`). Old yamls: unchanged behaviour (eta_min default 0).
- `ml/winograd_bridge.py`: every `*_fpga` net starts from `models/baselines.py:he_init`, the one recipe's init (they kept
  the sibling repo's before). Loading a checkpoint is unaffected.

## How it runs (PCAD)

- Bridge: `WINOGRAD_FPGA_ROOT=~/winograd_bridge_m7/avaliacao_redes` (f44da9a). Its default numerics are M7's (fde71c7; f44da9a
  only adds the opt-in `hw_params`). Never `~/winograd_bridge` (156e5a1): older, no packing. The export goes on each queue line.
- FP32 reuse: when a net's FP32 finishes, copy `checkpoints/<m>_best.pth`, `results/<m>_fp32_{val,test}_logits.npz` and
  `results/<m>_summary.json` into each arm's `outputs/pcad/phase_14_winograd_f*_pack/<m>/` (the loop is in the arm yamls),
  then queue its three arms. The two Phase 11 nets' arms go first: they are the canary of the `qat_wino` path.
- Cost, from the old runs' time per epoch: ~115 GPU-h FP32 + ~100 GPU-h arms; `--slurm tupi_4090`.

## When the arms land

- A short `scripts/phase14/winograd_numerics.py`: arm − FP32 on the test set per net, median per variant, CSV.
- Update the article's "2×2 ou 3×3?" paragraph (its `\pendente` mark).
- Archive `budget_unico/` and `wino_f*_pack/` (PCAD and `outputs/local`) to `archive_winograd_adamw_recipe/` with a
  `SUPERSEDED.md`. The old yamls stay: the sibling study still runs them from `~/dnn_study_m7`.

## Status

- 2026-11-05: configs, code and tests in; submission queued on PCAD (`~/queue_phase14.txt`).
- 2026-11-05: smoke job 835396 (`alexnet_fire_fpga`, FP32, `--smoke`) COMPLETED in 4 min 45 s on tupi1 with the M7 bridge (it only tests the FP32 stage; the `qat_wino` path
  is tested by the canary arms). Feeder started 21:33 (`QOS=normal`, MAX 8): first the 4 Phase 13 3x3 seeds (835433, 835435-835437), then the 3 canary arms of the Phase 11
  `alexnet_k3x3_stride4...` cell (835438-835440, F23 / F43 / F63).
- 2026-11-06 09:20: `~/queue_phase14.txt` reordered (backup `.bak_20261106`, content checked): the 14 FP32 first -- heavy nets (`resnet18`, `vgg13`, `vgg_style`, `repvgg_a0`, `wrn_16_4`,
  `wrn_28_2`, `googlenet`) on `tupi_4090` alternating with the 7 `alexnet_*_fpga` on `tupi_beagle` (partition `tupi,beagle`; beagle was idle while tupi was saturated by other users) --
  and the 3 `vgg16` canary arms last. The FP32 are the critical path: the 42 remaining arms (14 nets x 3) are queued by hand after each FP32 lands. Nothing of Phase 14 has finished
  beyond the smoke. `exclude: tupi4` stays (PHASE13_LOG "2026-11-06"): the 4090 nodes tupi3 / tupi5 / tupi6 had crashes too, so a Phase 14 run killed by a signal is rerun, not resumed.
- 2026-11-06 (later): the 3 canary arms of `alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn` are done and synced (`test_qat_wino_top1`, `agreement_fp32_qat_wino_test` and `git_dirty: false`
  present in each `qat_wino` summary): **F23 35.32 (agreement 0.613), F43 32.00 (0.521), F63 21.05 (0.306)**. This Phase 11 cell has FP32 31.52 but QAT 35.11 / INT8 35.08 (QAT adds +3.6 pp), so
  read the arms against INT8 as well: +0.24 / −3.08 / −14.03 pp, the same order as M7's median (F23 ~0, F43 −5.1, F63 −18.9 vs FP32). One net, not yet a median. The 3 `vgg16...` arms still wait in the queue
  (their dirs hold only the copied FP32 files, not synced); the 14 FP32 are running / queued (`resnet18_fpga` tupi3, `alexnet_stacked_fpga` tupi6, the rest pending on the 10-job QOS cap).
- 2026-11-07: **8 of the 14 FP32 are done** (jobs COMPLETED; test top-1): `resnet18_fpga` 59.22, `repvgg_a0_fpga` 59.09, `vgg13_fpga` 58.37, `alexnet_stacked_fpga` 58.00, `vgg_style_fpga` 54.97,
  `alexnet_bottleneck_fpga` 54.59, `alexnet_fire_fpga` 54.57, `alexnet_3x3_fc_fpga` **37.86**. The last is about 17-20 pp under the other AlexNet-class nets, but it is not a failed
  training: 500 epochs, train acc 99.80 %, val 38.27 % (best 38.46 at epoch 408), val loss rising 3.51 -> 3.64, 57.6 M parameters, 96 % of them in the three Linear layers (37.8 M + 16.8 M + 0.8 M; layer stats) -- an FC-head net that overfits (train acc 99.8 % against val 38 %), not a
  broken run; the old `budget_unico` run (AdamW recipe) gave 36.24. Its three arms stay in the queue. The other 6: `wrn_16_4` (835506, tupi3), `wrn_28_2` (835527, tupi1), `alexnet_fire_bypass` (835526, tupi5) and
  `alexnet_final_bottleneck_residual` (835535, beagle) running; `googlenet` (835536) and `alexnet_final_fire_residual` (835537) pending.
  **Second wave for the 8:** each net's `<m>_best.pth`, `<m>_fp32_{val,test}_logits.npz` and `<m>_summary.json` copied (`cp -n`) into the three arm dirs and compared with `cmp` (24 of 24 identical);
  24 arm lines (`--slurm tupi_4090`, `WINOGRAD_FPGA_ROOT` exported on the line) appended to `~/queue_phase14.txt` (backup `.bak_20261107`), which now has 25 lines with the `vgg16` F63 arm at the head.
  The `vgg16` F23 / F43 arms (835538 / 835539) are pending on priority. The feeder (PID 1912681, `QOS=normal`, MAX 8) is alive; the `normal` QOS is full with the FP32 jobs, so the arms start as they end.
  Still by hand: the same copy and 3 queue lines for each of the 6 nets above when its FP32 lands. No arm beyond the 3 canaries has finished.
- 2026-11-07 (later): the second wave of the 6 remaining nets is automated for this session: an idempotent pass (`ssh … 'bash -s' < phase14_second_wave.sh`, kept in the Claude scratchpad, not in the
  repo) run by a self-paced loop every ~30 min. A net is seeded only when its `train-<m>` job left `squeue`, `sacct` says COMPLETED and its summary has `test_fp32_top1`; it then `cp -n`s the FP32
  files into the 3 arm dirs (`cmp`-checked) and appends the 3 arm lines to `~/queue_phase14.txt` unless they are already in it / `.done` / `.failed`. A FAILED / TIMEOUT / CANCELLED FP32 job is
  reported, never resubmitted. If the session closes the loop stops; the pass is idempotent, so the copy can be redone by hand.
- 2026-11-07 (later): the 8 finished `phase_14_winograd_fp32` runs are synced to the laptop (no `*.pth`, no logs; 58 MB) and `runs_index.csv` has their 8 rows (the 54 archive rows merged back).
  `scripts/phase14/winograd_numerics.py` (+ `tests/test_phase14_winograd.py`, 2 passed on a fake tree) writes `results/phase_14_winograd_numerics/{runs,medians}.csv`: per net and variant the arm's
  test top-1 minus the FP32 top-1 recomputed from `<m>_fp32_test_logits.npz`, and the median per variant with its `n`. Not run on the real runs yet (only the 3 canary arms exist).
- 2026-11-07 (evening): the arms wait for a free 4090, not for our own queue: tupi had 5 nodes allocated to other users (1 down), `beagle` was busy with the 16 h `alexnet_final_bottleneck_residual_fpga` FP32,
  and the other PCAD GPUs do not fit (`grace` = 2 aarch64 nodes with L40S, the x86 `.venv` does not run there; `shared` = K20m, sm_35, below what torch 2.5.1+cu121 supports). A first arm job, vgg16 F23
  (835538), had a Slurm start estimate of 2026-11-08 14:05. An arm takes about 28 min on a 4090 (canary), so the user OK'd moving runs: the 6 pending arm jobs (835538 835539 835553 835558 835564 835570)
  went from QOS `normal` to QOS `short` with `scontrol update ... QOS=short TimeLimit=02:00:00` (priority component 3000 -> 30000, start reason `Priority` -> `Resources` for the first one), partition
  `tupi` unchanged, `requeue` and the pre-timeout stop kept so an arm that overruns 2 h resumes from its epoch checkpoint. The 33 queue lines now call `~/submit_arm.sh <experiment> <model>` (outside the repo;
  backup `queue_phase14.txt.bak_20261107b`): same `scripts.cluster submit --slurm tupi_4090` as before, then the same `scontrol update`, best effort (QOS `short` caps submits at 25 per user; a job that does not
  fit stays in `normal` and the loop's pass retries). No repo file changed for this.
- 2026-11-07 (evening, later): the second-wave pass no longer depends on the laptop. It runs on Hestia (no GPU, up 12 days) in `tmux` session `phase14`: `~/phase14_loop.sh` calls the pass (`~/phase14_second_wave.sh`,
  piped over ssh, nothing installed on PCAD's login node) every 30 min, logs to `~/phase14_loop.log` on Hestia, and stops by itself on `ALLDONE`. Hestia reaches PCAD with a new dedicated key
  `~/.ssh/id_pcad_phase14` (ed25519, no passphrase, host alias `pcad-phase14`), authorized with a full shell on the PCAD account at the user's choice (backup `~/.ssh/authorized_keys.bak_20261107` on PCAD;
  revoke by deleting the `hestia-phase14-loop` line there). The old `~/.ssh/id_pcad_backup` (rrsync, read-only) is untouched. The laptop loop was stopped so two writers never touch the queue. Pass fix found by
  the dry run: arm jobs are named `train-<net>` like the FP32 job, so a net already seeded now counts as done before squeue / sacct are consulted (else `ALLDONE` would wait for every arm to leave the queue).
  First pass from Hestia: 4 nets already queued, `alexnet_final_bottleneck_residual` and `alexnet_final_fire_residual` waiting for their FP32.
- 2026-11-07 (night): **14 of 14 FP32 done** (all 500 of 500 epochs, best epoch 408-497, `quant_protocol` 2026-10-07). The last 6, test top-1: `googlenet_fpga` 61.85, `wrn_28_2_fpga` 60.32,
  `wrn_16_4_fpga` 58.79, `alexnet_fire_bypass_fpga` 55.19, `alexnet_final_fire_residual_fpga` 53.69, `alexnet_final_bottleneck_residual_fpga` 53.11 (835535, beagle, 13 h 48 min). Synced (6 files per
  run: no `*.pth`, no logs); `runs_index.csv` +6 rows with the 54 archive rows merged back from git; `build_cross_phase_results` unchanged (it reads `results/phase_*` only). The Hestia loop
  stopped itself on `ALLDONE` (~21:11): every net's arms are seeded and queued. `scripts.phase14.winograd_numerics` run for the first time on the 3 canary arms:
  `results/phase_14_winograd_numerics/{runs,medians}.csv`, n = 1 per variant, F23 +3.79 / F43 +0.47 / F63 −10.48 pp against the FP32 recomputed from the logits (31.53).
  Arms at 21:38: 3 of 48 done, 2 running (`resnet18_fpga` F43 / F63), 29 pending (21 QOS `short`, 8 `normal`), 14 lines still in `~/queue_phase14.txt`.
  **The 28 min per arm was the AlexNet canary's, not every net's:** `resnet18_fpga`'s arm runs ~209 s per epoch, ~2.9 h for 50, over QOS `short`'s 2 h. Its F23 arm (835558) took the
  pre-timeout stop at epoch 30 of 50 (21:30) and was requeued (`Restarts=1`; it resumes from `qat_wino_resnet18_fpga_resume.pth`), as set up above. A clean stop, not a signal death, so resuming
  is within the rule. Expect the arms of the heavier nets to pass through the queue twice; left as is.
- 2026-11-08 (morning): **26 of 48 arms done**, all 50 of 50 epochs (the heavy nets' arms after one requeue + resume each). The queue had stalled since 2026-11-07 16:08: the `scontrol update` in
  `~/submit_arm.sh` silently left 8 arms (835594-835630: `vgg_style` F63, `alexnet_3x3_fc` x3, `wrn_16_4` x3, `alexnet_fire_bypass` F23) in QOS `normal`, pending on `Priority` (tupi full, tupi4 down),
  which filled the feeder's `MAX=8` and blocked the 14 remaining arm lines and the 7 Stage B lines behind them. The same `scontrol update ... QOS=short TimeLimit=02:00:00` by hand (user OK'd) moved all 8;
  the feeder resumes on its next pass. The 26 finished arm dirs synced (no `*.pth`, no logs; 234 files), the 3 arm aggregate CSVs taken from PCAD (the laptop copies differed only in float formatting),
  `winograd_numerics` rerun, `runs_index.csv` +46 rows with the 54 archive rows merged back, `build_cross_phase_results` unchanged. Medians, arm − FP32 on the test set:
  **F23 −0.16 pp (n = 9, −0.38..+3.79), F43 −4.63 (n = 9, −8.21..+0.47), F63 −50.82 (n = 8, −58.79..−10.48)**. F63 puts the deep nets at chance: `resnet18_fpga` 0.56, `vgg13_fpga` 0.48,
  `vgg16_k3x3...` 0.43 (agreement with FP32 ≈ 0.005); the AlexNet-class nets keep 11-24 %.
  **The F63 collapse is the arm's numerics on this recipe's nets, not a pipeline bug.** `scripts/phase14/f63_collapse.py` (-> `results/phase_14_winograd_numerics/f63_collapse.json`;
  `resnet18_fpga` on the CPU, bridge f44da9a copied from PCAD, the arm yamls' packing, observers calibrated on 400 train images with BN frozen as the arm's first epoch does, no `qat_wino` training)
  against the same net's old `budget_unico` AdamW FP32, whose F63 arm still reached 37.5 % (val, 15 epochs):
  (1) Saturation is negligible in every arm, F63 included (`sat_frac` ≤ 0.005 in the summaries' calibration dump).
  (2) Both bases are at chance in F63 **before** any `qat_wino` epoch (first 1000 test images: new 0.3 %, old 0.1 %; F43 new 5.9 %, old 37.9 %; F23 53.5 / 51.7 vs FP32 56.5 / 53.7).
  (3) Each F63 conv alone, its observer set from the FP32 net's own input, is about as noisy on both bases: cosine with the FP32 conv 0.46-0.96 new, 0.75-0.96 old (F43 0.56-0.99 / 0.90-0.99;
  the new base's worst is `layer4.1.conv2`, whose input has crest factor absmax / rms 65 vs 13).
  (4) What differs is the error compounding into the observers: calibrated on the Winograd net's own activations, the F63 `act_absmax` sits 14-51x above the clean signal from `layer1.1.conv2` on
  in the new base, 1.0-3.7x in the old (F43: up to 2.6x vs ≤ 1.2x). So in the new base only 2-57 % of the nonzero inputs keep a nonzero INT8 code (old 91-99 %), and of the transformed tiles U, which
  the packing shifts down by the analytic worst case `su` (|x| = 127, `u_w` = 9), under 2 % survive (old 26-79 %): 13 of the 19 convs pass almost no signal, and the arm stays at chance
  (train loss ≈ ln 200 from epoch 1 to 50). V (weights) survives in both (≥ 0.91). Why the error compounds so much faster on this recipe's nets is not isolated; their higher activation crest factor
  in several layers fits, untested. (2026-11-11: it does not explain it -- `googlenet_fpga`'s max crest is 30.7, above `vgg13_fpga`'s 22.7, and it does not compound.) The bridge notes recalibrated scales (`hw_params`) as the one measured lever for packed F43 / F63.
  For the article: on deep nets F63 reads as a collapse, not a −18.9 pp median; F23 ≈ lossless and F43 ≈ −5 pp hold.
- 2026-11-09: **48 of 48 arms done** (16 nets × F23 / F43 / F63, all 50 of 50 epochs; the last job, a `wrn_28_2_fpga` arm, ended 2026-11-09 01:16; every job of the last 2 days is COMPLETED, exit 0, in `sacct`).
  The 22 new arm dirs synced (no `*.pth`, no logs; the three arm trees are 229 MB each), the 3 arm aggregate CSVs taken from PCAD (17 lines each), `winograd_numerics` rerun, `runs_index.csv` +22 rows
  (no key lost), `build_cross_phase_results` unchanged, `tests/test_phase14_winograd.py` 3 passed. Medians, arm − FP32 on the test set, n = 16 each:
  **F23 −0.16 pp (−0.69..+3.79; 5 nets above zero), F43 −6.30 (−8.57..+0.47), F63 −40.09 (−59.84..−10.48)**. Against the 26-arm medians (−0.16 / −4.63 / −50.82) F43 got worse and F63 better
  because the added nets are slower to collapse for F63 (4 AlexNet-class nets and `googlenet` at 12-49 %; `vgg_style` and the two WRNs are at chance) but sit at −6 to −9 pp in F43. F63 arm top-1: six nets under 1 % (`vgg_style` 0.41, `vgg16...` 0.43, `vgg13` 0.48, `wrn_28_2` 0.49, `wrn_16_4` 0.51, `resnet18` 0.56; agreement with FP32 ≈ 0.005),
  `repvgg_a0` 4.21, AlexNet-class 11.21-27.81, `googlenet` 48.51 (best, agreement 0.54). The collapse measured on `resnet18` (2026-11-08) therefore holds for the plain-conv deep nets as a class; `googlenet` and the AlexNets survive.
  The article's `\pendente` in "2x2 ou 3x3?" carries the 48-arm numbers, its text still the budget_unico ones. Phase 13 Stage B (7 jobs, 835668-835674, `phase_13_bottleneck_fire`) is pending on `tupi` (`Priority`); nothing else of ours runs on PCAD.
- 2026-11-09 (later): the article's "2x2 ou 3x3?" paragraph rewritten on the 48 arms (medians, the F63 collapse of the deep nets, the observer-compounding explanation kept and limited to resnet18; the `\pendente` is gone, a limitation added); PDF rebuilt (19 pages).
  `budget_unico` (14 runs) and `wino_f{23,43,63}_pack` archived with their aggregate CSV: `outputs/pcad/archive_winograd_old_recipe/` and, for the 2026-09-18 local M7 runs, `outputs/local/archive_winograd_old_recipe/`, each with a
  `SUPERSEDED.md`; `build_runs_index` marks 126 rows `superseded=archive_winograd_old_recipe`; `f63_collapse.py` reads the old base from the new path. The configs stay for provenance. PCAD still has the gitignored files at the old
  paths (move them there after it pulls). The `f63_collapse` rerun on another net was not done: it needs the bridge (f44da9a), the new and the old FP32 checkpoint of that net and the dataset on one machine.
- 2026-11-10: PCAD pulled main (`4c114ce`): 405 untracked `phase_14_winograd_*_pack` files and 3 aggregate CSVs moved aside, `git pull --ff-only`, all cmp-identical to the checkout, copies deleted. `budget_unico`'s 75 gitignored checkpoints (+ logs, + the PCAD-only `vgg13_fpga_broken_novbn_20260914`) moved to `outputs/pcad/archive_winograd_old_recipe/budget_unico/` (`mv`, same filesystem); `wino_f*_pack` had no checkpoints. `f63_collapse.py`'s default old path now exists on PCAD. The rerun on another net (`vgg13_fpga`, `googlenet_fpga`) is not done: it needs a CPU Slurm job (the user's go).
- 2026-11-11: **`f63_collapse` on `vgg13_fpga` and `googlenet_fpga`** (CPU, QOS `short`, tupi2: 836097 8:25 / 836098 7:01, COMPLETED; bridge f44da9a, clean). The 2026-11-10 submission
  (835987 / 835988) had failed: `source` under `/bin/sh`, and `--new/--old` default to `resnet18_fpga`'s dirs -- both now passed explicitly (`sbatch --wrap ". .venv/bin/activate && ... --net <n>
  --new outputs/pcad/phase_14_winograd_fp32/<n>/checkpoints --old outputs/pcad/archive_winograd_old_recipe/budget_unico/<n>/checkpoints --out ~/f63_out/f63_collapse_<n>.json"`). The JSONs copied to
  `results/phase_14_winograd_numerics/f63_collapse_<net>.json` (md5 = PCAD's), `~/f63_out` removed. All three nets are at chance in F63 at epoch 0 (new 0.1-0.3 %, old 0.1-0.6 %); what differs is the compounding:
  `vgg13_fpga` compounds like `resnet18_fpga` (observers 11.6-34.2x the clean signal in 5 of 10 convs from the 6th, `x_kept` 21-60 %, `u_kept` 0.1-2.4 %; old base ≤ 4.45x) and stays at chance (arm 0.48 %);
  `googlenet_fpga`, same recipe, does not (≤ 4.32x everywhere, `x_kept` ≥ 89 %, `u_kept` ≥ 29 %) and its arm recovers to 48.51 %. So the epoch-0 accuracy does not predict the arm; whether the signal
  crosses the net does. Article: the "A diferença não é falha de treino" paragraph now covers the three nets; the limitation keeps only "escalas recalibradas não testadas". Next (user's plan, same day):
  `f63_collapse --hw-params f63=f63c` (the calibrated netlist scales, `gate_flags/params_f63c.txt`) on the three nets, and one `qat_wino` arm of `resnet18_fpga` with `hw_params: f63c`.
- 2026-11-11 (later): submitted on PCAD (4636092). `f63_collapse --hw-params f63=f63c` (F63 only, the netlist's calibrated scales; `sv` from
  `sv_hw`, `su` from the netlist; tests/test_phase14_winograd.py covers it) on the three nets, CPU, QOS `short`: 836176 (`resnet18_fpga`),
  836177 (`vgg13_fpga`), 836178 (`googlenet_fpga`) -> `~/f63_out/f63_collapse_<net>_f63c.json`. The QAT arm `phase_14_winograd_f63c_pack`
  (`resnet18_fpga`, the f63 arm with `hw_params: f63c`, outside the 48-arm medians; FP32 copied in as its yaml says) is in
  `~/queue_followups.txt` (`feed_queue.sh`, QOS normal, `--slurm tupi_4090`), fifth of nine. The epoch-0 run says whether the signal now
  crosses the nets; the arm, whether resnet18 leaves chance.
- 2026-11-13: **`f63c` at epoch 0: with the netlist's calibrated scales the signal crosses all three nets.** 836176-836178 COMPLETED 2026-11-11 19:17-19:20
  (tupi6, QOS short, 1-3 min each, bridge f44da9a, clean); the three JSONs synced to `results/phase_14_winograd_numerics/f63_collapse_<net>_f63c.json` (md5 = PCAD's).
  Same measurement as 2026-11-08 / 11-11 (400 calibration train images, first 1000 test images, observers calibrated on the Winograd net's own activations,
  no `qat_wino` epoch), F63 only, `su` / `sv` / `align_base` from `gate_flags/params_f63c.txt` instead of the analytic worst-case shift. Top-1, first 1000 test images:

  | net | base | FP32 | F63 default | F63 `f63c` | F43 default | F23 default |
  |---|---|---|---|---|---|---|
  | `resnet18_fpga` | new (one recipe) | 56.5 | 0.3 | **23.7** | 5.9 | 53.5 |
  | | old (AdamW) | 53.7 | 0.1 | 37.0 | 37.9 | 51.7 |
  | `vgg13_fpga` | new | 56.5 | 0.1 | **16.4** | 3.3 | 54.8 |
  | | old | 48.7 | 0.6 | 28.4 | 21.8 | 46.2 |
  | `googlenet_fpga` | new | 60.9 | 0.3 | **38.1** | 35.4 | 60.5 |
  | | old | 54.8 | 0.5 | 37.8 | 38.8 | 54.3 |

  Per Winograd conv, new base, default -> `f63c` (range over the convs): `absmax_ratio` 1.0-51.2 -> 0.48-3.04 (resnet18), 1.0-34.2 -> 0.66-1.95 (vgg13),
  0.92-4.32 -> 0.66-2.11 (googlenet); `u_kept` 0.00-0.79 -> 0.66-0.96 over the three nets, convs passing under 5 % of U 13 of 19 -> 0 (resnet18) and 5 of 10 -> 0 (vgg13);
  `x_kept` ≥ 0.92; `cos_clean` 0.46-0.96 -> 0.80-0.99 (resnet18); `v_kept` about unchanged (0.91-0.99). No conv of any net or base has an observer over 4x the
  clean signal any more (default: 15 / 6 / 2 convs on the new base). So the analytic worst-case `su` was what starved U and started the compounding;
  with the calibrated shifts no conv starves, the observers stay near the clean signal, and on the new base F63 at epoch 0 is now above the default
  F43 at epoch 0 on all three nets (23.7 vs 5.9, 16.4 vs 3.3, 38.1 vs 35.4). The new base still sits under the old on resnet18 and vgg13 (23.7 vs 37.0,
  16.4 vs 28.4): some of the base difference is left, googlenet shows none. Epoch 0 on 1000 images, not an arm: where QAT takes `f63c` is the arm's
  question (`phase_14_winograd_f63c_pack`, `resnet18_fpga`, job 836205, pending on tupi by priority). The article's limitation "escalas recalibradas
  não testadas" can now say they were tested at epoch 0; its F(6,3) paragraph waits for the arm. `~/f63_out` on PCAD left in place.
  2026-11-14 (user OK): 836205, pending on Priority since 11-11, moved to QOS short (`scontrol update JobId=836205 QOS=short TimeLimit=04:00:00`;
  short's cap is now 4 h, priority 10000; the job sits at priority 32023, top of tupi). Revert: `QOS=normal TimeLimit=1-00:00:00`.
- 2026-11-16: **the `f63c` arm: with the netlist's calibrated scales, `resnet18_fpga` in F63 reaches 54.66 %.** 836205 COMPLETED 2026-11-14 12:46
  (tupi1, QOS short, 3:39 h, 50 of 50 `qat_wino` epochs, best epoch 41, git 05e6277); the run dir synced (no `*.pth`, no logs) with
  `outputs/pcad/aggregates/phase_14_winograd_f63c_pack_comparison.csv`; its copied FP32 logits are md5-identical to `phase_14_winograd_fp32`'s.
  Test top-1, `resnet18_fpga`, one seed: FP32 59.22, F23 59.00 (−0.22), F43 55.26 (−3.96), F63 default 0.56 (−58.66), **F63 `f63c` 54.66 (−4.56)**;
  agreement with FP32 0.67 (F43 0.64, F63 default 0.005). So the F63 collapse was the analytic worst-case shifts, not the tile size: with the
  calibrated ones F63 lands 0.6 pp under F43 (F43 still on the default scales -- `f43` has no calibrated set here). The arm stays outside the
  48-arm medians (`winograd_numerics` reads only `f{23,43,63}_pack`; not rerun, its inputs are unchanged); `runs_index` +2 rows (the FP32 copy
  and the arm, as for every arm). Article: abstract, the methods' Winograd paragraph (one extra arm), a new paragraph after "A diferença ... não é
  falha de treino" (epoch-0 numbers of 2026-11-13 + this arm), "2x2 ou 3x3?", the conclusion, the limitation ("só treinadas em uma rede e não
  testadas em F(4,3)") and future work; `tab:blocos` Winograd 62 -> 63. `~/f63_out` on PCAD still in place.
- 2026-11-16 (later, user's plan `~/.claude/plans/ticklish-wondering-blanket.md`, front B): **the calibrated scales on every net, F(4,3) too.**
  Correction to the entry above: `f43` does have a calibrated set. The bridge's `gate_flags/params_f43v3.txt` is Thomas's F(4,3) synthesis with the
  scale constants calibrated on 2026-10-26 (its header: "Netlist com as constantes de escala CALIBRADAS", tag iscas-2027; `ALIGN_BASE` 9 vs 12 in
  `params_f43`, `SU_FLAT`/`SV_FLAT` lower). `ml/yolov2.py` already names it as f43's calibrated line next to `f63c`, and
  `make_wino_conv("f43", pack=True, hw_params="f43v3")` builds and runs (checked on Hestia; it warns that `SU_FLAT` differs from the analytic `su` by up
  to 3 bits, as `f63c` does). New arm `phase_14_winograd_f43c_pack` (= `f43_pack` + `hw_params: f43v3`, the same 16 nets); `phase_14_winograd_f63c_pack`
  goes from `resnet18_fpga` to the same 16 nets (`resnet18_fpga` done, not resubmitted). `tests/test_config.py` now checks both calibrated arms with
  one rule: the base yaml plus `hw_params`. `scripts/phase14/winograd_numerics.py`: `ARMS` = the 3 analytic arms + `f43c` / `f63c`, each with its own
  rows and median (the 48-arm medians unchanged); figure 01 keeps 3 panels and draws a calibrated arm hollow in its base variant's panel, its median
  dotted. `VARIANTS` stays the 3 analytic arms (`f63_collapse` reads it). Not rerun yet: the outputs change once the arms land. 31 arms,
  ~3.5-4.5 h each (~125 GPU-h), queued behind the 8 Phase 11 FC + BN seeds (PHASE11_LOG "FC + BN column at 3 seeds").
- 2026-11-18: every one of the 31 calibrated arm dirs (`phase_14_winograd_{f43c,f63c}_pack`) holds its net's FP32 `*_best.pth` on PCAD; the feeder
  (`~/queue_followups.txt`) has submitted `f43c` on `vgg_style_fpga` (838470), `alexnet_stacked_fpga` (838483), `repvgg_a0_fpga` (838528), `vgg13_fpga`
  (838534), all pending on tupi behind the 4 Phase 11 FC + BN seed-44 runs; 27 arms left in the feeder (12 `f43c`, 15 `f63c`). None done yet.
- 2026-11-22: **all 31 calibrated arms are done: with the netlists' calibrated scales F(4,3) costs −0.83 pp (median over 16 nets) and F(6,3) −4.58, against −6.30 and −40.09 on the analytic scales.**
  `phase_14_winograd_{f43c,f63c}_pack`, 16 nets each (`resnet18_fpga` f63c from 2026-11-16); `qat_wino_summary.json` dated 2026-11-17..22 on PCAD, the last job
  (838976, `vgg16_k3x3_stride1_5pool2x2_map2_fcdrop_bn`) ended 07:27. `squeue` empty; `~/queue_followups.txt` and `~/queue_phase14.txt` fully in `.done` (50 / 73 lines).
  Synced to the laptop: `rsync -rnc` of both pack dirs against PCAD (no `*.pth`/logs) lists 0 differences; `phase_14_winograd_{f43c,f63c}_pack_comparison.csv` hold the same
  16 rows as PCAD's. `scripts.phase14.winograd_numerics`, `build_runs_index` and `build_cross_phase_results` outputs regenerated (80 rows in `runs.csv` = 5 arms x 16 nets).
  Median d (arm − FP32, test top-1, pp), min..max: F23 −0.16 (−0.69..+3.79) · F43 −6.30 (−8.57..+0.47) · **F43c −0.83 (−1.54..+3.19)** · F63 −40.09 (−59.84..−10.48) · **F63c −4.58 (−6.60..+0.28)**.
  Per net, the calibrated arm beats its analytic arm on 16 of 16 (F43c > F43, F63c > F63); F23 ≥ F43c on 15 of 16 and F43c ≥ F63c on 16 of 16 (median F63c − F43c −3.62 pp).
  No net collapses on `f63c` (worst `wrn_28_2_fpga` −6.60; the 6 nets below −5 pp are `alexnet_final_fire_residual`, `alexnet_fire_bypass`, `alexnet_stacked`, `vgg16_k3x3…_bn`, `vgg_style`,
  `wrn_28_2`); the worst `f43c` is `vgg13_fpga` (−1.54). One seed per arm, so the medians carry no seed spread. The 11 jobs / array tasks that did not end COMPLETED since 2026-11-10 (8 TIMEOUT at 12 h, 2 `f63_collapse` failing in 1 s, 1 guard)
  are all superseded: the TIMEOUTs are the 12 h chunks of the `tr_C4_V10` / `tr_C4q_s1` / `tr_C4q_s2` arrays (each array's last task COMPLETED), `f63_collapse_{vgg13,googlenet}_fpga` re-ran 2026-11-11 (COMPLETED),
  `train-mobilenetv2` was re-run as `-scratch`. Not done: the article (`sec:numerica`, "2x2 ou 3x3?", abstract, limitation, conclusion, future work, `tab:blocos`) still carries the 17 pre-calibration numbers (TODO).
- 2026-11-22 (later): article updated with the 31 calibrated arms (`report/artigo_kernel/`, TODO): F43c −0,8 / F63c −4,6 pp (16 nets) in the abstract, contribution bullet, methods, `sec:numerica`
  (+ figure caption: hollow circles = calibrated, dotted line = their median), "2x2 ou 3x3?", limitations, conclusion; `tab:blocos` Winograd 63 -> 94. Future work: the "train the calibrated scales on F(4,3) and the other nets" item is gone (done).
- 2026-11-23: **why the packed F(6,3) error compounds in some nets and not in others -- probes added, the runs are pending.**
  *Mechanism, read in `qat_wino.py` (bridge f44da9a):* `su` is a constant per (variant, `u_w`) -- the analytic worst case with the input range fixed at 127 -- and does NOT follow the observer; the observer is an EMA (momentum 0.05)
  of the batch max |x|. So the loop is: error -> rare large activations -> observer max up -> x_q uses few INT8 levels -> U = Bt x B small -> the fixed `su` zeroes it (`u_kept`) -> more error.
  *Already in the tracked JSONs (new base, F63, default scales):* ln(observer / clean max) per Winograd conv grows +0.206 on `resnet18_fpga` (x1.23), +0.411 on `vgg13_fpga` (x1.51), -0.033 on `googlenet_fpga` (x0.97);
  `u_kept` < 0.2 from the 5th / 4th conv, never on googlenet; with `f63c` the observer / clean ratio tops at 3.0 / 1.9 / 2.1. Over the 16 nets the F63 arm is 0.4-0.6 % on the six deep plain-3x3 nets, 4.2 `repvgg_a0`,
  11-28 on the AlexNet-class nets (Fire / Bottleneck 21-28, `alexnet_stacked` 11.2), 48.5 `googlenet`. A correlation only: the number of 3x3 convs varies too.
  *Hypotheses* (plan `~/.claude/plans/glimmering-doodling-cascade.md`): A the max estimator is the weak link (error makes outliers; test `p999_ratio` vs `max_ratio` and a 99.9th-percentile observer), B the observer loop is necessary
  (observers calibrated on the FP32 activations), C the count of consecutive Winograd convs (Winograd on every second conv), D 1x1 reduce convs filter the error (relative drift at every conv, exact and Winograd).
  *Decision rules, fixed before the numbers:* `p999` takes resnet18 / vgg13 to >= ~20 % at epoch 0 (as `f63c`: 23.7 / 16.4) -> A; `clean` survives -> the loop is the cause, collapses -> the worst-case `su` per layer suffices;
  `every2` leaves the per-conv growth at ~x1.2 -> a local property of the layer, not of the chain; nothing separates -> keep the question open and report the table. Epoch 0 on 1000 images does not predict the arm
  (googlenet 0.3 -> 48.5 %), so the per-layer trajectories (`absmax_ratio`, `u_kept`, `drift`) are the criterion; saying where QAT goes needs an arm (not planned).
  *Code (5c8351c):* `scripts/phase14/f63_collapse.py` gets `--wino-on all|every2` (the others swapped back to exact FP32 convs), `--observer own|clean|p999`, `--variants`, `--new-only`; per layer `cin`, `drift`, `max_ratio`,
  `p999_ratio`, `obs_over_p999`; per variant `conv_gain` (relative drift at the input and output of every Conv2d); `main()` seeds torch (post_shift draws a 1M-element `randint` sample on large layers); defaults unchanged.
  `tests/test_phase14_winograd.py::test_f63_probe_helpers` (no bridge needed). Smoke-tested on a random net with real `qat_wino` layers (bridge 3a15cd0 on Hestia -- not for results).
  *Jobs (PCAD, CPU, no training):* `~/f63_probe/run.sh <net>` runs `default`, `every2`, `clean`, `p999`, `f63c` in sequence on one node -> `~/f63_probe/f63_probe_<net>_<mode>.json`. 840195 (resnet18) sat PENDING on `tupi` (64 of 64 CPUs taken,
  the tupi3-6 nodes have 8) and was cancelled; resubmitted with `-p shared,tupi --exclude=tupi4 -q short`: 840197 resnet18 (limit 1:30 -- a user cannot raise it; may time out on the last modes), 840199 vgg13, 840200 googlenet
  (3:00). 840197 runs on `bali2`, an **Intel Xeon E5-2650 (2012, AVX only)**; the 2026-11-08 / 11 JSONs ran on tupi nodes, so a mismatch in the regression may be the CPU, not the code (rerun `default` on a tupi node to tell).
  *Regression:* the `default` JSON must match `results/phase_14_winograd_numerics/f63_collapse.json` (`new.f63`): `absmax_ratio`, `x_kept`, `u_kept`, `v_kept`, crests to 1e-4, `cos_clean` / top-1 loosely (post_shift's random draw).
  *When they land:* rsync the JSONs to `results/phase_14_winograd_numerics/f63_probe_<net>_<mode>.json` (md5 = PCAD's), a table per net and mode, the decision rules above, then `sec:numerica` (replace "Não medimos por que...") and the future-work item;
  delete `~/f63_probe` on PCAD.
- 2026-11-23 (housekeeping): PCAD pulled main (`6f806a8`, then `5c8351c`): 376 untracked clashing files (FC + BN seeds 43 / 44, `f43c` / `f63c`) moved aside, `git merge --ff-only`, all 376 `cmp`-identical, copies deleted; the 3 aggregate CSVs
  PCAD had modified (re-evaluation, last-digit noise) are kept in `~/dnn_study_prepull_untracked_20261123/csv_modified/`. Article audit (read-only, ~190 numbers against `all_runs.csv` / `runs.csv` / `medians.csv`): no wrong result number;
  two imprecisions fixed in the article and four stale lines in `docs/plans/BEST_MODELS.md` (300a7eb). The 27 files that existed only on Hestia (Phase 7 SSD checkpoints, Phase 9 / legacy resume files, logs; 1.16 GB) copied to the same
  relpaths on PCAD, md5-identical.
- 2026-11-24: **the F(6,3) probes, closed (plan `~/.claude/plans/sleepy-toasting-cat.md`).** 840197 / 840199 / 840200 COMPLETED on `bali2` (1:09 / 1:04 / 1:03), all 15 JSONs written.
  *The regression above could not pass, and not because of a bug.* In all six pairs (3 nets x `default` / `f63c`) the new JSON equals the tracked one up to some layer and then drifts (resnet18 `default` from the 7th
  Winograd conv, `layer1.1.conv2`: `absmax_ratio` 14.36 vs 14.39, growing to 60.6 vs 51.2 at `layer4.1.conv1`, top-1 0.6 vs 0.3; vgg13 `f63c` equal to 2.7e-6 everywhere); `cos_clean` and the crests, which see no draw, agree to <= 1e-5.
  Cause: post_shift's 1M-element `torch.randint` sample (`qat_wino.py` l.507) can round one post_shift the other way, and every later layer inherits it; the tracked runs set no torch seed, and **this torch (2.5.1) starts each
  process from a different default seed** (`torch.initial_seed()` differs per run, checked), so they cannot be replayed bit for bit. The 1e-4 rule is dropped. In its place, fixed before the numbers:
  R1 (code) -- the code of 4636092 (which wrote the tracked JSONs) and the current code, same node, torch seed 0 set after the same imports (the `model_registrations` import draws from the RNG), F63 on both bases:
  every field the old code writes must be exactly equal, else 5c8351c changed the measurement; R2 (CPU) -- the current code at seed 0 on `draco1` (Xeon E5-2640 v2) vs `bali2`'s seed-0 JSON on the three nets. Both are
  AVX-only Xeons (tupi1/2 are E5-2620 v4 with AVX2, tupi3-6 i9-14900KF), so R2 does not test against the CPUs the tracked JSONs ran on (tupi had 0 of 64 CPUs free for hours, so a tupi run was left out; the tracked JSONs,
  which ran on AVX2 machines, serve as that comparison below). Draw spread: torch seeds 1 and 2 of all five modes on `bali2` (the seed-0 CPU), the calibration images staying seed 0's; only what holds over every draw counts.
  *Code (305920b):* `f63_collapse --torch-seed` (the global torch seed only) and `torch_seed` + `capture_provenance()` (host, CPU model, git hash, Slurm job) in every JSON. `scripts/phase14/f63_probe_summary.py` -> `results/phase_14_winograd_numerics/f63_probe_summary.csv`:
  per net x mode x draw, top-1, growth per Winograd conv = exp(least-squares slope of ln `absmax_ratio`; reproduces the +0.206 / +0.411 / -0.033 above), max `absmax_ratio`, min `x_kept` / `u_kept`, median `conv_gain`
  drift_out / drift_in over Winograd / exact 1x1 / exact 3x3 convs; the tracked `f63_collapse*.json` enter as draw "unseeded". Test `test_f63_probe_summary_row`.
  *Jobs (QOS `short`, 8 CPUs):* `~/f63_probe/run.sh <net> <seed>` 840357 / 840358 (resnet18 s1 / s2), 840360 / 840361 (vgg13), 840363 / 840364 (googlenet) on `-w bali2`; `~/f63_probe/check.sh <net>` 840359 (resnet18, R1 + R2),
  840362 (vgg13), 840365 (googlenet) on `-w draco1`. Seed-0 JSONs renamed `f63_probe_<net>_<mode>_s0.json`.
  **R1 and R2: exactly equal.** R1 (840359, 11:06-11:33): the code of 4636092 and the current code give the same top-1 and the same value in all 133 fields of each base (new 0.6 %, old 0.3 %; FP32 56.5 / 53.7), so the probes
  did not change the measurement. R2 (840359 / 840362 / 840365): draco1 and bali2 at seed 0 are bit-identical on the three nets (228 / 120 / 264 layer fields, top-1 and every `conv_gain` row). Kept as
  `f63_probe_<net>_default_s0_draco1.json` (resnet18's has both bases). With R2 equal, the two googlenet seed jobs pending on bali2 (840363 / 840364) were moved to draco1 (`scontrol update ReqNodeList`, 11:35).
  **Seeds: the draw almost never matters; the machine does.** 840357 / 58 / 60 / 61 (bali2, 1:10-1:14) and 840363 / 64 (draco1, 0:19) COMPLETED, 30 JSONs (md5 = PCAD's, provenance 305920b clean). Seeds 0 / 1 / 2 are
  bit-identical in 14 of the 15 net x mode cells; the exception is resnet18 `f63c` seed 2 (from `layer1.1.conv2`; top-1 23.5 vs 24.4). Yet the tracked JSONs differ from seed 0 in 5 of 6 pairs, and even `w_crest`, a function
  of the same weights only, differs by 8e-8 to 1.1e-7 in 3-5 layers of every pair, while bali2 and draco1 are bit-identical: the AVX2 machines the tracked runs used (laptop, tupi2, tupi6) and the AVX-only Xeons compute
  different floats (presumably torch's AVX2 kernels vs its default ones; the thread count may count too), and a ~1e-7 difference sometimes flips a rounding that every later layer inherits. So the machine, not the draw,
  explains most of the 2026-11-23 mismatch. Its size: resnet18 `default` max `absmax_ratio` 51.2 (laptop) vs 60.6, top-1 0.3 vs 0.6; vgg13 top-1 0.1 vs 0.8; resnet18's old base max 3.74 vs 5.13; `f63c` top-1 23.5-24.4 /
  16.4 / 38.1-38.4. No conclusion below changes over the 3-5 draws of a cell (seeds, draco1, tracked).
  *Table* (`results/phase_14_winograd_numerics/f63_probe_summary.csv`, `python -m scripts.phase14.f63_probe_summary`; min-max over the draws; top-1 at epoch 0 on 1000 test images; growth per Winograd conv; gain = median
  drift_out / drift_in of `conv_gain`):

  | net | mode | top-1 % | growth | max obs. ratio | min `u_kept` | gain F63 | gain exact 1x1 | gain exact 3x3 |
  |---|---|---|---|---|---|---|---|---|
  | resnet18 | default | 0.3-0.6 | 1.23-1.24 | 51-61 | < 1e-4 | 1.32 | 1.11 | - |
  | resnet18 | every2 | 2.0 | 0.89 | 1.84 | 0.33 | 1.17 | 0.96 | 0.67 |
  | resnet18 | clean | 0.6 | 0.99 | 1.17 | 0.32 | 0.92 | 0.99 | - |
  | resnet18 | p999 | 7.8 | 0.96 | 1.00 | 0.51 | 0.85 | 0.98 | - |
  | resnet18 | f63c | 23.5-24.4 | 0.94 | 3.04 | 0.68-0.69 | 0.80 | 0.96 | - |
  | vgg13 | default | 0.1-0.8 | 1.51 | 34.1-34.2 | 6e-4 | 1.27 | - | - |
  | vgg13 | every2 | 0.8 | 1.15 | 1.79 | 0.36 | 1.34 | - | 0.59 |
  | vgg13 | clean | 0.9 | 1.00 | 1.06 | 0.37 | 0.93 | - | - |
  | vgg13 | p999 | 6.1 | 0.97 | 1.00 | 0.52 | 0.82 | - | - |
  | vgg13 | f63c | 16.4 | 0.94 | 1.95 | 0.66 | 0.80 | - | - |
  | googlenet | default | 0.2-0.3 | 0.95-0.97 | 4.32 | 0.29-0.32 | 1.10 | 0.85 | - |
  | googlenet | every2 | 5.3 | 0.96 | 1.27 | 0.36 | 1.04 | 0.82 | 0.92 |
  | googlenet | clean | 1.1 | 1.00 | 1.11 | 0.34 | 1.09 | 0.84 | - |
  | googlenet | p999 | 22.3 | 0.98 | 1.00 | 0.53 | 1.01 | 0.82 | - |
  | googlenet | f63c | 38.1-38.4 | 0.97 | 2.11 | 0.68-0.70 | 0.96 | 0.82 | - |

  *Decision rules (fixed 2026-11-23):* **A no** -- `p999` leaves resnet18 / vgg13 at 7.8 / 6.1 % (googlenet 22.3): the 99.9th-percentile observer stops the growth (ratio <= 1, `u_kept` >= 0.51) but the max estimator is not
  the weak link by itself. **B: the loop is necessary for the compounding** -- by top-1 `clean` collapses (0.6 / 0.9 / 1.1 %), by the trajectories (the criterion fixed above) it survives (observers <= 1.17x, `u_kept` >= 0.32,
  growth ~1.0); the per-layer error with the worst-case `su` alone still leaves epoch 0 at chance, as it does googlenet `default`, which QAT takes to 48.5 %. **C: a property of the chain, not of the layer** -- with F63 on every
  second conv the growth falls from x1.23 / x1.51 to x0.89 / x1.15 and the max observer ratio from 61 / 34 to 1.8 / 1.8; the convs swapped back to exact 3x3 shrink the relative drift (median x0.67 / x0.59) while each F63
  conv grows it (x1.17-1.34). **D supported** -- googlenet's exact 1x1 convs shrink the drift (x0.82-0.85 in every mode); after its three stem convs, each of its other 19 F63 convs comes right after an exact 1x1 (module
  order), against 15 of 19 right after another F63 conv in resnet18 and 9 of 9 in vgg13, and its F63 convs grow the drift less (x1.10 vs 1.32 / 1.27).
  *Answer:* the error compounds where F63 convs follow one another with nothing between them that shrinks it, and the observers, calibrated on the error-carrying activations, follow it up; googlenet puts an exact 1x1
  before each one. Any of `every2`, `clean`, `p999` stops the compounding; none takes resnet18 / vgg13 out of chance at epoch 0, and whether QAT would (as for googlenet) needs an arm -- the article's future work, not planned.
  *Article* (`sec:numerica`): "Não medimos por que..." replaced by a paragraph with this answer; the numbers it cites that change with the machine now hold for every draw ("14 a mais de 50 vezes", "1\% a 57\%",
  "no máximo 5 vezes na anterior", `f63c` "cerca de 24\%, 16\% e 38\% ... contra menos de 1\%"); the future-work item now asks whether exact convs between the Winograd ones avoid the collapse after QAT. Compiled, no error.
  *Article, later the same day (plan `~/.claude/plans/recursive-weaving-dawn.md`):* every number of `sec:numerica` re-checked against all draws (seeds 0-2, draco1, tracked); all hold except
  "no máximo 5 vezes na anterior" (the old base reaches 5.13 on the seeded draws, 3.74 tracked) -> "no máximo cerca de 5 vezes". The mechanism carried to the rest of the text: the contribution bullet (the
  error grows from one F(6,3) conv to the next), the methods (what the epoch-0 probes measure: 3 nets, 400 calibration images, observer vs clean max, transformed tiles kept, per-conv gain, 1000 test images,
  one change at a time), "2x2 ou 3x3?" ("as redes profundas ficam inutilizáveis" -> 7 of 8 deep nets, the exception GoogLeNet with an exact 1x1 before almost every F(6,3) conv; `runs.csv`: six at
  0.41-0.56 %, RepVGG 4.21, GoogLeNet 48.51), limitations (the mechanism comes from 3 nets at epoch 0 only) and reproducibility (the CPU probes are not bit-identical across processor types; cited
  numbers hold for every draw). Abstract, conclusion and design list unchanged. Checked by script against HEAD: no number removed, cites / labels identical, +1 `\ref{sec:numerica}`, 30 floats
  byte-identical; compiled with no error or warning, 22 pp; tests/test_artigo_trim.py 21 passed.
- 2026-11-24 (evening): **article closing items and the every2 arm.**
  *Article:* the acknowledgments name the first author's CNPq scholarship (user). The simulator now cites the group's published F(2,3) accelerator
  (Schmitz, Picinin, Pereira, Grellert, SBCCI 2026, entry copied from the OJCAS draft's `schmitz_sbcci_2026` in the Winograd-FPGA repo), as "a versão F(2,3) do
  acelerador está descrita em [3]" (F(4,3) / F(6,3) are unpublished). The "estudo anterior do grupo" (+0.05 / -5.1 / -18.9 pp, resnet18 37.5 %) has no
  publication -- only the internal report `docs/relatorios/relatorio_avaliacao_redes.pdf` of that repo -- so it reads "Um estudo anterior nosso, não publicado".
  The author e-mail stays as it is (user). Checked against HEAD (no number removed, +1 cite, 30 floats identical), 22 pp, no warning, test_artigo_trim 21 passed.
  *The every2 arm (user OK; the article's future-work item):* `phase_14_winograd_f63_every2_pack` = `phase_14_winograd_f63_pack` + `qat_wino.wino_on: every2` on
  resnet18_fpga / vgg13_fpga (the two nets the probes measured that collapse in the f63 arm: 0.56 / 0.48 %, FP32 59.21 / 58.39). Packed F(6,3) on the 1st, 3rd, ...
  eligible conv in module order, the others exact FP32 convs, as the qat_wino model keeps every non-eligible conv: resnet18 10 of 19 Winograd, vgg13 5 of 10
  (checked on the real nets with the bridge's convert). One swap for the arm and the probes: `wino_mask` / `to_exact` moved from `f63_collapse.py` to
  `ml/winograd_bridge.py` with `keep_winograd()`, which `load_qat_wino_model` applies when `QATWinoConfig.wino_on != "all"` (logged) and `f63_collapse` calls;
  tests `test_keep_winograd`, `test_config` (the arm = f63_pack but name / wino_on / models). Same recipe, analytic scales, one seed.
  *Decision rule, fixed before the numbers:* test top-1 < 5 % = still collapses (the exact convs in between do not save it after QAT); otherwise they do,
  reported as arm - FP32 and against the calibrated f63c arm (54.66 / 53.78). every2 also halves the number of F(6,3) convs: the arm does not separate
  "chained" from "how many", and the text must say so.
  *Queued 2026-11-24 ~17:00:* PCAD pulled `e90a2fe` (ff, no clash); FP32 of both nets copied from `phase_14_winograd_fp32` (cmp-identical, the same
  checkpoint the f63 arm used); bridge `~/winograd_bridge_m7` f44da9a (BRIDGE_COMMIT.json, clean); dry-run `--exclude tupi4`. Jobs **840409**
  (resnet18_fpga) and **840410** (vgg13_fpga), `tupi_4090`, pending on resources. Past f63 arms took 1:03-1:13, f63c 2:50-3:40. First check once a job
  starts: its `qat_wino_<net>.log` must say `wino_on=every2: 9 conv(s) back to exact` (resnet18) / `5` (vgg13).
  *CNPq, corrected the same evening:* CNPq's RN-017/2006 (bolsas por quota, IC included), item 5.3, prescribes the expression "in the language of the work":
  "O presente trabalho foi realizado com apoio do CNPq, Conselho Nacional de Desenvolvimento Científico e Tecnológico - Brasil" if published individually,
  "Bolsista do CNPq - Brasil" if co-authored (RN-028/2015 5.9, individual grants, adds the process number). Both reports are co-authored, so the free sentence in the
  acknowledgments became "Bolsista do CNPq -- Brasil" under the first author's name in the author block of `artigo_kernel.tex` and `ic_report.tex` (22 / 24 pp, no warning).
- 2026-11-28: **the every2 arm is in: the exact convs in between save both nets after QAT too.** PCAD 840409 (`resnet18_fpga`, 2:26:32) and 840410
  (`vgg13_fpga`, 1:45:54), both on tupi2, COMPLETED 0:0 on 2026-11-26; `qat_wino` 50 of 50 epochs (best epoch 41 / 44), the summaries' config says
  `wino_on: every2`. Synced (18 files + `aggregates/phase_14_winograd_f63_every2_pack_comparison.csv`, which the laptop lacked). Test top-1:

  | net | FP32 | f63 (all) | **every2** | f63c | f43 | every2 − FP32 | every2 − f63c |
  |---|---|---|---|---|---|---|---|
  | resnet18_fpga | 59.22 | 0.56 | **44.51** | 54.66 | 55.26 | −14.71 | −10.15 |
  | vgg13_fpga | 58.37 | 0.48 | **46.17** | 53.78 | 53.87 | −12.20 | −7.61 |

  By the rule fixed before the numbers (< 5 % = still collapses) the exact convs in between **do** stop the collapse after QAT, as the probes showed at
  epoch 0, but the arm stays 7.6-10.2 pp under the calibrated scales: the worst-case scales still cost a lot on the F(6,3) convs that are left. The arm
  also halves the F(6,3) convs (10 of 19 on resnet18, 5 of 10 on vgg13), so it does not separate "chained" from "how many" -- the article says so
  (`sec:numerica`, "2x2 ou 3x3?", limitations) and the future-work item became exactly that question. (The FP32 the 2026-11-24 entry quoted as
  59.21 / 58.39 is 59.22 / 58.37 in `phase_14_winograd_fp32`'s summaries; the table uses those.) `winograd_numerics` does not read the slug (own
  experiment): compared by hand above. Article: abstract and the "Dados" subsection 338 -> 340 runs, `tab:blocos` + one row (Winograd 94 -> 96, total 340),
  methods one sentence, `sec:numerica` the result + the caveat, the ResNet-18 sentence of the calibrated paragraph, "2x2 ou 3x3?", limitations, future
  work. BEST_MODELS item 9 and the 2026-12-02 slides (340 runs, the Winograd note, next steps) too.
- 2026-11-28 (later): **the firsthalf arm -- "chained" vs "how many" (user OK: "faça isso para deixar o artigo bem fechado").** every2 keeps
  10 / 5 F(6,3) convs alternated with exact ones; `phase_14_winograd_f63_firsthalf_pack` keeps the same number in a row: `wino_on: firsthalf`
  = the first ceil(n/2) eligible convs in module order (`ml/winograd_bridge.wino_mask`, one line; `keep_winograd` and the arm's loading path
  unchanged). Checked on the real nets with the bridge's `convert`: resnet18_fpga 10 of 19 Winograd, `conv1.0` .. `layer2.1.conv1` (every2:
  `conv1.0`, `conv1.6` and every block's `conv2`); vgg13_fpga 5 of 10, `features.0` .. `features.14` (every2: `features.0/7/14/21/28`). Same
  recipe, analytic scales, one seed, the f63 arm's FP32 checkpoint; tests `test_phase14_winograd` (mask + swap) and `test_config` (the arm =
  f63_pack but name / wino_on / models). Cost: 2 QAT runs, ~2-2.5 h each on a 4090 (every2: 2:26 / 1:46).
  *Decision rule, fixed before the numbers* (per net, test top-1 after the 50 QAT epochs, against every2's 44.51 / 46.17 and all-F63's
  0.56 / 0.48): < 5 % = the chain collapses (the same count collapses in a row and not alternated: "chained", not "how many"); within
  ±2 pp of every2 (2.5x the ±0.8 seed band; both arms have one seed) = the count, not the chain; otherwise both, reported as the gap.
  Caveat for the text either way: firsthalf also moves every F(6,3) conv to the first half of the net (the larger maps), which every2
  spreads over the whole depth, so "chained" comes with "early".
  *Queued 2026-11-28:* PCAD pulled `2e41b55` (ff, code clean); FP32 of both nets copied from `phase_14_winograd_fp32` (cmp-identical, the
  same checkpoint every2 used); bridge `~/winograd_bridge_m7` f44da9a (BRIDGE_COMMIT.json, clean); dry-run `--exclude tupi4`. Jobs
  **841757** (resnet18_fpga) and **841758** (vgg13_fpga), `tupi_4090`. Check: the Slurm `.err` must say `wino_on=firsthalf: 9 conv(s)
  back to exact` (resnet18) / `5` (vgg13) -- every2's line is in `outputs/pcad/logs/phase_14_winograd_f63_every2_pack/*.err`, not the run's log.
- 2026-11-29: **the firsthalf arm is in: the same count of F(6,3) convs in a row loses less than alternated.** PCAD 841757 (`resnet18_fpga`,
  2:30:00) and 841758 (`vgg13_fpga`, 3:07:51), both on tupi5, COMPLETED 0:0 on 2026-11-28; `qat_wino` 50 of 50 epochs (best epoch 37 / 45), the
  summaries' config says `wino_on: firsthalf`, and the Slurm `.err` the check asked for: `9 conv(s) back to exact FP32` (`layer2.1.conv2` ..
  `layer4.1.conv2`) / `5` (`features.17` .. `features.31`). The jobs started after PCAD pulled `8f31f16` (analysis and figures only; the
  summaries record it). Synced (18 files + `aggregates/phase_14_winograd_f63_firsthalf_pack_comparison.csv`, which the laptop lacked; md5 = PCAD).
  Test top-1:

  | net | FP32 | f63 (all) | every2 | **firsthalf** | f63c | firsthalf − FP32 | firsthalf − every2 | firsthalf − f63c |
  |---|---|---|---|---|---|---|---|---|
  | resnet18_fpga | 59.22 | 0.56 | 44.51 | **50.90** | 54.66 | −8.32 | +6.39 | −3.76 |
  | vgg13_fpga | 58.37 | 0.48 | 46.17 | **51.02** | 53.78 | −7.35 | +4.85 | −2.76 |

  By the rule fixed before the numbers, neither reading: not < 5 % (the chain does not collapse) and not within ±2 pp of every2. The gap is
  "both, reported as the gap", but it points away from "chained": in a row the same convs lose 4.9-6.4 pp *less* than alternated (6-8x the
  ±0.8 seed band; one seed each). So half the convs in F(6,3) in a row neither collapse nor cost more, and the collapse needs F(6,3) on all of
  them (or on the second half too). The caveat of the entry above now carries the result: firsthalf also puts every F(6,3) conv early, so the
  gap to every2 may be position (every2 has F(6,3) convs in the second half), not the chain; the article says so (`sec:numerica`, limitations)
  and the future-work item became "chained" vs "where". Agreement with the FP32 net on the test set 0.617 / 0.629 (every2 0.491 / 0.527).
  `winograd_numerics` does not read the slug (own experiment; its outputs are unchanged): compared by hand above. Article: abstract, "Dados" and
  `tab:blocos` 340 -> 342 (Winograd 96 -> 98, the every2 row now "metade das convoluções, 4"), methods, `sec:numerica`, "2x2 ou 3x3?",
  limitations, future work; PDF 22 -> 23 pp (the closing floats, Figs. 20-21, moved to a page of their own). BEST_MODELS item 9, TODO, the 2026-12-02 slides (342 runs, the
  Winograd note, next steps), runs_index +4 rows (the 54 sparse-hidden archive rows merged back from git).
- 2026-11-29 (later): **the lasthalf arm -- "chained" vs "where" (user OK: "Faça os dois", with the placement figure).** firsthalf kept
  every2's count of F(6,3) convs in a row at the start of the net; `phase_14_winograd_f63_lasthalf_pack` keeps the same count in a row at the
  end: `wino_on: lasthalf` = the last ceil(n/2) eligible convs in module order (`ml/winograd_bridge.wino_mask`, one line; `keep_winograd` and
  the arm's loading path unchanged). resnet18_fpga 10 of 19, `layer2.1.conv1` .. `layer4.1.conv2` (index 9, `layer2.1.conv1`, is in both
  halves: n = 19 is odd and the count is every2's); vgg13_fpga 5 of 10, `features.17` .. `features.31`: the names are firsthalf's `.err` list of
  convs sent back to exact (plus index 9 on resnet18), since the bridge is not on the laptop; the job's `.err` is the check. Same recipe,
  analytic scales, one seed, the f63 arm's FP32 checkpoint; tests `test_phase14_winograd` (mask + swap) and `test_config` (the arm = f63_pack
  but name / wino_on / models). Cost: 2 QAT runs, ~2.5-3 h each on a 4090 (firsthalf 2:30 / 3:08).
  *Decision rule, fixed before the numbers* (per net, test top-1 after the 50 QAT epochs, against firsthalf's 50.90 / 51.02 and every2's
  44.51 / 46.17; ±2 pp = 2.5x the ±0.8 seed band, every arm one seed): < 5 % = the chain collapses at the end and not at the start ("where"
  decides, and all-F63's collapse is the late convs'); within ±2 pp of firsthalf = the position does not matter for a chain this long, so
  firsthalf's lead over every2 is the chain itself (in a row costs less than alternated); >= 5 % and <= every2 + 2 pp = the position (the late
  F(6,3) convs cost, and every2 has half of its F(6,3) convs late); above firsthalf + 2 pp = the end tolerates F(6,3) better than the start
  ("where", the other way); otherwise (between every2 + 2 and firsthalf − 2: 46.51-48.90 / 48.17-49.02) both, reported as the gap.
  *Queued 2026-11-29:* PCAD pulled `393bb19` (ff; the 19 firsthalf files committed from the laptop sat there untracked: moved aside, pulled,
  cmp-identical, copies deleted); FP32 of both nets copied from `phase_14_winograd_fp32` (cmp-identical to firsthalf's copy); bridge
  `~/winograd_bridge_m7` f44da9a (BRIDGE_COMMIT.json, clean); dry-run `--exclude tupi4`. Jobs **841852** (resnet18_fpga) and **841853**
  (vgg13_fpga), `tupi_4090`. Check: the Slurm `.err` must say `wino_on=lasthalf: 9 conv(s) back to exact FP32` from `conv1.0` up to the conv
  before `layer2.1.conv1` (resnet18) / `5` = `features.0` .. `features.14` (vgg13).
- 2026-11-29 (figure): **`02_f63_placement.png`, the placement arms in one picture (user: "criar e/ou alterar algum gráfico para incluir
  esses números novos").** `scripts.phase14.winograd_numerics` now also writes `placement.csv` and figure 02: per net (resnet18_fpga,
  vgg13_fpga) one row per finished arm (all F(6,3) / every2 / firsthalf / lasthalf, analytic scales), its eligible convs from input to output
  (filled = F(6,3), hollow = exact; the mask is `wino_mask`'s, the one the arm trains with) and its test top-1, FP32 dashed (recomputed from
  the logits as figure 01: 59.21 / 58.39). f63c left out on purpose: another factor (the scales), not the placement. lasthalf's rows appear on
  the script's next run. Figure 01 redrawn identical. Test `test_placement_arms`. Article: `fig:posicao` (Fig. 16, \columnwidth) beside the
  every2 / firsthalf paragraph, PDF stays 23 pp; slides: a frame of its own after "Winograd no Acelerador" (15 slides), whose note is back to
  its short form.
- 2026-11-29 (wave): **six more placement arms, 12 QAT runs (user OK: all four options asked, "E por que só do F(6,3)? Não podemos usar
  outros, como o F(2,3) e F(4,3)?").** Designed while lasthalf runs (still at chance at epoch 2: 0.89 / 1.10 % val, where firsthalf had ~44 %);
  each arm is informative whatever lasthalf ends at. Code: `wino_on: every3` and by name, `only:<names>` / `except:<names>` (the convs named or
  under the name, `ml/winograd_bridge.wino_keep`; one yaml carries both nets' names, at least one must match), and `rest_variant` (the convs
  wino_on leaves out get a second `qat_wino.convert` with that variant instead of exact FP32: convert() replaces only plain nn.Conv2d, and the
  run fails unless it converted exactly the convs sent back). All on both nets, analytic scales, one seed, the f63 / f43 arm's FP32 checkpoint.
  Decision rules, fixed before the numbers (per net, test top-1 after 50 QAT epochs; ±2 pp = 2.5x the ±0.8 seed band):
  - `f63_firsthalf_f23rest` (firsthalf, the other half packed F(2,3)): within ±2 pp of firsthalf (50.90 / 51.02) = F(2,3) in the rest costs
    ~nothing on top, the mixed-tile net costs what firsthalf costs; more than 2 pp below = the two tiles' errors add up (gap reported).
  - `f63_laststage` (F(6,3) on layer4 = 4 of 19 / features.28, .31 = 2 of 10): < 5 % = the last stage alone is SUFFICIENT for the collapse;
    otherwise not (gap to FP32 reported). *Superseded by the amendment below, before any laststage number.*
  - `f63_notlaststage` (every eligible conv but the last stage: 15 of 19 / 8 of 10): < 5 % = the last stage is not NECESSARY (many F(6,3)
    convs collapse anyway); >= 5 % = keeping the last stage exact avoids the collapse, and then vs firsthalf: within 2 pp = the convs between
    the first half and the last stage cost little.
  - `f63_every3` (7 of 19 / 4 of 10, spread; it keeps 2 of layer4's 4 convs and features.31): > every2 + 2 pp (44.51 / 46.17) = fewer
    spread convs cost less (a dose curve with all and every2); within ±2 pp = going from 10 to 7 convs does not help.
  - `f43_firsthalf` / `f43_lasthalf` (F(4,3), 10 of 19 / 5 of 10 each; f43 on all 55.26 / 53.87, FP32 59.22 / 58.37): lasthalf more than 2 pp
    under firsthalf = the late convs are fragile for F(4,3) too; within ±2 pp = no position effect resolvable for F(4,3) at one seed.
  Figure 02 draws every F(6,3) arm (the mixed row's other half light blue, F(2,3)); the F(4,3) halves go to `placement.csv` only. With 8
  rows per net the squares crowd at \columnwidth: redo the layout (nets side by side, figure*) when the rows are in. Cost: 12 QAT runs,
  ~1-3 h each on a 4090; fed by `scripts/pcad/feed_queue.sh ~/queue_phase14.txt` (MAX 8 with the 2 lasthalf jobs), in this order: mixed,
  laststage, notlaststage, every3, F(4,3) halves.
- 2026-11-29 (amendment, 09:55, user OK "Sim faça a correção"): **lasthalf does not collapse, so the laststage rule is restated before any
  laststage number** (841858 / 841859 still pending, no log). lasthalf left chance from epoch 4-5 (val, resnet18 / vgg13: ep 3 2.04 / 1.29,
  ep 5 9.35 / 13.36, ep 10 20.33 / 37.98, ep 18 / 15 31.66 / 44.14; every2 at ep 10 37.86 / 43.17, firsthalf 49.73 / 49.46): the "at
  chance at epoch 2" above was early, not a collapse, and the lasthalf rule is read at epoch 50 as fixed. A 4- / 2-conv laststage arm will
  almost surely not collapse either, so its "< 5 % = sufficient for the collapse" tells nothing. New rule (per net, test top-1 after 50
  QAT epochs, against lasthalf's final number): within ±2 pp of lasthalf = the last stage alone carries the late half's cost; more than
  2 pp above lasthalf (nearer FP32) = the late cost is spread over the second half (gap reported); more than 2 pp below = the last stage
  costs more alone than inside the late chain (reported as such). The notlaststage rule stands: all-F63 collapses, so "is the last stage
  necessary for it" is still the question. The laststage yaml's header said "the collapse the lasthalf arm showed": corrected (comment
  only; the config is unchanged, so the queued jobs are not affected).
- 2026-11-30: **lasthalf and the wave are in -- all 14 runs, position and count both matter.** PCAD 841852 / 841853 (lasthalf) and
  841856-841861, 841867 / 841868, 841870 / 841872, 841883 / 841886 (wave), all `COMPLETED 0:0` on 2026-11-29, 50 of 50 epochs, RTX 4090
  (tupi1 / 2 / 5 / 6), clean trees (`393bb19` the two lasthalf, `c7df4aa` one, `fa14bf4` the other 11); each Slurm `.err` names the
  convs its `wino_on` sent back (and, for the mixed arm, the F(2,3) conversion), no traceback; the feeder ended "queue empty".
  Synced to Hestia (133 files, md5-identical to PCAD). Test top-1 (%) after the 50 QAT epochs, one seed each (convs in the variant:
  resnet18_fpga of 19 / vgg13_fpga of 10):

  | arm | convs | resnet18 | vgg13 |
  |---|---|---|---|
  | f63 (all) | 19 / 10 | 0.56 | 0.48 |
  | f63_notlaststage | 15 / 8 | 46.17 | 4.00 |
  | f63_every2 | 10 / 5 | 44.51 | 46.17 |
  | f63_lasthalf | 10 / 5 | 38.65 | 48.97 |
  | f63_firsthalf | 10 / 5 | 50.90 | 51.02 |
  | f63_firsthalf_f23rest | 10 / 5 | 51.21 | 50.00 |
  | f63_every3 | 7 / 4 | 53.60 | 51.41 |
  | f63_laststage | 4 / 2 | 52.29 | 56.92 |
  | f43 (all) | 19 / 10 | 55.26 | 53.87 |
  | f43_firsthalf | 10 / 5 | 56.50 | 55.12 |
  | f43_lasthalf | 10 / 5 | 57.60 | 55.68 |

  By the rules fixed beforehand:
  - **lasthalf** (rule of "(later)"): resnet18 is <= every2 + 2 (46.51) = **the position** (12.25 pp under firsthalf, 5.86 under every2).
    vgg13 falls between every2 + 2 and firsthalf - 2 (48.17-49.02) = "both, reported as the gap": 2.05 under firsthalf, 0.05 pp
    outside the +-2 band, so a borderline call at one seed. Neither net collapses.
  - **firsthalf_f23rest**: +0.31 / -1.02 vs firsthalf, both within +-2: F(2,3) in the rest costs nothing resolvable on top.
  - **laststage** (amended rule): 13.64 / 7.95 pp above lasthalf: the late cost is spread over the second half, not the last stage alone.
  - **notlaststage**: vgg13 4.00 (< 5) = the last stage is **not necessary** for a collapse; resnet18 46.17 (>= 5) = no collapse there, and
    4.73 under firsthalf, so the convs between the first half and the last stage do cost. The vgg13 4.00 is not all-F63's collapse:
    that one stays at chance (val 0.47-0.63 over the run), this one leaves it late (val 0.83 at epoch 20, 1.40 at 30, 3.10 at 40,
    3.82 at 50). Under the 5 % cut, but not "at chance".
  - **every3**: 9.09 / 5.24 pp above every2 (> 2): fewer spread F(6,3) convs cost less.
  - **f43 halves**: lasthalf - firsthalf = +1.10 / +0.56, within +-2: no position effect resolvable for F(4,3) at one seed.

  Reading: what the epoch-0 probe explained (the error compounds where F(6,3) convs follow one another) does not by itself order the
  partial arms after QAT: equal chains differ by position (resnet18), and the chain at the start loses less than the alternated mask.
  Count and position both matter. One seed per arm.
  **Figure 02 redone** for the 8 F(6,3) rows (the 2026-11-29 wave entry's note): nets side by side, one row per arm for both, most
  F(6,3) convs first, a rule between counts; `figure*` in the article, declared before the probe paragraph so figures 15 / 16 share
  a page (declared after it, the `\FloatBarrier` left a page nearly blank). F(4,3) halves stay in `placement.csv` only.
  Article: abstract and "Dados" counts 342 -> 356, `tab:blocos` (Winograd 98 -> 112, the "metade" row now "em parte das convoluções",
  4 -> 18), methods, `sec:numerica`, "2x2 ou 3x3?", limitations, future work (the "chained vs where" item replaced by why resnet18's
  late F(6,3) cost more, with seeds); PDF 23 pp. Also BEST_MODELS item 9, TODO, the 2026-12-02 slides, runs_index +28 rows (the other
  lines unchanged, some reordered); `build_cross_phase_results` output unchanged. Tests `test_phase14_winograd`, `test_config` pass.
- 2026-11-30 (later): **plan for the article's open Phase 14 items** (user: "mais seeds, entender por que a segunda metade custa mais
  na ResNet", and the throughput at 64 px). Rules fixed before any number:
  - **Seeds 43 / 44 of the two halves, end to end.** A 43 / 44 QAT on the seed-42 FP32 would move the 90/10 split under a net trained
    on the other split (the seed sets both, `scripts/train.py:267`), and the +-0.8 pp band of the rules comes from full replicates;
    each FP32 is ~4.3 h on a 4090 (`total_training_time_s` 14972 / 15877). `phase_14_winograd_fp32_seed43/44` (resnet18_fpga,
    vgg13_fpga) and `phase_14_winograd_f63_{firsthalf,lasthalf}_pack_seed43/44`, each arm on its same-seed FP32;
    `tests/test_config.py` holds them to their base files (only name, seed and a subset of models differ). Rule: **"the second half
    costs more"** for a net if lasthalf - firsthalf has the same sign in 3 of 3 seeds and the 3-seed mean is past 2 pp (2.5x the
    seed band); same sign but a mean within 2 pp = "a position effect under 2 pp"; signs differ = "none resolvable at 3 seeds". The
    vgg13 borderline (-2.05 at seed 42) is decided by the same rule. Other placement arms get no seeds unless the halves ask.
  - **Why the late F(6,3) convs cost more in resnet18** (no training; `f63_collapse`, PCAD CPU):
    (a) epoch 0, `--wino-on firsthalf` vs `lasthalf`, both nets, torch seed 0 -- per conv `cos_clean`, `u_kept`, drift;
    (b) the same at `--img-size 128`: every map doubles, the channels stay (in these nets the second half has both the small maps,
    16 / 8 / 4 px, and the many channels, 128-512). Rule: per-conv error (1 - cos_clean) of the late convs drops by half or more at
    128 px = **the map size** (border / padding of the 6x6 tile); within +-20 % = **the channel count** (accumulation over cin
    under the packing shift); between = both;
    (c) after QAT, `--qat-ckpt` on the two arms' `qat_wino_<net>_best.pth` (reference = the same trained net with every conv exact).
    Rule: the late convs' error after QAT >= 2x the early convs' error after QAT, where at epoch 0 they were within 2x = **QAT
    corrects early errors and not late ones** (fewer layers after them to compensate); both shrink alike = it is not QAT.
  - **Throughput at 64 px** in the sibling repo (its `run_net_gate.py` + xsim 2026.1 on Hestia, lines f23 / f43v3 / f63c, 16 nets,
    Fmax from `vivado224/`, geometry-independent): own `results_gate64/` and fresh work dirs, never the 224 ones; every record must
    be `bit_exato` (output sizes 3-8 were never simulated); VGG16 first on each line. Coverage reported per line (F(6,3) drops the
    layers with an output under its tile at 64 px: resnet18 16 of 19, vgg13 8 of 10) and the lines compared on their common layers.
- 2026-11-30 (probes in): **why the late F(6,3) convs cost more -- not the map size; they err more on their own and QAT corrects them
  less.** 12 `f63_collapse` jobs (PCAD `shared`, draco1/4/5, 842050-842061, 6-18 min each; bridge f44da9a; torch seed 0; first 1000
  test images) -> `results/phase_14_winograd_numerics/f63_probe_<net>_{firsthalf,lasthalf}{,128,qat}_s0.json`, rows in
  `f63_probe_summary.csv`. "Error" = 1 - cos_clean (each Winograd conv alone, its observer set from the FP32 net's clean input, vs the
  exact conv on that input; after QAT, the trained net with every conv exact is the reference).
  - (a) epoch 0: the late convs err more alone -- median 0.180 vs 0.141 (resnet18), 0.209 vs 0.129 (vgg13); the worst are the
    512-channel ones (resnet18 layer4.0.conv2 0.333, layer4.1.conv2 0.535; vgg13 features.28 0.286, features.31 0.437; the first
    half's worst 0.281 / 0.176). Both halves are at chance at epoch 0 (0.4-0.8 %).
  - (b) 128 px (maps x2, channels the same): the late convs' summed error moves -4 % (resnet18) / -11 % (vgg13), the worst ones
    not at all (0.535 -> 0.549, 0.437 -> 0.381): within +-20 % = **not the map size** (the 6x6 tile's border at 16 / 8 / 4 px). By
    the rule fixed beforehand that leaves the channel count (128-512 late vs 3-128 early); measured only by elimination.
  - (c) after QAT: the early convs' error halves (median 0.141 -> 0.077, -45 %; vgg13 0.129 -> 0.057, -56 %), the late ones' drops by a
    quarter (0.180 -> 0.136, -24 %; 0.209 -> 0.150, -28 %). Late / early after QAT = 1.77 (resnet18) and 2.63 (vgg13), at epoch 0 1.28 /
    1.62: the rule "QAT corrects early errors and not late ones" (>= 2x after, within 2x before) holds for vgg13, not quite for
    resnet18 (1.8x). What the leftover error costs, Winograd top-1 vs the same trained net run exact (1000 images): lasthalf 35.9 vs
    43.4 (resnet18, -7.5 pp) and 46.0 vs 52.7 (vgg13, -6.7); firsthalf 49.7 vs 45.8 (+3.9) and 49.0 vs 49.1 (-0.1) -- with F(6,3) early
    the net ends tuned to it, late it does not.
  Reading: the second half costs more because its convs (the many-channel ones) start with a larger error of their own and QAT
  removes less of it; the map size is out. Why QAT corrects less late (fewer layers after them? more channels?) stays open.
  Article: `sec:numerica` paragraph after the other arms, future work.
- 2026-11-30 (evening): PCAD pulled to the commit of the Phase 12 clipped-range QAT (`qat.act_clip_percentile`, PHASE11_LOG 2026-11-30),
  with the user's OK, while the seed jobs were queued: FP32 842044 / 842046 / 842047 and the 8 chained QATs run on that commit, 842045
  (already running) on b98beee. The diff only adds the opt-in option (None = the same observers, same graph), so their training is
  the same code path; the two hashes are expected in their provenance.
- 2026-12-01: **64 px throughput stopped at its first cell; fix: the 66 px input row padded to 4 words.** The Hestia cron
  `run_gate64.sh` (sibling repo) started f23/vgg16 at 2026-11-30 22:40, once the Vivado queue let go, and stopped at 23:10
  (`~/wino_runs/g64/PARADA`): 7 of 9 unique layers bit-exact, `features_0` / `features_2` (input 66x66) FAIL with 0 cycles -- the
  testbench aborts at time 0, `WPR=3 (de IMG_W=66) nao e' potencia de 2`. The RTL addresses a row by shift (`stripe_fill_*.v`,
  `rt_row_b_log2`, ROW_B = WPR x 32 B), so the 32-px words per row must be a power of 2; every width at 224 px is (226 / 114 / 58 /
  30 / 16 px -> 8 / 4 / 2 / 1 / 1), at 64 px only 66 px is not (-> 3; 34 / 18 / 10 / 9 / 6 / 5 -> 2 / 1). Same check in the three
  lines' testbenches; 13 of the 16 nets have 66 px layers (0-71 % of their ops), so "not covered" would gut the comparison.
  Decision (user, plan of 2026-12-01): pad the row to the next power of 2 (66 px -> 4 words, 128 B), as 226 px already take 8 words
  (256 px) at 224 px; the cycles then count the extra word the hardware reads -- this hardware's real cost at 64 px. The same
  `ceil(w/32)` sits in three places per line (testbench, vector generator's DRAM image and banks, the gate's `stripe_h`, which sizes
  the stripe to the bank's 2048 words), so `run_net_gate.py --pad-wpr` (sibling commit 1168df59) patches all three: copies of the
  testbench and generator in `<work>/padwpr`, `stripe_h` redefined in the loaded gate module; `~/wino_wt` and the RTL untouched, the
  record carries `variacao.pad_wpr`. Checked without Vivado: anchors match once in f23 / f43v3 / f63c, `stripe_h` unchanged off
  66 px (at 66 px, 64 input channels: 40 -> 32 rows in f23, 60 -> 48 f43v3, 68 -> 64 f63c), `--selftest` passes.
  xsim check (Hestia, 16:41-16:56, after the sibling's Vivado ladder e43v3d ended; the cron's env and flags, scratch dirs): f23
  vgg16 `features_0` / `features_2` (66 px) PASS, bit-exact, coverage OK, 10,623 / 35,932 cycles; `features_5` (34 px, untouched)
  19,531 cycles, the same as the stopped run; f43v3 `features_0` PASS (6,496 cycles), f63c `features_0` (68 px, also 3 -> 4 words)
  PASS (5,906). The extra word costs no visible cycles: `features_2` (66 px, 64 -> 64 channels) and `features_7` (34 px, 128 -> 128)
  do the same MACs and take 35,932 vs 36,107. Cron resumed at 16:58 (failed record, its log and work dir deleted; 0 of 48 cells).
- 2026-12-01 (seeds in): **the halves at three seeds -- resnet18: the second half costs more; vgg13: a position effect under 2 pp.**
  FP32 842044 / 842046 (resnet18 s43 / s44, tupi3 / tupi5, 4.95 / 6.79 h), 842045 (vgg13 s43, beagle, 17.7 h), 842047 (vgg13 s44, tupi1,
  9.3 h); the chains submitted the 8 QATs (842268 / 842269 / 842281-842284 / 842302 / 842303, tupi1/3/5, 1.1-3.2 h; the first half,
  with the large maps, takes about twice the second). All COMPLETED, synced with their aggregates CSVs. Test top-1 (%), each arm on
  its same-seed FP32 (FP32 from the logits: resnet18 59.21 / 58.63 / 58.21, vgg13 58.39 / 57.89 / 58.32 at seeds 42 / 43 / 44):

  | net | seed | firsthalf | lasthalf | last - first |
  |---|---|---|---|---|
  | resnet18_fpga | 42 / 43 / 44 | 50.90 / 50.88 / 50.20 | 38.65 / 33.21 / 39.18 | -12.25 / -17.67 / -11.02 |
  | vgg13_fpga | 42 / 43 / 44 | 51.02 / 49.84 / 49.24 | 48.97 / 49.20 / 48.73 | -2.05 / -0.64 / -0.51 |

  By the rule fixed beforehand ("2026-11-30 (later)"): resnet18 same sign in 3 of 3, mean -13.65 pp (past 2) = **the second half
  costs more**; vgg13 same sign in 3 of 3, mean -1.07 = **a position effect under 2 pp** (the seed-42 -2.05 was the largest of the
  three). Also: resnet18's late arm varies far more between seeds (sd 3.30 pp, 33.21-39.18) than its early one (0.40) or either
  vgg13 arm (0.91 / 0.24). `winograd_numerics` rerun (runs.csv / medians.csv unchanged: seeds only enter `placement.csv`); figure 02:
  the halves' bars are the 3-seed mean with a tick per seed, and a seeded bar's label now sits left of its lowest tick (resnet18's
  33.21 hid under the "37,0"). Article: methods (the halves at seeds 43 / 44), the position paragraph with the 3-seed numbers (the
  single-seed comparisons stay labelled seed 42), figure caption, limitations, future work ("os outros arranjos"), `tab:blocos`
  Winograd 112 -> 124, total 376; slides' total; BEST_MODELS; TODO. PCAD `~/chain_phase14_seeds.sh` and `~/chain_out` deleted.
- 2026-12-01 (later): **two more fronts, written before any number (user: the TODO's open ideas, "todas as possibilidades").**
  Coded, not submitted (plan `~/.claude/plans/nested-cooking-castle-of-1d665e8f-c9ca-4fc5-ace9-1c56d445c7d7.md`).
  - **Ranked placement** -- which convs take F(6,3), searched by each conv's own sensitivity (as HAWQ ranks layers, Dong et al.
    2019): the ceil(n/2) eligible convs with the least `1 - cos_clean` alone at epoch 0 (union of the firsthalf / lasthalf
    probes) keep F(6,3). The set (`winograd_numerics.RANKED`, recomputed from the probes by `tests/test_phase14_winograd.py`)
    differs from the first half in both nets: resnet18 swaps layer1.0.conv2 / layer1.1.conv2 (0.184 / 0.281) for layer3.0.conv1.0
    / layer4.1.conv1 (0.056 / 0.106), vgg13 features.7 / .10 for .17 / .24. Arms `phase_14_winograd_f63_ranked_pack` (rest exact,
    vs firsthalf: 3 seeds) and `_ranked_f23rest_pack` (rest F(2,3), vs firsthalf_f23rest), seed 42, both nets: 4 QATs. Rule:
    ranked - the hand-picked arm with the same rest past +2 pp on a net = **ranking by own error helps**, then seeds 43 / 44 of both
    arms (their FP32 exist); within +-2 pp = **it adds nothing over the first half**, the front stops; below -2 pp = the first half
    is better than its per-conv errors say (the chain matters more than each conv).
  - **The U shift (su) beyond the analytic / netlist one** -- sibling `qat_wino.make_wino_conv(su_mode=...)` (selftest [15];
    `su_mode=None` is the old path, selftests [4]-[14] bit-exact as before), `QATWinoConfig.su_mode`, passed by
    `load_qat_wino_model` (per layer never with `hw_params`, shared only with it); `dump_wino_calibration` records the su in use.
    Arms on resnet18_fpga / vgg13_fpga (wave 1, 6 QATs): `phase_14_winograd_f63_sucal_pack` (per conv and position, from the
    observed range of U, by `su_from_bt`'s rule), `_sulearned_pack` (per conv, learned: su = ceil(t) straight-through, TQT, Jain et
    al. 2020, from the analytic su), `_sushared_pack` (one su per position for the net, learned on f63c's sv / ALIGN_BASE, from its
    calibrated su; the only one a netlist runs, align_base recomputed by min(su + sv, PS), the rule f63c's ALIGN_BASE = 14 follows).
    Rule: an arm past +2 pp over f63c (resnet18 / vgg13 at seed 42) on either net goes to the other 14 nets (wave 2); the per-layer
    arms then measure how much of the F(6,3) cost is the one scale the convs share. Watch: the learned `t` moves at the recipe's
    QAT lr (1e-4, SGD); if the dumped su equals its start, that arm says "not learned at this lr", not "no gain".
  The bridge on PCAD (`~/winograd_bridge_m7`, f44da9a) needs the sibling commit with `su_mode` before the su arms; the ranked
  arms run on f44da9a.
  Bridge provenance, found 2026-12-01: PCAD's `~/winograd_bridge_m7` holds exactly the sibling's 7e4b8723 files (2026-10-27, every
  file md5-identical; its `qat_wino.py` replaced that day) under a stale `BRIDGE_COMMIT.json` saying f44da9a: every Phase 14 run
  marked "bridge f44da9a" ran 7e4b8723's numerics. Left as is (the ranked arms run there, like the arms they are compared with).
  The su arms get their own `~/winograd_bridge_su` at a77a2791 (sibling, `su_mode`); its default numerics are bitwise those of
  7e4b8723 (forward, weight gradient and state over 4 training steps + eval, f63 / f63c / f23 / f43 / f43v3).
- 2026-12-01 (submitted): PCAD at 446abc3 (the 190 run files committed from the laptop that sat there untracked moved aside,
  pulled, all md5-identical, copies deleted); `~/winograd_bridge_su` = sibling a77a2791 (BRIDGE_COMMIT.json written, qat_wino.py
  md5 = the commit's); the seed-42 FP32 of resnet18_fpga / vgg13_fpga copied into the 5 new arm dirs (cmp-checked). Feeder
  `~/queue_optional.txt` (QOS=normal, MAX=8, log `~/queue_optional.log`): sucal 842384 / 842385, sulearned 842386 / 842387,
  sushared 842388 / 842389, ranked 842390 / 842391 (resnet18 / vgg13); ranked_f23rest queued behind them, then Phase 15.
- 2026-12-02 (throughput in): **64 px throughput, simulated: on the layers all three lines run, F(2,3) is the fastest in 11 of 16
  nets, F(4,3) in 5, F(6,3) in none.** `run_gate64.sh` (sibling, Hestia cron) ran 2026-12-01 17:00 -> 2026-12-02 04:36, 48 of 48
  records bit-exact (xsim, `--pad-wpr`, one adapter sha256 = sibling 1168df59; f23/vgg16 13 of 13 layers, 396,614 cycles). GOPS at
  the verified Fmax from the sibling's `gops_por_rede.py --build --base <scratch: results_gate224 -> results_gate64, vivado224,
  layer_configs_224 -> layer_configs> --out results_gate64/gops_por_rede_64.csv` (its rule 1b: routed impl that closes timing):
  f23 250 MHz (p4.0), f43 = f43v3 170.94 MHz (5.85 ns, closed 2026-12-01 16:33 by the sibling's ladder e43v3d), f63 = f63c
  141.84 MHz (7.05 ns). `scripts/phase14/throughput_64px.py` -> `results/phase_14_winograd_numerics/throughput_64px.csv` (net x
  line: covered layers, cycles, strict GOP, GOPS, us per image; and the same over the layers all three lines cover; per-layer
  cycles and strict ops 2*9*out^2*c_out*n_ic add up to each record's totals in all 48).
  - Coverage: a line skips layers whose output is under its tile. F(6,3) drops the 4 px last-stage convs of googlenet (4 of 22),
    resnet18 (3 of 19), vgg13 (2 of 10), vgg16 (3 of 13), vgg_style (2 of 10); F(4,3) and F(6,3) drop the three 3 px convs of
    alexnet_tv_3x3 (1 of 4 left). The lines are compared on the common layers (every net has at least one).
  - Common layers, medians over the 16 nets: cycles F(4,3) / F(2,3) 0.77, F(6,3) / F(2,3) 0.88 (fewer than F(2,3) in 10 of 16);
    time at Fmax 1.13 and 1.55. Fastest: F(2,3) in 11, F(4,3) in 5 (alexnet_bottleneck, alexnet_fire, alexnet_fire_bypass,
    wrn_16_4, wrn_28_2), F(6,3) never. All covered layers, median GOPS: F(2,3) 1390, F(4,3) 1156, F(6,3) 983.
  - Caveats: Fmax from the 224 px impls (geometry-independent); the 66 px rows padded to 128 B, which the cycles include
    (f23 `features_2`, 66 px 64 -> 64, 35,932 cycles vs `features_7`, 34 px 128 -> 128, same MACs, 36,107); simulation, not a board.
  Article: `sec:hardware` paragraph after the latency one; the limitation now says the throughput is simulated, at 64 px only.
- 2026-12-02: **`sucal` stays within +-1 pp of `f63c` on both nets: it does not pass the +2 pp rule, so it gets no wave 2.**
  842384 / 842385 COMPLETED 2026-12-01 (tupi3, 3:06 / 2:57, git 446abc3 / 91bfcb1); synced (run dirs + `aggregates/phase_14_winograd_f63_sucal_pack_comparison.csv`, md5 = PCAD's).
  Test top-1 (%; FP32 from the arm dir's logits, as `winograd_numerics`), d = arm - FP32 (pp), top-1 agreement with FP32:

  | net | FP32 | `f63` | `f63c` | `f63_sucal` | sucal - f63c |
  |---|---|---|---|---|---|
  | `resnet18_fpga` | 59.21 | 0.56 (-58.65) | 54.66 (-4.55, 0.670) | 55.19 (-4.02, 0.695) | +0.53 |
  | `vgg13_fpga` | 58.39 | 0.48 (-57.91) | 53.78 (-4.61, 0.662) | 53.45 (-4.94, 0.680) | -0.33 |

  The per-conv, per-position su it calibrated (`calibration.<conv>.su`, 8x8) ranges 5-10, mean 7.6 / 7.7 (19 / 10 convs); the
  tile's rows / columns 3-4 take ~1 bit less (~6.9 vs ~7.9 elsewhere, both nets). One seed: a per-conv su calibrated from U's own range buys nothing over the netlist's one
  shared calibration, so the F(6,3) cost left after `f63c` is not the shared U scale. `sulearned` / `sushared` still pending.
  Not yet in `winograd_numerics` (it reads ARMS / PLACEMENT only); `runs_index.csv` +4 rows (the 54 archive rows and the row
  order kept), `results_cross_phase` unchanged.
  Queue (user OK): the 8 pending (842386-842391, 842491, 842514), on Priority since 12-01 with all six tupi nodes held by other
  users' long jobs, moved to QOS short (`scontrol update JobId=... QOS=short TimeLimit=04:00:00`; priority 100 -> 10000). The
  wave's arms took 1:07-3:11, so 4 h has ~50 min margin; a TIMEOUT is resubmitted on normal. The feeder counts QOS normal only,
  so the Phase 15 KD runs now enter (8 of 12; the rest as they finish).
- 2026-12-03: **the last four arms are in: neither the ranked placement nor a learned U shift beats the hand-picked / netlist
  choice; both fronts close.** 842386-842391, 842491, 842514 COMPLETED 2026-12-02 (tupi2/3/5/6, QOS short, 2:36-4:02 h);
  synced (8 run dirs + their 4 `aggregates/*_comparison.csv`, md5 = PCAD's). 842386 (sulearned resnet18) stopped at 3:49 on
  tupi2 near the QOS short limit, was requeued and resumed from its epoch checkpoint on tupi3 (the same requeue as the heavier
  arms on 2026-11-09). git 91bfcb1 / 5ef85f2 (PCAD was pulled while they ran; between 446abc3 and 5ef85f2 `ml/ models/ scripts/
  configs/` only gained the Phase 13 family yamls and `scripts/phase14/throughput_64px.py`, which these runs never import).
  Test top-1 (%; FP32 from the arm dir's logits, as `winograd_numerics`), top-1 agreement with FP32 in brackets:

  | net | FP32 | `f63` | `f63c` | `f63_sucal` | `f63_sushared` | `f63_sulearned` |
  |---|---|---|---|---|---|---|
  | `resnet18_fpga` | 59.21 | 0.56 | 54.66 (0.670) | 55.19 (0.695) | 55.36 (0.690) | 0.40 (0.005) |
  | `vgg13_fpga` | 58.39 | 0.48 | 53.78 (0.662) | 53.45 (0.680) | 53.60 (0.662) | 0.50 (0.004) |

  | net | `f63_firsthalf` s42 (3-seed mean) | `f63_ranked` | ranked - firsthalf | `f63_firsthalf_f23rest` | `f63_ranked_f23rest` | diff |
  |---|---|---|---|---|---|---|
  | `resnet18_fpga` | 50.90 (50.66) | 49.94 (0.563) | -0.96 (-0.72) | 51.21 | 49.91 (0.562) | -1.30 |
  | `vgg13_fpga` | 51.02 (50.03) | 47.45 (0.558) | -3.57 (-2.58) | 50.00 | 49.58 (0.582) | -0.42 |

  - **Ranked, by the rule fixed beforehand (2026-12-01 later): no net past +2 pp, so it gets no seeds 43 / 44 and the front
    stops.** Three of the four differences are within +-2 pp ("adds nothing over the first half"); vgg13 with the rest exact is
    below -2 (-3.57 at seed 42, -2.58 vs the firsthalf 3-seed mean): there the first half beats what its per-conv errors say, but
    with F(2,3) in the rest the same swap costs only -0.42, so one seed does not settle it. The ranked set trades two early convs
    for two late ones (resnet18 layer3.0.conv1.0 / layer4.1.conv1, vgg13 features.17 / .24), where the halves already showed the
    late F(6,3) convs cost more; a conv's own error at epoch 0 does not pick a better half (figure 04).
  - **U shift: no arm past +2 pp over `f63c`, so no wave 2.** The "Watch" check, done on every conv's dumped su
    (`tests/test_phase14_winograd.py::test_learned_su_arms_barely_moved`): `sulearned`'s per-conv su never left its analytic start
    (`su_from_bt`, 9-11 bits, mean 10.5), so it is the worst-case all-F(6,3) arm again (0.40 / 0.50 vs 0.56 / 0.48): "not learned at lr
    1e-4", not "no gain". `sushared`'s one su for the net (the gradients of all convs add up on it) moved 1 bit at 4 of the 64 tile
    positions off f63c's SU_FLAT -- resnet18 (1,1) 9->8, (1,6) 8->9, (2,1) 8->9, (5,1) 9->8; vgg13 (1,1) 9->8, (1,4) 7->8, (1,6)
    8->9, (1,7) 8->9 -- and lands +0.70 / -0.18 pp from f63c. With `sucal` (+0.53 / -0.33), three ways to set U's scale sit within
    0.7 pp of the netlist's on both nets (one seed each): **the ~4.6 pp F(6,3) still costs after `f63c` does not come from U's
    scale.** The netlist's su sits ~2 bits under the analytic one (7-9, mean 8.3, vs 9-11, mean 10.5; f63c also changes sv, so this does not say su
    alone separates collapse from f63c); a per-conv calibration takes under 1 bit more off (5-10, mean 7.6 / 7.7) and buys nothing.
  - New in `scripts/phase14/winograd_numerics.py` (all from tracked files): `su_arms.csv` + figure 03 (the five scale arms' top-1
    and the 8x8 su maps: analytic and netlist from the bridge, sucal's mean per net); figure 04 (each F(6,3) conv's own error at
    the start / end of QAT from the halves' probes, with its input channels, and the convs firsthalf / ranked take); figure 05
    (the 16 nets' arm - FP32 with F(2,3) / f43c / f63c vs the simulated time per image on the common layers over F(2,3)'s, from
    `throughput_64px.csv`); figure 06 (validation top-1 per QAT epoch of the F(6,3) arms at seed 42). Figure 02 gains the two
    ranked rows (`placement.csv` +4); `runs.csv` / `medians.csv` unchanged. runs_index +17 rows, cross_phase unchanged.
  - gate64 (sibling's note, 2026-12-03): its 48 records + `gops_por_rede_64.csv` were not versioned anywhere; copied (md5-checked)
    to `results/phase_14_winograd_numerics/gate64/` (user), and `throughput_64px.py` now reads that copy: `throughput_64px.csv`
    regenerates unchanged, so it already used f43v3's verified 170.94 MHz (166.7 appears nowhere). The logs stay in the sibling.
    The coverage the note flags (6 nets where the lines run different layers) is the one this entry's 2026-12-02 bullet lists and
    the CSV's `*_common` columns handle; the article said "five nets" and missed alexnet_tv_3x3, where F(4,3) and F(6,3) drop 3
    of 4 convs (3 px outputs) and the common part is 22% of the ops: fixed in the article, and figure 05 draws that net hollow.
- 2026-12-04: `sucal` runs with `hw_params: None` (its resolved_config): the analytic sv and the worst-case scales everywhere but
  su (and the align recomputed from it). So `f63` (0.56 / 0.48) and `sucal` (55.19 / 53.45) differ in su alone: **the worst-case
  analytic su by itself collapses F(6,3)**, and the netlist's sv adds nothing resolvable once su is calibrated (sucal vs f63c
  +0.53 / -0.33). This settles the caveat of the 2026-12-03 bullet ("f63c also changes sv"). Article: one sentence in the U-scale
  paragraph.
- 2026-12-06 (papers): the three netlists' post-route `impl_utilization.rpt` (sibling `scripts/avaliacao_redes/vivado224/`
  `f23/p4.0`, `f43v3/slr_p5.85_asl`, `f63c/p7.05_eto`: the runs whose verified Fmax `throughput_64px.csv` uses; Vivado 2026.1 on
  Hestia, out of context, xcu200-fsgd2104-2-e, three cores) copied md5-checked to `results/phase_14_winograd_numerics/vivado/`.
  DSP / LUT / FF / BRAM / URAM: F(2,3) 1536 / 135k / 365k / 276 / 112, F(4,3) 1728 / 227k / 434k / 302 / 96, F(6,3) 1536 / 306k /
  408k / 380 / 64: **F(4,3) has 12.5% more DSPs than the other two**, so the time comparison is of the engines as built, not at an
  equal DSP budget (paper 2's resource table, `scripts/papers/macros.py` asserts each report's DSPs = its gate64 `--dsp`).
  The 2x2 mode (F(3,2), `RT_K2X2` of the f23mf netlist) has no path in the sibling's gate (`run_net_gate.py`), so paper 1 gives
  only an estimate: the 3x3 AlexNet's eligible convs take 47,907 cycles on F(2,3) (gate64 record), ~26,900 for the 2x2 net if a
  tile costs the same (whole tiles: on 16x16 / 8x8 maps F(3,2) needs exactly F(2,2)'s multiplications, 1.8x, not the 2.25x of
  maps whose side is a multiple of 3).
- 2026-12-06 (papers, later): the papers' figures 5 and 7 redrawn as new files, 04 / 05 left as the long article prints them:
  `08_f63_own_error.png` (04 without its arm strip, which repeated figure 02 with another top-1 -- seed 42 against the seed
  mean -- and with the two halves split and their medians dashed: each half's end of QAT comes from its own arm) and
  `09_accuracy_vs_time_per_net.png` (one row per net: time over F(2,3)'s on the left, arm - FP32 on the right; 05 stacked F(2,3)'s
  16 points at x = 1 and crossed 16 lines). scripts/papers/english.py: the decimal-comma rule turned "F(2,3)" into "F(2.3)" in
  every English figure that writes F(m,r); fixed (`(?<!F\(\d)`), test added.
- 2026-12-07 (papers): paper 2's datapath subsection checked against the sibling's bit-exact model (`qat_wino.py`), its RTL
  (`winocnn-fpga/.../wino_pe_pack_f{23,43,63}.v`, the PE `wino_pack_core_f*` instantiates) and the group's ISCAS text; paper fixed
  (25c8acb, d0fb95d), its `\TODO` for the group's review kept. What the code does:
  - **The worst-case arms' `sv` is not worst case.** Without `hw_params` (the f23 / f43 / f63 arms, and `sucal` / `sulearned`),
    `su` is the analytic worst case (`su_from_bt`, equal to the worst-case netlists' `SU_FLAT`), but `sv` is recomputed at every
    forward from the layer's own V (largest |V| per position over its filters and input channels), and the align base
    `a = min(su + sv, PS)` with it. Only f43c / f63c (`hw_params: f43v3` / `f63c`) take `su`, `sv` and `ALIGN_BASE` from the
    netlist. So the worst-case arms bound the worst-case netlist's accuracy from above (that netlist, PTQ on VGG16: 0.13 /
    0.17 % top-1, sibling `review/RESULTADOS_ISCAS_26-10.md`). **Correction to the 2026-12-04 bullet:** `sucal` ran with this
    per-layer `sv`, not an analytic one; its conclusion stands (`f63` and `sucal` differ in `su` alone).
  - Order: `M * 2^(su + sv - a)` per position **before** `Y = A^T M A`; then the bias, a round-half-up shift by `ps - a` and
    saturation to INT8 (floor 0 with ReLU). The F(6,3) `A^T` applies its fractions as truncating shifts (`out_transform_f63`).
  - Packing: `A = (v_f' << S) + v_f`, built in fabric into the 27-bit A port, `u` on B, `S = u_w + v_w + ceil(log2 K) = 18`,
    `A_W = S + v_w + 1 = 27`; the P register accumulates K = 2 input channels before the two fields drain to fabric
    accumulators. No `(A+D)` pre-adder.
  - V is computed on chip per filter pass, with one round-half-up at `ROUND_BITS = 8` between the two products (none in F(2,3)).
  - The calibrated constants (f43v3, f63c) were chosen on torchvision's ImageNet VGG16 (INT8, 224 px): largest |U| per position
    over 500 ImageNetV2 images, largest |V| over all its filters, a margin in bits set on a 1000-image validation split, shared by
    every layer (sibling `review/packing/LAUDO_ESCALA_PACKING.md`); not on this phase's Tiny ImageNet nets.
  - In every `qat_wino` arm the layers outside the eligible convs (stride-2 and 1x1 convs, the classifier) and the BatchNorm after
    each Winograd conv stay FP32 (`ml/winograd_bridge.py:keep_winograd`, `scripts/train.py`): an arm's cost is that of the
    Winograd convs alone.
  - The probes' draws and CPU types (2026-11-24) change values (AVX2 vs AVX-only floats) but no conclusion: the paper says so now.
  The long article (`report/artigo_kernel/`) got the same fixes the same day: methods (what the worst-case arms do with V, where
  the calibrated scales come from, the other layers and BN in FP32), the `sucal` sentence ("mantém as outras escalas como nos
  braços de pior caso") and the hardware limitation; still 28 pp.
- 2026-12-11 (plan, user; rule fixed before any number): the recovery paper recommends Phase 13's stride-1 two-per-stage 3x3 net
  for a Winograd engine (`alexnet_k3x3stacked_stride1_2pool2x2_map16_gap_bn`, 58.70 % FP32 over 3 seeds) but no arm ran it.
  `phase_14_winograd_{f23,f43c,f63c}_k3x3stacked_pack`: the base arm on that net alone, its seed-42 FP32 copied from
  `phase_13_hybrids` (3 QATs, ~10 GPU-h). Own slugs, so the 16-net medians do not move: `winograd_numerics.collect(runs, tag)`
  reads them into `k3x3stacked.csv`. Expected close to `alexnet_stacked_fpga` (the same two-3x3-per-stage body at stride 2:
  f23 -0.16, f43c -1.07, f63c -6.04 pp). Rule, descriptive: per arm, arm - FP32 within 0.8 pp of the stride-2 twin's = **the
  same cost**; otherwise the stride-1 net costs more / less, reported with its number.
- 2026-12-13 (result, synced; jobs 844683 / 844716 / 844721, `results/phase_14_winograd_numerics/k3x3stacked.csv`): Phase 13's
  stride-1 two-per-stage 3x3 net (FP32 58.53, seed 42) after QAT: f23 **58.71 (+0.18)**, f43c **58.72 (+0.19)**, f63c **56.38
  (-2.15)**, agreement with FP32 0.868 / 0.775 / 0.623. Against `alexnet_stacked_fpga` (-0.16 / -1.07 / -6.04): f23 differs by
  0.34 pp = **the same cost**; f43c by 1.26 and f63c by 3.89 = **the stride-1 net costs less** with the calibrated larger tiles.
  In paper_winograd_fpga (a paragraph after the calibrated arms, macros `strideOne*` / `twin*`) and paper_recovery (Sec. best,
  macros `packed*`, citing the packed-Winograd companion); the 16-net medians do not move.

- 2026-12-13 (plan, user; rule fixed before any number): **the halves with the netlist's calibrated scales.** The papers can
  state the position effect (resnet18: the second half costs 13.65 pp more, 3 seeds) for worst-case shifts only.
  `phase_14_winograd_f63c_{firsthalf,lasthalf}_pack` (base f63c + `wino_on`; `hw_params` and `wino_on` combine with no code
  change, only `rest_variant` refuses `hw_params`), their `_seed43/44`, and `phase_14_winograd_f63c_pack_seed43/44` (f63c on
  every conv, so the reference has 3 seeds too), on resnet18_fpga and vgg13_fpga, each on its same-seed FP32: 16 QATs,
  1.1-3.2 h each (the worst-case halves), ~35-45 GPU-h. `winograd_numerics`: PLACEMENT gains f63c / f63c_firsthalf /
  f63c_lasthalf with `variant` = the slug's first part, so they land in `placement.csv` as `f63c` and stay out of figure 02;
  rerun on the current tree it only adds the two seed-42 f63c rows (macros unchanged). Rule, the halves' own
  ("2026-11-30 (later)"): with calibrated scales, **"the second half costs more"** for a net if lasthalf - firsthalf has the
  same sign at 3 of 3 seeds and the 3-seed mean is past 2 pp; same sign within 2 pp = "a position effect under 2 pp"; signs
  differ = "none resolvable at 3 seeds". Descriptive: each calibrated half against f63c on every conv (3-seed means) and FP32.

- 2026-12-13 (bridge stamp corrected; datapath of paper_winograd_fpga reviewed against the code that ran): PCAD's
  `~/winograd_bridge_m7/BRIDGE_COMMIT.json` now says **7e4b8723** (the old one kept beside it as `BRIDGE_COMMIT.json.stale_f44da9a`),
  before the wave-2 f63c QATs (smoke 844918 still pending) record it. All 18 bridge files there are md5-identical to sibling
  7e4b8723 (2026-10-27). `git diff f44da9a 7e4b8723 -- qat_wino.py` touches only the `hw_params` path (`su` taken from the netlist's
  `SU_FLAT` instead of refusing one that differs), so the worst-case arms have the same numerics under either commit; the
  calibrated arms (f43c / f63c / *c_k3x3stacked) need 7e4b8723 (f44da9a would have refused `params_f63c.txt`). Their summaries keep
  the stale "f44da9a" (raw outputs are not rewritten); the yaml comments now name 7e4b8723.
  Datapath text vs `qat_wino.py` (7e4b8723): right as written -- per-tensor INT8, exact U, `su` / 9-bit and `sv` / 8-bit saturation,
  per-position realignment less a common `align_base`, worst-case `su` = the netlists' `SU_FLAT`, per-layer `sv` (an upper bound on
  the netlists), K = 2, no truncation of M (`M_OUT_W=0`), `u_w + 2 v_w + ceil(log2 K) + 1 = 27` (S = 18). To fix in the paper:
  V drops 8 bits between its two stages (G at 10 / 12 fraction bits in F(4,3) / F(6,3); F(2,3)'s 2G exact), not "8 fraction bits";
  F(6,3)'s inverse uses floor shifts, not truncation; the output shift comes from the 99.5th percentile of |Y| (EMA) and saturates to
  [-128, 127] here (BN sits between conv and ReLU, FP32); between convs each Winograd conv requantizes its input with its own float
  EMA scale and BN is not folded (deployment would fold it into per-tensor INT8 weights: not modelled); and packed F(2,3) is not
  lossless (analytic `su` = 1 bit of U at every position; `sv` 2 bits of V for Gaussian INT8 weights, up to 4 when the weights align), so it does not isolate "INT8 + 50 epochs" -- the `pack: false` F(2,3)
  arm would: `phase_14_winograd_f23_nopack.yaml` (the f23 arm with `pack: false`, 16 nets; `test_config` checks it differs in
  `pack` alone) and `test_unpacked_f23_is_a_direct_int8_conv` (bit-exact against `F.conv2d` on the integers, passes) are written,
  submitted 2026-12-13 on the user's OK (PCAD at 825e190): FP32 copied into each net's dir per the yaml header, best.pth
  and FP32 test logits md5-identical to the f23 arm's copies -- except the AlexNet 3x3 Phase 11 cell, whose
  phase_11_dropout_pretraining logits were re-evaluated after 11-05 (same best.pth): its nopack dir takes the f23 arm's
  logits, so every arm shares one FP32 reference (summary from Phase 11, FP32 only). 844948 (resnet18_fpga, QOS short)
  is the smoke; `~/nopack_chain.sh` starts the feeder of the other 15 (`~/queue_phase14_nopack.txt`, QOS short, MAX 15)
  when it is COMPLETED and logged `pack=False` and 19 converted convs. `winograd_numerics.ARMS` gets the arm when the
  runs land. No source in either repo for "calibrated on an ImageNet VGG16,
  500 images, margin on a validation split": to confirm with Thomas.
- Time at 224 px, without new runs: the sibling's 48 bit-exact xsim records of 2026-10-28 (`results_gate224/{f23,f43v3,f63c}`, no
  `--pad-wpr`: no map falls under a tile there) copied md5-checked into `results/phase_14_winograd_numerics/gate224/`, with
  `gops_por_rede_224.csv` from its `gops_por_rede.py --build` (same netlists and verified Fmax as at 64 px);
  `scripts/phase14/throughput_64px.py` now writes `throughput_224px.csv` too (the 64 px csv unchanged, `cmp`). The order of the
  engines flips: F(4,3) fastest on 15 of 16 nets (median 0.80x F(2,3)'s time, 0.90x per DSP), F(6,3) at 1.02x, against
  F(2,3) fastest on 11 of 16 at 64 px (F(4,3) 1.13x). Into the Winograd paper's tab:cost and text.
- 2026-12-14 (the clock convention of the time per image; paper_winograd_fpga): the engines' clocks stay 1000/P of a routed run
  that closed timing at P (the sibling's rule 1b: 250.0 / 170.9 / 141.8 MHz). The accelerator's paper (`schmitz_iscas_2027`,
  under review) reports 1000/(P-WNS): 234.0 / 223.9 / 140.1 MHz for its 17/09 builds, 234.0 / 206.6 / 147.1 MHz for the
  netlists simulated here (`fmax_thomas_mhz` of `gate224/gops_por_rede_224.csv`). F(4,3) needs fewer cycles than F(2,3) on 14 of
  16 nets at 64 px, so the 64-px order is the clock's: F(4,3) ties on the median net at 193 MHz and is the fastest on 10 of 16
  at the 1000/(P-WNS) clocks. The paper now states both conventions (macros `fmaxEvenFour`, `fmaxThTwo`, `fmaxThFour`,
  `fastFourTh`, asserted) and quotes no ISCAS number; the group's `\TODO` narrowed to: does the F(4,3) netlist close above
  193 MHz, and which builds will the final ISCAS version report.
- 2026-12-14 (wave 2 gate): the f63c smoke 844918 FAILED in seconds: `--smoke` runs in a temp dir without the FP32 checkpoint
  a QAT-only arm copies in, so a Phase 14 arm can never pass a smoke (B1's gate was a real run). `~/wave2_chain2.sh` started
  the normal feeder (KD smoke 844919 had passed) and submitted the first real f63c_lasthalf/resnet18_fpga run, 845039, as the
  gate for the other 15 short QATs (same 19 / 9 conv check).
- 2026-12-14 (wave 3, written before any number; nothing submitted yet). Three Phase 14 sets for the papers' limitations,
  yamls checked by `tests/test_config.py`, QAT only, QOS short, each released by a gate that is its first real run (no smoke:
  entry above).
  - Seeds of f23 and B1: `phase_14_winograd_{f23_pack,f23_nopack}_seed{43,44}` (8 QATs) on resnet18_fpga and vgg13_fpga, the
    only nets with FP32 at seeds 43 / 44 (`phase_14_winograd_fp32_seed4N`). Rule: submitted only if the 16-net median
    |f23 - f23_nopack| at seed 42 is within bandAlex (0.8 pp); a larger packing cost already stands out of the seed noise.
  - BN folded into the weights (`qat_wino.fold_bn`, `ml.winograd_bridge.fold_batchnorms`): every BN whose input is a conv's
    output (forward hooks; the registry's fuse_maps miss most of them) is folded with `fuse_conv_bn_eval` before the
    conversion, as a deployed net runs; a BN after a pool or a residual add, or RepVGG's identity BN, stays in FP32. Folded
    per net: vgg_style 10/10, alexnet_stacked 9/10, repvgg_a0 44/61, vgg13 10/10, fire 15/15, fire_bypass 15/15, bottleneck
    14/15, final_fire_residual 13/13, final_bottleneck_residual 13/13, googlenet 59/59, resnet18 19/22 (layers 2-4 open with
    conv -> MaxPool -> BN), wrn_16_4 14/16, wrn_28_2 26/28, vgg16 13/13. Arms `phase_14_winograd_{f23,f43c,f63c}_bnfold_pack`
    and `f23_nopack_bnfold` (56 QATs): their base arm + `fold_bn: true` on its 14 nets with BN, bridge `_m7` (the fold is this
    repo's). `test_fold_bn_keeps_fp32_outputs` checks the FP32 outputs stay on the 14 nets with random BN statistics.
    A measurement, no promotion: the papers report the median (bnfold - base arm) per arm, one seed. Gate:
    f23_bnfold_pack/resnet18_fpga logs "folded 19 BatchNorm(s)" and "converted 19 conv".
  - F(3,2) for the 2x2 nets: the F(2,3) engine's 2x2 mode (the f23mf line, port `k2x2`) from Thomas's golden
    `scripts/validate_transforms_f23_multifilter.py` (origin/winograd_f23_multifilter, unchanged): the same B^T,
    G' = A^T(F23)^T exact, A'^T = G2(F23)^T, POST_SHIFT 2. `qat_wino` gets the variant `f32` (`VARIANTS_2X2`), the kernel
    from the tile (IN_TILE - OUT_TILE + 1), the replaced conv's zero padding, and selftest item [2d] (unpacked F(3,2) == a
    direct INT8 2x2 conv, bit for bit; selftest PASS). Its 3x3 lines stay bitwise 7e4b8723's (forward, gradient and state
    over 4 training steps + eval: f23 packed and not, f43, f63, f43v3, f63c). Arms `phase_14_winograd_f32_{pack,nopack}`
    (8 QATs) on the two map8 2x2 cells (FP32 phase_11_kernel_head_bn) and the 2x2 stacked / residual hybrids (FP32
    phase_13_hybrids): 4, 4, 10 and 10 stride-1 2x2 convs, the stride-2 stems exact. Bridge `~/winograd_bridge_f32`
    (sibling 9610a4d2). Rule: the paper says the 2x2 mode costs what F(2,3) costs if the median
    (f32_pack - f32_nopack) is within bandAlex of the median (f23_pack - f23_nopack); one seed. Direct 2x2-vs-3x3 contrast
    only on the stacked pair (f23_k3x3stacked exists). Gate: f32_pack/alexnet_k2x2stacked logs "converted 10 conv".
- 2026-12-14 (wave 3 submitted, user's OK; PCAD at 2dcf276): `~/winograd_bridge_f32` = the sibling's package script at
  9610a4d2 plus `validate_transforms_f23_multifilter.py` (the script does not ship it; 22 files md5-identical to the sibling,
  BRIDGE_COMMIT.json clean). FP32 copied into the 72 run dirs (56 bnfold, 8 f32, 8 seeds) from each source run per the
  headers -- not from the base arms, whose summaries now hold their qat_wino results -- every file `cmp`-equal to its source,
  best.pth and FP32 test logits equal to the base arm's copies (`~/wave3_copy_fp32.sh`). `~/wave3_chain.sh` submitted the
  gates **845054** (f23_bnfold_pack/resnet18_fpga, bridge _m7: "folded 19 BatchNorm" + "converted 19 conv" start the feeder
  of `~/queue_wave3_bnfold.txt`, 55) and **845053** (f32_pack/alexnet_k2x2stacked, bridge _f32: "converted 10 conv" starts
  `~/queue_wave3_f32.txt`, 7), QOS short, MAX 15. The seeds (`~/queue_wave3_seeds.txt`, 8) wait for the B1 rule.
- 2026-12-14 16:01 (wave 3, B1 rule): f23_nopack done on 14 of 16 nets (wrn_16_4 / wrn_28_2, 845022 / 845023, still pending):
  |f23 - f23_nopack| at seed 42 has median **0.14 pp** over the 14 (all within 0.49 pp), and the two missing nets cannot lift
  the 16-net median past bandAlex (0.8 pp) -> rule met; the seeds' feeder (`~/queue_wave3_seeds.txt`, 8 QATs, QOS short,
  MAX 15, bridge `_m7`) started with the user's OK. The gates passed: 845053 (f32) 12:50, 845054 (bnfold) 13:50.
- 2026-12-15 (sync, wave 2 / 3): synced to the laptop f23_nopack (16/16), f23 pack / nopack seeds 43 / 44, f32 pack / nopack
  (4/4), f63c seeds 43 / 44 and the f63c first / last halves (seeds 42-44) + their aggregates; val logits stay on PCAD. The
  bnfold arms' finished runs (f23 11/14, f43c 11/14 + their aggregates; f63c and f23_nopack_bnfold 0/14) committed later the
  same day (user: "commite e push tudo"); no bnfold reading until the arms finish. `winograd_numerics` not rerun yet (it
  would add the calibrated halves to the papers' placement figure). Seed 42 unless said:
  - B1 at 16/16: f23 pack - nopack median -0.04 pp (-0.49 .. +0.29).
  - **F(3,2) rule met**: f32 pack - nopack median -0.10 pp against F(2,3)'s -0.04, within bandAlex -> the 2x2 mode costs what
    F(2,3) costs. f32_pack - FP32: -0.25 (map8 FC), -0.56 (map8 GAP), -0.27 (residual), +0.44 (stacked) pp, median -0.26;
    whole-tile saving 1.8x (median; 4 / 4 / 10 / 10 convs). Macros `medTwoMode` / `ecoTwoMode` (slides only; `mults` now
    counts (m + r - 1)^2 input tiles); the slides' table column "F(3,2), 2x2" and the escada's "no acelerador" step
    (`hybrids.accelerator_step`, slide copy only).
  - seeds 42 / 43 / 44: f23 resnet18 -0.21 / +0.16 / +0.25, vgg13 -0.37 / -0.27 / -0.54; f63c resnet18 -4.55 / -4.38 / -3.33,
    vgg13 -4.61 / -4.73 / -5.07; f63c first half resnet18 -3.00 / -2.51 / -2.59, vgg13 -2.74 / -2.33 / -3.09; last half
    resnet18 -1.98 / -2.10 / -2.09, vgg13 -3.21 / -2.49 / -2.87 pp.
  - **Calibrated halves, the 2026-12-13 rule** (`winograd_numerics` rerun: `placement.csv` gains the f63c rows and the f23
    seeds; figure 02 unchanged, the slides' copy draws F(2,3)'s three seeds): lasthalf - firsthalf, seeds 42 / 43 / 44,
    resnet18 +1.02 / +0.41 / +0.50 (mean +0.64) -> **a position effect under 2 pp**, and the second half now costs less;
    vgg13 -0.47 / -0.16 / +0.22 -> **none resolvable at 3 seeds**. Descriptive, 3-seed mean - FP32: f63c on every conv -4.09 /
    -4.80, first half -2.70 / -2.72, last half -2.06 / -2.86 pp (resnet18 / vgg13): the worst case's 13.65 pp position effect
    is the worst-case shift's, and either calibrated half still costs 2-3 pp while giving back half the saving. Not yet in
    paper_winograd_fpga (its scope still says "placement was measured with worst-case shifts only").
  - `build_runs_index` (+109 rows; the 54 sparse-hidden archive rows appended back from git, the bnfold rows left out with
    their runs, then added with them: 991 rows) and `build_cross_phase_results` (unchanged) rerun; the slides' run count 474 -> 496.
- 2026-12-16 (paper_winograd_fpga, user): wave 2 / 3 in the paper -- the unpacked F(2,3) arm as the INT8 baseline (packed -
  unpacked median -0.04 pp [-0.49, +0.29], unpacked - FP32 -0.1), F(3,2) on the four 2x2 nets with its rule (abstract,
  introduction, method, results, scope, conclusion), the f23 / f63c seeds (ranking kept: -0.54 .. 0.25 vs -5.1 .. -3.3 pp),
  the calibrated halves by the 2026-12-13 rule. `winograd()` macros with the rules asserted; still 8 pages (the companion
  citation reused rather than a new reference).
- 2026-12-16 (sync): the bnfold arms' finished runs + aggregates (rows = runs): f23 14/14, f43c 14/14, f63c 13/14,
  f23_nopack_bnfold 9/14. **Read** by the wave 3 rule (median bnfold - base arm, one seed): f23 -0.20 pp [-1.01, +0.11],
  f43c -0.54 [-2.64, -0.03]. Partial, not read: f63c -4.14 [-10.15, -1.83] at 13 nets, f23_nopack_bnfold +0.03 [-0.21, +0.09]
  at 9 -- folding seems to cost more as the tile grows; the papers wait for the two arms. paper_recovery's limitations now
  carry F(3,2) (macros `twoModeBest/Lo/Hi`, `_wino_arm` shared with `winograd()`); runs_index 1048 rows; slides 496 -> 524 runs.
- 2026-12-16 (user: "sim coloque"): seeds 43 / 44 of the ranked arm, `phase_14_winograd_f63_ranked_pack_seed{43,44}` (4 QATs,
  resnet18 / vgg13 on their same-seed FP32, the seed-42 conv list), beyond the 2026-12-01 rule (the ranked half earned no
  seeds); descriptive only, compared with the firsthalf arm's three seeds. QOS short, bridge `_m7`.
- 2026-12-16 (mixed kernels, plan, user: "prepare todos os 4"): `phase_14_winograd_f23f32_pack`, a net with 3x3 and 2x2 convs on
  the F(2,3) engine: F(2,3) on the stride-1 3x3 convs, its 2x2 mode F(3,2) on the stride-1 2x2 ones. `rest_variant` now also
  runs with `wino_on: all` (`ml/winograd_bridge.py`): the second `convert` takes the eligible convs of the other kernel (convert
  picks by the variant's kernel), the exact-conv check unchanged for the placement arms. Nets: the alternating
  `alexnet_kalt3-2_stride2_2pool2x2_map8_{gap,fcdrop}_bn` (conv2 / conv4 F(3,2), conv3 / conv5 F(2,3), conv1 s2 exact) and their
  all-3x3 twins (F(2,3) on 4, never in Phase 14 before); the 2x2 twins have `f32_pack`, so 3x3 / alternating / 2x2 compare at
  one layout. 4 QATs, seed 42, FP32 copied from `phase_11/phase_11_kernel_head_bn`, bridge `_f32`.
  `test_f23_with_f32_rest_takes_both_kernels` checks the tiles per conv. Read (descriptive, one seed): arm - FP32 per net next
  to f32_pack's; the question is whether the alternating net keeps its FP32 tie with 3x3 on the engine (both within bandAlex
  of their FP32).
- 2026-12-16 (wave 4, user: "faça todas"): 21 QAT-only runs on FP32 already on PCAD, against three limitations the papers
  state; rules fixed here before any number (bandAlex = 0.8 pp, the AlexNet-with-BN seed band the papers use).
  **A.** `phase_14_winograd_f32_pack_seed{43,44}` (8 QATs, the four 2x2 nets on their same-seed FP32:
  `phase_11/phase_11_kernel_head_bn_seed{N}` for the two map8 cells, `phase_13_hybrids_seed{N}` for k2x2stacked / k2x2residual;
  bridge `_f32`). Packed only: pack - nopack was -0.10 pp at seed 42. Rule: per net, the 3-seed mean of arm - same-seed FP32;
  F(3,2) keeps the 2x2 nets' accuracy if every mean is above -bandAlex; the `twoMode*` macros then come from the means and
  paper_winograd_fpga / paper_recovery drop "at one seed".
  **B.** `phase_14_winograd_{f23,f43c,f63c}_k3x3stacked_pack_seed{43,44}` (6 QATs, FP32 `phase_13_hybrids_seed{N}`, bridge
  `_m7`). Rule: `scripts/papers/macros.py`'s assertion (f23 and f43c above -bandAlex, f63c below it) on the 3-seed means; if it
  holds, paper_recovery's engine sentence drops "at one seed", if not, it says what the three seeds show.
  **C.** `phase_14_winograd_{f63c,f43c}_cover_pack` (7 QATs, seed 42, FP32 copied from the base arm's dir, bridge `_m7`):
  `wino_on: cover` (`ml.winograd_bridge.small_map_convs`) runs the calibrated tile only on the convs whose 64-px output side
  reaches the tile's m and leaves the others exact, as the placement arms do -- the coverage of the 64-px gate records, so
  accuracy and `throughput_64px.csv` cover the same layers (paper_winograd_fpga's "not measured on exactly the same layers").
  At 64 px F(4,3) leaves out only the three 3x3-map convs of `alexnet_k3x3_stride4_3pool3x3_map1_fcdrop_nobn`, F(6,3) the
  4x4 / 3x3-map convs of six nets (googlenet 4, resnet18 3, vgg13 2, vgg16 3, vgg_style 2, that alexnet 3); on the other ten
  the base arm already is this run. `test_cover_skips_what_the_engine_skips` checks the count against the gate records on all
  16 nets. Rule: per net cover - base arm (f63c / f43c), one seed, in `cover.csv`; if every |d| <= bandAlex, the scope sentence
  says matching the engine's coverage moves accuracy by at most that much; if a net moves more, figures 05 / 09 take the cover
  arm for it and the text says so. Queue: prepended to `~/queue_mixed_short.txt` (QOS short), `f63c_cover/vgg13_fpga` first as
  the gate (its .err must list 2 convs back to exact).
- 2026-12-19 (sync, user: "faça tudo"): synced from PCAD (run dirs without checkpoints, logs, val logits or `qat_*.pth.gz`;
  16 new aggregates, rows appended to the two bnfold ones): f23f32 4/4, k3x3stacked seeds 43 / 44 6/6, f32_pack seeds 43 / 44
  8/8, cover 7/7, f63_ranked seeds 43 / 44 4/4, f23_nopack_bnfold +5 (14/14), f63c_bnfold +1 (14/14). `winograd_numerics`:
  `collect(runs, tag, seed)` reads the `_seed43` / `_seed44` replicates (`k3x3stacked.csv` gains `seed`), `cover.csv` gains
  `base_arm` / `d_base`, and figure 09 draws a net from its cover arm where rule C says so (double dagger). `macros.py`:
  `_wino_mean` (3-seed mean of arm - same-seed FP32) for rules A / B.
  - **A** (F(3,2), 3-seed means of arm - same-seed FP32): k2x2residual -0.27 / -0.14 / +0.36 (mean -0.02), k2x2stacked
    +0.44 / +0.31 / +0.37 (+0.37), k2x2 map8 GAP -0.56 / -0.82 / -0.45 (-0.61), k2x2 map8 FC -0.25 / +0.08 / -0.22 (-0.13) pp.
    Every mean above -bandAlex (0.79): **holds**. `twoMode*` and `med/min/maxTwoMode` now from the means (median -0.1,
    [-0.6, +0.4]); paper_winograd_fpga says "three seeds packed, one unpacked" (`packTwoMode` stays seed 42: no unpacked
    seeds), its scope drops "at one seed"; paper_recovery's engine sentence says "as the mean of three seeds".
  - **B** (k3x3stacked, seeds 42 / 43 / 44): f23 +0.18 / +0.58 / +0.32 (mean +0.36), f43c +0.19 / +0.14 / -0.53 (-0.07),
    f63c -2.15 / -2.49 / -2.75 (-2.46) pp. The assertion holds on the means: **holds**; `packedTwo/FourC/SixC` = the means.
    paper_winograd_fpga's twin comparison (`strideOne*` vs `twin*`) stays at seed 42, the twin's only seed.
  - **C** (cover - base arm, seed 42): f43c alexnet original layout +0.03; f63c resnet18 -0.28, googlenet +0.28, vgg13 +0.22,
    **vgg16 +0.79** (0.790 against bandAlex 0.789: past it by 0.001), **vgg_style +1.16**, **alexnet original +1.34** pp.
    Three past the band, all gains, all F(6,3): figure 09 (the papers' Fig. 7) draws those three from their cover arm, and the
    scope says 4 of 7 move by at most 0.3 pp and 3 F(6,3) arms gain 0.8-1.3 pp. **Deviation from the rule's text**: figure 05
    stays on the base arms; it is only in the frozen long article, whose text quotes the medians its diamonds draw.
  - **BN fold** (wave 3 rule, median bnfold - base arm, one seed, 14 nets): f23 -0.20 [-1.01, +0.11], f43c -0.54 [-2.64, -0.03],
    **f63c -4.75 [-10.15, -1.83]**, f23_nopack_bnfold -0.03 [-0.81, +0.64] pp. Folding costs nothing on exact INT8 or F(2,3),
    half a point with calibrated F(4,3) and about as much again as the tile itself with calibrated F(6,3) (cause not probed).
    paper_winograd_fpga's scope carries the three packed medians (`fold*`).
  - f23f32 (descriptive, one seed; arm - FP32): kalt3-2 GAP -0.76 (53.91 vs 54.67), kalt3-2 FC -0.72 (49.28 vs 50.00), k3x3 GAP
    -0.12, k3x3 FC -0.11 pp; their 2x2 twins with F(3,2) -0.56 / -0.25. The alternating nets stay inside bandAlex (by 0.03 /
    0.07) and lose more than either pure net; the GAP one still ends above the 3x3 one on the engine (53.91 vs 53.36). Not in
    the papers.
  - Ranked seeds (descriptive; arm - FP32): resnet18 -9.27 / -9.23 / -8.89, vgg13 -10.94 / -9.17 / -11.04 against the worst-case
    first half's -8.31 / -7.75 / -8.01 and -7.37 / -8.05 / -9.08: ranked - first half -1.1 / -2.2 pp over three seeds (the
    paper adds them, `rankedMeanDiff*`; ranked joins the 3-seed arms in the scope).
  - paper_winograd_fpga still 8 pages, paper_recovery 9; `macros --check` clean; the slides' `medTwoMode` -0,3 -> -0,1
    (numbers.tex only, the 2026-12-15 deck not rebuilt). `build_runs_index` +84 rows (1132 with the 54 archive rows appended
    back from git); `build_cross_phase_results` unchanged.
- 2026-12-19 (papers + long article; user: "Atualize todos os artigos e suas figuras"). Phase 16 waits for its 128-px
  seeds, the lone mixed-kernels run for its study.
  - Figures rerun (pt / en / slides): only Phase 11's pt fig 11 (coloured by family like the en copy; same data) and
    `design_status.csv` (+28 planned cells) changed. Fig 22 not redrawn (checkpoints on PCAD, data unchanged).
  - paper_winograd_fpga: f23f32 in the text (`alt*`, asserted); the placement caption marks the ranked row as a 3-seed mean;
    still 8 pp. The 2026-12-15 slides are frozen (presented; user): `slides()` left `macros.py`, numbers.tex stays at a2a9e83.
  - artigo_kernel (frozen since 12-06) brought up to date: 559 runs (the Phase 11-15 (experiment, model) pairs of
    runs_index.csv minus the mixed-kernels run), FC rows in tab:robustez, linear probe, KD T=2/8, 224-px times, F(3,2),
    unpacked F(2,3), f23 / f63c seeds, calibrated halves, ranked seeds, BN fold, cover, f23f32, the k3x3stacked twin; two
    new refs. 30 pp; `test_artigo_trim` 19 passed.

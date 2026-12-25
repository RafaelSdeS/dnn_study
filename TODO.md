# Open work

Only what is not finished. What is done is in `docs/logs/PHASE<N>_LOG.md`, its results in `docs/plans/BEST_MODELS.md`, and the checklist of Phases 1-17 up to
2026-12-23 in `git show 7c2a46d3:TODO.md`.

## Runs on PCAD (2026-12-25)

PCAD's checkout stays at `81eb309` until this queue is empty (on 2026-12-25: 2 jobs running, 21 pending, 58 lines in `~/queue_wave2b_short.txt`, QOS
short, and 13 in `~/queue_wave2_normal.txt`, Phase 16; the feeders run on PCAD, so the laptop can be off). When a group is in: sync it (`CLAUDE.md`
"Artifacts"), run `scripts/regenerate.sh <phase>`, read the log's rule, then `python -m scripts.papers.macros --check`.

| Experiment | Runs left | What it settles | Rule |
|---|---|---|---|
| `phase_11_stacked_seed{43,44}` | 8 | two 3x3 / 2x2 convs per stage at three seeds | PHASE11_LOG "2026-12-13" |
| `phase_11_kernel_controls_seed{43,44}` | 2 | the 5x5 FC net at three seeds | PHASE11_LOG "2026-12-13" |
| `phase_11_vgg_kernel_head_seed{43,44}` | 4 | VGG16 FC without Dropout at three seeds | PHASE11_LOG "2026-12-13" |
| `phase_13_bottleneck_fire_seed{43,44}` | 4 | two Bottleneck units per stage at three seeds | PHASE13_LOG "2026-12-13" |
| `phase_13_unit_hybrids{,_seed43,_seed44}` | 39 | unit x skip x kernel on one body. Gate: each unit type's first run past epoch 1. Then extend `scripts/phase13/bottleneck_fire.py` (`CELLS`, `CHANGES`) | PHASE13_LOG "2026-12-19" |
| `phase_15_kd_soft_gap_seed{43,44}` | 3 | soft distillation on the GAP + BN cells (seed 42: it widens the gap; the 2x2 student loses at seed 43 too) | PHASE15_LOG "2026-12-13" |
| `phase_15_kd_soft_t{2,8}_seed{43,44}` | 8 | temperatures 2 and 8 at three seeds, descriptive only | PHASE15_LOG "2026-12-11" |
| `phase_15_kd_soft_a05`, `_nolsteacher` | 4 | alpha 0.5; a teacher without label smoothing (the teacher is in: 48.90 FP32) | PHASE15_LOG "2026-12-14" |
| `phase_16_resolution_in128_seed{43,44}` | 14 | does the kernel's cost depend on the image size? The rule reads at three seeds; 64 px is complete | PHASE16_LOG |
| `phase_17_width_scaling{,_seed43,_seed44}` | 8 of 24 (seed 42's 3x3 w225 only needs its INT8 evaluation, 847300; the rest are seed 44) | what a MAC buys, 33M to 840M | PHASE17_LOG |

## Next on PCAD, behind the queue above

- **`phase_18_kernel_order`** (`docs/logs/PHASE18_LOG.md`, rule fixed): kalt3-2's kernels in three other orders, 3 seeds, 9 runs on `tupi_4090_short`. Armed
  2026-12-24: `~/phase18_chain.sh` feeds `~/queue_phase18_short.txt` once both queue files are empty and nothing of ours is pending on tupi / beagle (`touch
  ~/phase18_go` starts it at once). It runs from `~/dnn_study_p18`, a code-only clone writing into `~/dnn_study/outputs/pcad`; `~/dnn_study` is not pulled.

## Papers

- Literature notes, venues and 2027 deadlines (2026-12-24): `docs/LITERATURE_NOTES.md`. First dates: IJCNN 31/01, ISVLSI 01/03 (tentative), SBCCI 05/04.
- Paper 2 (`report/paper_winograd_fpga/`): four `\TODO` for the accelerator group. They are author order, their OK on the datapath subsection, whether F(4,3)
  closes above 193 MHz and which build the final ISCAS reports use, and their funding.
- Which email the authors use: the papers say `rassouza@`, the long article `rafael.souza@inf.ufrgs.br`.
- Page cuts wait for a venue.
- Phases 16 and 17 and the mixed-kernel nets are not in the papers yet.
- Figures printed under 0.75 of their drawn size (measured 2026-12-23; not decided yet whether to fix them):
  - paper 3 (`report/paper_recovery/`): `phase_15_distillation/01_distillation.png` at 0.56 and `phase_11_kernel_size_comparison/27_large_stem.png` at 0.61,
    small enough to be hard to read. Same fix as `01_bottleneck_fire` (`cb4075cc`): shorter legend lines, a wider `\includegraphics`, a lower figure if
    the paper gains a page (it has 9).
  - paper 1 (`report/paper_kernel_cost/`): figures 11, 16, 18 and 26 of Phase 11 and 04 of Phase 12 at 0.742-0.745; 0.95 of the text width instead of 0.94
    is enough.
  - `test_article_figures_print_at_a_readable_scale` (`tests/test_phase11_figures.py`) reads only the long article: once these pass, make it read the three
    papers too (their PNGs are at 300 dpi, the article's at 150).

## Repository

- `scripts/train.py` loses a stop signal that arrives between the FP32 fit's stop check and the QAT trainer (847166, PHASE17_LOG "2026-12-25"): check it
  again before QAT. Only with PCAD's queue empty.
- Stage 4 of `docs/plans/REPO_CLEANUP_PLAN.md` (split `scripts/train.py`, one loss hook in `Trainer`): only with PCAD's queue empty.
- After that, `git pull` on PCAD.
- Ask the GPPD admin to check tupi4 (dmesg / MCE, microcode, memtest). `exclude: tupi4` stays until then.

## Postponed or not planned

- Phase 6 on the RTX 4060, memory bandwidth by Nsight Compute, and the break-even point of Winograd's packing (postponed, 2026-11-30): they measure
  cuDNN on GPUs, not the accelerator the papers are about.
- Ideas that change the recipe or have little to do with the kernel: ghost modules, channel shuffle, Tucker / CP, Mixup / CutMix, N:M sparsity, soft weight
  sharing (`docs/plans/EFFICIENCY_IDEAS.md`).
- Architecture search: not planned, it breaks the one-recipe comparison.
- Mobile, edge or server deployment and format export: will not be done (2026-11-30).

# Phase 18 — kernel order (`phase_18_kernel_order`)

An extra study, kept apart from Phase 11 like Phases 13–17: Phase 11's recipe and layout, only the order of the kernels changes; no
Phase 11 yaml, figure, table or log reads these runs. Yamls `configs/experiments/phase_18_kernel_order{,_seed43,_seed44}.yaml`.

## Why (2026-12-24)

The alternating AlexNet 3-2-3-2-3 (64px layout, GAP + BN) beats 3x3 by 0.77 pp at -28 % MACs and sits +1.27 pp above Phase 17's width
curve; the reversed 2-3-2-3-2 sits 0.76 pp below it. The two differ in three things at once: the order, how many convs are 3x3 (three
against two) and conv1's kernel. Nothing measured so far says which of them matters. The literature notes
(`docs/LITERATURE_NOTES.md`, block 1) found no work that controls the order of 2x2 and 3x3 convs.

## Design (rule fixed before any number)

Three new nets with kalt3-2's three 3x3 and two 2x2 convs in another order, seeds 42 / 43 / 44 from the start: 9 runs.

| net | order | conv1 | MACs (64 px, whole net) | params |
|---|---|---|---|---|
| `alexnet_kalt3-2_...` (exists, `phase_11_kernel_head_bn`, 3 seeds) | 3-2-3-2-3 | 3x3 | 120.7M | 1.75M |
| `alexnet_k3-3-3-2-2_...` | 3x3 first, grouped | 3x3 | 115.4M | 1.48M |
| `alexnet_k2-2-3-3-3_...` | 2x2 first, grouped | 2x2 | 151.1M | 2.24M |
| `alexnet_k2-3-2-3-3_...` | alternating | 2x2 | 143.3M | 1.93M |

The MACs differ, so each net is read as its residual against Phase 17's width curve; band 0.46 pp between 3-seed means.

1. The reference is above both grouped nets by more than the band: alternating helps.
2. 3-3-3-2-2 ties or wins: what counts is having the 3x3 convs early, and "alternating" leaves the text.
3. 2-3-2-3-3 is below the reference by more than the band and 3-3-3-2-2 is not: conv1's kernel is the likely cause.
4. Everything inside the band: what counts is how many convs are 3x3.

The parameters differ too (1.48M to 2.24M): a rule-1 or rule-2 reading must say so.

## Runs

The user approved the 9 runs on 2026-12-24, behind the queue already on PCAD: PCAD's tree does not move until that queue ends. The
analysis script comes with the first results.

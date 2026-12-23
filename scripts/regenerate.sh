#!/usr/bin/env bash
# Redraws every tracked table, figure and paper number of Phases 11-17 from the runs tracked in git, then lists what moved.
# On a clean tree nothing should: a file listed at the end means the code or the runs changed since it was committed.
#
#   source .venv/bin/activate
#   scripts/regenerate.sh            # everything: a few minutes, CPU only
#   scripts/regenerate.sh 13 15      # after a sync: these phases, then the index, the roll-up and the papers
#   JOBS=1 scripts/regenerate.sh     # one script at a time (each takes ~0.8 GB of memory; 4 at once by default)
#
# Not here, because they need a checkpoint, a GPU or another repository: docs/REPRODUCE.md, level B. The presented slides
# (scripts/slides.py) are frozen.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

declare -A FIRST=([11]="phase11.analyze_geometry" [14]="phase14.throughput_64px")  # the others of their phase read what these write
declare -A REST=(
  [11]="phase11.factor_effects phase11.design_figures phase11.plot_kernel_comparison phase11.receptive_field"
  [12]="phase12.robustness"
  [13]="phase13.hybrids phase13.bottleneck_fire phase13.mixed_kernels"
  [14]="phase14.winograd_numerics phase14.f63_probe_summary"
  [15]="phase15.distillation"
  [16]="phase16.resolution"
  [17]="phase17.width_scaling"
)
# the scripts that draw a figure a paper uses (scripts/analysis/language.py:PAPER_FIGS): run again for its English copy
export ENGLISH=" phase11.factor_effects phase11.design_figures phase11.plot_kernel_comparison phase11.receptive_field phase12.robustness
 phase13.hybrids phase13.bottleneck_fire phase14.winograd_numerics phase15.distillation "
export MPLBACKEND=Agg OMP_NUM_THREADS=1 LOGS  # one thread each: more only fight over the cores
LOGS=$(mktemp -d); trap 'rm -rf "$LOGS"' EXIT

step() {
  local t=$SECONDS
  if { python -m "scripts.$@" && { [[ ! $ENGLISH =~ [[:space:]]$1[[:space:]] ]] || FIG_LANG=en python -m "scripts.$@"; }; } > "$LOGS/$1" 2>&1
  then echo "ok   $1 ($((SECONDS - t)) s)"; else echo "FAIL $1"; tail -30 "$LOGS/$1"; return 1; fi
}
export -f step
each() { [[ $# == 0 ]] || printf '%s\n' "$@" | xargs -P "${JOBS:-4}" -I{} bash -c 'step {}'; }

phases=("$@"); [[ $# -gt 0 ]] || phases=(11 12 13 14 15 16 17)
first=() rest=()
for p in "${phases[@]}"; do
  rest+=(${REST[$p]:?"no such phase: $p"}); first+=(${FIRST[$p]:-})
done
each "${first[@]}"
each "${rest[@]}"
step build_runs_index
step build_cross_phase_results
step papers.macros --build
echo "changed under results/ and report/:"
git status --short -- results report

# Phase 7: running detection and segmentation

PASCAL VOC, three backbones (`alexnet_bottleneck`, `alexnet_fire`, `alexnet_tv`), FP32 → QAT → INT8. Results: `docs/plans/BEST_MODELS.md`; decisions:
`docs/logs/PHASE7_LOG.md`; hypotheses: `docs/plans/PHASE7_PLAN.md`.

```bash
python -m scripts.train_det_seg detection --model alexnet_bottleneck --dry-run     # print the configuration
python -m scripts.train_det_seg detection --model alexnet_bottleneck --smoke       # 1 epoch of the whole chain, output discarded
python -m scripts.train_det_seg segmentation --model alexnet_fire --stage fp32     # one stage; then qat, then int8
```

On PCAD, one job per stage, each waiting for the one before (arguments: task, stage, model, experiment):

```bash
fp32=$(sbatch --parsable scripts/slurm/det_seg.sbatch detection fp32 alexnet_fire phase_7_detection)
qat=$(sbatch --parsable --dependency=afterok:$fp32 scripts/slurm/det_seg.sbatch detection qat alexnet_fire phase_7_detection)
sbatch --dependency=afterok:$qat scripts/slurm/det_seg.sbatch detection int8 alexnet_fire phase_7_detection
```

**Configuration:** `configs/detection.yaml` and `configs/segmentation.yaml` hold the defaults; `configs/experiments/phase_7_{detection,segmentation}.yaml` hold the
budget the reported runs used. Detection trains on VOC 07+12 trainval and tests on 07 test. torchvision downloads VOC (about 3 GB) on the first run.

**Output:** `outputs/pcad/phase_7_detection_segmentation/<ssd|seg>_<model>_<stage>_<experiment>/`, with `config.yaml`, `git_hash.txt` and `metrics.json` tracked.

**If the mAP is very low (< 10 %)**, check the anchors before the training: recall must be above 95 %.
`python scripts/phase7/check_anchor_recall.py --model alexnet_bottleneck --img-size 256 512`. The first runs failed this way (PHASE7_LOG, Stage 9).

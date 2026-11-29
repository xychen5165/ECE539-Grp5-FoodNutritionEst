# Review and reproduce B12

Run the CPU-only review commands from [013 RUN.md](../013-b-clip-vitb16/RUN.md). They verify B11/B12 source hashes, 90 epochs per condition, totals/density CSVs, checkpoint evidence and all paired comparisons. No models are loaded.

Historical command (completed evidence, do not overwrite):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b12-mass-density-20261129/source/B_nutrition_estimation/run_mass_density_pipeline.py --run-root /home/yuyf/cs539/b12-mass-density-20261129/run
```

For a new rerun, restore a fresh external workspace, optionally initialize its private Git snapshot, retain the approved original server storage layout, and run its pipeline with a fresh --run-root. The verbatim pipeline/comparison scripts hardcode the original B11 feature/cache/baseline and B6 input paths. Other machines require an explicit reviewed filesystem-path adaptation with its own source SHA; do not silently edit snapshots or historical environment records.

Observed Python/CUDA dependencies are unchanged from B11. Images/crops, B/16 frozen features, train-only normalizers and B/16 pretrained weights are unchanged. The original B/32 cache reconstructs the fresh B11-matched raw head weights. B12 adds no dependency, dataset, split or app-interface change. Density targets/scales derive from train labels only; true mass is never passed at inference. Fixed auxiliary weight 0.25, batch 8/accumulation 4, 30 epochs with 3 head-only, seeds 0/1/2. Do not retune from these dev results under the same run ID.

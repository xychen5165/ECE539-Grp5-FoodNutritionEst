# Diagnostic records and reproduction

Use [013's CPU-only review commands](../013-b-clip-vitb16/RUN.md) to recompute retained per-dish errors, tail contributions, the label-assisted mass oracle, B11 seed-average predictions and all 27 neighbor predictions/aggregates. The 103 annotation joins are checked against the dev-only manifest; raw mask pixels remain external, so this is not a new IoU run.

Historical scripts in code/historical_scripts/ contain the original absolute server paths and should not be executed directly from this package. Exact original invocations were:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b11-clip-vitb16-20261129/analyze-errors.py
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b12-mass-density-20261129/neighbor-diagnostic.py
```

A new pixel/inference replay requires approved external images, annotation/predicted-mask pixels, three B11 checkpoints, official B/16 weights and the recorded runtime. Prepare new output paths and record a new script SHA if path adaptation is needed. Never overwrite the archived diagnostic evidence. D1 replays all 538 baseline predictions per seed before interventions; then it modifies only the fixed manually identified neighbor/sham regions, using two fixed fills. The corrected actual protocol is neighbor-protocol.json; its image-only correction occurred before any intervention inference. Pixel-verification.json verifies all 16 edited inputs outside the registered areas.

The single-case D1 and oracle-mass calculations are diagnostics, not independent generalization scores or automatic production preprocessing. No extra training or final-test evaluation occurred.

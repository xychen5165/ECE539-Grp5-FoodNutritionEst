#!/bin/bash
set -euo pipefail
cd /home/yuyf/cs539/b11-clip-vitb16-20261129/source
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
exec /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b11-clip-vitb16-20261129/source/B_nutrition_estimation/run_vitb16_pipeline.py --input-root /home/yuyf/cs539/b6-inputs --run-root /home/yuyf/cs539/b11-clip-vitb16-20261129/run --features-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-cache /home/yuyf/cs539/b6-clip-cache --b6-results /home/yuyf/cs539/b6-run-20261122/results/B6 > /home/yuyf/cs539/b11-clip-vitb16-20261129/pipeline.log 2>&1

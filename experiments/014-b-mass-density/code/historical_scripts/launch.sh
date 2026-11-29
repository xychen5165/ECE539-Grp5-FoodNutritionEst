#!/bin/bash
set -euo pipefail
cd /home/yuyf/cs539/b12-mass-density-20261129/source
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
exec /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b12-mass-density-20261129/source/B_nutrition_estimation/run_mass_density_pipeline.py --run-root /home/yuyf/cs539/b12-mass-density-20261129/run > /home/yuyf/cs539/b12-mass-density-20261129/pipeline.log 2>&1

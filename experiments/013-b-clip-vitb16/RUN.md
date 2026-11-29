# Review and reproduce B11

## Review retained B11/B12 and diagnostic records without training

From the repository root, use Python with NumPy. Choose a fresh external destination:

```bash
python experiments/013-b-clip-vitb16/code/prepare_workspace.py --destination /tmp/food-nutrition-new-record-review
python experiments/013-b-clip-vitb16/code/verify_records.py --workspace /tmp/food-nutrition-new-record-review --repo-root "$PWD" --output /tmp/food-nutrition-new-record-verification.json
```

The old 008 helper remains unchanged and can independently recheck B6-B10. The new helper restores a separate B11/B12 source overlay. It copies no final-test split, raw input, feature array or weight, and makes no network call. Verification recomputes all seed metrics, paired intervals, seed-average predictions, diagnostic scores and group-keyed joins. Annotation/image pixels remain external, so it validates retained annotation joins rather than claiming a new pixel IoU computation.

## Historical training command and approved storage

The original environment was /home/yuyf/cs539/b6-env, Python 3.9.25, CUDA torch 2.8.0+cu128, OpenCLIP 2.24.0. All observed dependencies are in environment.json and requirements.txt; these pins are not a full transitive lock. The legacy unit suite also imports existing CLIP/SAM dependencies.

Historical command (archival, do not overwrite this completed run):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 /home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b11-clip-vitb16-20261129/source/B_nutrition_estimation/run_vitb16_pipeline.py --input-root /home/yuyf/cs539/b6-inputs --run-root /home/yuyf/cs539/b11-clip-vitb16-20261129/run --features-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-cache /home/yuyf/cs539/b6-clip-cache --b6-results /home/yuyf/cs539/b6-run-20261122/results/B6
```

For an explicitly requested new rerun, prepare a fresh external workspace with the optional --initialize-git flag (private, no remotes); run its B_nutrition_estimation/run_vitb16_pipeline.py with fresh --run-root and --features-root, approved external caches/inputs and baseline paths. This creates a new execution SHA and result. It does not reproduce the historical commit identity. Additional restored tests may also exist; keep an exact environment/source record.

The official B/16 SHA256 is 5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f. B/32 is needed only to reconstruct fresh seed-matched head initialization; trained B6/B11 checkpoints do not initialize the new B11 run. Cache and image access must be approved by the project owner. No automatic GitHub synchronization is part of these commands.

## Post-hoc ensemble

results/ensemble/ is formed by averaging the three retained B11 prediction vectors per dish. There is no new training or checkpoint selection. Its CSV retains full precision so 0.2687386659639241 can be recomputed exactly; this differs from the 0.2778 average of three single-model errors. A deployed ensemble would require all three checkpoints and consistent Part A inputs; it has not been integrated or tested on final test.

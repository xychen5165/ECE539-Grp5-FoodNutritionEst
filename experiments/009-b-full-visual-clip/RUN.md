# B7 commands and external artifacts

## Verify the retained records without training

From this main-based repository root, use a Python environment with NumPy:

```bash
python experiments/008-b-two-block-clip/code/prepare_workspace.py \
  --destination /tmp/food-nutrition-record-review
python experiments/008-b-two-block-clip/code/verify_records.py \
  --workspace /tmp/food-nutrition-record-review \
  --output /tmp/food-nutrition-record-verification.json
```

Use a fresh destination. This verifies all five conditions, exact source fingerprints,
canonical IDs/labels and paired intervals. It does not load weights, train, read final
test, install dependencies or contact GitHub. Data and code in this branch stay unchanged.

## Explicitly reproduce a new training run

This step is optional and was not executed when packaging these records. Use the
recorded environment and an external private workspace. The helper's optional Git
snapshot gives a new rerun its own SHA; it does not recreate the old execution commit.

```bash
python experiments/008-b-two-block-clip/code/prepare_workspace.py \
  --destination /tmp/food-nutrition-training-repro --initialize-git
```

Set REPRO=/tmp/food-nutrition-training-repro, PYTHON to the verified server environment's
Python executable, INPUTS to the approved input root, NEW_RUN_ROOT to a fresh external
output directory, and CLIP_CACHE to the existing official CLIP cache for B6/B7. Then:

```bash
cd "$REPRO"
export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u -B B_nutrition_estimation/run_b7_pipeline.py \
  --input-root "$INPUTS" --clip-cache "$CLIP_CACHE" \
  --b6-results "$REPRO/artifacts/record-review/B6/results/B6" \
  --b5-results "$REPRO/experiments/007-b-partial-clip-finetune/results/B5" \
  --run-root "$NEW_RUN_ROOT"
```

B6/B7 need the 2673 RGB/crop pairs, crop/download manifests, the two verified feature
arrays and official CLIP weights. B8-B10 need only the two cached feature arrays for
training. No raw input/feature/model file is supplied in Git. All hashes and approved
storage/access instructions are in artifact-manifest-009.json and the raw manifest.
Obtain access from the project owner; never substitute mismatched files silently.

The core dependency pins are in requirements.txt; full observed versions, Python,
hardware and runtime limitations are in environment-009.json. Historical B6/B7
used Linux Python 3.9.25, torch 2.8.0+cu128, OpenCLIP 2.24.0. B8-B10 used the same
server environment on CPU, one thread; the full preflight also imports legacy
CLIP/SAM unit-test dependencies. The dependency list is not a full transitive lock.

Primary-baseline arguments above use retained verified records. When running a fresh
sequence, pass the newly completed and verified baseline result folder instead. B10
must not start before B9's three seeds, metrics/predictions and verification are complete.
Preserve any failed run separately. Never overwrite records here or tune the fixed
settings from these development outcomes. No automatic GitHub synchronization.

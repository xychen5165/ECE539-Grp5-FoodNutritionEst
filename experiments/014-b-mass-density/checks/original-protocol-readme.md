# B12: explicit mass and nutrient density

Owner: YifeiDorthy. Registered 2026-11-29. Server-only.

Keep B11 RGB/crops, canonical train/dev split, ViT-B/16, feature normalization, matched initial head, capacity and tuning budget. Reinterpret the five positive head outputs as mass and four per-gram nutrient densities; multiply predicted mass by densities to obtain total nutrients. Optimize the original five-total normalized L1 plus fixed 0.25 density auxiliary L1. This treatment jointly changes parameterization and supervision, so its components cannot be attributed separately. Training labels alone define density targets and scales. Ground-truth mass is never supplied at inference.

Settings are frozen in `protocol.json`. No dev threshold search, extra budget, test access or silent failure fallback. Three seeds, 30 epochs, 3 head-only epochs. Reuse immutable B11 inputs/features. A one-epoch smoke and all 24 tests must pass before formal training.

The model is a small project-specific adaptation of the mass/per-gram decomposition discussed in [Nutrition5k, sections 4.3–4.4](https://arxiv.org/html/2103.03375v1), not a reproduction of its architecture or depth/volume experiments. Its oracle-mass experiment must not be conflated with predicted-mass results.

Separately inspect neighboring-food sensitivity using retained B11 checkpoints, fixed manually identified image-only rectangles, an equal-area non-food sham, two fill colors and separate original/crop interventions. Verify baseline checkpoint predictions first. This exploratory, dev-selected diagnostic cannot establish a general crop rule or be counted as a new trained condition. No nutrition label is used to locate the intervention regions.

Code and permanent results stay under `/home/yuyf/cs539/b12-mass-density-20261129/`. No local project repository or GitHub update is authorized.

# Experiment 024 result records

Both B18 and B19 completed three seeds and 30 epochs per seed on the fixed train/dev protocol. No final-test evaluation was performed. These records are prepared for the authorized result-only branch publication.

- [B18 stage notes](RUN_NOTES_B18.md): the original B18-only attempt; its B19-not-run statement describes that earlier stage.
- [B19 follow-up notes](RUN_NOTES_B19.md): the subsequently authorized B19 run, including B15/B16 paired comparisons.
- [B18 outcome summary](outcome_summary.json).
- [B19 outcome summary](outcome_summary_B19.json).

| Inference list | B18 mean | B19 mean |
| --- | --- | --- |
| Correct tapped visible foods | 0.2365 | 0.2309 |
| Auto | 0.5153 | 0.5186 |
| Auto + user adds missed foods | 0.2555 | 0.2532 |
| Simulated 65-item menu | 0.5049 | 0.4993 |
| All training ingredients | 0.5447 | 0.5358 |

Values are normalized nutrient MAE means of three individual seeds on development dishes, not per-dish percentage errors. Tapped and auto-adds use annotated ingredients to simulate user input. The menus are simulated from Nutrition5k and are not live Gordon menus. B19 additionally uses depth features. The result does not establish photo-only accuracy or a win over the Nutrition5k paper.

The B18 training evidence is preserved. The original B18 run notes are archived verbatim as RUN_NOTES_B18.md; RUN_NOTES.md is the combined current record. All six small features_seed*.npz exports are explicitly included in this result publication. Checkpoints, raw images, crops and B11 input feature arrays remain excluded.

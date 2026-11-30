# B11: official CLIP ViT-B/16 versus B6

Owner: YifeiDorthy. Server-only experiment.

Execution source: `94249505a0853cef0494b183ef976c11ec246384`. All 21 tests, input checks, frozen/update checks, checkpoint reloads and independent numeric verification passed.

B6 mean normalized nutrient MAE: **0.299567** (sample SD 0.001721).
B11 mean normalized nutrient MAE: **0.277833** (sample SD 0.000208).
B11 minus B6: **-0.021733**; relative error reduction **+7.25%**. These summary means use rounded per-seed metrics; paired deltas below are recomputed from retained CSVs.

| Seed | B6 | B11 | B11 best epoch | Paired B11-B6 delta | 95% group-bootstrap CI |
|---|---:|---:|---:|---:|---|
| 0 | 0.3003 | 0.2776 | 21 | -0.022618 | [-0.039894, -0.005977] |
| 1 | 0.2976 | 0.2779 | 26 | -0.019785 | [-0.035677, -0.004125] |
| 2 | 0.3008 | 0.2780 | 29 | -0.022847 | [-0.038599, -0.008016] |

Paired intervals resample the same 182 plate groups across 538 dev dishes, 1,000 draws with bootstrap seed 0. Negative values favor B11. Each interval is conditional on a trained seed; it does not summarize training-seed uncertainty.

| Target | B6 mean MAE | B11 mean MAE | B11-B6 |
|---|---:|---:|---:|
| mass_g | 39.8387 | 37.0110 | -2.8277 |
| energy_kcal | 60.3990 | 57.3297 | -3.0693 |
| protein_g | 5.4410 | 5.2143 | -0.2267 |
| carbohydrate_g | 5.7953 | 4.9033 | -0.8920 |
| fat_g | 4.6430 | 4.4360 | -0.2070 |

## Interpretation and limits

The headline score averages energy/protein/carbohydrate/fat MAE after dividing by training-set means; mass MAE is reported separately. It is not per-dish percentage error or accuracy.

The experiment changes the official pretrained encoder package (ViT-B/32 to ViT-B/16), including its weights. It does not isolate patch size alone. B/32 frozen features were historically extracted in Colab; B/16 features were freshly extracted FP32 on this server. Images, natural crops, train/dev split, prediction head, optimizer, loss, warmup and tuning budget match B6. Fresh B6 initial head parameters were reconstructed per seed, not loaded from trained B6 models.

Selection uses development results across 30 epochs, and this is one of multiple exploratory development experiments. No final-test images or labels were read. A final untouched test is still required.

Check `../comparison.json` for the secondary B4 comparison and `../verification.json` for independently recomputed results. Full logs and checkpoints remain on the server. There are no Git remotes on this source and no publication or local project repository update was performed.

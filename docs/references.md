# References

Entries 1–8 preserve the November 1, 2026 proposal bibliography for *Photo-Based Daily Nutrition and Gordon Meal Planning*. Their numbering is local to this page and differs from the final report. The [current architecture](architecture.md) records the implemented system; the notes below distinguish proposal ideas from sources used in the final system.

1. **UW Housing Dining. Gordon Nutrislice menu.** Serving and nutrition data for the menu client and planner. Accessed October 29, 2026 in the proposal. [Menu](https://wisc-housingdining.nutrislice.com/menu/gordon-avenue-market).
2. **Kirillov et al. Segment Anything. ICCV, 2023.** Pretrained SAM in component A; the final system freezes its encoders and trains the mask decoder. [Paper](https://arxiv.org/abs/2304.02643).
3. **Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.** Pretrained CLIP in component B; the final B11/B18 models partially fine-tune the visual encoder. [Paper](https://arxiv.org/abs/2103.00020).
4. **Thames et al. Nutrition5k. CVPR, 2021.** RGB nutrition regression data and official partitions. [Paper](https://arxiv.org/abs/2103.03375), [dataset and splits](https://github.com/google-research-datasets/Nutrition5k).
5. **Health Canada. DRI macronutrient reference values and 2023 EER equations.** Initial daily energy and macronutrient targets in component C. [Macronutrients](https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/dietary-reference-intakes/tables/reference-values-macronutrients.html), [energy equations](https://www.canada.ca/en/health-canada/services/food-nutrition/healthy-eating/dietary-reference-intakes/tables/equations-estimate-energy-requirement.html).
6. **NIH ODS. Exercise and Athletic Performance.** Reference for user-confirmed exercise-related protein adjustments. [Fact sheet](https://ods.od.nih.gov/factsheets/ExerciseAndAthleticPerformance-HealthProfessional/).
7. **NIDDK. Body Weight Planner.** Reference for user-confirmed goal-specific energy adjustments. [Resource](https://www.niddk.nih.gov/health-information/weight-management/body-weight-planner).
8. **Zhao et al. Visual nutrition analysis: leveraging segmentation and regression for food nutrient estimation. Frontiers in Nutrition, 2024.** A proposal-stage annotation source considered for segmentation evaluation. The final A training and evaluation instead use the Hand et al. annotation release listed below. [Paper](https://doi.org/10.3389/fnut.2024.1469878).

## Earlier brief references

The brief also listed [Maharsh Suryawala's Food Image Recognition](https://github.com/MaharshSuryawala/Food-Image-Recognition) as background research.

Hand, L., Camps, G., da Silva Torres, R., and Salah, A. A. (2026). *Effects of segmentation granularity on nutrient prediction from real-world food images*. Frontiers in Nutrition, 13, Article 1927530. [Paper](https://doi.org/10.3389/fnut.2026.1927530); [Nutrition5k ingredient annotation release](https://github.com/liamhand/ingredient-level-nutrition-regression). This release supplies the human masks used for the final A train/development subsets. Exact assignments and exclusions are in [A's protocol](../A_food_segmentation/method_comparison/protocol/README.md).

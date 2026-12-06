# Experiment 024 results: B18 and B19

Both variants completed three 30-epoch seeds. This directory is the current execution record; the parent design README describes the pre-run plan.

| Inference list | B18 mean ± sample SD | B19 mean ± sample SD |
| --- | --- | --- |
| tapped | 0.2365 ± 0.0043 | 0.2309 ± 0.0041 |
| auto | 0.5153 ± 0.0138 | 0.5186 ± 0.0376 |
| auto-adds | 0.2555 ± 0.0013 | 0.2532 ± 0.0050 |
| menu65 | 0.5049 ± 0.0112 | 0.4993 ± 0.0044 |
| all | 0.5447 ± 0.0191 | 0.5358 ± 0.0090 |

Development results only. Tapped and auto-adds simulate user input from annotations; the menus are simulated. Lower scores are better. Automatic recognition remains the limiting factor.

- [Combined setup, exact commands, timings and evidence](RUN_NOTES.md)
- [B18 run record](run-records/B18.md) and [original stage notes](RUN_NOTES_B18.md)
- [B19 run record](run-records/B19.md) and [follow-up notes](RUN_NOTES_B19.md)
- [Result index](B18_B19_RESULTS_INDEX.md)
- [Experiment-local development log](DEVELOPMENT_LOG.md)
- [Contributing review](CONTRIBUTING_REVIEW.md)
- [Publication validation](publication-validation.json)

The training-stage JSON fields stating no commit/push are historical execution records; they are preserved as captured. This result-only publication uses a separate commit. No changes to main or xin-workspace and no merge are included.

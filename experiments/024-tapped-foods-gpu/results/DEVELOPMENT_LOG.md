# Experiment 024 development log

- 2026-12-05: xychen5165 supplied the frozen 024 script/protocol at 4cabd8f4e0859da4868381bb0cebaccdbc14659f.
- 2026-12-05: YifeiDorthy completed B18 self-test, GPU smoke and 3 × 30-epoch training. Tapped score 0.2365; automatic score 0.5153. All three tapped-versus-B11 paired intervals favor B18. Automatic food recognition remains weak.
- 2026-12-05: YifeiDorthy completed B19 GPU smoke and 3 × 30-epoch training after rechecking inputs and reusing the passed fixed self-test. Tapped score 0.2309; automatic score 0.5186. All three paired intervals favor B19 over each of B15/B16.
- 2026-12-05: Prepared result-only publication, combined reproduction notes and six small feature exports on 024-tapped-foods-results. Historical training records remain preserved; no final-test evaluation, source/dependency changes, PR or merge is included.

Shared development logs remain unchanged to retain the requested results-only scope. Evidence and per-seed limitations are linked from README.md and RUN_NOTES.md.

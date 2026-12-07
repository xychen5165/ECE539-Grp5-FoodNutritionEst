# Contributing review: experiment 024 results

Reviewed against CONTRIBUTING.md at the result-branch base commit.

| Requirement | Evidence / status |
| --- | --- |
| Focused branch and scope | 024-tapped-foods-results; additions only under experiments/024-tapped-foods-gpu/results/ |
| English shared documentation | Combined run notes, variant records, result index and development log are English |
| Matched splits and controlled comparisons | Fixed 2,135 train / 538 dev protocol, registered 5 paired comparisons, no final-test evaluation |
| Training and verification evidence | 6 × 30-epoch logs, 2 GPU smoke runs, fixed self-test, input hashes and checkpoint reload/frozen-parameter checks |
| Results supported by evidence | Metrics and 30 seed/list dev prediction CSVs; publication validation recomputes scores from these CSVs |
| Small artifacts only | Six explicit learned-feature exports; checkpoints, original RGBs/crops, credentials and private identity mappings excluded |
| Instructions and status | Current README/RUN_NOTES plus experiment-local log; shared files unchanged under requested scope |
| Earlier results preserved | Server SHA-256 checks passed; transferred records checked against the source manifest |
| Review and merge | Teammate review pending; no PR opened or merge performed |

The new commit uses the existing YifeiDorthy Git identity. Historical JSON no-publication flags describe the execution stage and are retained; this publication is separately authorized.

# Reserved-test evaluation record

## Fixed decisions before testing

- Branch: `experiment/b18-system-evaluation`.
- Protocol commit: `1b9e298fc23262ca0a47897e08811f1501828f14`.
- Evaluator/preflight commit: `2f0cc9247dce235d6a92f53b8a959dbe9ab5b5eb`.
- The source manifest and protocol receipt were recorded before the first final-test prediction. The test uses existing development-selected B11/B18 weights, not newly trained models.
- Seven synthetic guard tests passed locally and on the server. Three dev crops exactly matched historical PNG hashes and boxes. All B11/B18 predictions on the 16-dish dev preflight exactly matched the prior verified evaluation (maximum absolute difference zero).
- Formal test execution was launched at `2026-12-08T22:31:36.012857+00:00` in an isolated server workspace. CUDA device 0 is one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition. The checkpoint/data sources remain outside this experiment directory.

## Completed execution

The run completed at `2026-12-08T22:40:51.877567+00:00` (16:40:51 Central), with all six stages exiting zero. Total elapsed time was approximately 9 min 15 sec. Input download and fixed SAM preprocessing took 326.5 seconds; the neural stage took 168.1 seconds (159.7 seconds inside the evaluator); C/D replay took 58.7 seconds. There was no failed formal-test inference or outcome-driven repair/retry.

- Primary neural normalized MAE: B11 0.2799173, B18 + simulated additions 0.2627476. Paired delta −0.0171696, 95% interval [−0.0357460, 0.0009510].
- Primary true final planning deviation: B11 0.0099236, B18 0.0101452. Paired delta +0.0002216 [−0.0008884, 0.0013755].
- True energy-ceiling violations under joint ranking: 24/1,518 (1.58%) for B11; 44/1,518 (2.90%) for B18. Estimated-intake ceiling violations: zero.
- All 506 dishes / 204 groups were retained. Six dishes had unsupported ingredient names; none required a full-frame crop fallback. The predeclared 505-dish prior-access sensitivity did not change the qualitative conclusions.
- Independent verification reconstructed 9,108 neural prediction rows and 7,084 unique decisions with zero metric discrepancy. All nine protected weight files retained their original hashes. Additional checks independently reconstructed the sensitivity and verified exact propagation of intake energy errors into final totals.

## Provenance and interpretation

The orchestration runner preserves exact commands, start/end times, exit codes, checkpoint and input hashes, and independent verification in `results/audit/`. Actual environment versions were subsequently collected using the evaluation interpreter. An initial post-run package probe used system Python by mistake; its output is retained separately and is not the model environment. This metadata correction did not change inference, predictions or metrics.

The formal test used fixed development-selected weights and no training. The protocol and evaluator source manifests were not edited after test prediction. Post-run work adds documentation, figures, artifact hashes, and independent audit checks only. Results support an uncertain lower neural-error point estimate for assisted B18, but do not establish better downstream planning. This record does not replace fresh measurements with historical development values.

# Component and interface checks

Keep cross-component checks here. A directory containing tests is not a second
implementation of the application.

- `test_daily_tracking.py`: current C bookkeeping and menu behavior.
- `test_cd_integration.py`: current C-to-D handoff and planning constraints.
- `test_b18_runtime.py`: current B18 module parity with the report notebook and
  add-only inference invariants, using synthetic inputs without checkpoints.
- Historical `test_b_input_comparison.py` now lives in
  [legacy-b](../experiments/legacy-b/README.md). Restore the pre-cleanup tree
  before running it or the old 008/013 workspace helpers; original bytes and
  original test paths are preserved in that restored tree.

Run the current checks from the repository root:

```bash
python -m unittest discover -s tests -p 'test_daily_tracking.py' -v
python -m unittest discover -s tests -p 'test_cd_integration.py' -v
python -m unittest discover -s tests -p 'test_b18_runtime.py' -v
```

Experiment-specific evaluators and tests stay under their experiment directories.
See each experiment's README/RUN.md; root tests do not validate all experiments
or rerun neural evaluation. See the [experiment index](../experiments/README.md).

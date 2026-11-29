# Record-package review

- Focused main-based branch; only experiments/ changes, as explicitly requested.
- English records follow the existing 006/007 protocol/run-record/results layout.
- Metrics, predictions and original frozen protocol/environment retained unchanged.
- All code fingerprints resolve to shared unchanged main files or verbatim local snapshots.
- Reproduction materializes a new external workspace; it does not alter main implementation or data splits.
- Historical tests/smoke/reload are linked; packaging numerically rechecks all five methods without new training.
- Raw images, feature arrays, model checkpoints, credentials and private mappings excluded.
- Existing 001-007 and root development log left unchanged by the requested scope; the experiment index records this addition.
- Teammate review, PR/merge and GitHub publication remain pending; no approval is claimed.

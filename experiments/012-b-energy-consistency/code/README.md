# B10 execution-code snapshots

Files under B_nutrition_estimation/ and tests/ are byte-identical to the recorded
execution sources, not relocated/adapted implementations. Their ROOT/import rules
expect their original repository-relative locations. Run them from the isolated
workspace prepared by [the shared helper](../../008-b-two-block-clip/code/prepare_workspace.py),
not directly inside this code/ directory. Shared main files are fingerprinted in
[workspace-manifest.json](../../008-b-two-block-clip/code/workspace-manifest.json).

See [RUN.md](../RUN.md). Preparation copies code, permitted split manifests and small
evidence only; it never downloads data, loads models, starts training or contacts
GitHub. Optional private Git initialization exists only for an explicitly requested
new rerun; that rerun gets its own source SHA and output path.

Original execution source hashes remain in [environment-012.json](../environment-012.json)
and [packaging.json](../packaging.json). The B9 shared training module contains the
fixed B10 penalty branch; B10's wrapper selects it without changing the model or
target transform. No B_nutrition_estimation/ files in the main checkout are changed.

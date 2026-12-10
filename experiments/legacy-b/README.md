# Historical component B scripts

The current B package contains only B18 and its explicit B11 fallback. Earlier
training, feature extraction, depth, composition, input-ablation, and integration
scripts are preserved byte-for-byte in [snapshot/](snapshot/), with original
paths and SHA256 values in [manifest.json](manifest.json). They are historical
sources, not an importable part of the current runtime.

## Reproduce earlier commands

```bash
python experiments/legacy-b/prepare_workspace.py --destination /tmp/food-history
cd /tmp/food-history
```

This restores the complete pre-cleanup source tree from main-history commit
`03eb6114f812ee2cc416ad5325f08ea6d527474b`, including the original B scripts, tests, requirements,
and experiment helpers. It needs local Git history, performs no network access,
and refuses an existing destination. External datasets/caches remain external;
install the selected experiment's recorded environment. Do not execute snapshot
files in place: their imports and paths deliberately retain the original layout.

For scripts requiring a Git execution SHA, use a detached worktree instead:

```bash
git worktree add --detach /tmp/food-history-git 03eb6114f812ee2cc416ad5325f08ea6d527474b
```

Run experiment 008/013's `code/prepare_workspace.py` from that restored checkout,
then follow its RUN.md. Other historical commands in experiment records are
relative to this restored repository, not the current B package. Existing
protocols, numeric evidence and frozen execution scripts are unchanged.

For a shallow clone, fetch the recorded commit before using the restoration tool.

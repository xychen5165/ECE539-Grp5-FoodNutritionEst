# Code snapshots and review tooling

Execution files under B_nutrition_estimation/, tests/, src/ or historical_scripts/ are copied verbatim, with source hashes in packaging.json and historical environment/provenance records. They are not relocated/adapted implementations. Their ROOT rules or server constants expect the original layout. Do not execute historical scripts directly here: some name existing server output paths.

The new 013 prepare_workspace.py restores original repository-relative files in a fresh external workspace. verify_records.py is new packaging-only tooling: it uses NumPy, retained prediction CSVs and common evaluation functions; it does not load models or rerun training. See RUN.md and the shared 013 guide. Original execution SHAs are historical provenance, not claims that the new packaging commit ran the experiment.

Full training reruns require the recorded external RGB/crops, feature arrays, weights and approved runtime/storage. B12 and diagnostic scripts retain historical absolute paths; use the documented server layout or make a separately reviewed path adaptation and record its new source SHA. A fresh run must have a new output directory and a new private source snapshot; never overwrite historical evidence.

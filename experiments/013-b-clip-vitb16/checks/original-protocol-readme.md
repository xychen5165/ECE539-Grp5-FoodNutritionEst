# B11: CLIP ViT-B/16 encoder comparison

Owner: YifeiDorthy. Registered: 2026-11-29. Server-only exploratory experiment.

Replace B6's official CLIP ViT-B/32 with official ViT-B/16. Keep original/crop RGBs, splits, the 66,309-parameter fusion head, last-two-block tuning, optimizer, loss and training budget fixed. Both views still produce 512-dimensional vectors at 224-pixel resolution.

See `protocol.json` for fixed settings and interpretation limits. Fresh B/16 features and training-only statistics are mandatory; the historical B/32 cache is immutable. The fresh initial B6 regression head is reconstructed for each seed, rather than loading a trained B6 checkpoint. This is an encoder/weights package comparison, not an isolated patch-size experiment. Historical B/32 extraction used Colab, while B/16 extraction uses this server.

Run the guarded pipeline from the private server source:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/run_vitb16_pipeline.py --input-root /home/yuyf/cs539/b6-inputs --run-root /home/yuyf/cs539/b11-clip-vitb16-20261129/run --features-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-cache /home/yuyf/cs539/b6-clip-cache --b6-results /home/yuyf/cs539/b6-run-20261122/results/B6
```

The pipeline verifies inputs, runs unit tests, regenerates frozen features, checks real-batch training memory, performs a one-epoch smoke, trains seeds 0/1/2, compares retained B6/B4 predictions, and independently verifies all reported numbers. Final-test data are absent from this private source. No Git remotes are configured.

Permanent weights, features, logs, checkpoints, metrics and comparisons stay under `/home/yuyf/cs539/b11-clip-vitb16-20261129/`. Nothing is published or copied into the user's local project repositories. Pending results must not be described as improvements.

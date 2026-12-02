# Reproduction details

## Verified experiments

The complete FSCA method was independently rerun for HU13–HU18, Dioni–Loukia and PU–PC with seeds 1–10. All thirty jobs completed, and all per-seed OS*, Unk and HOS values exactly matched the corresponding archived experiment records. `results/reference/metrics.json` contains the new run outputs, with metrics stored as fractions rather than percentages.

The recorded runtime is Python 3.11.13, PyTorch 2.4.1+cu124, CUDA 12.4 and cuDNN 9.1 on an NVIDIA RTX 3090. `results/reference/environment.json` provides the recorded software versions. Exact numerical equality is documented for this environment; the summary script also reports seed-level differences when results are generated in another environment.

## Release cleanup

This release retains FSCA and the three manuscript tasks. It removes unrelated model implementations, exploratory GMM/source-calibration branches, unused dataset readers, workstation paths, training logs, caches, editor settings and manuscript working files. It uses the paper configuration by default rather than the earlier experimental defaults. No data cubes or model weights are included.

The network initialization order, feature extractor, loss arithmetic, optimizer settings, target sampling order and threshold update order are preserved. In particular, the feature extractor's original parameter allocation is retained so that seeded initialization consumes the same random sequence.

The implementation was compared with the verified pre-cleanup model on all three task architectures and four configurations (complete, no gate, fixed threshold, global alignment). Exact equality was checked for initial parameter tensors and RNG state, warm-up updates, joint losses and updates, epoch metrics, adaptive thresholds and inference outputs. The tests include an empty gated target pool.

The release entry was also run end to end on HU13–HU18, seed 1, using all 20 warm-up and 200 adaptation epochs. Every output metric, including all per-class accuracies, exactly matched the reference run. Its HOS was 59.01862382888794%. The twelve input-file checksums, Python 3.11 compilation and three included unit tests passed. These checks are recorded in `results/reference/verification.json`.

## Sampling and threshold semantics

- Each source alignment set contains class-k features plus random other-class fill, up to `N=32` samples. If class k is absent, it samples from the source batch.
- Each target subset is sampled uniformly without replacement from the shared gated target pool. Target features are not partitioned by predicted class, and source features are not injected into the target subset.
- If a pool contains at most N samples, each branch uses the whole pool, with its sampled order preserved. The source sets likewise cover the whole source batch when the cap covers that batch.
- Epoch e uses the previous threshold for gating. The first epoch uses 0.5. At epoch end, all observed target maximum scores determine the clipped 0.6 quantile. The first update uses that estimate directly; later updates apply momentum 0.9.
- Training admits scores strictly above the gate threshold. Inference labels a sample unknown when its maximum score is strictly below the final threshold.
- Training uses 20 source-supervised epochs and 200 adaptation epochs. Evaluation uses the final model.

## Metrics

OS* is mean per-class accuracy over shared classes. Unk is accuracy on the pooled target-private class. Each run computes `HOS = 2 * OS* * Unk / (OS* + Unk)`; the reported mean and population standard deviation are then computed over runs. Unannotated background is excluded from these metrics.

`results/reference/metrics.json` retains additional fields from the original evaluator for traceability. The manuscript comparison uses `aa_known`, `unknown` and `hos`.

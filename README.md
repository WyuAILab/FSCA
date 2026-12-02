# FSCA

Code for **FSCA: Full-Scene Selective Class-Wise Alignment for Open-Set Hyperspectral Domain Adaptation**.

FSCA adapts to a complete unlabeled target scene, including unannotated background. Source-supervised one-versus-rest classifiers provide confidence scores; an adaptive gate selects target features, and independent domain discriminators align source-class-indexed subsets with random subsets of the shared gated target pool. The final threshold also rejects unknown classes at inference.

## Environment

The reference experiments use Linux, Python 3.11.13, PyTorch 2.4.1 with CUDA 12.4, cuDNN 9.1, and an NVIDIA RTX 3090. Required Python packages are pinned in the environment files.

From the repository root:

```bash
conda env create -f environment.yml
conda activate fsca
```

Alternatively, in a Python 3.11 environment:

```bash
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements.txt
```

For the reference CPU thread settings:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

The experiment launcher sets these two variables automatically. CPU execution is available with `--device -1`; the reported ten-seed results were obtained on CUDA.

## Data

Place the preprocessed task files under `datasets/` as described in [datasets/README.md](datasets/README.md). This code release contains the class definitions, input-file checksums and data loader. Image cubes and ground-truth files are supplied separately and are excluded from Git.

```bash
python scripts/check_data.py
```

This validates the twelve input files against the exact files used in the reference runs. The source split contains up to 180 labeled samples per shared class; the Dioni class with 150 available samples uses all 150. Full-scene target training uses all image locations. Evaluation uses annotated known and unknown pixels.

## Reproduce the three tasks

```bash
# All three tasks, seeds 1-10, one job at a time on GPU 0.
python scripts/run_experiments.py --device 0

# Inspect commands without starting training.
python scripts/run_experiments.py --dry-run

# One task and seed.
python scripts/run_experiments.py --tasks HU --seeds 1 --device 0

# Continue an interrupted run, keeping existing completed results.
python scripts/run_experiments.py --device 0 --resume
```

Task identifiers are `HU` (HU13–HU18), `Dioni` (Dioni–Loukia), and `PU` (PU–PC). Each run consists of 20 source-supervised epochs followed by 200 adaptation epochs. The launcher explicitly sets the manuscript configuration, including `q=0.6`, momentum `0.9`, initial threshold `0.5`, threshold bounds `[0.05, 0.95]`, and sampling cap `N=32`.

Results are written to `logs/FSCA_full_complete_<task>_s<seed>/`. The run plan and aggregate JSON are written to `results/generated/full_complete/`. The launcher refuses to overwrite completed result files unless `--resume` is used, in which case it skips them.

```bash
python scripts/summarize_results.py
```

The summary reports the mean and **population** standard deviation of each run's OS*, Unk and HOS. HOS is computed separately for each run before aggregation. Incomplete requested seed sets are reported as missing rather than treated as complete experiments.

## Verified full-scene results

| Task | OS* (%) | Unk (%) | HOS (%) |
|---|---:|---:|---:|
| HU13–HU18 | 55.69 ± 2.88 | 58.35 ± 7.28 | **56.79 ± 4.17** |
| Dioni–Loukia | 38.55 ± 2.79 | 44.61 ± 2.95 | **41.27 ± 2.08** |
| PU–PC | 75.68 ± 2.47 | 93.59 ± 10.38 | **83.37 ± 5.18** |

The thirty per-seed results are available in [results/reference/metrics.json](results/reference/metrics.json). They were independently rerun with the original experiment snapshots, seeds 1–10, and final-epoch evaluation. Every rerun matched its archived OS*, Unk and HOS values exactly in the recorded environment.

```bash
python scripts/summarize_results.py --reference
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the release-code checks and implementation details relevant to reproducing these values.

## Protocol and component comparisons

The launcher also exposes the corresponding comparisons without introducing other methods:

```bash
python scripts/run_experiments.py --mode foreground --device 0
python scripts/run_experiments.py --variant no_gate --device 0
python scripts/run_experiments.py --variant fixed05 --device 0
python scripts/run_experiments.py --variant global --device 0
```

`fixed05` fixes the threshold at 0.5 for both training selection and inference. `global` uses one discriminator and pooled source sampling while retaining the total branch sampling budget. The archived thirty-run verification above covers the complete method under the full-scene protocol.

## Code layout

```text
main.py                       Single-seed training entry
model/FSCA.py                 Gating, sampling, alignment and open-set inference
model/DCRN.py                 Spectral-spatial feature extractor
utils/                       Data preparation, training and metrics
datasets/                    Task configurations and input checksums
scripts/run_experiments.py    Three-task experiment launcher
scripts/check_data.py         Input verification
scripts/summarize_results.py  Per-seed aggregation and comparison
results/reference/           Verified metrics and runtime metadata
tests/                       Method and configuration checks
```

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

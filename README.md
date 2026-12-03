# FSCA: Full-Scene Selective Class-Wise Alignment for Open-Set Hyperspectral Domain Adaptation

Official implementation of **FSCA**, which adapts to complete unlabeled hyperspectral target scenes using adaptive target gating and class-wise alignment.

## Framework

![FSCA framework](assets/framework.svg)

## Environment

Python 3.11, PyTorch 2.4.1, and CUDA 12.4. Experiments were run on an NVIDIA RTX 3090.

```bash
git clone https://github.com/WyuAILab/FSCA.git
cd FSCA
conda env create -f environment.yml
conda activate fsca
```

## Dataset Preparation

Prepare the three task datasets: **HU13–HU18**, **Dioni–Loukia**, and **PU–PC**. Place the preprocessed files in `datasets/` following the [data preparation guide](datasets/README.md), then check the inputs:

```bash
python scripts/check_data.py
```

## Training and Evaluation

Run all three tasks with the paper settings and seeds 1–10:

```bash
python scripts/run_experiments.py --device 0
```

Run an individual task:

```bash
python scripts/run_experiments.py --tasks HU --device 0
python scripts/run_experiments.py --tasks Dioni --device 0
python scripts/run_experiments.py --tasks PU --device 0
```

Use `--seeds 1` for a single run or `--resume` to skip completed runs. Training uses 20 source-supervised epochs followed by 200 adaptation epochs. Evaluation runs automatically on the final model.

```bash
python scripts/summarize_results.py
```

Per-run results are saved in `logs/`; the aggregate results are saved in `results/generated/full_complete/summary.json`.

## Results

Full-scene classification results (%, mean ± standard deviation over ten seeds):

| Task | OS* | Unk | HOS |
|---|---:|---:|---:|
| HU13–HU18 | 55.69 ± 2.88 | 58.35 ± 7.28 | **56.79 ± 4.17** |
| Dioni–Loukia | 38.55 ± 2.79 | 44.61 ± 2.95 | **41.27 ± 2.08** |
| PU–PC | 75.68 ± 2.47 | 93.59 ± 10.38 | **83.37 ± 5.18** |

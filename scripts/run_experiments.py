"""Run the manuscript's three tasks with explicit, portable configurations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "HU": ("Houston13_7gt", "Houston18_OS", 32),
    "Dioni": ("HyRank_source", "HyRank_target", 128),
    "PU": ("PaviaU_7gt", "PaviaC_OS", 32),
}


def build_command(task, seed, device, mode, variant):
    source, target, batch = TASKS[task]
    tag = f"FSCA_{mode}_{variant}_{task}_s{seed}"
    command = [
        sys.executable,
        "main.py",
        "--source_dataset",
        source,
        "--target_dataset",
        target,
        "--log_name",
        tag,
        "--seed",
        str(seed),
        "--device",
        str(device),
        "--target_train_mode",
        mode,
        "--threshold_mode",
        "fixed" if variant == "fixed05" else "adaptive_quantile",
        "--unknown_threshold",
        "0.5",
        "--threshold_quantile",
        "0.6",
        "--threshold_momentum",
        "0.9",
        "--threshold_min",
        "0.05",
        "--threshold_max",
        "0.95",
        "--alignment_mode",
        "global" if variant == "global" else "classwise",
        "--align_gate_mode",
        "none" if variant == "no_gate" else "decision_threshold",
        "--train_num",
        "180",
        "--few_train_num",
        "150",
        "--patch",
        "7",
        "--epochs",
        "200",
        "--pre_train",
        "True",
        "--pre_train_epochs",
        "20",
        "--batch",
        str(batch),
        "--align_sample_num",
        "32",
        "--cls_loss_weight",
        "1",
        "--align_loss_weight",
        "1",
        "--draw",
        "False",
    ]
    result = ROOT / "logs" / tag / f"{tag} {source}-{target} seed={seed}.json"
    return command, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", choices=["full", "foreground"], default="full")
    parser.add_argument(
        "--variant",
        choices=["complete", "no_gate", "fixed05", "global"],
        default="complete",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without training"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Skip existing, valid result files"
    )
    args = parser.parse_args()
    if min(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique positive integers.")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Tasks must be unique.")
    jobs = []
    for task in args.tasks:
        for seed in args.seeds:
            command, result = build_command(
                task, seed, args.device, args.mode, args.variant
            )
            jobs.append((task, seed, command, result))
    if not args.dry_run:
        existing = [str(p.relative_to(ROOT)) for _, _, _, p in jobs if p.exists()]
        if existing and not args.resume:
            parser.error(
                "Results already exist; use --resume or archive those results first: "
                + existing[0]
            )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/check_data.py"),
                "--tasks",
                *args.tasks,
            ],
            check=True,
        )
        saved = ROOT / "results/generated" / f"{args.mode}_{args.variant}"
        saved.mkdir(parents=True, exist_ok=True)
        (saved / "plan.json").write_text(
            json.dumps(
                [
                    {
                        "task": t,
                        "seed": s,
                        "command": c[1:],
                        "result": str(p.relative_to(ROOT)),
                    }
                    for t, s, c, p in jobs
                ],
                indent=2,
            )
        )
    env = dict(
        os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1"
    )
    for task, seed, command, result in jobs:
        print(subprocess.list2cmdline(command), flush=True)
        if args.dry_run:
            continue
        if result.exists() and args.resume:
            row = json.loads(result.read_text())
            if not all(k in row for k in ["aa_known", "unknown", "hos"]):
                raise ValueError(f"Invalid existing result: {result}")
            print(f"Skipping completed {task}, seed {seed}", flush=True)
            continue
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not args.dry_run:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/summarize_results.py"),
                "--mode",
                args.mode,
                "--variant",
                args.variant,
                "--tasks",
                *args.tasks,
                "--seeds",
                *map(str, args.seeds),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()

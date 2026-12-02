"""Summarize per-run HOS before averaging, using population standard deviation."""

import argparse
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "HU": ("Houston13_7gt", "Houston18_OS"),
    "Dioni": ("HyRank_source", "HyRank_target"),
    "PU": ("PaviaU_7gt", "PaviaC_OS"),
}
METRICS = {"aa_known": "OS*", "unknown": "Unk", "hos": "HOS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", action="store_true", help="Summarize archived verified results"
    )
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--mode", choices=["full", "foreground"], default="full")
    parser.add_argument(
        "--variant",
        choices=["complete", "no_gate", "fixed05", "global"],
        default="complete",
    )
    args = parser.parse_args()
    reference = json.loads((ROOT / "results/reference/metrics.json").read_text())
    output = {}
    print("| Task | Runs | OS* (%) | Unk (%) | HOS (%) |")
    print("|---|---:|---:|---:|---:|")
    for task in args.tasks:
        rows, missing = [], []
        source, target = TASKS[task]
        for seed in args.seeds:
            if args.reference:
                row = reference[task].get(str(seed))
            else:
                tag = f"FSCA_{args.mode}_{args.variant}_{task}_s{seed}"
                path = ROOT / "logs" / tag / f"{tag} {source}-{target} seed={seed}.json"
                row = json.loads(path.read_text()) if path.is_file() else None
            if row is None:
                missing.append(seed)
                continue
            for key in METRICS:
                if not math.isfinite(row[key]) or not 0 <= row[key] <= 1:
                    raise ValueError(f"Invalid {task}, seed {seed}, metric {key}")
            rows.append((seed, row))
        if missing:
            raise SystemExit(
                f"Incomplete {task}: missing seeds {missing}; no complete-task claim generated."
            )
        metrics = {}
        for key in METRICS:
            values = [100 * row[key] for _, row in rows]
            metrics[key] = {
                "mean": statistics.mean(values),
                "population_sd": statistics.pstdev(values),
                "by_seed": values,
            }
            if (
                not args.reference
                and args.mode == "full"
                and args.variant == "complete"
                and all(str(s) in reference[task] for s, _ in rows)
            ):
                metrics[key]["max_abs_delta_from_reference_pp"] = max(
                    abs(row[key] - reference[task][str(s)][key]) * 100
                    for s, row in rows
                )
        output[task] = {"seeds": [s for s, _ in rows], "metrics": metrics}
        cells = [
            f"{metrics[k]['mean']:.2f} ± {metrics[k]['population_sd']:.2f}"
            for k in METRICS
        ]
        print(f"| {task} | {len(rows)} | " + " | ".join(cells) + " |")
    if not args.reference:
        folder = ROOT / "results/generated" / f"{args.mode}_{args.variant}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

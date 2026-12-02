"""Validate the exact preprocessed input files without using target labels for training."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "HU": ("Houston13_7gt", "Houston18_OS"),
    "Dioni": ("HyRank_source", "HyRank_target"),
    "PU": ("PaviaU_7gt", "PaviaC_OS"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument(
        "--skip-checksum", action="store_true", help="Check file presence only"
    )
    args = parser.parse_args()
    config = json.loads((ROOT / "datasets/dataset_config.json").read_text())
    expected = json.loads((ROOT / "datasets/checksums.json").read_text())
    errors = []
    for task in args.tasks:
        for name in TASKS[task]:
            entry = config[name]
            for field in ["file_name", "gt_file_name"]:
                relative = f"{entry['path']}/{entry[field]}"
                path = args.data_root / relative
                if not path.is_file():
                    errors.append(f"Missing: {relative}")
                    continue
                if not args.skip_checksum:
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                            digest.update(chunk)
                    if digest.hexdigest() != expected[relative]["sha256"]:
                        errors.append(
                            f"Checksum differs from the manuscript input: {relative}"
                        )
                        continue
                print(f"OK {relative}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(
            "See datasets/README.md for the required preprocessed files.",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Train and evaluate FSCA using one explicit random seed."""

import os
from pathlib import Path
from model.FSCA import get_model, parse_args, run_model
from utils.dataLoader import getDataLoader
from utils.utils import getDatasetInfo, seed_torch


def main():
    os.chdir(Path(__file__).resolve().parent)
    args = parse_args()
    source_info = getDatasetInfo(args.source_dataset)
    target_info = getDatasetInfo(args.target_dataset)
    seed_torch(args.seed)
    data_loader = getDataLoader(args, source_info, target_info, drop_last=True)
    model = get_model(args, source_info, target_info)
    run_model(model, data_loader)


if __name__ == "__main__":
    main()

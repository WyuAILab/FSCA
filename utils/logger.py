import torch
from tqdm import tqdm
from typing import Optional
import os
from datetime import datetime
from utils.pyExt import dictTensorItem


class ProgressLogger:
    def __init__(self, epochs: int):
        self.epoch = 0
        self.progress_bar = tqdm(range(1, epochs + 1))
        self.information = {}

    def update(self, dic: Optional[dict] = None):
        self.progress_bar.update()
        self.progress_bar.set_description(f"epoch: {self.epoch + 1}")
        if dic is not None:
            self.add_information(dic)
        self.epoch += 1

    def add_information(self, dic: dict):
        dic = dictTensorItem(dic)
        self.information.update(dic)
        self.progress_bar.set_postfix(self.information)

    def close(self):
        self.progress_bar.close()


class DetailedLossLogger:

    def __init__(
        self, log_dir: str, experiment_name: str, seed: int, log_frequency: int = 1
    ):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.seed = seed
        self.current_epoch = 0
        self.current_step = 0
        self.log_frequency = log_frequency

        os.makedirs(log_dir, exist_ok=True)

        self.log_file = os.path.join(log_dir, f"{experiment_name} seed={seed}.log")

        with open(self.log_file, "w") as f:
            f.write(f"Training Log for {experiment_name} with seed={seed}\n")
            f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")

    def log_epoch_start(self, epoch: int, phase: str = "train"):
        self.current_epoch = epoch
        self.current_step = 0

        with open(self.log_file, "a") as f:
            f.write(f"\nEpoch {epoch + 1} - {phase.upper()} Phase\n")
            f.write("-" * 50 + "\n")

    def log_step(self, step: int, loss_dict: dict, additional_info: dict = None):

        self.current_step = step

        if step % self.log_frequency != 0:
            return

        loss_dict_clean = {}
        for key, value in loss_dict.items():
            if torch.is_tensor(value):
                loss_dict_clean[key] = value.item()
            else:
                loss_dict_clean[key] = value

        # Calculate total loss
        total_loss = sum(loss_dict_clean.values())

        with open(self.log_file, "a") as f:
            f.write(f"Step {step:4d}: ")
            f.write(f"Total_Loss={total_loss:.6f}, ")

            # Record each loss component
            loss_components = []
            for key, value in loss_dict_clean.items():
                loss_components.append(f"{key}={value:.6f}")
            f.write(", ".join(loss_components))

            # Record additional information
            if additional_info:
                additional_components = []
                for key, value in additional_info.items():
                    if torch.is_tensor(value):
                        value = value.item()
                    additional_components.append(f"{key}={value:.6f}")
                if additional_components:
                    f.write(f", {', '.join(additional_components)}")

            f.write("\n")

    def log_epoch_end(self, epoch_metrics):
        if epoch_metrics is None:
            with open(self.log_file, "a") as f:
                f.write(f"Epoch {self.current_epoch + 1} completed\n")
            return

        with open(self.log_file, "a") as f:
            f.write(f"Epoch {self.current_epoch + 1} Summary: ")

            metrics_components = []
            for key, value in epoch_metrics.items():
                if torch.is_tensor(value):
                    value = value.item()
                metrics_components.append(f"{key}={value:.6f}")

            f.write(", ".join(metrics_components))
            f.write("\n")

    def close(self):
        with open(self.log_file, "a") as f:
            f.write("=" * 80 + "\n")
            f.write(
                f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )

"""FSCA implementation for the manuscript and its component comparisons."""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import Accuracy
from utils.meter import OpensetDomainMetric
from utils.Trainer import Trainer
from utils.dataLoader import CombinedLoader
from utils.logger import DetailedLossLogger
from utils.dann import WarmStartGradientReverseLayer, DomainDiscriminator
from utils.utils import mergeArgs, getDevice
from utils.file import check_path
from .DCRN import DCRN


class BinaryClassifiers(nn.Module):
    """Shared MLP with K sigmoid one-versus-rest heads."""

    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ReLU(inplace=True), nn.Dropout(0.3)
        )
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(num_classes)])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.shared(features)
        logits = torch.cat([head(h) for head in self.heads], dim=1)
        return torch.sigmoid(logits)

    def cls_loss(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.shared(features)
        total = torch.tensor(0.0, device=features.device)
        for k in range(self.num_classes):
            logit_k = self.heads[k](h).squeeze(1)
            target_k = (labels == k).float()
            total = total + F.binary_cross_entropy_with_logits(logit_k, target_k)
        return total / self.num_classes


class BinaryDomainDiscriminators(nn.Module):
    """Independent binary domain discriminators with separate warm-start GRLs."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.num_classes = num_classes
        self.discriminators = nn.ModuleList(
            [
                DomainDiscriminator(feature_dim, hidden_size, batch_norm=False)
                for _ in range(num_classes)
            ]
        )
        self.grls = nn.ModuleList(
            [
                WarmStartGradientReverseLayer(
                    alpha=1.0, lo=0.0, hi=1.0, max_iters=1000, auto_step=True
                )
                for _ in range(num_classes)
            ]
        )

    def align_loss(
        self, k: int, src_feat: torch.Tensor, tgt_feat: torch.Tensor
    ) -> torch.Tensor:
        all_feat = torch.cat([src_feat, tgt_feat], dim=0)
        all_feat_rev = self.grls[k](all_feat)
        d_out = self.discriminators[k](all_feat_rev).squeeze(1)
        n_s = src_feat.size(0)
        labels = torch.cat(
            [
                torch.ones(n_s, device=all_feat.device),
                torch.zeros(tgt_feat.size(0), device=all_feat.device),
            ]
        )
        return F.binary_cross_entropy(d_out, labels)


def build_align_sets(
    k: int,
    src_feat: torch.Tensor,
    src_labels: torch.Tensor,
    tgt_feat: torch.Tensor,
    tgt_probs: torch.Tensor,
    tgt_gate_mask: torch.Tensor = None,
    N: int = 32,
    target_sampling_mode: str = "random",
    inject_source_positive: bool = False,
) -> tuple:
    """Build source class-k positives plus random other-class fill, and a uniform random subset of the shared gated target pool. Each set contains at most N features."""
    if target_sampling_mode != "random" or inject_source_positive:
        raise ValueError("FSCA uses random target sampling without source injection.")
    device = src_feat.device
    pos_mask = src_labels == k
    neg_mask = ~pos_mask
    pos_idx = pos_mask.nonzero(as_tuple=True)[0]
    neg_idx = neg_mask.nonzero(as_tuple=True)[0]
    n_pos = min(len(pos_idx), N)
    n_neg = min(len(neg_idx), max(0, N - n_pos))
    if n_pos == 0:
        rand_idx = torch.randperm(src_feat.size(0), device=device)[:N]
        src_align = src_feat[rand_idx]
    else:
        sel_pos = src_feat[pos_idx[torch.randperm(len(pos_idx), device=device)[:n_pos]]]
        if n_neg > 0:
            sel_neg = src_feat[
                neg_idx[torch.randperm(len(neg_idx), device=device)[:n_neg]]
            ]
            src_align = torch.cat([sel_pos, sel_neg], dim=0)
        else:
            src_align = sel_pos
    if tgt_gate_mask is not None:
        tgt_gate_mask = tgt_gate_mask.to(device=device, dtype=torch.bool)
        if tgt_gate_mask.numel() != tgt_feat.size(0):
            raise ValueError("tgt_gate_mask must match target batch size")
        if tgt_gate_mask.sum().item() == 0:
            return (src_align, tgt_feat.new_empty((0, tgt_feat.size(1))))
        tgt_feat = tgt_feat[tgt_gate_mask]
        tgt_probs = tgt_probs[tgt_gate_mask]
    n_tgt = min(tgt_feat.size(0), N)
    if n_tgt == 0:
        return (src_align, tgt_feat.new_empty((0, tgt_feat.size(1))))
    sampled_idx = torch.randperm(tgt_feat.size(0), device=device)[:n_tgt]
    tgt_sampled = tgt_feat[sampled_idx]
    tgt_align = tgt_sampled
    return (src_align, tgt_align)


class Model(nn.Module):

    def __init__(
        self,
        args,
        source_info,
        target_info,
        device,
        in_channels,
        patch,
        known_num_classes,
        unknown_threshold,
        cls_loss_weight,
        align_loss_weight,
        align_sample_num,
    ):
        super().__init__()
        if args.threshold_mode not in {"adaptive_quantile", "fixed"}:
            raise ValueError("Unsupported FSCA threshold mode.")
        self.args = args
        self.source_info = source_info
        self.target_info = target_info
        self.device = device
        self.known_num_classes = known_num_classes
        self.base_unknown_threshold = unknown_threshold
        self.unknown_threshold = unknown_threshold
        self.cls_loss_weight = cls_loss_weight
        self.align_loss_weight = align_loss_weight
        self.align_sample_num = align_sample_num
        self.threshold_mode = getattr(args, "threshold_mode", "adaptive_quantile")
        self.threshold_quantile = getattr(args, "threshold_quantile", 0.6)
        self.threshold_momentum = getattr(args, "threshold_momentum", 0.9)
        self.threshold_min = getattr(args, "threshold_min", 0.05)
        self.threshold_max = getattr(args, "threshold_max", 0.95)
        self.align_gate_mode = getattr(args, "align_gate_mode", "decision_threshold")
        self.alignment_mode = getattr(args, "alignment_mode", "classwise")
        if self.alignment_mode not in {"classwise", "global"}:
            raise ValueError("alignment_mode must be classwise or global")
        self.target_sampling_mode = getattr(args, "target_sampling_mode", "random")
        self.inject_source_positive = (
            str(getattr(args, "inject_source_positive", "False")).lower() == "true"
        )
        self.dynamic_threshold = float(unknown_threshold)
        self.dynamic_threshold_raw = float(unknown_threshold)
        self.dynamic_threshold_initialized = False
        self.joint_epoch = 0
        self.feature_encoder = DCRN(in_channels, patch, known_num_classes)
        self.binary_cls = BinaryClassifiers(288, known_num_classes)
        self.binary_disc = BinaryDomainDiscriminators(288, known_num_classes)
        if self.alignment_mode == "global":
            self.binary_disc.discriminators = self.binary_disc.discriminators[:1]
            self.binary_disc.grls = self.binary_disc.grls[:1]
            self.binary_disc.num_classes = 1
        self.source_oa = Accuracy(task="multiclass", num_classes=known_num_classes)
        self.metric = OpensetDomainMetric(known_num_classes, args)
        self.prediciton_all = []
        self.training_step_count = 0
        self.current_log_metrics = {}
        self.save_test_scores = getattr(args, "save_test_scores", "False") == "True"
        self.test_score_buffer = None
        self._reset_train_epoch_observation()

    def _reset_train_epoch_observation(self):
        self.epoch_target_unknown_sum = 0.0
        self.epoch_target_batch_count = 0
        self.epoch_target_max_prob = []
        self.epoch_target_argmax_hist = torch.zeros(
            self.known_num_classes, dtype=torch.float32
        )
        self.epoch_align_gate_keep_sum = 0.0

    def get_decision_threshold(self) -> float:
        if self.threshold_mode == "fixed":
            return float(self.base_unknown_threshold)
        return float(self.dynamic_threshold)

    def get_align_gate_threshold(self) -> float:
        return self.get_decision_threshold()

    def _predict_open_set(self, features, probabilities):
        max_probability, prediction = probabilities.max(dim=1)
        unknown_mask = max_probability < self.get_decision_threshold()
        prediction = prediction.clone()
        prediction[unknown_mask] = self.known_num_classes
        return (prediction, max_probability, unknown_mask)

    def _estimate_epoch_threshold(self, all_max_prob: torch.Tensor) -> float:
        if self.threshold_mode == "adaptive_quantile":
            threshold = float(
                torch.quantile(all_max_prob, self.threshold_quantile).item()
            )
        else:
            threshold = float(self.base_unknown_threshold)
        threshold = max(self.threshold_min, min(self.threshold_max, threshold))
        return float(threshold)

    def _update_dynamic_threshold(self, all_max_prob: torch.Tensor):
        if self.threshold_mode == "fixed" or all_max_prob.numel() == 0:
            self.dynamic_threshold_raw = float(self.base_unknown_threshold)
            self.dynamic_threshold = float(self.base_unknown_threshold)
            return
        estimated = self._estimate_epoch_threshold(all_max_prob)
        self.dynamic_threshold_raw = estimated
        if not self.dynamic_threshold_initialized:
            self.dynamic_threshold = estimated
            self.dynamic_threshold_initialized = True
            return
        momentum = float(self.threshold_momentum)
        self.dynamic_threshold = (
            momentum * float(self.dynamic_threshold) + (1.0 - momentum) * estimated
        )

    def _collect_target_batch_metrics(
        self, tgt_probs: torch.Tensor, tgt_features: torch.Tensor = None
    ) -> dict:
        max_prob, pred = tgt_probs.max(dim=1)
        unknown_mask = max_prob < self.get_decision_threshold()
        batch_metrics = {
            "tgt_unknown_ratio": unknown_mask.float().mean().item(),
            "tgt_max_prob_mean": max_prob.mean().item(),
            "tgt_max_prob_std": max_prob.std(unbiased=False).item(),
            "tgt_max_prob_p10": torch.quantile(max_prob, 0.1).item(),
            "tgt_max_prob_p50": torch.quantile(max_prob, 0.5).item(),
            "tgt_max_prob_p90": torch.quantile(max_prob, 0.9).item(),
        }
        pred_hist = torch.bincount(pred, minlength=self.known_num_classes).float()
        pred_ratio = pred_hist / pred_hist.sum().clamp(min=1.0)
        for k in range(self.known_num_classes):
            batch_metrics[f"tgt_argmax_ratio_k{k}"] = pred_ratio[k].item()
        self.epoch_target_unknown_sum += batch_metrics["tgt_unknown_ratio"]
        self.epoch_target_batch_count += 1
        self.epoch_target_max_prob.append(max_prob.detach().cpu())
        self.epoch_target_argmax_hist += pred_hist.detach().cpu()
        return batch_metrics

    def _get_align_gate_mask(
        self, tgt_probs: torch.Tensor, tgt_features: torch.Tensor = None
    ):
        if self.align_gate_mode == "decision_threshold":
            gate_threshold = self.get_align_gate_threshold()
            max_prob = tgt_probs.max(dim=1).values
            gate_mask = max_prob > gate_threshold
            return (gate_mask, float(gate_threshold))
        gate_mask = torch.ones(
            tgt_probs.size(0), dtype=torch.bool, device=tgt_probs.device
        )
        return (gate_mask, 0.0)

    def _summarize_train_epoch_observation(self) -> dict:
        if self.epoch_target_batch_count == 0:
            return {}
        all_max_prob = torch.cat(self.epoch_target_max_prob)
        self._update_dynamic_threshold(all_max_prob)
        pred_ratio = (
            self.epoch_target_argmax_hist
            / self.epoch_target_argmax_hist.sum().clamp(min=1.0)
        )
        epoch_metrics = {
            "tgt_unknown_ratio_epoch": self.epoch_target_unknown_sum
            / self.epoch_target_batch_count,
            "tgt_max_prob_mean_epoch": all_max_prob.mean().item(),
            "tgt_max_prob_std_epoch": all_max_prob.std(unbiased=False).item(),
            "tgt_max_prob_p10_epoch": torch.quantile(all_max_prob, 0.1).item(),
            "tgt_max_prob_p25_epoch": torch.quantile(all_max_prob, 0.25).item(),
            "tgt_max_prob_p50_epoch": torch.quantile(all_max_prob, 0.5).item(),
            "tgt_max_prob_p75_epoch": torch.quantile(all_max_prob, 0.75).item(),
            "tgt_max_prob_p90_epoch": torch.quantile(all_max_prob, 0.9).item(),
            "decision_threshold_epoch": self.get_decision_threshold(),
            "decision_threshold_raw_epoch": float(self.dynamic_threshold_raw),
            "align_gate_threshold_epoch": self.get_align_gate_threshold(),
            "align_gate_keep_ratio_epoch": self.epoch_align_gate_keep_sum
            / self.epoch_target_batch_count,
        }
        for k in range(self.known_num_classes):
            epoch_metrics[f"tgt_argmax_ratio_k{k}_epoch"] = pred_ratio[k].item()
        return epoch_metrics

    def get_current_metrics(self):
        return self.current_log_metrics

    def _reset_test_score_buffer(self):
        self.test_score_buffer = {
            "probs": [],
            "max_prob": [],
            "prediction": [],
            "label": [],
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_encoder(x)["features"]

    def pre_train_step(self, batch):
        x, y = batch
        feat = self.encode(x)
        loss_cls = self.binary_cls.cls_loss(feat, y)
        self.current_log_metrics = {}
        with torch.no_grad():
            pred = self.binary_cls(feat).argmax(dim=1)
        self.source_oa.update(pred, y)
        return loss_cls

    def pre_train_optimizer(self):
        return torch.optim.SGD(
            [
                {"params": self.feature_encoder.parameters()},
                {"params": self.binary_cls.parameters()},
            ],
            lr=self.args.lr_encoder,
            momentum=0.9,
            weight_decay=0.0005,
        )

    def pre_train_epoch_end(self):
        dic = {"source_oa": self.source_oa.compute()}
        self.source_oa.reset()
        return dic

    def train_step(self, batch):
        source_batch, target_batch = batch
        src_x, src_y = source_batch
        if isinstance(target_batch, (list, tuple)):
            tgt_x = target_batch[0]
        else:
            tgt_x = target_batch
        src_feat = self.encode(src_x)
        tgt_feat = self.encode(tgt_x)
        loss_cls = self.binary_cls.cls_loss(src_feat, src_y) * self.cls_loss_weight
        with torch.no_grad():
            tgt_probs = self.binary_cls(tgt_feat)
            batch_metrics = self._collect_target_batch_metrics(tgt_probs, tgt_feat)
            tgt_align_gate_mask, align_gate_threshold = self._get_align_gate_mask(
                tgt_probs, tgt_feat
            )
            align_gate_keep_ratio = tgt_align_gate_mask.float().mean().item()
            self.epoch_align_gate_keep_sum += align_gate_keep_ratio
            self.current_log_metrics = {
                key: batch_metrics[key]
                for key in [
                    "tgt_unknown_ratio",
                    "tgt_max_prob_mean",
                    "tgt_max_prob_std",
                    "tgt_max_prob_p10",
                    "tgt_max_prob_p50",
                    "tgt_max_prob_p90",
                ]
            }
            self.current_log_metrics["decision_threshold"] = (
                self.get_decision_threshold()
            )
            self.current_log_metrics["align_gate_threshold_current"] = (
                self.get_align_gate_threshold()
            )
            self.current_log_metrics["align_gate_keep_ratio"] = align_gate_keep_ratio
            self.current_log_metrics["align_gate_threshold"] = align_gate_threshold
        loss_align = torch.tensor(0.0, device=self.device)
        if self.alignment_mode == "global":
            if self.target_sampling_mode != "random" or self.inject_source_positive:
                raise ValueError(
                    "global ablation requires random targets and no injection"
                )
            gated_target = tgt_feat[tgt_align_gate_mask]
            if src_feat.size(0) and gated_target.size(0):
                source_sets, target_sets = ([], [])
                for _ in range(self.known_num_classes):
                    si = torch.randperm(src_feat.size(0), device=src_feat.device)[
                        : self.align_sample_num
                    ]
                    ti = torch.randperm(gated_target.size(0), device=tgt_feat.device)[
                        : self.align_sample_num
                    ]
                    source_sets.append(src_feat[si])
                    target_sets.append(gated_target[ti])
                loss_align = (
                    self.binary_disc.align_loss(
                        0, torch.cat(source_sets), torch.cat(target_sets)
                    )
                    * self.align_loss_weight
                )
        else:
            for k in range(self.known_num_classes):
                src_align, tgt_align = build_align_sets(
                    k,
                    src_feat,
                    src_y,
                    tgt_feat,
                    tgt_probs,
                    tgt_gate_mask=tgt_align_gate_mask,
                    N=self.align_sample_num,
                    target_sampling_mode=self.target_sampling_mode,
                    inject_source_positive=self.inject_source_positive,
                )
                if src_align.size(0) == 0 or tgt_align.size(0) == 0:
                    continue
                loss_align = loss_align + self.binary_disc.align_loss(
                    k, src_align, tgt_align
                )
            loss_align = loss_align / self.known_num_classes * self.align_loss_weight
        loss_dic = {"loss_cls": loss_cls, "loss_align": loss_align}
        self.training_step_count += 1
        if self.training_step_count % 100 == 0:
            print(
                f"\n[Step {self.training_step_count}] loss_cls={loss_cls.item():.4f}  loss_align={loss_align.item():.4f}  tgt_unknown_ratio={self.current_log_metrics['tgt_unknown_ratio']:.3f}  align_gate_keep_ratio={self.current_log_metrics['align_gate_keep_ratio']:.3f}  tgt_max_prob_p50={self.current_log_metrics['tgt_max_prob_p50']:.3f}  tgt_max_prob_p90={self.current_log_metrics['tgt_max_prob_p90']:.3f}"
            )
        with torch.no_grad():
            src_pred = self.binary_cls(src_feat).argmax(dim=1)
        self.source_oa.update(src_pred, src_y)
        return {"loss": sum(loss_dic.values()), "information": loss_dic}

    def train_optimizer(self):
        opt_enc = torch.optim.SGD(
            [
                {"params": self.feature_encoder.parameters()},
                {"params": self.binary_cls.parameters()},
            ],
            lr=self.args.lr_encoder,
            momentum=0.9,
            weight_decay=0.0005,
        )
        opt_disc = torch.optim.SGD(
            self.binary_disc.parameters(),
            lr=self.args.lr_domain,
            momentum=0.9,
            weight_decay=0.0005,
        )
        return (opt_enc, opt_disc)

    def train_epoch_end(self):
        dic = {"source_oa": self.source_oa.compute()}
        dic.update(self._summarize_train_epoch_observation())
        self.joint_epoch += 1
        self.source_oa.reset()
        self._reset_train_epoch_observation()
        return dic

    def test_step(self, batch):
        x, y = batch
        feat = self.encode(x)
        probs = self.binary_cls(feat)
        pred, max_prob, _ = self._predict_open_set(feat, probs)
        self.metric.update(pred, y)
        if self.save_test_scores:
            self.test_score_buffer["probs"].append(probs.detach().cpu())
            self.test_score_buffer["max_prob"].append(max_prob.detach().cpu())
            self.test_score_buffer["prediction"].append(pred.detach().cpu())
            self.test_score_buffer["label"].append(y.detach().cpu())

    def test_end(self):
        self.metric.finish()
        if self.save_test_scores and self.test_score_buffer is not None:
            save_dir = f"logs/{self.args.log_name}"
            check_path(save_dir)
            save_path = f"{save_dir}/{self.args.log_name} {self.args.source_dataset}-{self.args.target_dataset} seed={self.args.seed} test_scores.pt"
            torch.save(
                {
                    "probs": torch.cat(self.test_score_buffer["probs"], dim=0),
                    "max_prob": torch.cat(self.test_score_buffer["max_prob"], dim=0),
                    "prediction": torch.cat(
                        self.test_score_buffer["prediction"], dim=0
                    ),
                    "label": torch.cat(self.test_score_buffer["label"], dim=0),
                    "unknown_threshold": self.base_unknown_threshold,
                    "decision_threshold": self.get_decision_threshold(),
                    "align_gate_threshold": self.get_align_gate_threshold(),
                    "threshold_mode": self.threshold_mode,
                    "target_train_mode": getattr(
                        self.args, "target_train_mode", "full"
                    ),
                    "align_gate_mode": self.align_gate_mode,
                    "target_sampling_mode": self.target_sampling_mode,
                    "inject_source_positive": self.inject_source_positive,
                    "source_dataset": self.args.source_dataset,
                    "target_dataset": self.args.target_dataset,
                    "seed": self.args.seed,
                },
                save_path,
            )
        self.test_score_buffer = None

    def prediction_step(self, batch):
        x = batch
        feat = self.encode(x)
        probs = self.binary_cls(feat)
        pred, _, _ = self._predict_open_set(feat, probs)
        self.prediciton_all.append(pred)

    def prediction_end(self):
        from utils.draw import drawPredictionMap

        drawPredictionMap(
            self.prediciton_all,
            f"{self.args.log_name} {self.args.target_dataset}",
            self.target_info,
            known_classes=self.args.target_known_classes,
            unknown_classes=self.args.target_unknown_classes,
            draw_background=False,
        )

    def forward(self, x, y=None):
        feat = self.encode(x)
        probs = self.binary_cls(feat)
        pred = probs.argmax(dim=1)
        return {"features": feat, "probs": probs, "prediction": pred}


def run_model(model: Model, data_loader: dict):
    trainer = Trainer(model, model.device)
    experiment_name = f"FSCA {model.args.source_dataset}-{model.args.target_dataset} threshold={model.threshold_mode} alignment={model.alignment_mode} gate={model.align_gate_mode} sampling={model.target_sampling_mode} inject_source_positive={model.inject_source_positive}"
    detailed_logger = DetailedLossLogger(
        log_dir=f"logs/{model.args.log_name}/FSCA",
        experiment_name=experiment_name,
        seed=model.args.seed,
        log_frequency=max(1, len(data_loader["source"]["train"]) // 5),
    )
    trainer.set_detailed_logger(detailed_logger)
    if model.save_test_scores:
        model._reset_test_score_buffer()
    if model.args.pre_train == "True":
        trainer.train(
            "pre_train", data_loader["source"]["train"], model.args.pre_train_epochs
        )
    trainer.train(
        "train",
        CombinedLoader(
            [data_loader["source"]["train"], data_loader["target"]["train"]]
        ),
        model.args.epochs,
    )
    trainer.test("test", data_loader["target"]["test"])
    if model.args.draw == "True":
        trainer.test("prediction", data_loader["target"]["all"])
    detailed_logger.close()


def get_model(args, source_info, target_info):
    return Model(
        args=args,
        source_info=source_info,
        target_info=target_info,
        device=getDevice(args.device),
        in_channels=(
            args.pca if hasattr(args, "pca") and args.pca > 0 else source_info.bands_num
        ),
        patch=args.patch,
        known_num_classes=len(args.source_known_classes),
        unknown_threshold=getattr(args, "unknown_threshold", 0.5),
        cls_loss_weight=getattr(args, "cls_loss_weight", 1.0),
        align_loss_weight=getattr(args, "align_loss_weight", 1.0),
        align_sample_num=getattr(args, "align_sample_num", 32),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="FSCA: full-scene selective class-wise alignment"
    )
    parser.add_argument(
        "--source_dataset",
        choices=["Houston13_7gt", "HyRank_source", "PaviaU_7gt"],
        default="Houston13_7gt",
    )
    parser.add_argument(
        "--target_dataset",
        choices=["Houston18_OS", "HyRank_target", "PaviaC_OS"],
        default="Houston18_OS",
    )
    parser.add_argument("--log_name", default="FSCA")
    parser.add_argument(
        "--device", type=int, default=0, help="CUDA device index; -1 for CPU"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train_num", type=int, default=180)
    parser.add_argument("--few_train_num", type=int, default=150)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patch", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--pre_train", choices=["True", "False"], default="True")
    parser.add_argument("--pre_train_epochs", type=int, default=20)
    parser.add_argument("--draw", choices=["True", "False"], default="False")
    parser.add_argument(
        "--save_test_scores", choices=["True", "False"], default="False"
    )
    parser.add_argument(
        "--target_train_mode", choices=["full", "foreground"], default="full"
    )
    parser.add_argument(
        "--threshold_mode",
        choices=["adaptive_quantile", "fixed"],
        default="adaptive_quantile",
    )
    parser.add_argument("--unknown_threshold", type=float, default=0.5)
    parser.add_argument("--threshold_quantile", type=float, default=0.6)
    parser.add_argument("--threshold_momentum", type=float, default=0.9)
    parser.add_argument("--threshold_min", type=float, default=0.05)
    parser.add_argument("--threshold_max", type=float, default=0.95)
    parser.add_argument("--align_sample_num", type=int, default=32)
    parser.add_argument("--cls_loss_weight", type=float, default=1.0)
    parser.add_argument("--align_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--align_gate_mode",
        choices=["decision_threshold", "none"],
        default="decision_threshold",
    )
    parser.add_argument(
        "--alignment_mode", choices=["classwise", "global"], default="classwise"
    )
    parser.set_defaults(target_sampling_mode="random", inject_source_positive="False")
    args = parser.parse_args(argv)
    pairs = {
        "Houston13_7gt": "Houston18_OS",
        "HyRank_source": "HyRank_target",
        "PaviaU_7gt": "PaviaC_OS",
    }
    if pairs[args.source_dataset] != args.target_dataset:
        parser.error("Source and target must form one of the three supported tasks.")
    if args.seed < 1:
        parser.error(
            "--seed must be positive; use scripts/run_experiments.py for seeds 1-10."
        )
    if not 0 <= args.threshold_min <= args.threshold_max <= 1:
        parser.error("Threshold bounds must satisfy 0 <= min <= max <= 1.")
    if not 0 <= args.threshold_quantile <= 1 or not 0 <= args.threshold_momentum < 1:
        parser.error("Use quantile in [0,1] and momentum in [0,1).")
    if args.align_sample_num < 1 or args.patch < 1 or args.patch % 2 != 1:
        parser.error(
            "The sampling cap must be positive and the patch size must be positive and odd."
        )
    mergeArgs(args, args.target_dataset)
    return args

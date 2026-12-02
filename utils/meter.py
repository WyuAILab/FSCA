import torch
import json
from utils.file import saveJSONFile
from utils.typing import MatrixSequence
from utils.pyExt import dictTensorItem


def computeOpensetDomainResult(
    prediction: MatrixSequence, label: MatrixSequence, known_num_classes: int
):
    import torch
    from torchmetrics import Accuracy
    from torchmetrics.classification import MulticlassAccuracy

    if not isinstance(prediction, torch.Tensor):
        prediction = torch.tensor(prediction)
    if not isinstance(label, torch.Tensor):
        label = torch.tensor(label)

    device = label.device

    oa_meter = Accuracy(task="multiclass", num_classes=known_num_classes + 1).to(device)
    aa_meter = MulticlassAccuracy(known_num_classes + 1, average=None).to(device)
    known_meter = Accuracy(task="multiclass", num_classes=known_num_classes + 1).to(
        device
    )
    unknown_meter = Accuracy(task="binary").to(device)

    known_mask = label < known_num_classes
    unknown_mask = label >= known_num_classes

    oa = oa_meter(prediction, label)
    aa = aa_meter(prediction, label)
    classes_acc = aa_meter(prediction, label)
    oa_known = known_meter(prediction[known_mask], label[known_mask])
    aa_known = classes_acc[:-1].mean()

    if unknown_mask.sum() > 0:
        unknown_labels_binary = torch.ones(
            unknown_mask.sum(), dtype=torch.long, device=device
        )
        unknown_predictions_binary = (
            prediction[unknown_mask] >= known_num_classes
        ).long()
        unknown = unknown_meter(unknown_predictions_binary, unknown_labels_binary)
    else:
        unknown = torch.tensor(0.0, device=device)

    hos = (
        (2 * aa_known * unknown) / (aa_known + unknown)
        if (aa_known + unknown) > 0
        else torch.tensor(0.0, device=device)
    )

    # HOS_weight
    n_in = known_mask.sum().item()
    n_out = unknown_mask.sum().item()

    # Special circumstances
    if n_in == 0:
        hos_weight = unknown
    elif n_out == 0:
        hos_weight = aa_known
    else:
        # Formula (18)
        hos_weight = (n_in + n_out) / ((n_in / aa_known) + (n_out / unknown))

    return dictTensorItem(
        {
            "oa": oa,
            "aa": aa.mean(),
            "classes_acc": classes_acc,
            "oa_known": oa_known,
            "aa_known": aa_known,
            "unknown": unknown,
            "hos": hos,
            "hos_weight": hos_weight,
        }
    )


class PredictionTargetGather:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prediction_list = []
        self.target_list = []

    def update(self, prediction, target):
        assert (
            prediction.shape == target.shape
        ), "Error: The prediction and target shapes are different."

        self.prediction_list.append(prediction)
        self.target_list.append(target)

    def get(self):
        return torch.cat(self.prediction_list), torch.cat(self.target_list)


class OpensetDomainMetric:
    def __init__(self, known_num_classes, args):

        self.known_num_classes = known_num_classes
        self.save_path = f"logs/{args.log_name}/{args.log_name} {args.source_dataset}-{args.target_dataset} seed={args.seed}.json"

        self.reset()

    def reset(self):
        self.gather = PredictionTargetGather()
        self.save_dict = None

    def update(self, prediction, target):
        self.gather.update(prediction, target)

    def compute(self):
        self.save_dict = computeOpensetDomainResult(
            *self.gather.get(), self.known_num_classes
        )
        return self.save_dict

    def save(self, a=False):
        saveJSONFile(self.save_path, self.save_dict, a=a)

    def print(self):
        print(json.dumps(self.save_dict, indent=4))

    def finish(self, a=False):
        self.compute()
        self.print()
        self.save(a=a)
        self.reset()

import os
import numpy as np
import torch
from typing import List
from utils.file import saveImage
from utils.typing import Matrix
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def getColors():
    return np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
            [255, 0, 255],
            [176, 48, 96],
            [46, 139, 87],
            [160, 32, 240],
            [255, 127, 80],
            [127, 255, 212],
            [218, 112, 214],
            [160, 82, 45],
            [127, 255, 0],
            [216, 191, 216],
            [128, 0, 0],
            [0, 128, 0],
            [0, 0, 128],
        ]
    )


def getClassificationMap(label: Matrix, unknown=[], unknown_color=[255, 255, 255]):
    colors = getColors()
    image = np.zeros((*label.shape, 3), dtype="uint8")
    for cls in range(1, label.max() + 1):
        image[np.where(label == cls)] = colors[cls - 1]

    for cls in unknown:
        image[np.where(label == cls)] = unknown_color

    return image


def clearBackground(info, image, known_classes=None, unknown_classes=None):
    from utils.splitData import transformGT

    gt = transformGT(None, info, known_classes, unknown_classes)
    image[np.where(gt == 0)] = [0, 0, 0]

    return image


def parsePredictionLabel(label: List[torch.Tensor], H):
    label = torch.cat(label).cpu() + 1
    return label.reshape(H, -1)


def drawPredictionMap(
    label: List[torch.Tensor],
    name,
    info,
    known_classes=[],
    unknown_classes=[],
    draw_background=True,
):
    label = parsePredictionLabel(label, info.image_width)
    image = getClassificationMap(label, unknown=[len(known_classes) + 1])
    if draw_background is False:
        image = clearBackground(info, image, known_classes, unknown_classes)
    saveImage(image, name, "map")


def drawGTMap(
    dataset: str,
    path="map",
    known_classes=[],
    unknown_classes=[],
    unknown_color=[255, 255, 255],
):
    from utils.utils import getDatasetInfo
    from utils.splitData import transformGT

    info = getDatasetInfo(dataset)
    gt = transformGT(None, info, known_classes, unknown_classes)
    image = getClassificationMap(
        gt, unknown=[len(known_classes) + 1], unknown_color=unknown_color
    )
    saveImage(image, dataset, path)


# http://www.spectralpython.net/
def drawDatasetImage(dataset: str, rgb=[60, 30, 10], path="map"):
    import spectral
    from utils.utils import getDatasetInfo, getDataByInfo

    info = getDatasetInfo(dataset)
    data = getDataByInfo(info)

    if not os.path.exists(path):
        os.makedirs(path)

    filename = f"{dataset} rgb"
    spectral.save_rgb(f"{os.path.join(path, filename)}.jpg", data, rgb)


def drawColorBanner(height=30, width=50, border=2, path="map"):
    colors = getColors()
    image = np.zeros((height + 2 * border, width + 2 * border, 3), dtype="uint8")

    saveImage(image, "class=background color=[0, 0, 0]", path)

    for cls, color in enumerate(colors):
        image[border:-border, border:-border] = color
        saveImage(image, f"class={cls} color={color}", path)

    image[border:-border, border:-border] = [255, 255, 255]
    saveImage(image, "class=unknown color=[255, 255, 255]", path)


def drawTSNE(
    features,
    labels,
    name,
    path="tsne",
    perplexity=30,
    max_iter=1000,
    random_state=42,
    max_samples=10000,
):
    if torch.is_tensor(features):
        features = features.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()

    n_samples = features.shape[0]
    if n_samples > max_samples:
        print(
            f"Sample size {n_samples} over maximum limit {max_samples}, taking random sample..."
        )
        np.random.seed(random_state)
        indices = np.random.choice(n_samples, max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        print(f"After sampling, feature dimension: {features.shape}")

    if not os.path.exists(path):
        os.makedirs(path)

    print(f"Executing t-SNE dimension reduction, feature dimension: {features.shape}")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=max_iter,
        random_state=random_state,
    )
    features_2d = tsne.fit_transform(features)
    colors = getColors()
    unique_labels = np.unique(labels)
    plt.figure(figsize=(10, 8))

    for i, label in enumerate(unique_labels):
        mask = labels == label

        if label == len(unique_labels) - 1:
            color = [0.5, 0.5, 0.5]
            plt.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=[color],
                label=f"Unk",
                alpha=0.7,
                s=20,
            )
        else:
            color = colors[i % len(colors)] / 255.0
            label = label + 1
            plt.scatter(
                features_2d[mask, 0],
                features_2d[mask, 1],
                c=[color],
                label=f"Class {label}",
                alpha=0.7,
                s=20,
            )

    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(path, f"{name}_tsne.png")
    plt.savefig(save_path, dpi=400, bbox_inches="tight")
    plt.close()

    print(f"t-SNE plot saved to: {save_path}")


# Figure-only export; called after training and quantitative evaluation.
_original_drawPredictionMap = drawPredictionMap


def drawPredictionMap(
    label, name, info, known_classes=[], unknown_classes=[], draw_background=True
):
    from pathlib import Path
    from utils.splitData import transformGT
    import json

    flat = (
        label.detach().cpu()
        if torch.is_tensor(label)
        else torch.cat(label).detach().cpu()
    )
    pred = (flat.numpy().astype(np.int16) + 1).reshape(info.image_width, -1)
    gt = np.asarray(transformGT(None, info, known_classes, unknown_classes))
    assert pred.shape == gt.shape, (pred.shape, gt.shape)
    Path("map").mkdir(exist_ok=True)
    np.savez_compressed(
        Path("map") / (name + ".npz"),
        prediction=pred,
        ground_truth=gt,
        known_classes=np.array(known_classes),
        unknown_classes=np.array(unknown_classes),
    )
    image = getClassificationMap(pred, unknown=[len(known_classes) + 1])
    image[gt == 0] = 0
    saveImage(image, name, "map")

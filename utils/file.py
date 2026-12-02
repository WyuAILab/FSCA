import json
import os
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from scipy.io import loadmat
except ImportError:
    loadmat = None


def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)


def saveFile(path, content):
    file_path, file_name = os.path.split(path)
    check_path(file_path)

    with open(path, "w") as f:
        f.write(content)


def saveJSONFile(path, save_dict, a=False):
    if a:
        with open(path, "r") as f:
            ever = json.loads(f.read())
            save_dict = {**ever, **save_dict}

    saveFile(path, json.dumps(save_dict, indent=4))


def saveFig(filename, path="map", dpi=300):
    if plt is None:
        raise ImportError("matplotlib is required to save figures")

    check_path(path)

    plt.savefig(f"{os.path.join(path, filename)}.png", dpi=dpi)


def saveImage(image, name, path="map"):
    if plt is None:
        raise ImportError("matplotlib is required to save images")

    check_path(path)

    plt.imsave(f"{os.path.join(path, name)}.png", image)


def readMat(path, key):
    if loadmat is None:
        raise ImportError("scipy is required to read regular MATLAB .mat files")

    return loadmat(path)[key]


read_strategy = {None: readMat, "npy": lambda path, key: np.load(path)}

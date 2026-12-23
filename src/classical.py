"""Đường cơ sở cổ điển: histogram màu HSV + HOG, phân loại bằng SVM kernel RBF."""
import json
import time

import numpy as np
from skimage.color import rgb2hsv
from skimage.feature import hog
from skimage.transform import resize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import ROOT, load_split


def color_feat(img):
    """Histogram HSV 8x4x4 trên lưới 2x2 ô, chuẩn hoá căn bậc hai (Hellinger)."""
    hsv, h = rgb2hsv(img), img.shape[0] // 2
    out = []
    for i in range(2):
        for j in range(2):
            cell = hsv[i * h:(i + 1) * h, j * h:(j + 1) * h].reshape(-1, 3)
            H, _ = np.histogramdd(cell, bins=(8, 4, 4), range=((0, 1),) * 3)
            out.append(np.sqrt(H.ravel() / H.sum()))
    return np.concatenate(out)


def extract(split):
    X, y = load_split(split)
    C, G = [], []
    for x in X.numpy():
        img = resize(x.transpose(1, 2, 0), (128, 128), anti_aliasing=True)
        C.append(color_feat(img))
        G.append(hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), channel_axis=-1))
    return np.array(C), np.array(G), y.numpy()


if __name__ == "__main__":
    t0 = time.time()
    D = {s: extract(s) for s in ("train", "valid", "test")}
    res = {}
    for name, sel in {"hsv": lambda d: d[0], "hog": lambda d: d[1],
                      "hsv+hog": lambda d: np.hstack(d[:2])}.items():
        val = {}
        for C in (1, 10, 100):
            m = make_pipeline(StandardScaler(), SVC(C=C)).fit(sel(D["train"]), D["train"][2])
            val[C] = m.score(sel(D["valid"]), D["valid"][2])
        C = max(val, key=val.get)
        m = make_pipeline(StandardScaler(), SVC(C=C)).fit(sel(D["train"]), D["train"][2])
        pred = m.predict(sel(D["test"]))
        y = D["test"][2]
        res[name] = {"C": C, "val_top1": val[C], "test_top1": float((pred == y).mean()),
                     "test_mean_class_acc": float(np.mean([(pred[y == c] == c).mean() for c in range(102)]))}
        print(name, res[name], flush=True)
    res["sec"] = time.time() - t0
    json.dump(res, open(ROOT / "results" / "classical.json", "w"), indent=1)

"""Backbone đóng băng: lưu đặc trưng một lần, rồi huấn luyện bộ phân loại tuyến tính / nearest-class-mean.
Kèm thí nghiệm số ảnh mỗi lớp (1, 2, 3, 5, 10 shot)."""
import json
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from data import ROOT, batches, eval_tf, load_split
from models import build

CS = [1, 10, 100, 1000]


@torch.no_grad()
def features(arch, split):
    f = ROOT / "data" / "cache" / f"{arch}_{split}_feat.npy"
    X, y = load_split(split)
    if not f.exists():
        m = build(arch).eval()
        m.reset_classifier(0)
        with torch.autocast("cpu", torch.bfloat16, enabled=arch.startswith("resnet")):
            F = torch.cat([m(xb).float() for xb, _ in batches(X, y, eval_tf(224), 64)])
        np.save(f, F.numpy())
    return normalize(np.load(f)), y.numpy()


def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=1000).fit(X, y)


def ncm(Xtr, ytr, X):
    mu = normalize(np.stack([Xtr[ytr == c].mean(0) for c in range(102)]))
    return (X @ mu.T).argmax(1)


def main(arch):
    t0 = time.time()
    Xtr, ytr = features(arch, "train")
    Xva, yva = features(arch, "valid")
    Xte, yte = features(arch, "test")
    out = {"feature_sec": time.time() - t0}
    val = {C: fit(Xtr, ytr, C).score(Xva, yva) for C in CS}
    C = max(val, key=val.get)
    clf = fit(Xtr, ytr, C)
    P = clf.decision_function(Xte)
    pred = P.argmax(1)
    out["linear"] = {"val_by_C": val, "C": C, "val_top1": val[C], "test_top1": float((pred == yte).mean()),
                     "test_top5": float((np.argsort(-P, 1)[:, :5] == yte[:, None]).any(1).mean()),
                     "test_mean_class_acc": float(np.mean([(pred[yte == c] == c).mean() for c in range(102)]))}
    np.save(ROOT / "results" / f"probe_{arch}_logits.npy", P.astype("float16"))
    np.savez(ROOT / "checkpoints" / f"probe_{arch}.npz", W=clf.coef_, b=clf.intercept_)
    out["ncm"] = {"val_top1": float((ncm(Xtr, ytr, Xva) == yva).mean()),
                  "test_top1": float((ncm(Xtr, ytr, Xte) == yte).mean())}
    print(arch, out, flush=True)
    out["shots"] = []
    for k in (1, 2, 3, 5, 10):
        for seed in range(5 if k < 10 else 1):
            rng = np.random.default_rng(seed)
            idx = np.concatenate([rng.choice(np.where(ytr == c)[0], k, replace=False) for c in range(102)])
            row = {"k": k, "seed": seed,
                   "linear": float(fit(Xtr[idx], ytr[idx], C).score(Xte, yte)),
                   "ncm": float((ncm(Xtr[idx], ytr[idx], Xte) == yte).mean())}
            out["shots"].append(row)
            print(row, flush=True)
    json.dump(out, open(ROOT / "results" / f"probe_{arch}.json", "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    main(sys.argv[1])

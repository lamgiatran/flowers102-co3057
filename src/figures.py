"""Vẽ toàn bộ hình và xuất bảng từ các file trong results/ (không có số nào gõ tay)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import ROOT, class_names, load_split
from gradcam import gradcam

R, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
NAMES = class_names()


def J(n):
    return json.load(open(R / f"{n}.json"))


def ms(prefix, key="top1"):
    v = [100 * J(f"{prefix}_s{s}")["test"][key] for s in range(3)]
    return np.mean(v), np.std(v, ddof=1)


def fig_samples():
    X, y = load_split("train")
    fig, ax = plt.subplots(2, 6, figsize=(9, 3.5))
    for a, c in zip(ax.flat, np.linspace(0, 101, 12).astype(int)):
        a.imshow(X[(y == c).nonzero()[0, 0]].permute(1, 2, 0))
        a.set_title(NAMES[c], fontsize=8, loc="center")
        a.axis("off")
    fig.savefig(FIG / "samples.png")


def fig_main():
    p, m, c = J("probe_resnet34"), J("probe_mobilenetv3_large_100"), J("classical")
    rows = [("HSV + HOG + SVM", 100 * c["hsv+hog"]["test_top1"], 0),
            ("ResNet-34 from scratch", 100 * J("scratch_s0")["test"]["top1"], 0),
            ("MobileNetV3, linear probe", 100 * m["linear"]["test_top1"], 0),
            ("MobileNetV3, fine-tune", 100 * J("mnv3_ft_s0")["test"]["top1"], 0),
            ("ResNet-34, linear probe", 100 * p["linear"]["test_top1"], 0),
            ("ResNet-34, fine-tune, no augmentation", 100 * J("ft_noaug_s0")["test"]["top1"], 0),
            ("ResNet-34, fine-tune (3 seeds)", *ms("ft_aug")),
            ("ResNet-34, LP-FT (3 seeds)", *ms("lpft"))]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    n = [r[0] for r in rows][::-1]
    v = [r[1] for r in rows][::-1]
    e = [r[2] for r in rows][::-1]
    ax.barh(n, v, height=0.6, color=BLUE)
    ax.errorbar(v[:2], [0, 1], xerr=e[:2], fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, (a, b) in enumerate(zip(v, e)):
        ax.text(a + b + 1, i, (f"{a:.1f}" + (f" ± {b:.1f}" if b else "")), va="center")
    ax.set(xlim=(0, 105), xlabel="Top-1 on the test set (%)")
    ax.tick_params(length=0)
    fig.savefig(FIG / "main.png")


def fig_curves():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    S = [("scratch_s0", "From scratch", YELLOW), ("ft_noaug_s0", "Fine-tune, no augmentation", AQUA),
         ("ft_aug_s0", "Fine-tune", BLUE), ("lpft_s0", "LP-FT", ORANGE)]
    for n, l, c in S:
        h = J(n)["history"]
        ep = [x["epoch"] for x in h]
        ax[0].plot(ep, [x["train_loss"] for x in h], color=c, lw=2, label=l)
        ax[1].plot(ep, [100 * x["val_acc"] for x in h], color=c, lw=2, label=l)
    ax[0].set(title="Training loss", xlabel="Epoch")
    ax[1].set(title="Top-1 validation (%)", xlabel="Epoch", ylim=(0, 100))
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.7)
    ax[0].legend(frameon=False)
    fig.savefig(FIG / "curves.png")


def fig_shots():
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    S = J("probe_resnet34")["shots"]
    ks = [1, 2, 3, 5, 10]
    for key, l, c in (("linear", "Linear probe", BLUE), ("ncm", "Nearest class mean", ORANGE)):
        v = [[100 * r[key] for r in S if r["k"] == k] for k in ks]
        mu = [np.mean(x) for x in v]
        ax.errorbar(ks, mu, yerr=[np.std(x, ddof=1) if len(x) > 1 else 0 for x in v], color=c, lw=2, marker="o",
                    ms=6, capsize=3, label=l)
        for k, a in zip(ks, mu):
            ax.annotate(f"{a:.1f}", (k, a), textcoords="offset points",
                        xytext=(0, 8 if key == "linear" else -15), ha="center", color=INK, fontsize=8)
    ax.set(xlabel="Training images per class", ylabel="Top-1 test (%)", xticks=ks, ylim=(20, 100))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "shots.png")


def errors():
    """Phân tích lỗi của mô hình LP-FT seed 0; ghi results/errors.json và hình các cặp nhầm nhiều nhất."""
    L = np.load(R / "lpft_s0_logits.npy").astype("float32")
    X, y = load_split("test")
    y = y.numpy()
    pred = L.argmax(1)
    acc = np.array([(pred[y == c] == c).mean() for c in range(102)])
    M = np.zeros((102, 102), int)
    np.add.at(M, (y, pred), 1)
    off = M.copy()
    np.fill_diagonal(off, 0)
    top = [(int(i), int(j), int(off[i, j]), int(M[i].sum())) for i, j in
           zip(*np.unravel_index(np.argsort(-off, axis=None)[:10], off.shape))]
    conf = np.exp(L - L.max(1, keepdims=True))
    conf = (conf / conf.sum(1, keepdims=True)).max(1)
    json.dump({"model": "lpft_s0", "n_wrong": int((pred != y).sum()), "n_test": len(y),
               "classes_perfect": int((acc == 1).sum()),
               "worst": [(NAMES[c], float(acc[c]), int((y == c).sum())) for c in np.argsort(acc)[:8]],
               "pairs": [(NAMES[i], NAMES[j], n, t) for i, j, n, t in top],
               "wrong_top5": int(((np.argsort(-L, 1)[:, :5] == y[:, None]).any(1) & (pred != y)).sum()),
               "conf_right": float(conf[pred == y].mean()), "conf_wrong": float(conf[pred != y].mean())},
              open(R / "errors.json", "w"), indent=1, ensure_ascii=False)
    Xtr, ytr = load_split("train")
    fig, ax = plt.subplots(3, 4, figsize=(8, 6.3))
    first = {}
    for i, j, n, t in ((int(a), int(b), int(off[a, b]), int(M[a].sum())) for a, b in
                       zip(*np.unravel_index(np.argsort(-off, axis=None)[:60], off.shape))):
        first.setdefault(i, (i, j, n, t))  # mỗi loài đúng chỉ lấy cặp nhầm nhiều nhất
    for col, (i, j, n, t) in enumerate(list(first.values())[:4]):
        ims = [X[np.where((y == i) & (pred == j))[0][0]], Xtr[(ytr == i).nonzero()[0, 0]], Xtr[(ytr == j).nonzero()[0, 0]]]
        ts = [f"Wrong test image\n({n} of {t} images)", f"True class (train):\n{NAMES[i]}", f"Predicted class (train):\n{NAMES[j]}"]
        for r in range(3):
            ax[r, col].imshow(ims[r].permute(1, 2, 0))
            ax[r, col].set_title(ts[r], fontsize=8, loc="center")
            ax[r, col].axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "confusions.png")
    return X, y, pred


def fig_cam(X, y, pred):
    from robustness import load_model
    rng = np.random.default_rng(1)  # chọn ngẫu nhiên có seed cố định: 4 ảnh đúng, 4 ảnh sai
    idx = np.r_[rng.choice(np.where(pred == y)[0], 4, replace=False), rng.choice(np.where(pred != y)[0], 4, replace=False)]
    models = [("From scratch", load_model("scratch_s0")), ("LP-FT", load_model("lpft_s0"))]
    fig, ax = plt.subplots(3, 8, figsize=(14, 6.4))
    for c, i in enumerate(idx):
        crop = X[i][:, 16:240, 16:240].permute(1, 2, 0)
        ax[0, c].imshow(crop)
        ax[0, c].set_title(f"True:\n{NAMES[y[i]]}", fontsize=8, loc="center")
        for r, (n, m) in enumerate(models, 1):
            cam, k, p = gradcam(m, X[i])
            ax[r, c].imshow(crop)
            ax[r, c].imshow(cam, cmap="inferno", alpha=0.5)
            ax[r, c].set_title(f"{n}: {'correct' if k == y[i] else 'wrong'}\n{NAMES[k]} ({p:.0%})", fontsize=8, loc="center")
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG / "gradcam.png")


if __name__ == "__main__":
    torch.set_num_threads(4)
    FIG.mkdir(exist_ok=True)
    fig_samples(); fig_main(); fig_curves(); fig_shots()
    fig_cam(*errors())

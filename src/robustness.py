"""Độ bền: chấm lại các mô hình trên 1.020 ảnh test (10 ảnh/lớp, cố định) khi ảnh bị biến đổi."""
import json

import numpy as np
import torch
from torchvision.transforms.v2 import functional as TF

from data import ROOT, batches, eval_tf, load_split
from models import build
from train import init_from_probe, predict


def subset():
    """1.020 ảnh test, 10 ảnh mỗi loài, chọn ngẫu nhiên với seed cố định."""
    X, y = load_split("test")
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.where(y.numpy() == c)[0], 10, replace=False) for c in range(102)])
    return X[idx], y[idx]


def noise(X):
    g = torch.Generator().manual_seed(0)
    return (X.float() + 38 * torch.randn(X.shape, generator=g)).clamp(0, 255).byte()


CORR = {
    "Gốc": lambda X: X,
    "Ảnh xám": lambda X: TF.rgb_to_grayscale(X, 3),
    "Làm mờ": lambda X: TF.gaussian_blur(X, [13, 13], [3.0, 3.0]),
    "Nhiễu Gauss": noise,
    "Tối 50%": lambda X: TF.adjust_brightness(X, 0.5),
    "Xoay 45°": lambda X: TF.rotate(X, 45, interpolation=TF.InterpolationMode.BILINEAR),
}


def load_model(name):
    if name == "probe":
        m = build("resnet34")
        init_from_probe(m, "resnet34")
        return m
    m = build("resnet34", pretrained=False)
    m.load_state_dict(torch.load(ROOT / "checkpoints" / f"{name}.pt", weights_only=True))
    return m


if __name__ == "__main__":
    torch.set_num_threads(4)
    X, y = subset()
    res = {}
    for name in ("scratch_s0", "probe", "ft_aug_s0", "ft_noaug_s0", "lpft_s0", "ft_robust_s0"):
        m = load_model(name)
        res[name] = {c: float((predict(m, f(X), 224).argmax(1) == y).float().mean()) for c, f in CORR.items()}
        print(name, res[name], flush=True)
    json.dump(res, open(ROOT / "results" / "robustness.json", "w"), indent=1, ensure_ascii=False)

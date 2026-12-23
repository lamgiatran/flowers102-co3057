"""Xử lý ảnh cổ điển trước khi nhận dạng: khử nhiễu và cân bằng sáng có cứu được độ chính xác không?"""
import json

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, median_filter
from skimage.color import hsv2rgb, rgb2hsv
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_tv_chambolle
from torchvision.transforms.v2 import functional as TF

from data import ROOT, load_split
from robustness import load_model, noise, subset
from train import predict


def each(fn):
    """Áp dụng fn (ảnh HxWx3 uint8 -> HxWx3 uint8) cho từng ảnh trong batch."""
    return lambda X: torch.from_numpy(np.stack([fn(x) for x in X.permute(0, 2, 3, 1).numpy()])).permute(0, 3, 1, 2)


def u8(x):
    return (x * 255).round().clip(0, 255).astype(np.uint8)


def clahe(x):
    hsv = rgb2hsv(x)
    hsv[..., 2] = equalize_adapthist(hsv[..., 2], clip_limit=0.01)
    return u8(hsv2rgb(hsv))


def stretch(x):
    lo, hi = np.percentile(x, (1, 99))
    return u8(((x - lo) / max(hi - lo, 1)).clip(0, 1))


PAIRS = {
    "Nhiễu Gauss (σ = 38)": (noise, {
        "Không xử lý": lambda X: X,
        "Lọc trung vị 5×5": each(lambda x: median_filter(x, (5, 5, 1))),
        "Lọc Gauss σ = 1,5": each(lambda x: gaussian_filter(x, (1.5, 1.5, 0))),
        "Total variation": each(lambda x: u8(denoise_tv_chambolle(x / 255.0, weight=0.15, channel_axis=-1)))}),
    "Ảnh tối (còn 15% độ sáng)": (lambda X: TF.adjust_brightness(X, 0.15), {
        "Không xử lý": lambda X: X,
        "Giãn tương phản 1–99%": each(stretch),
        "CLAHE trên kênh V": each(clahe)}),
}

if __name__ == "__main__":
    torch.set_num_threads(4)
    X, y = subset()
    models = {n: load_model(n) for n in ("ft_aug_s0", "lpft_s0")}
    res = {}
    for cname, (corrupt, fixes) in PAIRS.items():
        Xc = corrupt(X)
        for fname, fix in fixes.items():
            Xf = fix(Xc)
            res.setdefault(cname, {})[fname] = {
                n: float((predict(m, Xf, 224).argmax(1) == y).float().mean()) for n, m in models.items()}
            print(cname, fname, res[cname][fname], flush=True)
    json.dump(res, open(ROOT / "results" / "restore.json", "w"), indent=1, ensure_ascii=False)

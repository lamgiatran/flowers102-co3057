"""Đọc Oxford Flowers-102 và tạo cache ảnh uint8 256x256 để huấn luyện nhanh trên CPU."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "oxford-102-flowers"
CACHE = ROOT / "data" / "cache"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NUM_CLASSES = 102


def read_split(split):
    """Trả về (danh sách đường dẫn, nhãn 0..101) theo đúng cách chia chính thức."""
    rows = [l.split() for l in open(DATA / f"{split}.txt")]
    return [r[0] for r in rows], np.array([int(r[1]) for r in rows])


def class_names():
    names = json.load(open(ROOT / "data" / "cat_to_name.json"))
    return [names[str(i + 1)] for i in range(NUM_CLASSES)]  # file tên dùng nhãn 1..102


def load_split(split):
    """Mảng uint8 N x 3 x 256 x 256 (cạnh ngắn về 256 rồi cắt giữa) và nhãn."""
    paths, y = read_split(split)
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{split}.npy"
    if not f.exists():
        tf = v2.Compose([v2.Resize(256, antialias=True), v2.CenterCrop(256)])
        X = np.stack([np.asarray(tf(Image.open(DATA / p).convert("RGB"))) for p in paths])
        np.save(f, X.transpose(0, 3, 1, 2))
    return torch.from_numpy(np.load(f)), torch.from_numpy(y)


def random_noise(x):
    """Nhiễu Gauss với độ mạnh ngẫu nhiên, sigma từ 0 đến 50 trên thang 0-255."""
    sigma = 50 * torch.rand(1)
    return (x.float() + sigma * torch.randn(x.shape)).clamp(0, 255).byte()


def train_tf(size, augment=True, robust=False):
    if augment:
        geo = [v2.RandomResizedCrop(size, scale=(0.5, 1.0), antialias=True),
               v2.RandomHorizontalFlip(),
               v2.ColorJitter(0.2, 0.2, 0.2)]
        if robust:
            geo += [v2.RandomApply([v2.GaussianBlur(13, sigma=(0.1, 3.0))], p=0.3),
                    v2.RandomApply([v2.Lambda(random_noise)], p=0.3)]
        return v2.Compose(geo + [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
    return eval_tf(size)


def eval_tf(size):
    return v2.Compose([v2.Resize(round(size * 256 / 224), antialias=True), v2.CenterCrop(size),
                       v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


def batches(X, y, tf, bs, shuffle=False, per_sample=False, gen=None):
    idx = torch.randperm(len(X), generator=gen) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        xb = torch.stack([tf(x) for x in X[j]]) if per_sample else tf(X[j])
        yield xb.contiguous(memory_format=torch.channels_last), y[j]

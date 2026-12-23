"""Đổi file trọng số timm định dạng cũ sang định dạng mới, sau khi kiểm tra SHA-256 khớp phần đuôi tên file."""
import hashlib

import torch

from data import ROOT
from models import FILES

for name in FILES.values():
    f = ROOT / "weights" / name
    if f.with_suffix(".ok").exists():
        continue
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest.startswith(f.stem.split("-")[-1]), f"Sai mã băm: {name}"
    torch.save(torch.load(f, weights_only=False), f)
    f.with_suffix(".ok").touch()
    print("OK", name)

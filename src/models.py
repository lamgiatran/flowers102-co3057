"""Khởi tạo backbone bằng timm, có hoặc không có trọng số ImageNet."""
import timm
import torch

from data import NUM_CLASSES, ROOT

# File trọng số tương ứng trong github.com/huggingface/pytorch-image-models/releases (v0.1-weights)
FILES = {"resnet34": "resnet34-43635321.pth",
         "mobilenetv3_large_100": "mobilenetv3_large_100_ra-f55367f5.pth"}


def build(name, pretrained=True):
    model = timm.create_model(name, pretrained=False)
    if pretrained:
        model.load_state_dict(torch.load(ROOT / "weights" / FILES[name], weights_only=True))
    model.reset_classifier(NUM_CLASSES)
    return model.to(memory_format=torch.channels_last)


def head_params(model):
    ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if id(p) in ids]
    body = [p for p in model.parameters() if id(p) not in ids]
    return body, head

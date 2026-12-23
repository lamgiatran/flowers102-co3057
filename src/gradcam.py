"""Grad-CAM (Selvaraju và cộng sự, 2017) trên khối tích chập cuối của ResNet-34."""
import torch
import torch.nn.functional as F

from data import eval_tf


def gradcam(model, img, cls=None):
    """img: uint8 3x256x256. Trả về (heatmap 224x224 trong [0,1], lớp dùng để giải thích, xác suất)."""
    model.eval()
    store = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: store.update(a=o))
    out = model(eval_tf(224)(img[None]))
    h.remove()
    cls = int(out.argmax()) if cls is None else cls
    g, = torch.autograd.grad(out[0, cls], store["a"])
    cam = F.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, (224, 224), mode="bilinear")[0, 0].detach()
    return (cam / cam.max().clamp(min=1e-8)).numpy(), cls, out.softmax(1)[0, cls].item()

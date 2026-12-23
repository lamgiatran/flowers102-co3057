"""Huấn luyện end-to-end (từ đầu hoặc fine-tune). Chọn epoch tốt nhất theo validation, chấm test đúng 1 lần."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import ROOT, batches, eval_tf, load_split, train_tf
from models import build, head_params


@torch.no_grad()
def predict(model, X, size, bs=64, amp=True):
    model.eval()
    dummy = torch.zeros(len(X), dtype=torch.long)
    with torch.autocast("cpu", torch.bfloat16, enabled=amp):
        return torch.cat([model(xb).float() for xb, _ in batches(X, dummy, eval_tf(size), bs)])


@torch.no_grad()
def init_from_probe(model, arch):
    """Linear probe học trên đặc trưng chuẩn hoá L2, nên chia W cho độ dài trung bình của đặc trưng thô."""
    z = np.load(ROOT / "checkpoints" / f"probe_{arch}.npz")
    raw = np.load(ROOT / "data" / "cache" / f"{arch}_train_feat.npy")
    head = model.get_classifier()
    head.weight.copy_(torch.tensor(z["W"] / np.linalg.norm(raw, axis=1).mean()).float())
    head.bias.copy_(torch.tensor(z["b"]).float())


def metrics(logits, y):
    pred = logits.argmax(1)
    per_class = [(pred[y == c] == c).float().mean().item() for c in y.unique()]
    return {"top1": (pred == y).float().mean().item(),
            "top5": (logits.topk(5, 1).indices == y[:, None]).any(1).float().mean().item(),
            "mean_class_acc": float(np.mean(per_class)),
            "loss": F.cross_entropy(logits, y).item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--arch", default="resnet34")
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--lp-init", action="store_true", help="LP-FT: khởi tạo lớp phân loại từ linear probe")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--robust-aug", action="store_true", help="thêm nhiễu Gauss và làm mờ ngẫu nhiên vào augmentation")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3, help="lr của lớp phân loại")
    p.add_argument("--body-lr-scale", type=float, default=0.1, help="lr thân mạng = lr * hệ số này")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast (nhanh hơn ~3 lần trên CPU có AMX)")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)

    Xtr, ytr = load_split("train")
    Xva, yva = load_split("valid")
    model = build(a.arch, pretrained=not a.scratch)
    if a.lp_init:
        init_from_probe(model, a.arch)
    body, head = head_params(model)
    lrs = [a.lr * (1.0 if a.scratch else a.body_lr_scale), a.lr]
    opt = torch.optim.AdamW([{"params": body}, {"params": head}], lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * -(-len(Xtr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=steps, pct_start=0.2)
    tf = train_tf(a.size, augment=not a.no_aug, robust=a.robust_aug)

    hist, best, t0 = [], -1, time.time()
    ckpt = ROOT / "checkpoints" / f"{a.name}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = correct = 0
        for xb, yb in batches(Xtr, ytr, tf, a.bs, shuffle=True, per_sample=not a.no_aug):
            with torch.autocast("cpu", torch.bfloat16, enabled=a.amp):
                out = model(xb)
            out = out.float()
            loss = F.cross_entropy(out, yb, label_smoothing=a.smooth)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
        m = metrics(predict(model, Xva, a.size, amp=a.amp), yva)
        hist.append({"epoch": ep, "train_loss": tot / len(Xtr), "train_acc": correct / len(Xtr),
                     "val_loss": m["loss"], "val_acc": m["top1"], "sec": time.time() - t0})
        print(a.name, {k: round(v, 4) for k, v in hist[-1].items()}, flush=True)
        if m["top1"] > best:
            best, best_ep = m["top1"], ep
            torch.save(model.state_dict(), ckpt)
    train_sec = time.time() - t0

    model.load_state_dict(torch.load(ckpt, weights_only=True))
    Xte, yte = load_split("test")
    logits = predict(model, Xte, a.size, amp=a.amp)
    res = {"config": vars(a), "best_epoch": best_ep, "val_top1": best, "test": metrics(logits, yte),
           "train_sec": train_sec, "params_M": sum(q.numel() for q in model.parameters()) / 1e6,
           "history": hist}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / f"{a.name}.json", "w"), indent=1)
    np.save(ROOT / "results" / f"{a.name}_logits.npy", logits.numpy().astype("float16"))
    print("TEST", a.name, res["test"], flush=True)


if __name__ == "__main__":
    main()

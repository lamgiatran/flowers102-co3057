#!/usr/bin/env bash
# Download Flowers-102, class names and ImageNet weights (about 450 MB).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data weights
curl -fL https://s3.amazonaws.com/fast-ai-imageclas/oxford-102-flowers.tgz | tar xz -C data
curl -fL -o data/cat_to_name.json https://raw.githubusercontent.com/udacity/aipnd-project/master/cat_to_name.json
B=https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights
for f in resnet34-43635321.pth mobilenetv3_large_100_ra-f55367f5.pth; do curl -fL -o "weights/$f" "$B/$f"; done
cd src && python convert_weights.py

# Recognizing 102 Flower Species with Few Training Images

Project for Digital Image Processing and Computer Vision (CO3057), Class CC01, HK261.
Lecturer: Nguyễn Đức Dũng. Student: Trần Gia Lâm (2352670).

This project compares several ways to classify flowers on Oxford Flowers-102 with only 10 training images per class: hand-made features with SVM, a CNN trained from scratch, linear probe, fine-tuning and LP-FT. It also looks at mistakes, Grad-CAM, robustness to low-quality images, and image processing before recognition.

Full report: [`report/Report_CO3057.pdf`](report/Report_CO3057.pdf)

## Main results

| Model | Val top-1 | Test top-1 | Test top-5 | Test mean per class |
|------------------------|----------:|----------:|----------:|------------:|
| HSV + HOG + SVM | 41.2 | 34.9 | – | 37.6 |
| ResNet-34, from scratch | 48.0 | 44.5 | 69.6 | 47.7 |
| ResNet-34, linear probe | 83.1 | 80.3 | 94.0 | 82.3 |
| ResNet-34, fine-tune, no aug. | 82.4 | 80.3 | 93.2 | 82.7 |
| ResNet-34, fine-tune (3 seeds) | 90.0 ± 0.2 | 88.6 ± 0.5 | 96.9 ± 0.1 | 89.7 ± 0.3 |
| ResNet-34, LP-FT (3 seeds) | 90.7 ± 0.4 | 88.5 ± 0.2 | 96.9 ± 0.1 | 89.8 ± 0.1 |
| MobileNetV3, linear probe | 92.4 | 89.6 | 97.6 | 90.6 |
| MobileNetV3, fine-tune | 92.3 | 89.2 | 97.3 | 91.1 |

Values are in %. ± is the standard deviation over 3 seeds. Other rows were run once.

Fine-tuned ResNet-34 on noisy images: 6.7%. After adding noise and blur to the training images: 83.9%.

## How to run

You need Python 3.13, about 5 GB of free disk space and Bash (Git Bash or WSL on Windows). The code runs on CPU.

```bash
pip install -r requirements.txt
bash get_data.sh     # download the data and ImageNet weights (about 450 MB)
bash run_all.sh      # run everything again (about 2 hours on a 4-core CPU with AMX)
```

The `--amp` option uses bfloat16. If your CPU has no AMX or AVX512-BF16, remove it from `run_all.sh`.

## Files

| File | Content |
|---|---|
| `src/data.py` | Data loading, preprocessing, augmentation |
| `src/models.py` | ResNet-34 and MobileNetV3 |
| `src/classical.py` | HSV + HOG + SVM |
| `src/probe.py` | Linear probe, nearest class mean, number of images per class |
| `src/train.py` | From scratch, fine-tune, LP-FT, training with noise and blur |
| `src/robustness.py` | Tests on low-quality images |
| `src/restore.py` | Denoising and contrast correction before recognition |
| `src/gradcam.py`, `src/figures.py` | Grad-CAM and all figures |
| `results/` | Raw results of each run (JSON) |

## Sources

Data: M.-E. Nilsback and A. Zisserman, [Oxford Flowers-102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), downloaded from the fast.ai copy. ImageNet weights: [timm](https://github.com/huggingface/pytorch-image-models).

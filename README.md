# AI-Generated Image Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ridham5/ai-image-detector/blob/main/notebooks/colab_run_all.ipynb)

Term project for CPS843 Introduction to Computer Vision (Toronto Metropolitan University, Fall 2026).

The project compares three ways to tell real photos from AI-generated images:

- **FFT + SVM**: Fourier-spectrum features with an RBF SVM (baseline)
- **ResNet-50**: an ImageNet ResNet-50 fine-tuned end to end
- **CLIP probe**: a frozen CLIP ViT-B/32 encoder with a logistic-regression classifier

Each model is trained on CIFAKE and tested on clean images, on degraded images (JPEG, blur, resize, noise), and on images from generators it never saw (GenImage).

## Results

Trained on 20,000 CIFAKE images, tested on 4,000.

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| FFT + SVM | 83.4% | 0.834 | 0.914 |
| ResNet-50 | **96.6%** | **0.966** | **0.995** |
| CLIP probe | 90.2% | 0.902 | 0.966 |

Accuracy on degraded test images:

| Degradation | FFT + SVM | ResNet-50 | CLIP probe |
|---|---|---|---|
| None | 83.4% | **96.6%** | 90.2% |
| JPEG quality 50 | 71.4% | **94.0%** | 86.8% |
| Gaussian noise σ=8 | 63.6% | **92.6%** | 87.4% |
| Gaussian blur σ=1 | 47.1% | 58.8% | **82.8%** |
| Resize to ½ | 45.9% | 60.6% | **78.5%** |

Unseen generators (Tiny-GenImage, 500 real + 500 AI images each), accuracy / AUC:

| Test set | FFT + SVM | ResNet-50 | CLIP probe |
|---|---|---|---|
| Midjourney | 49.9% / 0.521 | 49.3% / 0.518 | 54.3% / 0.668 |
| BigGAN | 50.0% / 0.471 | 50.1% / 0.293 | 43.3% / 0.349 |

Summary:

- ResNet-50 is the most accurate on clean and compressed images but drops to about 60% under blur or resizing.
- CLIP holds up best under blur and resizing.
- None of the models generalize to new generators. Real GenImage photos (large ImageNet images) are mostly classified as AI-generated, which suggests the models learned what CIFAKE's 32×32 photos look like rather than general signs of AI generation.

![Accuracy under each degradation](results/fig_robustness.png)

![Grad-CAM heatmaps for ResNet-50](results/fig_gradcam.png)

## Running it

**Google Colab:** open the notebook with the badge above, set `Runtime → Change runtime type → T4 GPU`, and run the cells in order.

**Locally:**

```bash
pip install -r requirements.txt
python scripts/download_cifake.py
bash scripts/run_all.sh          # train and evaluate on CIFAKE
bash scripts/run_genimage.sh     # test on Midjourney and BigGAN
```

On a Mac, prefix both scripts with `DEVICE=cpu`. PyTorch's Apple GPU (MPS) backend gave invalid training losses for ResNet-50.

Individual steps:

```bash
python scripts/train.py --method resnet50 --train-dir data/cifake/train --max-per-class 10000
python scripts/evaluate.py --method resnet50 --test-dir data/cifake/test --test-name cifake --max-per-class 2000 --robustness
python scripts/make_tables.py --main-test cifake
python app.py
```

`--method` can be `fft_svm`, `resnet50` or `clip_probe`.


### Run the demo without retraining

Download the trained models (final run reported in the paper):

```bash
curl -L -o models.zip https://github.com/ridham5/ai-image-detector/releases/download/v1.0-models/models.zip
unzip models.zip        # creates models/ in the repo root
python app.py           # opens the demo in the browser
```

The CLIP backbone weights download automatically the first time the demo runs.


## Project layout

```
src/        models, data loading, metrics, perturbations, Grad-CAM
scripts/    training, evaluation, dataset download, tables and figures
notebooks/  Colab notebook that runs everything
results/    results.csv, tables and figures
app.py      Gradio demo
```

## Data

- **CIFAKE** (Bird & Lotfi, 2024): 60,000 real CIFAR-10 images and 60,000 Stable Diffusion v1.4 images, 32×32. Downloaded from Kaggle by `scripts/download_cifake.py`.
- **Tiny-GenImage** (from GenImage, Zhu et al., NeurIPS 2023): a smaller copy of GenImage on Hugging Face. Downloaded by `scripts/download_genimage_tiny.py`.

## Credits

PyTorch and torchvision, OpenCLIP, scikit-learn, Gradio. Methods follow He et al. (ResNet, 2016), Radford et al. (CLIP, 2021), Ojha et al. (UnivFD, 2023) and Selvaraju et al. (Grad-CAM, 2017).

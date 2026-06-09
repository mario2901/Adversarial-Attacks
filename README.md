# Adversarial Attack Visualizer

A full-stack web application for visualizing adversarial machine learning attacks on deep learning models. Built with Flask (Python) on the backend and vanilla JavaScript with Tailwind CSS on the frontend.

---

## Overview

This tool lets you explore how neural networks can be fooled by carefully crafted perturbations that are often invisible to the human eye. You can run multiple attack types, compare model behavior before and after attacks, visualize where the model "looks" using Grad-CAM, and test how well various defenses hold up — all through an interactive browser interface.

---

## Features

- **Three attack modes** available via separate tabs:
  - **Image Attacks** — global perturbation attacks across the full image (FGSM, PGD, Square, AutoAttack)
  - **Patch Attack** — draw a region on the image and optimize a localized adversarial patch
  - **Defense Testing** — run an attack and immediately apply a defense to see if it recovers the correct prediction
- **Two pretrained models**: EfficientNet-B0 and ViT-B/16, both loaded at startup and kept in memory
- **Grad-CAM visualization** — heatmaps showing which regions influenced the model's decision, before and after the attack
- **Metrics**: L2 norm, PSNR (dB), confidence drop, attack result (success / partial / failed)
- **Drag & drop image upload** with live preview
- **Dark-themed, responsive UI** built with Tailwind CSS

---

## Project Structure

```
adversarial-testing/
├── app.py                  # Flask backend — models, attacks, Grad-CAM, defense logic
├── templates/
│   └── index.html          # Frontend — all tabs, controls, results display
├── static/
│   ├── tailwind.css        # Compiled Tailwind CSS
│   └── style.css           # Additional custom styles
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/adversarial-testing.git
cd adversarial-testing
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
& .\venv\Scripts\Activate.ps1

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch can be large. If you already have it installed in your environment, install only the remaining packages:
>
> ```bash
> pip install flask pillow adversarial-robustness-toolbox autoattack requests
> ```

### 4. Run the server

```bash
python app.py
```

On first run, pretrained weights for EfficientNet-B0 and ViT-B/16 will be downloaded automatically (~200MB). This takes 1–3 minutes depending on your connection.

### 5. Open in browser

Navigate to `http://localhost:5000`.

---

## How to Use

### Image Attacks tab

1. Upload a JPG or PNG image (max 10MB)
2. Select a model: **EfficientNet-B0** or **ViT-B/16**
3. Choose an attack method (see below)
4. Adjust the epsilon (ε) slider
5. Click **Run Attack**

Results show the original image, perturbation map (amplified ×10 for visibility), and adversarial image side by side, along with top-5 predictions for both and a Grad-CAM heatmap.

### Patch Attack tab

1. Upload an image
2. **Draw a rectangle** on the canvas to define the patch region
3. Select a model and number of optimization iterations (10–100)
4. Click **Run Patch Attack**

The patch is optimized using gradient ascent (Adam optimizer) — only the pixels inside the drawn region are modified.

### Defense Testing tab

1. Upload an image
2. Select model, attack type, and epsilon
3. Choose a defense method
4. Click **Test Defense**

The pipeline runs: Original → Attack → Defense, showing the image and prediction at each stage along with a metrics comparison table.

---

## Attack Methods

| Attack            | Type      | Description                                                                                                                |
| ----------------- | --------- | -------------------------------------------------------------------------------------------------------------------------- |
| **FGSM**          | White-box | Single-step gradient perturbation. Fast, suboptimal.                                                                       |
| **PGD**           | White-box | Iterative FGSM with ε-ball projection. Strongest first-order attack. 40 iterations, step size ε/10.                        |
| **Square Attack** | Black-box | Score-based attack using random square perturbations. No gradient access required.                                         |
| **AutoAttack**    | Black-box | Ensemble of 4 sub-attacks (APGD-CE, APGD-DLR, FAB, Square). Parameter-free, state-of-the-art benchmark. ⚠ ~2–3 min on CPU. |
| **Patch Attack**  | White-box | Gradient ascent on a localized region. Simulates a physical sticker attack.                                                |

**Epsilon (ε)** controls the maximum per-pixel perturbation magnitude. Higher values make attacks more effective but increasingly visible.

---

## Defense Methods

| Defense                | Description                                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------------------------- |
| **JPEG Compression**   | Re-encodes the adversarial image at quality=75. Lossy compression destroys high-frequency perturbations. |
| **Gaussian Smoothing** | Applies a 5×5 Gaussian blur (σ=1.0). Averages neighboring pixels, degrading the perturbation signal.     |
| **Feature Squeezing**  | Reduces color depth to 4-bit (16 levels per channel). Quantization rounds small perturbations to zero.   |

---

## Models

| Model               | Architecture           | ImageNet Top-1 | Notes                                                 |
| ------------------- | ---------------------- | -------------- | ----------------------------------------------------- |
| **EfficientNet-B0** | CNN (compound scaling) | ~77.7%         | Fast inference, efficient parameter use               |
| **ViT-B/16**        | Vision Transformer     | ~81.1%         | Attention-based, different inductive biases than CNNs |

Both models accept 224×224 images normalized with ImageNet statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`). Attacks operate on unnormalized `[0,1]` images via a `NormalizedModel` wrapper.

---

## API Endpoints

### `GET /health`

Returns server status and list of loaded models.

### `POST /predict`

Runs a global perturbation attack.

**Form fields:** `image` (file), `model`, `attack_type` (`fgsm`/`pgd`/`square`/`autoattack`), `eps` (0.01–0.30)

**Response includes:** original/adversarial/perturbation images (base64), top-5 predictions, confidence metrics, L2 norm, PSNR, Grad-CAM overlays, attack result.

### `POST /predict_patch`

Runs an optimized patch attack on a selected region.

**Form fields:** `image`, `model`, `patch_x`, `patch_y`, `patch_w`, `patch_h`, `patch_iter` (optional, default 100)

### `POST /predict_defense`

Runs an attack followed by a defense and returns all three stages.

**Form fields:** `image`, `model`, `attack_type`, `eps`, `defense_type` (`jpeg`/`smoothing`/`squeezing`)

---

## Technical Notes

- GPU is used automatically if CUDA is available; falls back to CPU otherwise
- Models are loaded once at startup — inference is fast (~100–500ms per attack on CPU for FGSM/PGD)
- AutoAttack and Square Attack are significantly slower on CPU (2–5 min)
- ART (IBM Adversarial Robustness Toolbox) is used for FGSM, PGD, and Square attacks
- AutoAttack uses its own separate library with the `NormalizedModel` wrapper to handle `[0,1]` inputs correctly
- Grad-CAM targets the last feature block for EfficientNet-B0 and the final encoder layer norm for ViT-B/16

---

## Requirements

- Python 3.8+
- PyTorch 1.13+ (CPU or CUDA)
- See `requirements.txt` for full list

---

## References

- [Goodfellow et al. — Explaining and Harnessing Adversarial Examples (FGSM)](https://arxiv.org/abs/1412.6572)
- [Madry et al. — Towards Deep Learning Models Resistant to Adversarial Attacks (PGD)](https://arxiv.org/abs/1706.06083)
- [Andriushchenko et al. — Square Attack](https://arxiv.org/abs/1912.00049)
- [Croce & Hein — Reliable evaluation of adversarial robustness (AutoAttack)](https://arxiv.org/abs/2003.01690)
- [Selvaraju et al. — Grad-CAM](https://arxiv.org/abs/1610.02391)
- [Tan & Le — EfficientNet](https://arxiv.org/abs/1905.11946)
- [Dosovitskiy et al. — ViT](https://arxiv.org/abs/2010.11929)
- [IBM Adversarial Robustness Toolbox](https://adversarial-robustness-toolbox.org/)

---

## License

MIT License

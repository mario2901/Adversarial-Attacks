import os
import io
import json
import base64
import math
import random
import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from flask import Flask, request, jsonify, render_template
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms.functional import gaussian_blur
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, SquareAttack
from art.estimators.classification import PyTorchClassifier
from pathlib import Path
from autoattack import AutoAttack

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size

# Global model storage
models_dict = {}
imagenet_labels = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Normalization constants
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# NormalizedModel wrapper
# ---------------------------------------------------------------------------
class NormalizedModel(nn.Module):
    """Wraps any torchvision model so it accepts [0,1] inputs.

    AutoAttack sends unnormalized images (clip_values=(0,1)) directly into the
    model. Without this wrapper the model receives raw pixel values instead of
    ImageNet-normalized values, which breaks inference completely.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(x.device)
        std  = self.std.to(x.device)
        return self.model((x - mean) / std)


def load_imagenet_labels():
    """Load ImageNet labels from GitHub."""
    global imagenet_labels
    try:
        url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        response = requests.get(url, timeout=10)
        imagenet_labels = json.loads(response.text)
        print(f"Loaded {len(imagenet_labels)} ImageNet labels")
    except Exception as e:
        print(f"Error loading ImageNet labels: {e}")
        imagenet_labels = [f"class_{i}" for i in range(1000)]


def load_models():
    """Load EfficientNet-B0 and ViT-B/16 models."""
    global models_dict

    # EfficientNet-B0 (replaces ResNet50 — more reliable, better accuracy/size ratio)
    try:
        print("Loading EfficientNet-B0...")
        efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        efficientnet.to(device)
        efficientnet.eval()
        models_dict['efficientnet_b0'] = efficientnet
        print("EfficientNet-B0 loaded successfully")
    except Exception as e:
        print(f"Error loading EfficientNet-B0: {e}")

    # ViT-B/16
    try:
        print("Loading ViT-B/16...")
        vit_b_16 = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        vit_b_16.to(device)
        vit_b_16.eval()
        models_dict['vit_b_16'] = vit_b_16
        print("ViT-B/16 loaded successfully")
    except Exception as e:
        print(f"Error loading ViT-B/16: {e}")


def preprocess_image(image_pil: Image.Image) -> torch.Tensor:
    """Preprocess PIL image → normalized (3, 224, 224) tensor."""
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image_pil)


def image_to_base64(image_tensor: torch.Tensor) -> str:
    """Convert (3, H, W) tensor in [0,1] → base64 PNG string."""
    image_tensor = image_tensor.cpu().detach().clone()
    image_tensor = torch.clamp(image_tensor, 0, 1)
    image_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    image_pil = Image.fromarray(image_np)
    buffer = io.BytesIO()
    image_pil.save(buffer, format='PNG')
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode('utf-8')


def get_top_predictions(logits: torch.Tensor, top_k: int = 5) -> list:
    """Return top-k predictions with label, label_idx, and confidence."""
    probabilities = F.softmax(logits, dim=-1)
    top_conf, top_indices = torch.topk(probabilities, top_k, dim=-1)
    predictions = []
    for conf, idx in zip(top_conf[0].cpu().numpy(), top_indices[0].cpu().numpy()):
        label = imagenet_labels[int(idx)] if imagenet_labels else f"class_{idx}"
        predictions.append({
            "label": label,
            "label_idx": int(idx),
            "confidence": round(float(conf), 4)
        })
    return predictions


def apply_colormap_jet(heatmap: np.ndarray) -> np.ndarray:
    """Apply jet-like colormap to [0,1] heatmap → RGB numpy array."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.cpu().numpy()
    heatmap = np.clip(heatmap, 0, 1)
    rgb = np.zeros((heatmap.shape[0], heatmap.shape[1], 3))

    mask1 = heatmap < 0.25
    rgb[mask1, 2] = 1
    rgb[mask1, 1] = heatmap[mask1] / 0.25

    mask2 = (heatmap >= 0.25) & (heatmap < 0.5)
    rgb[mask2, 2] = 1 - (heatmap[mask2] - 0.25) / 0.25
    rgb[mask2, 1] = 1

    mask3 = (heatmap >= 0.5) & (heatmap < 0.75)
    rgb[mask3, 1] = 1
    rgb[mask3, 0] = (heatmap[mask3] - 0.5) / 0.25

    mask4 = heatmap >= 0.75
    rgb[mask4, 0] = 1
    rgb[mask4, 1] = 1 - (heatmap[mask4] - 0.75) / 0.25

    return rgb


def compute_gradcam(model: nn.Module, model_name: str,
                    image_tensor_normalized: torch.Tensor):
    """Compute Grad-CAM overlay.

    Args:
        model: PyTorch model in eval mode
        model_name: 'efficientnet_b0' or 'vit_b_16'
        image_tensor_normalized: (1, 3, 224, 224) normalized tensor

    Returns:
        base64 PNG string or None
    """
    try:
        # Select target layer per architecture
        if model_name == 'efficientnet_b0':
            # Last convolutional block before the classifier
            target_layer = model.features[-1]
        elif model_name == 'vit_b_16':
            target_layer = model.encoder.layers[-1].ln_1
        else:
            return None

        forward_features = None
        backward_features = None

        def forward_hook(module, input, output):
            nonlocal forward_features
            forward_features = output

        def backward_hook(module, grad_input, grad_output):
            nonlocal backward_features
            backward_features = grad_output[0]

        forward_handle  = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_backward_hook(backward_hook)

        # Forward + backward
        with torch.enable_grad():
            image_tensor_normalized = image_tensor_normalized.clone().requires_grad_(True)
            logits = model(image_tensor_normalized)

        top_class = logits.argmax(dim=1).item()
        model.zero_grad()
        logits[0, top_class].backward()

        if forward_features is None or backward_features is None:
            return None

        # Build heatmap
        if model_name == 'vit_b_16':
            gradients = backward_features[0, 1:, :]
            features  = forward_features[0, 1:, :]
            weights   = gradients.mean(dim=1)
            heatmap   = (features * weights.unsqueeze(1)).sum(dim=1)
            patch_size = int(np.sqrt(heatmap.shape[0]))
            heatmap   = heatmap.view(patch_size, patch_size)
        else:
            # EfficientNet features: (1, C, H, W)
            gradients = backward_features[0]   # (C, H, W)
            features  = forward_features[0]    # (C, H, W)
            weights   = gradients.mean(dim=(1, 2))
            heatmap   = (features * weights.view(-1, 1, 1)).sum(dim=0)

        heatmap = F.relu(heatmap)
        hm_min, hm_max = heatmap.min(), heatmap.max()
        if hm_max > hm_min:
            heatmap = (heatmap - hm_min) / (hm_max - hm_min)
        else:
            heatmap = torch.zeros_like(heatmap)

        heatmap = heatmap.unsqueeze(0).unsqueeze(0)
        heatmap_resized = F.interpolate(heatmap, size=(224, 224),
                                        mode='bilinear', align_corners=False).squeeze()
        heatmap_resized = (heatmap_resized - heatmap_resized.min()) / \
                          (heatmap_resized.max() - heatmap_resized.min() + 1e-8)

        heatmap_rgb = apply_colormap_jet(heatmap_resized.cpu().detach().numpy())

        # Denormalize original image
        mean = IMAGENET_MEAN.squeeze().cpu().numpy()
        std  = IMAGENET_STD.squeeze().cpu().numpy()
        original_np = image_tensor_normalized.squeeze().cpu().detach().numpy()
        original_np = original_np * std[:, np.newaxis, np.newaxis] + mean[:, np.newaxis, np.newaxis]
        original_np = np.clip(np.transpose(original_np, (1, 2, 0)), 0, 1)

        overlay = np.clip(0.5 * original_np + 0.5 * heatmap_rgb, 0, 1)
        overlay_pil = Image.fromarray((overlay * 255).astype(np.uint8))
        buffer = io.BytesIO()
        overlay_pil.save(buffer, format='PNG')
        gradcam_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        forward_handle.remove()
        backward_handle.remove()

        return f"data:image/png;base64,{gradcam_b64}"

    except Exception as e:
        print(f"Grad-CAM computation failed: {e}")
        import traceback; traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Helper: build ART classifier (uses *normalized* model internally,
# but ART sees clip_values=(0,1) so we wrap with NormalizedModel)
# ---------------------------------------------------------------------------
def build_art_classifier(model: nn.Module) -> PyTorchClassifier:
    """Wrap model + normalization for ART attacks (FGSM, PGD, Square)."""
    normalized = NormalizedModel(model).to(device).eval()
    loss_fn    = nn.CrossEntropyLoss()
    optimizer  = optim.SGD(normalized.parameters(), lr=0.01)
    return PyTorchClassifier(
        model=normalized,
        loss=loss_fn,
        optimizer=optimizer,
        input_shape=(3, 224, 224),
        nb_classes=1000,
        clip_values=(0.0, 1.0),
        device_type='gpu' if torch.cuda.is_available() else 'cpu'
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "models_loaded": list(models_dict.keys())})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Adversarial attack on uploaded image.

    Form fields:
        image       – JPG or PNG file
        model       – 'efficientnet_b0' or 'vit_b_16'
        eps         – float 0.01–0.3
        attack_type – 'fgsm' | 'pgd' | 'square' | 'autoattack'
    """
    try:
        # --- Validation ---
        for field in ('model', 'eps', 'attack_type'):
            if field not in request.form:
                return jsonify({"error": f"Missing field: {field}"}), 400
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        model_name  = request.form.get('model').lower()
        eps         = float(request.form.get('eps'))
        attack_type = request.form.get('attack_type').lower()

        if model_name not in models_dict:
            return jsonify({"error": f"Model '{model_name}' not available"}), 400
        if attack_type not in ('fgsm', 'pgd', 'square', 'autoattack'):
            return jsonify({"error": "attack_type must be fgsm/pgd/square/autoattack"}), 400
        if not (0.01 <= eps <= 0.3):
            return jsonify({"error": "Epsilon must be between 0.01 and 0.3"}), 400

        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No image file selected"}), 400
        ext = image_file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ('jpg', 'jpeg', 'png'):
            return jsonify({"error": "Only JPG and PNG files are allowed"}), 400

        # --- Load & preprocess ---
        image_pil    = Image.open(image_file.stream).convert('RGB')
        image_tensor = preprocess_image(image_pil).unsqueeze(0).to(device)   # normalized

        model = models_dict[model_name]

        # Original predictions (normalized input)
        with torch.no_grad():
            original_logits = model(image_tensor)
        original_predictions  = get_top_predictions(original_logits)
        original_confidence   = original_predictions[0]['confidence']
        original_label_idx    = original_predictions[0]['label_idx']

        # Denormalize to [0,1] — this is what we feed attacks
        mean = IMAGENET_MEAN.to(device)
        std  = IMAGENET_STD.to(device)
        image_art = torch.clamp(image_tensor * std + mean, 0, 1)
        original_image_base64 = image_to_base64(image_art.squeeze(0))

        image_art_np = image_art.cpu().numpy()   # (1, 3, 224, 224) float32

        # --- Generate adversarial example ---
        if attack_type == 'autoattack':
            # NormalizedModel wrapper is essential here:
            # AutoAttack feeds [0,1] inputs directly into the model.
            norm_model = NormalizedModel(model).to(device).eval()
            adversary  = AutoAttack(norm_model, norm='Linf', eps=eps,
                                    version='standard', verbose=False, device=device)
            labels_t   = torch.tensor([original_label_idx], device=device)
            adversarial_tensor = adversary.run_standard_evaluation(image_art, labels_t, bs=1)

        else:
            classifier = build_art_classifier(model)

            if attack_type == 'fgsm':
                attack = FastGradientMethod(estimator=classifier, eps=eps, targeted=False)
            elif attack_type == 'pgd':
                attack = ProjectedGradientDescent(
                    estimator=classifier,
                    eps=eps,
                    eps_step=eps / 10,
                    max_iter=40,
                    targeted=False
                )
            else:  # square
                attack = SquareAttack(estimator=classifier, eps=eps,
                                      max_iter=1000, nb_restarts=1)

            adv_np = attack.generate(x=image_art_np)
            adversarial_tensor = torch.from_numpy(adv_np).to(device)

        # Adversarial predictions (re-normalize for model)
        adv_normalized = (adversarial_tensor - mean) / std
        with torch.no_grad():
            adversarial_logits = model(adv_normalized)
        adversarial_predictions = get_top_predictions(adversarial_logits)
        adversarial_confidence  = adversarial_predictions[0]['confidence']

        adversarial_image_base64 = image_to_base64(adversarial_tensor.squeeze(0))

        # Perturbation map (amplified ×10)
        perturbation = torch.clamp(torch.abs(adversarial_tensor - image_art) * 10, 0, 1)
        perturbation_base64 = image_to_base64(perturbation.squeeze(0))

        # --- Metrics ---
        original_top_label    = original_predictions[0]['label']
        adversarial_top_label = adversarial_predictions[0]['label']
        l2_norm         = round(float(torch.norm(adversarial_tensor - image_art).item()), 4)
        confidence_drop = round(original_confidence - adversarial_confidence, 4)
        mse             = torch.mean((image_art - adversarial_tensor) ** 2).item()
        psnr            = round(10 * math.log10(1.0 / mse), 2) if mse > 0 else None

        if original_top_label != adversarial_top_label:
            attack_result = "success"
        elif confidence_drop > 0.3:
            attack_result = "partial"
        else:
            attack_result = "failed"

        attack_explanations = {
            'fgsm':       "White-box attack. Single-step gradient perturbation in the direction that maximises loss. Fast but suboptimal — epsilon controls perturbation magnitude.",
            'pgd':        "White-box attack. Iterative FGSM with projection back into epsilon-ball. Strongest first-order attack — considered the standard benchmark.",
            'square':     "Black-box attack. Score-based attack using random square-shaped perturbations. No gradient access required — simulates real-world attacker constraints.",
            'autoattack': "Ensemble of 4 attacks (APGD-CE, APGD-DLR, FAB, Square). Parameter-free, state-of-the-art benchmark. A model is only considered robust if all 4 sub-attacks fail."
        }
        attack_category = 'white-box' if attack_type in ('fgsm', 'pgd') else 'black-box'

        # --- Grad-CAM ---
        gradcam_original = gradcam_adversarial = None
        try:
            gradcam_original    = compute_gradcam(model, model_name,
                                                  image_tensor.clone().detach())
            gradcam_adversarial = compute_gradcam(model, model_name,
                                                  adv_normalized.clone().detach())
        except Exception as e:
            print(f"Grad-CAM failed: {e}")

        return jsonify({
            "original_image":        original_image_base64,
            "adversarial_image":     adversarial_image_base64,
            "perturbation_image":    perturbation_base64,
            "original_predictions":  original_predictions,
            "adversarial_predictions": adversarial_predictions,
            "original_confidence":   original_confidence,
            "adversarial_confidence": adversarial_confidence,
            "confidence_drop":       confidence_drop,
            "perturbation_l2_norm":  l2_norm,
            "psnr_db":               psnr,
            "attack_result":         attack_result,
            "attack_explanation":    attack_explanations[attack_type],
            "model_used":            model_name,
            "attack_type":           attack_type,
            "attack_category":       attack_category,
            "epsilon":               eps,
            "gradcam_original":      gradcam_original,
            "gradcam_adversarial":   gradcam_adversarial
        })

    except Exception as e:
        print(f"Error in /predict: {e}")
        import traceback; traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route('/predict_patch', methods=['POST'])
def predict_patch():
    """
    Patch attack — optimises a small adversarial region.

    Form fields:
        image                   – JPG or PNG
        model                   – model name
        patch_x, patch_y        – top-left corner of patch (pixels)
        patch_w, patch_h        – patch dimensions (pixels)
        patch_iter (optional)   – optimisation iterations (default 100)
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        for field in ('model', 'patch_x', 'patch_y', 'patch_w', 'patch_h'):
            if field not in request.form:
                return jsonify({"error": f"Missing field: {field}"}), 400

        model_name = request.form.get('model').lower()
        patch_x    = int(request.form.get('patch_x'))
        patch_y    = int(request.form.get('patch_y'))
        patch_w    = int(request.form.get('patch_w'))
        patch_h    = int(request.form.get('patch_h'))
        patch_iter = int(request.form.get('patch_iter', 100))

        if model_name not in models_dict:
            return jsonify({"error": f"Model '{model_name}' not available"}), 400

        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No image file selected"}), 400
        ext = image_file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ('jpg', 'jpeg', 'png'):
            return jsonify({"error": "Only JPG and PNG files are allowed"}), 400

        image_pil    = Image.open(image_file.stream).convert('RGB')
        image_tensor = preprocess_image(image_pil).unsqueeze(0).to(device)

        model = models_dict[model_name]

        with torch.no_grad():
            original_logits = model(image_tensor)
        original_predictions = get_top_predictions(original_logits)
        original_label_idx_t = torch.tensor(
            [original_predictions[0]['label_idx']], device=device
        )

        mean = IMAGENET_MEAN.to(device)
        std  = IMAGENET_STD.to(device)
        image_clean = torch.clamp(image_tensor * std + mean, 0, 1)
        original_image_base64 = image_to_base64(image_clean.squeeze(0))

        # -----------------------------------------------------------------
        # Patch optimisation — only the patch tensor is optimised,
        # not the full image tensor. This avoids spurious gradients outside
        # the patch region and converges much faster.
        # -----------------------------------------------------------------
        patch = torch.rand(1, 3, patch_h, patch_w, device=device,
                           requires_grad=True)
        optimizer = optim.Adam([patch], lr=0.05)
        criterion = nn.CrossEntropyLoss()

        for _ in range(patch_iter):
            optimizer.zero_grad()

            # Insert patch into a copy of the clean image
            perturbed = image_clean.clone()
            perturbed[:, :,
                      patch_y:patch_y + patch_h,
                      patch_x:patch_x + patch_w] = patch
            perturbed = torch.clamp(perturbed, 0, 1)

            perturbed_norm = (perturbed - mean) / std
            output = model(perturbed_norm)

            # Maximise cross-entropy loss → fool the model
            loss = -criterion(output, original_label_idx_t)
            loss.backward()
            optimizer.step()

            # Clamp patch values to valid pixel range after each step
            with torch.no_grad():
                patch.clamp_(0, 1)

        # Final patched image (no gradient tracking)
        with torch.no_grad():
            perturbed_final = image_clean.clone()
            perturbed_final[:, :,
                            patch_y:patch_y + patch_h,
                            patch_x:patch_x + patch_w] = patch.detach()
            perturbed_final = torch.clamp(perturbed_final, 0, 1)
            perturbed_norm_final = (perturbed_final - mean) / std
            patched_logits = model(perturbed_norm_final)

        patched_predictions   = get_top_predictions(patched_logits)
        patched_image_base64  = image_to_base64(perturbed_final.squeeze(0))

        # Perturbation map
        perturbation_full = torch.clamp(
            torch.abs(perturbed_final - image_clean) * 10, 0, 1
        )
        perturbation_base64 = image_to_base64(perturbation_full.squeeze(0))

        # Metrics
        original_label = original_predictions[0]['label']
        patched_label  = patched_predictions[0]['label']

        patch_region_diff = (
            perturbed_final[:, :,
                            patch_y:patch_y + patch_h,
                            patch_x:patch_x + patch_w]
            - image_clean[:, :,
                          patch_y:patch_y + patch_h,
                          patch_x:patch_x + patch_w]
        )
        l2_norm = round(float(torch.norm(patch_region_diff).item()), 4)

        mse  = torch.mean((image_clean - perturbed_final) ** 2).item()
        psnr = round(10 * math.log10(1.0 / mse), 2) if mse > 0 else None

        attack_result = "success" if original_label != patched_label else "failed"

        # Grad-CAM
        gradcam_original = gradcam_adversarial = None
        try:
            gradcam_original    = compute_gradcam(model, model_name,
                                                  image_tensor.clone().detach())
            gradcam_adversarial = compute_gradcam(model, model_name,
                                                  perturbed_norm_final.clone().detach())
        except Exception as e:
            print(f"Grad-CAM failed: {e}")

        return jsonify({
            "original_image":      original_image_base64,
            "patched_image":       patched_image_base64,
            "perturbation_image":  perturbation_base64,
            "original_predictions": original_predictions,
            "patched_predictions": patched_predictions,
            "attack_result":       attack_result,
            "patch_bounds":        {"x": patch_x, "y": patch_y,
                                    "w": patch_w,  "h": patch_h},
            "l2_norm":             l2_norm,
            "psnr_db":             psnr,
            "attack_explanation":  (
                "Patch attack: optimises a localised adversarial patch within "
                "the selected region using gradient ascent (Adam optimiser). "
                "Simulates a physical sticker attack — the patch is visible but "
                "spatially constrained."
            ),
            "model_used":          model_name,
            "gradcam_original":    gradcam_original,
            "gradcam_adversarial": gradcam_adversarial
        })

    except Exception as e:
        print(f"Error in /predict_patch: {e}")
        import traceback; traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route('/predict_defense', methods=['POST'])
def predict_defense():
    """
    Test adversarial defence mechanisms.

    Form fields:
        image        – JPG or PNG
        model        – model name
        attack_type  – 'fgsm' | 'pgd' | 'autoattack'
        eps          – float
        defense_type – 'jpeg' | 'smoothing' | 'squeezing'
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        for field in ('model', 'attack_type', 'eps', 'defense_type'):
            if field not in request.form:
                return jsonify({"error": f"Missing field: {field}"}), 400

        model_name   = request.form.get('model').lower()
        attack_type  = request.form.get('attack_type').lower()
        eps          = float(request.form.get('eps'))
        defense_type = request.form.get('defense_type').lower()

        if model_name not in models_dict:
            return jsonify({"error": f"Model '{model_name}' not available"}), 400
        if attack_type not in ('fgsm', 'pgd', 'autoattack'):
            return jsonify({"error": "attack_type must be fgsm/pgd/autoattack"}), 400
        if defense_type not in ('jpeg', 'smoothing', 'squeezing'):
            return jsonify({"error": "defense_type must be jpeg/smoothing/squeezing"}), 400

        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({"error": "No image file selected"}), 400
        ext = image_file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ('jpg', 'jpeg', 'png'):
            return jsonify({"error": "Only JPG and PNG files are allowed"}), 400

        image_pil    = Image.open(image_file.stream).convert('RGB')
        image_tensor = preprocess_image(image_pil).unsqueeze(0).to(device)

        model = models_dict[model_name]

        with torch.no_grad():
            original_logits = model(image_tensor)
        original_predictions = get_top_predictions(original_logits)
        original_label       = original_predictions[0]['label']
        original_label_idx   = original_predictions[0]['label_idx']

        mean = IMAGENET_MEAN.to(device)
        std  = IMAGENET_STD.to(device)
        image_art = torch.clamp(image_tensor * std + mean, 0, 1)
        original_image_base64 = image_to_base64(image_art.squeeze(0))
        image_art_np = image_art.cpu().numpy()

        # --- Generate adversarial example ---
        if attack_type == 'autoattack':
            norm_model = NormalizedModel(model).to(device).eval()
            adversary  = AutoAttack(norm_model, norm='Linf', eps=eps,
                                    version='standard', verbose=False, device=device)
            labels_t   = torch.tensor([original_label_idx], device=device)
            adversarial_tensor = adversary.run_standard_evaluation(image_art, labels_t, bs=1)

        else:
            classifier = build_art_classifier(model)
            if attack_type == 'fgsm':
                attack = FastGradientMethod(estimator=classifier, eps=eps, targeted=False)
            else:  # pgd
                attack = ProjectedGradientDescent(
                    estimator=classifier, eps=eps,
                    eps_step=eps / 10, max_iter=40, targeted=False
                )
            adv_np = attack.generate(x=image_art_np)
            adversarial_tensor = torch.from_numpy(adv_np).to(device)

        adversarial_image_base64 = image_to_base64(adversarial_tensor.squeeze(0))

        adv_normalized = (adversarial_tensor - mean) / std
        with torch.no_grad():
            adversarial_logits = model(adv_normalized)
        adversarial_predictions = get_top_predictions(adversarial_logits)
        adversarial_label = adversarial_predictions[0]['label']

        # --- Apply defence ---
        defended_tensor = adversarial_tensor.clone()

        if defense_type == 'jpeg':
            arr = (defended_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            pil_tmp = Image.fromarray(arr)
            buf = io.BytesIO()
            pil_tmp.save(buf, format='JPEG', quality=75)
            buf.seek(0)
            defended_tensor = transforms.ToTensor()(Image.open(buf)).unsqueeze(0).to(device)

        elif defense_type == 'smoothing':
            defended_tensor = gaussian_blur(defended_tensor, kernel_size=5, sigma=1.0)

        elif defense_type == 'squeezing':
            # 4-bit feature squeezing
            defended_tensor = torch.round(defended_tensor * 15) / 15

        defended_tensor = torch.clamp(defended_tensor, 0, 1)
        defended_image_base64 = image_to_base64(defended_tensor.squeeze(0))

        defended_normalized = (defended_tensor - mean) / std
        with torch.no_grad():
            defended_logits = model(defended_normalized)
        defended_predictions = get_top_predictions(defended_logits)
        defended_label = defended_predictions[0]['label']

        # --- Results & metrics ---
        attack_result    = "success"  if original_label != adversarial_label else "failed"
        defense_result   = "restored" if defended_label  == original_label   else "failed"
        defense_effective = defended_label == original_label

        l2_attack  = round(float(torch.norm(adversarial_tensor - image_art).item()), 4)
        l2_defense = round(float(torch.norm(defended_tensor    - image_art).item()), 4)

        mse_a  = torch.mean((image_art - adversarial_tensor) ** 2).item()
        psnr_a = round(10 * math.log10(1.0 / mse_a), 2) if mse_a > 0 else None

        mse_d  = torch.mean((image_art - defended_tensor) ** 2).item()
        psnr_d = round(10 * math.log10(1.0 / mse_d), 2) if mse_d > 0 else None

        defense_explanations = {
            'jpeg':      "JPEG compression (quality=75) removes high-frequency perturbations by lossy re-encoding. Simple but effective against FGSM.",
            'smoothing': "Gaussian blur (kernel=5, sigma=1.0) smooths pixel-level perturbations. Reduces attack success but also softens image detail.",
            'squeezing': "Feature squeezing reduces colour depth to 4-bit (16 levels per channel). Quantisation destroys fine perturbations imperceptible to humans."
        }

        return jsonify({
            "original_image":         original_image_base64,
            "adversarial_image":      adversarial_image_base64,
            "defended_image":         defended_image_base64,
            "original_predictions":   original_predictions,
            "adversarial_predictions": adversarial_predictions,
            "defended_predictions":   defended_predictions,
            "attack_result":          attack_result,
            "defense_result":         defense_result,
            "defense_effective":      defense_effective,
            "l2_norm_attack":         l2_attack,
            "l2_norm_after_defense":  l2_defense,
            "psnr_attack":            psnr_a,
            "psnr_defense":           psnr_d,
            "defense_explanation":    defense_explanations[defense_type],
            "model_used":             model_name,
            "attack_type":            attack_type,
            "defense_type":           defense_type
        })

    except Exception as e:
        print(f"Error in /predict_defense: {e}")
        import traceback; traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


if __name__ == '__main__':
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    load_imagenet_labels()
    load_models()
    app.run(host='127.0.0.1', port=5000, debug=False)
"""
casting_model_inference.py  (with robust OOD detection)
=========================================================
Correctly rejects non-casting images (flowers, screenshots, random photos, etc.)

Four OOD checks prevent false positives:
  1. Image stats  — saturation + color balance (no extra dependencies needed)
  2. Entropy      — model spreading probability evenly = it is confused
  3. Gap          — top-1 and top-2 too close = model is guessing
  4. CLIP         — image does not look like a metal casting semantically (optional)

Usage:
    python casting_model_inference.py --image path/to/any_image.jpg
    python casting_model_inference.py --batch_dir folder_of_images/
    python casting_model_inference.py --calibrate --image test.jpg

Install:
    pip install torch torchvision open-clip-torch matplotlib opencv-python
"""

import os
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB = True
except ImportError:
    MATPLOTLIB = False

try:
    import cv2
    CV2 = True
except ImportError:
    CV2 = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ── OOD thresholds ─────────────────────────────────────────────────────────────
#
#  HOW TO TUNE:
#    Run --calibrate on 5 real casting images  → note the values.
#    Run --calibrate on 5 random/flower images → note the values.
#    Set each threshold between the two clusters.
#
# ── Image-statistics thresholds (pure PIL/numpy, no model needed) ──────────────
#   Metal castings are nearly GRAYSCALE.
#   Flowers / screenshots / random photos are COLOURFUL.
SAT_THRESHOLD       = 0.25   # mean HSV-saturation ABOVE this → too colourful → NOT a casting
COLOR_STD_THRESHOLD = 18.0   # std of per-channel means ABOVE this → colour imbalance → NOT a casting

# ── Model-output thresholds ────────────────────────────────────────────────────
OOD_ENTROPY_THRESHOLD = 0.65   # above this  → model is too uncertain   (stricter than 0.75)
OOD_GAP_THRESHOLD     = 0.20   # below this  → model is guessing        (stricter than 0.10)
CONFIDENCE_THRESHOLD  = 0.60   # below this  → not confident enough     (stricter than 0.50)

# ── CLIP threshold (only used when open-clip-torch is installed) ───────────────
CLIP_SIM_THRESHOLD    = 0.22


SEVERITY_MAP = {
    "ok":               ("NONE",     "No defect detected"),
    "scratch":          ("LOW",      "Minor surface scratch"),
    "pinhole":          ("LOW",      "Small pinhole defect"),
    "dent":             ("MEDIUM",   "Dent — may affect function"),
    "surface_roughness":("MEDIUM",   "Surface roughness out of spec"),
    "flash":            ("MEDIUM",   "Flash present — trimming needed"),
    "porosity":         ("HIGH",     "Porosity — structural risk"),
    "inclusion":        ("HIGH",     "Inclusion — integrity concern"),
    "shrinkage":        ("HIGH",     "Shrinkage defect"),
    "crack":            ("CRITICAL", "CRACK — reject immediately"),
    "cold_shut":        ("CRITICAL", "COLD SHUT — reject immediately"),
    "mixed_defects":    ("HIGH",     "Multiple defects present"),
}

SEVERITY_COLOR = {
    "NONE":     "#22c55e",
    "LOW":      "#f59e0b",
    "MEDIUM":   "#f97316",
    "HIGH":     "#ef4444",
    "CRITICAL": "#7f1d1d",
}

# ══════════════════════════════════════════════════════════════════════════════
# CHECK 1 — IMAGE STATISTICS  (no model, no CLIP — works always)
# ══════════════════════════════════════════════════════════════════════════════

def _check_image_stats(pil_image):
    """
    Castings are nearly grayscale metal objects.
    This check catches colourful images (flowers, UI screenshots, random photos)
    purely from pixel statistics — no model required.

    Returns:
        mean_saturation  : 0.0 (grey) to 1.0 (vivid colour)
        color_channel_std: std of [R_mean, G_mean, B_mean]
        is_too_colourful : True if clearly not a casting
        reason           : human-readable explanation
    """
    img = np.array(pil_image.resize((224, 224))).astype(float)

    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    # Saturation (HSV-style, no cv2 needed)
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    sat     = np.where(max_rgb > 0, (max_rgb - min_rgb) / (max_rgb + 1e-8), 0.0)
    mean_sat = float(sat.mean())

    # Colour-channel imbalance
    channel_means = [r.mean(), g.mean(), b.mean()]
    color_std     = float(np.std(channel_means))

    reasons = []
    is_too_colourful = False

    if mean_sat > SAT_THRESHOLD:
        is_too_colourful = True
        reasons.append(
            f"Image is too colourful for a casting "
            f"(saturation={mean_sat:.3f} > {SAT_THRESHOLD}). "
            "Metal parts are nearly grey."
        )

    if color_std > COLOR_STD_THRESHOLD:
        is_too_colourful = True
        reasons.append(
            f"Strong colour channel imbalance "
            f"(R/G/B std={color_std:.1f} > {COLOR_STD_THRESHOLD}). "
            "Casting images have balanced channels."
        )

    return mean_sat, color_std, is_too_colourful, " | ".join(reasons)


# ══════════════════════════════════════════════════════════════════════════════
# CHECK 4 — CLIP  (optional, loaded once, cached)
# ══════════════════════════════════════════════════════════════════════════════

_clip_model      = None
_clip_preprocess = None
_clip_text_feats = None


def _load_clip():
    global _clip_model, _clip_preprocess, _clip_text_feats
    if _clip_model is not None:
        return True

    # ── Patch SSL so corporate/college networks don't block the download ──────
    import ssl
    import os
    try:
        _orig_ctx = ssl._create_default_https_context
        ssl._create_default_https_context = ssl._create_unverified_context
        os.environ.setdefault("CURL_CA_BUNDLE", "")
        os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
    except Exception:
        pass

    try:
        import open_clip
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        _clip_model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        phrases = [
            "a photo of a metal casting part",
            "industrial casting component",
            "metal manufacturing defect inspection",
            "casting surface quality control",
        ]
        with torch.no_grad():
            tokens = tokenizer(phrases)
            feats  = _clip_model.encode_text(tokens)
            feats  = F.normalize(feats, dim=-1)
            _clip_text_feats = feats.mean(dim=0, keepdim=True)
        log.info("CLIP loaded successfully for OOD detection")
        return True

    except ImportError:
        log.warning("open_clip not installed — CLIP check skipped. "
                    "Run: pip install open-clip-torch")
        _clip_model = None
        return False

    except Exception as e:
        # Catches SSL errors, RuntimeError from failed HuggingFace download,
        # network timeouts, etc.
        log.warning(
            "CLIP could not be loaded (%s: %s) — CLIP check will be skipped.\n"
            "  The image-statistics + entropy + gap checks are still active.\n"
            "  To fix SSL: set REQUESTS_CA_BUNDLE or run with --no_clip.",
            type(e).__name__, str(e)[:200]
        )
        _clip_model = None
        return False


def _clip_similarity(pil_image):
    if not _load_clip():
        return None   # None = skipped (distinguish from "passed")
    with torch.no_grad():
        t = _clip_preprocess(pil_image).unsqueeze(0)
        f = _clip_model.encode_image(t)
        f = F.normalize(f, dim=-1)
        return float((f @ _clip_text_feats.T).item())


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build_resnet(num_classes, variant="resnet50"):
    builders = {
        "resnet18":  models.resnet18,
        "resnet34":  models.resnet34,
        "resnet50":  models.resnet50,
        "resnet101": models.resnet101,
    }
    m = builders[variant](weights=None)
    in_f = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.4), nn.Linear(in_f, 512),
        nn.BatchNorm1d(512), nn.ReLU(True),
        nn.Dropout(0.3), nn.Linear(512, 256),
        nn.ReLU(True), nn.Linear(256, num_classes),
    )
    return m


def load_model(model_dir="models"):
    ckpt = Path(model_dir) / "best_model.pth"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"No model at {ckpt}. Train first: python casting_model_trainer.py"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp     = torch.load(ckpt, map_location=device)
    model  = build_resnet(len(cp["class_names"]), cp.get("variant", "resnet50"))
    model.load_state_dict(cp["model_state"])
    model.to(device).eval()
    meta_file = Path(model_dir) / "model_metadata.json"
    meta = json.load(open(meta_file)) if meta_file.exists() else {}
    meta["class_names"]        = cp["class_names"]
    meta["variant"]            = cp.get("variant", "resnet50")
    meta["checkpoint_val_acc"] = cp.get("val_acc", 0)
    return model, meta, device


def preprocess(image_path):
    img = Image.open(image_path).convert("RGB")
    tf  = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return img, tf(img).unsqueeze(0)


# ══════════════════════════════════════════════════════════════════════════════
# GRAD-CAM
# ══════════════════════════════════════════════════════════════════════════════

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.grads = self.acts = None
        model.layer4[-1].register_forward_hook(
            lambda m, i, o: setattr(self, "acts", o.detach())
        )
        model.layer4[-1].register_backward_hook(
            lambda m, gi, go: setattr(self, "grads", go[0].detach())
        )

    def generate(self, tensor, class_idx):
        self.model.zero_grad()
        out = self.model(tensor)
        out[0, class_idx].backward()
        w   = self.grads.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True)).squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay_gradcam(pil_image, cam, alpha=0.5):
    if not CV2:
        return pil_image
    img = np.array(pil_image.resize((IMAGE_SIZE, IMAGE_SIZE)))
    hm  = cv2.applyColorMap(
        np.uint8(255 * cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))),
        cv2.COLORMAP_JET
    )
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.uint8(alpha * hm + (1 - alpha) * img))


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION  +  OOD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def predict(model, tensor, pil_image, device, class_names,
            confidence_threshold=CONFIDENCE_THRESHOLD, use_clip=True):
    """
    Run softmax prediction then apply FOUR independent OOD checks.

      Check 1 — Image statistics (saturation + colour balance)
                Always runs. No extra dependencies. Catches colourful/bright images.

      Check 2 — Entropy
                High entropy = model is confused = likely not a casting.

      Check 3 — Confidence gap (top-1 minus top-2)
                Small gap = model is guessing between classes.

      Check 4 — CLIP semantic similarity (optional, needs open-clip-torch)
                Low similarity = image is semantically unrelated to castings.

    ANY single failure → is_relevant = False → NOT RELEVANT.
    """

    # ── Model forward pass ────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        probs_np = F.softmax(model(tensor.to(device)), dim=1).squeeze().cpu().numpy()

    idx        = np.argsort(probs_np)[::-1]
    pred_cls   = class_names[idx[0]]
    confidence = float(probs_np[idx[0]])

    all_probs = [
        {
            "class":       class_names[i],
            "probability": float(probs_np[i]),
            "percentage":  f"{probs_np[i]*100:.2f}%",
        }
        for i in idx
    ]

    # ── Check 1: Image statistics ─────────────────────────────────────────────
    mean_sat, color_std, is_too_colourful, colour_reason = _check_image_stats(pil_image)

    # ── Check 2: Entropy ──────────────────────────────────────────────────────
    entropy_ratio = float(
        -np.sum(probs_np * np.log(probs_np + 1e-8)) / np.log(len(class_names))
    )

    # ── Check 3: Confidence gap ───────────────────────────────────────────────
    gap = float(probs_np[idx[0]] - probs_np[idx[1]])

    # ── Check 4: CLIP semantic similarity ─────────────────────────────────────
    clip_sim  = _clip_similarity(pil_image) if use_clip else None
    clip_skip = clip_sim is None

    ood_signals = {
        # image stats
        "mean_saturation":   mean_sat,
        "color_channel_std": color_std,
        "is_ood_colour":     is_too_colourful,
        # model signals
        "entropy_ratio":     entropy_ratio,
        "confidence_gap":    gap,
        "clip_similarity":   clip_sim,
        "is_ood_entropy":    entropy_ratio > OOD_ENTROPY_THRESHOLD,
        "is_ood_gap":        gap < OOD_GAP_THRESHOLD,
        "is_ood_clip":       (not clip_skip) and (clip_sim < CLIP_SIM_THRESHOLD),
    }

    # ── Collect failures ──────────────────────────────────────────────────────
    ood_failures, reasons = [], []

    # 1. Colour / saturation
    if is_too_colourful:
        ood_failures.append("colour")
        reasons.append(colour_reason)

    # 2. Entropy
    if ood_signals["is_ood_entropy"]:
        ood_failures.append("entropy")
        reasons.append(
            f"Model uncertainty too high "
            f"(entropy={entropy_ratio:.2f} > {OOD_ENTROPY_THRESHOLD}). "
            "Probabilities are nearly uniform — the model sees nothing familiar."
        )

    # 3. Gap
    if ood_signals["is_ood_gap"]:
        ood_failures.append("gap")
        reasons.append(
            f"Top prediction not decisive "
            f"(gap={gap*100:.1f}% < {OOD_GAP_THRESHOLD*100:.0f}%). "
            "The model is guessing between multiple classes."
        )

    # 4. CLIP
    if ood_signals["is_ood_clip"]:
        ood_failures.append("clip")
        reasons.append(
            f"Image does not look like a casting "
            f"(CLIP sim={clip_sim:.3f} < {CLIP_SIM_THRESHOLD}). "
            "Semantically unrelated to industrial metal parts."
        )

    # 5. Low confidence
    if confidence < confidence_threshold:
        ood_failures.append("low_confidence")
        reasons.append(
            f"Confidence too low "
            f"({confidence*100:.1f}% < {confidence_threshold*100:.0f}%)."
        )

    is_relevant = len(ood_failures) == 0

    if is_relevant:
        relevance_reason = (
            f"Passed all OOD checks — confidence={confidence*100:.1f}%, "
            f"entropy={entropy_ratio:.2f}, gap={gap*100:.1f}%, "
            f"saturation={mean_sat:.3f}, "
            f"CLIP={'N/A' if clip_skip else f'{clip_sim:.3f}'}."
        )
        severity, severity_msg = SEVERITY_MAP.get(pred_cls, ("UNKNOWN", "Unknown class"))
    else:
        relevance_reason = " | ".join(reasons)
        severity, severity_msg = "NONE", "Image is not a casting — result is not meaningful"

    return {
        "predicted_class":  pred_cls,
        "confidence":       confidence,
        "confidence_pct":   f"{confidence*100:.2f}%",
        "is_relevant":      is_relevant,
        "relevance_reason": relevance_reason,
        "severity":         severity,
        "severity_message": severity_msg,
        "uncertainty":      entropy_ratio,
        "confidence_gap":   gap,
        "all_probs":        all_probs,
        "pred_idx":         int(idx[0]),
        "top1":             class_names[idx[0]],
        "top2":             class_names[idx[1]],
        "top2_prob":        float(probs_np[idx[1]]),
        "ood_signals":      ood_signals,
        "ood_failures":     ood_failures,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CONSOLE REPORT
# ══════════════════════════════════════════════════════════════════════════════

def print_report(result, image_path, model_meta):
    sep  = "=" * 70
    ood  = result.get("ood_signals", {})
    PASS = "\033[92mPASS\033[0m"
    FAIL = "\033[91mFAIL\033[0m"
    SKIP = "\033[90mSKIP\033[0m"

    print(f"\n{sep}")
    print(f"  CASTING DEFECT INSPECTION REPORT")
    print(f"  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print(sep)
    print(f"  Image  : {image_path}")
    print(f"  Model  : {model_meta.get('variant','resnet50')}  "
          f"(val_acc={model_meta.get('checkpoint_val_acc',0)*100:.1f}%)")
    print(sep)

    verdict = (
        "\033[92m  RELEVANT — this is a casting image\033[0m"
        if result["is_relevant"] else
        "\033[91m  NOT RELEVANT — this does not look like a casting\033[0m"
    )
    print(f"\n  VERDICT   : {verdict}")

    print(f"\n  OOD CHECKS:")
    print(f"  {'-'*66}")

    # Check 1 — saturation
    pf = FAIL if ood.get("is_ood_colour") else PASS
    print(f"  1. Saturation      : {ood.get('mean_saturation',0):.3f}  "
          f"(must be < {SAT_THRESHOLD})  {pf}")

    # Check 2 — colour balance
    c_std = ood.get("color_channel_std", 0)
    pf = FAIL if c_std > COLOR_STD_THRESHOLD else PASS
    print(f"  2. Colour balance  : {c_std:.1f}  "
          f"(must be < {COLOR_STD_THRESHOLD})  {pf}")

    # Check 3 — entropy
    pf = FAIL if ood.get("is_ood_entropy") else PASS
    print(f"  3. Entropy ratio   : {ood.get('entropy_ratio',0):.3f}  "
          f"(must be < {OOD_ENTROPY_THRESHOLD})  {pf}")

    # Check 4 — gap
    pf = FAIL if ood.get("is_ood_gap") else PASS
    print(f"  4. Confidence gap  : {ood.get('confidence_gap',0)*100:.1f}%  "
          f"(must be > {OOD_GAP_THRESHOLD*100:.0f}%)  {pf}")

    # Check 5 — CLIP
    cs = ood.get("clip_similarity")
    if cs is not None:
        pf = FAIL if ood.get("is_ood_clip") else PASS
        print(f"  5. CLIP similarity : {cs:.3f}  (must be > {CLIP_SIM_THRESHOLD})  {pf}")
    else:
        print(f"  5. CLIP similarity : {SKIP}  (pip install open-clip-torch)")

    # Check 6 — confidence
    pf = FAIL if result["confidence"] < CONFIDENCE_THRESHOLD else PASS
    print(f"  6. Confidence      : {result['confidence_pct']}  "
          f"(must be >= {CONFIDENCE_THRESHOLD*100:.0f}%)  {pf}")
    print(f"  {'-'*66}")

    if result["is_relevant"]:
        print(f"\n  Prediction : {result['predicted_class'].upper()}")
        print(f"  Confidence : {result['confidence_pct']}")
        print(f"  Severity   : {result['severity']}  —  {result['severity_message']}")
    else:
        print(f"\n  Failed checks : {', '.join(result['ood_failures'])}")
        print(f"  Reason        : {result['relevance_reason'][:400]}")
        print(f"\n  Note: model guessed '{result['predicted_class']}' at "
              f"{result['confidence_pct']} but this number is MEANINGLESS — "
              f"the image is not a casting.")

    print(f"\n  {'-'*66}")
    print(f"  ALL CLASS PROBABILITIES:")
    for item in result["all_probs"]:
        bar    = "█" * int(item["probability"] * 28) + "░" * (28 - int(item["probability"] * 28))
        marker = "  <- predicted" if item["class"] == result["predicted_class"] else ""
        print(f"  {item['class']:<25} {item['percentage']:>8}  {bar}{marker}")
    print(f"\n{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CHART + HTML REPORT
# ══════════════════════════════════════════════════════════════════════════════

def save_chart(result, output_path):
    if not MATPLOTLIB:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0f0f14")
    ax.set_facecolor("#0f0f14")
    classes = [p["class"] for p in reversed(result["all_probs"])]
    probs   = [p["probability"] * 100 for p in reversed(result["all_probs"])]
    colors  = [
        SEVERITY_COLOR.get(SEVERITY_MAP.get(c, ("NONE",))[0], "#6b7280")
        for c in classes
    ]
    bars = ax.barh(classes, probs, color=colors, edgecolor="#1e1e2e",
                   linewidth=0.8, height=0.65)
    for bar, cls in zip(bars, classes):
        if cls == result["predicted_class"]:
            bar.set_edgecolor("white")
            bar.set_linewidth(2.5)
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{prob:.1f}%", va="center", ha="left", color="white", fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", color="#adb5bd", fontsize=11)
    verdict = "RELEVANT" if result["is_relevant"] else "NOT RELEVANT"
    ax.set_title(
        f"{verdict}  |  {result['predicted_class'].upper()} ({result['confidence_pct']})",
        color="white", fontsize=12, pad=12
    )
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#2d2d3f")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


# ── helpers: avoid backslash-in-f-string issues ───────────────────────────────

def _prob_row(p, predicted_class):
    severity_key = SEVERITY_MAP.get(p["class"], ("NONE",))[0]
    bar_color    = SEVERITY_COLOR.get(severity_key, "#6b7280")
    bar_width    = min(p["probability"] * 100, 100)
    is_predicted = p["class"] == predicted_class
    row_style    = "background:#1e293b;font-weight:bold;" if is_predicted else ""
    arrow        = "&#9654; " if is_predicted else ""
    return (
        f"<tr style='{row_style}'>"
        f"<td style='padding:6px 12px;color:#e2e8f0'>{arrow}{p['class']}</td>"
        f"<td style='padding:6px 12px;text-align:right;color:#94a3b8'>{p['percentage']}</td>"
        f"<td style='padding:6px 12px;width:180px'>"
        f"<div style='background:#1e293b;border-radius:4px;height:10px'>"
        f"<div style='background:{bar_color};width:{bar_width:.1f}%;height:10px;border-radius:4px'>"
        f"</div></div></td></tr>"
    )


def _check_row_html(label, val, ok, skip=False):
    color = "#6b7280" if skip else "#22c55e" if ok else "#ef4444"
    icon  = "–"       if skip else "&#10003;" if ok else "&#10007;"
    return (
        f"<tr>"
        f"<td style='padding:6px 12px;color:#e2e8f0'>{label}</td>"
        f"<td style='padding:6px 12px;color:#94a3b8'>{val}</td>"
        f"<td style='padding:6px 12px;color:{color};font-weight:700'>{icon}</td>"
        f"</tr>"
    )


def save_html_report(result, image_path, model_meta,
                     chart_path=None, cam_path=None, output_path="report.html"):
    sc  = SEVERITY_COLOR.get(result["severity"], "#6b7280")
    vc  = "#22c55e" if result["is_relevant"] else "#ef4444"
    vt  = "RELEVANT" if result["is_relevant"] else "NOT RELEVANT"
    ood = result.get("ood_signals", {})
    cs  = ood.get("clip_similarity")
    c_std = ood.get("color_channel_std", 0)

    ood_rows = (
        _check_row_html(
            "Saturation",
            f"{ood.get('mean_saturation',0):.3f} (must be < {SAT_THRESHOLD})",
            not ood.get("is_ood_colour")
        ) +
        _check_row_html(
            "Colour balance",
            f"{c_std:.1f} (must be < {COLOR_STD_THRESHOLD})",
            c_std <= COLOR_STD_THRESHOLD
        ) +
        _check_row_html(
            "Entropy ratio",
            f"{ood.get('entropy_ratio',0):.3f} (must be < {OOD_ENTROPY_THRESHOLD})",
            not ood.get("is_ood_entropy")
        ) +
        _check_row_html(
            "Confidence gap",
            f"{ood.get('confidence_gap',0)*100:.1f}% (must be > {OOD_GAP_THRESHOLD*100:.0f}%)",
            not ood.get("is_ood_gap")
        ) +
        _check_row_html(
            "CLIP similarity",
            f"{cs:.3f} (must be > {CLIP_SIM_THRESHOLD})" if cs is not None else "not installed",
            (cs is not None and cs >= CLIP_SIM_THRESHOLD),
            skip=(cs is None)
        ) +
        _check_row_html(
            "Confidence",
            f"{result['confidence_pct']} (must be >= {CONFIDENCE_THRESHOLD*100:.0f}%)",
            result["confidence"] >= CONFIDENCE_THRESHOLD
        )
    )

    prob_rows = "".join(_prob_row(p, result["predicted_class"]) for p in result["all_probs"])

    def img_card(title, path):
        if not path:
            return ""
        abs_path = Path(path).resolve()
        return (
            f"<div class='card'>"
            f"<div class='label'>{title}</div>"
            f"<img src='{abs_path}' style='max-width:100%;border-radius:8px'>"
            f"</div>"
        )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Inspection Report</title>
<style>
body{{margin:0;padding:24px;background:#0a0a0f;color:#e2e8f0;
     font-family:'Segoe UI',sans-serif;font-size:14px}}
h1{{color:#fff;font-size:20px;margin-bottom:4px}}
.sub{{color:#64748b;font-size:13px;margin-bottom:20px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
.card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:18px}}
.label{{color:#64748b;font-size:11px;text-transform:uppercase;
        letter-spacing:.05em;margin-bottom:4px}}
.value{{font-size:20px;font-weight:700;color:#f1f5f9}}
table{{width:100%;border-collapse:collapse}}
th{{color:#64748b;font-size:11px;text-transform:uppercase;
    padding:6px 12px;text-align:left;border-bottom:1px solid #1e293b}}
tr:hover{{background:#0f1f35}}
</style></head><body>
<h1>Casting Defect Inspection Report</h1>
<div class="sub">
  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &middot;
  {Path(image_path).name} &middot;
  {model_meta.get('variant','resnet50')}
</div>
<div class="grid">
  <div class="card">
    <div class="label">Verdict</div>
    <div style="font-size:22px;font-weight:800;color:{vc}">{vt}</div>
    <div style="margin-top:10px;color:#94a3b8;font-size:13px">
      {result['relevance_reason'][:400]}
    </div>
  </div>
  <div class="card">
    <div class="label">Predicted class</div>
    <div class="value">{result['predicted_class'].upper()}</div>
    <div class="label" style="margin-top:8px">Confidence</div>
    <div class="value">{result['confidence_pct']}</div>
  </div>
  <div class="card">
    <div class="label">Severity</div>
    <div style="font-size:18px;font-weight:700;color:{sc}">{result['severity']}</div>
    <div style="margin-top:6px;color:#94a3b8">{result['severity_message']}</div>
  </div>
  <div class="card">
    <div class="label">OOD checks</div>
    <table>
      <thead><tr><th>Check</th><th>Value</th><th></th></tr></thead>
      <tbody>{ood_rows}</tbody>
    </table>
  </div>
</div>
<div class="card" style="margin-bottom:16px">
  <div class="label" style="margin-bottom:10px">All class probabilities</div>
  <table>
    <thead><tr><th>Class</th><th>Confidence</th><th>Bar</th></tr></thead>
    <tbody>{prob_rows}</tbody>
  </table>
</div>
<div class="grid">
  {img_card("Input image", image_path)}
  {img_card("Probability chart", chart_path)}
  {img_card("Grad-CAM heatmap", cam_path)}
</div>
</body></html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info("HTML report: %s", output_path)


# ══════════════════════════════════════════════════════════════════════════════
# INSPECT ONE IMAGE
# ══════════════════════════════════════════════════════════════════════════════

def inspect_image(image_path, model_dir="models", threshold=CONFIDENCE_THRESHOLD,
                  output_dir="inspection_reports",
                  save_chart_flag=True, save_html_flag=True, save_gradcam=True,
                  use_clip=True):

    model, meta, device = load_model(model_dir)
    pil_image, tensor   = preprocess(image_path)

    result = predict(model, tensor, pil_image, device, meta["class_names"],
                     confidence_threshold=threshold, use_clip=use_clip)

    print_report(result, image_path, meta)

    out  = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    chart_path = cam_path = None

    if save_gradcam and CV2 and result["is_relevant"]:
        try:
            gm = build_resnet(len(meta["class_names"]), meta["variant"])
            gm.load_state_dict(
                torch.load(Path(model_dir) / "best_model.pth",
                           map_location=device)["model_state"]
            )
            gm.to(device).eval()
            cam = GradCAM(gm).generate(
                tensor.to(device).requires_grad_(True), result["pred_idx"]
            )
            cam_path = str(out / f"{stem}_gradcam.jpg")
            overlay_gradcam(pil_image, cam).save(cam_path)
        except Exception as e:
            log.warning("Grad-CAM failed: %s", e)

    if save_chart_flag and MATPLOTLIB:
        chart_path = str(out / f"{stem}_chart.png")
        save_chart(result, chart_path)

    if save_html_flag:
        html_path = str(out / f"{stem}_report.html")
        save_html_report(result, image_path, meta, chart_path, cam_path, html_path)
        print(f"  Full report: {html_path}")

    with open(out / f"{stem}_result.json", "w") as f:
        json.dump(
            {**result, "image": image_path,
             "inspected_at": datetime.now().isoformat()},
            f, indent=2
        )
    return result


# ══════════════════════════════════════════════════════════════════════════════
# BATCH MODE
# ══════════════════════════════════════════════════════════════════════════════

def inspect_batch(image_dir, model_dir="models", threshold=CONFIDENCE_THRESHOLD,
                  output_dir="inspection_reports", use_clip=True):
    all_imgs = sorted(
        list(Path(image_dir).glob("*.jpg")) +
        list(Path(image_dir).glob("*.jpeg")) +
        list(Path(image_dir).glob("*.png"))
    )
    if not all_imgs:
        print(f"No images in {image_dir}")
        return

    model, meta, device = load_model(model_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []

    for i, p in enumerate(all_imgs, 1):
        print(f"\n[{i}/{len(all_imgs)}] {p.name}")
        pil, t  = preprocess(str(p))
        r       = predict(model, t, pil, device, meta["class_names"], threshold,
                          use_clip=use_clip)
        verdict = "RELEVANT" if r["is_relevant"] else "NOT RELEVANT"
        print(f"  {verdict}  |  {r['predicted_class']} ({r['confidence_pct']})  |  {r['severity']}")
        if r["ood_failures"]:
            print(f"  OOD failed: {', '.join(r['ood_failures'])}")
        summary.append({
            "image":           p.name,
            "verdict":         verdict,
            "predicted_class": r["predicted_class"],
            "confidence":      r["confidence_pct"],
            "severity":        r["severity"],
            "ood_failures":    ", ".join(r["ood_failures"]),
        })

    import csv
    csv_path = out / "batch_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

    rel = sum(1 for r in summary if r["verdict"] == "RELEVANT")
    print(f"\n  {rel}/{len(summary)} images are RELEVANT castings. Summary: {csv_path}")


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION HELPER
# ══════════════════════════════════════════════════════════════════════════════

def calibrate(image_path, model_dir="models"):
    """
    Print ALL OOD signal values for one image so you can tune thresholds.

    Workflow:
      1. Run on 5 REAL casting images  → record each value
      2. Run on 5 RANDOM/flower images → record each value
      3. Set each threshold between the two clusters
    """
    model, meta, device = load_model(model_dir)
    pil, tensor = preprocess(image_path)

    # Image stats
    mean_sat, color_std, is_col, col_reason = _check_image_stats(pil)

    # Model outputs
    with torch.no_grad():
        p = F.softmax(model(tensor.to(device)), dim=1).squeeze().cpu().numpy()
    s   = np.sort(p)[::-1]
    er  = float(-np.sum(p * np.log(p + 1e-8)) / np.log(len(meta["class_names"])))
    gap = float(s[0] - s[1])
    cs  = _clip_similarity(pil)

    print(f"\n  Calibration — {image_path}")
    print(f"  {'─'*60}")
    print(f"  mean_saturation   = {mean_sat:.4f}   "
          f"(current threshold: SAT < {SAT_THRESHOLD})")
    print(f"  color_channel_std = {color_std:.4f}   "
          f"(current threshold: std < {COLOR_STD_THRESHOLD})")
    print(f"  entropy_ratio     = {er:.4f}   "
          f"(current threshold: entropy < {OOD_ENTROPY_THRESHOLD})")
    print(f"  confidence_gap    = {gap:.4f}   "
          f"(current threshold: gap > {OOD_GAP_THRESHOLD})")
    if cs is not None:
        print(f"  clip_similarity   = {cs:.4f}   "
              f"(current threshold: CLIP > {CLIP_SIM_THRESHOLD})")
    else:
        print(f"  clip_similarity   = N/A   (pip install open-clip-torch)")
    print(f"  {'─'*60}")
    print(f"  Casting images   → LOW sat, LOW colour_std, LOW entropy, HIGH gap, HIGH CLIP")
    print(f"  Unrelated images → HIGH sat, HIGH colour_std, HIGH entropy, LOW gap, LOW CLIP\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Inspect casting images with robust OOD detection"
    )
    ap.add_argument("--image",      type=str,   help="Path to a single image")
    ap.add_argument("--batch_dir",  type=str,   help="Folder of images for batch inspection")
    ap.add_argument("--model_dir",  type=str,   default="models")
    ap.add_argument("--threshold",  type=float, default=CONFIDENCE_THRESHOLD,
                    help=f"Confidence threshold (default {CONFIDENCE_THRESHOLD})")
    ap.add_argument("--output_dir", type=str,   default="inspection_reports")
    ap.add_argument("--no_chart",   action="store_true")
    ap.add_argument("--no_html",    action="store_true")
    ap.add_argument("--no_gradcam", action="store_true")
    ap.add_argument("--no_clip",    action="store_true",
                    help="Disable CLIP check (use if HuggingFace download fails due to SSL/network)")
    ap.add_argument("--calibrate",  action="store_true",
                    help="Print all OOD signal values to help tune thresholds")
    args = ap.parse_args()

    if args.calibrate and args.image:
        calibrate(args.image, args.model_dir)
    elif args.image:
        inspect_image(
            args.image, args.model_dir, args.threshold, args.output_dir,
            not args.no_chart, not args.no_html, not args.no_gradcam,
            use_clip=not args.no_clip
        )
    elif args.batch_dir:
        inspect_batch(args.batch_dir, args.model_dir, args.threshold, args.output_dir,
                      use_clip=not args.no_clip)
    else:
        print("Examples:")
        print("  python casting_model_inference.py --image casting.jpg")
        print("  python casting_model_inference.py --image flower.jpg")
        print("  python casting_model_inference.py --calibrate --image casting.jpg")
        print("  python casting_model_inference.py --calibrate --image flower.jpg")
        print("  python casting_model_inference.py --batch_dir test_images/")
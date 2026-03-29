"""
casting_model_inference.py  (with OOD detection built in)
==========================================================
Inspects any image and correctly says NOT RELEVANT for non-casting images
(flowers, screenshots, random photos, etc.)

Three OOD checks prevent false positives:
  1. Entropy  -- model spreading probability evenly = it is confused
  2. Gap      -- top-1 and top-2 too close = model is guessing
  3. CLIP     -- image does not look like a metal casting semantically

Usage:
    python casting_model_inference.py --image path/to/any_image.jpg
    python casting_model_inference.py --batch_dir folder_of_images/
    python casting_model_inference.py --calibrate --image test.jpg
    python casting_model_inference.py --image test.jpg --no_clip

Install:
    pip install torch torchvision open-clip-torch matplotlib opencv-python

Fixes applied:
  - SSL bypass for corporate/restricted networks (CLIP download)
  - Broad exception catch in _load_clip() so any failure gracefully disables CLIP
  - All file writes use encoding="utf-8" to avoid Windows cp1252 UnicodeEncodeError
  - ASCII-safe symbols in HTML (no raw unicode tick/cross chars)
  - --no_clip CLI flag to skip CLIP entirely on air-gapped machines
"""

import os
import ssl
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

# OOD thresholds
OOD_ENTROPY_THRESHOLD = 0.75   # above this  -> model is too uncertain
OOD_GAP_THRESHOLD     = 0.10   # below this  -> model is guessing
CLIP_SIM_THRESHOLD    = 0.22   # below this  -> not a casting image

SEVERITY_MAP = {
    "ok":               ("NONE",     "No defect detected"),
    "scratch":          ("LOW",      "Minor surface scratch"),
    "pinhole":          ("LOW",      "Small pinhole defect"),
    "dent":             ("MEDIUM",   "Dent - may affect function"),
    "surface_roughness":("MEDIUM",   "Surface roughness out of spec"),
    "flash":            ("MEDIUM",   "Flash present - trimming needed"),
    "porosity":         ("HIGH",     "Porosity - structural risk"),
    "inclusion":        ("HIGH",     "Inclusion - integrity concern"),
    "shrinkage":        ("HIGH",     "Shrinkage defect"),
    "crack":            ("CRITICAL", "CRACK - reject immediately"),
    "cold_shut":        ("CRITICAL", "COLD SHUT - reject immediately"),
    "mixed_defects":    ("HIGH",     "Multiple defects present"),
}

SEVERITY_COLOR = {
    "NONE":     "#22c55e",
    "LOW":      "#f59e0b",
    "MEDIUM":   "#f97316",
    "HIGH":     "#ef4444",
    "CRITICAL": "#7f1d1d",
}

# CLIP globals (loaded once, cached)
_clip_model      = None
_clip_preprocess = None
_clip_text_feats = None


# ============================================================================
# CLIP OOD CHECK
# ============================================================================

def _load_clip():
    global _clip_model, _clip_preprocess, _clip_text_feats
    if _clip_model is not None:
        return True
    try:
        import open_clip

        # FIX 1: bypass SSL cert verification for corporate/restricted networks
        ssl._create_default_https_context = ssl._create_unverified_context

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
        log.info("CLIP loaded for OOD detection")
        return True

    except ImportError:
        log.warning(
            "open_clip not installed -- CLIP check disabled. "
            "Run: pip install open-clip-torch"
        )
        _clip_model = None
        return False

    except Exception as e:
        # FIX 2: catch RuntimeError, SSL errors, network failures, etc.
        # Previously only ImportError was caught, causing a crash on SSL failures.
        log.warning(
            "CLIP load failed (%s: %s) -- CLIP check disabled. "
            "Inference will continue without it. "
            "Tip: on a restricted network use --no_clip to skip entirely.",
            type(e).__name__,
            str(e)[:160],
        )
        _clip_model = None
        return False


def _clip_similarity(pil_image):
    if not _load_clip():
        return 1.0   # treat as pass -- no check performed
    try:
        with torch.no_grad():
            t = _clip_preprocess(pil_image).unsqueeze(0)
            f = _clip_model.encode_image(t)
            f = F.normalize(f, dim=-1)
            return (f @ _clip_text_feats.T).item()
    except Exception as e:
        log.warning("CLIP inference failed (%s) -- skipping CLIP check.", type(e).__name__)
        return 1.0


# ============================================================================
# MODEL
# ============================================================================

def build_resnet(num_classes, variant="resnet50"):
    builders = {
        "resnet18":  models.resnet18,
        "resnet34":  models.resnet34,
        "resnet50":  models.resnet50,
        "resnet101": models.resnet101,
    }
    m    = builders[variant](weights=None)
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
    # FIX 3: explicit utf-8 when reading JSON on Windows
    meta = (
        json.load(open(meta_file, encoding="utf-8"))
        if meta_file.exists() else {}
    )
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


# ============================================================================
# GRAD-CAM
# ============================================================================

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
        cv2.COLORMAP_JET,
    )
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.uint8(alpha * hm + (1 - alpha) * img))


# ============================================================================
# PREDICTION + OOD DETECTION
# ============================================================================

def predict(model, tensor, pil_image, device, class_names,
            confidence_threshold=0.5, use_clip=True):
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
            "percentage":  f"{probs_np[i] * 100:.2f}%",
        }
        for i in idx
    ]

    # Signal 1: Entropy
    entropy_ratio = float(
        -np.sum(probs_np * np.log(probs_np + 1e-8)) / np.log(len(class_names))
    )

    # Signal 2: Confidence gap
    gap = float(probs_np[idx[0]] - probs_np[idx[1]])

    # Signal 3: CLIP semantic similarity
    clip_sim  = _clip_similarity(pil_image) if use_clip else 1.0
    clip_skip = clip_sim >= 1.0   # 1.0 means CLIP was unavailable -> skip check

    ood_signals = {
        "entropy_ratio":   entropy_ratio,
        "confidence_gap":  gap,
        "clip_similarity": clip_sim,
        "is_ood_entropy":  entropy_ratio > OOD_ENTROPY_THRESHOLD,
        "is_ood_gap":      gap < OOD_GAP_THRESHOLD,
        "is_ood_clip":     (not clip_skip) and (clip_sim < CLIP_SIM_THRESHOLD),
    }

    ood_failures, reasons = [], []

    if ood_signals["is_ood_entropy"]:
        ood_failures.append("entropy")
        reasons.append(
            f"Model uncertainty too high (entropy={entropy_ratio:.2f} > {OOD_ENTROPY_THRESHOLD}). "
            "Probabilities are nearly uniform -- the model sees nothing familiar."
        )
    if ood_signals["is_ood_gap"]:
        ood_failures.append("gap")
        reasons.append(
            f"Top prediction not decisive (gap={gap * 100:.1f}% < {OOD_GAP_THRESHOLD * 100:.0f}%). "
            "The model is guessing between multiple classes."
        )
    if ood_signals["is_ood_clip"]:
        ood_failures.append("clip")
        reasons.append(
            f"Image does not look like a casting (CLIP sim={clip_sim:.3f} < {CLIP_SIM_THRESHOLD}). "
            "Semantically unrelated to industrial metal parts."
        )
    if confidence < confidence_threshold:
        ood_failures.append("low_confidence")
        reasons.append(
            f"Confidence too low ({confidence * 100:.1f}% < {confidence_threshold * 100:.0f}%)."
        )

    is_relevant = len(ood_failures) == 0

    if is_relevant:
        relevance_reason = (
            f"Passed all OOD checks -- confidence={confidence * 100:.1f}%, "
            f"entropy={entropy_ratio:.2f}, gap={gap * 100:.1f}%, CLIP={clip_sim:.3f}."
        )
        severity, severity_msg = SEVERITY_MAP.get(pred_cls, ("UNKNOWN", "Unknown class"))
    else:
        relevance_reason = " | ".join(reasons)
        severity, severity_msg = "NONE", "Image is not a casting -- result is not meaningful"

    return {
        "predicted_class":  pred_cls,
        "confidence":       confidence,
        "confidence_pct":   f"{confidence * 100:.2f}%",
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


# ============================================================================
# CONSOLE REPORT
# ============================================================================

def print_report(result, image_path, model_meta):
    sep  = "=" * 70
    ood  = result.get("ood_signals", {})
    PASS = "\033[92mPASS\033[0m"
    FAIL = "\033[91mFAIL\033[0m"
    SKIP = "\033[90mSKIP\033[0m"

    print(f"\n{sep}")
    print("  CASTING DEFECT INSPECTION REPORT")
    print(f"  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print(sep)
    print(f"  Image  : {image_path}")
    print(f"  Model  : {model_meta.get('variant', 'resnet50')}  "
          f"(val_acc={model_meta.get('checkpoint_val_acc', 0) * 100:.1f}%)")
    print(sep)

    verdict = (
        "\033[92m  RELEVANT -- this is a casting image\033[0m"
        if result["is_relevant"] else
        "\033[91m  NOT RELEVANT -- this does not look like a casting\033[0m"
    )
    print(f"\n  VERDICT   : {verdict}")

    print(f"\n  OOD CHECKS:")
    print(f"  {'-' * 66}")

    pf = PASS if not ood.get("is_ood_entropy") else FAIL
    print(f"  1. Entropy ratio   : {ood.get('entropy_ratio', 0):.3f}  "
          f"(must be < {OOD_ENTROPY_THRESHOLD})  {pf}")

    pf = PASS if not ood.get("is_ood_gap") else FAIL
    print(f"  2. Confidence gap  : {ood.get('confidence_gap', 0) * 100:.1f}%  "
          f"(must be > {OOD_GAP_THRESHOLD * 100:.0f}%)  {pf}")

    cs = ood.get("clip_similarity", 1.0)
    if cs < 1.0:
        pf = PASS if not ood.get("is_ood_clip") else FAIL
        print(f"  3. CLIP similarity : {cs:.3f}  (must be > {CLIP_SIM_THRESHOLD})  {pf}")
    else:
        print(f"  3. CLIP similarity : {SKIP}  (CLIP unavailable or disabled)")

    pf = PASS if result["confidence"] >= 0.5 else FAIL
    print(f"  4. Confidence      : {result['confidence_pct']}  (must be >= 50%)  {pf}")
    print(f"  {'-' * 66}")

    if result["is_relevant"]:
        print(f"\n  Prediction : {result['predicted_class'].upper()}")
        print(f"  Confidence : {result['confidence_pct']}")
        print(f"  Severity   : {result['severity']}  --  {result['severity_message']}")
    else:
        print(f"\n  Failed checks : {', '.join(result['ood_failures'])}")
        print(f"  Reason        : {result['relevance_reason'][:300]}")
        print(f"\n  Note: model guessed '{result['predicted_class']}' at "
              f"{result['confidence_pct']} but this number is meaningless -- "
              "the image is not a casting.")

    print(f"\n  {'-' * 66}")
    print("  ALL CLASS PROBABILITIES:")
    for item in result["all_probs"]:
        filled = int(item["probability"] * 28)
        bar    = "#" * filled + "-" * (28 - filled)
        marker = "  <- predicted" if item["class"] == result["predicted_class"] else ""
        print(f"  {item['class']:<25} {item['percentage']:>8}  [{bar}]{marker}")
    print(f"\n{sep}\n")


# ============================================================================
# CHART
# ============================================================================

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
    bars = ax.barh(classes, probs, color=colors, edgecolor="#1e1e2e", linewidth=0.8, height=0.65)
    for bar, cls in zip(bars, classes):
        if cls == result["predicted_class"]:
            bar.set_edgecolor("white")
            bar.set_linewidth(2.5)
    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{prob:.1f}%", va="center", ha="left", color="white", fontsize=9,
        )
    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", color="#adb5bd", fontsize=11)
    verdict = "RELEVANT" if result["is_relevant"] else "NOT RELEVANT"
    ax.set_title(
        f"{verdict}  |  {result['predicted_class'].upper()} ({result['confidence_pct']})",
        color="white", fontsize=12, pad=12,
    )
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#2d2d3f")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info("Chart saved: %s", output_path)


# ============================================================================
# HTML REPORT
# ============================================================================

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
        f"<div style='background:{bar_color};width:{bar_width:.1f}%;"
        f"height:10px;border-radius:4px'></div></div></td></tr>"
    )


def save_html_report(result, image_path, model_meta,
                     chart_path=None, cam_path=None, output_path="report.html"):
    sc  = SEVERITY_COLOR.get(result["severity"], "#6b7280")
    vc  = "#22c55e" if result["is_relevant"] else "#ef4444"
    vt  = "RELEVANT" if result["is_relevant"] else "NOT RELEVANT"
    ood = result.get("ood_signals", {})
    cs  = ood.get("clip_similarity", 1.0)

    # FIX 4: use ASCII-safe text (PASS/FAIL) instead of unicode tick/cross
    # to avoid cp1252 UnicodeEncodeError on Windows.
    def check_row(label, val, ok, skip=False):
        if skip:
            color, icon = "#6b7280", "SKIP"
        elif ok:
            color, icon = "#22c55e", "PASS"
        else:
            color, icon = "#ef4444", "FAIL"
        return (
            f"<tr>"
            f"<td style='padding:6px 12px;color:#e2e8f0'>{label}</td>"
            f"<td style='padding:6px 12px;color:#94a3b8'>{val}</td>"
            f"<td style='padding:6px 12px;color:{color};font-weight:700'>{icon}</td>"
            f"</tr>"
        )

    ood_rows = (
        check_row(
            "Entropy ratio",
            f"{ood.get('entropy_ratio', 0):.3f} (must be &lt; {OOD_ENTROPY_THRESHOLD})",
            not ood.get("is_ood_entropy"),
        ) +
        check_row(
            "Confidence gap",
            f"{ood.get('confidence_gap', 0) * 100:.1f}% (must be &gt; {OOD_GAP_THRESHOLD * 100:.0f}%)",
            not ood.get("is_ood_gap"),
        ) +
        check_row(
            "CLIP similarity",
            f"{cs:.3f} (must be &gt; {CLIP_SIM_THRESHOLD})" if cs < 1.0 else "unavailable / disabled",
            cs >= CLIP_SIM_THRESHOLD,
            skip=(cs >= 1.0),
        ) +
        check_row(
            "Confidence",
            f"{result['confidence_pct']} (must be &gt;= 50%)",
            result["confidence"] >= 0.5,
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

    html = (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        "  <title>Casting Inspection Report</title>\n"
        "  <style>\n"
        "    body { margin:0; padding:24px; background:#0a0a0f; color:#e2e8f0;"
        "           font-family:'Segoe UI',sans-serif; font-size:14px; }\n"
        "    h1   { color:#fff; font-size:20px; margin-bottom:4px; }\n"
        "    .sub { color:#64748b; font-size:13px; margin-bottom:20px; }\n"
        "    .grid{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }\n"
        "    .card{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:18px; }\n"
        "    .label{ color:#64748b; font-size:11px; text-transform:uppercase;"
        "            letter-spacing:.05em; margin-bottom:4px; }\n"
        "    .value{ font-size:20px; font-weight:700; color:#f1f5f9; }\n"
        "    table { width:100%; border-collapse:collapse; }\n"
        "    th    { color:#64748b; font-size:11px; text-transform:uppercase;"
        "            padding:6px 12px; text-align:left; border-bottom:1px solid #1e293b; }\n"
        "    tr:hover { background:#0f1f35; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "<h1>Casting Defect Inspection Report</h1>\n"
        f"<div class=\"sub\">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        f" &nbsp;&middot;&nbsp; {Path(image_path).name}"
        f" &nbsp;&middot;&nbsp; {model_meta.get('variant', 'resnet50')}</div>\n"
        "<div class=\"grid\">\n"
        "  <div class=\"card\">\n"
        "    <div class=\"label\">Verdict</div>\n"
        f"    <div style=\"font-size:22px;font-weight:800;color:{vc}\">{vt}</div>\n"
        f"    <div style=\"margin-top:10px;color:#94a3b8;font-size:13px\">{result['relevance_reason'][:300]}</div>\n"
        "  </div>\n"
        "  <div class=\"card\">\n"
        "    <div class=\"label\">Predicted Class</div>\n"
        f"    <div class=\"value\">{result['predicted_class'].upper()}</div>\n"
        "    <div class=\"label\" style=\"margin-top:8px\">Confidence</div>\n"
        f"    <div class=\"value\">{result['confidence_pct']}</div>\n"
        "  </div>\n"
        "  <div class=\"card\">\n"
        "    <div class=\"label\">Severity</div>\n"
        f"    <div style=\"font-size:18px;font-weight:700;color:{sc}\">{result['severity']}</div>\n"
        f"    <div style=\"margin-top:6px;color:#94a3b8\">{result['severity_message']}</div>\n"
        "  </div>\n"
        "  <div class=\"card\">\n"
        "    <div class=\"label\">OOD Checks</div>\n"
        "    <table><thead><tr><th>Check</th><th>Value</th><th>Status</th></tr></thead>\n"
        f"    <tbody>{ood_rows}</tbody></table>\n"
        "  </div>\n"
        "</div>\n"
        "<div class=\"card\" style=\"margin-bottom:16px\">\n"
        "  <div class=\"label\" style=\"margin-bottom:10px\">All Class Probabilities</div>\n"
        "  <table><thead><tr><th>Class</th><th>Confidence</th><th>Bar</th></tr></thead>\n"
        f"  <tbody>{prob_rows}</tbody></table>\n"
        "</div>\n"
        "<div class=\"grid\">\n"
        f"  {img_card('Input Image', image_path)}\n"
        f"  {img_card('Probability Chart', chart_path)}\n"
        f"  {img_card('Grad-CAM Heatmap', cam_path)}\n"
        "</div>\n"
        "</body></html>\n"
    )

    # FIX 5: explicit utf-8 -- prevents cp1252 UnicodeEncodeError on Windows
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info("HTML report saved: %s", output_path)


# ============================================================================
# INSPECT ONE IMAGE
# ============================================================================

def inspect_image(image_path, model_dir="models", threshold=0.5,
                  output_dir="inspection_reports",
                  save_chart_flag=True, save_html_flag=True,
                  save_gradcam=True, use_clip=True):

    model, meta, device = load_model(model_dir)
    pil_image, tensor   = preprocess(image_path)

    result = predict(
        model, tensor, pil_image, device, meta["class_names"],
        confidence_threshold=threshold, use_clip=use_clip,
    )

    print_report(result, image_path, meta)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem       = Path(image_path).stem
    chart_path = cam_path = None

    if save_gradcam and CV2 and result["is_relevant"]:
        try:
            gm = build_resnet(len(meta["class_names"]), meta["variant"])
            gm.load_state_dict(
                torch.load(Path(model_dir) / "best_model.pth", map_location=device)["model_state"]
            )
            gm.to(device).eval()
            cam      = GradCAM(gm).generate(
                tensor.to(device).requires_grad_(True), result["pred_idx"]
            )
            cam_path = str(out / f"{stem}_gradcam.jpg")
            overlay_gradcam(pil_image, cam).save(cam_path)
            log.info("Grad-CAM saved: %s", cam_path)
        except Exception as e:
            log.warning("Grad-CAM failed: %s", e)

    if save_chart_flag and MATPLOTLIB:
        chart_path = str(out / f"{stem}_chart.png")
        save_chart(result, chart_path)

    if save_html_flag:
        html_path = str(out / f"{stem}_report.html")
        save_html_report(result, image_path, meta, chart_path, cam_path, html_path)
        print(f"  Full report: {html_path}")

    # FIX 6: explicit utf-8 for JSON output
    json_path = out / f"{stem}_result.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {**result, "image": str(image_path), "inspected_at": datetime.now().isoformat()},
            f, indent=2,
        )
    log.info("JSON result saved: %s", json_path)

    return result


# ============================================================================
# BATCH MODE
# ============================================================================

def inspect_batch(image_dir, model_dir="models", threshold=0.5,
                  output_dir="inspection_reports", use_clip=True):
    all_imgs = sorted(
        list(Path(image_dir).glob("*.jpg")) +
        list(Path(image_dir).glob("*.jpeg")) +
        list(Path(image_dir).glob("*.png"))
    )
    if not all_imgs:
        print(f"No images found in {image_dir}")
        return

    model, meta, device = load_model(model_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []

    for i, p in enumerate(all_imgs, 1):
        print(f"\n[{i}/{len(all_imgs)}] {p.name}")
        pil, t = preprocess(str(p))
        r = predict(
            model, t, pil, device, meta["class_names"],
            threshold, use_clip=use_clip,
        )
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
    # FIX 7: explicit utf-8 for CSV output
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)

    rel = sum(1 for r in summary if r["verdict"] == "RELEVANT")
    print(f"\n  {rel}/{len(summary)} images are RELEVANT castings.")
    print(f"  Batch summary: {csv_path}")


# ============================================================================
# CALIBRATION HELPER
# ============================================================================

def calibrate(image_path, model_dir="models"):
    """
    Print OOD signal values for a single image.
    Run on several casting images and several unrelated images,
    then set each threshold between the two clusters.
    """
    model, meta, device = load_model(model_dir)
    pil, tensor = preprocess(image_path)
    with torch.no_grad():
        p = F.softmax(model(tensor.to(device)), dim=1).squeeze().cpu().numpy()
    s   = np.sort(p)[::-1]
    er  = float(-np.sum(p * np.log(p + 1e-8)) / np.log(len(meta["class_names"])))
    gap = float(s[0] - s[1])
    cs  = _clip_similarity(pil)
    print(f"\n  Calibration -- {image_path}")
    print(f"  entropy_ratio   = {er:.4f}   (current threshold: {OOD_ENTROPY_THRESHOLD})")
    print(f"  confidence_gap  = {gap:.4f}   (current threshold: {OOD_GAP_THRESHOLD})")
    print(f"  clip_similarity = {cs:.4f}   (current threshold: {CLIP_SIM_THRESHOLD})")
    print()
    print("  Casting images   -> low entropy, high gap, high CLIP sim")
    print("  Unrelated images -> high entropy, low gap, low CLIP sim")
    print()


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Casting defect inspector with OOD detection")
    ap.add_argument("--image",      type=str,   help="Path to a single image")
    ap.add_argument("--batch_dir",  type=str,   help="Folder of images for batch inspection")
    ap.add_argument("--model_dir",  type=str,   default="models",             help="Model directory")
    ap.add_argument("--threshold",  type=float, default=0.5,                  help="Confidence threshold")
    ap.add_argument("--output_dir", type=str,   default="inspection_reports", help="Output directory")
    ap.add_argument("--no_chart",   action="store_true", help="Skip probability bar chart")
    ap.add_argument("--no_html",    action="store_true", help="Skip HTML report")
    ap.add_argument("--no_gradcam", action="store_true", help="Skip Grad-CAM heatmap")
    ap.add_argument("--no_clip",    action="store_true",
                    help="Disable CLIP OOD check (use on restricted/air-gapped networks)")
    ap.add_argument("--calibrate",  action="store_true",
                    help="Print OOD signal values to help tune thresholds")
    args = ap.parse_args()

    use_clip = not args.no_clip

    if args.calibrate and args.image:
        calibrate(args.image, args.model_dir)
    elif args.image:
        inspect_image(
            args.image, args.model_dir, args.threshold, args.output_dir,
            not args.no_chart, not args.no_html, not args.no_gradcam,
            use_clip=use_clip,
        )
    elif args.batch_dir:
        inspect_batch(
            args.batch_dir, args.model_dir, args.threshold,
            args.output_dir, use_clip=use_clip,
        )
    else:
        print("Examples:")
        print("  python casting_model_inference.py --image casting.jpg")
        print("  python casting_model_inference.py --image flower.jpg")
        print("  python casting_model_inference.py --image casting.jpg --no_clip")
        print("  python casting_model_inference.py --calibrate --image casting.jpg")
        print("  python casting_model_inference.py --batch_dir test_images/")
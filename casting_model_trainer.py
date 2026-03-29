"""
casting_model_trainer.py
========================
ResNet-based casting defect classifier — Training Module.

Integrates directly with run_complete_pipeline.py output structure.
Trains whenever new images are added to the dataset.

Classes handled (12 + OK):
    ok, scratch, crack, porosity, pinhole, inclusion,
    shrinkage, surface_roughness, dent, cold_shut, flash, mixed_defects

Usage:
    python casting_model_trainer.py
    python casting_model_trainer.py --dataset output/defect_dataset --epochs 30
"""

import os
import json
import argparse
import logging
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

# ─── Optional: nice progress bars ─────────────────────────────────────────────
try:
    from tqdm import tqdm
    TQDM = True
except ImportError:
    TQDM = False
    print("Tip: pip install tqdm for progress bars")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
DEFECT_CLASSES = [
    "ok", "scratch", "crack", "porosity", "pinhole", "inclusion",
    "shrinkage", "surface_roughness", "dent", "cold_shut", "flash", "mixed_defects"
]

IMAGE_SIZE   = 224          # ResNet standard input
MEAN         = [0.485, 0.456, 0.406]   # ImageNet stats
STD          = [0.229, 0.224, 0.225]


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

def build_transforms(augment: bool = True):
    """Return train / validation transforms."""

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]) if augment else transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    return train_tf, val_tf


def load_datasets(dataset_dir: str, val_split: float = 0.2):
    """
    Load ImageFolder dataset from output/defect_dataset structure.
    Returns train_loader, val_loader, class_names, class_weights.
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_dir}\n"
            "Run run_complete_pipeline.py first to generate images."
        )

    train_tf, val_tf = build_transforms(augment=True)

    # Full dataset (no transform yet — we'll split first)
    full_dataset = datasets.ImageFolder(root=str(dataset_path))
    class_names  = full_dataset.classes

    log.info("Classes found: %s", class_names)
    log.info("Total images : %d", len(full_dataset))

    # Train / Val split
    n_total = len(full_dataset)
    n_val   = int(n_total * val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val], generator=generator
    )

    # Apply transforms via wrapper
    train_ds = TransformSubset(train_subset, train_tf)
    val_ds   = TransformSubset(val_subset,   val_tf)

    # Weighted sampler to handle class imbalance
    class_counts = np.array([
        sum(1 for _, lbl in full_dataset.samples if lbl == i)
        for i in range(len(class_names))
    ])
    class_weights = 1.0 / np.maximum(class_counts, 1)

    sample_weights = torch.tensor(
        [class_weights[full_dataset.targets[i]] for i in train_subset.indices],
        dtype=torch.float
    )
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds),
                                    replacement=True)

    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False,
                              num_workers=4, pin_memory=True)

    log.info("Train: %d | Val: %d", len(train_ds), len(val_ds))

    # Per-class loss weights (inverse frequency)
    loss_weights = torch.tensor(class_weights / class_weights.sum(),
                                dtype=torch.float)

    return train_loader, val_loader, class_names, loss_weights


class TransformSubset(torch.utils.data.Dataset):
    """Applies a transform to a Subset of an ImageFolder dataset."""

    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        # img is a PIL image from ImageFolder
        if self.transform:
            img = self.transform(img)
        return img, label


# ══════════════════════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════════════════════

def build_resnet(num_classes: int, variant: str = "resnet50",
                 pretrained: bool = True) -> nn.Module:
    """
    Build a ResNet model fine-tuned for casting defect classification.

    Args:
        num_classes : number of defect classes (including OK)
        variant     : 'resnet18' | 'resnet34' | 'resnet50' | 'resnet101'
        pretrained  : use ImageNet pre-trained weights
    """
    weights_map = {
        "resnet18" : models.ResNet18_Weights.DEFAULT,
        "resnet34" : models.ResNet34_Weights.DEFAULT,
        "resnet50" : models.ResNet50_Weights.DEFAULT,
        "resnet101": models.ResNet101_Weights.DEFAULT,
    }
    builder_map = {
        "resnet18" : models.resnet18,
        "resnet34" : models.resnet34,
        "resnet50" : models.resnet50,
        "resnet101": models.resnet101,
    }

    if variant not in builder_map:
        raise ValueError(f"Unknown variant: {variant}. "
                         f"Choose from {list(builder_map.keys())}")

    weights = weights_map[variant] if pretrained else None
    model   = builder_map[variant](weights=weights)

    # ── Custom classification head ─────────────────────────────────────────
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, num_classes),
    )

    # ── Freeze backbone, train only head initially ─────────────────────────
    for name, param in model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False

    log.info("Built %s | Head: %d → 512 → 256 → %d", variant, in_features, num_classes)
    return model


def unfreeze_backbone(model: nn.Module, layers_to_unfreeze: int = 2):
    """
    Gradually unfreeze the last N layer groups for fine-tuning.
    Call after initial warm-up training.
    """
    children = list(model.named_children())
    # ResNet layer groups: layer1, layer2, layer3, layer4
    target_layers = [f"layer{4 - i}" for i in range(layers_to_unfreeze)]

    unfrozen = 0
    for name, module in model.named_children():
        if name in target_layers:
            for param in module.parameters():
                param.requires_grad = True
                unfrozen += 1

    log.info("Unfrozen %d parameters in layers: %s", unfrozen, target_layers)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    """Stop training if validation loss doesn't improve for `patience` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = float("inf")
        self.counter    = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = total = 0

    iterator = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False) \
               if TQDM else loader

    for imgs, labels in iterator:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = total = 0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss    = criterion(outputs, labels)

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, all_preds, all_labels


def train(
    dataset_dir:   str  = "output/defect_dataset",
    model_dir:     str  = "models",
    variant:       str  = "resnet50",
    epochs:        int  = 40,
    warmup_epochs: int  = 5,
    lr:            float = 1e-3,
    fine_tune_lr:  float = 1e-4,
    val_split:     float = 0.2,
):
    """
    Full training loop with:
      - Phase 1: Warm-up (frozen backbone, train head only)
      - Phase 2: Fine-tune (unfreeze last 2 ResNet layer groups)
      - Early stopping
      - Best model checkpoint
      - Training history JSON
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader, val_loader, class_names, loss_weights = \
        load_datasets(dataset_dir, val_split)

    num_classes = len(class_names)
    loss_weights = loss_weights.to(device)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_resnet(num_classes, variant=variant).to(device)

    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=warmup_epochs)
    stopper   = EarlyStopping(patience=8)

    # ── Output dirs ───────────────────────────────────────────────────────
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    best_ckpt  = model_path / "best_model.pth"
    final_ckpt = model_path / "final_model.pth"

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    phase = 1

    print("\n" + "=" * 70)
    print(f"  TRAINING  {variant.upper()}  |  Classes: {num_classes}  |  Device: {device}")
    print("=" * 70)
    print(f"  {'Epoch':<8}{'Phase':<10}{'Train Loss':<14}{'Train Acc':<14}"
          f"{'Val Loss':<14}{'Val Acc':<12}{'Note'}")
    print("-" * 70)

    for epoch in range(1, epochs + 1):

        # ── Phase transition: start fine-tuning after warm-up ─────────────
        if epoch == warmup_epochs + 1 and phase == 1:
            phase = 2
            unfreeze_backbone(model, layers_to_unfreeze=2)
            # Lower LR for fine-tuning
            for pg in optimizer.param_groups:
                pg["lr"] = fine_tune_lr
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
            log.info("Switched to fine-tune phase (lr=%.1e)", fine_tune_lr)

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc, preds, labels_ = validate(
            model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        note = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "class_names": class_names,
                "variant":     variant,
                "val_acc":     val_acc,
            }, best_ckpt)
            note = "★ best"

        print(f"  {epoch:<8}{phase:<10}{train_loss:<14.4f}{train_acc*100:<14.2f}"
              f"{val_loss:<14.4f}{val_acc*100:<12.2f}{note}")

        if stopper.step(val_loss):
            print(f"\n  Early stopping at epoch {epoch}.")
            break

    # ── Save final model ───────────────────────────────────────────────────
    torch.save({
        "epoch":       epoch,
        "model_state": model.state_dict(),
        "class_names": class_names,
        "variant":     variant,
        "val_acc":     val_acc,
    }, final_ckpt)

    # ── Save metadata ──────────────────────────────────────────────────────
    meta = {
        "variant":      variant,
        "num_classes":  num_classes,
        "class_names":  class_names,
        "image_size":   IMAGE_SIZE,
        "mean":         MEAN,
        "std":          STD,
        "best_val_acc": best_val_acc,
        "epochs_trained": epoch,
        "trained_at":   datetime.now().isoformat(),
        "dataset_dir":  dataset_dir,
    }
    with open(model_path / "model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(model_path / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  TRAINING COMPLETE — Best Val Acc: {best_val_acc * 100:.2f}%")
    print(f"  Best model : {best_ckpt}")
    print(f"  Metadata   : {model_path / 'model_metadata.json'}")
    print("=" * 70)

    return str(best_ckpt), meta


# ══════════════════════════════════════════════════════════════════════════════
# INCREMENTAL TRAINING  (call when new images arrive)
# ══════════════════════════════════════════════════════════════════════════════

def retrain_on_new_data(
    dataset_dir: str = "output/defect_dataset",
    model_dir:   str = "models",
    epochs:      int = 15,
):
    """
    Load the best saved checkpoint and continue training on updated dataset.
    Call this whenever your augmentation pipeline generates new images.
    """
    best_ckpt = Path(model_dir) / "best_model.pth"
    if not best_ckpt.exists():
        log.info("No existing model found — running full training.")
        return train(dataset_dir=dataset_dir, model_dir=model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint  = torch.load(best_ckpt, map_location=device)
    class_names = checkpoint["class_names"]
    variant     = checkpoint.get("variant", "resnet50")

    log.info("Resuming from checkpoint (val_acc=%.2f%%, epoch=%d)",
             checkpoint["val_acc"] * 100, checkpoint["epoch"])

    model = build_resnet(len(class_names), variant=variant)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    # Unfreeze everything for continued training
    for param in model.parameters():
        param.requires_grad = True

    train_loader, val_loader, _, loss_weights = \
        load_datasets(dataset_dir, val_split=0.2)

    criterion = nn.CrossEntropyLoss(weight=loss_weights.to(device),
                                    label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    stopper   = EarlyStopping(patience=5)

    best_val_acc = checkpoint["val_acc"]
    best_ckpt_path = Path(model_dir) / "best_model.pth"

    print(f"\n  Re-training for up to {epochs} epochs on updated dataset...")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device)
        scheduler.step()

        print(f"  Epoch {epoch:02d} | train_loss={train_loss:.4f} "
              f"train_acc={train_acc*100:.2f}% | "
              f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "class_names": class_names,
                "variant":     variant,
                "val_acc":     val_acc,
            }, best_ckpt_path)
            print(f"  ★ New best: {val_acc*100:.2f}%")

        if stopper.step(val_loss):
            print(f"  Early stopping at epoch {epoch}.")
            break

    print(f"\n  Re-training complete. Best val acc: {best_val_acc*100:.2f}%")
    return str(best_ckpt_path)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet casting defect classifier")
    parser.add_argument("--dataset",        default="output/defect_dataset",
                        help="Path to defect dataset folder")
    parser.add_argument("--model_dir",      default="models",
                        help="Where to save model checkpoints")
    parser.add_argument("--variant",        default="resnet50",
                        choices=["resnet18", "resnet34", "resnet50", "resnet101"],
                        help="ResNet variant")
    parser.add_argument("--epochs",         type=int, default=40)
    parser.add_argument("--warmup_epochs",  type=int, default=5)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--retrain",        action="store_true",
                        help="Continue from existing checkpoint (for new data)")
    args = parser.parse_args()

    if args.retrain:
        retrain_on_new_data(
            dataset_dir=args.dataset,
            model_dir=args.model_dir,
            epochs=args.epochs,
        )
    else:
        train(
            dataset_dir=args.dataset,
            model_dir=args.model_dir,
            variant=args.variant,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            lr=args.lr,
        )
"""
Demo Visualization
Creates visual grids and comparison images for the casting defect dataset
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import random

from casting_defect_augmentation import CastingDefectGenerator, DatasetAugmentor
import albumentations as A


def create_defect_samples(image_path: str, output_dir: str = "visualizations/defect_samples"):
    """
    Create a grid showing all defect types applied to a single image

    Args:
        image_path: Path to a source OK casting image
        output_dir: Directory to save output images
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"  ✗ Could not load image: {image_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gen = CastingDefectGenerator()

    defect_map = {
        'Original (OK)':      img_rgb,
        'Scratch':            cv2.cvtColor(gen.add_scratch(img), cv2.COLOR_BGR2RGB),
        'Crack':              cv2.cvtColor(gen.add_crack(img), cv2.COLOR_BGR2RGB),
        'Porosity':           cv2.cvtColor(gen.add_porosity(img), cv2.COLOR_BGR2RGB),
        'Pinhole':            cv2.cvtColor(gen.add_pinhole(img), cv2.COLOR_BGR2RGB),
        'Inclusion':          cv2.cvtColor(gen.add_inclusion(img), cv2.COLOR_BGR2RGB),
        'Shrinkage Cavity':   cv2.cvtColor(gen.add_shrinkage_cavity(img), cv2.COLOR_BGR2RGB),
        'Surface Roughness':  cv2.cvtColor(gen.add_surface_roughness(img), cv2.COLOR_BGR2RGB),
        'Dent':               cv2.cvtColor(gen.add_dent(img), cv2.COLOR_BGR2RGB),
        'Cold Shut':          cv2.cvtColor(gen.add_cold_shut(img), cv2.COLOR_BGR2RGB),
        'Flash':              cv2.cvtColor(gen.add_flash(img), cv2.COLOR_BGR2RGB),
        'Mixed Defects':      cv2.cvtColor(
                                  gen.add_crack(gen.add_scratch(gen.add_porosity(img))),
                                  cv2.COLOR_BGR2RGB),
    }

    cols = 4
    rows = (len(defect_map) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    fig.suptitle('All Defect Types — Casting Defect Dataset', fontsize=16,
                 fontweight='bold', y=1.01)
    fig.patch.set_facecolor('#F4F6FA')

    axes_flat = axes.flatten()

    for idx, (title, defect_img) in enumerate(defect_map.items()):
        ax = axes_flat[idx]
        ax.imshow(defect_img)
        color = '#1A6B3C' if title == 'Original (OK)' else '#C0392B'
        ax.set_title(title, fontsize=11, fontweight='bold', color=color, pad=6)
        ax.axis('off')
        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
            spine.set_visible(True)

    # Hide unused axes
    for idx in range(len(defect_map), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    out_path = Path(output_dir) / "all_defect_types.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor='#F4F6FA')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    # Also save individual defect images
    for title, defect_img in defect_map.items():
        fname = title.lower().replace(' ', '_').replace('(', '').replace(')', '') + ".jpg"
        fpath = Path(output_dir) / fname
        cv2.imwrite(str(fpath), cv2.cvtColor(defect_img, cv2.COLOR_RGB2BGR))

    print(f"  ✓ All individual defect images saved to: {output_dir}/")


def create_intensity_comparison(image_path: str, defect_type: str = 'scratch',
                                output_dir: str = "visualizations/intensity_samples"):
    """
    Show a single defect type at multiple intensity levels

    Args:
        image_path: Path to a source OK casting image
        defect_type: Which defect to vary ('scratch', 'crack', 'porosity', etc.)
        output_dir: Directory to save output images
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"  ✗ Could not load image: {image_path}")
        return

    gen = CastingDefectGenerator()

    intensity_levels = {
        'Original': img,
        'Very Light\n(1 defect)':  _apply_n_times(gen, img, defect_type, 1),
        'Light\n(2 defects)':      _apply_n_times(gen, img, defect_type, 2),
        'Medium\n(4 defects)':     _apply_n_times(gen, img, defect_type, 4),
        'Heavy\n(6 defects)':      _apply_n_times(gen, img, defect_type, 6),
        'Extreme\n(10 defects)':   _apply_n_times(gen, img, defect_type, 10),
    }

    fig, axes = plt.subplots(1, len(intensity_levels), figsize=(18, 4))
    fig.suptitle(f'Defect Intensity Comparison — {defect_type.title()}',
                 fontsize=14, fontweight='bold')
    fig.patch.set_facecolor('#F4F6FA')

    colors = ['#1A6B3C', '#F39C12', '#E67E22', '#E74C3C', '#922B21', '#641E16']

    for ax, (title, defect_img), color in zip(axes, intensity_levels.items(), colors):
        img_rgb = cv2.cvtColor(defect_img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(title, fontsize=10, fontweight='bold', color=color, pad=4)
        ax.axis('off')

    plt.tight_layout()
    out_path = Path(output_dir) / f"intensity_comparison_{defect_type}.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor='#F4F6FA')
    plt.close()
    print(f"  ✓ Saved: {out_path}")


def _apply_n_times(gen: CastingDefectGenerator, img: np.ndarray,
                   defect_type: str, n: int) -> np.ndarray:
    """Helper: apply a defect generator method n times"""
    result = img.copy()
    method_map = {
        'scratch':          lambda x: gen.add_scratch(x, num_scratches=1),
        'crack':            lambda x: gen.add_crack(x, num_cracks=1),
        'porosity':         lambda x: gen.add_porosity(x, num_pores=3),
        'pinhole':          lambda x: gen.add_pinhole(x, num_pinholes=4),
        'inclusion':        lambda x: gen.add_inclusion(x, num_inclusions=1),
        'shrinkage':        lambda x: gen.add_shrinkage_cavity(x, num_cavities=1),
        'surface_roughness':lambda x: gen.add_surface_roughness(x, intensity=15),
        'dent':             lambda x: gen.add_dent(x, num_dents=1),
        'cold_shut':        lambda x: gen.add_cold_shut(x),
        'flash':            lambda x: gen.add_flash(x),
    }
    fn = method_map.get(defect_type, lambda x: gen.add_scratch(x, num_scratches=1))
    for _ in range(n):
        result = fn(result)
    return result


def demo_augmentation_pipeline(image_path: str,
                                output_dir: str = "visualizations/augmentation_samples"):
    """
    Show the full albumentations augmentation pipeline applied to one image

    Args:
        image_path: Path to a source OK casting image
        output_dir: Directory to save output images
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"  ✗ Could not load image: {image_path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    augmentation = A.Compose([
        A.RandomRotate90(p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=45, p=0.8),
        A.OneOf([
            A.ElasticTransform(p=1, alpha=50, sigma=5),
            A.GridDistortion(p=1),
            A.OpticalDistortion(p=1, distort_limit=0.5),
        ], p=0.6),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1),
            A.HueSaturationValue(p=1),
            A.RandomGamma(p=1),
            A.CLAHE(p=1),
        ], p=0.7),
        A.OneOf([
            A.MotionBlur(p=1, blur_limit=5),
            A.GaussianBlur(p=1, blur_limit=5),
        ], p=0.4),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.4),
        A.Sharpen(p=0.3),
    ])

    n_samples = 15
    cols = 5
    rows = (n_samples + 1 + cols - 1) // cols   # +1 for original

    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.5 * rows))
    fig.suptitle('Augmentation Pipeline — Sample Variations', fontsize=14,
                 fontweight='bold')
    fig.patch.set_facecolor('#F4F6FA')

    axes_flat = axes.flatten()

    # First cell = original
    axes_flat[0].imshow(img_rgb)
    axes_flat[0].set_title('Original', fontsize=10, fontweight='bold', color='#1A6B3C')
    axes_flat[0].axis('off')

    for i in range(1, n_samples + 1):
        aug_result = augmentation(image=img_rgb)['image']
        axes_flat[i].imshow(aug_result)
        axes_flat[i].set_title(f'Aug #{i}', fontsize=9, color='#2980B9')
        axes_flat[i].axis('off')

    for idx in range(n_samples + 1, len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    out_path = Path(output_dir) / "augmentation_pipeline_demo.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor='#F4F6FA')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    # Per-transform demo grid
    individual_transforms = [
        ("Original",        img_rgb),
        ("RandomRotate90",  A.RandomRotate90(p=1)(image=img_rgb)['image']),
        ("HorizontalFlip",  A.HorizontalFlip(p=1)(image=img_rgb)['image']),
        ("VerticalFlip",    A.VerticalFlip(p=1)(image=img_rgb)['image']),
        ("ShiftScaleRotate",A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.2,
                             rotate_limit=45, p=1)(image=img_rgb)['image']),
        ("ElasticTransform",A.ElasticTransform(alpha=60, sigma=6, p=1)(image=img_rgb)['image']),
        ("GridDistortion",  A.GridDistortion(p=1)(image=img_rgb)['image']),
        ("BrightnessContrast",A.RandomBrightnessContrast(
                             brightness_limit=0.4, contrast_limit=0.4, p=1)(image=img_rgb)['image']),
        ("CLAHE",           A.CLAHE(p=1)(image=img_rgb)['image']),
        ("GaussNoise",      A.GaussNoise(var_limit=(30, 80), p=1)(image=img_rgb)['image']),
        ("MotionBlur",      A.MotionBlur(blur_limit=9, p=1)(image=img_rgb)['image']),
        ("Sharpen",         A.Sharpen(p=1)(image=img_rgb)['image']),
        ("HueSaturation",   A.HueSaturationValue(
                             hue_shift_limit=20, sat_shift_limit=40,
                             val_shift_limit=20, p=1)(image=img_rgb)['image']),
        ("CoarseDropout",   A.CoarseDropout(max_holes=8, max_height=40,
                             max_width=40, p=1)(image=img_rgb)['image']),
        ("OpticalDistort",  A.OpticalDistortion(distort_limit=0.5, p=1)(image=img_rgb)['image']),
    ]

    fig2, axes2 = plt.subplots(3, 5, figsize=(16, 10))
    fig2.suptitle('Individual Augmentation Transforms', fontsize=14, fontweight='bold')
    fig2.patch.set_facecolor('#F4F6FA')

    for ax, (title, aug_img) in zip(axes2.flatten(), individual_transforms):
        ax.imshow(aug_img)
        color = '#1A6B3C' if title == 'Original' else '#7B3F00'
        ax.set_title(title, fontsize=9, fontweight='bold', color=color)
        ax.axis('off')

    plt.tight_layout()
    out_path2 = Path(output_dir) / "individual_transforms.png"
    plt.savefig(str(out_path2), dpi=150, bbox_inches='tight', facecolor='#F4F6FA')
    plt.close()
    print(f"  ✓ Saved: {out_path2}")


if __name__ == "__main__":
    import sys

    img_path = sys.argv[1] if len(sys.argv) > 1 else "Data/sample.jpg"

    print("Creating defect samples...")
    create_defect_samples(img_path, output_dir="visualizations/defect_samples")

    print("\nCreating intensity comparison...")
    create_intensity_comparison(img_path, defect_type='scratch',
                                output_dir="visualizations/intensity_samples")

    print("\nCreating augmentation pipeline demo...")
    demo_augmentation_pipeline(img_path, output_dir="visualizations/augmentation_samples")

    print("\nDone!")

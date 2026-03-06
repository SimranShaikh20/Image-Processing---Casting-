"""
Complete Casting Augmentation Pipeline
Runs all augmentation steps in sequence.
Works with any number of input casting images and hand images.

Usage:
    python run_complete_pipeline.py

Steps executed:
    1. Generate synthetic defect dataset  (casting_defect_augmentation.py)
    2. Create hand overlay augmentations  (real_hand_overlay.py)
    3. Generate visualizations            (demo_visualization.py)
"""

import os
from pathlib import Path
import logging

from casting_defect_augmentation import DatasetAugmentor
from real_hand_overlay import create_hand_overlays
from demo_visualization import (
    create_defect_samples,
    create_intensity_comparison,
    demo_augmentation_pipeline,
)

logging.basicConfig(level=logging.INFO,
                    format='%(levelname)s: %(message)s')


def run_complete_pipeline(
    input_ok_images_dir: str = "Data",
    hand_images_dir: str     = "hand_images",
    output_base_dir: str     = "output",
    images_per_class: int    = 1000,
    run_defect_generation: bool  = True,
    run_hand_overlay: bool       = True,
    run_visualizations: bool     = True,
):
    """
    Run the complete augmentation pipeline.

    Args:
        input_ok_images_dir : Folder containing your OK casting images
                              (supports .jpg / .jpeg / .png).
        hand_images_dir     : Folder containing hand images for overlay.
        output_base_dir     : Root folder where all outputs are written.
        images_per_class    : Target number of images per defect class.
        run_defect_generation: Enable / disable Step 1.
        run_hand_overlay    : Enable / disable Step 2.
        run_visualizations  : Enable / disable Step 3.
    """

    print("=" * 80)
    print("  COMPLETE CASTING AUGMENTATION PIPELINE")
    print("=" * 80)

    # ── validate input directories ────────────────────────────────────────
    input_path = Path(input_ok_images_dir)
    hand_path  = Path(hand_images_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input OK images directory not found: {input_ok_images_dir}\n"
            "Please create the folder and add your casting images."
        )

    if run_hand_overlay and not hand_path.exists():
        print(f"\n⚠  Hand images directory not found: {hand_images_dir}")
        print("   Hand overlay step will be skipped.")
        run_hand_overlay = False

    # ── create all output directories upfront ────────────────────────────
    output_path         = Path(output_base_dir)
    defect_output       = output_path / "defect_dataset"
    hand_overlay_output = output_path / "hand_overlays"
    viz_output          = output_path / "visualizations"

    for folder in [defect_output, hand_overlay_output, viz_output]:
        folder.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    # STEP 1: Generate Defect Dataset
    # ──────────────────────────────────────────────────────────────────────
    if run_defect_generation:
        print("\n" + "=" * 80)
        print("  STEP 1 — GENERATING DEFECT DATASET")
        print("=" * 80)

        input_images = _gather_images(input_path)
        print(f"  Found {len(input_images)} input OK image(s) in: {input_ok_images_dir}")

        if not input_images:
            print("  ⚠  No input images found — skipping defect generation.")
        else:
            augmentor = DatasetAugmentor(
                input_dir=input_ok_images_dir,
                output_dir=str(defect_output),
                target_images_per_class=images_per_class,
            )
            stats = augmentor.augment_dataset()

            print(f"\n  ✓ Defect dataset saved to: {defect_output}")
            print("\n  Class summary:")
            for defect_type, count in stats.items():
                print(f"    • {defect_type:<20s}: {count:,} images")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 2: Hand Overlay Augmentations
    #         Processes ALL casting images × ALL hand images
    # ──────────────────────────────────────────────────────────────────────
    if run_hand_overlay:
        print("\n" + "=" * 80)
        print("  STEP 2 — GENERATING HAND OVERLAY AUGMENTATIONS")
        print("=" * 80)

        casting_images = _gather_images(input_path)
        hand_images    = _gather_images(hand_path)

        print(f"  Casting images : {len(casting_images)}")
        print(f"  Hand images    : {len(hand_images)}")

        if not casting_images:
            print("  ⚠  No casting images found — skipping hand overlay.")
        elif not hand_images:
            print("  ⚠  No hand images found — skipping hand overlay.")
        else:
            total_combos = len(casting_images) * len(hand_images)
            print(f"  Combinations   : {total_combos}  "
                  f"({len(casting_images)} casting × {len(hand_images)} hand)")
            print(f"  Images/combo   : 24 predefined + 20 random = 44")
            print(f"  Total overlays : ~{total_combos * 44}")

            for hand_idx, hand_img_path in enumerate(hand_images):
                for cast_idx, casting_img_path in enumerate(casting_images):

                    combo_output = (hand_overlay_output /
                                    f"casting{cast_idx}_hand{hand_idx}")
                    combo_output.mkdir(parents=True, exist_ok=True)

                    print(f"\n  [{cast_idx + 1}/{len(casting_images)}] "
                          f"{casting_img_path.name}  +  {hand_img_path.name}")

                    try:
                        create_hand_overlays(
                            casting_image_path=str(casting_img_path),
                            hand_image_path=str(hand_img_path),
                            output_dir=str(combo_output),
                            background_removal='grabcut',
                        )
                    except Exception as e:
                        print(f"  ✗ Failed for this combination: {e}")

            print(f"\n  ✓ Hand overlays saved to: {hand_overlay_output}")
            print(f"  Sub-folders created: {len(casting_images) * len(hand_images)}")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 3: Visualizations
    # ──────────────────────────────────────────────────────────────────────
    if run_visualizations:
        print("\n" + "=" * 80)
        print("  STEP 3 — GENERATING VISUALIZATIONS")
        print("=" * 80)

        casting_images = _gather_images(input_path)

        if not casting_images:
            print("  ⚠  No casting images found — skipping visualizations.")
        else:
            demo_image = str(casting_images[0])
            print(f"  Using demo image: {demo_image}")

            _safe_run(
                create_defect_samples,
                demo_image,
                output_dir=str(viz_output / "defect_samples"),
                label="create_defect_samples",
            )

            _safe_run(
                create_intensity_comparison,
                demo_image,
                defect_type='scratch',
                output_dir=str(viz_output / "intensity_samples"),
                label="create_intensity_comparison",
            )

            _safe_run(
                demo_augmentation_pipeline,
                demo_image,
                output_dir=str(viz_output / "augmentation_samples"),
                label="demo_augmentation_pipeline",
            )

            print(f"\n  ✓ Visualizations saved to: {viz_output}")

    # ──────────────────────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\n  All outputs saved to: {output_base_dir}/")
    print("\n  Output structure:")
    print(f"  {output_base_dir}/")

    if run_defect_generation:
        print(f"  ├── defect_dataset/")
        for cls in ['ok','scratch','crack','porosity','pinhole','inclusion',
                    'shrinkage','surface_roughness','dent','cold_shut','flash','mixed_defects']:
            print(f"  │     ├── {cls}/")
        print(f"  │     └── dataset_stats.json")

    if run_hand_overlay:
        casting_images = _gather_images(input_path)
        hand_images    = _gather_images(hand_path) if hand_path.exists() else []
        print(f"  ├── hand_overlays/")
        for hi in range(len(hand_images)):
            for ci in range(len(casting_images)):
                tag = "└──" if (hi == len(hand_images)-1 and ci == len(casting_images)-1) else "├──"
                print(f"  │     {tag} casting{ci}_hand{hi}/")

    if run_visualizations:
        print(f"  └── visualizations/")
        print(f"        ├── defect_samples/")
        print(f"        ├── intensity_samples/")
        print(f"        └── augmentation_samples/")

    print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _gather_images(folder: Path) -> list:
    """Return sorted list of .jpg/.jpeg/.png paths inside folder."""
    images = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        images.extend(folder.glob(ext))
    return sorted(images)


def _safe_run(fn, *args, label: str = "", **kwargs):
    """Call fn(*args, **kwargs), catch and log any exception."""
    try:
        fn(*args, **kwargs)
    except Exception as e:
        print(f"  ✗ {label} failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── CONFIGURATION ────────────────────────────────────────────────────
    INPUT_OK_IMAGES  = "Data"         # Folder with your 6 OK casting images
    HAND_IMAGES      = "hand_images"  # Folder with your hand image(s)
    OUTPUT_DIR       = "output"       # All outputs written here
    IMAGES_PER_CLASS = 100            # Set to 1000 for full run

    # ── RUN ──────────────────────────────────────────────────────────────
    run_complete_pipeline(
        input_ok_images_dir=INPUT_OK_IMAGES,
        hand_images_dir=HAND_IMAGES,
        output_base_dir=OUTPUT_DIR,
        images_per_class=IMAGES_PER_CLASS,
        run_defect_generation=True,
        run_hand_overlay=True,
        run_visualizations=True,
    )

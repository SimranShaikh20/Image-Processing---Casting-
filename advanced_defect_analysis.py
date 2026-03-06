"""
Advanced Defect Analysis and Selection
Select, compare, and create visual summaries from the generated dataset.
NOTE: Scoring has been removed — selection is based on defect type,
      image count, and random/stratified sampling only.
"""

import cv2
import numpy as np
from pathlib import Path
import pandas as pd
import json
import shutil
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build a lightweight image catalogue from a defect_dataset folder
# ─────────────────────────────────────────────────────────────────────────────

def build_image_catalogue(dataset_dir: str) -> pd.DataFrame:
    """
    Walk a defect_dataset directory and return a DataFrame with
    image_path and defect_type columns.

    Expected structure:
        dataset_dir/
            ok/          *.jpg
            scratch/     *.jpg
            crack/       *.jpg
            ...

    Returns:
        pd.DataFrame with columns: image_path, defect_type, filename
    """
    dataset_path = Path(dataset_dir)
    records = []

    for folder in sorted(dataset_path.iterdir()):
        if not folder.is_dir():
            continue
        defect_type = folder.name
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            for img_path in folder.glob(ext):
                records.append({
                    'image_path': str(img_path),
                    'defect_type': defect_type,
                    'filename': img_path.name,
                })

    df = pd.DataFrame(records)
    print(f"Catalogue built: {len(df)} images across "
          f"{df['defect_type'].nunique()} defect types.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
class DefectSelector:
    """
    Select and filter defect images from the generated dataset.
    Selection is purely by defect type and sampling strategy —
    no quality scores required.
    """

    def __init__(self, dataset_dir: str, output_dir: str = "selected_defects"):
        """
        Args:
            dataset_dir: Root folder of the generated defect dataset
                         (contains ok/, scratch/, crack/, … sub-folders).
            output_dir:  Where to copy selected images.
        """
        self.df = build_image_catalogue(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── selection methods ────────────────────────────────────────────────────

    def select_top_n_per_type(self, n: int = 100) -> list:
        """
        Select the first N images per defect type (sorted by filename).
        """
        print(f"\nSelecting top {n} images per defect type...")
        selected = []

        for defect_type in self.df['defect_type'].unique():
            df_type = (self.df[self.df['defect_type'] == defect_type]
                       .sort_values('filename')
                       .head(n))
            print(f"  {defect_type:20s}: {len(df_type)} images selected")
            selected.extend(df_type['image_path'].tolist())

        return selected

    def select_by_defect_types(self, defect_types: list) -> list:
        """
        Select all images belonging to the specified defect type(s).

        Args:
            defect_types: e.g. ['scratch', 'crack', 'porosity']
        """
        df_filtered = self.df[self.df['defect_type'].isin(defect_types)]
        print(f"\nSelected {len(df_filtered)} images for types: "
              f"{', '.join(defect_types)}")
        return df_filtered['image_path'].tolist()

    def select_diverse_samples(self, n_per_type: int = 50,
                               method: str = 'random') -> list:
        """
        Select N images per defect type using random or evenly-spaced sampling.

        Args:
            n_per_type: Number of samples per defect type
            method: 'random' or 'uniform' (evenly spaced across sorted filenames)
        """
        print(f"\nSelecting {n_per_type} diverse samples per type "
              f"using '{method}' sampling...")
        selected = []

        for defect_type in self.df['defect_type'].unique():
            df_type = (self.df[self.df['defect_type'] == defect_type]
                       .sort_values('filename')
                       .reset_index(drop=True))

            if method == 'uniform':
                total = len(df_type)
                k = min(n_per_type, total)
                indices = [int(round(i * (total - 1) / (k - 1)))
                           for i in range(k)] if k > 1 else [0]
                sampled = df_type.iloc[indices]
            else:  # random
                sampled = df_type.sample(min(n_per_type, len(df_type)),
                                         random_state=42)

            print(f"  {defect_type:20s}: {len(sampled)} images selected")
            selected.extend(sampled['image_path'].tolist())

        return selected

    # ── copy / report ────────────────────────────────────────────────────────

    def copy_selected_images(self, image_paths: list,
                             maintain_structure: bool = True):
        """
        Copy selected images to output_dir.

        Args:
            image_paths: List of absolute/relative image paths
            maintain_structure: Keep defect-type sub-folder structure
        """
        print(f"\nCopying {len(image_paths)} selected images to "
              f"{self.output_dir} …")

        for img_path in tqdm(image_paths):
            src_path = Path(img_path)

            if maintain_structure:
                defect_type = src_path.parent.name
                dest_dir = self.output_dir / defect_type
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / src_path.name
            else:
                dest_path = (self.output_dir /
                             f"{src_path.parent.name}_{src_path.name}")

            try:
                shutil.copy2(src_path, dest_path)
            except Exception as e:
                print(f"  Error copying {src_path}: {e}")

        print(f"✓ Images copied to: {self.output_dir}")

    def create_selection_report(self, selected_paths: list,
                                report_name: str = "selection_report"):
        """
        Save a CSV + JSON summary for the selected images.
        """
        df_selected = self.df[
            self.df['image_path'].isin(selected_paths)
        ].copy()

        # CSV
        csv_path = self.output_dir / f"{report_name}.csv"
        df_selected.to_csv(csv_path, index=False)

        # JSON stats
        stats = {
            'total_selected': len(df_selected),
            'by_defect_type': (df_selected['defect_type']
                               .value_counts().to_dict()),
        }
        json_path = self.output_dir / f"{report_name}.json"
        with open(json_path, 'w') as f:
            json.dump(stats, f, indent=4)

        print(f"\n✓ Selection report saved:")
        print(f"  • {csv_path}")
        print(f"  • {json_path}")
        return stats


# ─────────────────────────────────────────────────────────────────────────────
class DefectComparator:
    """
    Compare and explore the generated defect dataset.
    """

    def __init__(self, dataset_dir: str):
        self.df = build_image_catalogue(dataset_dir)

    def find_extreme_examples(self, defect_type: str, n_examples: int = 5) -> dict:
        """
        Return the first and last N filenames for a defect type
        (a proxy for 'early' vs 'late' generated images).
        """
        df_type = (self.df[self.df['defect_type'] == defect_type]
                   .sort_values('filename')
                   .reset_index(drop=True))

        first_n = df_type.head(n_examples)[['image_path', 'filename']].to_dict('records')
        last_n  = df_type.tail(n_examples)[['image_path', 'filename']].to_dict('records')

        return {'first_examples': first_n, 'last_examples': last_n}

    def compare_defect_types(self) -> dict:
        """
        Compare image counts across defect types.
        """
        comparison = {}
        for defect_type in self.df['defect_type'].unique():
            count = len(self.df[self.df['defect_type'] == defect_type])
            comparison[defect_type] = {'count': count}
        return comparison


# ─────────────────────────────────────────────────────────────────────────────
class VisualSummaryGenerator:
    """
    Generate visual summary grids from the generated dataset.
    """

    def __init__(self, output_dir: str = "visual_summaries"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_sample_grid(self, dataset_dir: str,
                           n: int = 20,
                           defect_type: str = None):
        """
        Create a grid showing N random sample images.

        Args:
            dataset_dir: Root of defect_dataset/
            n: Number of images to show
            defect_type: If set, only show this defect type
        """
        df = build_image_catalogue(dataset_dir)

        if defect_type:
            df = df[df['defect_type'] == defect_type].reset_index(drop=True)
            title = f"Sample Images — {defect_type}  (n={min(n, len(df))})"
            filename = f"sample_grid_{defect_type}.jpg"
        else:
            title = f"Sample Images — All Types  (n={min(n, len(df))})"
            filename = "sample_grid_all_types.jpg"

        if len(df) == 0:
            print(f"  ✗ No images found for defect_type='{defect_type}'")
            return

        sample_df = df.sample(min(n, len(df)), random_state=1).reset_index(drop=True)

        cols = 5
        rows = (len(sample_df) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        fig.suptitle(title, fontsize=14, fontweight='bold')
        fig.patch.set_facecolor('#F4F6FA')

        axes_flat = axes.flatten() if rows > 1 else axes

        for idx, row in sample_df.iterrows():
            ax = axes_flat[idx]
            img = cv2.imread(row['image_path'])
            if img is not None:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax.set_title(row['defect_type'], fontsize=8,
                             color='#C0392B')
            ax.axis('off')

        for idx in range(len(sample_df), len(axes_flat)):
            axes_flat[idx].axis('off')

        plt.tight_layout()
        output_path = self.output_dir / filename
        plt.savefig(str(output_path), dpi=120, bbox_inches='tight')
        plt.close()
        print(f"✓ Created grid: {output_path}")

    def create_per_type_grid(self, dataset_dir: str, n_per_type: int = 5):
        """
        Create one row per defect type, n_per_type columns.
        """
        df = build_image_catalogue(dataset_dir)
        defect_types = sorted(df['defect_type'].unique())

        fig, axes = plt.subplots(len(defect_types), n_per_type,
                                 figsize=(3 * n_per_type, 3 * len(defect_types)))
        fig.suptitle('Per-Type Sample Grid', fontsize=16, fontweight='bold')
        fig.patch.set_facecolor('#F4F6FA')

        for row_idx, defect_type in enumerate(defect_types):
            df_type = df[df['defect_type'] == defect_type].sample(
                min(n_per_type, len(df[df['defect_type'] == defect_type])),
                random_state=0).reset_index(drop=True)

            for col_idx in range(n_per_type):
                ax = axes[row_idx, col_idx] if len(defect_types) > 1 else axes[col_idx]
                if col_idx < len(df_type):
                    img = cv2.imread(df_type.iloc[col_idx]['image_path'])
                    if img is not None:
                        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if col_idx == 0:
                    ax.set_ylabel(defect_type, fontsize=9,
                                  fontweight='bold', color='#1A3C5E')
                ax.axis('off')

        plt.tight_layout()
        output_path = self.output_dir / "per_type_grid.jpg"
        plt.savefig(str(output_path), dpi=120, bbox_inches='tight')
        plt.close()
        print(f"✓ Created per-type grid: {output_path}")

    def create_dataset_summary_chart(self, dataset_dir: str):
        """
        Bar chart showing image count per defect type.
        """
        df = build_image_catalogue(dataset_dir)
        counts = df['defect_type'].value_counts().sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(12, 5))
        bars = ax.bar(counts.index, counts.values,
                      color='#2980B9', edgecolor='white', linewidth=0.8)
        ax.set_xlabel('Defect Type', fontsize=12)
        ax.set_ylabel('Image Count', fontsize=12)
        ax.set_title('Dataset Distribution by Defect Type',
                     fontsize=14, fontweight='bold')
        ax.set_facecolor('#F4F6FA')
        fig.patch.set_facecolor('#F4F6FA')
        plt.xticks(rotation=45, ha='right')

        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 5, str(val),
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

        plt.tight_layout()
        output_path = self.output_dir / "dataset_distribution.png"
        plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Created distribution chart: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    """
    Example usage of all analysis tools.
    """
    print("=" * 80)
    print("ADVANCED DEFECT ANALYSIS AND SELECTION")
    print("=" * 80)

    DATASET_DIR = "output/defect_dataset"

    # ── 1. Select top N per type ──────────────────────────────────────────
    print("\n1. Selecting top images per defect type...")
    selector = DefectSelector(DATASET_DIR, output_dir="selected_top_defects")

    top_images = selector.select_top_n_per_type(n=100)
    selector.copy_selected_images(top_images, maintain_structure=True)
    selector.create_selection_report(top_images, "top_100_per_type")

    # ── 2. Diverse samples ────────────────────────────────────────────────
    print("\n2. Selecting diverse samples...")
    selector2 = DefectSelector(DATASET_DIR, output_dir="selected_diverse_defects")

    diverse_images = selector2.select_diverse_samples(n_per_type=50, method='uniform')
    selector2.copy_selected_images(diverse_images, maintain_structure=True)
    selector2.create_selection_report(diverse_images, "diverse_50_per_type")

    # ── 3. Compare defect types ───────────────────────────────────────────
    print("\n3. Comparing defect types...")
    comparator = DefectComparator(DATASET_DIR)
    comparison = comparator.compare_defect_types()

    print("\nDefect Type Comparison:")
    for defect_type, metrics in comparison.items():
        print(f"  {defect_type:20s}: {metrics['count']} images")

    with open('defect_type_comparison.json', 'w') as f:
        json.dump(comparison, f, indent=4)
    print("  Saved → defect_type_comparison.json")

    # ── 4. Visual summaries ───────────────────────────────────────────────
    print("\n4. Creating visual summaries...")
    visualizer = VisualSummaryGenerator(output_dir="visual_summaries")

    visualizer.create_dataset_summary_chart(DATASET_DIR)
    visualizer.create_per_type_grid(DATASET_DIR, n_per_type=5)
    visualizer.create_sample_grid(DATASET_DIR, n=20)

    for defect_type in ['scratch', 'crack', 'porosity']:
        visualizer.create_sample_grid(DATASET_DIR, n=20, defect_type=defect_type)

    print("\n" + "=" * 80)
    print("ADVANCED ANALYSIS COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()

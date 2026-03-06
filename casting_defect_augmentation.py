"""
Comprehensive Casting Defect Dataset Augmentation
Creates all types of casting anomalies from OK images
"""

import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import random
from tqdm import tqdm
import json


class CastingDefectGenerator:
    """Generate synthetic casting defects on images"""

    def __init__(self, image_size=(512, 512)):
        self.image_size = image_size

    def add_scratch(self, image, num_scratches=None):
        """Add scratch defects (linear marks)"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_scratches is None:
            num_scratches = random.randint(1, 3)

        for _ in range(num_scratches):
            pt1 = (random.randint(0, w), random.randint(0, h))
            pt2 = (random.randint(0, w), random.randint(0, h))
            thickness = random.randint(1, 4)
            intensity = random.randint(0, 100)

            cv2.line(img, pt1, pt2, (intensity, intensity, intensity), thickness)

            kernel_size = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

        return img

    def add_crack(self, image, num_cracks=None):
        """Add crack defects (branching patterns)"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_cracks is None:
            num_cracks = random.randint(1, 2)

        for _ in range(num_cracks):
            start_x = random.randint(0, w)
            start_y = random.randint(0, h)

            length = random.randint(50, 200)
            angle = random.uniform(0, 2 * np.pi)

            end_x = int(start_x + length * np.cos(angle))
            end_y = int(start_y + length * np.sin(angle))

            end_x = max(0, min(w - 1, end_x))
            end_y = max(0, min(h - 1, end_y))

            cv2.line(img, (start_x, start_y), (end_x, end_y),
                     (0, 0, 0), random.randint(2, 4))

            num_branches = random.randint(1, 3)
            for _ in range(num_branches):
                branch_point_ratio = random.uniform(0.3, 0.7)
                branch_x = int(start_x + (end_x - start_x) * branch_point_ratio)
                branch_y = int(start_y + (end_y - start_y) * branch_point_ratio)

                branch_length = random.randint(20, 80)
                branch_angle = angle + random.uniform(-np.pi / 3, np.pi / 3)

                branch_end_x = int(branch_x + branch_length * np.cos(branch_angle))
                branch_end_y = int(branch_y + branch_length * np.sin(branch_angle))

                branch_end_x = max(0, min(w - 1, branch_end_x))
                branch_end_y = max(0, min(h - 1, branch_end_y))

                cv2.line(img, (branch_x, branch_y),
                         (branch_end_x, branch_end_y),
                         (0, 0, 0), random.randint(1, 2))

        return img

    def add_porosity(self, image, num_pores=None):
        """Add gas porosity/blow holes (circular cavities)"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_pores is None:
            num_pores = random.randint(3, 10)

        for _ in range(num_pores):
            center = (random.randint(0, w), random.randint(0, h))
            radius = random.randint(2, 15)

            cv2.circle(img, center, radius, (0, 0, 0), -1)
            cv2.circle(img, center, radius, (50, 50, 50), 1)

        return img

    def add_pinhole(self, image, num_pinholes=None):
        """Add small pinholes"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_pinholes is None:
            num_pinholes = random.randint(5, 20)

        for _ in range(num_pinholes):
            center = (random.randint(0, w), random.randint(0, h))
            radius = random.randint(1, 3)
            cv2.circle(img, center, radius, (0, 0, 0), -1)

        return img

    def add_inclusion(self, image, num_inclusions=None):
        """Add slag/sand inclusions (irregular spots)"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_inclusions is None:
            num_inclusions = random.randint(2, 6)

        for _ in range(num_inclusions):
            center = (random.randint(0, w), random.randint(0, h))
            axes = (random.randint(5, 25), random.randint(5, 25))
            angle = random.randint(0, 180)

            if random.random() > 0.5:
                color = random.randint(150, 255)
            else:
                color = random.randint(0, 80)

            cv2.ellipse(img, center, axes, angle, 0, 360,
                        (color, color, color), -1)

            mask = np.zeros_like(img)
            cv2.ellipse(mask, center, axes, angle, 0, 360,
                        (255, 255, 255), -1)
            noise = np.random.normal(0, 20, img.shape).astype(np.uint8)
            img = np.where(mask > 0,
                           np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8),
                           img)

        return img

    def add_shrinkage_cavity(self, image, num_cavities=None):
        """Add shrinkage cavities (irregular dark regions)"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_cavities is None:
            num_cavities = random.randint(1, 3)

        for _ in range(num_cavities):
            num_points = random.randint(4, 8)
            center_x = random.randint(w // 4, 3 * w // 4)
            center_y = random.randint(h // 4, 3 * h // 4)
            radius = random.randint(20, 60)

            points = []
            for i in range(num_points):
                angle = 2 * np.pi * i / num_points
                r = radius * random.uniform(0.7, 1.3)
                x = int(center_x + r * np.cos(angle))
                y = int(center_y + r * np.sin(angle))
                points.append([x, y])

            points = np.array(points, dtype=np.int32)
            cv2.fillPoly(img, [points], (0, 0, 0))
            cv2.polylines(img, [points], True, (30, 30, 30), 2)

        return img

    def add_surface_roughness(self, image, intensity=None):
        """Add surface roughness/scabs"""
        img = image.copy()
        h, w = img.shape[:2]

        if intensity is None:
            intensity = random.uniform(10, 40)

        noise = np.random.normal(0, intensity, img.shape)
        img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)

        num_patches = random.randint(2, 5)
        for _ in range(num_patches):
            center = (random.randint(0, w), random.randint(0, h))
            radius = random.randint(20, 60)

            y, x = np.ogrid[:h, :w]
            mask = ((x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2)

            patch_noise = np.random.normal(0, intensity * 1.5, img.shape)
            img = np.where(mask[..., None],
                           np.clip(img.astype(float) + patch_noise, 0, 255).astype(np.uint8),
                           img)

        return img

    def add_dent(self, image, num_dents=None):
        """Add dent/impact damage"""
        img = image.copy()
        h, w = img.shape[:2]

        if num_dents is None:
            num_dents = random.randint(1, 3)

        for _ in range(num_dents):
            center = (random.randint(0, w), random.randint(0, h))
            radius = random.randint(15, 40)

            y, x = np.ogrid[:h, :w]
            distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)

            mask = distance <= radius
            shading = np.clip(255 - (distance / radius * 100), 0, 100)

            for c in range(3):
                img[:, :, c] = np.where(mask,
                                        np.clip(img[:, :, c].astype(int) - shading, 0, 255),
                                        img[:, :, c])

        return img

    def add_cold_shut(self, image):
        """Add cold shut defect (flow line)"""
        img = image.copy()
        h, w = img.shape[:2]

        start_y = random.randint(h // 4, 3 * h // 4)

        points = []
        for x in range(0, w, 10):
            y = int(start_y + 20 * np.sin(x / 30))
            points.append([x, y])

        points = np.array(points, dtype=np.int32)
        cv2.polylines(img, [points], False, (40, 40, 40), 3)

        for point in points:
            cv2.circle(img, tuple(point), 2, (0, 0, 0), -1)

        return img

    def add_flash(self, image):
        """Add flash defect (excess material at edges)"""
        img = image.copy()
        h, w = img.shape[:2]

        edge = random.choice(['top', 'bottom', 'left', 'right'])
        thickness = random.randint(5, 20)

        if edge == 'top':
            img[0:thickness, :] = random.randint(100, 200)
        elif edge == 'bottom':
            img[h - thickness:h, :] = random.randint(100, 200)
        elif edge == 'left':
            img[:, 0:thickness] = random.randint(100, 200)
        else:
            img[:, w - thickness:w] = random.randint(100, 200)

        return img


class DatasetAugmentor:
    """Complete dataset augmentation pipeline"""

    def __init__(self, input_dir, output_dir, target_images_per_class=1000):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_images_per_class = target_images_per_class
        self.defect_generator = CastingDefectGenerator()

        self.defect_types = [
            'ok', 'scratch', 'crack', 'porosity', 'pinhole',
            'inclusion', 'shrinkage', 'surface_roughness',
            'dent', 'cold_shut', 'flash', 'mixed_defects'
        ]

        for defect in self.defect_types:
            (self.output_dir / defect).mkdir(parents=True, exist_ok=True)

        self.augmentation = A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Transpose(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=45,
                p=0.5
            ),
            A.OneOf([
                A.ElasticTransform(p=1, alpha=50, sigma=5),
                A.GridDistortion(p=1),
                A.OpticalDistortion(p=1, distort_limit=0.5),
            ], p=0.3),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3,
                    p=1
                ),
                A.HueSaturationValue(p=1),
                A.RandomGamma(p=1),
                A.CLAHE(p=1),
            ], p=0.5),
            A.OneOf([
                A.MotionBlur(p=1, blur_limit=5),
                A.MedianBlur(p=1, blur_limit=5),
                A.GaussianBlur(p=1, blur_limit=5),
            ], p=0.2),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1),
                A.ISONoise(p=1),
                A.MultiplicativeNoise(p=1),
            ], p=0.3),
            A.Sharpen(p=0.2),
            A.CoarseDropout(
                max_holes=5,
                max_height=30,
                max_width=30,
                min_holes=1,
                min_height=10,
                min_width=10,
                p=0.2
            ),
        ])

    def load_and_preprocess(self, image_path):
        """Load and preprocess image"""
        img = cv2.imread(str(image_path))
        if img is None:
            return None

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

        return img

    def generate_defect_image(self, image, defect_type):
        """Generate image with specific defect type"""
        img = image.copy()

        if defect_type == 'scratch':
            img = self.defect_generator.add_scratch(img)
        elif defect_type == 'crack':
            img = self.defect_generator.add_crack(img)
        elif defect_type == 'porosity':
            img = self.defect_generator.add_porosity(img)
        elif defect_type == 'pinhole':
            img = self.defect_generator.add_pinhole(img)
        elif defect_type == 'inclusion':
            img = self.defect_generator.add_inclusion(img)
        elif defect_type == 'shrinkage':
            img = self.defect_generator.add_shrinkage_cavity(img)
        elif defect_type == 'surface_roughness':
            img = self.defect_generator.add_surface_roughness(img)
        elif defect_type == 'dent':
            img = self.defect_generator.add_dent(img)
        elif defect_type == 'cold_shut':
            img = self.defect_generator.add_cold_shut(img)
        elif defect_type == 'flash':
            img = self.defect_generator.add_flash(img)
        elif defect_type == 'mixed_defects':
            num_defects = random.randint(2, 3)
            available_defects = ['scratch', 'crack', 'porosity', 'pinhole',
                                 'inclusion', 'shrinkage', 'dent']
            selected_defects = random.sample(available_defects, num_defects)
            for defect in selected_defects:
                img = self.generate_defect_image(img, defect)

        return img

    def augment_dataset(self):
        """Main augmentation function"""
        image_files = (list(self.input_dir.glob('*.jpg')) +
                       list(self.input_dir.glob('*.jpeg')) +
                       list(self.input_dir.glob('*.png')))

        print(f"Found {len(image_files)} input images")
        print(f"Target: {self.target_images_per_class} images per class")
        print(f"Total defect types: {len(self.defect_types)}")
        print(f"Total images to generate: {self.target_images_per_class * len(self.defect_types)}")

        stats = {defect: 0 for defect in self.defect_types}

        for defect_type in self.defect_types:
            print(f"\nGenerating '{defect_type}' images...")

            images_per_input = self.target_images_per_class // len(image_files) + 1

            for img_path in tqdm(image_files):
                img = self.load_and_preprocess(img_path)
                if img is None:
                    continue

                for aug_idx in range(images_per_input):
                    if stats[defect_type] >= self.target_images_per_class:
                        break

                    augmented = self.augmentation(image=img)['image']

                    if defect_type != 'ok':
                        augmented = self.generate_defect_image(augmented, defect_type)

                    output_filename = f"{defect_type}_{stats[defect_type]:05d}.jpg"
                    output_path = self.output_dir / defect_type / output_filename

                    cv2.imwrite(str(output_path), augmented)
                    stats[defect_type] += 1

                if stats[defect_type] >= self.target_images_per_class:
                    break

        stats_path = self.output_dir / 'dataset_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=4)

        print("\n" + "=" * 50)
        print("Dataset Generation Complete!")
        print("=" * 50)
        print("\nFinal Statistics:")
        for defect, count in stats.items():
            print(f"{defect:20s}: {count:6d} images")
        print(f"\nTotal images generated: {sum(stats.values())}")
        print(f"Statistics saved to: {stats_path}")

        return stats


if __name__ == "__main__":
    INPUT_DIR = r"Data"
    OUTPUT_DIR = r"output/defect_dataset"
    IMAGES_PER_CLASS = 1000

    print("=" * 60)
    print("CASTING DEFECT DATASET AUGMENTATION")
    print("=" * 60)
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Target images per class: {IMAGES_PER_CLASS}")
    print("=" * 60)

    augmentor = DatasetAugmentor(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        target_images_per_class=IMAGES_PER_CLASS
    )

    stats = augmentor.augment_dataset()

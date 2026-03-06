"""
Realistic Hand Overlay Augmentation
Takes real hand images and overlays them on casting/pump images
Creates multiple positions and variations
"""

import cv2
import numpy as np
import os
from pathlib import Path
import json
import logging

logging.basicConfig(level=logging.INFO)


class RealHandOverlay:
    """
    Overlay real hand images onto casting images
    """

    def __init__(self):
        logging.info("Real Hand Overlay Augmenter initialized")

    def remove_background(self, hand_image: np.ndarray, method='grabcut') -> tuple:
        """
        Remove background from hand image to get clean hand cutout
        Returns: (hand_image, mask)
        """
        if method == 'grabcut':
            mask = np.zeros(hand_image.shape[:2], np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)

            h, w = hand_image.shape[:2]
            rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))

            cv2.grabCut(hand_image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

            kernel = np.ones((5, 5), np.uint8)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_CLOSE, kernel)
            mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, kernel)
            mask2 = cv2.GaussianBlur(mask2, (5, 5), 0)

            return hand_image, mask2

        elif method == 'color':
            hsv = cv2.cvtColor(hand_image, cv2.COLOR_BGR2HSV)

            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])

            mask = cv2.inRange(hsv, lower_white, upper_white)
            mask = cv2.bitwise_not(mask)

            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            mask = mask.astype(float) / 255.0

            return hand_image, mask

        else:  # 'none'
            gray = cv2.cvtColor(hand_image, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
            mask = mask.astype(float) / 255.0

            return hand_image, mask

    def overlay_hand(self, casting_img: np.ndarray, hand_img: np.ndarray,
                     position: tuple, scale: float = 1.0, rotation: float = 0,
                     opacity: float = 1.0, mask: np.ndarray = None) -> np.ndarray:
        """
        Overlay hand image onto casting image

        Args:
            casting_img: Base casting/pump image
            hand_img: Hand image to overlay
            position: (x, y) position for hand placement
            scale: Scale factor for hand size
            rotation: Rotation angle in degrees
            opacity: Opacity of hand (0-1)
            mask: Optional mask for hand (0-1 values)
        """
        result = casting_img.copy()
        h_hand, w_hand = hand_img.shape[:2]

        if scale != 1.0:
            new_w = int(w_hand * scale)
            new_h = int(h_hand * scale)
            hand_img = cv2.resize(hand_img, (new_w, new_h))
            if mask is not None:
                mask = cv2.resize(mask, (new_w, new_h))
            h_hand, w_hand = new_h, new_w

        if rotation != 0:
            center = (w_hand // 2, h_hand // 2)
            M = cv2.getRotationMatrix2D(center, rotation, 1.0)
            hand_img = cv2.warpAffine(hand_img, M, (w_hand, h_hand),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(0, 0, 0))
            if mask is not None:
                mask = cv2.warpAffine(mask, M, (w_hand, h_hand),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0)

        x, y = position

        h_cast, w_cast = result.shape[:2]

        x = max(0, min(x, w_cast - w_hand))
        y = max(0, min(y, h_cast - h_hand))

        end_x = min(x + w_hand, w_cast)
        end_y = min(y + h_hand, h_cast)
        actual_w = end_x - x
        actual_h = end_y - y

        roi = result[y:y + actual_h, x:x + actual_w]

        hand_crop = hand_img[:actual_h, :actual_w]
        if mask is not None:
            mask_crop = mask[:actual_h, :actual_w]
        else:
            gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
            _, mask_crop = cv2.threshold(gray, 10, 1, cv2.THRESH_BINARY)
            mask_crop = mask_crop.astype(float)

        mask_crop = mask_crop * opacity

        if len(mask_crop.shape) == 2:
            mask_crop = np.stack([mask_crop] * 3, axis=2)

        blended = (mask_crop * hand_crop + (1 - mask_crop) * roi).astype(np.uint8)

        result[y:y + actual_h, x:x + actual_w] = blended

        return result

    def generate_all_positions(self, casting_img: np.ndarray, hand_img: np.ndarray,
                               hand_mask: np.ndarray = None) -> dict:
        """
        Generate hand overlays in all common positions
        """
        h_cast, w_cast = casting_img.shape[:2]
        h_hand, w_hand = hand_img.shape[:2]

        results = {}

        positions = [
            # Top positions
            (w_cast // 2 - w_hand // 2, 0, 1.0, 0, "top_center"),
            (0, 0, 0.8, 15, "top_left"),
            (w_cast - w_hand, 0, 0.8, -15, "top_right"),

            # Middle positions
            (0, h_cast // 2 - h_hand // 2, 0.9, 30, "middle_left"),
            (w_cast // 2 - w_hand // 2, h_cast // 2 - h_hand // 2, 1.0, 0, "center"),
            (w_cast - w_hand, h_cast // 2 - h_hand // 2, 0.9, -30, "middle_right"),

            # Bottom positions
            (w_cast // 2 - w_hand // 2, h_cast - h_hand, 1.0, 0, "bottom_center"),
            (0, h_cast - h_hand, 0.8, -15, "bottom_left"),
            (w_cast - w_hand, h_cast - h_hand, 0.8, 15, "bottom_right"),

            # Quarter positions
            (w_cast // 4, h_cast // 4, 0.7, 45, "upper_left_quarter"),
            (3 * w_cast // 4 - w_hand, h_cast // 4, 0.7, -45, "upper_right_quarter"),
            (w_cast // 4, 3 * h_cast // 4 - h_hand, 0.7, -45, "lower_left_quarter"),
            (3 * w_cast // 4 - w_hand, 3 * h_cast // 4 - h_hand, 0.7, 45, "lower_right_quarter"),

            # Partial overlays
            (-w_hand // 3, h_cast // 2 - h_hand // 2, 1.0, 0, "partial_left"),
            (w_cast - 2 * w_hand // 3, h_cast // 2 - h_hand // 2, 1.0, 0, "partial_right"),
            (w_cast // 2 - w_hand // 2, -h_hand // 3, 1.0, 0, "partial_top"),
            (w_cast // 2 - w_hand // 2, h_cast - 2 * h_hand // 3, 1.0, 0, "partial_bottom"),

            # Different scales and rotations
            (w_cast // 2 - w_hand // 2, h_cast // 2 - h_hand // 2, 0.6, 45, "center_small_45"),
            (w_cast // 2 - w_hand // 2, h_cast // 2 - h_hand // 2, 1.2, -30, "center_large_minus30"),
            (w_cast // 2 - w_hand // 2, h_cast // 2 - h_hand // 2, 0.8, 90, "center_medium_90"),

            # Touching edges
            (w_cast // 3, 0, 0.9, 0, "touching_top_third"),
            (2 * w_cast // 3 - w_hand, 0, 0.9, 0, "touching_top_twothirds"),
            (0, h_cast // 3, 0.9, 0, "touching_left_third"),
            (0, 2 * h_cast // 3 - h_hand, 0.9, 0, "touching_left_twothirds"),
        ]

        for x, y, scale, rotation, name in positions:
            try:
                result = self.overlay_hand(
                    casting_img, hand_img,
                    (x, y),
                    scale=scale,
                    rotation=rotation,
                    opacity=1.0,
                    mask=hand_mask
                )
                results[name] = result
                logging.info(f"  Created: {name}")
            except Exception as e:
                logging.warning(f"  Failed to create {name}: {e}")

        return results

    def generate_random_variations(self, casting_img: np.ndarray, hand_img: np.ndarray,
                                   hand_mask: np.ndarray = None, num_variations: int = 20) -> dict:
        """
        Generate random hand positions and variations
        """
        h_cast, w_cast = casting_img.shape[:2]
        h_hand, w_hand = hand_img.shape[:2]

        results = {}

        for i in range(num_variations):
            x = np.random.randint(-w_hand // 2, w_cast - w_hand // 2)
            y = np.random.randint(-h_hand // 2, h_cast - h_hand // 2)

            scale = np.random.uniform(0.5, 1.3)
            rotation = np.random.uniform(-180, 180)
            opacity = np.random.uniform(0.8, 1.0)

            try:
                result = self.overlay_hand(
                    casting_img, hand_img,
                    (x, y),
                    scale=scale,
                    rotation=rotation,
                    opacity=opacity,
                    mask=hand_mask
                )
                results[f"random_{i:03d}"] = result
                logging.info(f"  Created: random_{i:03d}")
            except Exception as e:
                logging.warning(f"  Failed random_{i:03d}: {e}")

        return results


def create_hand_overlays(casting_image_path: str, hand_image_path: str,
                         output_dir: str, background_removal: str = 'grabcut'):
    """
    Main function to create all hand overlay variations

    Args:
        casting_image_path: Path to casting/pump image
        hand_image_path: Path to hand image
        output_dir: Directory to save results
        background_removal: Method for background removal ('grabcut', 'color', 'none')
    """
    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"Loading casting image: {casting_image_path}")
    casting_img = cv2.imread(casting_image_path)
    if casting_img is None:
        raise ValueError(f"Could not load casting image: {casting_image_path}")

    logging.info(f"Loading hand image: {hand_image_path}")
    hand_img = cv2.imread(hand_image_path)
    if hand_img is None:
        raise ValueError(f"Could not load hand image: {hand_image_path}")

    overlayer = RealHandOverlay()

    logging.info(f"Removing background using method: {background_removal}")
    hand_img, hand_mask = overlayer.remove_background(hand_img, method=background_removal)

    hand_with_alpha = np.dstack([hand_img, (hand_mask * 255).astype(np.uint8)])
    cv2.imwrite(os.path.join(output_dir, "hand_processed.png"), hand_with_alpha)

    base_name = Path(casting_image_path).stem

    logging.info("\nGenerating predefined positions...")
    predefined_results = overlayer.generate_all_positions(casting_img, hand_img, hand_mask)

    for name, result_img in predefined_results.items():
        output_path = os.path.join(output_dir, f"{base_name}_hand_{name}.jpg")
        cv2.imwrite(output_path, result_img)

    logging.info(f"Saved {len(predefined_results)} predefined position variations")

    logging.info("\nGenerating random variations...")
    random_results = overlayer.generate_random_variations(casting_img, hand_img, hand_mask,
                                                          num_variations=20)

    for name, result_img in random_results.items():
        output_path = os.path.join(output_dir, f"{base_name}_hand_{name}.jpg")
        cv2.imwrite(output_path, result_img)

    logging.info(f"Saved {len(random_results)} random variations")

    total = len(predefined_results) + len(random_results)

    summary = {
        'casting_image': casting_image_path,
        'hand_image': hand_image_path,
        'output_directory': output_dir,
        'background_removal_method': background_removal,
        'predefined_positions': len(predefined_results),
        'random_variations': len(random_results),
        'total_images': total
    }

    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    logging.info("\n" + "=" * 80)
    logging.info("HAND OVERLAY AUGMENTATION COMPLETE")
    logging.info("=" * 80)
    logging.info(f"Total images generated: {total}")
    logging.info(f"Output directory: {output_dir}")
    logging.info("=" * 80)

    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python real_hand_overlay.py <casting_image> <hand_image> [output_dir] [bg_removal_method]")
        print("\nExample:")
        print("  python real_hand_overlay.py pump.jpg hand.jpg output/ grabcut")
        print("\nBackground removal methods:")
        print("  - grabcut: Best quality, automatic (default)")
        print("  - color: For uniform backgrounds (white, green screen)")
        print("  - none: No background removal")
        sys.exit(1)

    casting_path = sys.argv[1]
    hand_path = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "hand_overlay_output"
    bg_method = sys.argv[4] if len(sys.argv) > 4 else "grabcut"

    create_hand_overlays(casting_path, hand_path, output_dir, bg_method)

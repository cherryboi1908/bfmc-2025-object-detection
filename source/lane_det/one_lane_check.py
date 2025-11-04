import cv2
import numpy as np
import os
from tqdm import tqdm
import random

def polygon_to_mask(image_shape, polygon):
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    if not polygon:
        return mask
    pts = np.array([polygon], dtype=np.int32)
    cv2.fillPoly(mask, pts, 255)
    return mask

def check_polygon_in_between_zone(image_shape, polygon, left_zone, right_zone):
    h, w = image_shape[:2]
    left_mask = np.zeros((h, w), dtype=np.uint8)
    right_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.fillPoly(left_mask, [np.array(left_zone, np.int32)], 255)
    cv2.fillPoly(right_mask, [np.array(right_zone, np.int32)], 255)

    poly_mask = polygon_to_mask(image_shape, polygon)

    intersection = np.logical_and(poly_mask == 255, np.logical_or(left_mask == 255, right_mask == 255))
    return np.sum(intersection) > 0

def visualize_direction_and_polygons(image, left_zone, right_zone, polygons):
    image_vis = image.copy()
    cv2.polylines(image_vis, [np.array(left_zone, np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.polylines(image_vis, [np.array(right_zone, np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)

    for poly in polygons:
        cv2.polylines(image_vis, [np.array(poly, np.int32)], isClosed=True, color=(0, 255, 255), thickness=2)

    cv2.imshow("Direction and Polygons", image_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def process_images(images_dir, labels_dir):
    image_data = []
    image_paths = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    for img_name in tqdm(image_paths, desc="Preprocessing"):
        image_path = os.path.join(images_dir, img_name)
        label_path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + '.txt')

        image = cv2.imread(image_path)
        if image is None or not os.path.exists(label_path):
            continue

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gray)
        clahe_img = cv2.add(clahe_img, 30)
        clahe_img = np.clip(clahe_img, 0, 255).astype(np.uint8)

        with open(label_path, 'r') as f:
            parts = list(map(float, f.readline().strip().split()))
            coords = parts[1:]
            if len(coords) < 6:
                continue
            polygon = [(int(x * w), int(y * h)) for x, y in zip(coords[0::2], coords[1::2])]

        gt_mask = polygon_to_mask(image.shape, polygon)
        image_data.append((clahe_img, gt_mask, polygon, image))

    return image_data

def get_diagonal_zones(image_shape):
    h, w = image_shape[:2]
    margin = 200  # Increased margin to widen the space between zones

    # Ensure margin doesn't exceed image dimensions
    margin = min(margin, int(0.4 * min(w, h)))

    # Left diagonal zone (top-right to bottom-left)
    left_zone = [
        (w, margin/2),
        (w - margin/2, 0),
        (0, h - margin/2),
        (margin/2, h)
    ]

    # Right diagonal zone (top-left to bottom-right)
    right_zone = [
        (0, margin/2),
        (margin/2, 0),
        (w, h - margin),
        (w - margin/2, h)
    ]

    return left_zone, right_zone


def check_direction(image_data):
    num_samples = 5
    sample_indices = random.sample(range(len(image_data)), min(num_samples, len(image_data)))

    for idx in sample_indices:
        clahe_img, gt_mask, polygon, image = image_data[idx]

        # Get zones based on current image size
        left_zone, right_zone = get_diagonal_zones(image.shape)

        is_in_between = check_polygon_in_between_zone(image.shape, polygon, left_zone, right_zone)
        if is_in_between:
            print(f"✅ Polygon in Sample {idx} is within one of the between-zones.")

        visualize_direction_and_polygons(image, left_zone, right_zone, [polygon])

# === MAIN EXECUTION ===

# Set your dataset directories
images_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_test\images"
labels_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_test\labels"

# Process dataset
image_data = process_images(images_dir, labels_dir)

# Check direction and visualize
if image_data:
    check_direction(image_data)
else:
    print("No image data loaded.")

import os
import cv2
import numpy as np

def polygon_to_bbox_normalized(coords):
    xs = coords[0::2]
    ys = coords[1::2]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min

    return x_center, y_center, width, height

def process_image(image_path, label_path, output_dir, draw_polygon=True):
    img = cv2.imread(image_path)
    img_h, img_w = img.shape[:2]
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    images_out_dir = os.path.join(output_dir, 'images')
    labels_out_dir = os.path.join(output_dir, 'labels')
    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(labels_out_dir, exist_ok=True)

    with open(label_path, 'r') as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        parts = list(map(float, line.strip().split()))
        class_index = int(parts[0])
        coords = parts[1:]

        if len(coords) < 6:
            print(f"⚠️ Skipping invalid polygon in {label_path} at line {idx}")
            continue
        if class_index == 2:
            continue   # skip lane
        # Convert normalized polygon coords to absolute image coordinates
        abs_coords = [(int(x * img_w), int(y * img_h)) for x, y in zip(coords[0::2], coords[1::2])]

        xs = [x for x, _ in abs_coords]
        ys = [y for _, y in abs_coords]
        x_min, x_max = max(min(xs), 0), min(max(xs), img_w - 1)
        y_min, y_max = max(min(ys), 0), min(max(ys), img_h - 1)

        # Crop the bounding box from original image
        cropped_img = img[y_min:y_max + 1, x_min:x_max + 1].copy()

        # Shift polygon points to cropped image coordinates
        shifted_pts = np.array([[x - x_min, y - y_min] for x, y in abs_coords], np.int32).reshape((-1, 1, 2))

        # Create mask and apply it to the cropped image
        # mask = np.zeros_like(cropped_img)
        # cv2.fillPoly(mask, [shifted_pts], (255, 255, 255))
        # masked_cropped_img = cv2.bitwise_and(cropped_img, mask)

        # # Optionally draw polygon
        # if draw_polygon:
        #     cv2.polylines(masked_cropped_img, [shifted_pts], isClosed=True, color=(0, 0, 255), thickness=2)
        masked_cropped_img = cropped_img.copy()

        # if draw_polygon:
        #     cv2.polylines(masked_cropped_img, [shifted_pts], isClosed=True, color=(0, 0, 255), thickness=2)


        # Save image
        # Save image
        # Save cropped image with original class index in name
        crop_name = f"{base_name}_{class_index}_{idx}"  # keep original class in filename
        save_img_path = os.path.join(images_out_dir, crop_name + ".jpg")
        cv2.imwrite(save_img_path, masked_cropped_img)

        # Normalize the shifted polygon relative to the cropped image
        cropped_h, cropped_w = masked_cropped_img.shape[:2]
        normalized_shifted_coords = []
        for x, y in shifted_pts.reshape(-1, 2):
            norm_x = x / cropped_w
            norm_y = y / cropped_h
            normalized_shifted_coords.extend([norm_x, norm_y])

        # Save the label: always use class 0 in the label content
        save_label_path = os.path.join(labels_out_dir, crop_name + ".txt")
        with open(save_label_path, 'w') as f:
            coord_str = ' '.join(f'{v:.6f}' for v in normalized_shifted_coords)
            f.write(f"0 {coord_str}\n")  # always class 0

        print(f"✅ Saved image: {save_img_path}")
        print(f"✅ Saved label (class 0): {save_label_path}")




def run_on_folder(images_dir, labels_dir, output_dir, draw_polygon=True):
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(images_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(images_dir, filename)
            label_filename = os.path.splitext(filename)[0] + '.txt'
            label_path = os.path.join(labels_dir, label_filename)

            if os.path.exists(label_path):
                process_image(image_path, label_path, output_dir, draw_polygon)
            else:
                print(f"⚠️ Label not found for {filename}")

# === Example Usage ===
if __name__ == "__main__":
    images_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_seg_v1\train\images"
    labels_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_seg_v1\train\labels"
    output_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_test"

    run_on_folder(images_dir, labels_dir, output_dir, draw_polygon=True)

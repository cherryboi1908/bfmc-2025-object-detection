import numpy as np 
import cv2 
from ultralytics import YOLO  # Import YOLO from ultralytics
import os
import shutil

def label_images_with_yolo(model_path, input_folder, output_folder):
    # Load YOLO model
    model = YOLO(model_path)
    

    # Iterate through all images in the input folder
    
    for file in os.listdir(input_folder):
        file_path = os.path.join(input_folder, file)
        if file.endswith(('.jpg', '.png', '.jpeg')):
            # Read image
            image = cv2.imread(file_path)

            # Predict using YOLO model
            results = model(image)

            # Write labels to YOLO format
            label_file_name = f"{file.split('.')[0]}.txt"
            label_file_path = os.path.join(output_folder, label_file_name)

            with open(label_file_path, 'w') as label_file:
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            x1, y1, x2, y2 = box.xyxy[0]
                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])
                            width = x2 - x1
                            height = y2 - y1
                            x_center = (x1 + x2) / 2
                            y_center = (y1 + y2) / 2

                            # Normalize coordinates
                            x_center /= image.shape[1]
                            y_center /= image.shape[0]
                            width /= image.shape[1]
                            height /= image.shape[0]

                            # Write to file
                            label_file.write(f"{class_id} {x_center} {y_center} {width} {height} \n")

# Example usage
model_path = r'D:\pleizsonoob\Others\bfmc\dataset\source\weight_25v5\best.onnx'
input_folder = r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_6\val\images'
output_folder = r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_6\val\labels'
label_images_with_yolo(model_path, input_folder, output_folder)

## Copy specific class
def copy_traffic_light_images(src_dir, dest_dir, target_class='13'):
    image_dest = os.path.join(dest_dir, 'images')
    label_dest = os.path.join(dest_dir, 'labels')

    os.makedirs(image_dest, exist_ok=True)
    os.makedirs(label_dest, exist_ok=True)
    src_labels = os.path.join(src_dir, 'labels')
    src_images = os.path.join(src_dir, 'images')
    label_files = [f for f in os.listdir(src_labels) if f.endswith('.txt')]

    copied_count = 0
    for label_file in label_files:
        label_path = os.path.join(src_labels, label_file)

        with open(label_path, 'r') as f:
            lines = f.readlines()

        # Keep only lines with class 12
        traffic_light_lines = [line for line in lines if line.strip().startswith(f"{target_class} ")]

        if traffic_light_lines:
            # Copy filtered label file
            new_label_path = os.path.join(label_dest, label_file)
            with open(new_label_path, 'w') as out_f:
                out_f.writelines(traffic_light_lines)

            # Copy corresponding image file
            image_file = label_file.replace('.txt', '.jpg')
            src_image_path = os.path.join(src_images, image_file)
            dest_image_path = os.path.join(image_dest, image_file)

            if os.path.exists(src_image_path):
                shutil.copy(src_image_path, dest_image_path)
                copied_count += 1
            else:
                print(f"Image not found: {src_image_path}")

    print(f"Copied {copied_count} traffic light image-label pairs to {dest_dir}")
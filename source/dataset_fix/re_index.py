import os
import shutil
import cv2

def index_fixed(folder_path): 
    ## Adding image path & label path
    image_path = folder_path + "\images"
    label_path = os.path.join(folder_path, "labels")

    ## Check the image file's name
    for filename in os.listdir(image_path):
        if filename.endswith('.jpg'):

            ## Create label file's name 
            label = os.path.join(label_path, filename.replace('.jpg','.txt'))

            ## If label exists, read the label content 
            if os.path.exists(label):
                with open(label, 'r') as f:
                    lines = f.readlines()
                
                ## Modify the label content
                modified_lines = []
                for line in lines: 
                    values= line.strip().split()

                    if int(values[0]) > 12: 
                        values[0] = '12'
                    modified_line = ' '.join(values) + '\n'
                    modified_lines.append(modified_line)
    
    
                with open(label, 'w') as f:
                    f.writelines(modified_lines)
                
                print(f"Modified label file: {label}")
    
                        

                
def modify_label(folder_path, target_path):
    # Define paths for images and labels
    target_image_path = os.path.join(target_path, "images")
    target_label_path = os.path.join(target_path, "labels")
    crosscheck_image_path = os.path.join(folder_path, "images")
    crosscheck_label_path = os.path.join(folder_path, "labels")

    # Iterate through target images
    for filename in os.listdir(target_image_path):
        if filename.endswith('.jpg'):
            # Remove the '.rf.' part from the filename
            cleaned_filename = filename.split('.rf.')[0]

            # Check if the same image exists in the cross-check dataset
            for filename_ in os.listdir(crosscheck_image_path):
                if filename_.endswith('.jpg'):
                    cleaned_filename_ = filename_.split('.rf.')[0]
                    if cleaned_filename == cleaned_filename_:
                        # Create paths for label files
                        target_label = os.path.join(target_label_path, filename.replace('.jpg','.txt'))
                        crosscheck_label = os.path.join(crosscheck_label_path, filename_.replace('.jpg','.txt'))

                        # Check if both label files exist
                        if os.path.exists(target_label) and os.path.exists(crosscheck_label):
                            # Read target label content
                            with open(target_label, 'r') as f:
                                lines = f.readlines()

                            # Modify the label content if necessary
                            modified_lines = []
                            for line in lines:
                                values = line.strip().split()

                                if int(values[0]) == 12:
                                    # Read cross-check label content
                                    with open(crosscheck_label, 'r') as f:
                                        crosscheck_lines = f.readlines()
                                    # Assuming the first line in crosscheck label is relevant
                                    crosscheck_values = crosscheck_lines[0].strip().split()
                                    values[0] = crosscheck_values[0]

                                modified_line = ' '.join(values) + '\n'
                                modified_lines.append(modified_line)

                            # Write modified lines back to the target label
                            with open(target_label, 'w') as f:
                                f.writelines(modified_lines)

                            print(f"Modified label file: {target_label}")

# Example usage
target_path = r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_5\test'
folder_path = r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_4\test'  # You need to specify this

# index_crosschecking(folder_path, target_path)

def index_crosschecking(target_path, target_class, qualified_class):
    dest_image_dir = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_3\images'
    dest_label_dir = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_3\labels'
    # Define paths for images and labels
    image_path = os.path.join(target_path, "images")
    # print(image_path)
    label_path = os.path.join(target_path, "labels")
     ## Check the image file's name
    tflight_image_dir = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\tflight'
    for filename in os.listdir(image_path):
        # print(filename)
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):

            ## Create label file's name 
            label = os.path.join(label_path, filename.replace('.jpg','.txt'))

            ## If label exists, read the label content 
            if os.path.exists(label):
                updated_lines = []
                with open(label, 'r') as f:
                    lines = f.readlines()
                
                for line in lines: 
                    values= line.strip().split()
                    if len(values) > 5: ## Polygon format 
                        # Handle polygon data
                        class_index = int(values[0])
                        class_name = target_class[class_index]
                        print(class_name)

                        

                        if class_name in qualified_class:
                            # Convert polygon to bounding box
                            points = [float(val) for val in values[1:]]  # Assuming points are x1, y1, x2, y2, ...
                            x_coords = points[::2]
                            y_coords = points[1::2]
                            xmin = min(x_coords)
                            ymin = min(y_coords)
                            xmax = max(x_coords)
                            ymax = max(y_coords)

                            # Update the class index based on qualified_class
                            new_class_index = qualified_class.index(class_name)

                            # Convert to xywh format
                            x_center = (xmin + xmax) / 2.0
                            y_center = (ymin + ymax) / 2.0
                            width = xmax - xmin
                            height = ymax - ymin

                            updated_line = f"{new_class_index} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                            updated_lines.append(updated_line)
                    else: ## bounding Box format
                        class_index = int(values[0])
                        if class_index < 0 or class_index >= len(target_class):
                            continue  # or log a warning
                        class_name = target_class[class_index]

                        if class_name == 'pedestrian':
                            continue 
                        
                        if class_name == 'trafficlight':
                            shutil.copy2(os.path.join(image_path, filename), os.path.join(tflight_image_dir, filename))

                        if class_name in qualified_class:
                        #     print()
                            new_class_index = qualified_class.index(class_name)
                            # Convert to xywh format
                            x_center, y_center, width, height = float(values[1]), float(values[2]), float(values[3]), float(values[4])

                            # Update the line with the new format
                            updated_line = f"{new_class_index} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                            updated_lines.append(updated_line)
                        

                if updated_lines:
                    # Write new label file
                    new_label_path = os.path.join(dest_label_dir, os.path.basename(label))
                    with open(new_label_path, 'w') as f:
                        f.writelines(updated_lines)

                    # Copy the image file
                    shutil.copy2(os.path.join(image_path, filename), os.path.join(dest_image_dir, filename))

def visualize_labels(image_dir, label_dir, class_names, max_images=10):
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    for idx, img_name in enumerate(image_files):
        if idx >= max_images:
            break

        image_path = os.path.join(image_dir, img_name)
        label_path = os.path.join(label_dir, img_name.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt'))

        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not read {image_path}")
            continue

        h, w = image.shape[:2]

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    class_idx = int(parts[0])
                    x_center, y_center, bbox_w, bbox_h = map(float, parts[1:])

                    # Convert xywh to xmin, ymin, xmax, ymax
                    xmin = int((x_center - bbox_w / 2) * w)
                    ymin = int((y_center - bbox_h / 2) * h)
                    xmax = int((x_center + bbox_w / 2) * w)
                    ymax = int((y_center + bbox_h / 2) * h)

                    # Draw bounding box and class label
                    color = (0, 255, 0)
                    cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color, 2)
                    label = class_names[class_idx]
                    cv2.putText(image, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Show image
        cv2.imshow("Label Preview", image)
        key = cv2.waitKey(0)
        if key == 27:  # ESC to break
            break

    cv2.destroyAllWindows()

def tflight_re_indexing(folder_path):

    image_path = os.path.join(folder_path, "images")
    label_path = os.path.join(folder_path, 'labels')

    label_files = os.listdir(label_path)
    for label_file in label_files:
        if not label_file.endswith('txt'):
            continue 
        label_file_path = os.path.join(label_path, label_file)
        with open(label_file_path, 'r') as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            label = line.strip().split() 
            class_id = int(label[0])
            new_class_id = class_id + 12 
            new_line = f"{new_class_id} " + " ".join(label[1:]) + "\n"
            new_lines.append(new_line)
        with open(label_file_path, 'w') as f_out:
            f_out.writelines(new_lines)

def re_classify(folder_path):
    image_path = os.path.join(folder_path, "images")
    label_path = os.path.join(folder_path, 'labels')

    label_files = os.listdir(label_path)
    for label_file in label_files:
        if not label_file.endswith('txt'):
            continue 
        label_file_path = os.path.join(label_path, label_file)
        with open(label_file_path, 'r') as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            label = line.strip().split() 
            class_id = int(label[0])
            if class_id == 0:
                new_class_id = 2 
            elif class_id == 1:
                new_class_id = 3
            elif class_id == 2: 
                new_class_id = 5
            elif class_id == 3: 
                new_class_id = 6
            elif class_id == 4:
                new_class_id = 11
            new_line = f"{new_class_id} " + " ".join(label[1:]) + "\n"
            new_lines.append(new_line)
        with open(label_file_path, 'w') as f_out:
            f_out.writelines(new_lines)


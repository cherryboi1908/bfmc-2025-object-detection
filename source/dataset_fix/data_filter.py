import os
import random

def filter_intersection_car_classes(folder_path, max_to_remove=None, fraction_to_remove=None): 
    image_path = os.path.join(folder_path, "images")
    label_path = os.path.join(folder_path, "labels")

    target_subset = {4}
    to_delete = []

    file_names = os.listdir(label_path)
    for file_name in file_names:
        if file_name.endswith('.txt'):
            label_file = os.path.join(label_path, file_name)
            with open(label_file, 'r') as f:
                lines = f.read().splitlines()
                classes = {int(line.split()[0]) for line in lines if line.strip()}
                if classes.issubset(target_subset):
                    image_file = os.path.join(image_path, file_name.replace('.txt', '.jpg'))
                    if os.path.exists(image_file):
                        to_delete.append((label_file, image_file))

    # Shuffle and trim the list based on user input
    random.shuffle(to_delete)
    if fraction_to_remove:
        k = int(len(to_delete) * fraction_to_remove)
        to_delete = to_delete[:k]
    elif max_to_remove:
        to_delete = to_delete[:max_to_remove]

    # Now delete
    remove_files = 0
    for label_file, image_file in to_delete:
        try:
            os.remove(label_file)
            if os.path.exists(image_file):
                os.remove(image_file)
            remove_files += 1
        except Exception as e:
            print(f"Error deleting {label_file} or {image_file}: {e}")

    print(f"Mission accomplished: {remove_files} random file pairs removed from {folder_path}")



def reduce_class4_lines_to_target(folder_path, target_class=4, target_instances=600):
    image_path = os.path.join(folder_path, "images")
    label_path = os.path.join(folder_path, "labels")

    # Step 1: collect all label files with their class4 line indices
    files_with_class4 = []
    total_class4_instances = 0

    for file_name in os.listdir(label_path):
        if not file_name.endswith('.txt'):
            continue
        label_file = os.path.join(label_path, file_name)
        with open(label_file, 'r') as f:
            lines = f.readlines()

        # Find indices of lines containing class 4
        class4_line_indices = [i for i, line in enumerate(lines) if line.strip().startswith(f"{target_class} ")]
        if class4_line_indices:
            files_with_class4.append((label_file, lines, class4_line_indices))
            total_class4_instances += len(class4_line_indices)

    print(f"Total class {target_class} instances before removal: {total_class4_instances}")

    if total_class4_instances <= target_instances:
        print(f"Already at or below target ({target_instances}) instances. No removal needed.")
        return

    to_remove = total_class4_instances - target_instances
    print(f"Need to remove approximately {to_remove} class {target_class} instances.")

    # Step 2: shuffle files to randomize removal order
    random.shuffle(files_with_class4)

    removed_instances = 0
    files_updated = 0
    files_deleted = 0

    for label_file, lines, class4_line_indices in files_with_class4:
        if removed_instances >= to_remove:
            break

        # Determine how many lines to remove from this file
        remaining_to_remove = to_remove - removed_instances
        # Remove min of available class4 lines or remaining needed
        remove_count = min(len(class4_line_indices), remaining_to_remove)

        # Remove first remove_count indices from class4_line_indices
        indices_to_remove = set(class4_line_indices[:remove_count])

        # Filter lines that are not in indices_to_remove
        new_lines = [line for i, line in enumerate(lines) if i not in indices_to_remove]

        # Write back or delete files if empty
        if new_lines:
            with open(label_file, 'w') as f:
                f.writelines(new_lines)
            files_updated += 1
        else:
            # Delete label and image file if empty after removal
            os.remove(label_file)
            image_file = os.path.join(image_path, os.path.basename(label_file).replace('.txt', '.jpg'))
            if os.path.exists(image_file):
                os.remove(image_file)
            files_deleted += 1

        removed_instances += remove_count

    print(f"Removed {removed_instances} instances of class {target_class}.")
    print(f"Updated {files_updated} label files, deleted {files_deleted} empty label+image files.")

# Example usage:
folder_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_7\train'
# reduce_class4_lines_to_target(folder_path, target_class=4, target_instances=200)


def classes_statitics(folder_path):
    image_path = os.path.join(folder_path,"images")
    label_path = os.path.join(folder_path,"labels")
    file_names = os.listdir(label_path)

    class_count = {}
    for file_name in file_names: 
        if file_name.endswith('.txt'):
            label_file = os.path.join(label_path, file_name)
            # print(file_name)
            with open(label_file, 'r') as f:
                lines = f.read().splitlines()
                classes = {int(line.split()[0])for line in lines if line.strip()}
                for cls in classes:
                    if cls in class_count:
                        class_count[cls] +=1
                    else:
                        class_count[cls] = 1
    # print("class_count:", np.sort(class_count))
    print("Classes statistics:")
    for cls, count in class_count.items():
        print(f"Class {cls}: {count} instances")

classes_statitics(folder_path)




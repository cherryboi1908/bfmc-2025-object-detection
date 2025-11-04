import os 
import shutil 

def copy_files(src_folder, dest_folder): 

    target_class = {2,3,5,6,7,11}
    src_img = os.path.join(src_folder, "images")
    dest_img = os.path.join(dest_folder, "images")

    src_labels = os.path.join(src_folder, "labels")
    dest_labels = os.path.join(dest_folder, "labels")
    
    if not os.path.exists(dest_img):
        os.makedirs(dest_img)
    if not os.path.exists(dest_labels):
        os.makedirs(dest_labels)
    
    src_labels_files = os.listdir(src_labels)
    for label_file in src_labels_files:
        if not  label_file.endswith('.txt'):
            continue
        label_path = os.path.join(src_labels, label_file)
        img_file = label_file.replace('.txt', '.jpg')
        img_path = os.path.join(src_img, img_file)
        with open(label_path, 'r') as f: 
            lines = f.readlines()
            # label = {int(line.split()[0]) for line in lines if line.strip()}
            label = [line for line in lines if line.strip() and int(line.split()[0]) in target_class]
            # print(label)
            if label:
            # Write the filtered labels
                with open(os.path.join(dest_labels, label_file), 'w') as f_out:
                    f_out.writelines(label)

                # Copy the image if it exists
                if os.path.exists(img_path):
                    shutil.copy(img_path, os.path.join(dest_img, img_file))
                else:
                    print(f"Image not found: {img_path}")   
        # break
    print(f"Files copied from {src_folder} to {dest_folder} for classes {target_class}")

folder_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_3'
dest_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\class_tobe_augmented'
copy_files(folder_path,dest_path)

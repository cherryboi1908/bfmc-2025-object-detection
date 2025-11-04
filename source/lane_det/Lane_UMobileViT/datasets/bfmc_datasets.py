import cv2
import numpy as np
import torch
import os
import random
import math

def convert_polygon2mask(labels, size):
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    for line in labels:
        index = int(line.split()[0])
        if index == 2:
            index = 0
            
        polygon = line.split()[1:]
        polygon = np.array(polygon, dtype=np.float32)
        polygon = polygon.reshape((-1,2))
        polygon = polygon.astype(np.float32)
        polygon = polygon*[size[0], size[1]]
        polygon = polygon.astype(np.int32)
        cv2.fillPoly(mask, [polygon], index+1)     
    return mask

class BFMCDataset(torch.utils.data.Dataset):
    def __init__(self,
                data_dir = r"C:\Users\ADMIN\Documents\MAIN_DOCUMENTS\HCMUT K21\BFMC\bfmc_2025\code\Lane_UMobileViT\data",
                valid = False,
                image_size = (640, 320)
                ):
        if valid:
            self.data_dir = os.path.join(data_dir, "valid")
        else:
            self.data_dir = os.path.join(data_dir, "train")
        
        self.image_size = image_size
        
        self.images_dir = os.path.join(self.data_dir, "images")
        self.labels_dir = os.path.join(self.data_dir, "labels")
        print(self.images_dir)
        self.images = os.listdir(self.images_dir)

    def __len__(self):
        
        return len(self.images)
    
    def __getitem__(self, index):
        
        image_name = self.images[index]
        image_path = os.path.join(self.images_dir, image_name)
        label_path = os.path.join(self.labels_dir, image_name.replace(".jpg", ".txt"))
        
        image = cv2.imread(image_path)
        image = cv2.resize(image, self.image_size)
        image = image/255
        
        with open(label_path, "r") as f:
            labels = f.readlines()
        
        mask = convert_polygon2mask(labels, size=self.image_size)
        
        mask = torch.tensor(mask).to(torch.long)
        # mask = torch.nn.functional.one_hot(mask, 4)
        
        image = torch.tensor(image).to(torch.float32)
        
        image = image.permute(2, 0, 1)
        # mask = mask.permute(2, 0, 1)
        
        return (image, mask)
    
if __name__ == "__main__":
    
    from torch.utils.data import DataLoader
    datasets = BFMCDataset()
    print(datasets.__len__())
    data_loader = DataLoader(datasets, 4)
    
    image, mask = next(iter(data_loader))
    print(image.shape, mask.shape)
import os 
import cv2
import numpy as np 
import torch 
from torch.utils.data import DataLoader
import cv2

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
                data_dir = r"D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_seg_v1",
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

def create_bbox_from_segment(): 
    
    dataset = BFMCDataset()
    lane_loader = DataLoader(dataset, batch_size=1)
    # image, mask = next(iter(lane_loader))
    for batch_indx, (image, mask) in enumerate(lane_loader):
        # print(mask.shape)

        img_tensor = image.squeeze(0)
        img_np = img_tensor.permute(1, 2, 0) 
        img_np = img_np.cpu().numpy()           # Convert to numpy
        img_np = (img_np * 255).astype('uint8') # Scale and convert type

        msk_np = mask.squeeze(0)
        msk_np = msk_np.cpu().numpy()           # Convert to numpy
        msk_np = (msk_np * 255).astype('uint8')

        print(msk_np)
        print(msk_np.shape)
        cv2.imshow("image", img_np)
        cv2.imshow("mask", msk_np)
        cv2.waitKey(100)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    create_bbox_from_segment()


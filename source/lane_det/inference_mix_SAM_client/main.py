from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import math
import time
import torch
import matplotlib.path as mpath
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

random.seed(43)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# DEVICE = "cpu"
    
def convert_rgb_to_bgr(color):
    """Convert RGB color to BGR color"""
    return color[2], color[1], color[0]

def bbox_percentage_inside(bbox1, bbox2):
    """Calculate percentage of bbox1 inside bbox2

    Args:
        bbox1 (list): box 1
        bbox2 (list): box 2

    Returns:
        float: percentage of bbox1 inside bbox2
    """                         
    # bbox1: [x_min1, y_min1, x_max1, y_max1]
    # bbox2: [x_min2, y_min2, x_max2, y_max2]

    area_bbox1 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

    x_min_intersect = max(bbox1[0], bbox2[0])
    y_min_intersect = max(bbox1[1], bbox2[1])
    x_max_intersect = min(bbox1[2], bbox2[2])
    y_max_intersect = min(bbox1[3], bbox2[3])

    if x_min_intersect < x_max_intersect and y_min_intersect < y_max_intersect:
        
        area_intersect = (x_max_intersect - x_min_intersect) * (y_max_intersect - y_min_intersect)
        percentage_inside = (area_intersect / area_bbox1)
    else:
        percentage_inside = 0.0

    return percentage_inside

def bbox_iou(bbox1, bbox2):
    """Calculate IoU of bbox1 and bbox2

    Args:
        bbox1 (list): box 1
        bbox2 (list): box 2

    Returns:
        float: IoU
    """
    # bbox1: [x_min1, y_min1, x_max1, y_max1]
    # bbox2: [x_min2, y_min2, x_max2, y_max2]

    x_min_intersect = max(bbox1[0], bbox2[0])
    y_min_intersect = max(bbox1[1], bbox2[1])
    x_max_intersect = min(bbox1[2], bbox2[2])
    y_max_intersect = min(bbox1[3], bbox2[3])

    if x_min_intersect < x_max_intersect and y_min_intersect < y_max_intersect:
        area_intersect = (x_max_intersect - x_min_intersect) * (y_max_intersect - y_min_intersect)
        area_bbox1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area_bbox2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        iou = area_intersect / (area_bbox1 + area_bbox2 - area_intersect)
    else:
        iou = 0.0

    return iou

def calculate_polygon_percentage_inside(polygon1, polygon2):
    # Create a Path object for polygon2
    path_polygon2 = mpath.Path(polygon2)
    
    # Count points of polygon1 inside polygon2
    points_inside = sum(path_polygon2.contains_point(point) for point in polygon1)
    
    # Calculate the percentage
    percentage_inside = (points_inside / len(polygon1)) * 100 if len(polygon1) > 0 else 0
    return percentage_inside

def get_contour(mask):
    """Get contours from mask

    Args:
        mask (np.array): Mask image

    Returns:
        list[np.array]: list polygons
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)        
    all_contours = []
    for contour in contours:
        epsilon = 0.001 * cv2.arcLength(contour, True)
        contour= cv2.approxPolyDP(contour, epsilon, True)
        all_contours.append(contour)
    
    return all_contours
    
def clean_mask(mask, height, width, median_blur=11):
    """
    Clean mask by removing small connected components
    
    args:
        mask (np.ndarray): mask polygon
        height (int): height of image
        width (int): width of image
    """
    mask_image = np.zeros((height, width), dtype=np.uint8)
    
    mask_image = cv2.fillPoly(mask_image, [mask], 255)
    mask_image = cv2.resize(mask_image, (1920, 1080))
    
    open_image = cv2.morphologyEx(mask_image, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    
    # close_image = cv2.morphologyEx(open_image, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    
    median_image = cv2.medianBlur(open_image, median_blur)
    
    # convert to binary image
    median_image[median_image < 255] = 0
    
    image = cv2.resize(median_image, (width, height))
    image = image.astype(np.uint8)

    contour = get_contour(image)

    return contour

def dilate_mask(mask, height, width):
    """
    Dilate mask
    
    args:
        mask (np.ndarray): mask polygon
        height (int): height of image
        width (int): width of image
    """
    mask_image = np.zeros((height, width), dtype=np.uint8)
    
    mask_image = cv2.fillPoly(mask_image, [mask], 255)
    mask_image = cv2.resize(mask_image, (1920, 1080))
    
    mask_image = cv2.dilate(mask_image, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10)), iterations=1)
    
    image = cv2.resize(mask_image, (width, height))
    image = image.astype(np.uint8)
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    contour =  cv2.approxPolyDP(contour, 0.001 * cv2.arcLength(contour, True), True)
    
    return contour

def convert_rgb_to_bgr(color):
    """Convert rgb color to bgr color

    Args:
        color (tuple): rgb color

    Returns:
        tuple: bgr color
    """
    return color[2], color[1], color[0]

def convert_hex_to_rgb(hex_color):
    """Convert hex color to rgb color

    Args:
        hex_color (str): hex color

    Returns:
        tuple: rgb color
    """
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def get_class_color(json_file):
    """Get class color from json file

    Args:
        json_file (str): json file

    Returns:
        dict: class color
    """
    with open(json_file) as f:
        data = json.load(f)['tools']
    
    class_color = {}
    for class_info in data:
        class_name = class_info['name']
        class_color[class_name] = convert_hex_to_rgb(class_info['color'])
    
    return class_color

class TeethLandMarkInfer:
    """	
    Class for teeth landmark inference
    
    args:
        yolo_model_path (str): path to yolo model
        sam_model_path (str): path to sam model
        conf (float): confidence threshold
        iou (float): iou threshold
    """	
    def __init__(self, 
                yolo_model_path:str,
                sam_model_path:str,
                sam_config_name:str,
                color_json_path: str = "color.json",
                conf:float = 0.25, 
                iou: float = 0.5):	
        self.iou = iou
        self.conf = conf

        # Load YOLO model
        self.yolo_model = YOLO(yolo_model_path).to(DEVICE)
        print("✅ YOLO ready")

        # Load SAM-2 model
        model = build_sam2(sam_config_name, sam_model_path, device=DEVICE)
        self.sam_predictor = SAM2ImagePredictor(model)
        print("✅ SAM-2 ready")

        # Load classes name and colors
        if os.path.exists(color_json_path):
            self.CLASS_COLORS = get_class_color(color_json_path)
        else:
            self.CLASS_COLORS = { 
            }
            classes_name = self.yolo_model.names
            for key in classes_name:
                self.CLASS_COLORS[classes_name[key]] = random.choices(range(256), k=3)
        
        # Classes SAM-2 predict
        self.SAM_CLASSES = [
            'Maxilla',
            'Mandible'
        ]
    def predict(self, image_path):
        """	
        Predict tooth landmarks
        
        args:
            image_path (str): path to image
        
        return:
            output_json (dict): output json data
        """
        t1 = time.time()
        orig_image = cv2.imread(image_path)
        height, width = orig_image.shape[:2]
        
        results = self.yolo_model.predict(image_path, conf=self.conf, iou=self.iou, show=False, retina_masks = True)
        img_rgb  = cv2.cvtColor(orig_image, cv2.COLOR_BGR2RGB).copy()

        self.sam_predictor.set_image(img_rgb)  

        result = results[0]
        
        classes_name = result.names
         
        output_json = []
        if result.masks is not None:
            
            for bbox, mask, id in zip(result.boxes.xyxy, result.masks.xy, result.boxes.cls):
                bbox = bbox.detach().cpu().numpy()
                name = classes_name[int(id)]
                
                _bbox = bbox[:4].astype(np.int32)

                
                if name in self.SAM_CLASSES:
                    x_center = (_bbox[0] + _bbox[2]) / 2
                    y_center = (_bbox[1] + _bbox[3]) / 2    
                    pts = np.array([[x_center, y_center]], dtype=np.int32)
                    labs = np.array([1])

                    with torch.no_grad(), torch.amp.autocast(device_type=DEVICE):
                        masks,_,_ = self.sam_predictor.predict(pts, labs, np.array([_bbox]), multimask_output=False)
                    
                    current_mask = masks[0]
                    current_mask = (current_mask*255).astype(np.uint8)

                    contours, _ = cv2.findContours(current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contour = max(contours, key=cv2.contourArea)
                    contour =  cv2.approxPolyDP(contour, 0.001 * cv2.arcLength(contour, True), True)
                    mask = contour
                    
                mask = mask.astype(np.int32)
                masks = clean_mask(mask, height, width)

                # masks = [mask]
                for mask in masks:
                    mask_binary = np.zeros((height, width), dtype=np.uint8)
                    mask_binary = cv2.fillPoly(mask_binary, [mask.reshape(-1, 2)], 255)

                    mask_binary = mask_binary.astype(bool)
                    
                    teeth_segmentation = {
                        "name": f"{name}",
                        "bbox": _bbox.reshape(1,-1).tolist(),
                        "polygon": [mask.reshape(1,-1).tolist()],
                        "mask":mask_binary,
                        
                    }

                    output_json.append(teeth_segmentation)
                
        delta = time.time() - t1
        print(f"Time: {delta}")
            
            
        return output_json
    
    def visualize(self, json_data, image_path):
        """	
        Visualize tooth landmarks
        
        args:
            json_data (dict): output json data
            image_path (str): path to image
            ratio (float): ratio for font size
        
        return:
            orig_image (np.ndarray): image with segmentations
        """
            
        
        orig_image = cv2.imread(image_path)
        pred_image = orig_image.copy()

        for data in json_data:
            name = data["name"]
            bbox = data["bbox"][0]
            mask = data["polygon"][0][0]
            mask = np.array(mask).reshape(-1, 2)
            mask = mask.astype(np.int32)
            binary_mask = data["mask"]

            # print(self.CLASS_COLORS[name])
            # orig_image = cv2.fillPoly(orig_image, [mask], self.CLASS_COLORS[name])
            pred_image = self.blend(pred_image, binary_mask, self.CLASS_COLORS[name])
        
        stack_image = np.hstack((orig_image, pred_image))

        return stack_image
        
    def blend(self, img, mask_bool, colour, alpha=0.35):
        img[mask_bool] = ((1-alpha)*img[mask_bool] + alpha*np.array(colour)).astype(np.uint8)
        return img
    
# Load model
if __name__ == '__main__':
    import json
    import os
    
    # Load model
    root_dir = os.path.dirname(os.path.abspath(__file__))
    yolo_model_path = os.path.join(root_dir, "model/tooth_landmark__25_05_20__640_n.pt")
    sam_model_path = os.path.join(root_dir, "model/SAM__t__25_05_20.pt")

    sam_model_type = os.path.basename(sam_model_path).split("__")[1].split(".")[0]
    yolo_model_type = os.path.basename(yolo_model_path).split("__")[-1].split(".")[0]

    sam_config_name = os.path.join(root_dir, f"sam2/configs/sam2.1/sam2.1_hiera_{sam_model_type}.yaml")

    teeth_landmark_model = TeethLandMarkInfer(
                                yolo_model_path=yolo_model_path,
                                sam_model_path=sam_model_path,
                                sam_config_name=sam_config_name
                                )

    image_path = "sample_test/test_image_2.jpg"
    output_json = teeth_landmark_model.predict(image_path)
    # print(output_json)
    out_img = teeth_landmark_model.visualize(output_json, image_path)

    cv2.imwrite(f"./predicted/{image_path.split('.')[0]}_segmented.jpg", out_img)   

    out_img = cv2.resize(out_img, (720*2, 480))
    cv2.imshow('Results', out_img)
    cv2.waitKey(0)

        
    # image_dir = r"E:\Workspace\medical\OPG_Tooth_Landmark\data\50-Test\Test2"
    
    # output_dir = "./predicted/output_test_50_sample_YOLO_{}_SAM_{}".format(yolo_model_type, sam_model_type)
    # os.makedirs(output_dir, exist_ok=True)
    # # os.makedirs("output_json", exist_ok=True)
    
    # for img_name in os.listdir(image_dir):
    #     if "segmented" in img_name:
    #         continue
    #     image_path = os.path.join(image_dir, img_name)
    #     output_json = teeth_landmark_model.predict(image_path)
        
    #     out_img = teeth_landmark_model.visualize(output_json, image_path)
        
    #     cv2.imwrite(os.path.join(output_dir, img_name), out_img)   
        
    #     out_img = cv2.resize(out_img, (720*2, 480))
    #     cv2.imshow('Results', out_img)
    #     cv2.waitKey(100)
        
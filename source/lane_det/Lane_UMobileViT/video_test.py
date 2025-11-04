from model.umobilevit import umobilevit
from ultralytics import YOLO
import numpy as np
import torch
import cv2

BACKBONE_CONFIGS = {
    "in_channels": 3,
    "d_model": 64,
    "expansion_factor": 3,
    "patch_size": (2, 2),
    "dropout_p": 0.1,
    "norm_num_groups": 1,   
    "bias": True, 
    "num_transformer_block": 2,
    "initializer": "he_uniform",
    "dtype": None
}

head = "single"
OUT_CHANNELS = 3

model_kwargs = {
    "out_channels": OUT_CHANNELS,
    "alpha": 0.25,
    "device": "cuda",
    **BACKBONE_CONFIGS
}

color = [
    (255, 0, 0),
    (0, 255, 255)
]


def get_mask(frames, image):
    orig_h, orig_w = image.shape[:2]
    print(orig_h, orig_w)
    for frame in frames:
        masks = frame.masks
        if masks is not None:
                for seg in masks.xy:  # list of [N,2] arrays
                    pts = np.array(seg, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                    # Optional: fill polygon
                    # cv2.fillPoly(image, [pts], color=(0, 255, 0))

    # Show or save result
    cv2.imshow("Result", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import os
    
    images_dir = r"D:\pleizsonoob\Projects\BFMC_2025\Processors\coco_converted\images"

    video_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\videos\new_lane.avi'
    
    # model = umobilevit(
    #     head=head,
    #     # pretrained_head=pretrained_head,
    #     # weights_path=check_point,
    #     **model_kwargs
    # )
    model = YOLO(r"D:\pleizsonoob\Projects\BFMC_2025\Processors\outputs\kaggle\working\finals\runs\detect\2025-05-20_23-16-21\weights\best.pt")
    
    # weight_path = r"D:\pleizsonoob\Projects\BFMC_2025\Processors\outputs\kaggle\working\finals\runs\detect\2025-05-20_23-16-21\weights\best.pt"
    
    # weights = torch.load(weight_path, weights_only=True)
    
    # model.load_state_dict(weights["model_state_dict"])
    model.eval()
    print(model.task)
    
    results = model(r"D:\pleizsonoob\Projects\BFMC_2025\Processors\coco_converted\images\0a8d30c2-86d1-4853-b444-8fc608931cf6_png_jpg.rf.229d6d1ad32c164c9ea1c2d6d04c01fd.jpg")
    # cap = cv2.VideoCapture(video_path)
    # # print("check")
    # print(cap)
    # for r in results:
    #     print(r.masks)
    # while cap.isOpened():
    image = cv2.imread(r"D:\pleizsonoob\Projects\BFMC_2025\Processors\coco_converted\images\0a8d30c2-86d1-4853-b444-8fc608931cf6_png_jpg.rf.229d6d1ad32c164c9ea1c2d6d04c01fd.jpg")
    # orig_h, orig_w = image.shape[:2]
    # print(orig_h, orig_w)
    # for result in results:
    #     masks = result.masks
    #     if masks is not None:
    #             for seg in masks.xy:  # list of [N,2] arrays
    #                 pts = np.array(seg, dtype=np.int32).reshape((-1, 1, 2))
    #                 cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    #                 # Optional: fill polygon
    #                 # cv2.fillPoly(image, [pts], color=(0, 255, 0))

    # # Show or save result
    # cv2.imshow("Result", image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    #     _, image_origin = cap.read()
    #     # print(image_origin)   
    #     image_origin = cv2.resize(image_origin, (640, 320))
    #     # print(image_origin)
    #     image = image_origin.copy()/255
    #     # image = torch.tensor(image, dtype=torch.float32)
    #     # cv2.imshow("test", image)
    #     outputs = model(image)
    #     r = outputs[0].masks
    #     print(r)
    #     # print(output)
        # image = image.permute(2, 0, 1)
        
        # image = image.unsqueeze(0)
        
        # output = model.forward(image.to("cuda"))
        
        # output = output.squeeze(0)
        # output = torch.argmax(output, 0)
        
        # output = output.detach().cpu().numpy()

        # mask = np.zeros((320, 640), dtype=np.uint8)
        
        # mask[output == 2] = 255
        
        # # Find contours in the mask
        # contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # image_contour = np.zeros((320, 640, 3), dtype=np.uint8)

        # image_contour = cv2.fillPoly(image_contour, contours, (255,255,255))

        # image_contour = cv2.morphologyEx(image_contour, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # image_contour = cv2.morphologyEx(image_contour, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


        # for i in range(1, 3):
        #     image_origin[output==i] = color[i-1]
        

        # image_origin = image_origin.astype(np.uint8)
        
        # image_contour = image_contour.astype(np.uint8)
    

        # # Convert to grayscale
        # gray = cv2.cvtColor(image_contour, cv2.COLOR_BGR2GRAY)

        # # Apply thresholding to get a binary image
        # _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # # Find contours
        # contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                
        # # Loop through contours and calculate centroids
        # contour = max(contours, key=cv2.contourArea)
        
        # # Draw Contours 
        # cv2.drawContours(image_contour, [contour], -1, (0, 0, 255), 2)

        # M = cv2.moments(contour)
            
        #     # Check if the contour has area (to avoid division by zero)
        # if M["m00"] != 0:
        #     cX = int(M["m10"] / M["m00"])
        #     cY = int(M["m01"] / M["m00"])
            

        #     # Draw a circle at the centroid
        #     cv2.circle(image_contour, (cX, cY), 5, (0, 255, 0), -1)

        #     cv2.circle(image_origin, (cX, cY), 5, (0, 255, 0), -1)
                
        #     # Display the centroid coordinates
        #     cv2.putText(image_contour, f"({cX}, {cY})", (cX - 25, cY - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # cv2.imshow("mask", image_contour)
        # cv2.imshow("check", image_origin)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break



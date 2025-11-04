from model.umobilevit import umobilevit
import numpy as np
import torch
import cv2
import time

class LaneProcessing():

    def __init__(self, model): 
        self.__model = model

    def load_lane_model(self, weight_path, head, model_kwargs, color):

        self._weight_path = weight_path
        self.head = head 
        self.model_kwargs = model_kwargs
        self.color = color 
        self.__model = umobilevit(head=head,** model_kwargs)
        self.__weights = torch.load(weight_path, weights_only=True)

        # Load model params 
        self.__model.load_state_dict(self.__weights["model_state_dict"])

    def process_lane(self, frame): 

        # Process the frame 
        image_origin = cv2.resize(frame, (640, 320))
        frame = image_origin.copy()/255
        frame = torch.tensor(frame, dtype=torch.float32)
        frame = frame.permute(2, 0, 1)
        frame = frame.unsqueeze(0)

        # Process with model 
        output = self.__model.forward(frame.to("cuda"))
        output = output.squeeze(0)
        output = torch.argmax(output, 0)
        output = output.detach().cpu().numpy()

        # Apply Mask 
        mask = np.zeros((320, 640), dtype=np.uint8)
        mask[output == 2] = 255
        
        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        image_contour = np.zeros((320, 640, 3), dtype=np.uint8)

        # Smoothen the contours 
        image_contour = cv2.fillPoly(image_contour, contours, (255,255,255))
        image_contour = cv2.morphologyEx(image_contour, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        image_contour = cv2.morphologyEx(image_contour, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        # Color lane and line
        for i in range(1, 3):
            image_origin[output==i] = self.color[i-1]
        
        image_origin = image_origin.astype(np.uint8)
        image_contour = image_contour.astype(np.uint8)

        # Convert to grayscale
        gray = cv2.cvtColor(image_contour, cv2.COLOR_BGR2GRAY)

        # Apply thresholding to get a binary image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find contours 
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
        # Choose max contours for lane
        contour = max(contours, key=cv2.contourArea)

        # Create a blank mask to hold only the maximum contour
        max_contour_mask = np.zeros_like(image_origin)

        # Draw the maximum contour on the blank mask
        cv2.drawContours(max_contour_mask, [contour], -1, (255, 255, 255), thickness=cv2.FILLED)
        
        # Overlay the mask onto the original image
        overlay = cv2.addWeighted(image_origin, 1.0, max_contour_mask, 0.5, 0)

        # Optionally draw the contour outline for visualization
        cv2.drawContours(overlay, [contour], -1, (0, 0, 255), thickness=2)

        # Calculate the moments of the contour 
        M = cv2.moments(contour)
            
        # Check if the contour has area (to avoid division by zero)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            cv2.circle(image_origin, (cX, cY), 5, (0, 255, 0), -1)

            return (cX, cY), image_origin
        
if __name__ == "__main__":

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

    weight_path = r"D:\pleizsonoob\Others\bfmc\lane_det\Lane_UMobileViT\weights\bfmc\scale_0.25\2025_03_06_18_17\last.pth"

    video_path = r'D:\pleizsonoob\Others\bfmc\lane_det\Lane_UMobileViT\video\test.avi'

    cap = cv2.VideoCapture(video_path)
    model = umobilevit()
    lane_processor = LaneProcessing(model)
    lane_processor.load_lane_model(weight_path, head, model_kwargs, color)
    
    fps = 0

    while cap.isOpened():

        frame_start_time = time.time()

        _,frame = cap.read()  
        
        frame_end_time = time.time()

        output, img = lane_processor.process_lane(frame)

        # Calculate FPS
        fps = 1 / (frame_end_time - frame_start_time)
        
        # Display FPS on the frame
        cv2.putText(img, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show processed frame
        cv2.imshow("Processed Frame", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break   
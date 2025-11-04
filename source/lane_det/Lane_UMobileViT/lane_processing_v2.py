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
    
    def contour_collect(self, output, frame):

        class_contours = []

        # Color lane and line
        for i in range(1, 3):

            mask = np.zeros((320, 640), dtype=np.uint8)

            ## Adjust area where contour occurs // where class is segmented
            frame[output==i] = self.color[i-1]

            # Apply mask 
            mask[output==i] = 255

            ## Find contour according to mask 
            contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Create an contour area 
            frame_contour = np.zeros((320, 640, 3), dtype=np.uint8)

            # Smoothen the contour
            frame_contour = cv2.fillPoly(frame_contour, contours, (255,255,255))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            frame_contour = cv2.morphologyEx(frame_contour, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

            frame_contour = frame_contour.astype(np.uint8)

            # Convert to grayscale
            gray_contour = cv2.cvtColor(frame_contour, cv2.COLOR_BGR2GRAY)

            # Apply thresholding to get a binary image
            _, contour_thresh = cv2.threshold(gray_contour, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Find contours 
            contours, _ = cv2.findContours(contour_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            class_contours.append(contours)

        return class_contours, frame
    
    def find_moment(self, contour):
         # Calculate the moments of the contour 
        M = cv2.moments(contour)
            
        # Check if the contour has area (to avoid division by zero)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            # cv2.circle(frame, (cX, cY), 5, (0, 255, 0), -1)

            return (cX, cY)

    def find_center_point(self, contours, _center, bias_y):
        line_center = -1        
        # Choose max contours for line
        if len(contours[0]) >=2:

            line_contours = sorted(contours[0], key=cv2.contourArea)

            # Process Line 1 
            line_1 = line_contours[-1]
            min_x1,_ = min(line_1[:, 0].tolist())
            max_x1,_ = max(line_1[:, 0].tolist())
            (cX_1, _)= self.find_moment(line_1)
            
            # Process Line 2
            line_2 = line_contours[-2]
            min_x2,_ = min(line_2[:, 0].tolist())
            max_x2,_ = max(line_2[:, 0].tolist())
            (cX_2, _)= self.find_moment(line_2)

            # x2 right x1 left:
            if min_x1 < min_x2:
                if min_x1 < _center and max_x2 > _center:
                    line_center = (cX_1 + cX_2)/2

            # x2 left x1 right:
            else:
                if max_x1 > _center and min_x2 < _center:
                    line_center = (cX_1 + cX_2)/2

            lane_contours = contours[1]

            lane_contour = max(lane_contours, key=cv2.contourArea)
            
            epsilon = 0.001 * cv2.arcLength(lane_contour, True)  # Adjust the factor as needed
            lane_contour = cv2.approxPolyDP(lane_contour, epsilon, True)

            # Find middle point
            (lane_center_x, lane_center_y) = self.find_moment(lane_contour)
            if (lane_center_x, lane_center_y) is not None: 
                if line_center != -1: 
                    center = (int((line_center + lane_center_x)/2), lane_center_y)
                else: 
                    center = (lane_center_x, lane_center_y)
            else: 
                center = (_center, bias_y)
        elif len(contours[0]) == 1:

            # Cross Check with Lane Contour
            _lane_contour = max(contours[1], key=cv2.contourArea)
            min_x_lane,_ = min(_lane_contour[:, 0].tolist())
            max_x_lane,_ = max(_lane_contour[:, 0].tolist())
            cX_lane, cY_lane = self.find_moment(_lane_contour)


            # Extract Line Contour
            _line_contour = contours[0][-1]
            min_x_line,_ = min(_line_contour[:, 0].tolist())
            max_x_line,_ = max(_line_contour[:, 0].tolist())
            cX_line, cY_line = self.find_moment(_line_contour)
            # print(min_x_line, max_x_lane, max_x_line, min_x_lane)
            # # Left line case
            if cX_line < cX_lane: 
                print('left_line', cX_lane, cX_line, min_x_lane, max_x_lane,min_x_line, max_x_line)
                if max_x_lane >= (cX_lane + (cX_lane-cX_line)):
                    print('True_Left')
            else:
                print('right_line',cX_lane, cX_line, min_x_lane, max_x_lane, min_x_line, max_x_line)
                if min_x_lane <= (cX_lane - (cX_line - cX_lane)):
                    print('True_right') 
            #     if max_x_lane > center + 37: # actual 1 line 
            #         center = (_center, bias_y)
            #     else: 
            
            center = (_center, bias_y)
                    

        else:
            center = (_center, bias_y)

        return center
        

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

        contours, frame = self.contour_collect(output, image_origin)

        ## Process Center Point 
        _center = 320 
        bias_y = 160
        center_point = self.find_center_point(contours, _center, bias_y)

        return center_point, frame
        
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

        middle_point, output_frame = lane_processor.process_lane(frame)
        middle_point = list(middle_point) 
        # Calculate FPS
        fps = 1 / (frame_end_time - frame_start_time)
        
        cv2.circle(output_frame, (middle_point[0], middle_point[1]), 5, (0, 255, 0), -1)
        # Display FPS on the frame
        cv2.putText(output_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show processed frame
        cv2.imshow("Processed Frame", output_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break   
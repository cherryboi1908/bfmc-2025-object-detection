import numpy as np 
import cv2 
import torch 
from ultralytics import YOLO  # Import YOLO from ultralytics
import os
import onnxruntime as ort
import time


class SignProcessing:
    def __init__(self, model): 
        self.model = model 

    def sign_process(self, frame):
        # frame = cv2.imread(frame)
        # Use the predict method with the saved frame as a file path
        results = self.model.predict(frame)
        detections = []
        
        for result in results:  # Iterate through the list of Results objects
            boxes = result.boxes  # Bounding boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]  # Get the bounding box coordinates
                    conf = box.conf[0]  # Get the confidence score
                    cls = box.cls[0]  # Get the class ID
                    if conf > 0.55:
                        # Convert tensor values to Python types
                        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                        conf = float(conf)
                        cls = int(cls)
                        # Draw bounding box and label on the image
                        # cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        # label = f"{self.model.names[cls]} {conf:.2f}"
                        # cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        detections.append((x1, y1, x2, y2, conf, cls))
        if detections:
            
            return detections  # Return the first detection if any
        else:
            return None  # Or return default values if no detections

if __name__ == "__main__":
    # video_path = r'D:\pleizsonoob\Others\bfmc\dataset\videos\output_video1715954893.3691862.avi'
    onnx_model = YOLO(r'D:\pleizsonoob\Projects\BFMC_2025\Processors\source\weighs\25v8\best.onnx')
    sign_processor = SignProcessing(onnx_model)
    cap = cv2.VideoCapture(0)
    
    fps = 0
    frame_count = 0
    start_time = time.time()
    
    while cap.isOpened():

        _,frame = cap.read()
        if frame is None:
            break

        frame_end_time = time.time()

        output = sign_processor.sign_process(frame)
        # print(cls)
        # # Draw bounding box and label on the image
        if output is not None:
            (x1, y1, x2, y2, conf, cls) = output

            label = f"{sign_processor.model.names[cls]} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Calculate FPS
        frame_count += 1
        if frame_count % 10 == 0:  # Calculate FPS every 10 frames
            end_time = time.time()
            fps = frame_count / (end_time - start_time)
            start_time = end_time
            frame_count = 0

        # Display FPS on the frame
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show processed frame
        if frame is not None:
            cv2.imshow("Processed Frame", frame)
        else:
            print("Frame is None.")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break   




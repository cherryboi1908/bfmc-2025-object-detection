from object_det_real_time import SignProcessing
from ultralytics import YOLO
import cv2 
import time
import os



if __name__ == "__main__": 
    video_path = r'D:\pleizsonoob\Projects\BFMC_2025\processors\videos\keep\part2.avi'
    model_path = r'D:\pleizsonoob\Projects\BFMC_2025\processors\outputs\2025-06-18_04-51-16\weights\best.onnx'
    output_video_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\videos\processed_output.avi'  # Your output path

    yolo_model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
     # Get original video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, original_fps, (frame_width, frame_height))

    frame_count = 0 
    fps = 0 
    start_time = time.time()

    while cap.isOpened():
        _, frame = cap.read()
        if frame is None:
            break
        frame_end_time = time.time()
        sign_processor = SignProcessing(yolo_model)
        output_frame = sign_processor.sign_process(frame)
        if output_frame is not None:
            for detection in output_frame:
                
                x1, y1, x2, y2, conf, cls = detection

                label = f"{sign_processor.model.names[cls]} {conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                # Show processed frame
            

        # Calculate FPS
        frame_count += 1
        if frame_count % 10 == 0:  # Calculate FPS every 10 frames
            end_time = time.time()
            fps = frame_count / (end_time - start_time)
            start_time = end_time
            frame_count = 0

        # Display FPS on the frame
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if frame is not None:
            cv2.imshow("Processed Frame", frame)
        else:
            print("Frame is None.")
        if cv2.waitKey(1) & 0xFF == ord('q'):

            break   
    cap.release()
    out.release()
    cv2.destroyAllWindows()

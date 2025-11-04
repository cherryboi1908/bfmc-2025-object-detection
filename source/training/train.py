from ultralytics import YOLO

# Load a YOLO model (e.g., YOLOv8n for "nano" version)
model = YOLO("./yolo11n-seg.yaml")  # Pretrained model, replace with 'yolov8s.pt', 'yolov8m.pt', etc.

# Train the model
model.train(
    data="./lane_segmentation_4_clases-7/data.yaml",       # Path to your data configuration file
    epochs=50,              # Number of training epochs
    imgsz=640,              # Image size for training
    batch=0.6,               # Batch size
    name="lane_segment",     # Name of the training run
    workers=4,
    # classes = [0,1,3]# Number of workers for data loading

)
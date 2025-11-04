
from ultralytics import YOLO
from datetime import datetime, timedelta
import os


# Load the model
model = YOLO(r"./yolo11n-seg.yaml")
# Settings
epochs = 50
data = './lane_segmentation_4_clases-5/data.yaml'
project = '/runs/segment'
os.makedirs(project, exist_ok=True)

# Use timestamp for unique run name
end_time = datetime.now() + timedelta(hours=12)
name = end_time.strftime("%Y-%m-%d_%H-%M-%S")

# Train the model
results = model.train(
    data=data,
    epochs=epochs,
    imgsz=640,
    workers=0,
    batch=16,
    optimizer='AdamW',           # AdamW not supported, use 'Adam' or 'SGD'
    project=project,
    name=name,
    close_mosaic=int(0.2 * epochs),
    degrees=10,
    translate=0.1,
    scale=0.4,
    shear=5,
    fliplr=0.25,
    hsv_h=0.01,
    hsv_s=0.05,
    hsv_v=0.05,
    # classes=[i for i in range(18) if i != 6]  # exclude 'lane' class
    # Removed: lr_scheduler, weight_decay, save_best
)
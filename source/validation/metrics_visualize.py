from ultralytics import YOLO
import cv2
import torch

# Load model
model = YOLO(r'D:\pleizsonoob\Projects\BFMC_2025\Processors\source\weighs\25v8\kaggle\working\finals\runs\segment\2025-05-28_23-34-58\weights\best.pt')

# # Load image
# img_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_3\images\1_Color_png.rf.a997495f924fa60adfe50423833bf878.jpg'
# results = model(img_path)  # Inference
# qualified_class = ['car', 'crosswalk', 'highway_entry', 'highway_exit', 'intersection', 'no_entry', 'onewayroad', 'parking', 'pedestrian', 'priority', 'roundabout', 'stop', 'trafficlight_green', 'trafficlight_red', 'trafficlight_yellow']
# # Visualize predictions (draw bboxes + class indices)
# for r in results:
#     img = r.orig_img.copy()
#     for box in r.boxes:
#         x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#         cls = int(box.cls[0])
#         conf = float(box.conf[0])
#         label = f'{cls} ({conf:.2f})'
#         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

#     # Show the image
#     cv2.imshow('Detection', img)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()
metrics = model.val(data=r"D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_4\obdet_v25_5_4\data.yaml", imgsz=640, batch=16, conf=0.25, iou=0.6, device="1") # assumes `model` has been loaded
print(metrics.box.map)  # mAP50-95
print(metrics.box.map50)  # mAP50
print(metrics.box.map75)  # mAP75
print(metrics.box.maps)  # list of mAP50-95 for each category

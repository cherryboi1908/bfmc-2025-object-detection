from ultralytics import YOLO
import os

# Tải mô hình gốc
original_model = YOLO(r'D:\pleizsonoob\Others\bfmc\dataset\source\weight_25v6\best.pt')

# Tải mô hình đã được pruning
pruned_model = YOLO(r'D:\pleizsonoob\Others\bfmc\dataset\source\weight_25v6\pruned_yolov8_model.pth')

# Đánh giá hiệu suất trên tập dữ liệu kiểm tra
original_results = original_model.eval(data=r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_5\data.yaml')
pruned_results = pruned_model.eval(data=r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_5\data.yaml')

# In kết quả
print("Original Model Results:", original_results)
print("Pruned Model Results:", pruned_results)

# So sánh kích thước mô hình
original_size = os.path.getsize('original_model.pt')
pruned_size = os.path.getsize('pruned_model.pt')
print(f"Original Model Size: {original_size} bytes")
print(f"Pruned Model Size: {pruned_size} bytes")

# Đo tốc độ suy luận
import time

# Đo thời gian suy luận cho mô hình gốc
start_time = time.time()
original_model.infer(r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_5\test\images\22ed78b3-frame_1104_jpg.rf.ff283c8de8b035e8086e707defb494d2.jpg')
end_time = time.time()
print(f"Original Model Inference Time: {end_time - start_time} seconds")

# Đo thời gian suy luận cho mô hình đã được pruning
start_time = time.time()
pruned_model.infer(r'D:\pleizsonoob\Others\bfmc\dataset\obdet_v25_5\test\images\22ed78b3-frame_1104_jpg.rf.ff283c8de8b035e8086e707defb494d2.jpg')
end_time = time.time()
print(f"Pruned Model Inference Time: {end_time - start_time} seconds")
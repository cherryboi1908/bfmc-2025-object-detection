import torch 
import onnx 
import numpy as np 
from ultralytics import YOLO
import onnxruntime
import torch.nn.utils.prune as prune

model = YOLO(r'D:\pleizsonoob\Others\bfmc\dataset\source\weight_25v6\best.pt')

for name, module in model.named_modules():
        # prune 20% of connections in all 2D-conv layers
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=0.1)
        # prune 40% of connections in all linear layers
        elif isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name='weight', amount=0.1)

for name, module in model.model.named_modules():
    if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):

        prune.remove(module, 'weight')

model.eval()
model.to("cuda")
# ckpt = {

#             'model': model.model,
#             'train_args': {},  # save as dict
# }

torch.save(model, r'D:\pleizsonoob\Others\bfmc\dataset\source\weight_25v6\pruned_yolov8_model.pt')






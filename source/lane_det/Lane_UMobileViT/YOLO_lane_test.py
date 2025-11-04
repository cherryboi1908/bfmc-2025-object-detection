from ultralytics import YOLO
import numpy as np
import torch
import cv2


def get_mask(frames, image):
    # orig_h, orig_w = image.shape[:2]
    # print(orig_h, orig_w)
    for frame in frames:
        masks = frame.masks
        if masks is not None:
                # for seg in masks.xy:  # list of [N,2] arrays
            confs = frame.boxes.conf.cpu().numpy()  # Confidence scores for each detection
            for seg, conf in zip(masks.xy, confs):
                if conf < 0.4:
                    continue
                pts = np.array(seg, dtype=np.int32).reshape((-1, 1, 2))
                # print(pts)
                # area = cv2.contourArea(pts)
                # if area < 1000:
                #     continue
                cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                    # Optional: fill polygon
                    # cv2.fillPoly(image, [pts], color=(0, 255, 0))

    return image
    # # Show or save result
    # cv2.imshow("Result", image)
    # cv2.waitKey(10)
    # cv2.destroyAllWindows()

# def get_mask(frames, image, conf_threshold=0.65, area_threshold=1000, min_box_size=30, min_contour_len=30):
#     for frame in frames:
#         masks = frame.masks
#         if masks is None:
#             continue

#         confs = frame.boxes.conf.cpu().numpy()
#         boxes = frame.boxes.xywh.cpu().numpy()
#         class_ids = frame.boxes.cls.cpu().numpy()

#         for seg, conf, box, cls_id in zip(masks.xy, confs, boxes, class_ids):
#             if conf < conf_threshold:
#                 continue

#             # Convert contour
#             pts = np.array(seg, dtype=np.int32).reshape((-1, 1, 2))

#             # Remove short contours
#             if len(pts) < min_contour_len:
#                 continue

#             # Filter by bounding box size
#             _, _, w, h = box
#             if w < min_box_size or h < min_box_size:
#                 continue

#             # Area filter (skip if not a valid closed shape)
#             area = cv2.contourArea(pts)
#             if area < area_threshold:
#                 continue

#             # Simplify the contour (optional)
#             epsilon = 0.005 * cv2.arcLength(pts, True)
#             approx = cv2.approxPolyDP(pts, epsilon, True)

#             # Final draw
#             cv2.polylines(image, [approx], isClosed=True, color=(0, 255, 0), thickness=2)
#             print(f"Conf: {conf:.2f}, Area: {area:.1f}, ContourLen: {len(pts)}, Box: ({w:.1f},{h:.1f})")


#     return image




if __name__ == "__main__":
     
    video_path = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\videos\test_set\part2.avi'
    model = YOLO(r"D:\pleizsonoob\Projects\BFMC_2025\Processors\outputs\kaggle\working\finals\runs\detect\2025-05-20_23-05-08\weights\best.pt")
    model.eval()
    print(model.task)

    # Load Video
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        _, image = cap.read()
        if image is None:
            break 
        frames = model(image)
        output = get_mask(frames, image)
        # if output is not None:
        #     frame = cv2.polylines(image,[output], isClosed=True, color=(0,255,0), thickness=2)
        cv2.imshow("Processed Frame", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break   
    cap.release()
    cv2.destroyAllWindows()

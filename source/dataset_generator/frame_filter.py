import os 
import msvcrt
import cv2
import shutil 

## Delete frames
def frame_filter(frame_folder):
    frame_files = os.listdir(frame_folder)
    for frame_file in frame_files:
        if frame_file.endswith('.jpg'):
            frame_file_path = os.path.join(frame_folder, frame_file)
            print(f"\nCurrent file: {frame_file_path}")

            # Display the image
            img = cv2.imread(frame_file_path)
            cv2.imshow('Frame', img)

            # Chờ người dùng nhấn phím
            key = cv2.waitKey(0)

            # Kiểm tra xem người dùng có nhấn phím 't' hay không
            if key == ord("t"):
                os.remove(frame_file_path)
                print(f"Đã xóa tệp {frame_file}")
            elif key == ord("r"):
                print(f"Đã giữ lại tệp {frame_file}")
        
    cv2.destroyAllWindows()  # Ensure all windows are closed at the end

# # for i in range(12):
# #     frame_folder = f'D:\pleizsonoob\Others\\bfmc\dataset\\frame_saved\\vid_{i+1}'
# #     frame_filter(frame_folder)
# #     print(f"Frame filtering completed for video {i+1}")
# frame_folder = r'D:\pleizsonoob\Projects\BFMC_2025\Processors\dataset\obdet_v25_10'
# frame_filter(frame_folder)

def split_video_into_frames(video_path, output_folder):
    # Create the output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    # Check if the video opened successfully
    if not cap.isOpened():
        print("Error: Could not open video.")
        return
    # Read the video frame by frame and save each frame as an image file
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps)  # Save 1 frame per second
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Save the frame as an aimage file
        if frame_count % frame_interval == 0:
            frame_path = os.path.join(output_folder, f"frame_{frame_count:04d}.jpg")
            cv2.imwrite(frame_path, frame)
            print(f"Saved frame {frame_count//frame_interval}")
        # frame_path = os.path.join(output_folder, f"frame_{frame_count:04d}.jpg")
        # cv2.imwrite(frame_path, frame)
        # print(f"Saved frame {frame_count}")
        frame_count += 1
            
    # Release the video capture object
    cap.release()
    print("Video frames saved successfully.")
    return frame_count

def split_frames_into_train_val(output_folder, train_ratio=0.4):
    # Get the list of frame files
    frame_files = os.listdir(output_folder)
    frame_files.sort()  # Ensure frames are sorted by name
    
    # Calculate the split point
    total_frames = len(frame_files)
    train_frames = int(total_frames * train_ratio)
    
    # Create train and val folders
    train_folder = os.path.join(os.path.dirname(output_folder), "train")
    val_folder = os.path.join(os.path.dirname(output_folder), "val")
    
    if not os.path.exists(train_folder):
        os.makedirs(train_folder)
    if not os.path.exists(val_folder):
        os.makedirs(val_folder)
    
    # Move frames to train and val folders
    for i, file in enumerate(frame_files):
        file_path = os.path.join(output_folder, file)
        if i < train_frames:
            shutil.move(file_path, train_folder)
        else:
            shutil.move(file_path, val_folder)
    
    print(f"Frames split into train ({train_frames}) and val ({total_frames - train_frames})")

# output_folder = r'D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\obdet_v25_2'
# video_file_path = r'D:\pleizsonoob\Projects\BFMC_2025\processors\videos\2025\video_2000_1_1_8_32_25.avi'
# split_video_into_frames(video_file_path, output_folder)
def split_video(video_path, output_folder, ratio):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    split_frame = int(total_frames * ratio)  # Split point based on ratio

    # Define output paths for the two parts
    part1_path = os.path.join(output_folder, "part1.avi")
    part2_path = os.path.join(output_folder, "part2.avi")

    # Get video properties for writing
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')

    # Create video writers
    out1 = cv2.VideoWriter(part1_path, fourcc, fps, (width, height))
    out2 = cv2.VideoWriter(part2_path, fourcc, fps, (width, height))

    # Read and write frames
    frame_count = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset frame position
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count < split_frame:
            out1.write(frame)
        else:
            out2.write(frame)

        frame_count += 1

    # Release resources
    cap.release()
    out1.release()
    out2.release()

    return part1_path, part2_path


video_path = r'D:\pleizsonoob\Projects\BFMC_2025\processors\videos\2025\video_2000_1_1_8_32_25.avi'
output_folder = r'D:\pleizsonoob\Projects\BFMC_2025\processors\dataset\lane_seg_v3'

split_video_into_frames(video_path, output_folder)
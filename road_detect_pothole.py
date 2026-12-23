import os
import sys
import argparse
import glob
import time
import cv2
import numpy as np
from ultralytics import YOLO
import winsound

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOUND_DIR = os.path.join(BASE_DIR, "sounds")

sound_playing = False
sound_end_time = 0
prev_object_count = 0

# define and parse the user input arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model', help='Path to YOLO model file', required=True)
parser.add_argument('--source', help='Image source (file, folder, video, or usb0)', required=True)
parser.add_argument('--thresh', help='Minimum confidence threshold', default=0.5)
parser.add_argument('--resolution', help='Resolution WxH', default=None)
parser.add_argument('--record', help='Record results to video', action='store_true')

args = parser.parse_args()

model_path = args.model
img_source = args.source
min_thresh = float(args.thresh)
user_res = args.resolution
record = args.record

def play_sound(wav_file, duration):
    global sound_playing, sound_end_time
    if sound_playing:
        return 
    full_path = os.path.join(SOUND_DIR, wav_file)
    if not os.path.exists(full_path):
        print("Sound file not found:", full_path)
        return
    sound_playing = True
    sound_end_time = time.time() + duration
    winsound.PlaySound(full_path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

if not os.path.exists(model_path):
    print('ERROR: Model path is invalid.')
    sys.exit(0)

model = YOLO(model_path, task='detect')
labels = model.names

img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

source_type = None
if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list: source_type = 'image'
    elif ext in vid_ext_list: source_type = 'video'
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Input {img_source} is invalid.')
    sys.exit(0)

resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])

if record:
    if source_type not in ['video','usb']:
        print('Recording only works for video/camera.')
        sys.exit(0)
    if not user_res:
        print('Please specify resolution to record.')
        sys.exit(0)
    record_name = 'demo1.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW,resH))

if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(img_source + '/*')
    for file in filelist:
        _, file_ext = os.path.splitext(file)
        if file_ext in img_ext_list: imgs_list.append(file)
elif source_type == 'video' or source_type == 'usb':
    if source_type == 'video': cap_arg = img_source
    elif source_type == 'usb': cap_arg = usb_idx
    cap = cv2.VideoCapture(cap_arg)
    if user_res:
        cap.set(3, resW)
        cap.set(4, resH)

bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
               (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

def preprocess_frame(frame):
    b, g, r = cv2.split(frame)
    green = g
    green = cv2.GaussianBlur(green, (5, 5), 0)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    green_eq = clahe.apply(green)
    return cv2.merge([green_eq, green_eq, green_eq])

# Begin the detection loop
while True:
    if sound_playing and time.time() >= sound_end_time:
        sound_playing = False

    t_start = time.perf_counter()

    if source_type == 'image' or source_type == 'folder':
        if img_count >= len(imgs_list):
            print('All images processed.')
            sys.exit(0)
        frame = cv2.imread(imgs_list[img_count])
        img_count += 1
    elif source_type == 'video':
        ret, frame = cap.read()
        if not ret: break
    elif source_type == 'usb':
        ret, frame = cap.read()
        if frame is None or not ret: break

    if resize:
        frame = cv2.resize(frame, (resW, resH))

    
    #DEFINE REGION OF INTEREST
    h, w, _ = frame.shape
    roi_start_row = int(h * 0.50) # Start 50% down the image
    
    # Create the cropped image (ROI)
    roi = frame[roi_start_row:h, 0:w]

    
    cv2.line(frame, (0, roi_start_row), (w, roi_start_row), (0, 255, 0), 2)
    cv2.putText(frame, "Road Surface", (10, roi_start_row - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Preprocess ONLY the cropped road section
    preprocessed_roi = preprocess_frame(roi)

    # Run YOLO on the cropped section
    results = model(preprocessed_roi, verbose=False)
    detections = results[0].boxes

    object_count = 0

    for i in range(len(detections)):
        conf = detections[i].conf.item()
        
        if conf > min_thresh:
            # Get coordinates relative to the ROI (Crop)
            xyxy_tensor = detections[i].xyxy.cpu()
            xyxy = xyxy_tensor.numpy().squeeze()
            xmin, ymin, xmax, ymax = xyxy.astype(int)

            # SHIFT COORDINATES BACK
            
            # Since we detected on the bottom half, we need to add the 
            # top half's height to the Y coordinates so the box draws correctly
            ymin += roi_start_row
            ymax += roi_start_row

            # Draw on original frame
            classidx = int(detections[i].cls.item())
            classname = labels[classidx]
            object_count += 1
            
            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(ymin, labelSize[1] + 10)
            
            cv2.rectangle(frame, (xmin, label_ymin - labelSize[1] - 10), 
                          (xmin + labelSize[0], label_ymin + baseLine - 10), color, cv2.FILLED)
            cv2.putText(frame, label, (xmin, label_ymin - 7), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


    # SOUND LOGIC 
    if object_count > 0 and not sound_playing and object_count != prev_object_count:
        if object_count == 1:
            play_sound("pothole_1.wav", duration=3.0)
        elif 2 <= object_count <= 3:
            play_sound("pothole_2.wav", duration=3.5)
        else:
            play_sound("pothole_3.wav", duration=4.0)

    # Update previous count regardless of sound playing
    prev_object_count = object_count

    # FPS Calculation
    if source_type in ['video', 'usb', 'picamera']:
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10,20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
    
    cv2.putText(frame, f'Potholes: {object_count}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)
    cv2.imshow('YOLO detection results', frame)
    
    if record: recorder.write(frame)

    if source_type in ['image', 'folder']:
        key = cv2.waitKey()
    else:
        key = cv2.waitKey(5)

    if key == ord('q') or key == ord('Q'): break
    elif key == ord('p') or key == ord('P'): cv2.imwrite('capture.png', frame)

    t_stop = time.perf_counter()
    frame_rate_calc = float(1/(t_stop - t_start))
    
    if len(frame_rate_buffer) >= fps_avg_len:
        frame_rate_buffer.pop(0)
    frame_rate_buffer.append(frame_rate_calc)
    avg_frame_rate = np.mean(frame_rate_buffer)

print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type in ['video', 'usb']: cap.release()
if record: recorder.release()
cv2.destroyAllWindows()
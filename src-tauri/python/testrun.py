from collections import deque
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import os
from pathlib import Path
import pandas as pd
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
SCRIPT_DIR = Path(__file__).resolve().parent
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(SCRIPT_DIR , "face_landmarker.task")),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    min_face_detection_confidence=0.25,
    min_face_presence_confidence=0.25,
    min_tracking_confidence=0.25,
)

landmarker = FaceLandmarker.create_from_options(options)

# --- Live Matplotlib setup (created once outside the loop) ---
WINDOW_LEN = 120  # number of recent frames shown
x_hist = deque([np.nan] * WINDOW_LEN, maxlen=WINDOW_LEN)
y_hist = deque([np.nan] * WINDOW_LEN, maxlen=WINDOW_LEN)
z_hist = deque([np.nan] * WINDOW_LEN, maxlen=WINDOW_LEN)
xs = np.arange(WINDOW_LEN)

plt.ion()
fig, ax = plt.subplots(figsize=(7, 4))
(line_x,) = ax.plot(xs, x_hist, label="dx")
(line_y,) = ax.plot(xs, y_hist, label="dy")
(line_z,) = ax.plot(xs, z_hist, label="dz")

ax.set_ylim(-1.05, 1.05)
ax.set_xlim(0, WINDOW_LEN - 1)
ax.set_xlabel("Recent frames")
ax.set_ylabel("Component value")
ax.set_title("Live Principal Axis (vh[0])")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
fig.tight_layout()


def get_direction_and_status(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not results.face_landmarks:
        print("nu a fost detectată nicio față")
        return None, 0, False

    lm = results.face_landmarks[0]
    vert_axis = np.array([(lm[i].x, lm[i].y, lm[i].z) for i in [10, 151, 9, 168, 6, 200, 199]])
    centroid = vert_axis.mean(axis=0)
    centered = vert_axis - centroid
    _, mh, vh = np.linalg.svd(centered, full_matrices=False)
    #no way my linear algebra course aaaaaaaaaa
    vert_axis_dir = vh[0] 
    vert_mag = mh[0]
    print("Magnification:", vert_mag)
    
    
    
    
    # Stabilize eigenvector sign so it doesn't randomly flip +/- between frames
    if vert_axis_dir[1] < 0:
        vert_axis_dir = -vert_axis_dir

    return vert_axis_dir, vert_mag, True


cap = cv2.VideoCapture(0)
frame_count = 0
import keyboard
lookingnodes = []
notlookingnodes = []

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        direction, magnification, looking = get_direction_and_status(frame)
        islooking = keyboard.is_pressed('space')
        isnotlooking = keyboard.is_pressed('b')
        print(islooking, direction if direction is not None else looking)
        if islooking and direction is not None:
            lookingnodes.append(list(direction)+[magnification])
        elif isnotlooking and direction is not None:
            notlookingnodes.append(list(direction)+[magnification])
        if keyboard.is_pressed('esc'):
            break

        if direction is not None:
            x_hist.append(direction[0])
            y_hist.append(direction[1])
            z_hist.append(direction[2])
        else:
            x_hist.append(np.nan)
            y_hist.append(np.nan)
            z_hist.append(np.nan)

        frame_count += 1
        # Update plot every 2 frames to keep camera capture snappy
        if frame_count % 2 == 0:
            line_x.set_ydata(x_hist)
            line_y.set_ydata(y_hist)
            line_z.set_ydata(z_hist)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

        cv2.imshow("Webcam", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or not plt.fignum_exists(fig.number):
            break
    lookingdata = {"x": [x[0] for x in lookingnodes],
                   "y": [x[1] for x in lookingnodes],
                   "z": [x[2] for x in lookingnodes],
                   "m": [x[3] for x in lookingnodes]}
    df = pd.DataFrame(lookingdata)
    df.to_excel(os.path.join(SCRIPT_DIR,"lookingdata.xlsx"), sheet_name="looking", index=False)
    notlookingdata = {"x": [x[0] for x in notlookingnodes],
                   "y": [x[1] for x in notlookingnodes],
                   "z": [x[2] for x in notlookingnodes],
                   "m": [x[3] for x in notlookingnodes]}
    df = pd.DataFrame(notlookingdata)
    df.to_excel(os.path.join(SCRIPT_DIR,"notlookingdata.xlsx"), sheet_name="notlooking", index=False)
finally:
    cap.release()
    cv2.destroyAllWindows()
    plt.ioff()
    plt.close(fig)
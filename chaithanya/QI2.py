import cv2
import numpy as np
import time
import os
import math

# --- CONFIGURATION ---
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080 
SAVE_INTERVAL = 5
SAVE_FOLDER = "OCTOPUS_SLED_DATA"

# --- QUALITY CHECK THRESHOLDS (Priority 2) ---
BLUR_THRESHOLD = 100
BRIGHTNESS_MIN = 60
STABILITY_THRESHOLD = 10

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# --- IMAGE ENHANCEMENT FILTERS (NEW) ---
kernel = np.array([[0,-1,0],
                   [-1,5,-1],
                   [0,-1,0]])

clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))

# --- DETECTION SCALING (NEW) ---
scale = 1.5

# --- CAMERA SCANNER ---
def get_camera():
    print("Scanning for Phone Camera...")
    for i in [1, 2, 0, 3]:
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"SUCCESS: Connected to Camera Index {i}")
                return cap
    exit("ERROR: No camera found. Check your USB/Iriun connection.")


# --- ARUCO SETUP ---
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

parameters = cv2.aruco.DetectorParameters()
parameters.adaptiveThreshWinSizeMin = 5
parameters.adaptiveThreshWinSizeMax = 35
parameters.adaptiveThreshWinSizeStep = 5
parameters.minMarkerPerimeterRate = 0.03
parameters.maxMarkerPerimeterRate = 4.0
parameters.polygonalApproxAccuracyRate = 0.03
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# --- CAMERA ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Using Iriun Webcam (Camera Index 1)")

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

last_save_time = time.time()
photo_count = 0

# --- STABILITY TRACKING (Priority 2) ---
prev_pts = None
stable_frames = 0

# --- CORNER SMOOTHING (NEW) ---
smooth_prev_pts = None
alpha = 0.7

print(f"DEMO ACTIVE: Using new ID Mapping (2,3,0,1). Saving to /{SAVE_FOLDER}")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    time_elapsed = current_time - last_save_time
    countdown = max(0, int(SAVE_INTERVAL - time_elapsed))

    # --- IMAGE ENHANCEMENT (NEW) ---
    frame = cv2.filter2D(frame, -1, kernel)
    frame = cv2.GaussianBlur(frame, (3,3), 0)

    # --- DETECTION FRAME UPSCALE (NEW) ---
    detect_frame = cv2.resize(frame, None, fx=scale, fy=scale)

    gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)

    corners, ids, rejected = detector.detectMarkers(gray)

    # --- RESCALE CORNERS BACK ---
    if corners is not None:
        corners = [c / scale for c in corners]

    if ids is not None and len(ids) >= 4:

        ids_flat = ids.flatten()
        marker_corners = {}

        for i in range(len(ids_flat)):
            marker_id = ids_flat[i]
            marker_corners[marker_id] = corners[i][0]

        if all(k in marker_corners for k in [0,1,2,3]):

            top_left = marker_corners[2][0]
            top_right = marker_corners[3][1]
            bottom_right = marker_corners[0][2]
            bottom_left = marker_corners[1][3]

            pts_src = np.array([
                top_left,
                top_right,
                bottom_right,
                bottom_left
            ], dtype="float32")

            # --- CORNER SMOOTHING (NEW) ---
            if smooth_prev_pts is None:
                smooth_prev_pts = pts_src

            pts_src = alpha * smooth_prev_pts + (1 - alpha) * pts_src
            smooth_prev_pts = pts_src

            pts_dst = np.array([
                [0,0],
                [OUTPUT_WIDTH,0],
                [OUTPUT_WIDTH,OUTPUT_HEIGHT],
                [0,OUTPUT_HEIGHT]
            ], dtype="float32")

            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)

            warped = cv2.warpPerspective(
                frame,
                matrix,
                (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                flags=cv2.INTER_LANCZOS4
            )

            # -------- PRIORITY 2 QUALITY CHECKS --------

            gray_check = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            laplacian_var = cv2.Laplacian(gray_check, cv2.CV_64F).var()
            sharp = laplacian_var > BLUR_THRESHOLD

            brightness = np.mean(gray_check)
            good_brightness = brightness > BRIGHTNESS_MIN

            stable = False

            if prev_pts is not None:

                movement = np.linalg.norm(pts_src - prev_pts)

                if movement < STABILITY_THRESHOLD:
                    stable_frames += 1
                else:
                    stable_frames = 0
            else:
                stable_frames = 0

            prev_pts = pts_src.copy()

            stable = stable_frames > 5

            # --- AUTO SAVE ---
            if time_elapsed >= SAVE_INTERVAL and sharp and good_brightness and stable:

                photo_count += 1
                timestamp = time.strftime("%H%M%S")

                filename = f"{SAVE_FOLDER}/Octopus_Standardized_{timestamp}_{photo_count}.jpg"

                cv2.imwrite(filename, warped, [cv2.IMWRITE_JPEG_QUALITY, 100])

                print(f"SAVED: {filename}")

                last_save_time = current_time

            # --- STANDARDIZED VIEW ---
            cv2.putText(
                warped,
                f"NEXT AUTO-CAPTURE: {countdown}s",
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            cv2.putText(
                warped,
                f"Sharp:{sharp} Light:{good_brightness} Stable:{stable}",
                (50,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

            cv2.imshow("AUTOLIV - STANDARDIZED VIEW", warped)

            cv2.polylines(frame, [pts_src.astype(int)], True, (0,255,0), 3)

    # --- RAW MONITOR ---
    cv2.putText(
        frame,
        f"AUTO-CAPTURE TIMER: {countdown}s",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,255),
        2
    )

    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    cv2.imshow("RAW DATA MONITOR", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
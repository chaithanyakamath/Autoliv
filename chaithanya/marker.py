import cv2
import numpy as np
import time
import os

# --- CONFIGURATION ---
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080
SAVE_INTERVAL = 5
SAVE_FOLDER = "OCTOPUS_SLED_DATA"

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# --- PRECOMPUTED FILTERS (performance improvement) ---
kernel = np.array([[0,-1,0],
                   [-1,5,-1],
                   [0,-1,0]])

clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))

# --- CAMERA SCANNER ---
def get_camera():
    print("Scanning for Phone Camera...")
    for i in [1,2,0,3]:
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
parameters.minDistanceToBorder = 5
parameters.minCornerDistanceRate = 0.05

detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

# --- CAMERA ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Using Iriun Webcam (Camera Index 1)")

# Try 4K else fallback to HD
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

if cap.get(cv2.CAP_PROP_FRAME_WIDTH) < 2000:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

print(
    "Camera resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

# Reduce latency
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Disable auto exposure then set manual
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)

last_save_time = time.time()
photo_count = 0

# --- detection scaling ---
scale = 1.5

# --- corner stabilization ---
prev_pts = None
alpha = 0.7

print(f"DEMO ACTIVE: Using new ID Mapping (2,3,0,1). Saving to /{SAVE_FOLDER}")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    time_elapsed = current_time - last_save_time
    countdown = max(0, int(SAVE_INTERVAL - time_elapsed))

    # --- image enhancement ---
    frame = cv2.filter2D(frame, -1, kernel)
    frame = cv2.GaussianBlur(frame, (3,3), 0)

    # --- detection frame (scaled for better accuracy) ---
    detect_frame = cv2.resize(frame, None, fx=scale, fy=scale)

    gray = cv2.cvtColor(detect_frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)

    corners, ids, rejected = detector.detectMarkers(gray)

    # rescale corners back to original frame
    if corners is not None:
        corners = [c / scale for c in corners]

    # --- subpixel refinement ---
    if corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        for c in corners:
            cv2.cornerSubPix(gray, c, (3,3), (-1,-1), criteria)

    if ids is not None and len(ids) >= 3:

        ids_flat = ids.flatten()
        marker_corners = {}

        for i in range(len(ids_flat)):
            marker_id = ids_flat[i]
            marker_corners[marker_id] = corners[i][0]

        required = {0,1,2,3}
        detected = set(marker_corners.keys())

        if len(detected & required) >= 3:

            # --- get corners if present ---
            A = marker_corners[2][0] if 2 in marker_corners else None  # top-left
            B = marker_corners[3][1] if 3 in marker_corners else None  # top-right
            C = marker_corners[0][2] if 0 in marker_corners else None  # bottom-right
            D = marker_corners[1][3] if 1 in marker_corners else None  # bottom-left

            # --- reconstruct missing corner ---
            if A is None and B is not None and C is not None and D is not None:
                A = B + D - C

            if B is None and A is not None and C is not None and D is not None:
                B = A + C - D

            if C is None and A is not None and B is not None and D is not None:
                C = B + D - A

            if D is None and A is not None and B is not None and C is not None:
                D = A + C - B

            if A is not None and B is not None and C is not None and D is not None:

                pts_src = np.array([
                    A,
                    B,
                    C,
                    D
                ], dtype="float32")

                # --- stabilize corners ---
                if prev_pts is None:
                    prev_pts = pts_src

                pts_src = alpha * prev_pts + (1 - alpha) * pts_src
                prev_pts = pts_src

                pts_dst = np.array([
                    [0,0],
                    [OUTPUT_WIDTH,0],
                    [OUTPUT_WIDTH,OUTPUT_HEIGHT],
                    [0,OUTPUT_HEIGHT]
                ], dtype="float32")

            # --- perspective warp ---
            matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)

            warped = cv2.warpPerspective(
                frame,
                matrix,
                (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                flags=cv2.INTER_LANCZOS4
            )

            # --- auto save ---
            if time_elapsed >= SAVE_INTERVAL:

                photo_count += 1
                timestamp = time.strftime("%H%M%S")

                filename = f"{SAVE_FOLDER}/Octopus_Standardized_{timestamp}_{photo_count}.jpg"

                cv2.imwrite(filename, warped, [cv2.IMWRITE_JPEG_QUALITY, 100])

                print(f"SAVED: {filename}")

                last_save_time = current_time

            # --- display standardized view ---
            cv2.putText(
                warped,
                f"NEXT AUTO-CAPTURE: {countdown}s",
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            cv2.imshow("AUTOLIV - STANDARDIZED VIEW", warped)

            # draw quadrilateral on raw frame
            cv2.polylines(frame, [pts_src.astype(int)], True, (0,255,0), 3)

    # --- UI monitor ---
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
import numpy as np
import cv2 

def arucoDisplay(corners, id, rejected, image):
    if(len(corners) > 0):
        id = id.flatten()
        for(markerCorner, markerID) in zip(corners, id):
            corners = markerCorner.reshape((4, 2))
            (topLeft, topRight, bottomRight, bottomLeft) = corners.reshape((4, 2))
            topLeft     = (int(topLeft[0]),     int(topLeft[1]))
            topRight    = (int(topRight[0]),    int(topRight[1]))
            bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
            bottomLeft  = (int(bottomLeft[0]),  int(bottomLeft[1]))

            cv2.line(image, topLeft, topRight, (0, 255, 0), 2)
            cv2.line(image, topRight, bottomRight, (0, 255, 0), 2)
            cv2.line(image, bottomRight, bottomLeft, (0, 255, 0), 2)
            cv2.line(image, bottomLeft, topLeft, (0, 255, 0), 2)
            cv2.putText(image, str(markerID), (topLeft[0], topLeft[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return image


def warp_frame(frame, arucoDict, arucoParams, w=600, h=400):
    """
    Takes a frame, detects 4 ArUco markers, returns warped flat image.
    Returns None if markers not found.
    """
    corners, ids, rejected = cv2.aruco.detectMarkers(frame, arucoDict, parameters=arucoParams)

    if ids is not None and len(ids) >= 4:
        ids_flat = ids.flatten()
        marker_dict = dict(zip(ids_flat, corners))

        if all(i in marker_dict for i in [0, 1, 2, 3]):
            tl = marker_dict[0][0][0]
            tr = marker_dict[1][0][1]
            br = marker_dict[3][0][2]
            bl = marker_dict[2][0][3]

            src_pts = np.array([tl, tr, br, bl], dtype="float32")
            dst_pts = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")

            H, _ = cv2.findHomography(src_pts, dst_pts)
            warped = cv2.warpPerspective(frame, H, (w, h))
            return warped

    return None  # markers not found


# ── Setup ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture("http://192.168.0.106:8080/video")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

arucoDict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
arucoParams = cv2.aruco.DetectorParameters()

# ── State ──────────────────────────────────────────────────────────────
captured_warps = []   # will hold up to 2 warped images
blend_result   = None # final blended output

print("Press S to capture a frame (need 2), Q to quit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    width  = 1000
    height = int(width * (h / w))
    frame  = cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)

    corners, ids, rejected = cv2.aruco.detectMarkers(frame, arucoDict, parameters=arucoParams)
    detected_markers = arucoDisplay(corners, ids if ids is not None else [], rejected, frame)

    # Show live warped preview if markers visible
    live_warp = warp_frame(frame, arucoDict, arucoParams)
    if live_warp is not None:
        cv2.putText(live_warp, f"Captures: {len(captured_warps)}/2",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("warped live", live_warp)

    # Show blend if we have it
    if blend_result is not None:
        cv2.imshow("BLENDED ALIGNMENT", blend_result)

    cv2.imshow("original", frame)

    key = cv2.waitKey(1) & 0xFF

    # ── S key: capture a warped frame ──────────────────────────────────
    if key == ord("s"):
        print("S key detected")                          # check 1
        warped = warp_frame(frame, arucoDict, arucoParams)
        print(f"Warp result: {warped is not None}")      # check 2
        
        if warped is None:
            print("Markers not found")
        else:
            print("Appending to list...")                # check 3
            captured_warps.append(warped)
            print(f"Captured {len(captured_warps)}/2")  # check 4
            cv2.imwrite(f"capture_{len(captured_warps)}.png", warped)
            
            # Once we have 2 captures, blend them
            if len(captured_warps) == 2:
                warp1 = captured_warps[0]
                warp2 = captured_warps[1]

                # --- Blend Option 1: 50/50 transparency overlay ---
                blend_result = cv2.addWeighted(warp1, 0.5, warp2, 0.5, 0)

                # --- Blend Option 2: Difference image (alignment checker) ---
                diff = cv2.absdiff(warp1, warp2)
                cv2.imshow("DIFFERENCE (dark = aligned)", diff)
                cv2.imwrite("difference.png", diff)

                print("Done! Check BLENDED and DIFFERENCE windows")
                print("Press S again to reset and recapture")
                captured_warps = []  # reset for next round

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
# ```

# ---

# ## What Changed and Why

# | Addition | Why |
# |---|---|
# | `warp_frame()` function | Reusable — call it on any frame, returns flat warped image or None |
# | `captured_warps` list | Stores your two captured frames |
# | **S key** to capture | Press S from angle 1, move camera, press S again from angle 2 |
# | `addWeighted` blend | 50/50 overlay — see if butterflies align visually |
# | `absdiff` difference | Dark pixels = perfectly aligned, bright = misaligned — your quality check |
# | Reset after 2 captures | Press S third time starts fresh |

# ---

# ## How to Use It
# ```
# 1. Run code, point camera at board
# 2. Press S  ← captures Photo A (from angle 1)
# 3. Move camera to different angle
# 4. Press S  ← captures Photo B (from angle 2)
# 5. Two new windows appear:
#    - BLENDED  → butterfly should overlap
#    - DIFFERENCE → should be mostly dark if aligned
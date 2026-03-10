import numpy as np 
import cv2 
import matplotlib.pyplot as plt
import time

ARUCO_DICT = {
    # 4x4 dictionaries
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,

    # 5x5 dictionaries
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,

    # 6x6 dictionaries
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,

    # 7x7 dictionaries
    "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
    "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,

    # Original ArUco dictionary
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,

    # AprilTag dictionaries (included in OpenCV)
    "DICT_APRILTAG_16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "DICT_APRILTAG_25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "DICT_APRILTAG_36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}

aruco_type = "DICT_4X4_1000"
arucoDict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT[aruco_type])


tagSize = 200

tags=[]
for i in range(4):
    tag = cv2.aruco.generateImageMarker(arucoDict ,i, tagSize)
    tags.append(tag) 

center_Img = cv2.imread("image.jpg")
center_Img = cv2.resize(center_Img,(600,400))


canvas_height = 800
canvas_width = 1000

canvas = np.ones((canvas_height,canvas_width,3),dtype="uint8") * 255

y_offset = 200
x_offset = 200
canvas[y_offset:y_offset+400 , x_offset:x_offset+600] = center_Img

for i in range(4):
    tags[i] = cv2.cvtColor(tags[i],cv2.COLOR_GRAY2BGR)

#topLeft
canvas[0:200,0:200] = tags[0]

#topright
canvas[0:200,800:1000] = tags[1]

#bottomleft
canvas[600:800,0:200] = tags[2]

#bottomright
canvas[600:800,800:1000] = tags[3]
#save the tag 
#enerated
cv2.imwrite("Canvas.png",canvas)
cv2.imshow("Board",canvas)
plt.imshow(canvas, cmap='gray', interpolation='nearest')
plt.show()

cv2.waitKey(0)

cv2.destroyAllWindows()
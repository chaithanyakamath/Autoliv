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
id =1

arucoDict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT[aruco_type])

print("Aruco type '{}' with ID '{}' ".format(aruco_type,id))
tagSize = 500
#size of aruco marker 1000x1000 pixels
tag = cv2.aruco.generateImageMarker(arucoDict ,id , tagSize)


#save the tag 
#enerated
tagname = aruco_type+"_"+str(id)+".png"
cv2.imwrite(tagname,tag)
cv2.imshow("Aruco tag",tag)
plt.imshow(tag, cmap='gray', interpolation='nearest')
plt.show()

cv2.waitKey(0)

cv2.destroyAllWindows()
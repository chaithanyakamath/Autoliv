import numpy as np
import cv2 
import time

def arucoDisplay(corners,id,rejected,image):
    if(len(corners) > 0):
        id = id.flatten()
        for(markerCorner , markerID) in zip(corners,id):

            corners = markerCorner.reshape((4,2))
            # Extract the 4 corners
            (topLeft, topRight, bottomRight, bottomLeft) = corners.reshape((4, 2))

            # Convert each to integer (pixel coordinates)
            topLeft = (int(topLeft[0]), int(topLeft[1]))
            topRight = (int(topRight[0]), int(topRight[1]))
            bottomRight = (int(bottomRight[0]), int(bottomRight[1]))
            bottomLeft = (int(bottomLeft[0]), int(bottomLeft[1]))

            cv2.line(image, topLeft, topRight, (0, 255, 0), 2)
            cv2.line(image, topRight, bottomRight, (0, 255, 0), 2)
            cv2.line(image, bottomRight, bottomLeft, (0, 255, 0), 2)
            cv2.line(image, bottomLeft, topLeft, (0, 255, 0), 2)  

            cv2.putText(
                        image,
                        str(markerID),
                        (topLeft[0], topLeft[1] - 10),   # X, Y position
                        cv2.FONT_HERSHEY_SIMPLEX,       # Font
                        0.5,                            # Font scale
                        (0, 255, 0),                    # Color (green)
                        2                                # Thickness
                    )  
    return image 


cap = cv2.VideoCapture("http://192.168.0.106:8080/video")
cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

arucoDict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)   
arucoParams = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(arucoDict,arucoParams)

while cap.isOpened():
    ret,frame = cap.read()

    h,w,_= frame.shape
    width = 1000
    height = int(width*(h/w))
    frame = cv2.resize(frame,(width,height),interpolation=cv2.INTER_CUBIC)

    corners , ids ,rejected = cv2.aruco.detectMarkers(frame , arucoDict,parameters=arucoParams)
    detected_markers = arucoDisplay(corners , ids ,rejected ,frame)

    if ids is not None and len(ids)>=4:
        ids = ids.flatten()
        marker_dict = dict(zip(ids,corners))

        if all ( i in marker_dict for i in [0,1,2,3]):
            tl = marker_dict[0][0][0]
            tr = marker_dict[1][0][1]
            br = marker_dict[3][0][2]
            bl = marker_dict[2][0][3]

            src_pts = np.array([tl,tr,br,bl],dtype="float32")

            w , h = 600 , 400

            dst_pts = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]] , dtype="float32")

            H , _ = cv2.findHomography(src_pts,dst_pts)
            warped = cv2.warpPerspective(frame,H,(w,h))

            cv2.imshow("warped",warped)


    cv2.imshow("original",frame)

    key= cv2.waitKey(1)&0xFF
    if key == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
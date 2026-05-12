import cv2
import cvzone
from cvzone.SelfiSegmentationModule import SelfiSegmentation
import os
cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

segmentor = SelfiSegmentation()
BGimages = []
for img in os.listdir("images"):
    BGimages.append(cv2.imread(f"images/{img}"))
    print(len(BGimages))
    imgindex = 0
while True:
    success,img = cap.read()
    #bgimage = cv2.resize(BGimages[imgindex], (600,400))
    bgimage = cv2.resize(BGimages[imgindex], (img.shape[1], img.shape[0]))

    img2 = segmentor.removeBG(img, bgimage)
    imgstack = cvzone.stackImages([img,img2],2,1)
    cv2.imshow("video",imgstack)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('a'):
        if imgindex > 0:
            imgindex -= 1
    elif key == ord('d'):
        if imgindex < len(BGimages) - 1:
            imgindex += 1
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import cv2
import mediapipe as mp
import time
import math
import numpy as np
import cvzone

# -------------------- Hand Ditector Class -------------------
class handDitector():
    def __init__(self, mode = False, maxHand = 2, modelComplexcity = 1, ditectionCon = 0.5, tracCon = 0.5):
        self.mode = mode
        self.maxHand = maxHand
        self.modelComplexcity = modelComplexcity
        self. ditectionCon = ditectionCon
        self.tracCon = tracCon

        self.mpHands = mp.solution.hands
        self.hands = self.mpHands.Hands(self.mode,
                                        self.maxHand,
                                        self.modelComplexcity,
                                        self.ditectionCon,
                                        self.tracCon)
        self.mpDraw = mp.solution.drawing_utils
        self.tipIds = [4, 8, 12, 16, 20]

    def findHands(self, img, draw = True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img
    
    def findPosition(self, img, handNo = 0, draw = True):
        xList = []
        yList =[]
        bbox = []
        self.lmlist = []
        if self.results.multi_hand_landmarks:
            try:
                myHand = self.results.multi_hand_landmarks[handNo]
                for id, lm in enumerate(myHand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    xList.append(cx)
                    yList.append(cy)
                    self.lmlist.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                
                xmin, xmax = min(xList), max(xList)
                ymin, ymax = min(yList), max(yList)
                bbox = xmin, ymin, xmax, ymax

                if draw:
                    cv2.rectangle(img, (bbox[0] - 20, bbox[1] -20),
                                  (bbox[2] + 20, bbox[3] + 20),
                                  (0, 225, 0), 2)
            except:
                pass
        return self.lmlist, bbox
    
    def findDistance(self, p1, p2, img, draw = True):
        x1, y1 = self.lmlist[p1][1], self.lmlist[p1][2]
        x2, y2 = self.lmlist[p2][1], self.lmlist[p2][2]
        cx, cy = (x1 +x2) // 2, (y1 + y2) // 2

        if draw:
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
        
        length = math.hypot(x2 - x1, y2 - y1)
        return length, img, [x1, y1, x2, y2, cx, cy]
    def fingersUp(self):
        fingers = []

        #Thumb
        if self.lmlist[self.tipIds[0]][1] < self.lmlist[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)
        
        #Other 4 Fingers
        for id in range(1, 5):
            if self.lmlist[self.tipIds[id]][2] < self.lmlist[self.tipIds[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers
    
# --------------------Drag & Drop Class-------------------